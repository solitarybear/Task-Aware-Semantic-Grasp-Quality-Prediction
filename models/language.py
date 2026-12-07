"""
Natural-language task conditioning.

With `model.task_encoder: text` the task is given as a sentence ("pour coffee
from it", "pass it to someone") instead of a task id. A *frozen* text encoder
turns the sentence into a vector; only a small projection on top of it is
trained. The point is to test whether the model understands paraphrases it
never saw in training ("take a sip from it", "lend it to your neighbour").

Encoders (`language.encoder`)
    sbert    any sentence-transformers model (default all-MiniLM-L6-v2, 384-d).
             Pretrained on sentence similarity, so synonyms land close together.
    hashing  bag of words + word bigrams hashed into `hashing_dim` buckets.
             No download and no notion of synonyms; the ablation that shows what
             the pretrained encoder adds.

Phrases (`language.phrases`, `language.object_phrases`) come in two disjoint
sets per task: `seen` (used for training / validation) and `unseen` (held-out
paraphrases, used only for testing). `{object}` in a phrase is replaced by the
object name.
"""

from __future__ import annotations

import random
import re
import zlib
from typing import Optional

import numpy as np

PHRASE_SETS = ("seen", "unseen")


# ─────────────────────────────────────────────────────────────────────────────
# Encoders (frozen; return L2-normalised float32 vectors)
# ─────────────────────────────────────────────────────────────────────────────

class HashingEncoder:
    name = "hashing"

    def __init__(self, dim: int = 256):
        self.dim = int(dim)

    def encode(self, phrases) -> np.ndarray:
        out = np.zeros((len(phrases), self.dim), np.float32)
        for i, p in enumerate(phrases):
            toks = re.findall(r"[a-z]+", p.lower())
            for t in toks + [f"{a}_{b}" for a, b in zip(toks, toks[1:])]:
                h = zlib.crc32(t.encode())
                out[i, h % self.dim] += 1.0 if (h >> 16) & 1 else -1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return out / np.maximum(norms, 1e-8)


class SBertEncoder:
    name = "sbert"

    def __init__(self, model_name: str):
        try:
            from sentence_transformers import SentenceTransformer
        except ImportError as e:  # pragma: no cover - depends on the environment
            raise ImportError(
                "language.encoder = sbert needs `pip install sentence-transformers` "
                "(or use language.encoder = hashing, which needs nothing)") from e
        self.model = SentenceTransformer(model_name, device="cpu")
        get_dim = getattr(self.model, "get_embedding_dimension", None) \
            or self.model.get_sentence_embedding_dimension
        self.dim = int(get_dim())

    def encode(self, phrases) -> np.ndarray:
        return self.model.encode(list(phrases), normalize_embeddings=True,
                                 convert_to_numpy=True, show_progress_bar=False
                                 ).astype(np.float32)


_ENCODERS: dict = {}


def get_text_encoder(lang_cfg: dict):
    """Cached encoder instance (loading a sentence model once per process)."""
    kind = lang_cfg.get("encoder", "sbert")
    if kind == "hashing":
        key = (kind, int(lang_cfg.get("hashing_dim", 256)))
    elif kind == "sbert":
        key = (kind, lang_cfg.get("sbert_model", "sentence-transformers/all-MiniLM-L6-v2"))
    else:
        raise ValueError(f"Unknown language.encoder {kind!r}; expected sbert | hashing")
    if key not in _ENCODERS:
        _ENCODERS[key] = HashingEncoder(key[1]) if kind == "hashing" else SBertEncoder(key[1])
    return _ENCODERS[key]


def uses_text(cfg: dict) -> bool:
    return cfg["model"].get("task_encoder", "embedding") == "text"


def text_dim(cfg: dict) -> int:
    return get_text_encoder(cfg["language"]).dim


# ─────────────────────────────────────────────────────────────────────────────
# Phrase bank
# ─────────────────────────────────────────────────────────────────────────────

def phrase_pool(cfg: dict, obj: str, task: str, phrase_set: str) -> list[str]:
    """All phrases for (object, task) in one set, `{object}` filled in."""
    lang = cfg["language"]
    generic = (lang.get("phrases", {}).get(task) or {}).get(phrase_set) or []
    specific = (((lang.get("object_phrases") or {}).get(obj) or {}).get(task) or {}) \
        .get(phrase_set) or []
    return [p.format(object=obj) for p in list(generic) + list(specific)]


class PhraseBank:
    """Phrase pools per (object, task, set) and their cached embeddings."""

    def __init__(self, cfg: dict):
        self.cfg = cfg
        self.encoder = get_text_encoder(cfg["language"])
        self.dim = self.encoder.dim
        self.pools: dict[tuple, list[str]] = {}
        for obj, ocfg in cfg["dataset"]["objects"].items():
            for task in ocfg["tasks"]:
                for s in PHRASE_SETS:
                    self.pools[(obj, task, s)] = phrase_pool(cfg, obj, task, s)
        self._vec: dict[str, np.ndarray] = {}
        self._add(sorted({p for pool in self.pools.values() for p in pool}))

    def _add(self, phrases):
        new = [p for p in phrases if p not in self._vec]
        if new:
            for p, v in zip(new, self.encoder.encode(new)):
                self._vec[p] = v

    def vector(self, phrase: str) -> np.ndarray:
        if phrase not in self._vec:
            self._add([phrase])
        return self._vec[phrase]

    def pick(self, obj: str, task: str, phrase_set: str, index: Optional[int] = None,
             rng: Optional[random.Random] = None) -> str:
        """Random phrase (training) or the `index`-th one, cycling (deterministic eval)."""
        pool = self.pools.get((obj, task, phrase_set))
        if not pool:
            raise ValueError(f"No {phrase_set!r} phrases for object {obj!r}, task {task!r} "
                             f"— add some under `language.phrases`.")
        if index is None:
            return (rng or random).choice(pool)
        return pool[index % len(pool)]

    def canonical(self, task: str) -> str:
        """The first generic `seen` phrase of a task, used when only a task name is given."""
        seen = (self.cfg["language"].get("phrases", {}).get(task) or {}).get("seen") or []
        if not seen:
            raise ValueError(f"No seen phrases for task {task!r}")
        return seen[0].format(object="object")


def validate_language(cfg: dict) -> None:
    """Every (object, task) needs at least one seen and one unseen phrase; sets are disjoint."""
    from utils.common import task_vocabulary
    task_vocabulary(cfg)
    lang = cfg.get("language")
    if not lang:
        raise ValueError("model.task_encoder = text needs a `language:` section")
    for obj, ocfg in cfg["dataset"]["objects"].items():
        for task in ocfg["tasks"]:
            pools = {s: phrase_pool(cfg, obj, task, s) for s in PHRASE_SETS}
            for s, pool in pools.items():
                if not pool:
                    raise ValueError(f"No {s!r} phrases for {obj}/{task}")
            both = set(map(str.lower, pools["seen"])) & set(map(str.lower, pools["unseen"]))
            if both:
                raise ValueError(f"{obj}/{task}: phrases in both seen and unseen: {sorted(both)}")
    # a phrase must never describe two different tasks
    owner: dict[str, str] = {}
    for obj, ocfg in cfg["dataset"]["objects"].items():
        for task in ocfg["tasks"]:
            for s in PHRASE_SETS:
                for p in phrase_pool(cfg, obj, task, s):
                    if owner.setdefault(p.lower(), task) != task:
                        raise ValueError(f"Phrase {p!r} is used for two tasks")
