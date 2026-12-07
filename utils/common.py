"""
Shared helpers: config loading / overriding / validation, seeding, device
selection and the single definition of grasp-point normalisation.
"""

from __future__ import annotations

import copy
import os
import random
from typing import Any, Iterable

import numpy as np
import yaml


# ─────────────────────────────────────────────────────────────────────────────
# Config
# ─────────────────────────────────────────────────────────────────────────────

def deep_merge(base: dict, override: dict) -> dict:
    """Recursively merge `override` into a copy of `base`."""
    out = copy.deepcopy(base)
    for k, v in (override or {}).items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = copy.deepcopy(v)
    return out


def set_by_path(cfg: dict, dotted_key: str, value: Any) -> None:
    keys = dotted_key.split(".")
    node = cfg
    for k in keys[:-1]:
        if k not in node or not isinstance(node[k], dict):
            node[k] = {}
        node = node[k]
    node[keys[-1]] = value


def get_by_path(cfg: dict, dotted_key: str, default: Any = None) -> Any:
    node = cfg
    for k in dotted_key.split("."):
        if not isinstance(node, dict) or k not in node:
            return default
        node = node[k]
    return node


def apply_overrides(cfg: dict, overrides: Iterable[str]) -> dict:
    """Apply `key.sub=value` strings; values are parsed as YAML (numbers, lists, bools…)."""
    cfg = copy.deepcopy(cfg)
    for item in overrides or []:
        if "=" not in item:
            raise ValueError(f"Override must look like key.sub=value, got: {item!r}")
        key, raw = item.split("=", 1)
        set_by_path(cfg, key.strip(), yaml.safe_load(raw))
    return cfg


def apply_profile(cfg: dict, profile: str | None) -> dict:
    if not profile:
        return cfg
    profiles = cfg.get("profiles", {})
    if profile not in profiles:
        raise ValueError(f"Unknown profile {profile!r}. Available: {sorted(profiles)}")
    return deep_merge(cfg, profiles[profile])


def load_config(path: str = "config/config.yaml", profile: str | None = None,
                overrides: Iterable[str] | None = None) -> dict:
    with open(path) as f:
        cfg = yaml.safe_load(f)
    cfg = apply_profile(cfg, profile)
    cfg = apply_overrides(cfg, overrides)
    validate_config(cfg)
    return cfg


def task_vocabulary(cfg: dict) -> dict:
    """Returns {task_name: task_id}; checks ids are consistent across objects."""
    vocab: dict[str, int] = {}
    for obj_name, obj in cfg["dataset"]["objects"].items():
        for task_name, t in obj["tasks"].items():
            tid = int(t["task_id"])
            if task_name in vocab and vocab[task_name] != tid:
                raise ValueError(
                    f"Task {task_name!r} has id {tid} for {obj_name} but "
                    f"{vocab[task_name]} elsewhere — task ids must be global."
                )
            vocab[task_name] = tid
    ids = sorted(vocab.values())
    if len(set(ids)) != len(ids):
        raise ValueError(f"Two task names share an id: {vocab}")
    return vocab


def num_tasks(cfg: dict) -> int:
    return max(task_vocabulary(cfg).values()) + 1


def validate_config(cfg: dict) -> None:
    """Fail fast with a readable message instead of a KeyError deep in training."""
    ds = cfg["dataset"]
    task_vocabulary(cfg)
    for obj_name, obj in ds["objects"].items():
        if not obj.get("images"):
            raise ValueError(f"{obj_name}: `images` must list at least one image name")
        for task_name, t in obj["tasks"].items():
            if t["correct_region"] not in obj["regions"]:
                raise ValueError(
                    f"{obj_name}.{task_name}: correct_region {t['correct_region']!r} "
                    f"is not one of {list(obj['regions'])}"
                )
        for region, box in obj["regions"].items():
            x1, y1, x2, y2 = box
            if not (0 <= x1 < x2 <= ds["reference_size"] and 0 <= y1 < y2 <= ds["reference_size"]):
                raise ValueError(f"{obj_name}.{region}: invalid box {box}")
            if region not in ds["region_stability_prior"]:
                raise ValueError(f"No region_stability_prior for region {region!r}")
    if "outside" not in ds["region_stability_prior"]:
        raise ValueError("region_stability_prior must define 'outside'")
    split = ds["split"]
    if split.get("strategy", "stratified") == "stratified":
        total = split["train"] + split["val"] + split["test"]
        if abs(total - 1.0) > 1e-6:
            raise ValueError(f"split fractions must sum to 1, got {total}")
    if cfg["model"]["backbone"] not in ("resnet18", "resnet34", "resnet50"):
        raise ValueError(f"Unsupported backbone {cfg['model']['backbone']!r}")
    task_encoder = cfg["model"].get("task_encoder", "embedding")
    if task_encoder not in ("embedding", "text"):
        raise ValueError(f"model.task_encoder must be embedding | text, got {task_encoder!r}")
    if task_encoder == "text":
        from models.language import validate_language
        validate_language(cfg)
    if cfg["training"].get("monitor", "val_loss") not in (
            "val_loss", "val_auroc", "val_f1", "val_accuracy"):
        raise ValueError(f"Unsupported monitor {cfg['training']['monitor']!r}")


def save_config(cfg: dict, path: str) -> None:
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    with open(path, "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


# ─────────────────────────────────────────────────────────────────────────────
# Reproducibility / device
# ─────────────────────────────────────────────────────────────────────────────

def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    try:
        import torch
        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:  # dataset generation works without torch
        pass


def resolve_device(name: str = "auto"):
    import torch
    name = (name or "auto").lower()
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if name.startswith("cuda") and not torch.cuda.is_available():
        print(f"[warn] device {name!r} requested but CUDA is unavailable — using CPU")
        return torch.device("cpu")
    if name == "mps" and not (getattr(torch.backends, "mps", None)
                              and torch.backends.mps.is_available()):
        print("[warn] MPS unavailable — using CPU")
        return torch.device("cpu")
    return torch.device(name)


# ─────────────────────────────────────────────────────────────────────────────
# Grasp-point encoding (the ONE place this convention is defined)
# ─────────────────────────────────────────────────────────────────────────────

def normalize_point(x: float, y: float, size: int) -> tuple[float, float]:
    """
    Pixel coordinates → [-1, 1] using the pixel-centre convention of
    `F.grid_sample(..., align_corners=False)`, so the same value addresses the
    same location on the image and on every feature map.
    """
    return (2.0 * (x + 0.5) / size - 1.0, 2.0 * (y + 0.5) / size - 1.0)


def to_builtin(obj: Any) -> Any:
    """Make numpy scalars/arrays JSON-serialisable."""
    if isinstance(obj, dict):
        return {str(k): to_builtin(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [to_builtin(v) for v in obj]
    if isinstance(obj, np.ndarray):
        return obj.tolist()
    if isinstance(obj, np.generic):
        return to_builtin(obj.item())
    if isinstance(obj, float) and (np.isnan(obj) or np.isinf(obj)):
        return None
    return obj
