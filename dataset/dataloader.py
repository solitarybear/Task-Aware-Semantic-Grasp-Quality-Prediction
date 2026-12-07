"""
Dataset / DataLoader for Task-Aware Semantic Grasp Quality Prediction.

Images are rendered procedurally from the layout stored in each record (or read
from `dataset.image_root` when real photos are available). Geometric
augmentation is applied to the *layout and the grasp point together* and the
regression targets are recomputed afterwards, so image, point, label and
targets can never disagree.
"""

from __future__ import annotations

import json
import os
import random
from typing import Optional

import numpy as np
import torch
import torchvision.transforms as T
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from dataset.geometry import affine_layout, compute_targets, fit_transform
from dataset.render import generate_synthetic_image  # re-exported for convenience
from models.language import PhraseBank, uses_text
from utils.common import normalize_point

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

__all__ = ["GraspDataset", "build_dataloaders", "generate_synthetic_image",
           "image_transform", "IMAGENET_MEAN", "IMAGENET_STD"]


def image_transform(img_size: int):
    """PIL → normalised tensor (used for training data and at inference)."""
    return T.Compose([
        T.Resize((img_size, img_size)),
        T.ToTensor(),
        T.Normalize(IMAGENET_MEAN, IMAGENET_STD),
    ])


def load_records(json_path: str) -> list:
    if not os.path.exists(json_path):
        raise FileNotFoundError(
            f"{json_path} not found. Generate the dataset first: python run.py --stage dataset"
        )
    with open(json_path) as f:
        return json.load(f)


class GraspDataset(Dataset):
    """
    Each item is a dict:
        image        [3, S, S]  ImageNet-normalised
        grasp_point  [2]        in [-1, 1] (pixel-centre convention)
        task_id      long
        task         model input for the task: = task_id, or a [D] sentence embedding
                     when model.task_encoder = text (see models/language.py)
        phrase       the task sentence (the task name in id mode)
        label        float {0, 1}       — task-semantic correctness
        stability    float [0, 1]       — task-independent stability target
        physics      float [0, 1]       — physical plausibility target
        + string metadata used for per-object / per-task / ranking metrics
    """

    def __init__(self, source, cfg: dict, split: str = "train",
                 augment: Optional[bool] = None, phrase_set: Optional[str] = None,
                 phrase_bank: Optional[PhraseBank] = None):
        self.cfg = cfg
        self.ds_cfg = cfg["dataset"]
        self.split = split
        self.img_size = int(self.ds_cfg["image_size"])
        self.records = load_records(source) if isinstance(source, str) else list(source)

        aug_cfg = self.ds_cfg.get("augmentation", {}) or {}
        self.aug_cfg = aug_cfg
        self.augment = (split == "train" and aug_cfg.get("enabled", True)) \
            if augment is None else augment

        # Text tasks: training samples a random `seen` phrasing every time (augmentation);
        # val uses `seen` and test `language.eval_phrases`, picked deterministically.
        self.phrases = None
        if uses_text(cfg):
            self.phrases = phrase_bank or PhraseBank(cfg)
            self.phrase_set = phrase_set or (
                "seen" if split in ("train", "val")
                else cfg["language"].get("eval_phrases", "unseen"))

        self.image_root = self.ds_cfg.get("image_root")
        self.normalize = T.Normalize(IMAGENET_MEAN, IMAGENET_STD)
        self.to_tensor = T.ToTensor()
        self._check_schema()

    # ── helpers ──────────────────────────────────────────────────────────────

    def _real_image_path(self, rec: dict) -> Optional[str]:
        if not self.image_root:
            return None
        for cand in (os.path.join(self.image_root, rec["image"]),
                     os.path.join(self.image_root, rec["object_name"], rec["image"])):
            if os.path.isfile(cand):
                return cand
        return None

    def _check_schema(self):
        if not self.records:
            raise ValueError(f"Split {self.split!r} is empty.")
        rec = self.records[0]
        if rec.get("source") == "real" and self._real_image_path(rec) is None:
            raise ValueError(
                f"Records come from real photos but {rec['image']!r} was not found — set "
                f"dataset.image_root to the photo folder (--set dataset.image_root=photos).")
        if "regions" not in rec and self._real_image_path(rec) is None:
            raise ValueError(
                "Records have no per-image `regions` and no real image was found. "
                "This JSON was produced by an older generator — regenerate it with "
                "`python run.py --stage dataset` (or set dataset.image_root)."
            )

    def __len__(self):
        return len(self.records)

    # ── main ─────────────────────────────────────────────────────────────────

    def __getitem__(self, idx):
        rec = self.records[idx]
        S = self.img_size
        x, y = float(rec["grasp_x"]), float(rec["grasp_y"])
        stab = float(rec["stability_score"])
        phys = float(rec.get("physics_score", stab))  # legacy files: fall back to stability

        real_path = self._real_image_path(rec)
        if real_path is not None:
            img = Image.open(real_path).convert("RGB")
            w = rec.get("image_width", img.width)
            h = rec.get("image_height", img.height)
            x, y = x * S / w, y * S / h
            img = img.resize((S, S), Image.BILINEAR)
            if self.augment and random.random() < self.aug_cfg.get("flip_prob", 0.0):
                img = img.transpose(Image.FLIP_LEFT_RIGHT)
                x = S - 1 - x
        else:
            factor = S / float(rec.get("canvas_size", S))
            regions = {k: [v * factor for v in b] for k, b in rec["regions"].items()}
            x, y = x * factor, y * factor

            if self.augment:
                regions, (x, y) = self._augment_layout(regions, x, y)
                stab, phys = compute_targets(x, y, rec["region"], regions, self.ds_cfg, S)
            elif factor != 1.0:
                stab, phys = compute_targets(x, y, rec["region"], regions, self.ds_cfg, S)

            img = generate_synthetic_image(rec["object_name"], regions, S,
                                           augment=self.augment, rng=random,
                                           aug_cfg=self.aug_cfg)

        img_t = self.normalize(self.to_tensor(img))
        gx, gy = normalize_point(x, y, S)
        task_id = torch.tensor(int(rec["task_id"]), dtype=torch.long)
        if self.phrases is not None:
            phrase = self.phrases.pick(rec["object_name"], rec["task_name"], self.phrase_set,
                                       index=None if self.augment else idx, rng=random)
            task = torch.from_numpy(self.phrases.vector(phrase).copy())
        else:
            phrase, task = rec["task_name"], task_id

        return {
            "image":       img_t,
            "grasp_point": torch.tensor([gx, gy], dtype=torch.float32),
            "task_id":     task_id,
            "task":        task,
            "phrase":      phrase,
            "label":       torch.tensor(float(rec["label"]), dtype=torch.float32),
            "stability":   torch.tensor(stab, dtype=torch.float32),
            "physics":     torch.tensor(phys, dtype=torch.float32),
            "object_name": rec["object_name"],
            "region":      rec.get("region", "unknown"),
            "task_name":   rec["task_name"],
            "image_name":  rec["image"],
        }

    def _augment_layout(self, regions: dict, x: float, y: float):
        a = self.aug_cfg
        S = self.img_size
        ref_scale = S / float(self.ds_cfg["reference_size"])
        flip = random.random() < a.get("flip_prob", 0.0)
        lo, hi = a.get("scale", [1.0, 1.0])
        s = random.uniform(lo, hi)
        ms = a.get("max_shift", 0) * ref_scale
        shift = (random.uniform(-ms, ms), random.uniform(-ms, ms))
        s, shift = fit_transform(regions, [(x, y)], S, flip, s, shift)
        new_regions, pts = affine_layout(regions, [(x, y)], S, flip, s, shift)
        return new_regions, pts[0]


def _worker_init_fn(worker_id: int):
    seed = torch.initial_seed() % 2**32
    random.seed(seed)
    np.random.seed(seed)


def build_dataloaders(cfg: dict, data_dir: Optional[str] = None,
                      splits=("train", "val", "test"), verbose: bool = True,
                      phrase_set: Optional[str] = None) -> dict:
    """Returns {split: DataLoader}. `phrase_set` (text tasks) overrides the per-split default."""
    data_dir = data_dir or cfg["paths"]["data_dir"]
    train_cfg = cfg["training"]
    use_cuda = torch.cuda.is_available() and str(cfg["project"].get("device", "auto")) != "cpu"

    bank = PhraseBank(cfg) if uses_text(cfg) else None  # encode every phrase once
    loaders = {}
    for split in splits:
        ds = GraspDataset(os.path.join(data_dir, f"{split}.json"), cfg, split,
                          phrase_set=phrase_set, phrase_bank=bank)
        g = torch.Generator()
        g.manual_seed(int(cfg["project"]["seed"]))
        nw = int(train_cfg.get("num_workers", 0))
        loaders[split] = DataLoader(
            ds,
            batch_size=int(train_cfg["batch_size"]),
            shuffle=(split == "train"),
            num_workers=nw,
            pin_memory=bool(train_cfg.get("pin_memory", True)) and use_cuda,
            drop_last=(split == "train" and len(ds) > int(train_cfg["batch_size"])),
            worker_init_fn=_worker_init_fn,
            generator=g,
            persistent_workers=nw > 0,
        )

    if verbose:
        print("DataLoaders built:")
        for k, v in loaders.items():
            print(f"  {k:<5}: {len(v.dataset):6d} samples, {len(v):4d} batches")
    return loaders
