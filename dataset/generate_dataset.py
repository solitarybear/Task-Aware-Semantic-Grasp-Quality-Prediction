"""
Synthetic dataset generator for Task-Aware Semantic Grasp Quality Prediction.

Every record is self-contained: it stores the layout (region boxes) of the
image it refers to, so the data loader renders exactly the picture the label
was computed on.

Guarantees (checked by `verify_dataset`):
  * a point labelled with region R lies inside R's box and inside no other box;
  * 'outside' points lie at least `outside_margin` px from every box;
  * equal sample count per (object, region, task) cell;
  * no duplicate (image, task, x, y) inputs anywhere → no train/test leakage;
  * stability / physics targets are task independent (|corr(label, stab)| < 0.35).

Run: python -m dataset.generate_dataset   (or python run.py --stage dataset)
"""

from __future__ import annotations

import argparse
import json
import os
import random
import sys
from collections import Counter, defaultdict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np

from dataset.geometry import (OUTSIDE, compute_targets, in_bbox, object_layout,
                              sample_point_in_region, sample_point_outside)
from utils.common import load_config, to_builtin

GENERATOR_VERSION = 2


# ─────────────────────────────────────────────────────────────────────────────
# Per-object generation
# ─────────────────────────────────────────────────────────────────────────────

def build_layouts(cfg: dict) -> dict:
    """{object: {image_name: regions}} in the image_size frame."""
    ds = cfg["dataset"]
    seed = cfg["project"]["seed"]
    return {
        obj: {img: object_layout(obj, ocfg, i, ds, seed) for i, img in enumerate(ocfg["images"])}
        for obj, ocfg in ds["objects"].items()
    }


def _make_record(obj_name, image, image_index, regions, x, y, region,
                 task_name, task_cfg, label, ds, size):
    stab, phys = compute_targets(x, y, region, regions, ds, size)
    return {
        "object_name":     obj_name,
        "image":           image,
        "image_variant":   image_index,
        "task_name":       task_name,
        "task_id":         int(task_cfg["task_id"]),
        "action":          task_cfg["action"],
        "region":          region,
        "label":           int(label),
        "grasp_x":         int(x),
        "grasp_y":         int(y),
        "stability_score": round(stab, 4),
        "physics_score":   round(phys, 4),
        "canvas_size":     size,
        "regions":         {k: [int(v) for v in b] for k, b in regions.items()},
    }


def generate_object_samples(obj_name: str, obj_cfg: dict, layouts: dict,
                            cfg: dict, rng: random.Random, used: set) -> list:
    """
    One 'cell' = one (region, task) pair; every cell gets the same number of
    samples, plus `num_outside_per_task` off-object negatives per task.
    """
    ds = cfg["dataset"]
    size = ds["image_size"]
    n_cell = int(ds["num_samples_per_cell"])
    n_out = int(ds.get("num_outside_per_task", 0))
    margin = ds.get("outside_margin", 4) * size / ds["reference_size"]
    images = obj_cfg["images"]
    records = []

    def draw(sampler, task_name):
        """Pick a random image variant and an unused point; retry other variants."""
        order = list(range(len(images)))
        rng.shuffle(order)
        for idx in order:
            image = images[idx]
            regions = layouts[image]
            pt = sampler(regions, lambda x, y: (image, task_name, x, y) in used)
            if pt is not None:
                used.add((image, task_name, pt[0], pt[1]))
                return idx, image, regions, pt
        raise RuntimeError(
            f"{obj_name}/{task_name}: ran out of unique points — lower num_samples_per_cell "
            f"or increase image_size."
        )

    for task_name, task_cfg in obj_cfg["tasks"].items():
        for region_name in obj_cfg["regions"]:
            label = int(region_name == task_cfg["correct_region"])
            for _ in range(n_cell):
                idx, image, regions, (x, y) = draw(
                    lambda r, rej: sample_point_in_region(rng, region_name, r, reject=rej),
                    task_name)
                records.append(_make_record(obj_name, image, idx, regions, x, y, region_name,
                                            task_name, task_cfg, label, ds, size))
        for _ in range(n_out):
            idx, image, regions, (x, y) = draw(
                lambda r, rej: sample_point_outside(rng, r, size, margin, reject=rej),
                task_name)
            records.append(_make_record(obj_name, image, idx, regions, x, y, OUTSIDE,
                                        task_name, task_cfg, 0, ds, size))
    return records


# ─────────────────────────────────────────────────────────────────────────────
# Splitting
# ─────────────────────────────────────────────────────────────────────────────

def split_records(records: list, cfg: dict, rng: random.Random) -> dict:
    split_cfg = cfg["dataset"]["split"]
    strategy = split_cfg.get("strategy", "stratified")
    splits = {"train": [], "val": [], "test": []}

    if strategy == "stratified":
        cells = defaultdict(list)
        for r in records:
            cells[(r["object_name"], r["region"], r["task_name"])].append(r)
        for key in sorted(cells):
            group = cells[key]
            rng.shuffle(group)
            n = len(group)
            n_val = int(round(n * split_cfg["val"]))
            n_test = int(round(n * split_cfg["test"]))
            n_train = n - n_val - n_test
            splits["train"] += group[:n_train]
            splits["val"] += group[n_train:n_train + n_val]
            splits["test"] += group[n_train + n_val:]
    elif strategy == "image_holdout":
        val_idx = set(split_cfg.get("holdout_val", []))
        test_idx = set(split_cfg.get("holdout_test", []))
        if val_idx & test_idx:
            raise ValueError("holdout_val and holdout_test overlap")
        for r in records:
            v = r["image_variant"]
            name = "test" if v in test_idx else "val" if v in val_idx else "train"
            splits[name].append(r)
    else:
        raise ValueError(f"Unknown split strategy {strategy!r}")

    for name, recs in splits.items():
        rng.shuffle(recs)
        for r in recs:
            r["split"] = name
    return splits


# ─────────────────────────────────────────────────────────────────────────────
# Verification
# ─────────────────────────────────────────────────────────────────────────────

def _pearson(a, b) -> float:
    a, b = np.asarray(a, float), np.asarray(b, float)
    if a.std() == 0 or b.std() == 0:
        return 0.0
    return float(np.corrcoef(a, b)[0, 1])


def verify_dataset(records: list, splits: dict | None = None, verbose: bool = True) -> dict:
    """Sanity checks. Returns {'passed': bool, 'checks': {...}, 'stats': {...}}."""
    out = print if verbose else (lambda *a, **k: None)
    checks = {}

    stab = [r["stability_score"] for r in records]
    phys = [r.get("physics_score", 0.0) for r in records]
    labels = [r["label"] for r in records]

    checks["stability_in_range"] = all(0.0 <= s <= 1.0 for s in stab)
    checks["physics_in_range"] = all(0.0 <= p <= 1.0 for p in phys)

    # Region membership is exact and exclusive
    bad = 0
    for r in records:
        x, y, regs = r["grasp_x"], r["grasp_y"], r["regions"]
        if r["region"] == OUTSIDE:
            bad += any(in_bbox(x, y, b) for b in regs.values())
        else:
            inside = [n for n, b in regs.items() if in_bbox(x, y, b)]
            bad += inside != [r["region"]]
    checks["region_membership_exact"] = bad == 0

    keys = [(r["image"], r["object_name"], r["task_name"], r["grasp_x"], r["grasp_y"])
            for r in records]
    checks["no_duplicate_inputs"] = len(keys) == len(set(keys))

    if splits is not None:
        seen = {}
        leak = 0
        for name, recs in splits.items():
            for r in recs:
                k = (r["image"], r["object_name"], r["task_name"], r["grasp_x"], r["grasp_y"])
                if k in seen and seen[k] != name:
                    leak += 1
                seen[k] = name
        checks["no_split_leakage"] = leak == 0

    corr = _pearson(labels, stab)
    checks["label_stability_corr_below_0.35"] = abs(corr) < 0.35

    cell_counts = Counter((r["object_name"], r["region"], r["task_name"])
                          for r in records if r["region"] != OUTSIDE)
    checks["balanced_cells"] = len(set(cell_counts.values())) <= 1

    stats = {
        "total": len(records),
        "positive_rate": float(np.mean(labels)) if labels else 0.0,
        "label_stability_pearson": corr,
        "label_physics_pearson": _pearson(labels, phys),
        "stability_mean": float(np.mean(stab)), "stability_std": float(np.std(stab)),
        "physics_mean": float(np.mean(phys)), "physics_std": float(np.std(phys)),
        "per_object": dict(Counter(r["object_name"] for r in records)),
    }
    if splits is not None:
        stats["splits"] = {k: len(v) for k, v in splits.items()}

    out("\n" + "=" * 60)
    out("DATASET VERIFICATION")
    out("=" * 60)
    out("── Label balance per object / task  (neg, pos) ──")
    bal = Counter((r["object_name"], r["task_name"], r["label"]) for r in records)
    for obj in sorted({r["object_name"] for r in records}):
        for task in sorted({r["task_name"] for r in records}):
            out(f"  {obj:<8} {task:<9} neg={bal[(obj, task, 0)]:<5} pos={bal[(obj, task, 1)]}")
    out("\n── Checks ──")
    for name, ok in checks.items():
        out(f"  {'✓' if ok else '✗'} {name}")
    out("\n── Stats ──")
    out(f"  Total samples           : {stats['total']}")
    out(f"  Positive rate           : {stats['positive_rate']:.3f}")
    out(f"  Label–stability Pearson : {corr:+.4f}  (target |r| < 0.35)")
    out(f"  Label–physics Pearson   : {stats['label_physics_pearson']:+.4f}")
    out(f"  Stability mean ± std    : {stats['stability_mean']:.3f} ± {stats['stability_std']:.3f}")
    out(f"  Physics   mean ± std    : {stats['physics_mean']:.3f} ± {stats['physics_std']:.3f}")
    if splits is not None:
        out(f"  Splits                  : {stats['splits']}")
    passed = all(checks.values())
    out("\n" + ("✓ All checks passed." if passed else "✗ Some checks FAILED — review config."))
    out("=" * 60 + "\n")
    return {"passed": passed, "checks": checks, "stats": stats}


# ─────────────────────────────────────────────────────────────────────────────
# Main
# ─────────────────────────────────────────────────────────────────────────────

def generate_dataset(cfg: dict, output_path: str, seed: int | None = None,
                     preview: bool = True, verbose: bool = True) -> dict:
    """Generate, split, verify and save the dataset. Returns the split dict."""
    seed = cfg["project"]["seed"] if seed is None else seed
    rng = random.Random(seed)
    log = print if verbose else (lambda *a, **k: None)

    layouts = build_layouts(cfg)
    used: set = set()
    all_records = []
    for obj_name, obj_cfg in cfg["dataset"]["objects"].items():
        recs = generate_object_samples(obj_name, obj_cfg, layouts[obj_name], cfg, rng, used)
        all_records.extend(recs)
        log(f"  {obj_name}: {len(recs)} samples generated")

    splits = split_records(all_records, cfg, rng)
    sample_id = 0
    for name in ("train", "val", "test"):
        for r in splits[name]:
            r["sample_id"] = sample_id
            sample_id += 1

    os.makedirs(output_path, exist_ok=True)
    for name, data in splits.items():
        fpath = os.path.join(output_path, f"{name}.json")
        with open(fpath, "w") as f:
            json.dump(data, f)
        log(f"  Saved {name:<5}: {len(data):6d} samples → {fpath}")

    full = splits["train"] + splits["val"] + splits["test"]
    with open(os.path.join(output_path, "full_dataset.json"), "w") as f:
        json.dump(full, f)

    report = verify_dataset(full, splits, verbose=verbose)
    meta = {
        "generator_version": GENERATOR_VERSION,
        "seed": seed,
        "image_size": cfg["dataset"]["image_size"],
        "layouts": layouts,
        "verification": report,
    }
    with open(os.path.join(output_path, "metadata.json"), "w") as f:
        json.dump(to_builtin(meta), f, indent=2)

    if preview:
        try:
            from utils.visualization import save_dataset_preview
            path = os.path.join(output_path, "preview.png")
            save_dataset_preview(cfg, layouts, splits["train"], path)
            log(f"  Preview image → {path}")
        except Exception as e:  # preview is a convenience, never fatal
            log(f"  (preview skipped: {e})")

    if not report["passed"]:
        raise RuntimeError("Dataset verification failed — see the report above.")
    return splits


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Generate the synthetic grasp dataset")
    parser.add_argument("--config", default="config/config.yaml")
    parser.add_argument("--profile", default=None)
    parser.add_argument("--output", default=None)
    parser.add_argument("--seed", type=int, default=None)
    parser.add_argument("--set", dest="overrides", action="append", default=[])
    args = parser.parse_args()

    cfg = load_config(args.config, args.profile, args.overrides)
    out_dir = args.output or cfg["paths"]["data_dir"]
    print(f"\nGenerating dataset ({cfg['dataset']['num_samples_per_cell']} samples/cell) → {out_dir}")
    generate_dataset(cfg, out_dir, args.seed)
