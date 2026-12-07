"""
Build a test set from your own photos, to measure how well the synthetic training
carries over to real images.

1. Put photos in one folder per object (names must match config.yaml objects):
       photos/mug/IMG_0001.jpg   photos/knife/IMG_0007.jpg   ...
2. Draw one box per object part (region) in each photo, labelled with the region
   name from config.yaml (mug: handle, body; knife: handle, blade; ...).
   Any box tool works. Two formats are read:
     • makesense.ai → Actions → Export annotations → "Single CSV file"
       (columns: label, x, y, width, height, image name, image width, image height)
     • a simple CSV with a header:   image,region,x1,y1,x2,y2
       where image is the path inside photos/, e.g. mug/IMG_0001.jpg
3. Build the records, then evaluate the trained checkpoints on them:
       python -m tools.real_photos --photos photos --annotations labels.csv --out data_real
       python run.py --stage eval --data_dir data_real --set dataset.image_root=photos

Candidates are sampled in every annotated part and a few on the background; each
photo's candidate set is scored for every task, with label 1 iff the point lies in
that task's correct part (exactly as for synthetic data). `--split 0.6,0.2,0.2`
splits by photo into train/val/test instead, for fine-tuning on real data.
`<out>/preview.png` shows the boxes and points: check it before trusting a number.
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import random
import sys
from collections import defaultdict

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from PIL import Image

from dataset.geometry import OUTSIDE, compute_targets, in_bbox, region_of, sample_point_in_region
from utils.common import load_config

IMAGE_EXT = (".jpg", ".jpeg", ".png", ".bmp", ".webp")


# ─────────────────────────────────────────────────────────────────────────────
# Reading photos and annotations
# ─────────────────────────────────────────────────────────────────────────────

def index_photos(photo_dir: str) -> dict:
    """{relative path: object name} for every image under photo_dir/<object>/."""
    out = {}
    for root, _, files in os.walk(photo_dir):
        for f in sorted(files):
            if f.lower().endswith(IMAGE_EXT):
                rel = os.path.relpath(os.path.join(root, f), photo_dir).replace(os.sep, "/")
                if "/" not in rel:
                    raise ValueError(f"{rel}: photos must be in a folder named after the object, "
                                     f"e.g. {photo_dir}/mug/{f}")
                out[rel] = rel.split("/")[0]
    if not out:
        raise ValueError(f"No images found under {photo_dir}")
    return out


def read_annotations(path: str, photos: dict) -> dict:
    """{relative path: {region: [x1, y1, x2, y2]}} from a makesense.ai or simple CSV."""
    by_name = defaultdict(list)
    for rel in photos:
        by_name[os.path.basename(rel)].append(rel)

    def resolve(name: str) -> str:
        name = name.strip().replace("\\", "/")
        if name in photos:
            return name
        hits = by_name.get(os.path.basename(name), [])
        if len(hits) == 1:
            return hits[0]
        if not hits:
            raise ValueError(f"Annotated image {name!r} not found in the photo folder")
        raise ValueError(f"Image name {name!r} is ambiguous ({hits}); use unique file names")

    boxes: dict = defaultdict(dict)
    with open(path, newline="") as f:
        rows = [r for r in csv.reader(f) if r and any(c.strip() for c in r)]
    if not rows:
        raise ValueError(f"{path} is empty")

    header = [c.strip().lower() for c in rows[0]]
    if {"image", "region", "x1", "y1", "x2", "y2"} <= set(header):          # simple format
        col = {k: header.index(k) for k in ("image", "region", "x1", "y1", "x2", "y2")}
        for r in rows[1:]:
            rel = resolve(r[col["image"]])
            box = [float(r[col[k]]) for k in ("x1", "y1", "x2", "y2")]
            _add_box(boxes, rel, r[col["region"]].strip(), box)
    else:                                                                    # makesense.ai
        start = 1 if header and header[0] in ("label_name", "label") else 0
        for r in rows[start:]:
            if len(r) < 6:
                raise ValueError(f"Unrecognised annotation row {r} — expected the makesense.ai "
                                 f"CSV export or a CSV with header image,region,x1,y1,x2,y2")
            label, x, y, w, h, name = r[0], *map(float, r[1:5]), r[5]
            _add_box(boxes, resolve(name), label.strip(), [x, y, x + w, y + h])
    return dict(boxes)


def _add_box(boxes: dict, rel: str, region: str, box: list):
    x1, y1, x2, y2 = box
    if not (x2 > x1 and y2 > y1):
        raise ValueError(f"{rel}/{region}: empty box {box}")
    if region in boxes[rel]:
        raise ValueError(f"{rel}: region {region!r} is annotated twice")
    # integer pixel boxes, so sampled integer points and box membership always agree
    boxes[rel][region] = [round(min(x1, x2)), round(min(y1, y2)),
                          round(max(x1, x2)), round(max(y1, y2))]


# ─────────────────────────────────────────────────────────────────────────────
# Building records
# ─────────────────────────────────────────────────────────────────────────────

def build_records(cfg: dict, photo_dir: str, annotations: dict, photos: dict,
                  points_per_region: int = 12, n_outside: int = 4, seed: int = 0) -> list:
    ds = cfg["dataset"]
    ref = int(ds["reference_size"])
    rng = random.Random(seed)
    records = []
    for rel in sorted(annotations):
        obj = photos[rel]
        if obj not in ds["objects"]:
            raise ValueError(f"{rel}: folder {obj!r} is not an object in config.yaml "
                             f"({sorted(ds['objects'])})")
        ocfg = ds["objects"][obj]
        regions = annotations[rel]
        unknown = set(regions) - set(ocfg["regions"])
        if unknown:
            raise ValueError(f"{rel}: unknown region(s) {sorted(unknown)} for {obj}; "
                             f"expected {sorted(ocfg['regions'])}")
        with Image.open(os.path.join(photo_dir, rel)) as im:
            w, h = im.size
        for name, (x1, y1, x2, y2) in regions.items():
            if x1 < 0 or y1 < 0 or x2 > w or y2 > h:
                raise ValueError(f"{rel}/{name}: box {regions[name]} lies outside the "
                                 f"{w}x{h} photo")

        # One candidate set per photo, scored for every task.
        cands, used = [], set()
        reject = lambda x, y: (x, y) in used  # noqa: E731
        for name in regions:
            for _ in range(points_per_region):
                p = sample_point_in_region(rng, name, regions, reject=reject)
                if p is not None:
                    used.add(p)
                    cands.append((p, name))
        for _ in range(n_outside):
            p = _sample_background(rng, regions, w, h, margin=0.02 * max(w, h), reject=reject)
            if p is not None:
                used.add(p)
                cands.append((p, OUTSIDE))

        # Stability / physics targets are computed in the square reference frame.
        sx, sy = ref / w, ref / h
        ref_regions = {k: [b[0] * sx, b[1] * sy, b[2] * sx, b[3] * sy] for k, b in regions.items()}
        for (x, y), region in cands:
            assert region_of(x, y, regions) == region
            stab, phys = compute_targets(x * sx, y * sy, region, ref_regions, ds, ref)
            for task, tcfg in ocfg["tasks"].items():
                records.append({
                    "object_name": obj, "image": rel, "image_variant": 0, "source": "real",
                    "task_name": task, "task_id": int(tcfg["task_id"]),
                    "action": tcfg["action"], "region": region,
                    "label": int(region == tcfg["correct_region"]),
                    "grasp_x": int(x), "grasp_y": int(y),
                    "image_width": w, "image_height": h,
                    "stability_score": round(stab, 4), "physics_score": round(phys, 4),
                    "regions": regions,
                })
    return records


def _sample_background(rng, regions, w, h, margin, reject, max_tries=5000):
    """Point in the w×h photo at least `margin` px away from every annotated box."""
    grown = [[b[0] - margin, b[1] - margin, b[2] + margin, b[3] + margin]
             for b in regions.values()]
    for _ in range(max_tries):
        x, y = rng.randint(0, w - 1), rng.randint(0, h - 1)
        if not any(in_bbox(x, y, b) for b in grown) and not reject(x, y):
            return x, y
    return None


def split_by_photo(records: list, fractions, seed: int = 0) -> dict:
    """Whole photos go to one split, so no photo is in two splits."""
    if fractions is None:
        return {"test": records}
    by_obj = defaultdict(list)
    for img in sorted({r["image"] for r in records}):
        by_obj[img.split("/")[0]].append(img)
    rng = random.Random(seed)
    assign = {}
    for imgs in by_obj.values():
        rng.shuffle(imgs)
        n_tr = round(fractions[0] * len(imgs))
        n_va = round(fractions[1] * len(imgs))
        for i, img in enumerate(imgs):
            assign[img] = "train" if i < n_tr else "val" if i < n_tr + n_va else "test"
    out = {"train": [], "val": [], "test": []}
    for r in records:
        out[assign[r["image"]]].append(r)
    return out


def save_preview(records: list, photo_dir: str, path: str, max_photos: int = 24) -> None:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.patches as patches
    import matplotlib.pyplot as plt

    first_task = {}
    for r in records:
        first_task.setdefault(r["image"], r["task_name"])
    imgs = sorted(first_task)[:max_photos]
    cols = min(6, len(imgs))
    rows = (len(imgs) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(3 * cols, 3 * rows), squeeze=False)
    for ax in axes.flat:
        ax.set_axis_off()
    for ax, img in zip(axes.flat, imgs):
        recs = [r for r in records if r["image"] == img and r["task_name"] == first_task[img]]
        with Image.open(os.path.join(photo_dir, img)) as im:
            ax.imshow(im.convert("RGB"))
        for name, (x1, y1, x2, y2) in recs[0]["regions"].items():
            ax.add_patch(patches.Rectangle((x1, y1), x2 - x1, y2 - y1, fill=False, lw=1.5,
                                           ec="yellow"))
            ax.text(x1, y1, name, color="yellow", fontsize=7, va="bottom")
        ax.scatter([r["grasp_x"] for r in recs], [r["grasp_y"] for r in recs], s=10,
                   c=["lime" if r["label"] else "red" for r in recs], edgecolors="black",
                   linewidths=0.3)
        ax.set_title(f"{img} ({first_task[img]})", fontsize=7)
    fig.suptitle("Real photos — green: correct grasp for the task, red: wrong", fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def build_real_dataset(cfg: dict, photo_dir: str, annotation_path: str, out_dir: str,
                       points_per_region: int = 12, n_outside: int = 4, split=None,
                       seed: int = 0, preview: bool = True) -> dict:
    photos = index_photos(photo_dir)
    annotations = read_annotations(annotation_path, photos)
    records = build_records(cfg, photo_dir, annotations, photos, points_per_region,
                            n_outside, seed)
    splits = split_by_photo(records, split, seed)
    os.makedirs(out_dir, exist_ok=True)
    for name, recs in splits.items():
        with open(os.path.join(out_dir, f"{name}.json"), "w") as f:
            json.dump(recs, f)
    meta = {
        "source": "real photos",
        "photo_dir": os.path.abspath(photo_dir),
        "annotations": os.path.abspath(annotation_path),
        "photos": len(annotations),
        "unannotated_photos": sorted(set(photos) - set(annotations)),
        "per_object": {o: sum(1 for p in annotations if photos[p] == o)
                       for o in sorted(set(photos.values()))},
        "splits": {k: len(v) for k, v in splits.items()},
        "positive_rate": round(sum(r["label"] for r in records) / max(len(records), 1), 3),
    }
    with open(os.path.join(out_dir, "metadata.json"), "w") as f:
        json.dump(meta, f, indent=2)
    if preview and records:
        save_preview(records, photo_dir, os.path.join(out_dir, "preview.png"))
    return meta


def main(argv=None):
    p = argparse.ArgumentParser(description="Build a grasp test set from annotated photos")
    p.add_argument("--photos", required=True, help="folder with one sub-folder per object")
    p.add_argument("--annotations", required=True, help="makesense.ai CSV or image,region,x1,y1,x2,y2 CSV")
    p.add_argument("--out", default="data_real")
    p.add_argument("--config", default="config/config.yaml")
    p.add_argument("--points_per_region", type=int, default=12)
    p.add_argument("--outside", type=int, default=4, help="background candidates per photo")
    p.add_argument("--split", default=None,
                   help='"train,val,test" fractions by photo, e.g. 0.6,0.2,0.2 (default: all test)')
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)
    split = [float(v) for v in a.split.split(",")] if a.split else None
    if split is not None and (len(split) != 3 or abs(sum(split) - 1) > 1e-6):
        p.error("--split needs three fractions that sum to 1")
    meta = build_real_dataset(load_config(a.config), a.photos, a.annotations, a.out,
                              a.points_per_region, a.outside, split, a.seed)
    print(json.dumps(meta, indent=2))
    if meta["unannotated_photos"]:
        print(f"\n[warn] {len(meta['unannotated_photos'])} photo(s) have no boxes and were skipped")
    print(f"\nCheck {a.out}/preview.png, then evaluate:\n"
          f"  python run.py --stage eval --data_dir {a.out} --set dataset.image_root={a.photos}")


if __name__ == "__main__":
    main()
