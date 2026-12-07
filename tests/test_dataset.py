import json
import os
import random

import numpy as np
import pytest

from dataset.generate_dataset import build_layouts, generate_dataset, verify_dataset
from dataset.geometry import (OUTSIDE, affine_layout, compute_stability, in_bbox,
                              object_layout, physics_score, region_of)
from dataset.render import region_color
from utils.common import load_config, task_vocabulary


def test_config_validation_rejects_bad_region(cfg):
    from utils.common import validate_config
    cfg["dataset"]["objects"]["mug"]["tasks"]["use"]["correct_region"] = "spout"
    with pytest.raises(ValueError, match="correct_region"):
        validate_config(cfg)


def test_task_vocabulary(cfg):
    assert task_vocabulary(cfg) == {"use": 0, "handover": 1}


def test_first_layout_is_configured_boxes(cfg):
    cfg["dataset"]["image_size"] = cfg["dataset"]["reference_size"]
    mug = cfg["dataset"]["objects"]["mug"]
    assert object_layout("mug", mug, 0, cfg["dataset"], 42) == mug["regions"]


def test_layout_variants_are_deterministic_and_on_canvas(cfg):
    a = build_layouts(cfg)
    b = build_layouts(cfg)
    assert a == b
    size = cfg["dataset"]["image_size"]
    for obj, imgs in a.items():
        assert len({json.dumps(r, sort_keys=True) for r in imgs.values()}) > 1, obj
        for regions in imgs.values():
            for x1, y1, x2, y2 in regions.values():
                assert 0 <= x1 < x2 <= size - 1 and 0 <= y1 < y2 <= size - 1


def test_affine_layout_keeps_point_in_its_region():
    regions = {"a": [10, 10, 40, 40], "b": [41, 10, 90, 30]}
    rng = random.Random(0)
    for _ in range(200):
        x, y = rng.uniform(11, 39), rng.uniform(11, 39)
        flip = rng.random() < 0.5
        s = rng.uniform(0.8, 1.2)
        new_r, [(nx, ny)] = affine_layout(regions, [(x, y)], 100, flip, s, (rng.uniform(-5, 5), 0))
        assert region_of(nx, ny, new_r) == "a"


def test_stability_is_task_independent_and_bounded():
    pri = {"handle": 0.85, "outside": 0.5}
    s = compute_stability(100, 100, "handle", pri, 224)
    assert 0.0 <= s <= 1.0
    assert compute_stability(0, 0, "outside", pri, 224) < s


def test_physics_score_properties():
    regions = {"handle": [95, 72, 126, 208], "head": [33, 16, 187, 74]}
    cfg = {"region_density": {"handle": 1.0, "head": 3.0}, "gripper_max_aperture": 60}
    assert physics_score(5, 5, OUTSIDE, regions, cfg) == 0.0
    centre = physics_score(110, 140, "handle", regions, cfg)
    border = physics_score(95, 140, "handle", regions, cfg)
    assert 0.0 < border < centre <= 1.0
    # heavy head pulls the centre of mass up → grasping the handle near the head is better
    near_head = physics_score(110, 90, "handle", regions, cfg)
    far_end = physics_score(110, 200, "handle", regions, cfg)
    assert near_head > far_end


def test_generated_dataset_is_consistent(tiny_data):
    d = tiny_data["paths"]["data_dir"]
    splits = {s: json.load(open(os.path.join(d, f"{s}.json"))) for s in ("train", "val", "test")}
    full = [r for s in splits.values() for r in s]
    report = verify_dataset(full, splits, verbose=False)
    assert report["passed"], report["checks"]

    cfg = tiny_data
    n_obj = len(cfg["dataset"]["objects"])
    expected = n_obj * (2 * 2 * 6 + 2 * 2)
    assert len(full) == expected
    for r in full:
        ocfg = cfg["dataset"]["objects"][r["object_name"]]
        correct = ocfg["tasks"][r["task_name"]]["correct_region"]
        assert r["label"] == int(r["region"] == correct)
        assert r["split"] in splits
    meta = json.load(open(os.path.join(d, "metadata.json")))
    assert meta["verification"]["passed"]


def test_generation_is_reproducible(tiny_cfg, tmp_path):
    a = generate_dataset(tiny_cfg, str(tmp_path / "a"), preview=False, verbose=False)
    b = generate_dataset(tiny_cfg, str(tmp_path / "b"), preview=False, verbose=False)
    assert a == b


def test_image_holdout_split(tiny_cfg, tmp_path):
    tiny_cfg["dataset"]["split"]["strategy"] = "image_holdout"
    splits = generate_dataset(tiny_cfg, str(tmp_path / "h"), preview=False, verbose=False)
    assert {r["image_variant"] for r in splits["test"]} == {4}
    assert {r["image_variant"] for r in splits["val"]} == {3}
    assert {r["image_variant"] for r in splits["train"]} <= {0, 1, 2}


def test_rendered_pixel_at_grasp_point_matches_region(tiny_data):
    """The model can only learn if the picture shows the region the label talks about."""
    from dataset.render import BACKGROUND, generate_synthetic_image
    d = tiny_data["paths"]["data_dir"]
    recs = json.load(open(os.path.join(d, "train.json")))
    size = tiny_data["dataset"]["image_size"]
    checked = 0
    for r in recs:
        x, y = r["grasp_x"], r["grasp_y"]
        if r["region"] != OUTSIDE:
            x1, y1, x2, y2 = r["regions"][r["region"]]
            if min(x - x1, x2 - x, y - y1, y2 - y) < 2:   # skip the drawn outline
                continue
        img = np.asarray(generate_synthetic_image(r["object_name"], r["regions"], size))
        expected = BACKGROUND if r["region"] == OUTSIDE else region_color(r["object_name"],
                                                                           r["region"])
        assert tuple(img[y, x]) == tuple(expected), r
        checked += 1
    assert checked > 20


def test_dataset_items_and_augmentation(tiny_data):
    import torch
    from dataset.dataloader import GraspDataset
    d = tiny_data["paths"]["data_dir"]
    size = tiny_data["dataset"]["image_size"]
    ds = GraspDataset(os.path.join(d, "train.json"), tiny_data, "train")
    assert ds.augment
    for i in range(len(ds)):
        item = ds[i]
        assert item["image"].shape == (3, size, size)
        assert torch.all(item["grasp_point"].abs() <= 1.0)
        assert 0.0 <= item["stability"].item() <= 1.0
        assert 0.0 <= item["physics"].item() <= 1.0
        if item["region"] == OUTSIDE:
            assert item["physics"].item() == 0.0

    ev = GraspDataset(os.path.join(d, "val.json"), tiny_data, "val")
    rec = ev.records[0]
    item = ev[0]
    assert item["stability"].item() == pytest.approx(rec["stability_score"], abs=1e-6)
    assert item["label"].item() == rec["label"]


def test_augmented_point_stays_in_labelled_region(tiny_data):
    """Geometric augmentation must move the grasp point together with the object."""
    from dataset.dataloader import GraspDataset
    d = tiny_data["paths"]["data_dir"]
    ds = GraspDataset(os.path.join(d, "train.json"), tiny_data, "train")
    random.seed(0)
    for rec in ds.records:
        if rec["region"] == OUTSIDE:
            continue
        for _ in range(5):
            regions, (x, y) = ds._augment_layout(
                {k: [float(v) for v in b] for k, b in rec["regions"].items()},
                float(rec["grasp_x"]), float(rec["grasp_y"]))
            assert in_bbox(x, y, regions[rec["region"]])


def test_legacy_records_without_layout_are_rejected(tiny_cfg, tmp_path):
    from dataset.dataloader import GraspDataset
    legacy = [{"object_name": "mug", "image": "mug_1.jpg", "grasp_x": 10, "grasp_y": 10,
               "task_id": 0, "task_name": "use", "label": 1, "region": "handle",
               "stability_score": 0.5}]
    with pytest.raises(ValueError, match="older generator"):
        GraspDataset(legacy, tiny_cfg, "train")


def test_real_image_support(tiny_cfg, tmp_path):
    from PIL import Image
    from dataset.dataloader import GraspDataset
    img_dir = tmp_path / "imgs"
    img_dir.mkdir()
    Image.new("RGB", (320, 160), (10, 200, 10)).save(img_dir / "mug_1.jpg")
    tiny_cfg["dataset"]["image_root"] = str(img_dir)
    rec = {"object_name": "mug", "image": "mug_1.jpg", "grasp_x": 160, "grasp_y": 80,
           "image_width": 320, "image_height": 160, "task_id": 0, "task_name": "use",
           "label": 1, "region": "handle", "stability_score": 0.7}
    item = GraspDataset([rec], tiny_cfg, "val")[0]
    size = tiny_cfg["dataset"]["image_size"]
    assert item["image"].shape == (3, size, size)
    assert item["grasp_point"].tolist() == pytest.approx([1 / size, 1 / size], abs=1e-6)
    assert item["physics"].item() == pytest.approx(0.7)   # falls back to stability
