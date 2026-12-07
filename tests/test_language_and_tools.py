"""Natural-language tasks, the real-photo tool, MLflow logging and README figures."""

import csv
import os

import numpy as np
import pytest
import torch

from models.language import HashingEncoder, PhraseBank, phrase_pool, validate_language


def _text_cfg(cfg):
    cfg["model"]["task_encoder"] = "text"
    cfg["language"]["encoder"] = "hashing"   # no download in tests / CI
    cfg["language"]["hashing_dim"] = 64
    return cfg


# ─────────────────────────────────────────────────────────────────────────────
# Language
# ─────────────────────────────────────────────────────────────────────────────

def test_hashing_encoder_is_deterministic_and_normalised():
    enc = HashingEncoder(64)
    a = enc.encode(["pass it to someone", "pour from it", "pass it to someone"])
    assert a.shape == (3, 64) and a.dtype == np.float32
    assert np.allclose(np.linalg.norm(a, axis=1), 1.0, atol=1e-5)
    assert np.allclose(a[0], a[2]) and not np.allclose(a[0], a[1])


def test_config_phrases_are_valid_and_disjoint(cfg):
    validate_language(_text_cfg(cfg))
    for obj, ocfg in cfg["dataset"]["objects"].items():
        for task in ocfg["tasks"]:
            seen = phrase_pool(cfg, obj, task, "seen")
            unseen = phrase_pool(cfg, obj, task, "unseen")
            assert seen and unseen and not set(seen) & set(unseen)
            assert all("{" not in p for p in seen + unseen)     # {object} filled in


def test_validation_rejects_a_phrase_in_both_sets(cfg):
    cfg = _text_cfg(cfg)
    cfg["language"]["phrases"]["use"]["unseen"].append(cfg["language"]["phrases"]["use"]["seen"][0])
    with pytest.raises(ValueError, match="both seen and unseen"):
        validate_language(cfg)


def test_text_dataset_uses_seen_for_training_and_unseen_for_test(tiny_data):
    from dataset.dataloader import GraspDataset
    cfg = _text_cfg(tiny_data)
    d = cfg["paths"]["data_dir"]
    bank = PhraseBank(cfg)
    for split, phrase_set in (("train", "seen"), ("val", "seen"), ("test", "unseen")):
        ds = GraspDataset(os.path.join(d, f"{split}.json"), cfg, split, phrase_bank=bank)
        for i in range(min(len(ds), 12)):
            item = ds[i]
            assert item["task"].shape == (64,) and item["task"].dtype == torch.float32
            rec = ds.records[i]
            assert item["phrase"] in phrase_pool(cfg, rec["object_name"], rec["task_name"],
                                                 phrase_set)
    # evaluation can ask for the other phrase set explicitly
    ds = GraspDataset(os.path.join(d, "test.json"), cfg, "test", phrase_set="seen")
    rec = ds.records[0]
    assert ds[0]["phrase"] in phrase_pool(cfg, rec["object_name"], rec["task_name"], "seen")


def test_text_model_forward(tiny_cfg):
    from models import build_model
    cfg = _text_cfg(tiny_cfg)
    model = build_model(cfg, "physics", pretrained=False)
    out = model(torch.randn(3, 3, 64, 64), torch.randn(3, 64), torch.zeros(3, 2))
    assert out["logit_cls"].shape == (3, 1) and out["pred_physics"].shape == (3, 1)


def test_text_pipeline_end_to_end(tiny_data):
    from PIL import Image

    from dataset.dataloader import build_dataloaders
    from evaluate.evaluate import run_evaluation
    from inference.inference import GraspPredictor
    from losses.losses import build_loss
    from models import build_model
    from train.trainer import Trainer

    cfg = _text_cfg(tiny_data)
    loaders = build_dataloaders(cfg, verbose=False)
    Trainer(build_model(cfg, "baseline"), build_loss(cfg, "baseline"), loaders, cfg,
            model_name="baseline", console=False).fit()

    results = run_evaluation(cfg, models=("baseline",))
    assert set(results) == {"baseline@seen", "baseline@unseen"}
    unseen_phrases = {k[len("phrase_acc_"):] for k in results["baseline@unseen"]["phrase"]}
    assert unseen_phrases and all(
        any(p in phrase_pool(cfg, o, t, "unseen") for o in cfg["dataset"]["objects"]
            for t in ("use", "handover")) for p in unseen_phrases)

    pred = GraspPredictor(os.path.join(cfg["paths"]["checkpoint_dir"], "baseline",
                                       "best_model.pt"))
    img = Image.new("RGB", (100, 80), (200, 100, 50))
    by_name = pred.score(img, [(10, 10), (50, 40)], "use")              # task name → canonical
    free = pred.score(img, [(10, 10), (50, 40)], "take a sip from this")  # never-seen sentence
    assert len(by_name) == len(free) == 2
    hm = pred.heatmap(img, "lend it to your neighbour", step=8)
    size = cfg["dataset"]["image_size"]
    assert hm.shape == (size // 8, size // 8) and 0 <= hm.min() <= hm.max() <= 1


# ─────────────────────────────────────────────────────────────────────────────
# Real-photo tool
# ─────────────────────────────────────────────────────────────────────────────

def _fake_photos(cfg, root, size=(240, 150)):
    """Rendered objects saved as non-square JPEGs + their part boxes in photo pixels."""
    from dataset.geometry import object_layout
    from dataset.render import generate_synthetic_image
    ds = cfg["dataset"]
    S = ds["image_size"]
    boxes = []
    for obj in ("mug", "hammer"):
        os.makedirs(root / "photos" / obj, exist_ok=True)
        regions = object_layout(obj, ds["objects"][obj], 0, ds, 0)
        name = f"{obj}_a.jpg"
        generate_synthetic_image(obj, regions, S).resize(size).save(root / "photos" / obj / name)
        fx, fy = size[0] / S, size[1] / S
        for r, (x1, y1, x2, y2) in regions.items():
            boxes.append((obj, name, r, x1 * fx, y1 * fy, x2 * fx, y2 * fy))
    return boxes


@pytest.mark.parametrize("fmt", ["makesense", "simple"])
def test_real_photo_records(tiny_cfg, tmp_path, fmt):
    from dataset.dataloader import GraspDataset
    from dataset.geometry import in_bbox
    from tools.real_photos import build_real_dataset

    boxes = _fake_photos(tiny_cfg, tmp_path)
    ann = tmp_path / "labels.csv"
    with open(ann, "w", newline="") as f:
        w = csv.writer(f)
        if fmt == "simple":
            w.writerow(["image", "region", "x1", "y1", "x2", "y2"])
            for obj, name, r, x1, y1, x2, y2 in boxes:
                w.writerow([f"{obj}/{name}", r, x1, y1, x2, y2])
        else:
            for obj, name, r, x1, y1, x2, y2 in boxes:
                w.writerow([r, x1, y1, x2 - x1, y2 - y1, name, 240, 150])

    out = tmp_path / "data_real"
    meta = build_real_dataset(tiny_cfg, str(tmp_path / "photos"), str(ann), str(out),
                              points_per_region=5, n_outside=3)
    assert meta["photos"] == 2 and meta["splits"]["test"] > 0
    assert os.path.exists(out / "preview.png")

    import json
    recs = json.load(open(out / "test.json"))
    objs = tiny_cfg["dataset"]["objects"]
    for r in recs:
        correct = objs[r["object_name"]]["tasks"][r["task_name"]]["correct_region"]
        assert r["label"] == int(r["region"] == correct)
        if r["region"] != "outside":
            assert in_bbox(r["grasp_x"], r["grasp_y"], r["regions"][r["region"]])
        assert 0 <= r["grasp_x"] < 240 and 0 <= r["grasp_y"] < 150

    with pytest.raises(ValueError, match="image_root"):
        GraspDataset(str(out / "test.json"), tiny_cfg, "test")
    tiny_cfg["dataset"]["image_root"] = str(tmp_path / "photos")
    item = GraspDataset(str(out / "test.json"), tiny_cfg, "test")[0]
    assert item["image"].shape[1:] == (tiny_cfg["dataset"]["image_size"],) * 2
    assert item["grasp_point"].abs().max() <= 1


def test_real_photo_split_keeps_photos_apart(tiny_cfg, tmp_path):
    from tools.real_photos import split_by_photo
    recs = [{"image": f"mug/{i}.jpg"} for i in range(10) for _ in range(4)]
    s = split_by_photo(recs, [0.6, 0.2, 0.2])
    imgs = {k: {r["image"] for r in v} for k, v in s.items()}
    assert not (imgs["train"] & imgs["val"] or imgs["train"] & imgs["test"]
                or imgs["val"] & imgs["test"])
    assert sum(len(v) for v in s.values()) == len(recs)


# ─────────────────────────────────────────────────────────────────────────────
# MLflow
# ─────────────────────────────────────────────────────────────────────────────

def test_mlflow_logging(tmp_path, monkeypatch):
    mlflow = pytest.importorskip("mlflow")
    from utils.logger import TrainingLogger
    monkeypatch.chdir(tmp_path)
    uri = f"sqlite:///{tmp_path / 'mlruns.db'}"
    lg = TrainingLogger(str(tmp_path / "runs"), "unit", use_tensorboard=False, console=False,
                        tracking={"mlflow": True, "mlflow_uri": uri, "experiment": "unit"})
    lg.log_params({"optimizer.lr": 0.001, "model.trunk_dims": [8, 4]})
    lg.log_scalars("val", {"accuracy": 0.9, "auroc": float("nan")}, step=1)
    lg.close()
    mlflow.set_tracking_uri(uri)
    runs = mlflow.search_runs(experiment_names=["unit"])
    assert len(runs) == 1
    assert runs.iloc[0]["metrics.val/accuracy"] == pytest.approx(0.9)
    assert runs.iloc[0]["params.optimizer.lr"] == "0.001"
