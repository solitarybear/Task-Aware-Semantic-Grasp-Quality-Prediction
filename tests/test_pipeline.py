"""End-to-end: train → checkpoint → evaluate → inference → tuning, on a tiny dataset."""

import json
import os

import pytest
import torch

from dataset.dataloader import build_dataloaders
from losses.losses import build_loss
from models import build_model
from train.trainer import EarlyStopping, Trainer, build_scheduler, load_checkpoint


def _train(cfg, model_type):
    loaders = build_dataloaders(cfg, verbose=False)
    trainer = Trainer(build_model(cfg, model_type), build_loss(cfg, model_type), loaders, cfg,
                      model_name=model_type, console=False)
    return trainer, trainer.fit()


@pytest.mark.parametrize("model_type", ["baseline", "physics"])
def test_train_checkpoint_and_reload(tiny_data, model_type):
    cfg = tiny_data
    cfg["training"]["epochs"] = 2
    cfg["training"]["physics_warmup_epochs"] = 1
    cfg["model"]["freeze_backbone_epochs"] = 1
    trainer, result = _train(cfg, model_type)

    assert result["best_epoch"] in (1, 2)
    test = result["test"]
    for k in ("accuracy", "auroc", "stab_mse", "rank_top1_success", "task_acc_use",
              "obj_acc_mug", "region_acc_handle"):
        assert k in test
    assert ("phys_mse" in test) == (model_type == "physics")

    ckpt_dir = os.path.join(cfg["paths"]["checkpoint_dir"], model_type)
    for f in ("best_model.pt", "test_metrics.json", "learning_curves.png", "history.json"):
        assert os.path.exists(os.path.join(ckpt_dir, f)), f
    ckpt = load_checkpoint(os.path.join(ckpt_dir, "best_model.pt"))
    assert ckpt["model_type"] == model_type
    model = build_model(ckpt["config"], model_type, pretrained=False)
    model.load_state_dict(ckpt["state_dict"])     # strict: architecture round-trips

    # physics gate: off during warm-up epoch(s), on afterwards
    assert trainer.physics_active(1) is False
    assert trainer.physics_active(2) is (model_type == "physics")


def test_evaluation_and_inference(tiny_data):
    from evaluate.evaluate import run_evaluation
    from inference.inference import GraspPredictor, demo
    from PIL import Image

    cfg = tiny_data
    for m in ("baseline", "physics"):
        _train(cfg, m)

    results = run_evaluation(cfg)
    assert set(results) == {"baseline", "physics"}
    out = os.path.join(cfg["paths"]["output_dir"], "eval")
    for f in ("results.json", "report.md", "comparison_bar.png", "physics_confusion.png"):
        assert os.path.exists(os.path.join(out, f)), f
    saved = json.load(open(os.path.join(out, "results.json")))
    assert isinstance(saved["physics"]["cls"]["accuracy"], float)

    pred = GraspPredictor(os.path.join(cfg["paths"]["checkpoint_dir"], "physics", "best_model.pt"))
    img = Image.new("RGB", (300, 200), (200, 100, 50))
    pts = [(10, 10), (150, 100), (290, 190)]
    scored = pred.score(img, pts, "use")
    assert [(r["grasp_x"], r["grasp_y"]) for r in scored] == pts
    ranked = pred.rank(img, pts, "handover")
    assert ranked[0]["grasp_quality"] >= ranked[-1]["grasp_quality"]
    assert all(r["physics_score"] is not None for r in ranked)
    with pytest.raises(ValueError):
        pred.score(img, pts, "juggle")

    res = demo("baseline", cfg, objects=["mug", "hammer"])
    assert res["total"] == 4
    assert os.path.exists(os.path.join(cfg["paths"]["output_dir"], "demo", "baseline_mug.png"))


def test_tuning_writes_best_config(tiny_data):
    from tune.hyperparameter_tune import run_tuning
    from utils.common import load_config
    cfg = tiny_data
    cfg["hyperparameter_tune"]["trial_epochs"] = 1
    params = run_tuning(cfg, "physics", n_trials=2)
    assert "lambda_physics" in params
    out = os.path.join(cfg["paths"]["output_dir"], "tune")
    best_cfg = load_config(os.path.join(out, "best_config_physics.yaml"))
    assert best_cfg["optimizer"]["lr"] == pytest.approx(params["lr"])
    assert best_cfg["losses"]["physics"]["lambda_physics"] == pytest.approx(params["lambda_physics"])


def test_cli_dataset_stage(tmp_path):
    import run
    run.main(["--stage", "dataset", "--profile", "smoke", "--data_dir", str(tmp_path / "d"),
              "--set", "dataset.num_samples_per_cell=4", "--set", "dataset.num_outside_per_task=1"])
    assert os.path.exists(tmp_path / "d" / "train.json")
    assert os.path.exists(tmp_path / "d" / "preview.png")


def test_scheduler_warmup_and_cosine(cfg):
    cfg["training"].update(epochs=10, warmup_epochs=2)
    cfg["scheduler"].update(name="cosine", T_max=None, eta_min=0.0)
    cfg["optimizer"]["lr"] = 1.0
    opt = torch.optim.SGD([torch.nn.Parameter(torch.zeros(1))], lr=1.0)
    sched = build_scheduler(opt, cfg)
    lrs = []
    for _ in range(10):
        lrs.append(opt.param_groups[0]["lr"])
        opt.step(); sched.step()
    assert lrs[0] < lrs[1] < lrs[2] == pytest.approx(1.0)
    assert all(a >= b for a, b in zip(lrs[2:], lrs[3:]))


def test_early_stopping_modes():
    es = EarlyStopping(patience=2, mode="max")
    assert not es.step(0.5) and not es.step(0.6)
    assert not es.step(0.55)
    assert es.step(0.58)
    es = EarlyStopping(patience=1, mode="min")
    assert not es.improved(float("nan"))
