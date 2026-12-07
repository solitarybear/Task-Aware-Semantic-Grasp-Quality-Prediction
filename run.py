"""
Master entry point for SemGrasp-Minor.

    python run.py --stage dataset
    python run.py --stage train --model baseline | physics | both
    python run.py --stage tune  --model baseline --trials 20
    python run.py --stage eval
    python run.py --stage demo  --model physics
    python run.py --stage all                       # dataset → train both → eval → demo

Common options
    --profile smoke|cpu        merge a preset from config.yaml (`profiles:`)
    --set key.sub=value        override any config value (repeatable)
    --epochs N / --device cpu  shortcuts for the most common overrides
    --data_dir DIR             dataset location (default: paths.data_dir)
    --mlflow                   log every training run to MLflow (tracking: in config.yaml)
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

from utils.common import load_config, resolve_device, save_config, set_seed, to_builtin


def stage_dataset(cfg, args):
    from dataset.generate_dataset import generate_dataset
    print("\n── STAGE: Dataset generation ──")
    generate_dataset(cfg, args.data_dir, cfg["project"]["seed"])


def stage_train(cfg, args, model_type: str) -> dict:
    from dataset.dataloader import build_dataloaders
    from losses.losses import build_loss
    from models import build_model
    from train.trainer import Trainer

    print(f"\n── STAGE: Train [{model_type}] ──")
    set_seed(cfg["project"]["seed"])
    loaders = build_dataloaders(cfg, args.data_dir)
    trainer = Trainer(build_model(cfg, model_type), build_loss(cfg, model_type), loaders, cfg,
                      model_name=model_type)
    save_config(cfg, os.path.join(trainer.ckpt_dir, "config_used.yaml"))
    test_metrics = trainer.train()

    print(f"\nFinal test metrics ({model_type}):")
    for k in ("accuracy", "f1", "auroc", "avg_precision", "ece", "stab_mse", "phys_mse",
              "rank_top1_success", "rank_mean_ap"):
        if k in test_metrics:
            print(f"  {k:22s}: {test_metrics[k]:.4f}")
    return test_metrics


def stage_tune(cfg, args, model_type: str):
    from tune.hyperparameter_tune import run_tuning
    print(f"\n── STAGE: Hyperparameter tuning [{model_type}] ──")
    return run_tuning(cfg, model_type, args.data_dir, args.trials)


def stage_eval(cfg, args):
    from evaluate.evaluate import run_evaluation
    print("\n── STAGE: Evaluation ──")
    return run_evaluation(cfg, args.data_dir)


def stage_demo(cfg, args, model_type: str):
    from inference.inference import demo
    print(f"\n── STAGE: Inference demo [{model_type}] ──")
    return demo(model_type, cfg)


def parse_args(argv=None):
    p = argparse.ArgumentParser(description="SemGrasp-Minor — task-aware grasp quality prediction")
    p.add_argument("--stage", required=True,
                   choices=["dataset", "train", "tune", "eval", "demo", "all"])
    p.add_argument("--model", default="both", choices=["baseline", "physics", "both"])
    p.add_argument("--config", default="config/config.yaml")
    p.add_argument("--profile", default=None, help="preset from config `profiles:` (smoke, cpu)")
    p.add_argument("--data_dir", default=None)
    p.add_argument("--trials", type=int, default=None, help="Optuna trials (tune stage)")
    p.add_argument("--epochs", type=int, default=None)
    p.add_argument("--device", default=None, help="auto | cuda | mps | cpu")
    p.add_argument("--mlflow", action="store_true",
                   help="log runs to MLflow (browse: mlflow ui --backend-store-uri sqlite:///mlruns.db)")
    p.add_argument("--set", dest="overrides", action="append", default=[],
                   metavar="KEY=VALUE", help="override a config value, e.g. training.lr=3e-4")
    return p.parse_args(argv)


def main(argv=None):
    args = parse_args(argv)
    overrides = list(args.overrides)
    if args.epochs is not None:
        overrides.append(f"training.epochs={args.epochs}")
    if args.device is not None:
        overrides.append(f"project.device={args.device}")
    if args.trials is not None:
        overrides.append(f"hyperparameter_tune.n_trials={args.trials}")
    if args.mlflow:
        overrides.append("tracking.mlflow=true")
    cfg = load_config(args.config, args.profile, overrides)
    args.data_dir = args.data_dir or cfg["paths"]["data_dir"]
    set_seed(cfg["project"]["seed"])

    models = ["baseline", "physics"] if args.model == "both" else [args.model]
    print(f"\n{'=' * 60}")
    print(f"  SemGrasp-Minor | stage: {args.stage.upper()} | models: {', '.join(models)}")
    print(f"  device: {resolve_device(cfg['project'].get('device', 'auto'))}"
          f" | profile: {args.profile or '-'} | data: {args.data_dir}")
    print(f"{'=' * 60}")

    if args.stage == "dataset":
        stage_dataset(cfg, args)
    elif args.stage == "train":
        for m in models:
            stage_train(cfg, args, m)
    elif args.stage == "tune":
        for m in models:
            stage_tune(cfg, args, m)
    elif args.stage == "eval":
        stage_eval(cfg, args)
    elif args.stage == "demo":
        for m in models:
            stage_demo(cfg, args, m)
    elif args.stage == "all":
        stage_dataset(cfg, args)
        summary = {m: stage_train(cfg, args, m) for m in ("baseline", "physics")}
        stage_eval(cfg, args)
        for m in ("baseline", "physics"):
            stage_demo(cfg, args, m)
        os.makedirs(cfg["paths"]["output_dir"], exist_ok=True)
        with open(os.path.join(cfg["paths"]["output_dir"], "train_summary.json"), "w") as f:
            json.dump(to_builtin(summary), f, indent=2)

    print("\nDone.")


if __name__ == "__main__":
    main()
