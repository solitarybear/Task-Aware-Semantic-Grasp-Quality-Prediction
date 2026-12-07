"""
Hyperparameter tuning with Optuna (TPE sampler + median pruner).

Each trial trains with the real Trainer for `trial_epochs`, reports the
monitored validation metric every epoch (so bad trials are pruned early) and
returns the best value. Results go to <output_dir>/tune/:
    best_params_<model>.json   the winning hyperparameters
    best_config_<model>.yaml   full config with them applied — train with
                               python run.py --stage train --config <that file>

Run: python run.py --stage tune --model baseline --trials 30
"""

from __future__ import annotations

import argparse
import copy
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import optuna
from optuna.pruners import MedianPruner, NopPruner
from optuna.samplers import RandomSampler, TPESampler

from dataset.dataloader import build_dataloaders
from losses.losses import build_loss
from models import build_model
from train.trainer import Trainer
from utils.common import load_config, save_config, set_seed


def apply_params(cfg: dict, params: dict, model_type: str) -> dict:
    """Write sampled hyperparameters into a copy of the config."""
    cfg = copy.deepcopy(cfg)
    mapping = {
        "lr": ("optimizer", "lr"),
        "weight_decay": ("optimizer", "weight_decay"),
        "dropout": ("model", "dropout"),
        "task_embed_dim": ("model", "task_embed_dim"),
        "batch_size": ("training", "batch_size"),
        "lambda_physics": ("losses", "physics", "lambda_physics"),
    }
    for k, v in params.items():
        if k == "lambda_reg":
            cfg["losses"]["baseline"]["lambda_reg"] = v
            cfg["losses"]["physics"]["lambda_reg"] = v
        elif k in mapping:
            node = cfg
            *path, last = mapping[k]
            for p in path:
                node = node[p]
            node[last] = v
    return cfg


def sample_params(trial: optuna.Trial, ss: dict, model_type: str) -> dict:
    params = {
        "lr": trial.suggest_float("lr", *ss["lr"], log=True),
        "weight_decay": trial.suggest_float("weight_decay", *ss["weight_decay"], log=True),
        "dropout": trial.suggest_float("dropout", *ss["dropout"]),
        "lambda_reg": trial.suggest_float("lambda_reg", *ss["lambda_reg"]),
        "batch_size": trial.suggest_categorical("batch_size", ss["batch_size"]),
        "task_embed_dim": trial.suggest_categorical("task_embed_dim", ss["task_embed_dim"]),
    }
    if model_type == "physics":
        params["lambda_physics"] = trial.suggest_float("lambda_physics", *ss["lambda_physics"])
    return params


def build_objective(base_cfg: dict, model_type: str, data_dir: str):
    tune_cfg = base_cfg["hyperparameter_tune"]

    def objective(trial: optuna.Trial) -> float:
        params = sample_params(trial, tune_cfg["search_space"], model_type)
        cfg = apply_params(base_cfg, params, model_type)
        tr = cfg["training"]
        tr["epochs"] = int(tune_cfg.get("trial_epochs", 15))
        tr["early_stopping_patience"] = int(tune_cfg.get("trial_patience", 5))
        tr["physics_warmup_epochs"] = min(tr["physics_warmup_epochs"], max(tr["epochs"] // 3, 0))
        cfg["model"]["freeze_backbone_epochs"] = min(cfg["model"]["freeze_backbone_epochs"],
                                                     max(tr["epochs"] // 4, 0))
        if cfg["scheduler"].get("T_max"):
            cfg["scheduler"]["T_max"] = None
        tr["log_figures_every"] = 0
        set_seed(cfg["project"]["seed"] + trial.number)

        loaders = build_dataloaders(cfg, data_dir, splits=("train", "val"), verbose=False)
        trainer = Trainer(build_model(cfg, model_type), build_loss(cfg, model_type), loaders, cfg,
                          model_name=f"tune_{model_type}_t{trial.number:03d}",
                          save_checkpoints=False, use_tensorboard=False, console=False)

        def report(epoch: int, val_metrics: dict):
            trial.report(float(val_metrics[trainer.monitor[len("val_"):]]), epoch)
            if trial.should_prune():
                raise optuna.TrialPruned()   # propagates through fit() to Optuna

        result = trainer.fit(epoch_callback=report, evaluate_test=False)
        print(f"  trial {trial.number:3d}: best {trainer.monitor} = {result['best_score']:.4f} "
              f"@ epoch {result['best_epoch']}  {params}")
        return float(result["best_score"])

    return objective


def run_tuning(cfg: dict | str, model_type: str, data_dir: str | None = None,
               n_trials: int | None = None) -> dict:
    if isinstance(cfg, str):
        cfg = load_config(cfg)
    data_dir = data_dir or cfg["paths"]["data_dir"]
    tune_cfg = cfg["hyperparameter_tune"]
    n_trials = n_trials or int(tune_cfg["n_trials"])
    monitor = cfg["training"].get("monitor", "val_loss")
    seed = cfg["project"]["seed"]

    sampler = TPESampler(seed=seed) if tune_cfg.get("sampler", "tpe") == "tpe" \
        else RandomSampler(seed=seed)
    pruner = MedianPruner(n_startup_trials=5, n_warmup_steps=3) \
        if tune_cfg.get("pruner", "median") == "median" else NopPruner()

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    study = optuna.create_study(direction="minimize" if monitor == "val_loss" else "maximize",
                                sampler=sampler, pruner=pruner,
                                study_name=f"semgrasp_{model_type}")
    print(f"Tuning {model_type}: {n_trials} trials, objective = {monitor}")
    study.optimize(build_objective(cfg, model_type, data_dir), n_trials=n_trials,
                   timeout=tune_cfg.get("timeout"), catch=(RuntimeError, FloatingPointError))

    completed = [t for t in study.trials if t.state == optuna.trial.TrialState.COMPLETE]
    if not completed:
        raise RuntimeError("No tuning trial completed successfully.")

    best = study.best_trial
    print("\n" + "=" * 50)
    print(f"BEST TRIAL ({model_type}) — #{best.number}")
    print("=" * 50)
    print(f"  {monitor}: {best.value:.4f}")
    for k, v in best.params.items():
        print(f"    {k:20s}: {v}")
    n_pruned = sum(t.state == optuna.trial.TrialState.PRUNED for t in study.trials)
    print(f"  trials: {len(completed)} complete, {n_pruned} pruned, "
          f"{len(study.trials) - len(completed) - n_pruned} failed")

    out_dir = os.path.join(cfg["paths"]["output_dir"], "tune")
    os.makedirs(out_dir, exist_ok=True)
    with open(os.path.join(out_dir, f"best_params_{model_type}.json"), "w") as f:
        json.dump({"value": best.value, "monitor": monitor, "params": best.params}, f, indent=2)
    best_cfg = apply_params(cfg, best.params, model_type)
    best_cfg.pop("profiles", None)
    cfg_path = os.path.join(out_dir, f"best_config_{model_type}.yaml")
    save_config(best_cfg, cfg_path)
    print(f"\nBest params → {out_dir}/best_params_{model_type}.json")
    print(f"Tuned config → {cfg_path}\n  retrain: python run.py --stage train "
          f"--model {model_type} --config {cfg_path}")
    return best.params


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config/config.yaml")
    p.add_argument("--profile", default=None)
    p.add_argument("--model", choices=["baseline", "physics"], default="baseline")
    p.add_argument("--data_dir", default=None)
    p.add_argument("--trials", type=int, default=None)
    p.add_argument("--set", dest="overrides", action="append", default=[])
    a = p.parse_args()
    run_tuning(load_config(a.config, a.profile, a.overrides), a.model, a.data_dir, a.trials)
