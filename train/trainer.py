"""
Generic trainer for both models: train / val loops, backbone freezing,
physics-loss gating, LR warm-up + scheduling, mixed precision, early stopping,
best-checkpointing, TensorBoard logging and final test evaluation.
"""

from __future__ import annotations

import json
import math
import os
import time
from typing import Callable, Optional

import numpy as np
import torch
import torch.nn as nn
from torch.optim.lr_scheduler import LambdaLR, ReduceLROnPlateau, StepLR

from utils.common import resolve_device, to_builtin
from utils.logger import TrainingLogger, flatten_config
from utils.metrics import (compute_classification_metrics, compute_gqs,
                           compute_object_breakdown, compute_ranking_metrics,
                           compute_region_breakdown, compute_regression_metrics,
                           compute_task_breakdown)
from utils.visualization import (plot_calibration_curve, plot_confusion_matrix,
                                 plot_gqs_distribution, plot_loss_curves,
                                 plot_per_object_accuracy)


# ─────────────────────────────────────────────────────────────────────────────
# Optimiser / scheduler
# ─────────────────────────────────────────────────────────────────────────────

def build_optimizer(model: nn.Module, cfg: dict) -> torch.optim.Optimizer:
    """Two parameter groups: backbone (lr × backbone_lr_mult) and everything else."""
    opt = cfg["optimizer"]
    lr, wd = float(opt["lr"]), float(opt["weight_decay"])
    mult = float(opt.get("backbone_lr_mult", 1.0))

    backbone_ids = set()
    backbone = []
    if hasattr(model, "backbone_parameters"):
        backbone = list(model.backbone_parameters())
        backbone_ids = {id(p) for p in backbone}
    rest = [p for p in model.parameters() if id(p) not in backbone_ids]
    groups = [{"params": rest, "lr": lr, "name": "heads"}]
    if backbone:
        groups.append({"params": backbone, "lr": lr * mult, "name": "backbone"})

    name = opt["name"].lower()
    if name == "adamw":
        return torch.optim.AdamW(groups, lr=lr, weight_decay=wd)
    if name == "adam":
        return torch.optim.Adam(groups, lr=lr, weight_decay=wd)
    if name == "sgd":
        return torch.optim.SGD(groups, lr=lr, weight_decay=wd, momentum=0.9, nesterov=True)
    raise ValueError(f"Unknown optimizer: {opt['name']}")


def build_scheduler(optimizer, cfg: dict, mode: str = "min"):
    """Per-epoch scheduler with optional linear warm-up (cosine / step / plateau / none)."""
    s = cfg["scheduler"]
    name = (s.get("name") or "none").lower()
    epochs = int(cfg["training"]["epochs"])
    warmup = int(cfg["training"].get("warmup_epochs", 0))

    if name == "plateau":
        return ReduceLROnPlateau(optimizer, mode=mode, patience=3, factor=0.5)
    if name == "step":
        return StepLR(optimizer, step_size=int(s.get("step_size", 20)),
                      gamma=float(s.get("gamma", 0.5)))

    base_lr = float(cfg["optimizer"]["lr"])
    eta_ratio = float(s.get("eta_min", 0.0)) / base_lr if base_lr > 0 else 0.0
    t_max = s.get("T_max") or max(epochs - warmup, 1)

    def factor(i: int) -> float:  # i = epochs completed so far
        if i < warmup:
            return (i + 1) / (warmup + 1)
        if name != "cosine":
            return 1.0
        t = min((i - warmup) / t_max, 1.0)
        return eta_ratio + (1.0 - eta_ratio) * 0.5 * (1.0 + math.cos(math.pi * t))

    if name not in ("cosine", "none"):
        raise ValueError(f"Unknown scheduler: {name}")
    return LambdaLR(optimizer, factor)


class EarlyStopping:
    def __init__(self, patience: int = 10, min_delta: float = 1e-4, mode: str = "min"):
        self.patience = patience
        self.min_delta = min_delta
        self.mode = mode
        self.counter = 0
        self.best = None
        self.should_stop = False

    def improved(self, value: float) -> bool:
        if value is None or value != value:  # NaN never improves
            return False
        if self.best is None:
            return True
        if self.mode == "min":
            return value < self.best - self.min_delta
        return value > self.best + self.min_delta

    def step(self, value: float) -> bool:
        if self.improved(value):
            self.best = value
            self.counter = 0
        else:
            self.counter += 1
            if self.counter >= self.patience:
                self.should_stop = True
        return self.should_stop


# ─────────────────────────────────────────────────────────────────────────────
# Trainer
# ─────────────────────────────────────────────────────────────────────────────

class Trainer:
    """
    Args:
        model        : ResNetFiLM or ResNetFiLMPhysics
        loss_fn      : BaselineLoss or PhysicsLoss
        loaders      : {"train", "val", ["test"]} DataLoaders
        cfg          : full config
        model_name   : run / checkpoint name (e.g. "baseline")
        is_physics   : physics model? (defaults to model.has_physics)
        save_checkpoints / use_tensorboard / console : switches used by tuning & tests
    """

    def __init__(self, model, loss_fn, loaders: dict, cfg: dict, model_name: str,
                 is_physics: Optional[bool] = None, save_checkpoints: bool = True,
                 use_tensorboard: bool = True, console: bool = True):
        self.model = model
        self.loss_fn = loss_fn
        self.loaders = loaders
        self.cfg = cfg
        self.model_name = model_name
        self.is_physics = bool(getattr(model, "has_physics", False)) if is_physics is None \
            else is_physics
        self.model_type = "physics" if self.is_physics else "baseline"
        self.save_checkpoints = save_checkpoints

        tr = cfg["training"]
        self.epochs = int(tr["epochs"])
        self.grad_clip = float(tr.get("grad_clip", 0) or 0)
        self.freeze_epochs = int(cfg["model"].get("freeze_backbone_epochs", 0))
        self.physics_warmup = int(tr.get("physics_warmup_epochs", 0))
        self.monitor = tr.get("monitor", "val_loss")
        self.monitor_mode = "min" if self.monitor == "val_loss" else "max"
        self.figures_every = int(tr.get("log_figures_every", 0) or 0)
        self.progress = bool(tr.get("progress_bar", False))
        self.inf_cfg = cfg["inference"]

        self.device = resolve_device(cfg["project"].get("device", "auto"))
        self.model.to(self.device)
        self.use_amp = bool(tr.get("amp", False)) and self.device.type == "cuda"
        self.scaler = None
        if self.use_amp:
            self.scaler = (torch.amp.GradScaler("cuda") if hasattr(torch, "amp")
                           and hasattr(torch.amp, "GradScaler") else torch.cuda.amp.GradScaler())

        self.optimizer = build_optimizer(model, cfg)
        self.scheduler = build_scheduler(self.optimizer, cfg, self.monitor_mode)
        self.early_stop = EarlyStopping(int(tr["early_stopping_patience"]),
                                        mode=self.monitor_mode)

        self.logger = TrainingLogger(cfg["paths"]["runs_dir"], model_name,
                                     use_tensorboard=use_tensorboard, console=console,
                                     tracking=cfg.get("tracking"))
        self.logger.log_params({"model_type": self.model_type, **flatten_config(cfg)})
        self.ckpt_dir = os.path.join(cfg["paths"]["checkpoint_dir"], model_name)
        if save_checkpoints:
            os.makedirs(self.ckpt_dir, exist_ok=True)

        self.best_score: Optional[float] = None
        self.best_epoch = 0
        self.best_state = None

        self.logger.info(f"Model: {model_name} ({self.model_type}) | "
                         f"params: {model.count_parameters(False):,} total")
        self.logger.info(f"Device: {self.device} | AMP: {self.use_amp} | monitor: {self.monitor}")

    # ── helpers ──────────────────────────────────────────────────────────────

    def physics_active(self, epoch: int) -> bool:
        """Physics losses are on from epoch physics_warmup + 1 (epochs are 1-indexed)."""
        return self.is_physics and epoch > self.physics_warmup

    def _targets(self, batch: dict) -> dict:
        t = {"label": batch["label"].to(self.device, non_blocking=True),
             "stability": batch["stability"].to(self.device, non_blocking=True)}
        if "physics" in batch:
            t["physics"] = batch["physics"].to(self.device, non_blocking=True)
        return t

    def _forward_and_loss(self, batch: dict, apply_physics: bool = True):
        image = batch["image"].to(self.device, non_blocking=True)
        task = batch["task"].to(self.device, non_blocking=True)
        grasp_point = batch["grasp_point"].to(self.device, non_blocking=True)
        with torch.autocast(device_type="cuda", enabled=self.use_amp):
            outputs = self.model(image, task, grasp_point)
        loss, breakdown = self.loss_fn(outputs, self._targets(batch), apply_physics)
        return loss, breakdown, outputs

    def _iterate(self, loader, desc):
        if not self.progress:
            return loader
        try:
            from tqdm import tqdm
            return tqdm(loader, desc=desc, leave=False)
        except ImportError:
            return loader

    # ── one epoch ────────────────────────────────────────────────────────────

    def _run_epoch(self, split: str, epoch: int) -> dict:
        is_train = split == "train"
        apply_physics = self.physics_active(epoch)
        self.model.train(is_train)
        loader = self.loaders[split]

        acc = {k: [] for k in ("labels", "probs", "stab_t", "stab_p", "phys_t", "phys_p",
                               "tasks", "objects", "regions", "images")}
        sums, n_batches, core_loss = {}, 0, 0.0

        with torch.set_grad_enabled(is_train):
            for batch in self._iterate(loader, f"{split} {epoch}"):
                if is_train:
                    self.optimizer.zero_grad(set_to_none=True)
                loss, breakdown, out = self._forward_and_loss(batch, apply_physics)

                if is_train:
                    if not torch.isfinite(loss):
                        raise FloatingPointError(f"Non-finite loss at epoch {epoch}: {breakdown}")
                    if self.scaler is not None:
                        self.scaler.scale(loss).backward()
                        self.scaler.unscale_(self.optimizer)
                        if self.grad_clip > 0:
                            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                        self.scaler.step(self.optimizer)
                        self.scaler.update()
                    else:
                        loss.backward()
                        if self.grad_clip > 0:
                            nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
                        self.optimizer.step()

                n_batches += 1
                for k, v in breakdown.items():
                    sums[k] = sums.get(k, 0.0) + v
                core_loss += breakdown["L_cls"] + self.loss_fn.lambda_reg * breakdown["L_reg"]

                acc["labels"].append(batch["label"].numpy())
                acc["stab_t"].append(batch["stability"].numpy())
                acc["phys_t"].append(batch["physics"].numpy())
                acc["probs"].append(torch.sigmoid(out["logit_cls"].float()).detach().cpu().view(-1).numpy())
                acc["stab_p"].append(torch.sigmoid(out["pred_stab"].float()).detach().cpu().view(-1).numpy())
                if "pred_physics" in out:
                    acc["phys_p"].append(
                        torch.sigmoid(out["pred_physics"].float()).detach().cpu().view(-1).numpy())
                acc["tasks"] += list(batch["task_name"])
                acc["objects"] += list(batch["object_name"])
                acc["regions"] += list(batch["region"])
                acc["images"] += list(batch["image_name"])

        if n_batches == 0:
            raise RuntimeError(f"Split {split!r} produced no batches.")

        arrays = {k: np.concatenate(acc[k]) if acc[k] else None
                  for k in ("labels", "probs", "stab_t", "stab_p", "phys_t", "phys_p")}
        labels, probs = arrays["labels"], arrays["probs"]

        metrics = {"loss": core_loss / n_batches}
        metrics.update(compute_classification_metrics(labels, probs))
        metrics.update(compute_regression_metrics(arrays["stab_t"], arrays["stab_p"], "stab_"))
        if arrays["phys_p"] is not None:
            metrics.update(compute_regression_metrics(arrays["phys_t"], arrays["phys_p"], "phys_"))

        gqs = compute_gqs(probs, arrays["stab_p"], arrays["phys_p"], self.inf_cfg)
        groups = [f"{i}|{t}" for i, t in zip(acc["images"], acc["tasks"])]
        if not is_train:
            metrics.update(compute_ranking_metrics(labels, gqs, groups, "rank_"))

        return {
            "metrics": metrics,
            "breakdown": {k: v / n_batches for k, v in sums.items()},
            "task": compute_task_breakdown(labels, probs, acc["tasks"]),
            "object": compute_object_breakdown(labels, probs, acc["objects"]),
            "region": compute_region_breakdown(labels, probs, acc["regions"]),
            "labels": labels, "probs": probs, "gqs": gqs,
            "stab_p": arrays["stab_p"], "phys_p": arrays["phys_p"],
        }

    # ── training loop ────────────────────────────────────────────────────────

    def _monitor_value(self, val: dict) -> float:
        key = self.monitor[len("val_"):]
        return float(val["metrics"][key])

    def fit(self, epoch_callback: Optional[Callable[[int, dict], None]] = None,
            evaluate_test: bool = True) -> dict:
        """
        Train with early stopping. `epoch_callback(epoch, val_metrics)` is called
        after every epoch (used for Optuna pruning; it may raise to abort).
        Returns {"best_epoch", "best_score", "monitor", "test": metrics | None}.
        """
        if self.freeze_epochs > 0:
            self.model.freeze_backbone()
            self.logger.info(f"Backbone frozen for the first {self.freeze_epochs} epoch(s).")

        try:
            for epoch in range(1, self.epochs + 1):
                t0 = time.time()
                if self.freeze_epochs > 0 and epoch == self.freeze_epochs + 1:
                    self.model.unfreeze_backbone()
                    self.logger.info(f"Epoch {epoch}: backbone unfrozen.")
                if self.is_physics and epoch == self.physics_warmup + 1:
                    self.logger.info(f"Epoch {epoch}: physics losses activated.")

                tr = self._run_epoch("train", epoch)
                vl = self._run_epoch("val", epoch)
                score = self._monitor_value(vl)

                if isinstance(self.scheduler, ReduceLROnPlateau):
                    self.scheduler.step(score)
                else:
                    self.scheduler.step()

                self._log_epoch(epoch, tr, vl)

                if self.early_stop.improved(score):
                    self.best_score, self.best_epoch = score, epoch
                    self.best_state = {k: v.detach().cpu().clone()
                                       for k, v in self.model.state_dict().items()}
                    if self.save_checkpoints:
                        self._save_checkpoint(epoch, vl["metrics"])

                m = vl["metrics"]
                self.logger.info(
                    f"Epoch {epoch:3d}/{self.epochs} | train {tr['metrics']['loss']:.4f} | "
                    f"val {m['loss']:.4f} | acc {m['accuracy']:.4f} | f1 {m['f1']:.4f} | "
                    f"auroc {m['auroc']:.4f} | top1 {m['rank_top1_success']:.3f} | "
                    f"lr {self.optimizer.param_groups[0]['lr']:.2e} | {time.time() - t0:.1f}s"
                    + (" *" if self.best_epoch == epoch else ""))

                if self.figures_every and epoch % self.figures_every == 0:
                    self._log_figures(epoch, vl)

                if epoch_callback is not None:
                    epoch_callback(epoch, vl["metrics"])

                if self.early_stop.step(score):
                    self.logger.info(f"Early stopping at epoch {epoch} "
                                     f"(best epoch {self.best_epoch}).")
                    break

            if self.best_state is None:
                raise RuntimeError("Validation metric never became finite — training diverged.")
            self.model.load_state_dict(self.best_state)
            self.logger.info(f"Restored best model from epoch {self.best_epoch} "
                             f"({self.monitor} = {self.best_score:.4f}).")
            self._save_curves()

            test = None
            if evaluate_test and "test" in self.loaders:
                test = self.evaluate("test")
                self.logger.log_scalars("test", test, self.best_epoch)
                if self.save_checkpoints:
                    path = os.path.join(self.ckpt_dir, "test_metrics.json")
                    with open(path, "w") as f:
                        json.dump(to_builtin(test), f, indent=2)
                    self.logger.log_artifact(path)
            self.logger.log_scalars("best", {self.monitor: self.best_score,
                                             "epoch": self.best_epoch}, self.best_epoch)
            return {"best_epoch": self.best_epoch, "best_score": self.best_score,
                    "monitor": self.monitor, "test": test}
        finally:
            self.logger.close()

    def train(self) -> dict:
        """Full training + test evaluation. Returns the flat test-metrics dict."""
        return self.fit(evaluate_test=True)["test"] or {}

    # ── logging ──────────────────────────────────────────────────────────────

    def _log_epoch(self, epoch: int, tr: dict, vl: dict):
        lg = self.logger
        lg.log_scalars("train", tr["metrics"], epoch)
        lg.log_scalars("val", vl["metrics"], epoch)
        lg.log_scalars("train/breakdown", tr["breakdown"], epoch)
        lg.log_scalars("val/breakdown", vl["breakdown"], epoch)
        lg.log_scalars("val/per_task", vl["task"], epoch)
        lg.log_scalars("val/per_object", vl["object"], epoch)
        lg.log_scalars("val/per_region", vl["region"], epoch)
        for g in self.optimizer.param_groups:
            lg.log_scalars("lr", {g.get("name", "group"): g["lr"]}, epoch)

    def _log_figures(self, epoch: int, vl: dict):
        import matplotlib.pyplot as plt
        labels, probs = vl["labels"], vl["probs"]
        figs = {
            "val/confusion_matrix": plot_confusion_matrix(
                labels, (probs >= 0.5).astype(int), f"Confusion matrix — epoch {epoch}"),
            "val/calibration": plot_calibration_curve(labels, probs, f"Calibration — epoch {epoch}"),
            "val/per_object_acc": plot_per_object_accuracy(
                vl["object"], f"Per-object accuracy — epoch {epoch}"),
            "val/gqs_distribution": plot_gqs_distribution(
                vl["gqs"], labels, f"GQS — epoch {epoch}", self.inf_cfg.get("thresholds")),
        }
        for tag, fig in figs.items():
            self.logger.writer.add_figure(tag, fig, epoch)
            plt.close(fig)

    def _save_curves(self):
        import matplotlib.pyplot as plt
        fig = plot_loss_curves(self.logger.history, self.model_name)
        fig.savefig(os.path.join(self.logger.run_dir, "learning_curves.png"), dpi=120)
        self.logger.log_artifact(os.path.join(self.logger.run_dir, "learning_curves.png"))
        if self.save_checkpoints:
            fig.savefig(os.path.join(self.ckpt_dir, "learning_curves.png"), dpi=120)
            with open(os.path.join(self.ckpt_dir, "history.json"), "w") as f:
                json.dump(self.logger.history, f)
        plt.close(fig)

    def _save_checkpoint(self, epoch: int, val_metrics: dict):
        torch.save({
            "epoch": int(epoch),
            "model_type": self.model_type,
            "model_name": self.model_name,
            "monitor": self.monitor,
            "best_score": float(self.best_score),
            "val_metrics": to_builtin(val_metrics),
            "state_dict": self.model.state_dict(),
            "config": self.cfg,
        }, os.path.join(self.ckpt_dir, "best_model.pt"))

    # ── evaluation ───────────────────────────────────────────────────────────

    def evaluate(self, split: str = "test") -> dict:
        r = self._run_epoch(split, epoch=self.epochs + 1)  # physics terms on for logging
        metrics = {**r["metrics"], **r["task"], **r["object"], **r["region"]}
        self.logger.info("=" * 56)
        self.logger.info(f"  {split.upper()} EVALUATION — {self.model_name}")
        self.logger.info("=" * 56)
        for k, v in metrics.items():
            self.logger.info(f"  {k:28s}: {v:.4f}")
        return metrics


def load_checkpoint(path: str, map_location="cpu") -> dict:
    """Load a checkpoint written by Trainer (config + state dict, no pickled code)."""
    try:
        return torch.load(path, map_location=map_location, weights_only=True)
    except TypeError:  # torch < 1.13 has no weights_only
        return torch.load(path, map_location=map_location)
