"""
Logging utilities: console + file logger, TensorBoard (optional), MLflow
(optional, `tracking.mlflow: true`) and a JSON history of every logged scalar.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import warnings
from datetime import datetime

try:
    from torch.utils.tensorboard import SummaryWriter
except Exception:  # tensorboard not installed
    SummaryWriter = None


class _NullWriter:
    def add_scalar(self, *a, **k): pass
    def add_figure(self, *a, **k): pass
    def add_text(self, *a, **k): pass
    def add_hparams(self, *a, **k): pass
    def flush(self): pass
    def close(self): pass


def get_run_name(model_name: str) -> str:
    return f"{model_name}_{datetime.now().strftime('%Y%m%d_%H%M%S_%f')[:-3]}"


class TrainingLogger:
    """
    logger = TrainingLogger("runs/", "baseline")
    logger.log_scalars("train", {"loss": 0.4}, step=1)
    logger.close()
    """

    def __init__(self, log_dir: str, model_name: str, use_tensorboard: bool = True,
                 console: bool = True, tracking: dict | None = None):
        self.run_name = get_run_name(model_name)
        self.run_dir = os.path.join(log_dir, self.run_name)
        os.makedirs(self.run_dir, exist_ok=True)

        if use_tensorboard and SummaryWriter is not None:
            self.writer = SummaryWriter(log_dir=self.run_dir)
        else:
            self.writer = _NullWriter()
        self.history: dict[str, list] = {}

        self.logger = logging.getLogger(f"semgrasp.{self.run_name}")
        self.logger.setLevel(logging.INFO)
        self.logger.propagate = False
        fmt = logging.Formatter("[%(asctime)s] %(message)s", "%H:%M:%S")
        self._handlers = [logging.FileHandler(os.path.join(self.run_dir, "train.log"))]
        if console:
            self._handlers.append(logging.StreamHandler(sys.stdout))
        for h in self._handlers:
            h.setFormatter(fmt)
            self.logger.addHandler(h)

        self.mlflow = self._start_mlflow(tracking or {})
        self.info(f"Run: {self.run_name}")
        self.info(f"Logs: {self.run_dir}")

    # ── MLflow ───────────────────────────────────────────────────────────────

    def _start_mlflow(self, tracking: dict):
        if not tracking.get("mlflow"):
            return None
        os.environ.setdefault("MLFLOW_DISABLE_AGENT_HINT", "1")
        try:
            import mlflow
        except ImportError:
            warnings.warn("tracking.mlflow is on but mlflow is not installed "
                          "(pip install mlflow) — continuing without it.")
            return None
        mlflow.set_tracking_uri(tracking.get("mlflow_uri", "sqlite:///mlruns.db"))
        mlflow.set_experiment(tracking.get("experiment", "semgrasp"))
        mlflow.start_run(run_name=self.run_name)
        return mlflow

    def log_params(self, params: dict):
        """Flat {name: value} → MLflow params (no-op without MLflow)."""
        if self.mlflow is None:
            return
        clean = {str(k)[:250]: str(v)[:500] for k, v in params.items()}
        items = list(clean.items())
        for i in range(0, len(items), 100):  # MLflow batch limit
            self.mlflow.log_params(dict(items[i:i + 100]))

    def log_artifact(self, path: str):
        if self.mlflow is not None and os.path.exists(path):
            self.mlflow.log_artifact(path)

    def log_scalars(self, prefix: str, metrics: dict, step: int):
        finite = {}
        for k, v in metrics.items():
            if v is None:
                continue
            v = float(v)
            tag = f"{prefix}/{k}"
            if v == v:  # skip NaN in TensorBoard / MLflow
                self.writer.add_scalar(tag, v, step)
                finite[_mlflow_key(tag)] = v
            self.history.setdefault(tag, []).append((step, v))
        if self.mlflow is not None and finite:
            self.mlflow.log_metrics(finite, step=step)

    def log_hparams(self, hparams: dict, metrics: dict):
        self.writer.add_hparams(hparams, metrics)

    def log_text(self, tag: str, text: str, step: int = 0):
        self.writer.add_text(tag, text, step)

    def info(self, msg: str):
        self.logger.info(msg)

    def save_history(self) -> str:
        path = os.path.join(self.run_dir, "history.json")
        with open(path, "w") as f:
            json.dump(self.history, f, indent=2)
        return path

    def close(self):
        self.log_artifact(self.save_history())
        self.writer.close()
        if self.mlflow is not None:
            self.mlflow.end_run()
            self.mlflow = None
        self.info("Logger closed.")
        for h in self._handlers:
            self.logger.removeHandler(h)
            h.close()
        self._handlers = []


def _mlflow_key(tag: str) -> str:
    """MLflow metric names allow letters, digits, _ - . / and spaces."""
    return "".join(c if c.isalnum() or c in "_-./ " else "_" for c in tag)


def flatten_config(cfg: dict, skip=("profiles", "dataset.objects", "language.phrases",
                                    "language.object_phrases"), prefix: str = "") -> dict:
    """Nested config → {"optimizer.lr": 1e-4, ...} for experiment trackers."""
    out = {}
    for k, v in cfg.items():
        key = f"{prefix}{k}"
        if key in skip:
            continue
        if isinstance(v, dict):
            out.update(flatten_config(v, skip, f"{key}."))
        else:
            out[key] = v
    return out
