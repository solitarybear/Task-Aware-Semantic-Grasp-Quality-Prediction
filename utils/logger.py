"""
Logging utilities: console + file logger, TensorBoard (optional) and a JSON
history of every logged scalar.
"""

from __future__ import annotations

import json
import logging
import os
import sys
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
                 console: bool = True):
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

        self.info(f"Run: {self.run_name}")
        self.info(f"Logs: {self.run_dir}")

    def log_scalars(self, prefix: str, metrics: dict, step: int):
        for k, v in metrics.items():
            if v is None:
                continue
            v = float(v)
            tag = f"{prefix}/{k}"
            if v == v:  # skip NaN in TensorBoard
                self.writer.add_scalar(tag, v, step)
            self.history.setdefault(tag, []).append((step, v))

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
        self.save_history()
        self.writer.close()
        self.info("Logger closed.")
        for h in self._handlers:
            self.logger.removeHandler(h)
            h.close()
        self._handlers = []
