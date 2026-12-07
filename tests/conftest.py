import os
import sys

import pytest

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, ROOT)

from utils.common import load_config  # noqa: E402

CONFIG = os.path.join(ROOT, "config", "config.yaml")


@pytest.fixture
def cfg():
    """Full config with the offline `smoke` profile (resnet18, no pretrained download)."""
    return load_config(CONFIG, profile="smoke")


@pytest.fixture
def tiny_cfg(tmp_path):
    """Very small, fast config with every output path inside tmp_path."""
    return load_config(CONFIG, profile="smoke", overrides=[
        "dataset.num_samples_per_cell=6",
        "dataset.num_outside_per_task=2",
        "dataset.image_size=64",
        "training.batch_size=8",
        "training.epochs=1",
        "training.log_figures_every=1",
        f"paths.data_dir={tmp_path / 'data'}",
        f"paths.checkpoint_dir={tmp_path / 'ckpt'}",
        f"paths.runs_dir={tmp_path / 'runs'}",
        f"paths.output_dir={tmp_path / 'out'}",
    ])


@pytest.fixture
def tiny_data(tiny_cfg):
    from dataset.generate_dataset import generate_dataset
    generate_dataset(tiny_cfg, tiny_cfg["paths"]["data_dir"], preview=False, verbose=False)
    return tiny_cfg
