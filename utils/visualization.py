"""
Plotting utilities. Every function returns a matplotlib Figure (so it can be
logged to TensorBoard or saved) unless its name starts with `save_`.
"""

from __future__ import annotations

import os
from typing import Optional

import matplotlib
matplotlib.use("Agg")  # headless — works on servers / Colab
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import ConfusionMatrixDisplay, confusion_matrix

from utils.metrics import DEFAULT_THRESHOLDS

GOOD, BAD, NEUTRAL = "#2a9d8f", "#e76f51", "#264653"


def plot_confusion_matrix(labels, preds, title: str = "Confusion Matrix") -> plt.Figure:
    cm = confusion_matrix(np.asarray(labels).astype(int), np.asarray(preds).astype(int),
                          labels=[0, 1])
    fig, ax = plt.subplots(figsize=(5, 4))
    ConfusionMatrixDisplay(cm, display_labels=["Wrong grasp", "Correct grasp"]).plot(
        ax=ax, colorbar=False, cmap="Blues", values_format="d")
    ax.set_title(title)
    fig.tight_layout()
    return fig


def plot_gqs_distribution(gqs_scores, labels, title: str = "GQS Distribution",
                          thresholds: Optional[dict] = None) -> plt.Figure:
    th = thresholds or DEFAULT_THRESHOLDS
    gqs_scores, labels = np.asarray(gqs_scores), np.asarray(labels)
    fig, ax = plt.subplots(figsize=(7, 4))
    bins = np.linspace(0, 100, 41)
    ax.hist(gqs_scores[labels == 1] * 100, bins=bins, alpha=0.65, color=GOOD,
            label="Correct grasps (label=1)")
    ax.hist(gqs_scores[labels == 0] * 100, bins=bins, alpha=0.65, color=BAD,
            label="Wrong grasps (label=0)")
    for name, color in (("excellent", "green"), ("acceptable", "orange"), ("poor", "red")):
        ax.axvline(th[name], ls="--", color=color, lw=1.2, label=f"{name} ≥ {th[name]}")
    ax.set_xlabel("Grasp Quality Score (%)")
    ax.set_ylabel("Count")
    ax.set_title(title)
    ax.legend(fontsize=8)
    fig.tight_layout()
    return fig


def plot_calibration_curve(labels, probs, title: str = "Calibration Curve",
                           n_bins: int = 10) -> plt.Figure:
    labels, probs = np.asarray(labels, float), np.asarray(probs, float)
    edges = np.linspace(0, 1, n_bins + 1)
    idx = np.clip(np.digitize(probs, edges[1:-1], right=True), 0, n_bins - 1)
    xs, ys, ns = [], [], []
    for b in range(n_bins):
        m = idx == b
        if m.any():
            xs.append(probs[m].mean()); ys.append(labels[m].mean()); ns.append(m.sum())
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="Perfect calibration")
    ax.plot(xs, ys, "-o", color=NEUTRAL, label="Model")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.set_xlabel("Mean predicted probability")
    ax.set_ylabel("Fraction of positives")
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    return fig


def plot_loss_curves(history: dict, model_name: str) -> plt.Figure:
    """Train vs val loss (+ val accuracy) from TrainingLogger.history."""
    fig, ax = plt.subplots(figsize=(8, 4))
    for key, label in (("train/loss", "Train loss"), ("val/loss", "Val loss")):
        if history.get(key):
            steps, vals = zip(*history[key])
            ax.plot(steps, vals, "-o", ms=3, label=label)
    ax.set_xlabel("Epoch"); ax.set_ylabel("Loss")
    ax.set_title(f"{model_name} — learning curves")
    if history.get("val/accuracy"):
        ax2 = ax.twinx()
        steps, vals = zip(*history["val/accuracy"])
        ax2.plot(steps, vals, "--", color=GOOD, label="Val accuracy")
        ax2.set_ylabel("Accuracy"); ax2.set_ylim(0, 1.02)
        ax2.legend(loc="center right")
    ax.legend(loc="upper right")
    fig.tight_layout()
    return fig


def plot_per_object_accuracy(breakdown: dict, title: str = "Per-Object Accuracy",
                             prefix: str = "obj_acc_") -> plt.Figure:
    keys = [k[len(prefix):] for k in breakdown if k.startswith(prefix)]
    values = [breakdown[f"{prefix}{k}"] * 100 for k in keys]
    fig, ax = plt.subplots(figsize=(max(5, 1.2 * len(keys) + 2), 4))
    bars = ax.bar(keys, values, color=NEUTRAL)
    ax.set_ylim(0, 108)
    ax.set_ylabel("Accuracy (%)")
    ax.set_title(title)
    for bar, val in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 1, f"{val:.1f}%",
                ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    return fig


def plot_model_comparison(results: dict, metrics: list[str],
                          title: str = "Model comparison") -> plt.Figure:
    """results = {model_name: {metric: value}}"""
    names = list(results)
    x = np.arange(len(metrics))
    w = 0.8 / max(len(names), 1)
    colors = [NEUTRAL, "#e9c46a", GOOD, BAD]
    fig, ax = plt.subplots(figsize=(max(7, 1.3 * len(metrics) + 2), 4))
    for i, n in enumerate(names):
        vals = [results[n].get(m, np.nan) for m in metrics]
        pos = x + (i - (len(names) - 1) / 2) * w
        ax.bar(pos, vals, w, label=n, color=colors[i % len(colors)])
        for p, v in zip(pos, vals):
            if v == v:
                ax.text(p, v + 0.01, f"{v:.3f}", ha="center", fontsize=7)
    ax.set_xticks(x)
    ax.set_xticklabels([m.replace("_", " ") for m in metrics], fontsize=9)
    ax.set_ylim(0, 1.12)
    ax.set_title(title)
    ax.legend()
    fig.tight_layout()
    return fig


def draw_grasp_candidates(ax, image, results: list, title: str = "",
                          annotate_top: int | None = None) -> None:
    """
    Draw ranked candidates (best first) on `ax`. `results` are dicts with
    grasp_x, grasp_y (pixels of `image`) and grasp_quality (%).
    """
    ax.imshow(image)
    cmap = plt.get_cmap("RdYlGn")
    n_annot = len(results) if annotate_top is None else annotate_top
    for rank, r in reversed(list(enumerate(results, 1))):  # best drawn last (on top)
        ax.scatter(r["grasp_x"], r["grasp_y"], s=150 if rank == 1 else 60,
                   color=cmap(r["grasp_quality"] / 100.0), edgecolors="black",
                   linewidths=2 if rank == 1 else 0.8, zorder=3)
        if rank <= n_annot:
            ax.annotate(f"#{rank} {r['grasp_quality']:.0f}", (r["grasp_x"], r["grasp_y"]),
                        xytext=(5, -8), textcoords="offset points", fontsize=7,
                        bbox=dict(boxstyle="round,pad=0.15", fc="white", alpha=0.8, lw=0))
    ax.set_axis_off()
    ax.set_title(title, fontsize=9)


def plot_grasp_candidates(image, results: list, title: str = "",
                          annotate_top: int | None = None) -> plt.Figure:
    fig, ax = plt.subplots(figsize=(5.5, 5.5))
    draw_grasp_candidates(ax, image, results, title, annotate_top)
    fig.tight_layout()
    return fig


def save_dataset_preview(cfg: dict, layouts: dict, records: list, path: str,
                         points_per_image: int = 40) -> None:
    """Grid: one row per object, one column per image variant, with sampled points."""
    from dataset.render import generate_synthetic_image

    objects = list(layouts)
    n_cols = max(len(v) for v in layouts.values())
    size = cfg["dataset"]["image_size"]
    fig, axes = plt.subplots(len(objects), n_cols, figsize=(2.2 * n_cols, 2.2 * len(objects)),
                             squeeze=False)
    first_task = {o: next(iter(cfg["dataset"]["objects"][o]["tasks"])) for o in objects}
    for i, obj in enumerate(objects):
        for j, (img_name, regions) in enumerate(layouts[obj].items()):
            ax = axes[i][j]
            ax.imshow(generate_synthetic_image(obj, regions, size))
            pts = [r for r in records if r["image"] == img_name
                   and r["object_name"] == obj and r["task_name"] == first_task[obj]]
            pts = pts[:points_per_image]
            if pts:
                ax.scatter([r["grasp_x"] for r in pts], [r["grasp_y"] for r in pts], s=6,
                           c=[GOOD if r["label"] else BAD for r in pts])
            ax.set_title(f"{img_name} ({first_task[obj]})", fontsize=7)
            ax.set_axis_off()
        for j in range(len(layouts[obj]), n_cols):
            axes[i][j].set_axis_off()
    fig.suptitle("Synthetic layouts — green: correct grasp, red: wrong", fontsize=10)
    fig.tight_layout()
    os.makedirs(os.path.dirname(path) or ".", exist_ok=True)
    fig.savefig(path, dpi=110)
    plt.close(fig)
