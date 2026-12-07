"""
Evaluation metrics: classification, calibration, regression, per-group
breakdowns, grasp-ranking metrics and the fused Grasp Quality Score (GQS).
"""

from __future__ import annotations

from collections import defaultdict
from typing import Optional, Sequence

import numpy as np
from scipy.stats import pearsonr, spearmanr
from sklearn.metrics import (accuracy_score, average_precision_score, f1_score,
                             precision_score, recall_score, roc_auc_score)


# ─────────────────────────────────────────────────────────────────────────────
# Classification / calibration
# ─────────────────────────────────────────────────────────────────────────────

def expected_calibration_error(labels: np.ndarray, probs: np.ndarray, n_bins: int = 10) -> float:
    labels, probs = np.asarray(labels, float), np.asarray(probs, float)
    if len(labels) == 0:
        return 0.0
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    idx = np.clip(np.digitize(probs, edges[1:-1], right=True), 0, n_bins - 1)
    ece = 0.0
    for b in range(n_bins):
        m = idx == b
        if m.any():
            ece += m.mean() * abs(probs[m].mean() - labels[m].mean())
    return float(ece)


def compute_classification_metrics(labels: np.ndarray, probs: np.ndarray,
                                   threshold: float = 0.5) -> dict:
    labels = np.asarray(labels).astype(int)
    probs = np.asarray(probs, float)
    preds = (probs >= threshold).astype(int)
    two_classes = len(np.unique(labels)) > 1
    return {
        "accuracy":      float(accuracy_score(labels, preds)),
        "precision":     float(precision_score(labels, preds, zero_division=0)),
        "recall":        float(recall_score(labels, preds, zero_division=0)),
        "f1":            float(f1_score(labels, preds, zero_division=0)),
        "auroc":         float(roc_auc_score(labels, probs)) if two_classes else float("nan"),
        "avg_precision": float(average_precision_score(labels, probs)) if two_classes else float("nan"),
        "brier":         float(np.mean((probs - labels) ** 2)),
        "ece":           expected_calibration_error(labels, probs),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Regression
# ─────────────────────────────────────────────────────────────────────────────

def compute_regression_metrics(targets: np.ndarray, preds: np.ndarray,
                               prefix: str = "") -> dict:
    t, p = np.asarray(targets, float), np.asarray(preds, float)
    mse = float(np.mean((t - p) ** 2))
    out = {"mse": mse, "mae": float(np.mean(np.abs(t - p))), "rmse": float(np.sqrt(mse))}
    if len(t) > 1 and t.std() > 0 and p.std() > 0:
        out["spearman"] = float(spearmanr(t, p)[0])
        out["pearson"] = float(pearsonr(t, p)[0])
    else:  # constant input — correlation undefined
        out["spearman"] = 0.0
        out["pearson"] = 0.0
    ss_tot = float(np.sum((t - t.mean()) ** 2))
    out["r2"] = float(1.0 - np.sum((t - p) ** 2) / ss_tot) if ss_tot > 0 else 0.0
    return {f"{prefix}{k}": v for k, v in out.items()}


# ─────────────────────────────────────────────────────────────────────────────
# Breakdowns
# ─────────────────────────────────────────────────────────────────────────────

def compute_group_accuracy(labels, probs, groups: Sequence[str], prefix: str,
                           threshold: float = 0.5) -> dict:
    labels, probs = np.asarray(labels), np.asarray(probs)
    groups = np.asarray(list(groups))
    out = {}
    for g in sorted(set(groups.tolist())):
        m = groups == g
        out[f"{prefix}{g}"] = float(accuracy_score(labels[m].astype(int),
                                                   (probs[m] >= threshold).astype(int)))
    return out


def compute_task_breakdown(labels, probs, task_names, threshold: float = 0.5) -> dict:
    """{'task_acc_<task>': accuracy}"""
    return compute_group_accuracy(labels, probs, task_names, "task_acc_", threshold)


def compute_object_breakdown(labels, probs, object_names, threshold: float = 0.5) -> dict:
    """{'obj_acc_<object>': accuracy}"""
    return compute_group_accuracy(labels, probs, object_names, "obj_acc_", threshold)


def compute_region_breakdown(labels, probs, regions, threshold: float = 0.5) -> dict:
    """{'region_acc_<region>': accuracy}"""
    return compute_group_accuracy(labels, probs, regions, "region_acc_", threshold)


# ─────────────────────────────────────────────────────────────────────────────
# Grasp ranking — the downstream use of the model
# ─────────────────────────────────────────────────────────────────────────────

def compute_ranking_metrics(labels, scores, group_keys: Sequence, prefix: str = "") -> dict:
    """
    Treat all candidates that share an (image, task) key as one ranking problem.
        top1_success : fraction of groups whose highest-scoring candidate is a correct grasp
        mean_ap      : mean average precision of the ranking per group
    Groups without at least one positive and one negative are skipped.
    """
    labels, scores = np.asarray(labels).astype(int), np.asarray(scores, float)
    groups = defaultdict(list)
    for i, k in enumerate(group_keys):
        groups[k].append(i)
    top1, aps = [], []
    for idx in groups.values():
        idx = np.asarray(idx)
        l, s = labels[idx], scores[idx]
        if l.min() == l.max():
            continue
        top1.append(float(l[np.argmax(s)]))
        aps.append(float(average_precision_score(l, s)))
    return {
        f"{prefix}top1_success": float(np.mean(top1)) if top1 else float("nan"),
        f"{prefix}mean_ap":      float(np.mean(aps)) if aps else float("nan"),
        f"{prefix}n_groups":     float(len(top1)),
    }


# ─────────────────────────────────────────────────────────────────────────────
# Grasp Quality Score
# ─────────────────────────────────────────────────────────────────────────────

def gqs_weights(alpha: float = 0.60, beta: float = 0.25, gamma: float = 0.15,
                with_physics: bool = False) -> tuple[float, float, float]:
    """
    Baseline: (α, 1 − α, 0)
    Physics : (α, β, γ) / (α + β + γ)
    """
    if not with_physics:
        return float(alpha), float(1.0 - alpha), 0.0
    s = alpha + beta + gamma
    return alpha / s, beta / s, gamma / s


def compute_gqs(p_cls, p_stab, p_physics=None, inf_cfg: Optional[dict] = None):
    """Vectorised GQS in [0, 1] (works on floats or numpy arrays)."""
    inf_cfg = inf_cfg or {}
    a, b, g = gqs_weights(inf_cfg.get("alpha", 0.60), inf_cfg.get("beta", 0.25),
                          inf_cfg.get("gamma", 0.15), with_physics=p_physics is not None)
    gqs = a * np.asarray(p_cls, float) + b * np.asarray(p_stab, float)
    if p_physics is not None:
        gqs = gqs + g * np.asarray(p_physics, float)
    return gqs


DEFAULT_THRESHOLDS = {"excellent": 80, "acceptable": 60, "poor": 40}


def gqs_verdict(gqs_pct: float, thresholds: Optional[dict] = None) -> str:
    th = thresholds or DEFAULT_THRESHOLDS
    if gqs_pct >= th["excellent"]:
        return "Excellent"
    if gqs_pct >= th["acceptable"]:
        return "Acceptable"
    if gqs_pct >= th["poor"]:
        return "Poor"
    return "Reject"


def grasp_quality_score(p_cls: float, p_stab: float, p_physics: Optional[float] = None,
                        alpha: float = 0.60, beta: float = 0.25, gamma: float = 0.15,
                        thresholds: Optional[dict] = None) -> dict:
    """Fused Grasp Quality Score for one candidate, as percentages + verdict."""
    gqs = float(compute_gqs(p_cls, p_stab, p_physics,
                            {"alpha": alpha, "beta": beta, "gamma": gamma}))
    pct = round(gqs * 100, 1)
    return {
        "semantic_score":  round(float(p_cls) * 100, 1),
        "stability_score": round(float(p_stab) * 100, 1),
        "physics_score":   round(float(p_physics) * 100, 1) if p_physics is not None else None,
        "grasp_quality":   pct,
        "verdict":         gqs_verdict(pct, thresholds),
    }
