"""
Loss functions.

Baseline : L = BCE(cls) + λ_reg · MSE(σ(stab), stability)
Physics  : L = BCE(cls) + λ_reg · MSE(σ(stab), stability)
             + λ_physics · ( λ_consist · MSE(σ(phys), physics_target)
                           + λ_rank    · pairwise ranking hinge on σ(cls)
                           + λ_region  · margin hinge on σ(cls) )
           The bracket is gated: only applied after `physics_warmup_epochs`.

Both losses take `(outputs, targets, apply_physics)` where
    outputs = model(...)                          {"logit_cls", "pred_stab", ["pred_physics"]}
    targets = {"label", "stability", ["physics"]} tensors of shape [B]
and return (total_loss_tensor, breakdown_dict_of_floats).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def _flat(t: torch.Tensor) -> torch.Tensor:
    return t.reshape(-1).float()


def classification_loss(logit_cls, label):
    return F.binary_cross_entropy_with_logits(_flat(logit_cls), _flat(label))


def regression_loss(pred, target):
    return F.mse_loss(torch.sigmoid(_flat(pred)), _flat(target))


# ─────────────────────────────────────────────────────────────────────────────
# Physics-model auxiliary losses
# ─────────────────────────────────────────────────────────────────────────────

def consistency_loss(pred_physics: torch.Tensor, physics_target: torch.Tensor) -> torch.Tensor:
    """Physics head should match the physical-plausibility target: MSE(σ(phys), target)."""
    return regression_loss(pred_physics, physics_target)


def ranking_loss(logit_cls: torch.Tensor, label: torch.Tensor,
                 margin: float = 0.10) -> torch.Tensor:
    """
    For every pair (i, j) with label_i = 1 and label_j = 0 enforce
    σ(cls_i) ≥ σ(cls_j) + margin. Averaged over the valid pairs only (0 if none).
    """
    p = torch.sigmoid(_flat(logit_cls))
    l = _flat(label)
    mask = (l.unsqueeze(1) - l.unsqueeze(0)) > 0          # [B, B]: i positive, j negative
    n_pairs = mask.sum()
    if n_pairs == 0:
        return p.sum() * 0.0                               # keeps the graph, zero gradient
    diff = p.unsqueeze(1) - p.unsqueeze(0)
    return (F.relu(margin - diff) * mask).sum() / n_pairs


def region_margin_loss(logit_cls: torch.Tensor, label: torch.Tensor,
                       pos_margin: float = 0.60, neg_margin: float = 0.40) -> torch.Tensor:
    """Positives must score above `pos_margin`, negatives below `neg_margin`."""
    p = torch.sigmoid(_flat(logit_cls))
    l = _flat(label)
    loss = l * F.relu(pos_margin - p) + (1.0 - l) * F.relu(p - neg_margin)
    return loss.mean()


# ─────────────────────────────────────────────────────────────────────────────
# Loss modules
# ─────────────────────────────────────────────────────────────────────────────

class BaselineLoss(nn.Module):
    """L = L_cls + λ_reg · L_reg"""

    def __init__(self, lambda_reg: float = 0.5):
        super().__init__()
        self.lambda_reg = float(lambda_reg)

    @classmethod
    def from_config(cls, cfg: dict):
        return cls(cfg["losses"]["baseline"]["lambda_reg"])

    def forward(self, outputs: dict, targets: dict, apply_physics: bool = True):
        L_cls = classification_loss(outputs["logit_cls"], targets["label"])
        L_reg = regression_loss(outputs["pred_stab"], targets["stability"])
        total = L_cls + self.lambda_reg * L_reg
        return total, {"L_total": total.item(), "L_cls": L_cls.item(), "L_reg": L_reg.item()}


class PhysicsLoss(nn.Module):
    """
    L = L_cls + λ_reg · L_reg
      + [apply_physics] λ_physics · (λ_consist · L_consist + λ_rank · L_rank + λ_region · L_region)
    """

    def __init__(self, cfg: dict):
        super().__init__()
        c = cfg["losses"]["physics"]
        self.lambda_reg = float(c["lambda_reg"])
        self.lambda_physics = float(c["lambda_physics"])
        self.lambda_consist = float(c["lambda_consist"])
        self.lambda_rank = float(c["lambda_rank"])
        self.lambda_region = float(c["lambda_region"])
        self.rank_margin = float(c["rank_margin"])
        self.pos_margin = float(c["pos_margin"])
        self.neg_margin = float(c["neg_margin"])

    @classmethod
    def from_config(cls, cfg: dict):
        return cls(cfg)

    def forward(self, outputs: dict, targets: dict, apply_physics: bool = True):
        label = targets["label"]
        L_cls = classification_loss(outputs["logit_cls"], label)
        L_reg = regression_loss(outputs["pred_stab"], targets["stability"])
        total = L_cls + self.lambda_reg * L_reg
        breakdown = {"L_cls": L_cls.item(), "L_reg": L_reg.item(), "L_consist": 0.0,
                     "L_rank": 0.0, "L_region": 0.0, "L_physics": 0.0}

        if apply_physics:
            phys_target = targets.get("physics", targets["stability"])
            L_consist = consistency_loss(outputs["pred_physics"], phys_target)
            L_rank = ranking_loss(outputs["logit_cls"], label, self.rank_margin)
            L_region = region_margin_loss(outputs["logit_cls"], label,
                                          self.pos_margin, self.neg_margin)
            L_phys = (self.lambda_consist * L_consist + self.lambda_rank * L_rank
                      + self.lambda_region * L_region)
            total = total + self.lambda_physics * L_phys
            breakdown.update({"L_consist": L_consist.item(), "L_rank": L_rank.item(),
                              "L_region": L_region.item(), "L_physics": L_phys.item()})

        breakdown["L_total"] = total.item()
        return total, breakdown


def build_loss(cfg: dict, model_type: str) -> nn.Module:
    if model_type == "baseline":
        return BaselineLoss.from_config(cfg)
    if model_type == "physics":
        return PhysicsLoss.from_config(cfg)
    raise ValueError(f"Unknown model type {model_type!r}")
