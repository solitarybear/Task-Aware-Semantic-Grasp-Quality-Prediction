"""
Feature-wise Linear Modulation (FiLM) and grasp-point encoders.
"""

import math

import torch
import torch.nn as nn


class FiLM(nn.Module):
    """
    FiLM(F) = γ(task) ⊙ F + β(task),  with γ = 1 + Δγ(task).

    Δγ and β are linear in the task embedding and initialised to zero, so the
    layer starts as the exact identity and learns task-specific modulation.
    """

    def __init__(self, task_embed_dim: int, feature_dim: int):
        super().__init__()
        self.gamma_fc = nn.Linear(task_embed_dim, feature_dim)
        self.beta_fc = nn.Linear(task_embed_dim, feature_dim)
        for fc in (self.gamma_fc, self.beta_fc):
            nn.init.zeros_(fc.weight)
            nn.init.zeros_(fc.bias)

    def forward(self, features: torch.Tensor, task_embed: torch.Tensor) -> torch.Tensor:
        """features [B, D], task_embed [B, E] → [B, D]"""
        gamma = 1.0 + self.gamma_fc(task_embed)
        beta = self.beta_fc(task_embed)
        return gamma * features + beta


class GraspPointEncoder(nn.Module):
    """
    (x, y) ∈ [-1, 1]² → embedding.  With `num_freqs > 0` the point is first
    lifted to Fourier features [p, sin(2^k π p), cos(2^k π p)], which lets a
    small MLP represent sharp region boundaries.
    """

    def __init__(self, in_dim: int = 2, embed_dim: int = 64, num_freqs: int = 0):
        super().__init__()
        self.num_freqs = num_freqs
        if num_freqs > 0:
            self.register_buffer(
                "freqs", (2.0 ** torch.arange(num_freqs, dtype=torch.float32)) * math.pi,
                persistent=False)
        feat_dim = in_dim * (1 + 2 * num_freqs)
        self.net = nn.Sequential(
            nn.Linear(feat_dim, 64),
            nn.ReLU(),
            nn.Linear(64, embed_dim),
            nn.ReLU(),
        )

    def forward(self, grasp_point: torch.Tensor) -> torch.Tensor:
        """grasp_point [B, 2] → [B, embed_dim]"""
        feats = grasp_point
        if self.num_freqs > 0:
            ang = grasp_point.unsqueeze(-1) * self.freqs           # [B, 2, F]
            feats = torch.cat([grasp_point,
                               torch.sin(ang).flatten(1),
                               torch.cos(ang).flatten(1)], dim=1)
        return self.net(feats)
