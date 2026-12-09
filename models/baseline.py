"""
Baseline model: ResNet + FiLM
    • classification head : P(label = 1)  — is this grasp semantically right for the task?
    • regression head     : predicted stability score

The shared encoder fuses three things:
    global visual feature  (what object is this?)
    local visual feature   (what part is under the grasp point?) — bilinearly
                           sampled from layer3/layer4 at the grasp location
    grasp-point embedding  (Fourier features of (x, y))
and modulates the visual part with FiLM on the task embedding.
"""

from __future__ import annotations

import warnings

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models as tvm

from models.film import FiLM, GraspPointEncoder
from models.language import text_dim
from utils.common import num_tasks as count_tasks

_RESNETS = {
    "resnet18": (tvm.resnet18, "ResNet18_Weights", 256, 512),
    "resnet34": (tvm.resnet34, "ResNet34_Weights", 256, 512),
    "resnet50": (tvm.resnet50, "ResNet50_Weights", 1024, 2048),
}


def build_resnet(name: str, pretrained: bool):
    if name not in _RESNETS:
        raise ValueError(f"Unsupported backbone: {name}")
    fn, weights_name, c3, c4 = _RESNETS[name]
    weights = getattr(tvm, weights_name).DEFAULT if pretrained else None
    try:
        net = fn(weights=weights)
    except Exception as e:  # offline / blocked download
        if weights is None:
            raise
        warnings.warn(f"Could not load pretrained {name} weights ({e}); "
                      f"falling back to random initialisation.")
        net = fn(weights=None)
    return net, c3, c4


class SharedBackbone(nn.Module):
    """ResNet → (global ⊕ local) visual → FiLM(task) → ⊕ point → trunk → z."""

    def __init__(self, cfg: dict, pretrained: bool | None = None):
        super().__init__()
        m = cfg["model"]
        pretrained = m.get("pretrained", True) if pretrained is None else pretrained
        resnet, c3, c4 = build_resnet(m["backbone"], pretrained)

        self.stem = nn.Sequential(resnet.conv1, resnet.bn1, resnet.relu, resnet.maxpool,
                                  resnet.layer1, resnet.layer2)
        self.layer3 = resnet.layer3
        self.layer4 = resnet.layer4
        self.feat_dim = c4
        self.local_features = bool(m.get("local_features", True))

        vd = int(m.get("visual_dim", 256))
        self.global_proj = nn.Sequential(nn.Linear(c4, vd), nn.LayerNorm(vd), nn.ReLU())
        visual_dim = vd
        if self.local_features:
            self.local_proj = nn.Sequential(nn.Linear(c3 + c4, vd), nn.LayerNorm(vd), nn.ReLU())
            visual_dim += vd

        # Task conditioning: a learned vector per task id, or a projection of a
        # frozen sentence embedding (model.task_encoder = text, see models/language.py)
        ted = int(m["task_embed_dim"])
        self.text_tasks = m.get("task_encoder", "embedding") == "text"
        if self.text_tasks:
            self.task_embedding = nn.Sequential(nn.Linear(text_dim(cfg), ted), nn.ReLU(),
                                                nn.Linear(ted, ted))
        else:
            self.task_embedding = nn.Embedding(count_tasks(cfg), ted)
        self.film = FiLM(ted, visual_dim)

        # Grasp point
        pd = int(m.get("point_embed_dim", 64))
        self.grasp_encoder = GraspPointEncoder(2, pd, int(m.get("point_fourier_freqs", 0)))

        # Trunk
        layers, in_d = [], visual_dim + pd
        for out_d in m["trunk_dims"]:
            layers += [nn.Linear(in_d, out_d), nn.LayerNorm(out_d), nn.ReLU(),
                       nn.Dropout(float(m["dropout"]))]
            in_d = out_d
        self.trunk = nn.Sequential(*layers)
        self.out_dim = in_d
        self._frozen = False
        # Keep ImageNet BatchNorm stats even after unfreezing: re-estimating them on
        # 25 synthetic images collapsed val accuracy to chance (ResNet-50, GPU run).
        self._bn_frozen = bool(pretrained)

    # ── backbone freezing ────────────────────────────────────────────────────

    def backbone_modules(self):
        return [self.stem, self.layer3, self.layer4]

    def backbone_parameters(self):
        for mod in self.backbone_modules():
            yield from mod.parameters()

    def freeze_backbone(self):
        """Freeze ResNet weights *and* BatchNorm statistics."""
        for p in self.backbone_parameters():
            p.requires_grad = False
        self._frozen = True
        self.train(self.training)

    def unfreeze_backbone(self):
        for p in self.backbone_parameters():
            p.requires_grad = True
        self._frozen = False
        self.train(self.training)

    @property
    def frozen(self) -> bool:
        return self._frozen

    def train(self, mode: bool = True):
        super().train(mode)
        if self._frozen or self._bn_frozen:   # the ResNet has no dropout: eval() only pins BN
            for mod in self.backbone_modules():
                mod.eval()
        return self

    # ── forward ──────────────────────────────────────────────────────────────

    def forward(self, image: torch.Tensor, task: torch.Tensor,
                grasp_point: torch.Tensor) -> torch.Tensor:
        """
        image [B, 3, S, S], grasp_point [B, 2] in [-1, 1],
        task  [B] long task ids, or [B, D] sentence embeddings (task_encoder = text)
        → z [B, out_dim]
        """
        f3 = self.layer3(self.stem(image))
        f4 = self.layer4(f3)

        visual = self.global_proj(f4.mean(dim=(2, 3)))
        if self.local_features:
            grid = grasp_point.view(-1, 1, 1, 2).to(f3.dtype)
            l3 = F.grid_sample(f3, grid, mode="bilinear", align_corners=False).flatten(1)
            l4 = F.grid_sample(f4, grid.to(f4.dtype), mode="bilinear",
                               align_corners=False).flatten(1)
            visual = torch.cat([visual, self.local_proj(torch.cat([l3, l4], dim=1))], dim=1)

        visual = self.film(visual, self.task_embedding(task))
        fused = torch.cat([visual, self.grasp_encoder(grasp_point)], dim=1)
        return self.trunk(fused)


class GraspQualityNet(nn.Module):
    """Common base: encoder + classification + stability heads (+ optional physics head)."""

    has_physics = False

    def __init__(self, cfg: dict, pretrained: bool | None = None):
        super().__init__()
        self.encoder = SharedBackbone(cfg, pretrained)
        d = self.encoder.out_dim
        self.cls_head = nn.Linear(d, 1)
        self.reg_head = nn.Linear(d, 1)
        if self.has_physics:
            hd = int(cfg["model"].get("physics_head_dim", 64))
            self.physics_head = nn.Sequential(
                nn.Linear(d, hd), nn.LayerNorm(hd), nn.ReLU(), nn.Dropout(0.2), nn.Linear(hd, 1))
        self._init_heads()

    def _init_heads(self):
        heads = [self.cls_head, self.reg_head]
        if self.has_physics:
            heads += [m for m in self.physics_head.modules() if isinstance(m, nn.Linear)]
        for h in heads:
            nn.init.xavier_uniform_(h.weight)
            nn.init.zeros_(h.bias)

    # convenience pass-throughs used by the trainer
    def freeze_backbone(self):
        self.encoder.freeze_backbone()

    def unfreeze_backbone(self):
        self.encoder.unfreeze_backbone()

    def backbone_parameters(self):
        return self.encoder.backbone_parameters()

    def forward(self, image, task, grasp_point) -> dict:
        """Returns raw (pre-sigmoid) outputs, each [B, 1]. `task`: ids [B] or vectors [B, D]."""
        z = self.encoder(image, task, grasp_point)
        out = {"logit_cls": self.cls_head(z), "pred_stab": self.reg_head(z)}
        if self.has_physics:
            out["pred_physics"] = self.physics_head(z)
        return out

    @torch.no_grad()
    def predict(self, image, task, grasp_point) -> dict:
        """Probabilities in [0, 1], each [B]. Puts the model in eval mode."""
        self.eval()
        out = self(image, task, grasp_point)
        res = {"p_cls": torch.sigmoid(out["logit_cls"]).view(-1),
               "p_stab": torch.sigmoid(out["pred_stab"]).view(-1)}
        if "pred_physics" in out:
            res["p_physics"] = torch.sigmoid(out["pred_physics"]).view(-1)
        return res

    def count_parameters(self, trainable_only: bool = True) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad or not trainable_only)


class ResNetFiLM(GraspQualityNet):
    """Baseline: classification + stability heads."""
    has_physics = False
