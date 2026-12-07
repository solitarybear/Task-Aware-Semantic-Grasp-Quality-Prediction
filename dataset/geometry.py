"""
Geometry of the synthetic grasp world — the single source of truth used by the
generator (to create labels / targets) and by the data loader (to keep targets
consistent with augmented images).

Coordinate convention: pixel coordinates (x right, y down) on a square canvas
of `size` pixels; boxes are [x1, y1, x2, y2] with inclusive corners.
"""

from __future__ import annotations

import math
import random
from typing import Iterable

import numpy as np

OUTSIDE = "outside"


# ─────────────────────────────────────────────────────────────────────────────
# Boxes & layouts
# ─────────────────────────────────────────────────────────────────────────────

def in_bbox(x: float, y: float, bbox: Iterable[float]) -> bool:
    x1, y1, x2, y2 = bbox
    return x1 <= x <= x2 and y1 <= y <= y2


def union_box(regions: dict) -> list[float]:
    boxes = np.array(list(regions.values()), dtype=float)
    return [boxes[:, 0].min(), boxes[:, 1].min(), boxes[:, 2].max(), boxes[:, 3].max()]


def region_of(x: float, y: float, regions: dict) -> str:
    """Region containing the point, or 'outside'. Ties (box overlap) → first in order."""
    for name, box in regions.items():
        if in_bbox(x, y, box):
            return name
    return OUTSIDE


def affine_layout(regions: dict, points: list[tuple[float, float]], size: float,
                  flip: bool = False, scale: float = 1.0,
                  shift: tuple[float, float] = (0.0, 0.0)):
    """
    Mirror (optional) → scale about the object's centre → shift.
    The same transform is applied to every box and every point, so image,
    grasp point and region membership always stay consistent.
    """
    def fx(x):
        return (size - 1 - x) if flip else x

    boxes = {}
    for name, (x1, y1, x2, y2) in regions.items():
        a, b = sorted((fx(x1), fx(x2)))
        boxes[name] = [a, y1, b, y2]
    pts = [(fx(x), y) for x, y in points]

    ux1, uy1, ux2, uy2 = union_box(boxes)
    cx, cy = (ux1 + ux2) / 2.0, (uy1 + uy2) / 2.0
    tx, ty = shift

    def t(x, y):
        return cx + scale * (x - cx) + tx, cy + scale * (y - cy) + ty

    out_boxes = {}
    for name, (x1, y1, x2, y2) in boxes.items():
        a = t(x1, y1)
        b = t(x2, y2)
        out_boxes[name] = [a[0], a[1], b[0], b[1]]
    out_pts = [t(x, y) for x, y in pts]
    return out_boxes, out_pts


def clamp_shift(regions: dict, points: list[tuple[float, float]], size: float,
                scale: float, shift: tuple[float, float], flip: bool,
                margin: float = 1.0) -> tuple[float, float]:
    """Largest shift (≤ requested) that keeps every box and point on the canvas."""
    boxes, pts = affine_layout(regions, points, size, flip, scale, (0.0, 0.0))
    xs = [v for b in boxes.values() for v in (b[0], b[2])] + [p[0] for p in pts]
    ys = [v for b in boxes.values() for v in (b[1], b[3])] + [p[1] for p in pts]

    def fit(requested, lo, hi):
        # [lo, hi] = shifts that keep everything on canvas; if the content is larger
        # than the canvas (lo > hi) centre it instead.
        return float(np.clip(requested, lo, hi)) if lo <= hi else (lo + hi) / 2.0

    tx = fit(shift[0], margin - min(xs), (size - 1 - margin) - max(xs))
    ty = fit(shift[1], margin - min(ys), (size - 1 - margin) - max(ys))
    return tx, ty


def fit_transform(regions: dict, points: list[tuple[float, float]], size: float,
                  flip: bool, scale: float, shift: tuple[float, float],
                  margin: float = 1.0) -> tuple[float, tuple[float, float]]:
    """
    Adjust a requested (scale, shift) so every box and point stays on the canvas:
    the scale is capped so the content fits, then the shift is clamped.
    """
    boxes, pts = affine_layout(regions, points, size, flip, 1.0, (0.0, 0.0))
    xs = [v for b in boxes.values() for v in (b[0], b[2])] + [p[0] for p in pts]
    ys = [v for b in boxes.values() for v in (b[1], b[3])] + [p[1] for p in pts]
    span = max(max(xs) - min(xs), max(ys) - min(ys), 1e-6)
    scale = min(scale, (size - 1 - 2 * margin) / span)
    return scale, clamp_shift(regions, points, size, scale, shift, flip, margin)


def scale_regions(regions: dict, factor: float, as_int: bool = True) -> dict:
    out = {}
    for name, box in regions.items():
        vals = [v * factor for v in box]
        out[name] = [int(round(v)) for v in vals] if as_int else vals
    return out


def object_layout(obj_name: str, obj_cfg: dict, image_index: int, ds_cfg: dict,
                  seed: int) -> dict:
    """
    Layout (region boxes, integer pixels in the `image_size` frame) of the
    `image_index`-th image of an object. Image 0 uses the configured boxes; the
    others are deterministic random variants (scale / shift / mirror) so the
    model has to look at the picture rather than memorise coordinates.
    """
    ref = ds_cfg["reference_size"]
    size = ds_cfg["image_size"]
    regions = {k: [float(v) for v in box] for k, box in obj_cfg["regions"].items()}

    if image_index > 0:
        var = ds_cfg.get("layout_variation", {})
        image_name = obj_cfg["images"][image_index]
        rng = random.Random(f"{seed}|{obj_name}|{image_name}")
        s_lo, s_hi = var.get("scale", [1.0, 1.0])
        scale = rng.uniform(s_lo, s_hi)
        flip = rng.random() < var.get("flip_prob", 0.0)
        ms = var.get("max_shift", 0)
        shift = (rng.uniform(-ms, ms), rng.uniform(-ms, ms))
        scale, shift = fit_transform(regions, [], ref, flip, scale, shift, margin=2.0)
        regions, _ = affine_layout(regions, [], ref, flip, scale, shift)

    layout = scale_regions(regions, size / ref, as_int=True)
    # Clip to canvas
    for name, (x1, y1, x2, y2) in layout.items():
        layout[name] = [max(0, x1), max(0, y1), min(size - 1, x2), min(size - 1, y2)]
    return layout


# ─────────────────────────────────────────────────────────────────────────────
# Regression targets (both task independent ⇒ no label leakage)
# ─────────────────────────────────────────────────────────────────────────────

def geometric_score(x: float, y: float, img_size: int = 224) -> float:
    """Workspace geometry: prefer points near the image centre, away from its border."""
    cx = cy = img_size / 2.0
    max_dist = math.sqrt(2) * cx
    dist_center = math.hypot(x - cx, y - cy)
    norm_center = 1.0 - dist_center / max_dist

    dist_edge = min(x, y, img_size - x, img_size - y)
    norm_edge = float(np.clip(dist_edge / (img_size / 2.0), 0.0, 1.0))
    return 0.6 * norm_center + 0.4 * norm_edge


def compute_stability(x: float, y: float, region: str, region_priors: dict,
                      img_size: int = 224) -> float:
    """
    stability = 0.5 · geometric(x, y) + 0.5 · region_prior(region)
    The task is NOT used — it only determines the binary label.
    """
    geo = geometric_score(x, y, img_size)
    prior = region_priors.get(region, 0.60)
    return float(np.clip(0.5 * geo + 0.5 * prior, 0.0, 1.0))


def center_of_mass(regions: dict, density: dict) -> tuple[float, float]:
    total, mx, my = 0.0, 0.0, 0.0
    for name, (x1, y1, x2, y2) in regions.items():
        m = max(x2 - x1, 1e-6) * max(y2 - y1, 1e-6) * float(density.get(name, 1.0))
        total += m
        mx += m * (x1 + x2) / 2.0
        my += m * (y1 + y2) / 2.0
    return mx / total, my / total


def physics_score(x: float, y: float, region: str, regions: dict,
                  phys_cfg: dict, scale: float = 1.0) -> float:
    """
    Physical plausibility of a single-point (parallel-jaw) grasp in [0, 1]:

        torque   = 1 − |p − COM| / object_half_diagonal     (gravity torque arm)
        edge     = distance to the region border / half the region's short side
                   (slip margin — grasps on a border slide off)
        aperture = 1 if the region's short side fits in the gripper,
                   exp(−excess / aperture) otherwise
        physics  = aperture · (w_t · torque + w_e · edge) / (w_t + w_e)

    Off-object points score 0. `scale` = image_size / reference_size, used to
    express the gripper aperture in the current pixel frame.
    """
    if region == OUTSIDE or region not in regions:
        return 0.0

    density = phys_cfg.get("region_density", {})
    comx, comy = center_of_mass(regions, density)
    ux1, uy1, ux2, uy2 = union_box(regions)
    half_diag = max(math.hypot(ux2 - ux1, uy2 - uy1) / 2.0, 1e-6)
    torque = float(np.clip(1.0 - math.hypot(x - comx, y - comy) / half_diag, 0.0, 1.0))

    x1, y1, x2, y2 = regions[region]
    w, h = max(x2 - x1, 1e-6), max(y2 - y1, 1e-6)
    margin = min(x - x1, x2 - x, y - y1, y2 - y)
    edge = float(np.clip(margin / (min(w, h) / 2.0), 0.0, 1.0))

    aperture = float(phys_cfg.get("gripper_max_aperture", 60)) * scale
    minor = min(w, h)
    fit = 1.0 if minor <= aperture else math.exp(-(minor - aperture) / aperture)

    w_t = float(phys_cfg.get("w_torque", 0.5))
    w_e = float(phys_cfg.get("w_edge", 0.5))
    return float(np.clip(fit * (w_t * torque + w_e * edge) / (w_t + w_e), 0.0, 1.0))


def compute_targets(x: float, y: float, region: str, regions: dict,
                    ds_cfg: dict, img_size: int) -> tuple[float, float]:
    """(stability, physics) for a point — used by generator and augmentation."""
    stab = compute_stability(x, y, region, ds_cfg["region_stability_prior"], img_size)
    phys = physics_score(x, y, region, regions, ds_cfg.get("physics", {}),
                         scale=img_size / ds_cfg["reference_size"])
    return stab, phys


# ─────────────────────────────────────────────────────────────────────────────
# Sampling
# ─────────────────────────────────────────────────────────────────────────────

def sample_point_in_region(rng: random.Random, region: str, regions: dict,
                           max_tries: int = 2000, reject=None):
    """Uniform integer point inside `region` but inside no other region's box."""
    x1, y1, x2, y2 = (int(v) for v in regions[region])
    others = [b for n, b in regions.items() if n != region]
    for _ in range(max_tries):
        x, y = rng.randint(x1, x2), rng.randint(y1, y2)
        if any(in_bbox(x, y, b) for b in others):
            continue
        if reject is not None and reject(x, y):
            continue
        return x, y
    return None


def sample_point_outside(rng: random.Random, regions: dict, size: int,
                         margin: float = 4.0, max_tries: int = 5000, reject=None):
    """Uniform integer point at least `margin` px away from every region box."""
    grown = [[b[0] - margin, b[1] - margin, b[2] + margin, b[3] + margin]
             for b in regions.values()]
    for _ in range(max_tries):
        x, y = rng.randint(0, size - 1), rng.randint(0, size - 1)
        if any(in_bbox(x, y, b) for b in grown):
            continue
        if reject is not None and reject(x, y):
            continue
        return x, y
    return None
