"""
Inference: score / rank grasp candidates with a trained checkpoint.

    from inference.inference import GraspPredictor
    pred = GraspPredictor("checkpoints/physics/best_model.pt")
    ranked = pred.rank(pil_image, [(40, 100), (110, 120)], task="use")
    # a model trained with model.task_encoder = text also takes any sentence:
    ranked = pred.rank(pil_image, [(40, 100), (110, 120)], task="take a sip from it")

CLI
    python run.py --stage demo --model physics                  # synthetic demo, all objects
    python -m inference.inference --model physics --image photo.jpg --task use \
           --points "40,100 110,120 200,30"                     # your own image
"""

from __future__ import annotations

import argparse
import os
import random
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import numpy as np
import torch
from PIL import Image

from dataset.dataloader import image_transform
from dataset.geometry import (OUTSIDE, object_layout, region_of, sample_point_in_region,
                              sample_point_outside)
from dataset.render import generate_synthetic_image
from models import build_model
from models.language import PhraseBank
from train.trainer import load_checkpoint
from utils.common import load_config, normalize_point, resolve_device, task_vocabulary
from utils.metrics import compute_gqs, gqs_verdict


class GraspPredictor:
    """Wraps a checkpoint; scores batches of grasp candidates in a single forward pass."""

    def __init__(self, ckpt_path: str, device=None, inference_cfg: dict | None = None):
        if not os.path.exists(ckpt_path):
            raise FileNotFoundError(f"No checkpoint at {ckpt_path}. Train a model first.")
        ckpt = load_checkpoint(ckpt_path)
        self.cfg = ckpt["config"]
        self.model_type = ckpt.get("model_type", "baseline")
        self.epoch = ckpt.get("epoch")
        self.inf_cfg = inference_cfg or self.cfg["inference"]
        self.img_size = int(self.cfg["dataset"]["image_size"])
        self.tasks = task_vocabulary(self.cfg)
        self.device = device or resolve_device(self.cfg["project"].get("device", "auto"))

        self.text_tasks = self.cfg["model"].get("task_encoder", "embedding") == "text"
        self.phrases = PhraseBank(self.cfg) if self.text_tasks else None
        self.model = build_model(self.cfg, self.model_type, pretrained=False)
        self.model.load_state_dict(ckpt["state_dict"])
        self.model.to(self.device).eval()
        self.transform = image_transform(self.img_size)

    def task_tensor(self, task, n: int) -> torch.Tensor:
        """Model input for `task`, repeated n times: ids [n], or sentence vectors [n, D]."""
        if not self.text_tasks:
            return torch.full((n,), self.task_id(task), dtype=torch.long, device=self.device)
        if not isinstance(task, str):
            raise ValueError("This model takes the task as text, e.g. task='pass it to someone'")
        phrase = self.phrases.canonical(task) if task in self.tasks else task
        vec = torch.from_numpy(self.phrases.vector(phrase).copy()).to(self.device)
        return vec.unsqueeze(0).expand(n, -1)

    def task_id(self, task) -> int:
        if isinstance(task, str):
            if task not in self.tasks:
                raise ValueError(f"Unknown task {task!r}; known: {sorted(self.tasks)}")
            return self.tasks[task]
        return int(task)

    @torch.no_grad()
    def score(self, image: Image.Image, points, task) -> list[dict]:
        """Score candidates (pixel coords of `image`), returned in input order."""
        if not points:
            return []
        image = image.convert("RGB")
        sx, sy = self.img_size / image.width, self.img_size / image.height
        img_t = self.transform(image).unsqueeze(0).to(self.device)
        n = len(points)
        grasp = torch.tensor([normalize_point(x * sx, y * sy, self.img_size) for x, y in points],
                             dtype=torch.float32, device=self.device)
        task_t = self.task_tensor(task, n)
        p = self.model.predict(img_t.expand(n, -1, -1, -1), task_t, grasp)
        p = {k: v.cpu().numpy() for k, v in p.items()}
        gqs = compute_gqs(p["p_cls"], p["p_stab"], p.get("p_physics"), self.inf_cfg)

        th = self.inf_cfg.get("thresholds")
        results = []
        for i, (x, y) in enumerate(points):
            pct = round(float(gqs[i]) * 100, 1)
            results.append({
                "grasp_x": x, "grasp_y": y, "task": task,
                "semantic_score": round(float(p["p_cls"][i]) * 100, 1),
                "stability_score": round(float(p["p_stab"][i]) * 100, 1),
                "physics_score": (round(float(p["p_physics"][i]) * 100, 1)
                                  if "p_physics" in p else None),
                "grasp_quality": pct,
                "verdict": gqs_verdict(pct, th),
            })
        return results

    @torch.no_grad()
    def heatmap(self, image: Image.Image, task, step: int = 4, batch_size: int = 256,
                key: str = "grasp_quality") -> np.ndarray:
        """
        Score a dense grid of grasp points (every `step` px of the model's input frame).
        Returns an [S/step, S/step] array in [0, 1] of `key`: grasp_quality (GQS) or
        semantic_score / stability_score / physics_score.
        """
        image = image.convert("RGB")
        S = self.img_size
        coords = np.arange(step // 2, S, step)
        pts = [(x * image.width / S, y * image.height / S) for y in coords for x in coords]
        vals = []
        for i in range(0, len(pts), batch_size):
            vals += [r[key] / 100.0 for r in self.score(image, pts[i:i + batch_size], task)]
        return np.asarray(vals, dtype=np.float32).reshape(len(coords), len(coords))

    def rank(self, image: Image.Image, points, task) -> list[dict]:
        """Candidates sorted best-first by Grasp Quality Score."""
        return sorted(self.score(image, points, task),
                      key=lambda r: r["grasp_quality"], reverse=True)


# Backwards-compatible functional API ----------------------------------------

def load_model(ckpt_path: str, model_type: str | None = None):
    pred = GraspPredictor(ckpt_path)
    return pred.model, pred.cfg


def rank_grasp_candidates(predictor: GraspPredictor, image, candidates, task):
    return predictor.rank(image, candidates, task)


# ─────────────────────────────────────────────────────────────────────────────
# Demo
# ─────────────────────────────────────────────────────────────────────────────

def demo_candidates(regions: dict, size: int, per_region: int = 4, n_outside: int = 2,
                    seed: int = 0) -> list[tuple[int, int]]:
    """Region centres + random interior points of every region + a few off-object points."""
    rng = random.Random(seed)
    pts = []
    for name, (x1, y1, x2, y2) in regions.items():
        c = (int((x1 + x2) / 2), int((y1 + y2) / 2))
        if region_of(*c, regions) == name:
            pts.append(c)
        for _ in range(per_region):
            p = sample_point_in_region(rng, name, regions)
            if p is not None:
                pts.append(p)
    for _ in range(n_outside):
        p = sample_point_outside(rng, regions, size, margin=6)
        if p is not None:
            pts.append(p)
    return pts


def _print_ranking(title: str, ranked: list, regions: dict | None):
    print(f"\n  {title}")
    for i, r in enumerate(ranked, 1):
        reg = region_of(r["grasp_x"], r["grasp_y"], regions) if regions else "-"
        phys = f" | Phys {r['physics_score']:5.1f}%" if r["physics_score"] is not None else ""
        print(f"   #{i:<2} ({r['grasp_x']:3d},{r['grasp_y']:3d}) {reg:<8} | "
              f"GQS {r['grasp_quality']:5.1f}% | Sem {r['semantic_score']:5.1f}% | "
              f"Stab {r['stability_score']:5.1f}%{phys} → {r['verdict']}")


def demo(model_type: str = "baseline", cfg: dict | None = None, objects=None,
         image_index: int = 0, top_k: int = 5, save: bool = True) -> dict:
    """
    Synthetic ranking demo: for each object and task, rank candidates spread over
    all regions (+ off-object points) and check that the best one lies in the
    task's correct region. Returns {"correct": n, "total": n, "details": [...]}.
    """
    import matplotlib.pyplot as plt
    from utils.visualization import draw_grasp_candidates

    cfg = cfg or load_config()
    ckpt_path = os.path.join(cfg["paths"]["checkpoint_dir"], model_type, "best_model.pt")
    if not os.path.exists(ckpt_path):
        print(f"No checkpoint found at {ckpt_path}. Train first.")
        return {"correct": 0, "total": 0, "details": []}

    pred = GraspPredictor(ckpt_path, inference_cfg=cfg["inference"])
    tcfg = pred.cfg  # layouts must match the training image size
    ds = tcfg["dataset"]
    out_dir = os.path.join(cfg["paths"]["output_dir"], "demo")
    os.makedirs(out_dir, exist_ok=True)
    print(f"Loaded {model_type} checkpoint (epoch {pred.epoch})")

    objects = objects or list(ds["objects"])
    correct, details = 0, []
    for obj in objects:
        ocfg = ds["objects"][obj]
        idx = min(image_index, len(ocfg["images"]) - 1)
        regions = object_layout(obj, ocfg, idx, ds, tcfg["project"]["seed"])
        image = generate_synthetic_image(obj, regions, pred.img_size)
        cands = demo_candidates(regions, pred.img_size, seed=tcfg["project"]["seed"])

        n_tasks = len(ocfg["tasks"])
        fig, axes = plt.subplots(1, n_tasks, figsize=(5.2 * n_tasks, 5.4))
        axes = np.atleast_1d(axes)
        print(f"\n{'=' * 78}\n  {obj.upper()}  ({ocfg['images'][idx]})  — {model_type}\n{'=' * 78}")
        for ax, (task, tc) in zip(axes, ocfg["tasks"].items()):
            ranked = pred.rank(image, cands, task)
            best_region = region_of(ranked[0]["grasp_x"], ranked[0]["grasp_y"], regions)
            ok = best_region == tc["correct_region"]
            correct += ok
            details.append({"object": obj, "task": task, "best_region": best_region,
                            "correct_region": tc["correct_region"], "ok": ok,
                            "best_gqs": ranked[0]["grasp_quality"]})
            _print_ranking(f"task = {task} ({tc['action']}) — expected region: "
                           f"{tc['correct_region']}  → top-1 in {best_region} "
                           f"{'✓' if ok else '✗'}", ranked[:top_k], regions)
            draw_grasp_candidates(
                ax, image, ranked,
                f"{obj} | {task} ({tc['action']}) | expect {tc['correct_region']} "
                f"{'✓' if ok else '✗'}", annotate_top=3)
        fig.tight_layout()
        if save:
            fig.savefig(os.path.join(out_dir, f"{model_type}_{obj}.png"), dpi=120)
        plt.close(fig)

    total = len(details)
    print(f"\nTop-1 grasp in the correct region: {correct}/{total}")
    if save:
        print(f"Visualisations saved to {out_dir}/")
    return {"correct": correct, "total": total, "details": details}


def main():
    p = argparse.ArgumentParser(description="Grasp ranking inference")
    p.add_argument("--config", default="config/config.yaml")
    p.add_argument("--model", choices=["baseline", "physics"], default="baseline")
    p.add_argument("--checkpoint", default=None,
                   help="checkpoint file (default: <paths.checkpoint_dir>/<model>/best_model.pt)")
    p.add_argument("--image", default=None, help="path to an RGB image (omit for synthetic demo)")
    p.add_argument("--task", default="use",
                   help="task name (use / handover); text-task models also take any sentence")
    p.add_argument("--points", default=None, help='candidates as "x,y x,y …" in image pixels')
    p.add_argument("--object", default=None, help="synthetic demo: restrict to one object")
    p.add_argument("--image_index", type=int, default=0)
    a = p.parse_args()
    cfg = load_config(a.config)

    if a.image is None:
        demo(a.model, cfg, [a.object] if a.object else None, a.image_index)
        return

    if not a.points:
        p.error("--points is required with --image")
    pts = [tuple(int(float(v)) for v in s.split(",")) for s in a.points.split()]
    ckpt = a.checkpoint or os.path.join(cfg["paths"]["checkpoint_dir"], a.model, "best_model.pt")
    pred = GraspPredictor(ckpt, inference_cfg=cfg["inference"])
    image = Image.open(a.image).convert("RGB")
    ranked = pred.rank(image, pts, a.task)
    _print_ranking(f"{a.image} | task = {a.task!r}", ranked, None)

    import matplotlib.pyplot as plt
    from utils.visualization import plot_grasp_candidates
    out = os.path.join(cfg["paths"]["output_dir"], "demo",
                       f"{pred.model_type}_{os.path.splitext(os.path.basename(a.image))[0]}_"
                       f"{''.join(c if c.isalnum() else '_' for c in a.task)[:40]}.png")
    os.makedirs(os.path.dirname(out), exist_ok=True)
    fig = plot_grasp_candidates(image, ranked, f"{a.task} — {a.model}")
    fig.savefig(out, dpi=120)
    plt.close(fig)
    print(f"\nSaved {out}")


if __name__ == "__main__":
    main()
