"""
Figures for the README (written to docs/figures/).

    python -m tools.make_figures                       # GQS heatmaps of the physics model
    python -m tools.make_figures --checkpoint checkpoints/lang_sbert/baseline/best_model.pt \
           --paraphrases --name paraphrase_heatmaps    # text-task model, unseen wordings

A heatmap colours every pixel by the score the model gives a grasp there, for
each object (columns) and task (rows), so you can see at a glance which part
each task selects.
"""

from __future__ import annotations

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from dataset.geometry import object_layout
from dataset.render import generate_synthetic_image
from inference.inference import GraspPredictor
from models.language import phrase_pool

KEYS = {"gqs": "grasp_quality", "semantic": "semantic_score"}


def task_columns(pred: GraspPredictor, obj: str, paraphrases: bool,
                 index: int = 0) -> list[tuple[str, str]]:
    """[(task given to the model, panel title)] for one object (`index` varies the phrase)."""
    tasks = list(pred.cfg["dataset"]["objects"][obj]["tasks"])
    if not paraphrases:
        return [(t, t) for t in tasks]
    if not pred.text_tasks:
        raise SystemExit("--paraphrases needs a checkpoint trained with model.task_encoder=text")
    cols = []
    object_phrases = pred.cfg["language"].get("object_phrases") or {}
    for t in tasks:
        # prefer an object-specific wording ("slice a tomato") over a generic one
        specific = ((object_phrases.get(obj) or {}).get(t) or {}).get("unseen") or []
        pool = specific or phrase_pool(pred.cfg, obj, t, "unseen")
        phrase = pool[index % len(pool)]
        cols.append((phrase, f"{t}\n“{phrase}”"))
    return cols


def heatmap_figure(pred: GraspPredictor, objects=None, image_index: int = 0, step: int = 4,
                   paraphrases: bool = False, key: str = "gqs"):
    """One column per object, one row per task."""
    ds = pred.cfg["dataset"]
    objects = objects or list(ds["objects"])
    n_rows = max(len(ds["objects"][o]["tasks"]) for o in objects)
    fig, axes = plt.subplots(n_rows, len(objects), figsize=(2.7 * len(objects), 3.2 * n_rows + 1.0),
                             squeeze=False)
    S = pred.img_size
    im = None
    for c, obj in enumerate(objects):
        ocfg = ds["objects"][obj]
        regions = object_layout(obj, ocfg, min(image_index, len(ocfg["images"]) - 1), ds,
                                pred.cfg["project"]["seed"])
        image = generate_synthetic_image(obj, regions, S)
        cols = task_columns(pred, obj, paraphrases, index=c)
        for r, (task, title) in enumerate(cols):
            ax = axes[r, c]
            hm = pred.heatmap(image, task, step=step, key=KEYS[key])
            ax.imshow(image)
            im = ax.imshow(hm, extent=(0, S, S, 0), cmap="RdYlGn", vmin=0, vmax=1, alpha=0.6,
                           interpolation="bilinear")
            ax.set_title(f"{obj} | {title}", fontsize=8)
            ax.set_axis_off()
        for r in range(len(cols), n_rows):
            axes[r, c].set_axis_off()
    fig.tight_layout(rect=(0, 0.15, 1, 1))
    cax = fig.add_axes((0.3, 0.1, 0.4, 0.025))
    fig.colorbar(im, cax=cax, orientation="horizontal",
                 label="Grasp Quality Score" if key == "gqs" else "semantic score")
    return fig


def main(argv=None):
    p = argparse.ArgumentParser(description="README figures")
    p.add_argument("--checkpoint", default="checkpoints/physics/best_model.pt")
    p.add_argument("--out_dir", default="docs/figures")
    p.add_argument("--name", default="gqs_heatmaps")
    p.add_argument("--paraphrases", action="store_true",
                   help="text-task model: use held-out (unseen) task wordings as the tasks")
    p.add_argument("--key", choices=list(KEYS), default="gqs")
    p.add_argument("--objects", default=None, help="comma-separated subset")
    p.add_argument("--step", type=int, default=4)
    a = p.parse_args(argv)

    pred = GraspPredictor(a.checkpoint)
    fig = heatmap_figure(pred, a.objects.split(",") if a.objects else None, step=a.step,
                         paraphrases=a.paraphrases, key=a.key)
    os.makedirs(a.out_dir, exist_ok=True)
    path = os.path.join(a.out_dir, f"{a.name}.png")
    fig.savefig(path, dpi=100)
    plt.close(fig)
    print(f"Saved {path}")


if __name__ == "__main__":
    main()
