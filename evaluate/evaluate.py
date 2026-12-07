"""
Evaluation: loads the trained checkpoints, evaluates them on the test split,
prints a Baseline-vs-Physics comparison and writes plots, results.json and a
Markdown report to <output_dir>/eval/.

Run: python run.py --stage eval      (or python -m evaluate.evaluate)
"""

from __future__ import annotations

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from dataset.dataloader import build_dataloaders
from models import build_model
from train.trainer import load_checkpoint
from utils.common import load_config, resolve_device, to_builtin
from utils.metrics import (compute_classification_metrics, compute_gqs,
                           compute_object_breakdown, compute_ranking_metrics,
                           compute_region_breakdown, compute_regression_metrics,
                           compute_group_accuracy, compute_task_breakdown)
from utils.visualization import (plot_calibration_curve, plot_confusion_matrix,
                                 plot_gqs_distribution, plot_model_comparison,
                                 plot_per_object_accuracy)

MODEL_LABELS = {"baseline": "Baseline", "physics": "Physics",
                "baseline@seen": "Baseline/seen", "baseline@unseen": "Baseline/unseen",
                "physics@seen": "Physics/seen", "physics@unseen": "Physics/unseen"}


@torch.no_grad()
def collect_predictions(model, loader, device) -> dict:
    model.eval()
    keys = ("labels", "probs", "stab_t", "stab_p", "phys_t", "phys_p")
    acc = {k: [] for k in keys}
    meta = {"tasks": [], "objects": [], "regions": [], "images": [], "phrases": []}
    for batch in loader:
        out = model(batch["image"].to(device), batch["task"].to(device),
                    batch["grasp_point"].to(device))
        acc["labels"].append(batch["label"].numpy())
        acc["stab_t"].append(batch["stability"].numpy())
        acc["phys_t"].append(batch["physics"].numpy())
        acc["probs"].append(torch.sigmoid(out["logit_cls"]).cpu().view(-1).numpy())
        acc["stab_p"].append(torch.sigmoid(out["pred_stab"]).cpu().view(-1).numpy())
        if "pred_physics" in out:
            acc["phys_p"].append(torch.sigmoid(out["pred_physics"]).cpu().view(-1).numpy())
        meta["tasks"] += list(batch["task_name"])
        meta["objects"] += list(batch["object_name"])
        meta["regions"] += list(batch["region"])
        meta["images"] += list(batch["image_name"])
        meta["phrases"] += list(batch["phrase"])
    res = {k: (np.concatenate(v) if v else None) for k, v in acc.items()}
    res.update(meta)
    return res


def compute_all_metrics(pred: dict, inf_cfg: dict) -> dict:
    labels, probs = pred["labels"], pred["probs"]
    gqs = compute_gqs(probs, pred["stab_p"], pred["phys_p"], inf_cfg)
    groups = [f"{i}|{t}" for i, t in zip(pred["images"], pred["tasks"])]
    out = {
        "cls": compute_classification_metrics(labels, probs),
        "reg": compute_regression_metrics(pred["stab_t"], pred["stab_p"]),
        "phys": (compute_regression_metrics(pred["phys_t"], pred["phys_p"])
                 if pred["phys_p"] is not None else None),
        "rank": {**compute_ranking_metrics(labels, gqs, groups, "gqs_"),
                 **compute_ranking_metrics(labels, probs, groups, "sem_")},
        "task": compute_task_breakdown(labels, probs, pred["tasks"]),
        "obj": compute_object_breakdown(labels, probs, pred["objects"]),
        "region": compute_region_breakdown(labels, probs, pred["regions"]),
        "phrase": ({} if pred["phrases"] == pred["tasks"] else
                   compute_group_accuracy(labels, probs, pred["phrases"], "phrase_acc_")),
    }
    out["gqs"] = gqs
    return out


def checkpoint_eval_config(ckpt: dict, cfg: dict) -> dict:
    """
    Architecture, image size and language settings come from the checkpoint (they must match
    what the network was trained with); data, paths and inference settings from `cfg`.
    """
    train_cfg = ckpt["config"]
    eval_cfg = json.loads(json.dumps(cfg))
    eval_cfg["model"] = train_cfg["model"]
    eval_cfg["dataset"]["image_size"] = train_cfg["dataset"]["image_size"]
    if "language" in train_cfg:
        eval_cfg["language"] = train_cfg["language"]
    return eval_cfg


def evaluate_checkpoint(ckpt_path: str, cfg: dict, data_dir: str, device,
                        split: str = "test", phrase_set: str | None = None) -> dict:
    ckpt = load_checkpoint(ckpt_path)
    model_type = ckpt.get("model_type") or ("physics" if "physics" in ckpt_path else "baseline")
    eval_cfg = checkpoint_eval_config(ckpt, cfg)
    model = build_model(eval_cfg, model_type, pretrained=False)
    model.load_state_dict(ckpt["state_dict"])
    model.to(device)

    loader = build_dataloaders(eval_cfg, data_dir, splits=(split,), verbose=False,
                               phrase_set=phrase_set)[split]
    pred = collect_predictions(model, loader, device)
    metrics = compute_all_metrics(pred, cfg["inference"])
    return {"model_type": model_type, "epoch": ckpt.get("epoch"), "pred": pred,
            "phrase_set": phrase_set, **metrics}


# ─────────────────────────────────────────────────────────────────────────────
# Reporting
# ─────────────────────────────────────────────────────────────────────────────

SUMMARY_ROWS = [
    ("Accuracy", "cls", "accuracy", True),
    ("Precision", "cls", "precision", True),
    ("Recall", "cls", "recall", True),
    ("F1", "cls", "f1", True),
    ("AUROC", "cls", "auroc", True),
    ("Avg. precision", "cls", "avg_precision", True),
    ("Brier ↓", "cls", "brier", False),
    ("ECE ↓", "cls", "ece", False),
    ("Stability MSE ↓", "reg", "mse", False),
    ("Stability Spearman", "reg", "spearman", True),
    ("Top-1 grasp (GQS)", "rank", "gqs_top1_success", True),
    ("Ranking mAP (GQS)", "rank", "gqs_mean_ap", True),
    ("Top-1 grasp (semantic)", "rank", "sem_top1_success", True),
]


def summary_table(results: dict) -> list[tuple]:
    rows = []
    for name, group, key, higher in SUMMARY_ROWS:
        rows.append((name, [results[m][group].get(key, float("nan")) for m in results], higher))
    if any(results[m]["phys"] for m in results):
        for label, key, higher in (("Physics MSE ↓", "mse", False),
                                   ("Physics Spearman", "spearman", True)):
            rows.append((label, [results[m]["phys"][key] if results[m]["phys"] else float("nan")
                                 for m in results], higher))
    return rows


def print_comparison_table(results: dict) -> str:
    names = [MODEL_LABELS.get(m, m) for m in results]
    cw = max(14, max(len(n) for n in names) + 2)          # column width
    rule = "=" * (30 + cw * len(names) + 14)
    lines = ["", rule,
             f"  {'Metric':<26}" + "".join(f"{n:>{cw}}" for n in names)
             + (("     Δ(P−B)" if names == ["Baseline", "Physics"] else "   Δ(2nd−1st)")
                if len(names) == 2 else ""),
             rule]
    for label, vals, higher in summary_table(results):
        line = f"  {label:<26}" + "".join(f"{v:>{cw}.4f}" for v in vals)
        if len(vals) == 2 and vals[0] == vals[0] and vals[1] == vals[1]:
            d = vals[1] - vals[0]
            better = (d > 0) == higher if abs(d) > 1e-9 else None
            mark = "" if better is None else (" ✓" if better else " ✗")
            line += f"   {d:+.4f}{mark}"
        lines.append(line)
    lines.append(rule)
    for title, group in (("Per-task accuracy", "task"), ("Per-object accuracy", "obj"),
                         ("Per-region accuracy", "region"), ("Per-phrase accuracy", "phrase")):
        keys = sorted(set().union(*[results[m].get(group, {}).keys() for m in results]))
        if not keys:
            continue
        lines.append(f"\n── {title} ──")
        for k in keys:
            lines.append(f"  {k.split('_acc_')[-1]:<20}" + "".join(
                f"  {MODEL_LABELS.get(m, m)}: {results[m].get(group, {}).get(k, float('nan')):.4f}"
                for m in results))
    text = "\n".join(lines)
    print(text)
    return text


def save_plots(results: dict, out_dir: str, thresholds: dict | None = None) -> None:
    os.makedirs(out_dir, exist_ok=True)
    for m, r in results.items():
        name = MODEL_LABELS.get(m, m)
        labels, probs = r["pred"]["labels"], r["pred"]["probs"]
        figs = {
            "confusion": plot_confusion_matrix(labels, (probs >= 0.5).astype(int),
                                               f"{name} — confusion matrix"),
            "calibration": plot_calibration_curve(labels, probs, f"{name} — calibration"),
            "per_object": plot_per_object_accuracy(r["obj"], f"{name} — per-object accuracy"),
            "gqs_dist": plot_gqs_distribution(r["gqs"], labels, f"{name} — GQS distribution",
                                              thresholds),
        }
        for tag, fig in figs.items():
            fig.savefig(os.path.join(out_dir, f"{m.replace('@', '_')}_{tag}.png"), dpi=130)
            plt.close(fig)

    if len(results) >= 1:
        comp = {MODEL_LABELS.get(m, m): {**r["cls"], **r["rank"]} for m, r in results.items()}
        fig = plot_model_comparison(comp, ["accuracy", "f1", "auroc", "avg_precision",
                                           "gqs_top1_success", "gqs_mean_ap"],
                                    "Test metrics")
        fig.savefig(os.path.join(out_dir, "comparison_bar.png"), dpi=130)
        plt.close(fig)
    print(f"\nPlots saved to {out_dir}")


def write_markdown_report(results: dict, path: str) -> None:
    names = [MODEL_LABELS.get(m, m) for m in results]
    lines = ["# Test-set evaluation", "",
             "| Metric | " + " | ".join(names) + " |",
             "|---|" + "---:|" * len(names)]
    for label, vals, _ in summary_table(results):
        lines.append(f"| {label} | " + " | ".join(f"{v:.4f}" for v in vals) + " |")
    lines += ["", "Checkpoint epochs: " + ", ".join(
        f"{MODEL_LABELS.get(m, m)} = {r['epoch']}" for m, r in results.items()), ""]
    with open(path, "w") as f:
        f.write("\n".join(lines))


def run_evaluation(cfg: dict | str = "config/config.yaml", data_dir: str | None = None,
                   models=("baseline", "physics"), split: str = "test") -> dict:
    if isinstance(cfg, str):
        cfg = load_config(cfg)
    data_dir = data_dir or cfg["paths"]["data_dir"]
    device = resolve_device(cfg["project"].get("device", "auto"))
    out_dir = os.path.join(cfg["paths"]["output_dir"], "eval")

    results = {}
    for m in models:
        ckpt_path = os.path.join(cfg["paths"]["checkpoint_dir"], m, "best_model.pt")
        if not os.path.exists(ckpt_path):
            print(f"No checkpoint for {m} at {ckpt_path} — skipping (train it first).")
            continue
        text_tasks = load_checkpoint(ckpt_path)["config"]["model"].get("task_encoder") == "text"
        if not text_tasks:
            print(f"Evaluating {m} on {split} …")
            results[m] = evaluate_checkpoint(ckpt_path, cfg, data_dir, device, split)
            continue
        # Text tasks: once with the training phrasings, once with held-out paraphrases.
        for phrase_set in ("seen", "unseen"):
            print(f"Evaluating {m} on {split} with {phrase_set} task phrasings …")
            results[f"{m}@{phrase_set}"] = evaluate_checkpoint(ckpt_path, cfg, data_dir, device,
                                                               split, phrase_set)

    if not results:
        print("Nothing to evaluate.")
        return {}

    print_comparison_table(results)
    save_plots(results, out_dir, cfg["inference"].get("thresholds"))
    write_markdown_report(results, os.path.join(out_dir, "report.md"))

    serializable = {m: {k: v for k, v in r.items() if k not in ("pred", "gqs")}
                    for m, r in results.items()}
    with open(os.path.join(out_dir, "results.json"), "w") as f:
        json.dump(to_builtin(serializable), f, indent=2)
    print(f"Results saved to {os.path.join(out_dir, 'results.json')}")
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default="config/config.yaml")
    p.add_argument("--profile", default=None)
    p.add_argument("--data_dir", default=None)
    p.add_argument("--split", default="test", choices=["train", "val", "test"])
    p.add_argument("--set", dest="overrides", action="append", default=[])
    a = p.parse_args()
    run_evaluation(load_config(a.config, a.profile, a.overrides), a.data_dir, split=a.split)
