# SemGrasp-Minor — Task-Aware Semantic Grasp Quality Prediction

Given **an image of an object**, **a candidate grasp point** and **a task**
(`use` or `handover`), predict whether the grasp is right for that task, how
stable it is and how physically plausible it is. The three predictions are
fused into a **Grasp Quality Score (GQS)** that ranks the candidates.

> *Use* a mug → grab the handle. *Hand over* a mug → hold the body so the other
> person can take the handle. Same object, same point, different answer.

Two models are compared:

| Model | Heads | Training signal |
|---|---|---|
| **Baseline** — ResNet + FiLM | semantic, stability | BCE + MSE |
| **Physics** — ResNet + FiLM + physics head | semantic, stability, physics | BCE + MSE + gated physics losses (consistency, ranking, region margin) |

---

## Quick start

```bash
pip install -r requirements.txt          # CPU-only machine: install torch/torchvision from
                                         # https://download.pytorch.org/whl/cpu first
python run.py --stage all --profile smoke   # ~30 s end-to-end check, no downloads
python run.py --stage all --profile cpu     # ~25 min on a laptop CPU, learns the task well
python run.py --stage all                   # full config: ResNet-50 (ImageNet), 60 epochs — use a GPU
pytest                                      # 43 tests, ~1 min on CPU
```

`--stage all` = generate dataset → train baseline → train physics → evaluate → demo.

---

## Project structure

```
config/config.yaml           every hyperparameter + profiles (smoke, cpu)
run.py                       CLI entry point (stages, --profile, --set overrides)
dataset/
  geometry.py                layouts, augmentation transform, stability & physics targets, sampling
  render.py                  procedural object renderer (no photos needed)
  generate_dataset.py        balanced, leak-free, self-verifying dataset generator
  dataloader.py              Dataset/DataLoader; augments layout + grasp point together
models/
  film.py                    FiLM (identity init) + Fourier grasp-point encoder
  baseline.py                shared encoder (global + point-aligned local features) + 2 heads
  physics.py                 + physics head
losses/losses.py             BaselineLoss, PhysicsLoss (+ consistency / ranking / region-margin)
train/trainer.py             training loop: freezing, warm-up, AMP, early stopping, checkpoints
evaluate/evaluate.py         test evaluation, Baseline-vs-Physics table, plots, report.md
inference/inference.py       GraspPredictor (score / rank candidates), demo, CLI for your own images
tune/hyperparameter_tune.py  Optuna TPE + median pruning → tuned config file
utils/                       config helpers, metrics, plots, logger
tests/                       pytest suite (dataset invariants, models, losses, metrics, end-to-end)
```

---

## Workflow

### 1. Generate the dataset
```bash
python run.py --stage dataset            # → data/{train,val,test,full_dataset,metadata}.json + preview.png
```
The generator prints a verification report and **refuses to save a dataset that fails it**:

* every point labelled with region *R* lies inside *R* and inside no other region (overlapping
  boxes no longer produce ambiguous labels); off-object points keep a margin from every region;
* equal sample count per (object, region, task) cell, plus off-object negatives;
* no duplicate (image, task, x, y) inputs anywhere → no train/test leakage;
* `|corr(label, stability)| < 0.35` — the regression targets don't leak the label.

`data/preview.png` shows every layout with sampled points (green = correct grasp for the task).

### 2. Train
```bash
python run.py --stage train --model baseline      # or physics, or both (default)
tensorboard --logdir runs/                        # scalars, per-task/object/region accuracy, figures
```
Outputs per model in `checkpoints/<model>/`: `best_model.pt`, `test_metrics.json`,
`learning_curves.png`, `history.json`, `config_used.yaml`.

### 3. Evaluate
```bash
python run.py --stage eval
```
Prints the Baseline-vs-Physics table (classification, calibration, stability/physics regression,
grasp-ranking metrics, per-task/object/region accuracy) and writes `outputs/eval/`:
`results.json`, `report.md`, confusion matrices, calibration curves, GQS histograms, comparison bars.

### 4. Inference / grasp ranking
```bash
python run.py --stage demo --model physics        # all objects, both tasks → outputs/demo/*.png
python -m inference.inference --model physics --image my_mug.jpg --task use --points "40,100 110,120"
```
```python
from inference.inference import GraspPredictor
pred = GraspPredictor("checkpoints/physics/best_model.pt")
ranked = pred.rank(pil_image, [(40, 100), (110, 120), (200, 30)], task="use")
# best-first list of dicts with keys: grasp_x, grasp_y, task, semantic_score,
# stability_score, physics_score (physics model only), grasp_quality (%), verdict
```
All candidates are scored in one batched forward pass.

### 5. Hyperparameter tuning (optional)
```bash
python run.py --stage tune --model physics --trials 30
python run.py --stage train --model physics --config outputs/tune/best_config_physics.yaml
```
Each trial runs the real trainer for `trial_epochs`, reports the monitored validation metric every
epoch and is pruned by the median rule; the best parameters are written back into a complete config.

### Configuration
* `--profile smoke|cpu` merges a preset from `profiles:` in `config.yaml`.
* `--set key.sub=value` overrides anything (repeatable), e.g.
  `--set model.backbone=resnet34 --set training.epochs=30 --set dataset.split.strategy=image_holdout`.
* `--epochs`, `--device`, `--data_dir`, `--trials` are shortcuts.

---

## Method

### Synthetic world
Five objects (mug, knife, glass, hammer, pan), each with two parts and a correct part per task.
Each of an object's five image names is a different **layout**: the first uses the configured
boxes, the others are deterministic scaled / shifted / mirrored variants. Every record stores
its own layout, and the loader renders exactly that picture, so image, grasp point and label
always agree. Real photos can be used instead by setting `dataset.image_root`
(coordinates given in the photo's pixel frame with `image_width` / `image_height`).

`dataset.split.strategy: image_holdout` holds out whole layouts for validation/test to measure
generalisation to unseen arrangements.

### Targets
```
label      = 1  iff the grasp lies in the task's correct region            (task dependent)
stability  = 0.5 · geometric(x, y) + 0.5 · region_prior(region)              (task independent)
physics    = aperture_fit · (½ · torque + ½ · edge_margin)                    (task independent)
               torque       = 1 − |p − centre_of_mass| / half-diagonal   (region densities: a hammer
                                                                          head is heavy)
               edge_margin  = distance to the part's border / half its short side   (slip)
               aperture_fit = 1 if the part fits in the gripper, exp(−excess/aperture) otherwise
             off-object points have physics = 0
```
The physics target is deliberately *different* from stability, so the physics head learns
something the stability head does not (centre-of-mass and gripper constraints).

### Model
```
image ─ ResNet ─┬─ layer4 ─ global avg-pool ─ proj ─┐
                └─ layer3/4 sampled at (x, y) ─ proj ┴─ FiLM(task) ─┐
(x, y) ─ Fourier features ─ MLP ────────────────────────────────────┴─ trunk ─ heads
```
* **Point-aligned local features** (`model.local_features`): the feature maps are bilinearly
  sampled at the grasp point, so the network sees *what part is under the gripper*. Set it to
  `false` for the global-features-only ablation.
* **FiLM** `γ = 1 + Δγ(task)`, `β(task)` with zero-initialised projections: the layer starts as the
  exact identity and learns task-specific modulation.
* Backbone optionally frozen for the first epochs (weights *and* BatchNorm statistics), then trained
  with a lower learning rate (`optimizer.backbone_lr_mult`).

### Losses
```
Baseline: L = BCE(cls) + λ_reg · MSE(σ(stab), stability)
Physics : L = BCE(cls) + λ_reg · MSE(σ(stab), stability)
            + [epoch > physics_warmup_epochs] λ_physics · ( λ_consist · MSE(σ(phys), physics)
                                                          + λ_rank    · pairwise hinge(pos > neg + m)
                                                          + λ_region  · margin hinge(pos > 0.6, neg < 0.4) )
```
The ranking loss averages over valid (positive, negative) pairs only. Checkpoints are selected on
`training.monitor` (default: validation `L_cls + λ_reg · L_reg`, identical for both models).

### Grasp Quality Score
```
Baseline: GQS = α · p_semantic + (1 − α) · p_stability                    α = 0.60
Physics : GQS = (α · p_semantic + β · p_stability + γ · p_physics) / (α + β + γ)
                                                                α, β, γ = 0.60, 0.25, 0.15
Verdict : ≥ 80 Excellent · ≥ 60 Acceptable · ≥ 40 Poor · else Reject     (inference.thresholds)
```

### Metrics
Accuracy / precision / recall / F1 / AUROC / average precision, Brier score and ECE (calibration),
MSE / MAE / Spearman / Pearson / R² for the stability and physics heads, accuracy per task, object
and region, and **grasp-ranking metrics**: candidates sharing an (image, task) form one ranking
problem — *top-1 grasp success* is the fraction where the highest-GQS candidate is a correct grasp,
plus mean average precision.

---

## Results

Measured on a laptop CPU (16 threads, no GPU) with `--profile cpu`: ResNet-18 trained from
scratch, 128 px images, 150 samples per cell (3,300 samples), 12 epochs, ~10 min per model.
Test sets: 330 samples (stratified) / 640 samples (image holdout). These are single runs (seed 42).

| Test metric | Stratified split<br>Baseline | Stratified split<br>Physics | Unseen layouts¹<br>Baseline | Unseen layouts¹<br>Physics |
|---|---:|---:|---:|---:|
| Accuracy | 0.997 | 0.997 | 0.975 | 0.975 |
| F1 | 0.997 | 0.997 | 0.974 | 0.974 |
| AUROC | 1.000 | 1.000 | 0.997 | 0.995 |
| ECE ↓ | 0.008 | 0.008 | 0.018 | 0.017 |
| Stability MSE ↓ / Spearman | 0.004 / 0.88 | 0.007 / 0.75 | 0.006 / 0.80 | 0.006 / 0.74 |
| Physics MSE ↓ / Spearman | — | 0.031 / 0.56 | — | 0.033 / 0.45 |
| Top-1 grasp success (GQS) | 1.00 | 1.00 | 0.90 | 0.90 |
| Top-1 grasp success (semantic only) | 1.00 | 1.00 | 1.00 | 1.00 |
| Demo: top-1 in correct region | 10/10 | 10/10 | 10/10 | 10/10 |

¹ `--set dataset.split.strategy=image_holdout`: layout 4 of every object is used only for
validation and layout 5 only for testing, so the test pictures were never seen in training.

What the numbers say:
* The task-semantic problem is solved, and it carries over to unseen layouts, so the network
  reads the picture instead of memorising coordinates.
* On this synthetic data the physics losses don't improve semantic accuracy; the semantic head
  is already saturated. What the physics model adds is a third, calibrated output (physical
  plausibility) that the baseline doesn't have.
* On unseen layouts, ranking by GQS is slightly worse than ranking by the semantic score
  alone (0.90 vs 1.00 top-1). The stability/physics terms can lift a stable but wrong grasp
  above an uncertain correct one. Raise `inference.alpha` if task correctness must dominate.

The full configuration (`python run.py --stage all`: ImageNet ResNet-50, 224 px, 10,750 samples,
60 epochs) is meant for a GPU and was not run here.

---

## Google Colab
```python
!git clone <your-repo-url> semgrasp && cd semgrasp
!pip install -r requirements.txt
!python run.py --stage all                                   # GPU runtime recommended
# keep artefacts on Drive:
# !python run.py --stage all --set paths.checkpoint_dir=/content/drive/MyDrive/semgrasp/ckpt
```

## License
MIT — see [LICENSE](LICENSE).
