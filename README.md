# SemGrasp-Minor — Task-Aware Semantic Grasp Quality Prediction

**Task-conditioned visual ranking.** Given **an image of an object**, **a task** (a label such as
`use` / `handover`, or a plain-English sentence such as *"pass it to someone"*) and **candidate
points** on the image, the model scores every point for how well it serves that task and ranks
them. For each point it predicts whether the grasp is right for the task, how stable it is and how
physically plausible it is. The three predictions are fused into a **Grasp Quality Score (GQS)**.

> *Use* a mug → grab the handle. *Hand over* a mug → hold the body so the other
> person can take the handle. Same object, same point, different answer.

![GQS heatmaps](docs/figures/gqs_heatmaps.png)
*Grasp Quality Score of every pixel (physics model, CPU run). Top row: task "use"; bottom row:
"handover". Green parts are where the model would grasp. The knife is held by the handle for both
tasks, which is the configured rule.*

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
pytest                                      # 53 tests, ~1 min on CPU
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
  language.py                sentence tasks: frozen text encoders + seen/unseen phrase bank
losses/losses.py             BaselineLoss, PhysicsLoss (+ consistency / ranking / region-margin)
train/trainer.py             training loop: freezing, warm-up, AMP, early stopping, checkpoints
evaluate/evaluate.py         test evaluation, Baseline-vs-Physics table, plots, report.md
inference/inference.py       GraspPredictor (score / rank candidates), demo, CLI for your own images
tune/hyperparameter_tune.py  Optuna TPE + median pruning → tuned config file
utils/                       config helpers, metrics, plots, logger (TensorBoard, MLflow)
tools/
  real_photos.py             annotated phone photos → test set (makesense.ai CSV or simple CSV)
  make_figures.py            GQS heatmaps for the README
notebooks/full_gpu_run.ipynb full ResNet-50 run on a free Colab / Kaggle GPU
docs/figures/                figures used in this README
tests/                       pytest suite (dataset invariants, models, losses, metrics, language,
                             real-photo tool, MLflow, end-to-end)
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

`data/preview.png` shows every layout with sampled points (green = correct grasp for the task):

![Dataset preview](docs/figures/dataset_preview.png)

### 2. Train
```bash
python run.py --stage train --model baseline      # or physics, or both (default)
tensorboard --logdir runs/                        # scalars, per-task/object/region accuracy, figures
```
Outputs per model in `checkpoints/<model>/`: `best_model.pt`, `test_metrics.json`,
`learning_curves.png`, `history.json`, `config_used.yaml`.

**Experiment tracking.** Add `--mlflow` to log every run's parameters, per-epoch metrics, test
metrics and plots to MLflow (a local SQLite file, no account needed; `pip install mlflow`):
```bash
python run.py --stage train --mlflow
mlflow ui --backend-store-uri sqlite:///mlruns.db      # compare runs at http://127.0.0.1:5000
```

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
All candidates are scored in one batched forward pass. `pred.heatmap(image, task)` scores a dense
grid (used for the figures above; `python -m tools.make_figures`).

![Demo: ranked candidates on a mug](docs/figures/demo_mug.png)
*`--stage demo` output: candidates coloured by GQS, top 3 labelled. Left: "use" → handle;
right: "handover" → body.*

### 5. Hyperparameter tuning (optional)
```bash
python run.py --stage tune --model physics --trials 30
python run.py --stage train --model physics --config outputs/tune/best_config_physics.yaml
```
Each trial runs the real trainer for `trial_epochs`, reports the monitored validation metric every
epoch and is pruned by the median rule; the best parameters are written back into a complete config.

### 6. Tasks as sentences (natural-language conditioning)
```bash
L="--model baseline --set model.task_encoder=text --set paths.checkpoint_dir=checkpoints/lang --set paths.output_dir=outputs/lang"
python run.py --stage train $L          # pip install sentence-transformers (downloads MiniLM, 90 MB)
python run.py --stage eval  $L          # reports seen phrasings vs unseen paraphrases
python -m inference.inference --checkpoint checkpoints/lang/baseline/best_model.pt \
       --image mug.jpg --points "40,100 110,120" --task "could you hand this to my friend"
```
The task id embedding is replaced by a **frozen sentence encoder** (`language.encoder: sbert`,
all-MiniLM-L6-v2 from Hugging Face; only a small projection on top is trained). Each task has two
disjoint sets of phrasings in `config.yaml`: `seen` ones for training and `unseen` paraphrases kept
for testing (*"slice a tomato"*, *"lend it to your neighbour"*). The evaluation reports both, plus
accuracy per phrase. `language.encoder: hashing` swaps in a bag-of-words encoder with no
pretraining, as the control.

### 7. Your own photos
```bash
# photos/mug/IMG_0001.jpg, photos/knife/IMG_0007.jpg, …  + one box per part, drawn in
# https://www.makesense.ai (labels = part names: handle, body, blade, head) → export "Single CSV file"
python -m tools.real_photos --photos photos --annotations labels.csv --out data_real
python run.py --stage eval --data_dir data_real --set dataset.image_root=photos
```
The tool samples candidates in every labelled part and on the background, labels them per task with
the same rule as the synthetic data, and writes `data_real/preview.png` to check the boxes.
`--split 0.6,0.2,0.2` splits by photo instead, for fine-tuning on real images.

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
* **Task input** (`model.task_encoder`): a learned embedding per task id, or (`text`) a small MLP on
  top of a frozen sentence embedding of the task description.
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

### Tasks given as sentences: unseen paraphrases

Same CPU setup (baseline model, stratified split, 330 test samples). The test is run twice: with
the phrasings used in training, and with paraphrases the model never saw.

| Task encoder | Test accuracy, seen phrasings | Test accuracy, **unseen** paraphrases | "use" task, unseen | Top-1 grasp, unseen |
|---|---:|---:|---:|---:|
| Frozen sentence encoder (MiniLM) | 0.970 | **0.958** | 0.958 | 1.00 |
| Bag of words (no pretraining) | 0.994 | 0.779 | 0.588 | 0.79 |

![Paraphrase heatmaps](docs/figures/paraphrase_heatmaps.png)
*Sentence-encoder model; every task wording in this figure was held out from training.*

* Both encoders learn the training phrasings. With new wording, the bag-of-words model falls to
  near chance on "use" (*"drive a nail into the wall"*, *"fill a cup from it"*: 0 %), because those
  words never appeared in training. The pretrained encoder keeps 0.958.
* The "use" column is the real test. Wording a bag-of-words model doesn't know ends up treated
  like "handover", so its handover accuracy stays high (0.970) whatever the sentence says. Knife
  phrases are always right, because the knife is held by the handle for both tasks.
* The pretrained encoder's weak spot is rare words: *"saute the mushrooms"* is right only 20 % of
  the time, while *"fry some vegetables"* is right 100 %. One cause may be that "saute" is rare
  text for MiniLM.
* The sentence-encoder model stopped early: its best checkpoint was epoch 4 (of 12), while the
  bag-of-words model's was epoch 12. That may account for part of its lower accuracy on seen
  phrasings. These are single runs (seed 42).

### Full configuration on a GPU

[`notebooks/full_gpu_run.ipynb`](notebooks/full_gpu_run.ipynb) on one Kaggle T4: ImageNet
ResNet-50, 224 px, 10,750 samples, up to 60 epochs with early stopping, mixed precision.
Test sets: 1,080 samples (stratified) / 2,164 samples (image holdout). About 12–34 min per
model, ~2.1 h for the whole notebook. Single runs, seed 42.

| Test metric | Stratified split<br>Baseline | Stratified split<br>Physics | Unseen layouts<br>Baseline | Unseen layouts<br>Physics |
|---|---:|---:|---:|---:|
| Accuracy | 0.996 | 0.996 | 0.980 | **0.995** |
| F1 | 0.996 | 0.996 | 0.978 | **0.994** |
| AUROC | 1.000 | 1.000 | 0.998 | 0.999 |
| ECE ↓ | 0.003 | 0.004 | 0.017 | **0.005** |
| Stability MSE ↓ / Spearman | 0.0009 / 0.97 | 0.0006 / 0.98 | 0.0022 / 0.93 | 0.0015 / 0.94 |
| Physics MSE ↓ / Spearman | — | 0.002 / 0.97 | — | 0.005 / 0.94 |
| Top-1 grasp success (GQS) | 1.00 | 1.00 | 0.90 | 1.00 |
| Top-1 grasp success (semantic only) | 1.00 | 1.00 | 1.00 | 1.00 |

| Task encoder (sentences) | Accuracy, seen phrasings | Accuracy, **unseen** paraphrases | "use" task, unseen | Top-1 grasp, unseen |
|---|---:|---:|---:|---:|
| Frozen sentence encoder (MiniLM) | 0.997 | **0.935** | 0.996 | 0.92 |
| Bag of words (no pretraining) | 0.997 | 0.750 | 0.598 | 0.78 |

* The pretrained ResNet-50 learns the stability and physics targets far better than the small
  CPU model (physics Spearman 0.97 vs 0.56), so at this scale the physics output is a reliable
  third signal rather than a rough one.
* On unseen layouts the physics model is ahead of the baseline (0.995 vs 0.980 accuracy, 3×
  lower calibration error). Its top-1 lead (1.00 vs 0.90) is one image–task pair out of 10, so
  treat that part as anecdotal.
* The language result holds at full scale: with unfamiliar wording the bag-of-words model drops
  to 0.60 on "use" (*"take a sip"*: 6 %), the sentence encoder stays at 0.996. The sentence
  encoder's weak spot moved to one handover paraphrase, *"could you offer this to my colleague"*
  (53 %).
* The first GPU run collapsed to chance the epoch the backbone was unfrozen: BatchNorm
  re-estimated its statistics on only 25 synthetic images. Pretrained backbones now keep their
  ImageNet BN statistics (the weights still fine-tune); the numbers above are from after that fix.

### Real photos

25 real photos from the web (5 per object: mugs, knives, glasses incl. beer mugs and wine glasses,
hammers, pans), 224 px, with one hand-drawn box per part. `tools.real_photos` sampled 1,400
labelled points (43 % positive), scored for both tasks. Evaluated with the CPU-profile and the GPU
(stratified) checkpoints above, without any training on real images (section 7).

| Test metric | CPU ResNet-18<br>Baseline | CPU ResNet-18<br>Physics | GPU ResNet-50<br>Baseline | GPU ResNet-50<br>Physics |
|---|---:|---:|---:|---:|
| Accuracy | 0.551 | 0.569 | **0.661** | 0.634 |
| F1 | 0.532 | 0.552 | 0.500 | 0.442 |
| AUROC | 0.581 | 0.596 | **0.754** | 0.671 |
| ECE ↓ | 0.415 | 0.403 | 0.314 | 0.352 |
| Top-1 grasp success (GQS) | 0.50 | 0.54 | 0.52 | 0.56 |
| Top-1 grasp success (semantic only) | 0.40 | 0.54 | 0.62 | 0.60 |

* The small CPU models trained from scratch don't transfer at all: accuracy is at the level of
  always answering "bad grasp" (0.571) and AUROC is barely above 0.5. On the object they can't tell
  the parts apart (blade 0.12–0.18, head 0.33–0.40).
* The ImageNet-pretrained ResNet-50 transfers partly: AUROC 0.75, and it rejects points off the
  object 96 % of the time (CPU: 80 %). It is still far from its 0.996 on synthetic images, and it is
  cautious (recall 0.40: it misses many good grasps). Its ImageNet pretraining (millions of real
  photos) is what makes the difference.
* On real photos the physics model is not better than the baseline (AUROC 0.67 vs 0.75): the
  physics targets were learnt on synthetic shapes and don't carry over either.
* The cause is the domain gap: the models learnt flat drawn shapes at fixed places, while real
  photos have textures, backgrounds, reflections and objects in any position and size. Closing it
  needs real training images (`--split 0.6,0.2,0.2` to fine-tune on part of the photos) or much
  more varied synthetic data.
* Small test set (25 photos, single run): treat these numbers as a rough indication.

---

## GPU run (Kaggle or Colab)

[`notebooks/full_gpu_run.ipynb`](notebooks/full_gpu_run.ipynb) clones the repo, installs the
requirements, runs a smoke test, then the full configuration and the extra experiments, and packs
the reports into `results.zip`. The whole notebook takes about 2 h on a T4.

**Kaggle (recommended: runs in the background, browser can be closed)**
1. kaggle.com → **Create → New Notebook → File → Import Notebook**, and paste the notebook's
   GitHub URL.
2. Right panel → *Session options*: **Accelerator = GPU T4 x2**, **Internet = on** (needs a
   phone-verified account).
3. **Save Version → Save & Run All (Commit)**. Close the tab if you like; the run continues
   (12 h limit, 30 GPU-hours per week free).
4. When the version shows *Successful*: open it → **Output** tab → download `results.zip`.

**Colab (quicker to start, but the tab must stay open)**
1. Open the [Colab link](https://colab.research.google.com/github/solitarybear/Task-Aware-Semantic-Grasp-Quality-Prediction/blob/main/notebooks/full_gpu_run.ipynb).
2. **Runtime → Change runtime type → T4 GPU**, then **Runtime → Run all**.
3. Keep the tab open and the computer awake: free Colab disconnects idle sessions and deletes
   the files. The last cell downloads `results.zip`.

Both clone the latest `main` on every run, so pushed changes are picked up automatically.

## License
MIT — see [LICENSE](LICENSE).
