<p align="center">
  <img src="docs/assets/banner.svg" width="100%" alt="RSNA Knee MRI: 12 knee findings from one MRI study, our part of the work. Kaggle 2026, rank 880 of 6,629." />
</p>

<p align="center">
  <img alt="Kaggle RSNA 2026" src="https://img.shields.io/badge/Kaggle-RSNA%20Knee%202026-22d3ee?style=flat-square&labelColor=0b1224" />
  <img alt="Final rank" src="https://img.shields.io/badge/final%20rank-880%20of%206%2C629-a78bfa?style=flat-square&labelColor=0b1224" />
  <img alt="Metric" src="https://img.shields.io/badge/metric-macro%20AUC-22d3ee?style=flat-square&labelColor=0b1224" />
</p>

# RSNA Knee Abnormality Detection: our part of the work

> ภาษาไทย: [README.th.md](README.th.md)

Code and experiment notes from the Kaggle competition [RSNA Knee Abnormality Detection](https://www.kaggle.com/competitions/rsna-knee-abnormality-detection), worked on 4–10 October 2026 by team Misa-Amane (Kaggle account `natchapon600176`). Final rank: **880 of 6,629**.

## The task

- **Input:** one knee MRI study, made of several series (sagittal, coronal and axial) with 20–45 slices each.
- **Output:** the probability of 12 findings: ACL, MCL, medial and lateral meniscus, medial, lateral and patellofemoral OA, effusion, synovitis, Baker's cyst, contusion and fracture.
- **Score:** macro AUC over the 12 findings, against labels from expert readers.
- **Rules:** a notebook that finishes in 9 hours with the internet off.
- **The catch:** the training set has 4,407 studies, but only **58** of them have expert labels for all 12 findings. Every training study comes with a free-text radiology report, sometimes not in English, while the roughly 1,300 test studies have no reports. Most training labels therefore have to be read from the reports.

## Results on the public leaderboard

| Date | Submission | Public score |
|---|---|---:|
| 6 Oct | Public stack + 5-fold 2.5D reader (we trained folds 3 and 4 ourselves) | 0.944 |
| 9 Oct | Same, with the reader's Effusion and Synovitis taken from our earlier model | 0.944 |
| 9 Oct | Same as the first row, with the reader's heads retrained on our calibrated labels | 0.944 |
| 10 Oct | One public CoAtNet model, unchanged | 0.949 |
| 10 Oct | That model + our reader at weight 0.30 | 0.949 |

**To be clear, the 0.949 comes from someone else's public model, not from a model we trained.** Our own work is described below. So far it has not moved the leaderboard score above the public baselines we started from.

## What we did

```mermaid
flowchart LR
    classDef data fill:#040814,stroke:#94a3b8,color:#e2e8f0
    classDef ours fill:#0b1224,stroke:#22d3ee,color:#e2e8f0
    classDef pub fill:#0b1224,stroke:#a78bfa,color:#e2e8f0,stroke-dasharray:5 3

    R[Radiology reports]:::data --> L[4 public report-label tables<br/>mostly made by LLMs]:::pub
    L --> C[Calibrate to expert meaning<br/>fit on gold-58]:::ours
    M[MRI DICOM series]:::data --> K[Volume cache<br/>sharded for Kaggle T4]:::ours
    K --> B[2.5D ConvNeXt-T reader<br/>public recipe, folds 3–4 ours]:::ours
    K --> O[Own ConvNeXt-T<br/>5 folds, 9 slices, 224 px]:::ours
    B --> F[Cached backbone features]:::ours
    C --> H[Retrain heads on CPU<br/>in minutes]:::ours
    F --> H
    H --> E[Blend with public models]:::ours
    P[Public stack and<br/>CoAtNet model]:::pub --> E
    E --> S[submission.csv]:::data
```

Dashed boxes are public work we built on; solid boxes are ours.

### 1. Our own 5-fold model

A ConvNeXt-T at 224 px on a cache of 9 slices per series, trained on report labels, with low weight on findings the report does not mention.

- Out-of-fold macro AUC **0.873**; on the 58 expert-labelled studies (gold-58) **0.882**.
- We checked that the submission path (reading DICOM) gives the same pixels as the training cache for all 300 studies we tested.
- Code: `kaggle/rsna-knee-solo/`, `kaggle/rsna-knee-train-solo/`

### 2. Training the 2.5D reader on a Kaggle T4

We trained a published 2.5D ConvNeXt reader recipe ourselves on Kaggle's T4 GPUs, which took several fixes to fit the quota:

- The full volume set is cached as shards and read straight from them, because extracting 110 GB to disk killed the session.
- fp16, micro-batches with gradient accumulation, a memory check before training, and fewer epochs when timing shows it would not finish.
- Our cache gives the same results as the original pipeline (difference ≤ 0.00015).
- Folds 3 and 4 reached gold-58 **0.899** and **0.906**. Together with the 3 public folds, the 5-fold model scores **0.913**.
- We also tried ConvNeXtV2-T (no better and twice as slow) and ResNet-50 (much worse).
- Code: `kaggle/rsna-knee-gpjw/` (`train_gpjw.py`, `cache_cell.py`, `shards.py`, `port_check.py`, `build_*.py`)

### 3. Retraining only the model's "head" on a CPU

A model has a backbone that looks at the images and a head that makes the call. We saved what the backbone sees for every study once. After that, a new head trains in a few minutes without a GPU, so different labelling policies can be compared quickly.

- `feats_gpjw.py` extracts the features, `research/head_lab.py` runs experiments, and `fit_heads.py` trains heads and packs them back into a checkpoint we can submit.
- A head retrained on the original labels matches the original checkpoint (0.909 against 0.908), so the method is a fair way to compare labelling policies.

### 4. What the report labels really mean

Report labels and expert labels do not mean the same thing. On gold-58, how often the expert marks a finding positive depends on how firmly the report states it:

| Finding | Report hedges | Report states it | Report is definite |
|---|---:|---:|---:|
| ACL | 0% | 20% | 100% |
| MCL | 0% | 70% | 100% |
| Effusion | 48% | 89% | 100% |
| Contusion | 22% | 46% | 100% |

The common training labels treat all three grades as about 0.9 positive. We built a new target instead: the probability that an expert would mark the finding positive, fitted on gold-58 (`research/label_calibration.py`, `make_labels_calibrated.py`).

- Reader heads trained on the new target: 5-fold gold-58 **0.9130 → 0.9187**, and Effusion **0.877 → 0.924**.
- Fitting on half of gold-58 and testing on the other half kept the gain (+0.0095 on 2 folds).

### 5. Validation

- Gold-58, out-of-fold scores, and a paired bootstrap for every comparison.
- We wrote down the decision rule before seeing each result and followed it. For example, a fine-tuning round that missed its bar was not submitted.
- Choices made on gold-58 were re-checked by choosing on one half and measuring on the other.
- Scripts: `research/gpjw_*_check.py`, `research/gold_blend_check.py`, `research/per_finding_sources.py`

### 6. Building on the single public model

- We extracted that model's features for all 4,407 studies (`kaggle/rsna-knee-raptor/`) and fixed an out-of-memory crash on the full training set.
- New heads trained on our labels did not beat its own head (0.915 or lower, against 0.9219).
- It is weak on lateral OA (0.774 on gold-58, where our reader gets 0.878), and changing its head did not help. We built a notebook that takes only that column from our reader.

## How LLMs were used, and how we checked them

No code in this repo calls an LLM. The labels we trained on started from four public report-label tables, and the competition host had confirmed on the forum that using LLM APIs to read the reports was allowed. At least three of the four tables were produced by LLMs: `llm_labels_v4_blend`, `labels_llm_gpt56sol` and `qwen_knee_weak_labels`. `make_labels_v0.py` averages the four tables into soft targets and scores each table against gold-58.

We did not take those labels at face value. The table in section 4 compares them with expert labels, and it shows that a report's wording does not map to the expert's call in a fixed way. The calibrated target corrects for that, and it improved gold-58, mostly on effusion.

## What did not work

- Mixing labels 50/50 with out-of-fold predictions: better against report labels, but not against expert labels.
- Fine-tuning the whole model for 4 epochs on the new labels: it moved less than training a new head from scratch.
- Adding gold studies to head training: the model memorised the studies it saw, but unseen studies did not improve.
- Mirror test-time augmentation on the reader: a real but tiny gain (+0.002) for twice the runtime.
- Blending our reader into the public stack or the single public model: gold-58 said it helped, the leaderboard did not move. **Gold-58 cannot be used to decide blends.**
- Per-finding blend weights: chosen on one half of gold-58 and tested on the other, they were no better than a single weight.

Every round, with settings, validation, runtime and score, is in [`runs/LOG.md`](runs/LOG.md).

## Repository layout

```text
kaggle/rsna-knee-gpjw/        Reader training on T4, feature extraction, head training, submission notebook builder
kaggle/rsna-knee-raptor/      Features and head experiments for the single public model, per-finding blend
kaggle/rsna-knee-solo/        Our own model and its submission path
kaggle/rsna-knee-train-solo/  Training for our own model
kaggle/rsna-knee-base-probe/  Runs the submission pipeline on the gold studies to measure it
kaggle/rsna-knee-m448-blend/  Tried blending another public reader into the 0.943 pipeline (4 Oct, scored 0.942, dropped)
kaggle/push_retry.sh          Re-pushes a kernel until the session really starts
kaggle/watch_jobs.py          Terminal view of job and submission status
research/                     Label calibration, head experiments, validation scripts
runs/LOG.md                   Every run: settings, validation, timing, score
docs/                         Validation report (5 Oct) and research notes (9 Oct), in Thai
```

## Run it

The `build_*.py` scripts build Kaggle kernel folders from these files, which are then pushed with the Kaggle CLI:

```bash
python kaggle/rsna-knee-gpjw/build_train.py --user <kaggle-user> --suffix r1 --job ctrl,3,auto,256
bash kaggle/push_retry.sh kaggle/rsna-knee-gpjw-train-r1 NvidiaTeslaT4 6
```

Local smoke tests on synthetic DICOMs, with no GPU or real data:

```bash
python kaggle/rsna-knee-gpjw/smoke_gpjw.py
python kaggle/rsna-knee-raptor/smoke_feats.py
```

Requires Python 3.12, torch, timm, pydicom, pandas, scikit-learn, scipy and opencv-python-headless.

Not in this repo, and needed to run for real: the competition data, the per-study label tables, the model weights, and copies of the public notebooks that the `build_*` scripts read (placed in `research/public_notebooks/`).

## Public work we built on

- The public inference stack that scores 0.943, and the notebook "Stack + 2.5D ConvNeXt MIL" (0.944)
- The 2.5D ConvNeXt reader recipe and checkpoints by `goodpjw2008`
- The single CoAtNet model and its 0.949 notebook by `nartaa`, trained by its author with the external OAI data as well; terms of use are on the author's dataset page
- Public report-label tables (`pilkwang`, `stevenleehans` and the others listed in `make_labels_v0.py`)
- Preprocessing code from `pilkwang`'s baseline (Apache-2.0), called by our own model's pipeline
