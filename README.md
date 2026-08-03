# AquaNet: a controlled study of tuning-protocol effects

Research code for a controlled study of tuning-protocol effects in visual water-condition
classification. **The proposed AquaNet architecture does _not_ outperform the strongest
baselines on macro-F1 — it ranks 9th of 10.** It attains the lowest uncalibrated expected
calibration error of the ten models evaluated, with a fitted temperature of 1.098 against
1.591–2.753 for all baselines, at 7.61M parameters.

The finding of the paper is not an architecture. It is that giving every model the same
learning rate is not a neutral control: within an identical six-trial tuning grid the
best-to-worst validation macro-F1 spread ranges from 0.032 for AquaNet to 0.190 for
ResNet-50, and correcting for that reverses the ranking.

Everything needed to check every number in the paper — per-run metrics, per-image
predictions, all statistics, all figure and table scripts — is in this repository, and runs
without a GPU and without the images.

```bash
pip install -r requirements.txt
./scripts/reproduce.sh analysis     # ~1 minute, no GPU, no data needed
```

---

## Headline results

Ten architectures, five seeds each (7, 21, 42, 1337, 2024), every model at its own
validation-selected learning rate. Selection is on validation macro-F1; test values are
reported, never used to choose. AquaNet variants in bold.

| Model | Params (M) | Test acc. ± sd | Test macro-F1 ± sd |
|---|---:|---:|---:|
| Swin-T | 27.52 | 0.9283 ± 0.0082 | 0.9053 ± 0.0094 |
| DeiT-S | 21.67 | 0.9162 ± 0.0053 | 0.8871 ± 0.0077 |
| ConvNeXt-T | 27.83 | 0.9162 ± 0.0071 | 0.8851 ± 0.0102 |
| ResNet-50 | 23.52 | 0.9087 ± 0.0125 | 0.8798 ± 0.0152 |
| DenseNet-121 | 6.96 | 0.9063 ± 0.0116 | 0.8751 ± 0.0140 |
| **AquaNet-hier** | 10.50 | 0.9040 ± 0.0094 | 0.8716 ± 0.0127 |
| **AquaNet-no-neck** | 7.61 | 0.9030 ± 0.0069 | 0.8701 ± 0.0069 |
| EfficientNet-B0 | 4.02 | 0.8965 ± 0.0061 | 0.8668 ± 0.0072 |
| **AquaNet-full** | 10.53 | 0.8979 ± 0.0129 | 0.8661 ± 0.0165 |
| MobileNetV2 | 2.23 | 0.8815 ± 0.0159 | 0.8425 ± 0.0205 |

Under Holm-corrected paired seed-level tests, the **top five are statistically
indistinguishable** (Swin-T vs DeiT-S / ConvNeXt-T / ResNet-50 / DenseNet-121:
p_Holm = 0.303, 0.303, 0.303, 0.175). Swin-T *does* significantly exceed AquaNet-full
(p_Holm = 0.0085) and AquaNet-no-neck (p_Holm = 0.0199). The published AquaNet
configuration also sits below its own unmodified DenseNet-121 backbone, despite 3.57M more
parameters.

### Calibration — the one axis where removing the proposed modules wins

| Model | Fitted T | ECE raw | ECE calibrated | Test macro-F1 |
|---|---:|---:|---:|---:|
| **AquaNet-no-neck** | 1.098 | 0.0397 | 0.0304 | 0.8701 |
| Swin-T | 2.300 | 0.0528 | 0.0301 | 0.9053 |
| DenseNet-121 | 1.591 | 0.0605 | 0.0345 | 0.8751 |
| ConvNeXt-T | 1.987 | 0.0608 | 0.0322 | 0.8851 |
| DeiT-S | 1.863 | 0.0621 | 0.0328 | 0.8871 |
| ResNet-50 | 1.836 | 0.0642 | 0.0428 | 0.8798 |
| **AquaNet-hier** | 1.619 | 0.0692 | 0.0328 | 0.8716 |
| **AquaNet-full** | 1.640 | 0.0700 | 0.0374 | 0.8661 |
| EfficientNet-B0 | 2.753 | 0.0763 | 0.0324 | 0.8668 |
| MobileNetV2 | 2.390 | 0.0879 | 0.0387 | 0.8425 |

Read this table with three caveats, all of which are in the paper:

- **The ECE ranking is a ranking, not a significant difference.** AquaNet-no-neck vs Swin-T
  on raw ECE gives p = 0.083, p_Holm = 0.380. What *is* significant is the fitted
  temperature: measured as distance from the ideal T = 1, AquaNet-no-neck is closer than
  **all nine** other models, Holm-corrected p ≤ 0.0276 throughout.
- **After temperature scaling the advantage disappears.** All ten models converge into
  0.0301–0.0428 and Swin-T edges AquaNet-no-neck by 0.0003 (p = 0.89).
- **AquaNet-no-neck is the less accurate model**, by 0.0352 macro-F1. Both columns are in
  the same table for that reason.

T = 1.098 is slightly *above* one, so this is a near-ideal model rather than a timid one —
a model that hedged everything would fit T < 1.

<p align="center">
  <img src="figures/png/temperature.png" width="49%" alt="Fitted temperature per model, with the ideal T=1 marked">
  <img src="figures/png/calibration.png" width="49%" alt="ECE before and after temperature scaling, and reliability curves">
</p>
<p align="center">
  <img src="figures/png/protocol_sensitivity.png" width="49%" alt="Best-to-worst validation macro-F1 spread within the identical six-trial grid">
  <img src="figures/png/ranking.png" width="49%" alt="Five-seed test macro-F1 with 95% confidence intervals">
</p>

*Top left: the fitted temperature result. Top right: it disappears after temperature
scaling. Bottom left: the protocol-sensitivity measurement the paper is built on. Bottom
right: the five-seed ranking. Vector PDFs of these and 17 other figures are in `figures/`.*

---

## What is in here

```
aquanet/            models, data pipeline, metrics, and paper_data.py (the single
                    source of truth for every number in the paper)
train.py            one training run per invocation, final protocol only
evaluate.py         calibration | abstention | binary | corruptions | complexity |
                    zeroshot | adapt | gradcam | deletion
select_lr.py        per-model LR selection from the Stage T sweep; --table for the appendix
aggregate.py        seed-level statistics, Holm correction, prediction-level tests
scripts/            reproduce.sh, make_figures.py, make_tables.py, and the three
                    auxiliary experiments (classical baselines, shortcut probe, dataset stats)
results/            every result JSON, plus runs/ with per-run metrics + config + env
predictions/        per-image labels, probabilities and predictions for all 222 runs
figures/ tables/    every generated figure (PDF/PNG) and table (.tex + .csv)
manifests/          split file lists with MD5 and dimensions
```

`results/`, `predictions/`, `figures/` and `tables/` are shipped deliberately: anyone can
recompute every statistic in the paper without a GPU and without the images.

### Reproducing

```bash
./scripts/reproduce.sh analysis   # statistics -> tables -> figures, from JSON alone
./scripts/reproduce.sh full       # retrain all 222 runs; needs a GPU and the images
```

Order in `full`: Stage T learning-rate sweep → `select_lr.py` → five-seed finals →
Stage B factorial → evaluation tasks → `aggregate.py` → tables → figures.

---

## A note on what this code can and cannot reproduce

> `train.py` implements the final (Phase 4) protocol. The earlier-protocol results
> discussed in the AquaNet Evolution section were produced by a superseded pipeline whose
> defects are documented in that section; those per-run metrics are preserved in
> `results/runs/` and are not re-runnable from this code.

Those defects — selection on validation NLL rather than macro-F1, a different loss for the
baselines than for AquaNet, one learning rate for a pretrained trunk and 3.5M fresh
parameters, doubled class balancing, head and neck confounded, and no per-image outputs —
are the mechanism behind the paper's result, which is why the corrected protocol is the only
one shipped.

---

## Data availability

**No images are distributed here.**

- **D1** (2,799 images, the primary set) originates from the public Kaggle dataset
  [`vasundharadixit1826/real-and-ai-data`](https://www.kaggle.com/datasets/vasundharadixit1826/real-and-ai-data)
  and **contains AI-generated imagery alongside photographs**. It is consolidated, audited
  and extended in this work — it is not introduced or released as a novel dataset.
  Redistribution here would create a licensing problem, so it is excluded.
- **D2** (213 frames) and **D3** (146 images) were collected from public web and video
  sources for adaptation and out-of-distribution testing respectively.
- **`manifests/`** carries the file list, MD5 and pixel dimensions for every image in each
  split. That is enough to rebuild the exact splits from the original source without
  redistributing anything.

Fixed split: 1,956 train / 416 validation / 427 test. Never resampled.

---

## Known limitations

Read these before using any number here.

- **Source–label confounding.** A classifier trained on **file metadata alone** — width,
  height, aspect ratio, pixel count, file size, bytes per pixel and JPEG quantisation tables,
  with no pixel content whatsoever — reaches **0.6918 accuracy** against a **0.3513** majority
  baseline. Six colour moments reach 0.7190. 2,645 of 2,799 D1 images sit in a resolution
  group spanning more than one split. Absolute accuracy on D1 is inflated relative to any
  field deployment. *Relative* rankings are unaffected: every model sees identical inputs and
  splits. Reproduce with `python scripts/shortcut_probe.py`.
- **Small test sets.** 427 test images, so accuracy differences are exact multiples of
  1/427 = 0.0023. D3 holds 146 images, 14–26 per class; it is a transfer probe, not a
  benchmark.
- **Not leakage-free.** Exact MD5 duplicates were removed before splitting, but 698 candidate
  cross-split perceptual near-pairs (Hamming ≤ 5) remain. We report them rather than removing
  them, because at that threshold the set mixes true near-duplicates with distinct images of
  similar scenes.
- **Aspect-ratio distortion.** `aquanet/data/transforms.py` resizes to 224×224 without
  preserving aspect ratio, and source ratios span 0.42–3.69. This is a known defect and is
  **deliberately not fixed**: every published number was produced with it, and silently
  changing it would make this code stop reproducing those numbers. See the comment in that
  file.
- **Label semantics.** Labels describe visible surface conditions, not chemical safety. No
  physicochemical parameter is measured anywhere in this work, and `uncertain` encodes
  annotator non-determination rather than a physical state.
- **No field validation.** No deployment trial was run. Nothing here establishes deployment
  readiness.
- **Statistical power.** Five seeds supports paired t-tests but not Wilcoxon, whose smallest
  attainable two-sided p at n = 5 is 0.062. Prediction-level bootstrap and McNemar results
  exist for one seed only and are labelled as such.
- **GFLOPs are omitted, not estimated.** `fvcore` was unavailable in the environment that
  produced the runs; `evaluate.py --task complexity` writes `gflops: null` with a note. A
  null column is worse than no column, and an analytic estimate presented as a measurement is
  worse than either.

---

## Verification

The claim that this repository reproduces the paper is checked, not asserted. On a machine
with no GPU, no images and no checkpoints:

| Check | Result |
|---|---|
| `aggregate.py --report --stage P` vs shipped `results/final_report.json` | **identical** — all 10 summary rows, all 27 paired tests, all McNemar p-values, to the last bit |
| `evaluate.py --task abstention` vs shipped `results/abstention.json` | **identical** — 50 runs, largest numeric difference 0.0 |
| `scripts/make_tables.py` vs the manuscript's tables | **identical** — all 18 tables, `.tex` and `.csv` |
| `evaluate.py --task binary` vs shipped `results/binary.json` | identical except `brier`, which drifts by ~6e-10 from a different scikit-learn build; that field is not reported in the paper |
| `MatchedNeck` parameter arithmetic in its docstring | **verified** — 3,407,872 conv weights and 3,072 BN affine parameters, exactly matching MSRB |

The remaining tasks (`calibration`, `corruptions`, `complexity`, `zeroshot`, `adapt`,
`gradcam`, `deletion`) need the checkpoints, which are not shipped, so they cannot be
re-verified from a clone alone.

---

## Environment

The runs in `results/runs/` were produced with **Python 3.10.20, torch 2.6.0+cu124,
CUDA 12.4, on an NVIDIA A100-SXM4-40GB (MIG 7g.40gb)**. Every run JSON carries its own `env`
block including `git_commit` and `git_dirty`. See `requirements.txt` for which pins are exact
and which are lower bounds — the torchvision and timm versions used for training were not
recorded, and are not invented here.

## Citation

See `CITATION.cff`. Please cite the archived DOI rather than this URL.
