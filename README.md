# Diabetic Retinopathy Grading — Ordinal CORAL + EfficientNetB3

**Automated 5-grade diabetic retinopathy severity classification from retinal fundus photos, trained on APTOS 2019 with an ordinal-regression head and metric-aware thresholding.**

[![Python](https://img.shields.io/badge/Python-3.10+-blue.svg)]()
[![TensorFlow](https://img.shields.io/badge/TensorFlow-2.18+-ff6f00.svg)]()
[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![Dataset](https://img.shields.io/badge/dataset-APTOS%202019-orange.svg)](https://www.kaggle.com/competitions/aptos2019-blindness-detection)

Diabetic retinopathy is graded on an **ordered** 0–4 severity scale (No DR → Mild → Moderate → Severe → Proliferative). Treating those grades as five independent classes throws away that ordering. This project instead frames grading as **ordinal regression (CORAL)**, pairs it with domain-specific fundus preprocessing and imbalance handling, and tunes the decision thresholds to directly maximize the competition metric — reaching **0.9143 Quadratic Weighted Kappa** on a held-out validation split.

---

## Results

| Metric | Value |
|---|---:|
| **Quadratic Weighted Kappa (QWK)** | **0.9143** |
| Accuracy | 81.86% |
| Weighted F1 | 0.824 |
| Macro F1 | 0.674 |

Validation: 733 images (20% stratified hold-out) · EfficientNetB3 · 512×512 input · best cutoffs `[0.5, 1.1, 2.7, 3.4]`

**Per-grade F1:** No DR `0.976` · Mild `0.635` · Moderate `0.772` · Severe `0.408` · Proliferative `0.580` — near-perfect on the majority grade, with the expected difficulty on the rare severe/proliferative grades typical of this dataset.

*A 0.9143 validation QWK is competitive with strong single-model solutions for APTOS 2019 (whose top private-leaderboard scores sit around 0.93–0.94).*

---

## Why this approach

Three deliberate design choices drive the result:

1. **Ordinal regression (CORAL), not plain classification.** Each grade *k* is predicted as *"severity > k"* across 4 thresholds. A mistake of one grade is penalized less than a mistake of three — which mirrors how QWK actually scores, and how clinicians think about severity.
2. **Metric-aware decision thresholds.** The 4 logits collapse into one continuous severity score; a constrained random search then finds the 4 cutoffs that maximize QWK on validation, subject to minimum-gap and class-proportion constraints that keep the rare grades from being over- or under-predicted.
3. **Domain-specific preprocessing + imbalance handling.** A safe ROI crop removes the black border around each fundus (with fallbacks when the detected box looks wrong), and a power-law oversampler with per-class boosts rebalances the heavily skewed grade distribution.

---

## Pipeline

```mermaid
flowchart LR
    A[Fundus image] --> B["ROI crop<br/>(remove black border)"]
    B --> C["Resize 512×512<br/>+ in-model augmentation"]
    C --> D["EfficientNetB3<br/>(ImageNet pretrained)"]
    D --> E["CORAL head<br/>4 ordinal logits"]
    E --> F["Continuous<br/>severity score"]
    F --> G["Constrained cutoff search<br/>(maximize QWK)"]
    G --> H["Grade 0–4"]
```

---

## Training recipe

Two-stage transfer learning, tuned for a heavily imbalanced medical dataset:

- **Stage 1 — Warmup:** backbone frozen, head trained (2 epochs, LR 3e-4)
- **Stage 2 — Fine-tune:** last 40 backbone layers unfrozen, **BatchNorm kept frozen** (10 epochs, LR 2e-5)
- **Optimizer:** AdamW (weight decay 1e-5) · **fp16 mixed precision** · ReduceLROnPlateau + EarlyStopping
- **Sampling:** power-law oversampling (`power 0.55`) with extra boosts on the mild and proliferative grades
- **In-model augmentation:** random flip / rotation / zoom / contrast
- A custom callback computes QWK every epoch (via the cutoff search) and checkpoints the best weights + cutoffs.

---

## Repository structure

```
diabetic-retinopathy/
├── src/
│   ├── config.py          # all hyperparameters in one place
│   ├── preprocessing.py   # safe ROI crop + decode/resize
│   ├── coral.py           # ordinal encoding, CORAL loss, QWK cutoff search
│   ├── data.py            # stratified split + memory-safe tf.data pipelines
│   ├── model.py           # EfficientNetB3 + CORAL head
│   ├── callbacks.py       # per-epoch QWK evaluation + best checkpoint
│   └── train.py           # warmup -> fine-tune -> final evaluation
├── scripts/
│   ├── train.py           # entry point
│   └── predict.py         # inference on test images (grade + confidence)
├── notebooks/
│   └── aptos_coral_efficientnetb3.ipynb   # original end-to-end notebook (with results)
├── requirements.txt
├── LICENSE
└── .gitignore
```

---

## Quickstart

```bash
pip install -r requirements.txt

# Train (auto-detects the APTOS folder under /kaggle/input)
python scripts/train.py

# Inference on random test images: prints grade + confidence
python scripts/predict.py
```

Running outside Kaggle: set `DATA_ROOT` in `src/config.py` to the folder containing `train.csv` and `train_images/`.

The runnable, output-rich reference is [`notebooks/aptos_coral_efficientnetb3.ipynb`](notebooks/aptos_coral_efficientnetb3.ipynb); `src/` is the same pipeline refactored into a clean, importable package.

---

## Tech stack

TensorFlow / Keras · EfficientNetB3 · CORAL ordinal regression · scikit-learn (QWK) · NumPy · pandas

## Dataset

[APTOS 2019 Blindness Detection](https://www.kaggle.com/competitions/aptos2019-blindness-detection) — retinal fundus photographs graded 0–4 for diabetic retinopathy severity.

---

## Author

**Mohammad Kheir Alhomsi** — AI Engineer
Syrian Private University — B.Eng. Information Engineering (AI & Data Science)

## License

Released under the MIT License — see [LICENSE](LICENSE).
