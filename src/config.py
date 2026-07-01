"""Central configuration for the APTOS 2019 CORAL EfficientNetB3 pipeline."""
import numpy as np

# ---------- Reproducibility ----------
SEED = 42

# ---------- Image / training ----------
IMG_SIZE = 512
BATCH = 8
EPOCHS_WARMUP = 2
EPOCHS_FINETUNE = 10

LR_WARMUP = 3e-4
LR_FINETUNE = 2e-5
WEIGHT_DECAY = 1e-5
DROPOUT = 0.40
VAL_SPLIT = 0.20

# ---------- Sampling strategy ----------
TRAINING_STRATEGY = "oversample"
OVERSAMPLE_POWER = 0.55
CLASS1_SAMPLING_BOOST = 1.25
CLASS4_SAMPLING_BOOST = 1.15

# ---------- tf.data (memory-safe) ----------
SHUFFLE_BUFFER = 256
PREFETCH = 1
NUM_PARALLEL_CALLS = 4

# ---------- ROI crop (remove black fundus background) ----------
USE_ROI_CROP = True
ROI_THUMB = 256
BLACK_THRESHOLD = 15.0
CROP_PAD_FRAC = 0.08
MIN_MASK_PIXELS = 500
MIN_BOX_FRAC = 0.20
MAX_BOX_FRAC = 0.98

# ---------- Cutoff search (continuous score -> ordinal grade) ----------
CUTOFF_ITERS = 4500
CUTOFF_MIN_GAP = 0.25
CUTOFF_GRID_0_4 = np.arange(0.20, 3.81, 0.05)

# Distribution constraints (from validation proportions)
P1_MIN, P1_MAX = 0.05, 0.15   # grade 1 ~ 10%
P3_MIN, P3_MAX = 0.03, 0.09   # grade 3 ~ 5%
P4_MIN, P4_MAX = 0.05, 0.10   # grade 4 ~ 8%

# ---------- Fine-tune ----------
UNFREEZE_LAST_N = 40

# ---------- Data location ----------
# None -> auto-detect the APTOS folder under /kaggle/input
DATA_ROOT = None
