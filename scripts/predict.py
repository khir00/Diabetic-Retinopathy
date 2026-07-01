"""Run inference on APTOS test images and report grade + CORAL confidence.

Loads the best-QWK checkpoint and cutoffs saved during training, predicts on a
random sample of the test set, and prints a table of (id_code, grade, confidence).

Usage:
    python scripts/predict.py
"""
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import numpy as np
import pandas as pd
import tensorflow as tf

from src import config
from src.data import find_dataset_root
from src.model import build_model
from src.preprocessing import decode_png
from src.coral import logits_to_prob, prob_to_continuous, apply_cutoffs

N_SAMPLES = 20


def coral_confidence(cont, cutoffs):
    """Confidence = clipped distance from the continuous score to the nearest cutoff."""
    cutoffs_ext = np.concatenate(([0.0], cutoffs, [4.0]))
    return np.array([np.clip(np.min(np.abs(cutoffs_ext - s)), 0, 1) for s in cont])


def main(out_dir="/kaggle/working"):
    root = find_dataset_root()
    if root is None:
        raise FileNotFoundError("APTOS dataset not found under /kaggle/input.")

    test_csv = root / "test.csv"
    test_dir = root / "test_images"
    test_df = pd.read_csv(test_csv)
    test_df["path"] = test_df["id_code"].astype(str).apply(lambda x: str(test_dir / f"{x}.png"))
    test_df = test_df[test_df["path"].apply(os.path.exists)].reset_index(drop=True)

    pick = test_df.sample(n=min(N_SAMPLES, len(test_df)), random_state=config.SEED).reset_index(drop=True)

    # Load model + best checkpoint + cutoffs
    model = build_model()
    weights = os.path.join(out_dir, "best_by_qwk.weights.h5")
    if os.path.exists(weights):
        model.load_weights(weights)
    cutoffs_path = os.path.join(out_dir, "best_coral_cutoffs.npy")
    cutoffs = np.load(cutoffs_path) if os.path.exists(cutoffs_path) else np.array([0.8, 1.6, 2.4, 3.2], np.float32)

    imgs = tf.map_fn(
        decode_png,
        tf.constant(pick["path"].values),
        fn_output_signature=tf.TensorSpec((config.IMG_SIZE, config.IMG_SIZE, 3), tf.float16),
    )

    logits = model.predict(imgs, verbose=0)
    cont = prob_to_continuous(logits_to_prob(logits))
    pick["pred_grade"] = apply_cutoffs(cont, cutoffs)
    pick["confidence"] = coral_confidence(cont, cutoffs)

    print(pick[["id_code", "pred_grade", "confidence"]].to_string(index=False))


if __name__ == "__main__":
    main(out_dir=os.environ.get("OUT_DIR", "/kaggle/working"))
