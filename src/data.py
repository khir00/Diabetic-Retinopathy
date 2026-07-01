"""Dataset loading, stratified split, and memory-safe tf.data pipelines."""
import os
from pathlib import Path

import numpy as np
import pandas as pd
import tensorflow as tf
from sklearn.model_selection import StratifiedShuffleSplit

from src import config
from src.coral import label_to_ordinal
from src.preprocessing import decode_png


def find_dataset_root():
    """Locate the APTOS dataset folder (config.DATA_ROOT, else auto-detect /kaggle/input)."""
    if config.DATA_ROOT is not None:
        return Path(config.DATA_ROOT)
    roots = list(Path("/kaggle/input").glob("*"))
    for r in roots:
        if "aptos" in r.name.lower() and "blindness" in r.name.lower():
            return r
    for r in roots:
        if "aptos" in r.name.lower():
            return r
    return None


def load_split():
    """Load train.csv, drop missing images, return a stratified train/val split."""
    root = find_dataset_root()
    if root is None:
        raise FileNotFoundError("APTOS dataset not found under /kaggle/input. Attach it first.")

    train_csv = root / "train.csv"
    train_dir = root / "train_images"
    if not train_csv.exists():
        raise FileNotFoundError(f"train.csv not found at: {train_csv}")
    if not train_dir.exists():
        raise FileNotFoundError(f"train_images not found at: {train_dir}")

    df = pd.read_csv(train_csv)
    if "id_code" not in df.columns or "diagnosis" not in df.columns:
        raise ValueError("train.csv must contain columns: id_code, diagnosis")

    df["path"] = df["id_code"].astype(str).apply(lambda x: str(train_dir / f"{x}.png"))
    df = df.loc[df["path"].apply(os.path.exists)].reset_index(drop=True)

    labels = df["diagnosis"].astype(int).values
    paths = df["path"].values

    sss = StratifiedShuffleSplit(n_splits=1, test_size=config.VAL_SPLIT, random_state=config.SEED)
    tr_idx, va_idx = next(sss.split(paths, labels))
    return paths[tr_idx], paths[va_idx], labels[tr_idx], labels[va_idx]


def map_to_model_inputs(path, y):
    img = decode_png(path)
    y_ord = label_to_ordinal(y)
    sw = tf.constant(1.0, tf.float32)   # oversample-only: uniform sample weight
    return img, y_ord, sw


def make_train_ds(tr_paths, tr_y):
    """Oversampled training pipeline via tf.data.Dataset.sample_from_datasets."""
    per_class = []
    cls_counts = np.bincount(tr_y, minlength=5).astype(np.float32)

    inv = 1.0 / np.maximum(cls_counts, 1.0)
    w = inv ** config.OVERSAMPLE_POWER
    w[1] *= config.CLASS1_SAMPLING_BOOST
    w[4] *= config.CLASS4_SAMPLING_BOOST
    w = w / w.sum()

    for c in range(5):
        idx = np.where(tr_y == c)[0]
        p = tr_paths[idx]
        y = tr_y[idx]
        ds_c = tf.data.Dataset.from_tensor_slices((p, y))
        ds_c = ds_c.shuffle(min(config.SHUFFLE_BUFFER, len(p)), seed=config.SEED,
                            reshuffle_each_iteration=True)
        ds_c = ds_c.repeat()
        per_class.append(ds_c)

    ds = tf.data.Dataset.sample_from_datasets(per_class, weights=list(w), seed=config.SEED)
    ds = ds.map(map_to_model_inputs, num_parallel_calls=config.NUM_PARALLEL_CALLS)
    ds = ds.batch(config.BATCH, drop_remainder=True).prefetch(config.PREFETCH)
    return ds


def make_val_ds(va_paths, va_y):
    ds = tf.data.Dataset.from_tensor_slices((va_paths, va_y))
    ds = ds.map(map_to_model_inputs, num_parallel_calls=config.NUM_PARALLEL_CALLS)
    ds = ds.batch(config.BATCH, drop_remainder=False).prefetch(config.PREFETCH)
    return ds
