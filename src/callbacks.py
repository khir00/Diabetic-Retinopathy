"""Per-epoch QWK evaluation + best-checkpoint callback."""
import os

import numpy as np
from tensorflow import keras
from sklearn.metrics import precision_recall_fscore_support

from src.coral import (
    logits_to_prob, prob_to_continuous, apply_cutoffs, search_best_cutoffs,
)


class EvalCallback(keras.callbacks.Callback):
    """After each epoch, search the best QWK cutoffs on the validation set and
    checkpoint the weights + cutoffs whenever QWK improves."""

    def __init__(self, va_ds, va_labels, out_dir="/kaggle/working"):
        super().__init__()
        self.va_ds = va_ds
        self.va_labels = va_labels
        self.best_qwk = -1.0
        self.best_cutoffs = None
        self.best_path = os.path.join(out_dir, "best_by_qwk.weights.h5")
        self.cutoffs_path = os.path.join(out_dir, "best_coral_cutoffs.npy")
        self.history = {"train_loss": [], "val_loss": [], "val_qwk": []}

    def on_epoch_end(self, epoch, logs=None):
        logs = logs or {}
        self.history["train_loss"].append(float(logs.get("loss", np.nan)))
        self.history["val_loss"].append(float(logs.get("val_loss", np.nan)))

        logits = self.model.predict(self.va_ds.map(lambda x, y, sw: x), verbose=0)
        prob = logits_to_prob(logits)
        cont = prob_to_continuous(prob)

        best_score, best_c = search_best_cutoffs(cont, self.va_labels)
        pred = apply_cutoffs(cont, best_c)

        prec, rec, f1, _ = precision_recall_fscore_support(
            self.va_labels, pred, average="macro", zero_division=0
        )
        w_f1 = precision_recall_fscore_support(
            self.va_labels, pred, average="weighted", zero_division=0
        )[2]

        self.history["val_qwk"].append(float(best_score))

        print(f"\nEpoch {epoch+1} - Macro P/R/F1: {prec:.4f}/{rec:.4f}/{f1:.4f} | Weighted F1: {w_f1:.4f}")
        print(f"Epoch {epoch+1} - QWK: {best_score:.5f} | cutoffs={tuple(np.round(best_c, 2))}")

        if best_score > self.best_qwk:
            self.best_qwk = best_score
            self.best_cutoffs = best_c
            self.model.save_weights(self.best_path)
            np.save(self.cutoffs_path, np.array(best_c, dtype=np.float32))
            print(f"[CKPT] Saved BEST by QWK: {self.best_qwk:.5f} -> {self.best_path}")
