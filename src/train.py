"""End-to-end training: warmup (frozen backbone) -> fine-tune -> QWK evaluation."""
import os
import math
import random

import numpy as np
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import mixed_precision
from sklearn.metrics import classification_report

from src import config
from src.data import load_split, make_train_ds, make_val_ds
from src.model import build_model
from src.callbacks import EvalCallback
from src.coral import coral_loss, logits_to_prob, prob_to_continuous, apply_cutoffs, qwk


def setup_runtime():
    """Seeds, GPU memory growth, mixed precision, and XLA/layout settings."""
    tf.config.optimizer.set_jit(False)
    tf.config.optimizer.set_experimental_options({"layout_optimizer": False})

    random.seed(config.SEED)
    np.random.seed(config.SEED)
    tf.random.set_seed(config.SEED)

    for g in tf.config.list_physical_devices("GPU"):
        try:
            tf.config.experimental.set_memory_growth(g, True)
        except Exception as e:
            print("GPU mem growth warning:", e)

    mixed_precision.set_global_policy("mixed_float16")
    print("TF:", tf.__version__)


def compile_model(model, lr):
    opt = tf.keras.optimizers.AdamW(learning_rate=lr, weight_decay=config.WEIGHT_DECAY)
    model.compile(optimizer=opt, loss=coral_loss)


def get_backbone(model):
    for l in model.layers:
        if isinstance(l, keras.Model) and "efficientnet" in l.name.lower():
            return l
    return None


def main(out_dir="/kaggle/working"):
    setup_runtime()

    tr_paths, va_paths, tr_y, va_y = load_split()
    print("Train:", len(tr_paths), "Val:", len(va_paths))
    print("Train dist:", np.bincount(tr_y, minlength=5))
    print("Val dist:", np.bincount(va_y, minlength=5))

    tr_ds = make_train_ds(tr_paths, tr_y)
    va_ds = make_val_ds(va_paths, va_y)

    model = build_model()

    steps_per_epoch = math.floor(len(tr_paths) / config.BATCH)
    val_steps = math.ceil(len(va_paths) / config.BATCH)

    eval_cb = EvalCallback(va_ds, va_y, out_dir=out_dir)
    reduce_lr = keras.callbacks.ReduceLROnPlateau(
        monitor="val_loss", factor=0.5, patience=2, min_lr=1e-6, verbose=1
    )
    early_stop = keras.callbacks.EarlyStopping(
        monitor="val_loss", patience=4, restore_best_weights=False, verbose=1
    )
    callbacks = [eval_cb, reduce_lr, early_stop]

    # ---- Stage 1: warmup with a frozen backbone ----
    backbone = get_backbone(model)
    if backbone is not None:
        backbone.trainable = False
    compile_model(model, config.LR_WARMUP)
    model.fit(tr_ds, validation_data=va_ds, epochs=config.EPOCHS_WARMUP,
              steps_per_epoch=steps_per_epoch, validation_steps=val_steps,
              callbacks=callbacks, verbose=1)

    # ---- Stage 2: fine-tune the last N layers, keep BatchNorm frozen ----
    if backbone is not None:
        backbone.trainable = True
        if config.UNFREEZE_LAST_N and config.UNFREEZE_LAST_N > 0:
            for lyr in backbone.layers[:-config.UNFREEZE_LAST_N]:
                lyr.trainable = False
        for lyr in backbone.layers:
            if isinstance(lyr, tf.keras.layers.BatchNormalization):
                lyr.trainable = False
    compile_model(model, config.LR_FINETUNE)
    model.fit(tr_ds, validation_data=va_ds, epochs=config.EPOCHS_FINETUNE,
              steps_per_epoch=steps_per_epoch, validation_steps=val_steps,
              callbacks=callbacks, verbose=1)

    # ---- Load best checkpoint + cutoffs, then final evaluation ----
    best_w = os.path.join(out_dir, "best_by_qwk.weights.h5")
    best_c = os.path.join(out_dir, "best_coral_cutoffs.npy")
    if os.path.exists(best_w):
        model.load_weights(best_w)
        print("\n[OK] Loaded best weights:", best_w)
    best_cutoffs = np.load(best_c) if os.path.exists(best_c) else None
    print("BEST QWK during training:", eval_cb.best_qwk)
    print("BEST cutoffs:", best_cutoffs)

    logits = model.predict(va_ds.map(lambda x, y, sw: x), verbose=0)
    cont = prob_to_continuous(logits_to_prob(logits))
    pred = apply_cutoffs(cont, best_cutoffs)
    print("\nFINAL (best weights + best cutoffs) QWK:", qwk(va_y, pred))
    print("\nClassification report:")
    print(classification_report(va_y, pred, digits=4))
    return model


if __name__ == "__main__":
    main()
