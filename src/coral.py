"""CORAL ordinal-regression utilities and the constrained QWK cutoff search."""
import numpy as np
import tensorflow as tf
from sklearn.metrics import cohen_kappa_score

from src import config


def label_to_ordinal(y):
    """Encode an integer grade (0..4) as 4 ordinal binary targets (y > k)."""
    y = tf.cast(y, tf.int32)
    thresholds = tf.range(4, dtype=tf.int32)
    return tf.cast(y > thresholds, tf.float32)


_bce = tf.keras.losses.BinaryCrossentropy(
    from_logits=True, reduction=tf.keras.losses.Reduction.NONE
)


@tf.function
def coral_loss(y_true, logits):
    """Ordinal CORAL loss = binary cross-entropy over the K-1 thresholds."""
    return _bce(y_true, logits)


def logits_to_prob(logits):
    return 1.0 / (1.0 + np.exp(-logits))


def prob_to_continuous(prob):
    """Sum of threshold probabilities -> a single continuous severity score."""
    return prob.sum(axis=1)


def apply_cutoffs(cont, cutoffs):
    """Map a continuous score to a discrete grade 0..4 using 4 cutoffs."""
    c0, c1, c2, c3 = cutoffs
    pred = np.zeros_like(cont, dtype=np.int32)
    pred += cont > c0
    pred += cont > c1
    pred += cont > c2
    pred += cont > c3
    return pred


def qwk(y_true, y_pred):
    """Quadratic Weighted Kappa — the APTOS competition metric."""
    return cohen_kappa_score(y_true, y_pred, weights="quadratic")


def search_best_cutoffs(cont, y_true, iters=config.CUTOFF_ITERS, seed=config.SEED,
                        min_gap=config.CUTOFF_MIN_GAP,
                        p1_min=config.P1_MIN, p1_max=config.P1_MAX,
                        p3_min=config.P3_MIN, p3_max=config.P3_MAX,
                        p4_min=config.P4_MIN, p4_max=config.P4_MAX):
    """Random search over 4 cutoffs, maximizing QWK under distribution + gap constraints."""
    rng = np.random.RandomState(seed)
    best = -1.0
    best_c = (0.8, 1.6, 2.4, 3.2)
    grid = config.CUTOFF_GRID_0_4
    n = len(y_true)

    for _ in range(iters):
        c = rng.choice(grid, size=4, replace=False)
        c.sort()

        if (c[1] - c[0] < min_gap) or (c[2] - c[1] < min_gap) or (c[3] - c[2] < min_gap):
            continue

        pred = apply_cutoffs(cont, tuple(c))
        p1 = (pred == 1).sum() / n
        p3 = (pred == 3).sum() / n
        p4 = (pred == 4).sum() / n

        if not (p1_min <= p1 <= p1_max):
            continue
        if not (p3_min <= p3 <= p3_max):
            continue
        if not (p4_min <= p4 <= p4_max):
            continue

        score = qwk(y_true, pred)
        if score > best:
            best = score
            best_c = tuple(c)

    return best, best_c
