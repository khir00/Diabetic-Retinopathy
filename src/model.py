"""EfficientNetB3 backbone with in-model augmentation and a CORAL head."""
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers

from src import config


def build_model():
    """ImageNet-pretrained EfficientNetB3 -> GAP -> Dropout -> Dense(4) ordinal head.

    The final Dense has 4 units (K-1 thresholds for 5 grades) and no activation:
    it outputs raw logits consumed by the CORAL binary-cross-entropy loss.
    """
    inp = keras.Input(shape=(config.IMG_SIZE, config.IMG_SIZE, 3), dtype=tf.float16)

    aug = keras.Sequential([
        layers.RandomFlip("horizontal"),
        layers.RandomRotation(0.05),
        layers.RandomZoom(0.10),
        layers.RandomContrast(0.10),
    ], name="aug")

    x = aug(inp)
    base = keras.applications.EfficientNetB3(
        include_top=False, weights="imagenet", input_tensor=x, pooling="avg"
    )
    x = base.output
    x = layers.Dropout(config.DROPOUT)(x)
    out = layers.Dense(4, activation=None, dtype="float32")(x)
    return keras.Model(inp, out)
