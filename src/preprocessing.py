"""Fundus image preprocessing: a safe ROI crop plus decode/resize."""
import tensorflow as tf

from src import config


def crop_black_background_uint8(img_uint8):
    """Crop the black border around a fundus photo, with safety guards that
    fall back to the original image when the detected box looks unreasonable."""
    h = tf.shape(img_uint8)[0]
    w = tf.shape(img_uint8)[1]

    thumb = tf.image.resize(img_uint8, (config.ROI_THUMB, config.ROI_THUMB), method="bilinear")
    gray = tf.image.rgb_to_grayscale(tf.cast(thumb, tf.float32))

    thr = tf.maximum(config.BLACK_THRESHOLD, tf.reduce_mean(gray) * 0.5)
    mask = gray > thr
    coords = tf.where(mask[..., 0])

    def no_crop():
        return img_uint8

    def do_crop():
        y_min = tf.reduce_min(coords[:, 0])
        x_min = tf.reduce_min(coords[:, 1])
        y_max = tf.reduce_max(coords[:, 0])
        x_max = tf.reduce_max(coords[:, 1])

        scale_y = tf.cast(h, tf.float32) / float(config.ROI_THUMB)
        scale_x = tf.cast(w, tf.float32) / float(config.ROI_THUMB)

        y0 = tf.cast(tf.math.floor(tf.cast(y_min, tf.float32) * scale_y), tf.int32)
        x0 = tf.cast(tf.math.floor(tf.cast(x_min, tf.float32) * scale_x), tf.int32)
        y1 = tf.cast(tf.math.ceil(tf.cast(y_max, tf.float32) * scale_y), tf.int32)
        x1 = tf.cast(tf.math.ceil(tf.cast(x_max, tf.float32) * scale_x), tf.int32)

        pad_y = tf.cast(tf.math.round(tf.cast(h, tf.float32) * config.CROP_PAD_FRAC), tf.int32)
        pad_x = tf.cast(tf.math.round(tf.cast(w, tf.float32) * config.CROP_PAD_FRAC), tf.int32)

        y0 = tf.maximum(0, y0 - pad_y)
        x0 = tf.maximum(0, x0 - pad_x)
        y1 = tf.minimum(h - 1, y1 + pad_y)
        x1 = tf.minimum(w - 1, x1 + pad_x)

        new_h = tf.maximum(1, y1 - y0 + 1)
        new_w = tf.maximum(1, x1 - x0 + 1)

        box_area = tf.cast(new_h * new_w, tf.float32)
        img_area = tf.cast(h * w, tf.float32)
        frac = box_area / tf.maximum(img_area, 1.0)

        def crop_ok():
            return tf.image.crop_to_bounding_box(img_uint8, y0, x0, new_h, new_w)

        return tf.cond((frac >= config.MIN_BOX_FRAC) & (frac <= config.MAX_BOX_FRAC), crop_ok, no_crop)

    return tf.cond(tf.shape(coords)[0] >= config.MIN_MASK_PIXELS, do_crop, no_crop)


def decode_png(path):
    """Read a PNG, optionally ROI-crop, resize to IMG_SIZE, return float16."""
    img = tf.io.read_file(path)
    img = tf.image.decode_png(img, channels=3)
    if config.USE_ROI_CROP:
        img = crop_black_background_uint8(img)
    img = tf.image.resize(img, (config.IMG_SIZE, config.IMG_SIZE), method="bilinear")
    img = tf.clip_by_value(img, 0, 255)
    img = tf.cast(img, tf.float16)
    return img
