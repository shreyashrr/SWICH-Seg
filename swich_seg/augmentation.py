"""Random augmentations used during training (paper, Sec. II.F).

A random number (0-4) of transformations is applied, each drawn with replacement from:
horizontal flip, translation (+-15 px), rotation (+-15 deg) and intensity scaling (x0.9-1.1).
Images are transformed in Hounsfield units, before windowing.
"""

import random

import numpy as np
from scipy.ndimage import rotate, shift

MAX_SHIFT = 15
MAX_ANGLE = 15.0
SCALE_RANGE = (0.9, 1.1)
IMAGE_ORDER = 3


def _flip(image, mask):
    image = np.ascontiguousarray(image[:, ::-1])
    if mask is not None:
        mask = np.ascontiguousarray(mask[:, ::-1])
    return image, mask


def _translate(image, mask):
    offset = (random.randint(-MAX_SHIFT, MAX_SHIFT), random.randint(-MAX_SHIFT, MAX_SHIFT))
    image = shift(image, offset, order=IMAGE_ORDER, mode="nearest")
    if mask is not None:
        mask = shift(mask, offset, order=0, mode="nearest")
    return image, mask


def _rotate(image, mask):
    angle = random.uniform(-MAX_ANGLE, MAX_ANGLE)
    image = rotate(image, angle, reshape=False, order=IMAGE_ORDER, mode="nearest")
    if mask is not None:
        mask = (rotate(mask.astype(np.float32), angle, reshape=False, order=0, mode="nearest") > 0.5).astype(mask.dtype)
    return image, mask


def _scale(image, mask):
    return image * random.uniform(*SCALE_RANGE), mask


TRANSFORMS = (_flip, _translate, _rotate, _scale)


def augment(image, mask=None):
    """Augment a 2D slice (and optionally its binary mask with the same geometry)."""
    if image.ndim != 2:
        raise ValueError("augmentation expects a 2D slice")
    image = np.asarray(image, dtype=np.float32)
    for _ in range(random.randint(0, len(TRANSFORMS))):
        image, mask = random.choice(TRANSFORMS)(image, mask)
    return image.astype(np.float32), mask
