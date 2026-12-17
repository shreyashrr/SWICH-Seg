"""CT windowing and conversion of slices into network inputs.

Classifier input: 3 channels (brain, subdural, bone windows).
Segmenter input: 1 channel (brain window).
Each channel is windowed to [0, 255] and then rescaled so that its maximum is 255.
"""

import numpy as np
import torch

SUBDURAL_WINDOW = (80.0, 200.0)
BONE_WINDOW = (600.0, 2800.0)
DEFAULT_BRAIN_WINDOW = (40.0, 80.0)


def window(hu, center, width):
    """Map Hounsfield units to [0, 255] for the given window."""
    lo = center - width / 2.0
    out = (hu - lo) * (255.0 / width)
    if isinstance(out, torch.Tensor):
        return out.clamp(0.0, 255.0)
    return np.clip(out, 0.0, 255.0)


def _rescale(channel):
    """Rescale a windowed channel so its maximum is 255 (all-zero channels stay zero)."""
    peak = channel.max()
    if peak <= 0:
        return channel * 0.0
    return channel / peak * 255.0


def to_tensor(hu):
    if isinstance(hu, torch.Tensor):
        return hu.float()
    return torch.from_numpy(np.ascontiguousarray(hu, dtype=np.float32))


def classifier_input(hu, brain_window=DEFAULT_BRAIN_WINDOW):
    """Return a (3, H, W) tensor: brain, subdural and bone windows."""
    hu = to_tensor(hu)
    channels = [
        _rescale(window(hu, *brain_window)),
        _rescale(window(hu, *SUBDURAL_WINDOW)),
        _rescale(window(hu, *BONE_WINDOW)),
    ]
    return torch.stack(channels, dim=0)


def segmenter_input(hu, brain_window=DEFAULT_BRAIN_WINDOW):
    """Return a (1, H, W) tensor with the brain window."""
    hu = to_tensor(hu)
    return _rescale(window(hu, *brain_window)).unsqueeze(0)
