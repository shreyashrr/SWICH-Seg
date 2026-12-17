"""PyTorch datasets, samplers and on-disk storage for pseudo-labels."""

import os
import random

import numpy as np
import torch
from torch.utils.data import Dataset, Sampler, WeightedRandomSampler

from .augmentation import augment
from .preprocessing import classifier_input, segmenter_input


class MaskStore:
    """Binary masks saved one file per slice; slices without a file are empty masks.

    Only non-empty masks are written, which keeps pseudo-labels for large datasets small.
    """

    def __init__(self, folder, image_size=512):
        self.folder = folder
        self.image_size = image_size
        os.makedirs(folder, exist_ok=True)

    def _path(self, i):
        return os.path.join(self.folder, f"{i:07d}.npz")

    def save(self, i, mask):
        mask = np.asarray(mask, dtype=np.uint8)
        path = self._path(i)
        if mask.any():
            np.savez_compressed(path, mask=mask)
        elif os.path.exists(path):
            os.remove(path)

    def load(self, i):
        path = self._path(i)
        if os.path.exists(path):
            return np.load(path)["mask"].astype(np.uint8)
        return np.zeros((self.image_size, self.image_size), dtype=np.uint8)

    def __getitem__(self, i):
        return self.load(i)


class SourceMasks:
    """Ground-truth masks of a source, for fully supervised training."""

    def __init__(self, source):
        self.source = source

    def __getitem__(self, i):
        mask = self.source.mask(i)
        if mask is None:
            raise ValueError(f"slice {i} has no ground-truth mask")
        return mask


class ClassificationDataset(Dataset):
    """(3-channel windowed slice, image-level label) pairs for the classifier."""

    def __init__(self, source, train=False):
        self.source = source
        self.train = train

    def __len__(self):
        return len(self.source)

    def __getitem__(self, i):
        hu, label, brain_window = self.source.item(i)
        if self.train:
            hu, _ = augment(hu)
        return classifier_input(hu, brain_window), torch.tensor(label, dtype=torch.float32)


class SegmentationDataset(Dataset):
    """(1-channel brain-window slice, 2-channel one-hot mask) pairs for the U-Net."""

    def __init__(self, source, masks, train=False):
        self.source = source
        self.masks = masks
        self.train = train

    def __len__(self):
        return len(self.source)

    def __getitem__(self, i):
        hu, _, brain_window = self.source.item(i)
        mask = np.asarray(self.masks[i], dtype=np.uint8)
        if self.train:
            hu, mask = augment(hu, mask)
        mask = torch.from_numpy(np.ascontiguousarray(mask)).float()
        target = torch.stack([1.0 - mask, mask], dim=0)
        return segmenter_input(hu, brain_window), target


def balanced_sampler(labels):
    """Sample slices with probability inversely proportional to their class frequency."""
    labels = np.asarray(labels).astype(int)
    counts = np.bincount(labels, minlength=2).astype(np.float64)
    counts[counts == 0] = 1.0
    weights = (1.0 / counts)[labels]
    return WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double), len(labels), replacement=True)


def mask_labels(masks, n):
    """Slice labels (mask non-empty) for balanced sampling of the segmentation data."""
    return np.array([1 if np.asarray(masks[i]).any() else 0 for i in range(n)])


class ScanBatchSampler(Sampler):
    """Yields batches of contiguous slices from one scan, in z order, for GRU training.

    Each scan is cut into consecutive chunks of at most `seq_len` slices; chunks are shuffled
    between epochs when `shuffle` is set (the slice order inside a chunk is always kept).
    """

    def __init__(self, scans, seq_len=32, shuffle=False, seed=0):
        self.chunks = [scan[s:s + seq_len] for scan in scans for s in range(0, len(scan), seq_len)]
        self.shuffle = shuffle
        self.rng = random.Random(seed)

    def __iter__(self):
        order = list(range(len(self.chunks)))
        if self.shuffle:
            self.rng.shuffle(order)
        for k in order:
            yield self.chunks[k]

    def __len__(self):
        return len(self.chunks)
