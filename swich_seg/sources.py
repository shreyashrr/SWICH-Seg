"""Slice sources: a uniform view over NIfTI volumes (INSTANCE, PhysioNet) and RSNA DICOM slices.

A source exposes, for every 2D slice index i:
    hu(i)            -> float32 array (H, W) in Hounsfield units
    label(i)         -> 0/1 image-level label (ICH present in the slice)
    brain_window(i)  -> (center, width) for the brain window
    mask(i)          -> ground-truth voxel mask (H, W) or None if not available
and `scans`, a list of index lists (one per scan, slices in z order) used for GRU training.
"""

import csv
import glob
import os
import random

import numpy as np

from .preprocessing import DEFAULT_BRAIN_WINDOW


def _resize(img, size):
    if img.shape == (size, size):
        return img
    import cv2

    return cv2.resize(img, (size, size), interpolation=cv2.INTER_LINEAR)


def _resize_mask(mask, size):
    if mask.shape == (size, size):
        return mask
    import cv2

    return cv2.resize(mask.astype(np.uint8), (size, size), interpolation=cv2.INTER_NEAREST)


class NiftiSource:
    """Slices from 3D NIfTI scans with voxel masks; slice labels are derived from the masks.

    With `slices_per_scan` set (training), every scan is cropped or padded (by repeating its
    last slice) to exactly that many slices, so contiguous batches always come from one scan.
    """

    def __init__(self, image_paths, mask_paths, image_size=512, slices_per_scan=None, brain_mask_paths=None):
        import nibabel as nib

        images, masks, brain, scans = [], [], [], []
        for k, (img_path, mask_path) in enumerate(zip(image_paths, mask_paths)):
            vol = nib.load(img_path).get_fdata().astype(np.float32)
            seg = (nib.load(mask_path).get_fdata() > 0).astype(np.uint8)
            bmask = None
            if brain_mask_paths is not None:
                bmask = (nib.load(brain_mask_paths[k]).get_fdata() > 0).astype(np.uint8)
            depth = vol.shape[2]
            n = slices_per_scan or depth
            start = len(images)
            for j in range(n):
                z = min(j, depth - 1)
                images.append(_resize(np.rot90(vol[:, :, z]).copy(), image_size))
                masks.append(_resize_mask(np.rot90(seg[:, :, z]).copy(), image_size))
                if bmask is not None:
                    brain.append(_resize_mask(np.rot90(bmask[:, :, z]).copy(), image_size))
            scans.append(list(range(start, len(images))))
        # CT values are integers in HU; int16 storage halves memory for large in-memory sets.
        self.images = np.clip(np.rint(np.stack(images)), -32768, 32767).astype(np.int16)
        self.masks = np.stack(masks).astype(np.uint8)
        self.brain_masks = np.stack(brain).astype(np.uint8) if brain else None
        self.labels = (self.masks.reshape(len(self.masks), -1).max(axis=1) > 0).astype(np.float32)
        self.scans = scans

    def __len__(self):
        return len(self.images)

    def hu(self, i):
        return self.images[i].astype(np.float32)

    def label(self, i):
        return float(self.labels[i])

    def brain_window(self, i):
        return DEFAULT_BRAIN_WINDOW

    def mask(self, i):
        return self.masks[i]

    def brain_mask(self, i):
        return None if self.brain_masks is None else self.brain_masks[i]

    def item(self, i):
        """Return (hu, label, brain_window) for slice i."""
        return self.images[i].astype(np.float32), float(self.labels[i]), DEFAULT_BRAIN_WINDOW


def find_nifti_pairs(image_glob, mask_glob, brain_mask_glob=None):
    """Match image and mask files by file name (sorted)."""
    images = sorted(glob.glob(image_glob, recursive=True))
    masks = sorted(glob.glob(mask_glob, recursive=True))
    if len(images) != len(masks) or not images:
        raise ValueError(f"found {len(images)} images and {len(masks)} masks - they must match and be non-empty")
    brain = sorted(glob.glob(brain_mask_glob, recursive=True)) if brain_mask_glob else None
    if brain is not None and len(brain) != len(images):
        raise ValueError(f"found {len(brain)} brain masks for {len(images)} images")
    return images, masks, brain


def split_folds(items, test_fold=4, n_folds=5, seed=0):
    """Split scans into train / val / test as in the original experiments.

    The scans are shuffled and cut into `n_folds` folds. `test_fold` is the test set; the fold
    before it is split in half: its first half is the validation set, its second half joins
    the remaining folds as training data. Run with test_fold = 0..4 for 5-fold cross-validation.
    """
    items = list(items)
    random.Random(seed).shuffle(items)
    folds = [items[i::n_folds] for i in range(n_folds)]
    val_fold = (test_fold - 1) % n_folds
    half = len(folds[val_fold]) // 2
    test = folds[test_fold]
    val = folds[val_fold][:half]
    train = folds[val_fold][half:]
    for k in range(n_folds):
        if k not in (test_fold, val_fold):
            train += folds[k]
    return train, val, test


class RsnaSource:
    """RSNA DICOM slices listed in an index CSV built by scripts/prepare_rsna.py.

    CSV columns: path, label, study, z. The brain window comes from each slice's DICOM header.
    Ground-truth masks are optional: a folder with `<file stem>.nii.gz` binary masks.
    """

    def __init__(self, index_csv, image_size=512, mask_dir=None, studies=None):
        with open(index_csv, newline="") as f:
            rows = list(csv.DictReader(f))
        if studies is not None:
            keep = set(studies)
            rows = [r for r in rows if r["study"] in keep]
        rows.sort(key=lambda r: (r["study"], float(r["z"])))
        self.paths = [r["path"] for r in rows]
        self.labels = np.array([float(r["label"]) for r in rows], dtype=np.float32)
        self.image_size = image_size
        self.mask_dir = mask_dir
        scans, current, last = [], [], None
        for i, r in enumerate(rows):
            if r["study"] != last and current:
                scans.append(current)
                current = []
            current.append(i)
            last = r["study"]
        if current:
            scans.append(current)
        self.scans = scans
        self.studies = sorted({r["study"] for r in rows})

    def __len__(self):
        return len(self.paths)

    def _read(self, i):
        import pydicom

        return pydicom.dcmread(self.paths[i])

    @staticmethod
    def _first(value):
        try:
            return float(value[0])
        except (TypeError, IndexError):
            return float(value)

    def item(self, i):
        """Return (hu, label, brain_window) for slice i, reading the DICOM file once."""
        ds = self._read(i)
        img = ds.pixel_array.astype(np.float32) * float(ds.RescaleSlope) + float(ds.RescaleIntercept)
        window = (self._first(ds.WindowCenter), self._first(ds.WindowWidth))
        return _resize(img, self.image_size), float(self.labels[i]), window

    def hu(self, i):
        return self.item(i)[0]

    def label(self, i):
        return float(self.labels[i])

    def brain_window(self, i):
        return self.item(i)[2]

    def mask(self, i):
        if self.mask_dir is None:
            return None
        stem = os.path.splitext(os.path.basename(self.paths[i]))[0]
        path = os.path.join(self.mask_dir, stem + ".nii.gz")
        if not os.path.exists(path):
            return None
        import nibabel as nib

        return _resize_mask((nib.load(path).get_fdata() > 0).astype(np.uint8), self.image_size)

    def brain_mask(self, i):
        return None


def split_rsna_studies(source, val_fraction=0.1, seed=0):
    """Split RSNA studies into train and validation lists (no study appears in both)."""
    studies = list(source.studies)
    random.Random(seed).shuffle(studies)
    n_val = max(1, int(len(studies) * val_fraction))
    return studies[n_val:], studies[:n_val]
