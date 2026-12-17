"""Grad-CAM from the final classifier and k-means refinement into ICH pseudo-labels (Sec. II.C.3-4).

For a slice containing ICH:
  1. Grad-CAM on the last ResNet block, resized to the slice and min-max normalised.
  2. Threshold at `cam_threshold` (0.7) to get the candidate region.
  3. Keep the subdural-window intensities inside that region.
  4. k-means (k=4) on those intensities; drop clusters whose mean intensity is >= `skull_threshold`
     (140, skull), and take the brightest remaining cluster as ICH.
  5. Morphological dilation (two 4x4 dilations, as in the original implementation).
"""

import warnings

import cv2
import numpy as np
import torch
import torch.nn.functional as F
from scipy.ndimage import binary_dilation
from sklearn.cluster import KMeans

from .preprocessing import classifier_input


class GradCAM:
    """Grad-CAM for a single-logit classifier on a chosen layer."""

    def __init__(self, model, layer):
        self.model = model
        self.activations = None
        self.gradients = None
        self._handle = layer.register_forward_hook(self._hook)

    def _hook(self, module, inputs, output):
        self.activations = output
        output.register_hook(self._save_grad)

    def _save_grad(self, grad):
        self.gradients = grad

    def __call__(self, x):
        """x: (1, 3, H, W). Returns (logit, cam) with cam an (H, W) array in [0, 1]."""
        self.model.zero_grad(set_to_none=True)
        x = x.requires_grad_(True)
        logit = self.model(x)
        logit.sum().backward()
        weights = self.gradients.mean(dim=(2, 3), keepdim=True)
        cam = F.relu((weights * self.activations).sum(dim=1))[0].detach().cpu().numpy()
        cam = cv2.resize(cam, (x.shape[-1], x.shape[-2]))
        lo, hi = cam.min(), cam.max()
        cam = (cam - lo) / (hi - lo) if hi > lo else np.zeros_like(cam)
        return logit.detach().item(), cam

    def close(self):
        self._handle.remove()


def _mean_soft_tissue(values):
    """Mean of the values that are neither 0 (outside region) nor 255 (saturated); 0 if none."""
    keep = values[(values != 0) & (values != 255)]
    return float(keep.mean()) if keep.size else 0.0


def refine_cam(cam, subdural, cam_threshold=0.7, k=4, skull_threshold=140.0, seed=0):
    """Turn a normalised CAM and the subdural-window slice (0-255) into a binary ICH mask."""
    region = np.where(cam > cam_threshold, subdural, 0.0).astype(np.float32)
    if not region.any():
        return np.zeros(cam.shape, dtype=np.uint8)
    flat = region.reshape(-1, 1)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        km = KMeans(n_clusters=k, n_init=10, random_state=seed).fit(flat)
    labels = km.labels_
    intensities = np.zeros(k)
    for c in range(k):
        mean = _mean_soft_tissue(flat[labels == c, 0])
        if mean < skull_threshold:
            intensities[c] = mean
    if intensities.max() == 0:
        return np.zeros(cam.shape, dtype=np.uint8)
    mask = (labels.reshape(cam.shape) == int(np.argmax(intensities))).astype(np.uint8)
    mask = cv2.dilate(mask, np.ones((4, 4), np.uint8), iterations=1)
    return binary_dilation(mask, structure=np.ones((4, 4))).astype(np.uint8)


def cam_pseudolabel(gradcam, hu, brain_window, device, label=None, cfg=None):
    """Pseudo-label for one slice.

    If `label` is given (training), CAM is computed only for slices labelled ICH-positive.
    If `label` is None (inference), the classifier's own prediction (p > 0.5) decides.
    Returns (probability, mask).
    """
    cfg = cfg or {}
    x = classifier_input(hu, brain_window).unsqueeze(0).to(device)
    logit, cam = gradcam(x)
    prob = float(torch.sigmoid(torch.tensor(logit)))
    positive = (label == 1) if label is not None else (prob > 0.5)
    if not positive:
        return prob, np.zeros(cam.shape, dtype=np.uint8)
    subdural = x[0, 1].detach().cpu().numpy()
    mask = refine_cam(
        cam, subdural,
        cam_threshold=cfg.get("cam_threshold", 0.7),
        k=cfg.get("kmeans_k", 4),
        skull_threshold=cfg.get("skull_threshold", 140.0),
    )
    return prob, mask
