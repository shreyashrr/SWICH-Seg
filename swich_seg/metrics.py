"""Slice-level segmentation metrics (computed on slices whose ground truth contains ICH)."""

import numpy as np


def dice(pred, target):
    pred, target = np.asarray(pred).astype(bool), np.asarray(target).astype(bool)
    denom = pred.sum() + target.sum()
    return 2.0 * np.logical_and(pred, target).sum() / denom if denom else 0.0


def tpr(pred, target):
    pred, target = np.asarray(pred).astype(bool), np.asarray(target).astype(bool)
    positives = target.sum()
    return np.logical_and(pred, target).sum() / positives if positives else 0.0


def iou(pred, target):
    pred, target = np.asarray(pred).astype(bool), np.asarray(target).astype(bool)
    union = np.logical_or(pred, target).sum()
    return np.logical_and(pred, target).sum() / union if union else 0.0


class MetricTracker:
    def __init__(self):
        self.values = {"dice": [], "tpr": [], "iou": []}

    def update(self, pred, target):
        self.values["dice"].append(dice(pred, target))
        self.values["tpr"].append(tpr(pred, target))
        self.values["iou"].append(iou(pred, target))

    def summary(self):
        out = {"slices": len(self.values["dice"])}
        for k, v in self.values.items():
            out[k] = float(np.mean(v)) if v else float("nan")
            out[k + "_std"] = float(np.std(v)) if v else float("nan")
        return out
