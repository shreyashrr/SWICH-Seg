import torch
import torch.nn as nn


class DiceLoss(nn.Module):
    """1 - mean soft Dice over channels (input: probabilities, target: one-hot, both N x C x H x W)."""

    def __init__(self, eps=1e-7):
        super().__init__()
        self.eps = eps

    def forward(self, probs, target):
        target = target.type_as(probs)
        dims = (0,) + tuple(range(2, target.ndim))
        intersection = torch.sum(probs * target, dims)
        cardinality = torch.sum(probs + target, dims)
        dice = (2.0 * intersection / (cardinality + self.eps)).mean()
        return 1.0 - dice
