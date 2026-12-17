"""Models: the three classifier stages (M_class) and the U-Net segmenter (M_seg).

Classifier training follows Fig. 2 of the paper:
  1. ResNet101Classifier   - ResNet-101 pretrained on individual slices.
  2. ResNetGRUClassifier   - the ResNet trunk (without its FC layer) feeds per-slice features of
                             contiguous slices to a 3-layer GRU (hidden 256) + FC 128 -> 64 -> 1.
  3. ResNetFCClassifier    - the GRU-tuned trunk is frozen and a new FC-2048 -> 1 layer is
                             trained; this is the final M_class used for Grad-CAM.
"""

from collections import OrderedDict

import torch
import torch.nn as nn
import torch.nn.functional as F
from torchvision import models


def _resnet101(pretrained=True):
    try:
        weights = models.ResNet101_Weights.IMAGENET1K_V1 if pretrained else None
        return models.resnet101(weights=weights)
    except AttributeError:
        return models.resnet101(pretrained=pretrained)


def resnet_trunk(resnet):
    """All ResNet layers except the final FC (output: N x 2048 x 1 x 1)."""
    return nn.Sequential(OrderedDict(
        (name, module) for name, module in resnet.named_children() if name != "fc"
    ))


class ResNet101Classifier(nn.Module):
    """Stage 1: ResNet-101 with a single-logit output."""

    def __init__(self, pretrained=True):
        super().__init__()
        resnet = _resnet101(pretrained)
        self.trunk = resnet_trunk(resnet)
        self.fc = nn.Linear(resnet.fc.in_features, 1)

    def forward(self, x):
        return self.fc(torch.flatten(self.trunk(x), 1))


class ResNetGRUClassifier(nn.Module):
    """Stage 2: per-slice ResNet features of one scan chunk -> GRU -> per-slice logits.

    The input batch must be contiguous slices of a single scan in z order (N x 3 x H x W);
    the N feature vectors are treated as one sequence of length N.
    """

    def __init__(self, trunk, feature_dim=2048, hidden_dim=256, num_layers=3):
        super().__init__()
        self.trunk = trunk
        self.gru = nn.GRU(feature_dim, hidden_dim, num_layers=num_layers, batch_first=True)
        self.head = nn.Sequential(
            nn.Linear(hidden_dim, 128), nn.ReLU(inplace=True),
            nn.Linear(128, 64), nn.ReLU(inplace=True),
            nn.Linear(64, 1),
        )

    def forward(self, x):
        features = torch.flatten(self.trunk(x), 1).unsqueeze(0)
        out, _ = self.gru(features)
        return self.head(out.squeeze(0))


class ResNetFCClassifier(nn.Module):
    """Stage 3: frozen GRU-tuned ResNet trunk + a newly trained FC-2048 -> 1 layer."""

    def __init__(self, trunk, feature_dim=2048, freeze_trunk=True):
        super().__init__()
        self.trunk = trunk
        self.fc = nn.Linear(feature_dim, 1)
        self.freeze_trunk = freeze_trunk
        for p in self.trunk.parameters():
            p.requires_grad = not freeze_trunk

    def train(self, mode=True):
        super().train(mode)
        if self.freeze_trunk:
            self.trunk.eval()
        return self

    def forward(self, x):
        return self.fc(torch.flatten(self.trunk(x), 1))

    @property
    def cam_layer(self):
        """Last convolutional block, used for Grad-CAM."""
        return self.trunk.layer4


def build_classifier(stage, pretrained=False):
    """Create an (untrained) classifier of the given stage, e.g. for loading a checkpoint."""
    base = ResNet101Classifier(pretrained=pretrained)
    if stage == 1:
        return base
    if stage == 2:
        return ResNetGRUClassifier(base.trunk)
    if stage == 3:
        return ResNetFCClassifier(base.trunk)
    raise ValueError("stage must be 1, 2 or 3")


class UNet2D(nn.Module):
    """2D U-Net (4 levels, 16 initial features) with a sigmoid output per channel."""

    def __init__(self, in_channels=1, out_channels=2, init_features=16):
        super().__init__()
        f = init_features
        self.encoder1 = self._block(in_channels, f, "enc1")
        self.encoder2 = self._block(f, f * 2, "enc2")
        self.encoder3 = self._block(f * 2, f * 4, "enc3")
        self.encoder4 = self._block(f * 4, f * 8, "enc4")
        self.pool = nn.MaxPool2d(kernel_size=2, stride=2)
        self.bottleneck = self._block(f * 8, f * 16, "bottleneck")
        self.upconv4 = nn.ConvTranspose2d(f * 16, f * 8, kernel_size=2, stride=2)
        self.decoder4 = self._block(f * 16, f * 8, "dec4")
        self.upconv3 = nn.ConvTranspose2d(f * 8, f * 4, kernel_size=2, stride=2)
        self.decoder3 = self._block(f * 8, f * 4, "dec3")
        self.upconv2 = nn.ConvTranspose2d(f * 4, f * 2, kernel_size=2, stride=2)
        self.decoder2 = self._block(f * 4, f * 2, "dec2")
        self.upconv1 = nn.ConvTranspose2d(f * 2, f, kernel_size=2, stride=2)
        self.decoder1 = self._block(f * 2, f, "dec1")
        self.seg = nn.Conv2d(f, out_channels, kernel_size=1)

    def forward(self, x):
        enc1 = self.encoder1(x)
        enc2 = self.encoder2(self.pool(enc1))
        enc3 = self.encoder3(self.pool(enc2))
        enc4 = self.encoder4(self.pool(enc3))
        bottleneck = self.bottleneck(self.pool(enc4))
        dec4 = self.decoder4(torch.cat((self.upconv4(bottleneck), enc4), dim=1))
        dec3 = self.decoder3(torch.cat((self.upconv3(dec4), enc3), dim=1))
        dec2 = self.decoder2(torch.cat((self.upconv2(dec3), enc2), dim=1))
        dec1 = self.decoder1(torch.cat((self.upconv1(dec2), enc1), dim=1))
        return torch.sigmoid(self.seg(dec1))

    @staticmethod
    def _block(in_channels, features, name):
        return nn.Sequential(OrderedDict([
            (name + "conv1", nn.Conv2d(in_channels, features, kernel_size=3, padding=1)),
            (name + "relu1", nn.ReLU(inplace=True)),
            (name + "norm1", nn.BatchNorm2d(features)),
            (name + "conv2", nn.Conv2d(features, features, kernel_size=3, padding=1)),
            (name + "relu2", nn.ReLU(inplace=True)),
            (name + "norm2", nn.BatchNorm2d(features)),
        ]))


def predict_mask(unet_output):
    """Binary ICH mask from the 2-channel U-Net output (softmax over channels > 0.5)."""
    return (F.softmax(unet_output, dim=1)[:, 1] >= 0.5).to(torch.uint8)
