"""The full weakly supervised pipeline, as functions used by the scripts in scripts/.

  train_classifier_stages  -> M_class (stage 1 ResNet, stage 2 ResNet-GRU, stage 3 ResNet-FC)
  make_pseudolabels        -> Grad-CAM + k-means pseudo-labels for the training/validation slices
  train_segmenter_stage    -> M_seg (U-Net) on pseudo-labels (or ground truth, fully supervised)
  evaluate                 -> Dice / TPR / IoU on a test set (CAM, U-Net, or CAM OR U-Net)
"""

import json
import os
import random

import numpy as np
import torch
from torch.utils.data import DataLoader
from tqdm import tqdm

from . import sources as S
from .datasets import (
    ClassificationDataset, MaskStore, ScanBatchSampler, SegmentationDataset, SourceMasks,
    balanced_sampler, mask_labels,
)
from .metrics import MetricTracker
from .models import ResNet101Classifier, ResNetFCClassifier, ResNetGRUClassifier, UNet2D, build_classifier, predict_mask
from .preprocessing import segmenter_input
from .pseudolabels import GradCAM, cam_pseudolabel
from .training import train_classifier, train_segmenter

CHECKPOINTS = {
    "stage1": "classifier_stage1_resnet.pth",
    "stage2": "classifier_stage2_resnet_gru.pth",
    "stage3": "classifier_stage3_resnet_fc.pth",
    "unet": "segmenter_unet.pth",
    "unet_fs": "segmenter_unet_fully_supervised.pth",
}


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def build_sources(cfg):
    """Return {'train', 'val', 'test'} slice sources from the data section of the config."""
    d = cfg["data"]
    size = d["image_size"]
    if d["type"] == "nifti":
        images, masks, brain = S.find_nifti_pairs(d["images"], d["masks"], d.get("brain_masks"))
        scans = list(zip(images, masks, brain if brain else [None] * len(images)))
        train, val, test = S.split_folds(scans, d["test_fold"], d["n_folds"], cfg["seed"])

        def make(items, per_scan):
            imgs, msks, brn = zip(*items)
            brn = None if brn[0] is None else list(brn)
            return S.NiftiSource(list(imgs), list(msks), size, per_scan, brn)

        return {
            "train": make(train, d["slices_per_scan"]),
            "val": make(val, d["slices_per_scan"]),
            "test": make(test, None),
        }
    if d["type"] == "rsna":
        full = S.RsnaSource(d["index_csv"], size)
        train_studies, val_studies = S.split_rsna_studies(full, d["val_fraction"], cfg["seed"])
        out = {
            "train": S.RsnaSource(d["index_csv"], size, studies=train_studies),
            "val": S.RsnaSource(d["index_csv"], size, studies=val_studies),
        }
        if d.get("test_index_csv"):
            out["test"] = S.RsnaSource(d["test_index_csv"], size, mask_dir=d.get("test_mask_dir"))
        return out
    raise ValueError("data.type must be 'nifti' or 'rsna'")


def _loader(dataset, batch_size, cfg, sampler=None, batch_sampler=None, shuffle=False):
    kwargs = dict(num_workers=cfg["num_workers"], pin_memory=torch.cuda.is_available())
    if batch_sampler is not None:
        return DataLoader(dataset, batch_sampler=batch_sampler, **kwargs)
    return DataLoader(dataset, batch_size=batch_size, sampler=sampler, shuffle=shuffle and sampler is None, **kwargs)


def _sgd(model, lr, momentum):
    return torch.optim.SGD([p for p in model.parameters() if p.requires_grad], lr=lr, momentum=momentum)


def train_classifier_stages(cfg, srcs, out_dir, device, stages=(1, 2, 3)):
    """Train the classifier in three stages (Fig. 2 of the paper); returns the stage-3 model."""
    c = cfg["classifier"]
    bs = c["batch_size"]
    train_ds = ClassificationDataset(srcs["train"], train=True)
    val_ds = ClassificationDataset(srcs["val"], train=False)
    balanced = balanced_sampler(srcs["train"].labels)
    val_loader = _loader(val_ds, bs, cfg)

    stage1_path = os.path.join(out_dir, CHECKPOINTS["stage1"])
    stage2_path = os.path.join(out_dir, CHECKPOINTS["stage2"])
    stage3_path = os.path.join(out_dir, CHECKPOINTS["stage3"])

    if 1 in stages:
        print("== Stage 1: ResNet-101 on individual slices")
        model = ResNet101Classifier(pretrained=c["pretrained"])
        train_classifier(model, _loader(train_ds, bs, cfg, sampler=balanced), val_loader,
                         _sgd(model, c["stage1"]["lr"], c["momentum"]), device, c["stage1"]["epochs"], stage1_path)

    if 2 in stages:
        print("== Stage 2: ResNet-101 + GRU on contiguous slices of each scan")
        base = build_classifier(1)
        base.load_state_dict(torch.load(stage1_path, map_location="cpu"))
        model = ResNetGRUClassifier(base.trunk)
        train_seq = _loader(train_ds, bs, cfg, batch_sampler=ScanBatchSampler(srcs["train"].scans, bs, shuffle=True, seed=cfg["seed"]))
        val_seq = _loader(val_ds, bs, cfg, batch_sampler=ScanBatchSampler(srcs["val"].scans, bs))
        train_classifier(model, train_seq, val_seq,
                         _sgd(model, c["stage2"]["lr"], c["momentum"]), device, c["stage2"]["epochs"], stage2_path)

    print("== Stage 3: frozen GRU-tuned ResNet + new FC layer")
    gru = build_classifier(2)
    gru.load_state_dict(torch.load(stage2_path, map_location="cpu"))
    model = ResNetFCClassifier(gru.trunk)
    if 3 in stages:
        train_classifier(model, _loader(train_ds, bs, cfg, sampler=balanced), val_loader,
                         _sgd(model, c["stage3"]["lr"], c["momentum"]), device, c["stage3"]["epochs"], stage3_path)
    return model


def load_classifier(path, device):
    model = build_classifier(3)
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.to(device).eval()


def load_segmenter(path, cfg, device):
    model = UNet2D(1, 2, cfg["segmenter"]["init_features"])
    model.load_state_dict(torch.load(path, map_location="cpu"))
    return model.to(device).eval()


def make_pseudolabels(cfg, srcs, out_dir, device, classifier_path=None):
    """Grad-CAM + k-means pseudo-labels for the train and val slices (ICH-positive slices only)."""
    model = load_classifier(classifier_path or os.path.join(out_dir, CHECKPOINTS["stage3"]), device)
    gradcam = GradCAM(model, model.cam_layer)
    stores = {}
    for split in ("train", "val"):
        src = srcs[split]
        store = MaskStore(os.path.join(out_dir, "pseudolabels", split), cfg["data"]["image_size"])
        for i in tqdm(range(len(src)), desc=f"pseudo-labels ({split})"):
            if src.label(i) != 1:
                store.save(i, np.zeros((1, 1), np.uint8))
                continue
            hu, label, window = src.item(i)
            _, mask = cam_pseudolabel(gradcam, hu, window, device, label=label, cfg=cfg["pseudolabels"])
            store.save(i, mask)
        stores[split] = store
    gradcam.close()
    return stores


def train_segmenter_stage(cfg, srcs, out_dir, device, fully_supervised=False):
    """Train the U-Net on pseudo-labels (weakly supervised) or on ground-truth masks."""
    s = cfg["segmenter"]
    if fully_supervised:
        train_masks, val_masks = SourceMasks(srcs["train"]), SourceMasks(srcs["val"])
        path = os.path.join(out_dir, CHECKPOINTS["unet_fs"])
    else:
        size = cfg["data"]["image_size"]
        train_masks = MaskStore(os.path.join(out_dir, "pseudolabels", "train"), size)
        val_masks = MaskStore(os.path.join(out_dir, "pseudolabels", "val"), size)
        path = os.path.join(out_dir, CHECKPOINTS["unet"])
    train_ds = SegmentationDataset(srcs["train"], train_masks, train=True)
    val_ds = SegmentationDataset(srcs["val"], val_masks, train=False)
    sampler = balanced_sampler(mask_labels(train_masks, len(train_ds)))
    model = UNet2D(1, 2, s["init_features"])
    optimizer = torch.optim.Adam(model.parameters(), lr=s["lr"], eps=s["adam_eps"])
    train_segmenter(model, _loader(train_ds, s["batch_size"], cfg, sampler=sampler),
                    _loader(val_ds, s["batch_size"], cfg), optimizer, device, s["epochs"], path)
    return model


def evaluate(cfg, src, device, classifier_path=None, segmenter_path=None, mode="cam_or_unet", save_dir=None):
    """Evaluate on slices whose ground truth contains ICH.

    mode: 'cam' (classifier pseudo-label only), 'unet' (segmenter only) or
          'cam_or_unet' (logical OR of both, the paper's inference, Fig. 3).
    """
    use_cam = mode in ("cam", "cam_or_unet")
    use_unet = mode in ("unet", "cam_or_unet")
    gradcam = None
    if use_cam:
        model = load_classifier(classifier_path, device)
        gradcam = GradCAM(model, model.cam_layer)
    unet = load_segmenter(segmenter_path, cfg, device) if use_unet else None
    if save_dir:
        os.makedirs(save_dir, exist_ok=True)

    tracker = MetricTracker()
    size = cfg["data"]["image_size"]
    for i in tqdm(range(len(src)), desc=f"evaluate ({mode})"):
        target = src.mask(i)
        if target is None:
            continue
        hu, _, window = src.item(i)
        pred = np.zeros((size, size), dtype=np.uint8)
        if use_cam:
            _, cam_mask = cam_pseudolabel(gradcam, hu, window, device, label=None, cfg=cfg["pseudolabels"])
            pred |= cam_mask
        if use_unet:
            with torch.no_grad():
                out = unet(segmenter_input(hu, window).unsqueeze(0).to(device))
            pred |= predict_mask(out)[0].cpu().numpy()
        brain = src.brain_mask(i)
        if brain is not None:
            pred &= brain
        if save_dir and pred.any():
            np.savez_compressed(os.path.join(save_dir, f"{i:07d}.npz"), mask=pred)
        if target.any():
            tracker.update(pred, target)
    if gradcam is not None:
        gradcam.close()
    return tracker.summary()


def write_json(path, data):
    with open(path, "w") as f:
        json.dump(data, f, indent=2)
