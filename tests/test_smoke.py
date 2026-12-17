"""End-to-end smoke test on tiny synthetic CT scans (CPU, about a minute).

Run with:  python -m pytest tests -q
It checks that every stage runs and produces its outputs; it says nothing about accuracy.
"""

import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

nib = pytest.importorskip("nibabel")
torch = pytest.importorskip("torch")

from swich_seg.augmentation import augment  # noqa: E402
from swich_seg.config import load_config  # noqa: E402
from swich_seg.datasets import ScanBatchSampler  # noqa: E402
from swich_seg.metrics import dice, iou, tpr  # noqa: E402
from swich_seg.models import ResNetGRUClassifier, UNet2D, build_classifier  # noqa: E402
from swich_seg.pipeline import (  # noqa: E402
    CHECKPOINTS, build_sources, evaluate, make_pseudolabels, train_classifier_stages, train_segmenter_stage,
)
from swich_seg.preprocessing import classifier_input, segmenter_input  # noqa: E402
from swich_seg.pseudolabels import refine_cam  # noqa: E402
from swich_seg.sources import split_folds  # noqa: E402

SIZE = 64


def _fake_scans(folder, n_scans=6, depth=5, seed=0):
    """Synthetic head CTs: skull ring (~1000 HU), brain (~30 HU) and a bright blob (~70 HU) as ICH."""
    rng = np.random.default_rng(seed)
    img_dir, mask_dir = folder / "img", folder / "mask"
    img_dir.mkdir()
    mask_dir.mkdir()
    yy, xx = np.mgrid[:SIZE, :SIZE]
    r = np.hypot(yy - SIZE / 2, xx - SIZE / 2)
    for s in range(n_scans):
        vol = np.full((SIZE, SIZE, depth), -1000.0, np.float32)
        seg = np.zeros((SIZE, SIZE, depth), np.uint8)
        for z in range(depth):
            sl = np.full((SIZE, SIZE), -1000.0, np.float32)
            sl[r < 28] = 30 + rng.normal(0, 3, (r < 28).sum())
            sl[(r >= 24) & (r < 28)] = 1000
            if z in (1, 2, 3) and s % 3 != 0:
                cy, cx = rng.integers(22, 42, 2)
                blob = np.hypot(yy - cy, xx - cx) < 5
                sl[blob] = 70
                seg[:, :, z] = np.rot90(blob, -1)
            vol[:, :, z] = np.rot90(sl, -1)
        nib.save(nib.Nifti1Image(vol, np.eye(4)), str(img_dir / f"scan{s}.nii.gz"))
        nib.save(nib.Nifti1Image(seg, np.eye(4)), str(mask_dir / f"scan{s}.nii.gz"))
    return str(img_dir / "*.nii.gz"), str(mask_dir / "*.nii.gz")


def test_preprocessing_shapes_and_range():
    hu = np.random.uniform(-1000, 2000, (SIZE, SIZE)).astype(np.float32)
    x = classifier_input(hu)
    assert x.shape == (3, SIZE, SIZE)
    assert float(x.min()) >= 0 and float(x.max()) <= 255
    assert segmenter_input(hu).shape == (1, SIZE, SIZE)


def test_augment_keeps_mask_binary_and_aligned_shape():
    img = np.random.rand(SIZE, SIZE).astype(np.float32)
    mask = (np.random.rand(SIZE, SIZE) > 0.9).astype(np.uint8)
    for _ in range(20):
        a, m = augment(img, mask)
        assert a.shape == img.shape and m.shape == mask.shape
        assert set(np.unique(m)) <= {0, 1}


def test_metrics():
    a = np.zeros((4, 4), np.uint8)
    a[:2] = 1
    assert dice(a, a) == pytest.approx(1.0)
    assert tpr(a, a) == pytest.approx(1.0)
    assert iou(a, 1 - a) == pytest.approx(0.0)


def test_split_folds_is_a_partition():
    items = list(range(23))
    train, val, test = split_folds(items, test_fold=4)
    assert sorted(train + val + test) == items
    assert not set(train) & set(val) and not set(train) & set(test)


def test_refine_cam_finds_bright_soft_tissue_not_skull():
    sub = np.zeros((SIZE, SIZE), np.float32)
    sub[10:50, 10:50] = 60
    sub[20:30, 20:30] = 120
    sub[:, :5] = 255
    cam = np.zeros((SIZE, SIZE), np.float32)
    cam[5:55, 0:55] = 1.0
    mask = refine_cam(cam, sub)
    assert mask[25, 25] == 1 and mask[2, 2] == 0


def test_model_shapes():
    clf = build_classifier(1)
    assert clf(torch.zeros(2, 3, SIZE, SIZE)).shape == (2, 1)
    gru = ResNetGRUClassifier(clf.trunk)
    assert gru(torch.zeros(5, 3, SIZE, SIZE)).shape == (5, 1)
    assert UNet2D()(torch.zeros(2, 1, SIZE, SIZE)).shape == (2, 2, SIZE, SIZE)


def test_scan_batch_sampler_keeps_scans_separate():
    batches = list(ScanBatchSampler([[0, 1, 2, 3, 4], [5, 6]], seq_len=2))
    assert batches == [[0, 1], [2, 3], [4], [5, 6]]


def test_full_pipeline_runs(tmp_path):
    images, masks = _fake_scans(tmp_path)
    out = tmp_path / "run"
    cfg = load_config(overrides={
        "output_dir": str(out), "device": "cpu", "num_workers": 0, "seed": 0,
        "data": {"type": "nifti", "images": images, "masks": masks, "image_size": SIZE,
                 "slices_per_scan": 4, "n_folds": 3, "test_fold": 2},
        "classifier": {"pretrained": False, "batch_size": 4,
                       "stage1": {"lr": 1e-3, "epochs": 1}, "stage2": {"lr": 1e-3, "epochs": 1},
                       "stage3": {"lr": 1e-3, "epochs": 1}},
        "segmenter": {"batch_size": 4, "epochs": 1, "init_features": 4},
    })
    os.makedirs(out)
    device = torch.device("cpu")
    srcs = build_sources(cfg)
    assert len(srcs["train"]) % 4 == 0

    train_classifier_stages(cfg, srcs, str(out), device)
    for key in ("stage1", "stage2", "stage3"):
        assert (out / CHECKPOINTS[key]).exists()

    make_pseudolabels(cfg, srcs, str(out), device)
    assert (out / "pseudolabels" / "train").is_dir()

    train_segmenter_stage(cfg, srcs, str(out), device)
    train_segmenter_stage(cfg, srcs, str(out), device, fully_supervised=True)
    assert (out / CHECKPOINTS["unet"]).exists() and (out / CHECKPOINTS["unet_fs"]).exists()

    for mode in ("cam", "unet", "cam_or_unet"):
        m = evaluate(cfg, srcs["test"], device, str(out / CHECKPOINTS["stage3"]), str(out / CHECKPOINTS["unet"]), mode)
        assert m["slices"] >= 0 and set(m) >= {"dice", "tpr", "iou"}
