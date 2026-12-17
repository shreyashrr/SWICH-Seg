"""Configuration loading: YAML files merged over the defaults below (paper hyperparameters)."""

import copy

import yaml

DEFAULTS = {
    "output_dir": "runs/experiment",
    "device": "auto",
    "num_workers": 4,
    "seed": 0,
    "data": {
        "type": "nifti",
        "image_size": 512,
        "images": None,
        "masks": None,
        "brain_masks": None,
        "slices_per_scan": 32,
        "test_fold": 4,
        "n_folds": 5,
        "index_csv": None,
        "val_fraction": 0.1,
        "test_index_csv": None,
        "test_mask_dir": None,
    },
    "classifier": {
        "pretrained": True,
        "batch_size": 32,
        "momentum": 0.9,
        "stage1": {"lr": 1e-4, "epochs": 60},
        "stage2": {"lr": 1e-4, "epochs": 60},
        "stage3": {"lr": 1e-4, "epochs": 60},
    },
    "pseudolabels": {
        "cam_threshold": 0.7,
        "kmeans_k": 4,
        "skull_threshold": 140.0,
    },
    "segmenter": {
        "batch_size": 32,
        "lr": 1e-3,
        "adam_eps": 1e-4,
        "epochs": 70,
        "init_features": 16,
    },
}


def _merge(base, override):
    for key, value in (override or {}).items():
        if isinstance(value, dict) and isinstance(base.get(key), dict):
            _merge(base[key], value)
        else:
            base[key] = value
    return base


def load_config(path=None, overrides=None):
    cfg = copy.deepcopy(DEFAULTS)
    if path:
        with open(path) as f:
            _merge(cfg, yaml.safe_load(f) or {})
    return _merge(cfg, overrides or {})


def resolve_device(name):
    import torch

    if name == "auto":
        return torch.device("cuda" if torch.cuda.is_available() else "cpu")
    return torch.device(name)
