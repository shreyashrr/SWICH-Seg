"""Train the U-Net segmenter M_seg on pseudo-labels (default) or on ground-truth masks.

Examples:
    python scripts/train_segmenter.py --config configs/instance.yaml
    python scripts/train_segmenter.py --config configs/instance.yaml --fully-supervised
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from swich_seg.config import load_config, resolve_device  # noqa: E402
from swich_seg.pipeline import build_sources, seed_everything, train_segmenter_stage  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--fully-supervised", action="store_true", help="train on ground-truth masks (baseline)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg["seed"])
    srcs = build_sources(cfg)
    train_segmenter_stage(cfg, srcs, cfg["output_dir"], resolve_device(cfg["device"]), args.fully_supervised)


if __name__ == "__main__":
    main()
