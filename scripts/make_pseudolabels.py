"""Generate Grad-CAM + k-means pseudo-labels for the training and validation slices.

Example:
    python scripts/make_pseudolabels.py --config configs/instance.yaml
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from swich_seg.config import load_config, resolve_device  # noqa: E402
from swich_seg.pipeline import build_sources, make_pseudolabels, seed_everything  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--classifier", default=None, help="stage-3 checkpoint (default: <output_dir>/classifier_stage3_resnet_fc.pth)")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg["seed"])
    srcs = build_sources(cfg)
    make_pseudolabels(cfg, srcs, cfg["output_dir"], resolve_device(cfg["device"]), args.classifier)
    print("pseudo-labels written to", os.path.join(cfg["output_dir"], "pseudolabels"))


if __name__ == "__main__":
    main()
