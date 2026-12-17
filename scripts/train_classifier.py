"""Train the classifier M_class (stages 1-3) on image-level labels.

Example:
    python scripts/train_classifier.py --config configs/instance.yaml
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from swich_seg.config import load_config, resolve_device  # noqa: E402
from swich_seg.pipeline import build_sources, seed_everything, train_classifier_stages  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--stages", default="1,2,3", help="comma-separated stages to run, e.g. 3 to redo only the FC stage")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg["seed"])
    os.makedirs(cfg["output_dir"], exist_ok=True)
    srcs = build_sources(cfg)
    print({k: len(v) for k, v in srcs.items()}, "slices")
    stages = tuple(int(s) for s in args.stages.split(","))
    train_classifier_stages(cfg, srcs, cfg["output_dir"], resolve_device(cfg["device"]), stages)


if __name__ == "__main__":
    main()
