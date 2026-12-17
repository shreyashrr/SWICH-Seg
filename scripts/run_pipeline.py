"""Run the whole weakly supervised pipeline for one config: classifier -> pseudo-labels -> U-Net -> evaluation.

Example:
    python scripts/run_pipeline.py --config configs/instance.yaml
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from swich_seg.config import load_config, resolve_device  # noqa: E402
from swich_seg.pipeline import (  # noqa: E402
    CHECKPOINTS, build_sources, evaluate, make_pseudolabels, seed_everything, train_classifier_stages,
    train_segmenter_stage, write_json,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg["seed"])
    out = cfg["output_dir"]
    os.makedirs(out, exist_ok=True)
    device = resolve_device(cfg["device"])
    srcs = build_sources(cfg)

    train_classifier_stages(cfg, srcs, out, device)
    make_pseudolabels(cfg, srcs, out, device)
    train_segmenter_stage(cfg, srcs, out, device)

    if "test" in srcs:
        for mode in ("cam", "unet", "cam_or_unet"):
            m = evaluate(cfg, srcs["test"], device, os.path.join(out, CHECKPOINTS["stage3"]),
                         os.path.join(out, CHECKPOINTS["unet"]), mode)
            write_json(os.path.join(out, f"metrics_test_{mode}.json"), m)
            print(f"{mode:12s} Dice {m['dice']:.3f}  TPR {m['tpr']:.3f}  IoU {m['iou']:.3f}  ({m['slices']} ICH slices)")


if __name__ == "__main__":
    main()
