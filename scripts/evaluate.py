"""Evaluate ICH segmentation (Dice, TPR, IoU) on the test split of a dataset.

The checkpoints can come from another dataset, e.g. models trained on RSNA evaluated on
INSTANCE or PhysioNet (the low-data experiments of the paper).

Examples:
    # Weakly supervised inference as in the paper: CAM pseudo-label OR U-Net output
    python scripts/evaluate.py --config configs/instance.yaml \
        --classifier runs/rsna/classifier_stage3_resnet_fc.pth \
        --segmenter runs/rsna/segmenter_unet.pth --mode cam_or_unet

    # Classifier CAM + k-means only
    python scripts/evaluate.py --config configs/instance.yaml --classifier <ckpt> --mode cam
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))

from swich_seg.config import load_config, resolve_device  # noqa: E402
from swich_seg.pipeline import CHECKPOINTS, build_sources, evaluate, seed_everything, write_json  # noqa: E402


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", required=True)
    parser.add_argument("--classifier", default=None, help="stage-3 classifier checkpoint")
    parser.add_argument("--segmenter", default=None, help="U-Net checkpoint")
    parser.add_argument("--mode", choices=["cam", "unet", "cam_or_unet"], default="cam_or_unet")
    parser.add_argument("--split", choices=["test", "val", "train"], default="test")
    parser.add_argument("--save-predictions", action="store_true", help="write predicted masks as .npz files")
    args = parser.parse_args()

    cfg = load_config(args.config)
    seed_everything(cfg["seed"])
    out = cfg["output_dir"]
    classifier = args.classifier or os.path.join(out, CHECKPOINTS["stage3"])
    segmenter = args.segmenter or os.path.join(out, CHECKPOINTS["unet"])
    srcs = build_sources(cfg)
    if args.split not in srcs:
        sys.exit(f"no '{args.split}' split defined in the config")
    save_dir = os.path.join(out, f"predictions_{args.split}_{args.mode}") if args.save_predictions else None
    metrics = evaluate(cfg, srcs[args.split], resolve_device(cfg["device"]), classifier, segmenter, args.mode, save_dir)
    metrics.update({"mode": args.mode, "split": args.split, "classifier": classifier, "segmenter": segmenter})
    os.makedirs(out, exist_ok=True)
    path = os.path.join(out, f"metrics_{args.split}_{args.mode}.json")
    write_json(path, metrics)
    print(f"Dice {metrics['dice']:.3f} +- {metrics['dice_std']:.3f} | TPR {metrics['tpr']:.3f} | "
          f"IoU {metrics['iou']:.3f} | {metrics['slices']} ICH slices  ->  {path}")


if __name__ == "__main__":
    main()
