"""Build the RSNA slice index CSV (path, label, study, z) used by the RSNA configs.

Uses the Kaggle RSNA Intracranial Hemorrhage Detection files:
    stage_2_train.csv      (rows like "ID_12cadc6af_any,1")
    stage_2_train/*.dcm    (DICOM slices)
Only DICOM headers are read (study UID and slice position), so this is reasonably fast.

Example:
    python scripts/prepare_rsna.py --labels data/rsna/stage_2_train.csv \
        --dicom-dir data/rsna/stage_2_train --out data/rsna/index.csv
"""

import argparse
import csv
import os

import pydicom
from tqdm import tqdm


def read_any_labels(path):
    labels = {}
    with open(path, newline="") as f:
        for row in csv.DictReader(f):
            image_id, _, kind = row["ID"].rpartition("_")
            if kind == "any":
                labels[image_id] = int(row["Label"])
    return labels


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--labels", required=True, help="stage_2_train.csv")
    parser.add_argument("--dicom-dir", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--max-studies", type=int, default=None, help="keep only the first N studies (quick tests)")
    args = parser.parse_args()

    labels = read_any_labels(args.labels)
    rows, skipped = [], 0
    for image_id, label in tqdm(sorted(labels.items()), desc="reading DICOM headers"):
        path = os.path.join(args.dicom_dir, image_id + ".dcm")
        try:
            ds = pydicom.dcmread(path, stop_before_pixels=True)
            rows.append({"path": path, "label": label, "study": ds.StudyInstanceUID,
                         "z": float(ds.ImagePositionPatient[2])})
        except Exception:
            skipped += 1

    if args.max_studies:
        keep = sorted({r["study"] for r in rows})[: args.max_studies]
        keep = set(keep)
        rows = [r for r in rows if r["study"] in keep]

    os.makedirs(os.path.dirname(os.path.abspath(args.out)), exist_ok=True)
    with open(args.out, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "label", "study", "z"])
        writer.writeheader()
        writer.writerows(rows)
    print(f"wrote {len(rows)} slices from {len({r['study'] for r in rows})} studies to {args.out} ({skipped} unreadable files skipped)")


if __name__ == "__main__":
    main()
