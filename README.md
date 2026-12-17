# SWICH-Seg: Label-Efficient Weakly Supervised ICH Segmentation in Low-Data NCCT

Official code for

> **Label-Efficient Sequential Model-Based Weakly Supervised Intracranial Hemorrhage Segmentation in Low-Data Non-Contrast CT Imaging**
> Shreyas H. Ramananda and Vaanathi Sundaresan — *Medical Physics*, 2025.
> [doi:10.1002/mp.17689](https://doi.org/10.1002/mp.17689) · Preliminary version presented at IEEE ISBI 2024.

SWICH-Seg segments intracranial hemorrhage (ICH) on non-contrast CT **using only slice-level labels** (ICH present / absent) instead of costly voxel-level annotations. A classifier that models dependencies between neighbouring slices produces class activation maps, which are refined into pseudo-masks and used to train a segmentation network. Training on a large image-level-labelled dataset (RSNA) gives accurate segmentation on small datasets where few annotations exist.

## Method

![Classifier training](assets/classifier_training.png)

1. **Pre-processing.** Each slice is windowed three times (brain 40/80, subdural 80/200, bone 600/2800 HU) and stacked into a 3-channel image.
2. **Classifier with inter-slice context (M_class).**
   (a) ResNet-101 is trained on single slices with image-level labels;
   (b) its last FC layer is replaced by a 3-layer GRU (256) + FC (128 → 64 → 1) and the model is fine-tuned on contiguous slices of each scan;
   (c) the GRU head is removed, a new FC-2048 layer is added and fine-tuned on top of the frozen, GRU-tuned ResNet.
3. **Pseudo-labels.** Grad-CAM of the final classifier is thresholded (0.7), applied to the subdural-window image and clustered with k-means (k = 4); skull clusters (mean intensity ≥ 140) are discarded, the brightest remaining cluster is taken as ICH and dilated.
4. **Segmentation (M_seg).** A 2D U-Net is trained on the brain-window slices with the pseudo-labels (Dice loss).
5. **Inference.** Final mask = CAM pseudo-label **OR** U-Net prediction.

![Training and inference](assets/pipeline.png)

## Results (from the paper)

Weakly supervised models trained on RSNA (image-level labels only) and applied to the low-data datasets:

| Dataset | Setting 1: RSNA-trained M_class (CAM pseudo-labels) | Setting 2: RSNA-trained M_seg |
|---|---|---|
| PhysioNet | Dice 0.45 ± 0.24, TPR 0.51 | **Dice 0.48 ± 0.23**, TPR 0.58 |
| INSTANCE | Dice 0.52 ± 0.30, TPR 0.57 | **Dice 0.56 ± 0.30**, TPR 0.70 |

Comparison on PhysioNet:

| Method | Dice | IoU |
|---|---|---|
| SAM (weakly supervised prompts) | 0.39 | 0.29 |
| MedSAM | 0.30 | 0.21 |
| SAM, fine-tuned | 0.33 | 0.23 |
| SWIN-HGI-SAM (previous weakly supervised state of the art) | 0.44 | 0.32 |
| **SWICH-Seg (ours)** | **0.48** | **0.34** |

Using only 50% of the RSNA ICH slices was enough; more training data did not improve results further. See the paper for the full experiments, including subtype analysis and fully supervised baselines.

## Installation

```bash
git clone https://github.com/shreyashrr/SWICH-Seg.git
cd SWICH-Seg
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Python ≥ 3.9 and PyTorch ≥ 1.13 are required. A GPU is strongly recommended for training (the paper used an NVIDIA RTX A6000).

Check that everything works (CPU, about a minute, synthetic data):

```bash
python -m pytest tests -q
```

## Data

| Dataset | Format | Labels | Source |
|---|---|---|---|
| RSNA Intracranial Hemorrhage Detection | DICOM slices | slice-level | [Kaggle](https://www.kaggle.com/c/rsna-intracranial-hemorrhage-detection/) |
| INSTANCE 2022 | NIfTI volumes | voxel-level | [grand-challenge](https://instance.grand-challenge.org/) |
| PhysioNet CT-ICH | NIfTI volumes | voxel-level | [PhysioNet](https://physionet.org/content/ct-ich/1.3.1/) |

For INSTANCE and PhysioNet, slice-level labels are derived from the voxel masks (a slice is positive if it contains any ICH). Point the `images` / `masks` globs in `configs/instance.yaml` and `configs/physionet.yaml` to your files; images and masks are matched by sorted file name.

For RSNA, build a slice index (reads only DICOM headers):

```bash
python scripts/prepare_rsna.py --labels data/rsna/stage_2_train.csv \
    --dicom-dir data/rsna/stage_2_train --out data/rsna/index.csv
```

## Usage

Run every stage for one configuration (classifier → pseudo-labels → U-Net → evaluation):

```bash
python scripts/run_pipeline.py --config configs/instance.yaml
```

Or run the stages separately:

```bash
python scripts/train_classifier.py  --config configs/instance.yaml   # M_class, stages 1-3
python scripts/make_pseudolabels.py --config configs/instance.yaml   # Grad-CAM + k-means pseudo-labels
python scripts/train_segmenter.py   --config configs/instance.yaml   # U-Net on pseudo-labels
python scripts/evaluate.py          --config configs/instance.yaml --mode cam_or_unet
```

**Large → low-data setting (main result).** Train on RSNA, then evaluate the RSNA models on INSTANCE or PhysioNet:

```bash
python scripts/train_classifier.py  --config configs/rsna.yaml
python scripts/make_pseudolabels.py --config configs/rsna.yaml
python scripts/train_segmenter.py   --config configs/rsna.yaml

python scripts/evaluate.py --config configs/instance.yaml \
    --classifier runs/rsna/classifier_stage3_resnet_fc.pth \
    --segmenter  runs/rsna/segmenter_unet.pth --mode cam_or_unet
```

**Fully supervised baseline** (U-Net on ground-truth masks):

```bash
python scripts/train_segmenter.py --config configs/instance.yaml --fully-supervised
python scripts/evaluate.py --config configs/instance.yaml --mode unet \
    --segmenter runs/instance_fold4/segmenter_unet_fully_supervised.pth
```

**Cross-validation.** The low-data datasets are split into 5 folds of scans; `data.test_fold` (0-4) selects the test fold, half of the preceding fold is used for validation and the rest for training. Run the pipeline once per fold with a different `output_dir`.

Evaluation reports Dice, TPR and IoU averaged over test slices that contain ICH, and writes them to `<output_dir>/metrics_<split>_<mode>.json`. `--mode` is `cam` (classifier pseudo-label only), `unet` (segmenter only) or `cam_or_unet` (the paper's inference).

## Configuration

All hyperparameters are in `configs/*.yaml` and default to the values reported in the paper:

| | RSNA | INSTANCE / PhysioNet |
|---|---|---|
| Classifier optimiser | SGD, momentum 0.9, batch 32, lr 1e-3, 125 epochs | lr 1e-4, 60 epochs |
| Segmenter optimiser | Adam (ε = 1e-4), batch 32, lr 1e-3, 60 epochs | 70 epochs |
| Pseudo-labels | CAM threshold 0.7, k-means k = 4, skull threshold 140 | same |
| Augmentation | flip, translation ±15 px, rotation ±15°, intensity scaling 0.9-1.1 | same |
| Sampling | slices drawn inversely proportional to class frequency | same |

The paper does not report separate epoch counts for the three classifier stages; each stage uses the classifier epoch count by default and can be changed per stage in the config.

## Repository structure

```
swich_seg/
  preprocessing.py   CT windowing, 3-channel / 1-channel network inputs
  augmentation.py    random flip, translation, rotation, intensity scaling
  sources.py         NIfTI (INSTANCE, PhysioNet) and RSNA DICOM slice sources, fold splits
  datasets.py        PyTorch datasets, balanced and scan-wise samplers, pseudo-label storage
  models.py          ResNet-101, ResNet-GRU, ResNet-FC classifiers and 2D U-Net
  pseudolabels.py    Grad-CAM and k-means refinement into pseudo-labels
  training.py        training loops
  losses.py          Dice loss
  metrics.py         Dice, TPR, IoU
  pipeline.py        the stages, used by the scripts
  config.py          configuration loading
scripts/             prepare_rsna, train_classifier, make_pseudolabels, train_segmenter, evaluate, run_pipeline
configs/             rsna.yaml, instance.yaml, physionet.yaml
tests/               end-to-end smoke test on synthetic data
```

## Citation

```bibtex
@article{ramananda2025swichseg,
  title   = {Label-Efficient Sequential Model-Based Weakly Supervised Intracranial Hemorrhage Segmentation in Low-Data Non-Contrast CT Imaging},
  author  = {Ramananda, Shreyas H. and Sundaresan, Vaanathi},
  journal = {Medical Physics},
  year    = {2025},
  doi     = {10.1002/mp.17689}
}
```

## License

Released under the [MIT License](LICENSE). The datasets are subject to their own licences and terms of use.
