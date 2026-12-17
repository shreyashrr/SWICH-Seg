# Changes from the original repository

This version reorganises the original research code into a package and fixes the issues that
prevented it from running. The method and hyperparameters follow the paper.

**Structure**
- Code moved into the `swich_seg/` package with one module per concern; duplicated files in
  `INSTANCE_Dataset/` and `RSNA_Files/` merged into shared modules.
- Separate scripts for each stage plus `run_pipeline.py`; hyperparameters moved to YAML configs.
- RSNA and NIfTI datasets share one interface, so all stages work on both.

**Fixes**
- Imports referring to files that did not exist under that name (`UNet2D`, `resnet_fc_model`,
  `clustering`, `gradcam_function`, `data_loader_INSTANCE`) and missing imports (`zipfile`, `glob`,
  `os`, `nibabel`, `tqdm`, `window_ct`, ...).
- `ResNet101` was not an `nn.Module`; `GRUClassifier` used an undefined `num_ftrs`.
- The GRU head returned one output per batch while targets were per slice; it now outputs one
  logit per slice, as in Fig. 2(b) of the paper.
- `BCELoss` was applied to raw logits; replaced by `BCEWithLogitsLoss` (same objective).
- Validation accuracy used `argmax` over a single output (always 0); now uses `sigmoid > 0.5`.
- Training scripts called the trainers without the validation loader, used undefined `val_data`,
  and the segmentation augmentation was called without the mask. Masks are now augmented with
  the same geometric transform as the image.
- RSNA trainers unpacked dataset outputs in a different order than the dataset returned them.
- Padding scans to 32 slices indexed out of range for scans shorter than 31 slices.
- The class-balanced samplers were created but never passed to the DataLoaders.
- Pseudo-label generation referenced an undefined mask for slices labelled negative.
- Evaluation compared a 2-channel ground truth with a 1-channel prediction.
- The segmenter learning rate now matches the paper (1e-3, Adam eps 1e-4).

**Behavioural notes**
- At inference, the CAM pseudo-label is produced when the classifier predicts ICH (p > 0.5);
  during pseudo-label generation for training, the ground-truth slice label is used.
- The frozen ResNet in classifier stage 3 is kept in eval mode so its batch-norm statistics stay fixed.
- Image interpolation for rotation/translation augmentation uses cubic splines (order 3) instead of order 5, for speed.
- Low-data datasets use a seeded 5-fold split by scan (`data.test_fold`).
