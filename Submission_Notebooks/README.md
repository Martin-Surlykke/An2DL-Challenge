# AN2DL Challenge 2026–2027 — Submission Notebooks

**Team:** Danes on Exchange  
**Task:** 10-Class Galaxy Morphology Image Classification

This folder contains the executed Jupyter notebooks corresponding to the data cleaning, model architectures, training pipelines, and validation results presented in our project report. All notebooks are saved with full cell outputs visible for reproducibility.

## Notebooks Overview

| Notebook | Description & Report Reference |
| :--- | :--- |
| `E02_ANN2DL_Challenge_ResNet.ipynb` | **Baseline From-Scratch Architecture (Section 3.2 — E02):** Implements and trains a 29-layer pre-activation bottleneck ResNet (`ResNet-29v2`) from scratch on an 85/15 stratified split with geometric augmentations, learning rate scheduling, and early stopping. |
| `E05a-final-an2dl-convnext-robust.ipynb` | **Test-Shift Robust ConvNeXt-Small (Section 3.5 — E05):** Trains ConvNeXt-Small ($320 \times 320$) with per-channel gain and background-offset augmentations to handle test-set colour/noise shifts (`0.8485` public LB weighted F1). |
| `E05b-final-an2dl-convnext-pl.ipynb` | **Pseudo-Label Student & Final Ensemble (Sections 3.6–3.7 — E06–E07):** Trains a student model using near-duplicate stratified group folds and confident E05 pseudo-labels (`0.8502` LB), and averages probabilities ($0.5 / 0.5$) with the robust model for the final submission (`0.8523` LB). |
| `E04-an2dl-galaxy-abl-norm-f0_2.ipynb` | **Background Handling Ablation — `norm` Variant (Section 3.4 — E04):** Evaluates Fold 0 of ConvNeXt-Tiny ($256 \times 256$) with background level normalization and noise smoothing (`bg_mode='norm'`), achieving `0.8536` CV accuracy (`0.8336` macro F1) and confirming that raw images generalize better on the leaderboard. |
| `Preprocessing.ipynb` | **Data Audit, Cleaning & Background Pre-processing (Section 2 and Sections 3.4–3.5 — E04–E05):** Detects the 332 superimposed alien faces by scoring pretrained ConvNeXt-Tiny embeddings against 27 hand-picked seed images, and flags the blank frame (`train_03848`) and the 996 grey-background training images from background statistics. It writes the master audit flags (`audit/flags.csv`) and the 333 `DROP_IDS` that give the clean 3,995-image training set, produces visual verification grids, and provides the background normalisation and augmentation utilities (`normalize_background`, `add_background`) used in E04–E05. |

## Reproduction Notes
* **Environment:** Executed on Kaggle / Google Colab T4 GPUs using Python 3, TensorFlow/Keras, and PyTorch (`timm`, `torchvision`).
* **Dataset:** Requires the competition dataset (`an2dl2627` / `train.csv`, `train/`, `test/`, and `sample_submission.csv`) mounted in the working or input directory.
* **Seed:** All stratified splits and training runs use `SEED = 42`.
