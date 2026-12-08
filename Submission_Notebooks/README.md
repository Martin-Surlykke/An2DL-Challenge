# AN2DL Challenge 2026–2027 — Submission Notebooks

**Team:** Danes on Exchange  
**Task:** 10-Class Galaxy Morphology Image Classification

This folder contains the executed Jupyter notebooks corresponding to the data cleaning, model architectures, training pipelines, and validation results presented in our project report. All notebooks are saved with full cell outputs visible for reproducibility.

## Notebooks Overview

| Notebook | Description & Report Reference |
| :--- | :--- |
| `ANN2DL_Challenge_ResNet.ipynb` | **Baseline From-Scratch Architecture (Section 3.2 — E02):** Implements and trains a 29-layer pre-activation bottleneck ResNet (`ResNet-29v2`) from scratch on an 85/15 stratified split with geometric augmentations, learning rate scheduling, and early stopping. |

## Reproduction Notes
* **Environment:** Executed on Kaggle / Google Colab T4 GPUs using Python 3, TensorFlow/Keras, and PyTorch (`timm`, `torchvision`).
* **Dataset:** Requires the competition dataset (`an2dl2627` / `train.csv`, `train/`, `test/`, and `sample_submission.csv`) mounted in the working or input directory.
* **Seed:** All stratified splits and training runs use `SEED = 42`.
