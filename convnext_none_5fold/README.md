# ConvNeXt-Tiny, 5-fold ensemble, cleaned train set

**Public leaderboard: 0.8251** (macro-F1)  ·  5-fold out-of-fold CV: accuracy 0.856, macro-F1 0.831

One self-contained Kaggle notebook ([`an2dl_convnext_5fold.ipynb`](an2dl_convnext_5fold.ipynb)). It:
1. drops 333 bad train images (see [Data audit](#1-data-audit-what-is-wrong-with-the-data));
2. fine-tunes an ImageNet ConvNeXt-Tiny on 5 stratified folds;
3. averages the 5 models' softmax over 8 rotations/flips of each test image.

All the outputs of the run are in [`outputs/`](outputs/). That includes the submitted `submission.csv` and the probability arrays for ensembling with your own models.

---

## Contents

| path | what |
|---|---|
| `an2dl_convnext_5fold.ipynb` | Kaggle notebook for training and inference. The drop list is built into it, so nothing else is needed. |
| `drop_train.csv` | The 333 removed train images: `id, label, reason (alien / blank), alien_score`. |
| `outputs/submission.csv` | The submission that scored **0.8251** on the public LB. |
| `outputs/test_probs.npy` | `(14736, 10)` softmax averaged over 5 folds × 8 TTA. Rows are in `sample_submission.csv` order. |
| `outputs/oof_probs.npy` | `(3995, 10)` out-of-fold softmax. Rows are `train.csv` order **after** removing `drop_train.csv` ids. |
| `outputs/train_log.txt` | Full training log: per-epoch metrics, per-fold TTA scores, confusion matrix. |
| `audit/` | Scripts used for the data audit, plus the full audit report (`REPORT_ru.md`, in Russian). |
| `images/` | Example grids and histograms from the audit. |

---

## 1. Data audit: what is wrong with the data

### 1.1 "Alien face" images: **332 in train, 0 in test → dropped**

Some train images show the same alien head pasted over a galaxy frame, rotated, scaled and shifted.

![alien examples](images/alien_1_top.jpg)

- **How we found them.**
  - Each image gets a ConvNeXt-T embedding, mean-centred.
  - We hand-picked 27 alien images as seeds.
  - An image's score is its mean cosine similarity to its 5 nearest seeds.
- **The score separates cleanly.** No image of the 19,064 (train + test) falls between 0.52 and 0.66 ([histogram](images/hist_alien.jpg)). The threshold is 0.589.
- **The face says nothing about the label.** There are 24–40 aliens in *every* class, regardless of class size.
  - So they are pure label noise.
  - In class 4 they were **a third of the class** (27 of 83).
- **Test has none**, so no special handling is needed at inference.

We also dropped one fully blank train frame (`train_03848`). After cleaning there are **3995 train images**, per class 0..9:

`183 / 313 / 706 / 645 / 56 / 549 / 541 / 445 / 240 / 317`

Class 4 has only 56 left, so the loss uses class weights.

### 1.2 Grey, noisy background: 996 train images, **only in classes 2/3/5/6**

![grey background examples](images/grey_1_top.jpg)

- **What the artefact is.** Brightness is multiplied by about 1.6–2.8 and clipped at 255. Background level and noise both rise about 2×, and galaxy cores become saturated.
- **Where it occurs.** It covers 35–44% of classes 2/3/5/6 and **never** occurs in any other class. That is a potential shortcut: "grey background → class 2/3/5/6".
- **How it is detected.** The median of the darkest 32×32 corner (`corner_min`) has a clean gap in train: normal images are 27–38, grey ones 51–88 ([histogram](images/hist_grey_bg.jpg)).
- **Test is different.** Its background level is continuous from about 15 to 60, with no gap ([strip by level](images/grey_levels_strip.jpg)). It looks like an additive offset, not the ×2 gain.

### 1.3 Does background handling help? **No, so this solution uses none.**

We compared three variants, all on fold 0 with the cleaned train set:

| `bg_mode` | what it does | fold-0 macro-F1 | public LB | epoch time |
|---|---|---|---|---|
| **`none`** | raw images | 0.826 | **0.8173** | 24 s |
| `norm` | subtract background level, undo gain, smooth background noise (every image) | 0.834 | 0.8041 | 55 s |
| `norm+gain` | as `norm`, plus a ×2-gain augmentation on 25% of train images of all classes | 0.820 | — | 60 s |

- **The differences are within noise.** Fold-to-fold spread for one setup is 0.82–0.85.
- **Normalisation scored worse on the LB.** It is also more than 2× slower.
- **The `none` model does not learn the shortcut.** Among its test predictions, the share of classes 2/3/5/6 is flat across background levels: 0.45 on dark backgrounds and 0.49 on bright ones. See the end of `train_log.txt`.

The background functions are still in the notebook (cell "Background functions"). They are only used when `CFG['bg_mode']` is not `'none'`.

---

## 2. Model and training

| | |
|---|---|
| backbone | `timm` `convnext_tiny.fb_in22k_ft_in1k`, pretrained, new 10-class head |
| input | 256×256, ImageNet mean/std |
| augmentation | random 90° rotation, horizontal flip, `RandomAffine(degrees=180, scale=0.9–1.15, translate=4%)`, `ColorJitter(brightness=0.15, contrast=0.15)` |
| loss | cross-entropy, label smoothing 0.1, class weights `(mean_count / count) ** 0.5` (normalised to mean 1) |
| optimiser | AdamW, lr 2e-4, weight decay 0.05, OneCycle (10% warm-up), AMP |
| schedule | 20 epochs, batch 48 |
| CV | `StratifiedKFold(5, shuffle=True, random_state=42)` on the cleaned train set |
| checkpoint | best validation accuracy per fold (no TTA) |
| inference | 8-way dihedral TTA (4 rotations × flip), softmax averaged over TTA and the 5 folds |

Rotation and flip are label-preserving because galaxies have no "up". The same symmetry is why the dihedral TTA works.

Runtime on a Kaggle T4/P100 GPU is about **45 min** in total (5 folds × 20 epochs × ~24 s, plus TTA).

---

## 3. Results

### Per fold (with TTA)

| fold | accuracy | macro-F1 |
|---|---|---|
| 0 | 0.851 | 0.826 |
| 1 | 0.860 | 0.851 |
| 2 | 0.860 | 0.838 |
| 3 | 0.851 | 0.827 |
| 4 | 0.856 | 0.819 |
| **OOF, all 3995** | **0.856** | **0.831** |
| **public LB** | | **0.8251** |

CV is slightly optimistic: the checkpoint for each fold is chosen on that fold's own validation set.

### Per class (OOF F1)

| class | 0 | 1 | 2 | 3 | 4 | 5 | 6 | 7 | 8 | 9 |
|---|---|---|---|---|---|---|---|---|---|---|
| F1 | **0.51** | 0.89 | 0.94 | 0.94 | 0.84 | 0.81 | 0.79 | **0.74** | 0.93 | 0.93 |

### Confusion matrix (OOF; rows = true, columns = predicted)

```
        0    1    2    3    4    5    6    7    8    9
0  [   78    8   11   22    7   10    2   39    0    6]
1  [    4  283    8    3    0    4    0    9    0    2]
2  [    3    7  668    1    0    7   16    3    0    1]
3  [    2    6    1  618    3    5    4    5    0    1]
4  [    2    0    0    2   48    0    0    0    2    2]
5  [    5    6    7   13    0  443   48   26    0    1]
6  [    2    2   23   11    0   41  425   36    1    0]
7  [   26   10    2    2    1   23   42  333    4    2]
8  [    1    2    0    0    0    1    0    4  223    9]
9  [    2    1    1    0    0    5    0    1    8  299]
```

**Main weaknesses:**
- **Class 0.** Only 43% of class 0 is predicted correctly; it is confused mostly with 7 and 3.
- **Classes 5 / 6 / 7.** They are mutually confused.

### Leaderboard history of this line of work

| submission | public LB |
|---|---|
| `bg_mode=none`, fold 0 only | 0.8173 |
| `bg_mode=norm`, fold 0 only | 0.8041 |
| average of the two above | 0.8180 |
| **`bg_mode=none`, 5-fold ensemble (this)** | **0.8251** |

---

## 4. How to run it

### On Kaggle (recommended)
1. **Create a notebook.** Go to *Create → New Notebook → File → Import Notebook* and upload `an2dl_convnext_5fold.ipynb`.
2. **Add the data.** Use *Add Input* to attach the competition data.
   - Any dataset with `train.csv`, `sample_submission.csv`, `train/*.png` and `test/*.png` works. The notebook finds the files anywhere under `/kaggle/input/`.
   - If the competition does not show up under *Add Input*, upload the data as a private dataset.
3. **Configure the session.** Set Accelerator to GPU (T4 or P100) and turn Internet **on**, so `timm` can download the pretrained weights.
4. **Run all.**
   - Outputs: `submission.csv`, `oof_probs.npy`, `test_probs.npy`.
   - To try something quickly, set `CFG['run_folds'] = [0]` (about 10 min).

### Locally
Put the data in `./data/`, laid out as `data/train.csv`, `data/train/*.png` and so on, then run the notebook. Without CUDA it falls back to MPS/CPU, which is slow.

### Re-running the audit (optional)
The scripts in `audit/` expect the repo layout `<root>/data/...` and `<root>/audit/...`. Run them in this order:

```
python audit/detect_alien.py     # embeddings -> alien_scores.csv
python audit/detect_grey_bg.py   # corner statistics -> bg_stats.csv
python audit/make_flags.py       # -> flags.csv
python audit/make_grids.py       # -> grids/*.png
python audit/bg_options.py       # background functions + previews
```

Code comments and the full report are in Russian.

### Ensembling with your own model
```python
import numpy as np, pandas as pd
p_ours  = np.load('convnext_none_5fold/outputs/test_probs.npy')  # rows = sample_submission order
p_yours = ...                                                     # (14736, 10) softmax, same order
sub = pd.read_csv('sample_submission.csv')
sub['label'] = (p_ours + p_yours).argmax(1)
sub.to_csv('submission.csv', index=False)
```

---

## 5. Ideas for next steps
- **Bigger model or higher resolution.** For example `convnext_small`, `efficientnet_b3`, or 320–384 px input. This is probably the largest remaining gain, since data issues are already handled.
- **Look at class 0 errors.** Compare the 0↔7 and 0↔3 mistakes to see whether it is label noise or genuinely similar morphology.
- **Train longer.** Validation was still improving at epoch 15–19.
- **Ensemble diverse models.** Averaging two fold-0 models already helped a little. Use `test_probs.npy` from this run.
