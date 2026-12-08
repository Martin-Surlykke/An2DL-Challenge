# Report: ConvNeXt robust + pseudo-label ensemble (public LB 0.8523)

Metric: weighted F1, 10 galaxy classes, 256x256 RGB. Train 4328 / test 14736.

## 1. Data findings that drive the design
- **Junk in train**: ~335 "alien face" images (label noise, all classes) -> removed.
- **Shortcut risk**: ~928 train images with a grey noisy background exist only in classes 2, 3, 5, 6 (test has ~45).
- **Test is shifted vs train**: ~16% of test images have per-channel colour casts (mostly green gain ~0.6x or ~1.5x, also cyan/yellow), ~19% have a background level shift (14-55 vs train ~31), <1% have lines/rectangles/blank. Train has no casts. A small model on cast images collapsed spirals (class 5/6 share 11.7 -> 4.3% and 8.9 -> 2.3%), i.e. it relied on colour.
- **Near-duplicates**: 497 clean train images in 240 duplicate groups (96% same label, 15 conflicting pairs, mostly 2/3). 79% of duplicate pairs fall in different folds, so plain K-fold CV is inflated: OOF wF1 0.971 on twins vs **0.842 honest** (0.855 reported). Only 9 test images duplicate train -> no leak to exploit.

## 2. Models
**Robust model** (`an2dl-convnext-robust.ipynb`): ConvNeXt-Small (`convnext_small.fb_in22k_ft_in1k`), 320 px, 5 folds, label smoothing 0.1, 8x dihedral TTA. Added augmentations for the test shift:
- `aug_chan` (p=0.5): per-channel gain on the signal above background, range 0.5-1.6.
- `aug_bg` (p=0.3): additive background offset, -17..+25 (0-255 units).
- A "corrupted" validation (every image gets a cast, half a bg offset, 10% an artifact) to measure robustness.
Result: clean CV wF1 0.855, corrupted 0.851, **public LB 0.8485** (previous ConvNeXt-S without these: 0.8373).

**Pseudo-label student** (`an2dl-convnext-pl.ipynb`): same architecture, 5 folds x 20 epochs, with
- folds by duplicate group (StratifiedGroupKFold, `dup_groups.csv`) -> honest CV;
- pseudo-labels from the teacher's soft TTA probabilities on test: top 35% most confident per class, min confidence 0.75 (0.65 for rare class 0) to keep class balance; added to the training part only, never to validation;
- background-filled affine augmentation.
Result: honest CV wF1 0.8551 (corrupted 0.8571), **public LB 0.8502**.

## 3. Ensemble
`0.5 * robust_probs + 0.5 * pl_probs`, argmax -> `submission.csv` (verified: identical to the argmax of `probs/*.npy`). **Public LB 0.8523** (best).

| submission | public LB |
|---|---|
| ConvNeXt-S baseline | 0.8373 |
| robust | 0.8485 |
| robust + class-bias tuning | 0.8470 |
| PL student | 0.8502 |
| **0.5 robust + 0.5 PL** | **0.8523** |

## 4. What did not help / caveats
- **Class-bias tuning** on honest OOF (+0.64 pt nested CV) gave no public gain (0.8470 vs 0.8485) -> not used.
- The cast-image class mix differs from normal (fewer 5/6, more 2/3). This is a real mix difference, not model error: the cast detector is unbiased (checked on magenta casts; images predicted 2/3 there are visually smooth ellipticals).
- CV-to-LB gap is ~2 pt because of the domain shift; the robust model's CV was computed with plain folds and is somewhat inflated by duplicates.
- Public LB is a fixed subset; the final score uses the private part.

## 5. Reproduce
Run `an2dl-convnext-robust.ipynb` (teacher, on Kaggle GPU), then `an2dl-convnext-pl.ipynb` (uses the teacher's test probs and `dup_groups.csv`), then average `probs/robust_test_probs.npy` and `probs/pl_test_probs.npy`.
