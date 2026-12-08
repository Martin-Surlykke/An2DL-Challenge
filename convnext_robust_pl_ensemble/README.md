# ConvNeXt robust + pseudo-label ensemble (public LB 0.8523)

Final submission = 0.5 · robust model probs + 0.5 · pseudo-label student probs (`submission.csv`, argmax of the average of `probs/*.npy`).

| part | notebook | honest CV wF1 | public LB |
|---|---|---|---|
| robust ConvNeXt (channel-gain + background-offset augmentation) | `an2dl-convnext-robust.ipynb` | 0.855 clean / 0.851 corrupted* | 0.8485 |
| pseudo-label student, 5x20, duplicate-group folds | `an2dl-convnext-pl.ipynb` | 0.855 clean / 0.857 corrupted | 0.8502 |
| **ensemble 0.5/0.5** | – | – | **0.8523** |

\* robust-model CV used plain folds; near-duplicate train images (`dup_groups.csv`, 240 groups) inflate it. Group folds (StratifiedGroupKFold) give the honest number (~0.842 for the earlier model).

Full write-up: [REPORT.md](REPORT.md).

Why: test is colour/noise shifted vs train (~16% colour casts, ~19% background shift), so we augment for that, drop "alien face" junk, and fold by duplicate group.
