# An2DL-Challenge
AI challenge by danes_on_exchange

Hello world!

## Solutions

| folder | approach | public LB |
|---|---|---|
| [`convnext_none_5fold/`](convnext_none_5fold/) | ConvNeXt-Tiny, 5-fold ensemble + TTA, train cleaned of 332 "alien face" images + 1 blank | 0.8251 |
| [`convnext_robust_pl_ensemble/`](convnext_robust_pl_ensemble/) | ConvNeXt robust-aug + pseudo-label student, 0.5/0.5 prob ensemble | **0.8523** |
