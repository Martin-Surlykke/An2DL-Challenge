"""Детектор серого шумного фона (и пустых кадров) для train и test.

Признаки (все по яркости = среднее RGB):
  bg_mean, bg_std  — по бордюру шириной 20 px (как в задании);
  corner_min       — медиана самого тёмного из 4 углов 32x32. Основной признак: при сером
                     фоне подняты все углы, а у крупного плана (галактика на весь кадр) хотя бы
                     один угол остаётся тёмным. Медиана по бордюру их путала, а этот признак нет;
  corner_range     — max - min медиан углов (при сером фоне углы ровные);
  bg_noise_sigma   — шум фона: 1.4826 * MAD в самом тёмном углу, среднее по каналам.

Порог (только train): середина пустого промежутка гистограммы corner_min (≈38..51).
В test разрыва нет: уровень фона там плавно меняется примерно от 15 до 60. Поэтому is_grey_bg
для test не ставится (NaN), а corner_min пишется как непрерывная величина.

Запуск:  python audit/detect_grey_bg.py
Выход:   audit/bg_stats.csv, audit/hist_grey_bg.png
"""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "audit"
B = 20   # ширина бордюра
C = 32   # размер угла
GREY_CLASSES = {2, 3, 5, 6}


def bg_stats(img: Image.Image) -> dict:
    a = np.asarray(img.convert("RGB"), dtype=np.float32)
    y = a.mean(2)
    m = np.ones(y.shape, bool)
    m[B:-B, B:-B] = False
    sl = [(slice(None, C), slice(None, C)), (slice(None, C), slice(-C, None)),
          (slice(-C, None), slice(None, C)), (slice(-C, None), slice(-C, None))]
    cmed = [float(np.median(y[s])) for s in sl]
    k = int(np.argmin(cmed))
    patch = a[sl[k]].reshape(-1, 3)
    sig = 1.4826 * np.median(np.abs(patch - np.median(patch, 0)), 0)
    return dict(bg_mean=float(y[m].mean()), bg_std=float(y[m].std()),
                corner_min=min(cmed), corner_range=max(cmed) - min(cmed),
                bg_noise_sigma=float(sig.mean()), img_std=float(y.std()))


def load_ids():
    tr = pd.read_csv(DATA / "train.csv")
    te = pd.read_csv(DATA / "sample_submission.csv")[["id"]]
    tr["split"], te["split"] = "train", "test"
    te["label"] = np.nan
    return pd.concat([tr, te], ignore_index=True)


def gap_threshold(v, lo, hi):
    """Середина самого широкого промежутка между соседними значениями внутри [lo, hi]."""
    s = np.sort(v[(v > lo) & (v < hi)])
    i = int(np.argmax(np.diff(s)))
    return float((s[i] + s[i + 1]) / 2), float(s[i]), float(s[i + 1])


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = load_ids()
    df = pd.concat([df, pd.DataFrame([bg_stats(Image.open(DATA / s / f"{i}.png"))
                                      for i, s in zip(df.id, df.split)])], axis=1)
    trn = df.split == "train"
    thr, glo, ghi = gap_threshold(df.loc[trn, "corner_min"].to_numpy(), 30, 70)
    df["is_grey_bg"] = np.where(trn, df.corner_min > thr, np.nan)
    df["is_blank"] = df.img_std < 5   # однотонный кадр без галактики
    df.to_csv(OUT / "bg_stats.csv", index=False)

    tr, te = df[trn], df[~trn]
    g = tr.label.isin(GREY_CLASSES)
    fig, ax = plt.subplots(1, 3, figsize=(18, 5))
    bins = np.arange(0, 121, 1)
    ax[0].hist([tr[~g].corner_min, tr[g].corner_min], bins=bins, stacked=True, color=["C0", "C3"],
               label=["train: прочие классы", "train: классы 2/3/5/6"])
    ax[0].axvline(thr, color="k", ls="--", label=f"порог {thr:.1f}")
    ax[0].axvspan(glo, ghi, color="k", alpha=.07)
    ax[1].hist(te.corner_min, bins=bins, color="C1", label="test")
    for a, t in zip(ax[:2], ("train", "test")):
        a.set_yscale("log"); a.set_title(f"{t}: corner_min"); a.set_xlabel("яркость самого тёмного угла"); a.legend()
    ax[2].scatter(te.corner_min, te.bg_noise_sigma, s=2, c="C1", alpha=.3, label="test")
    ax[2].scatter(tr[~g].corner_min, tr[~g].bg_noise_sigma, s=3, c="C0", label="train: прочие")
    ax[2].scatter(tr[g].corner_min, tr[g].bg_noise_sigma, s=3, c="C3", alpha=.5, label="train: 2/3/5/6")
    ax[2].set_xlabel("corner_min"); ax[2].set_ylabel("bg_noise_sigma"); ax[2].legend()
    fig.tight_layout()
    fig.savefig(OUT / "hist_grey_bg.png", dpi=100)

    print(f"порог corner_min > {thr:.2f}  (пустой промежуток в train {glo:.2f} .. {ghi:.2f})")
    print("train is_grey_bg:", int(tr.is_grey_bg.sum()), "/", len(tr))
    print(pd.crosstab(tr.label, tr.is_grey_bg.astype(bool)))
    print("серые вне классов 2/3/5/6:", int((tr.is_grey_bg.astype(bool) & ~g).sum()))
    print("train в пределах ±8 от порога:", int((np.abs(tr.corner_min - thr) < 8).sum()))
    for t in (40, 45, 50):
        print(f"test corner_min > {t}: {int((te.corner_min > t).sum())}")
    print("пустые кадры:", df[df.is_blank].id.tolist())


if __name__ == "__main__":
    main()
