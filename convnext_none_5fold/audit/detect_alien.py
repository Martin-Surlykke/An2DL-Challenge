"""Детектор «alien face» для train и test.

Признаки: эмбеддинги (GAP, без головы) convnext_tiny с ImageNet-весами из torchvision
(timm в окружении нет). Скор: средняя косинусная близость к k ближайшим seed-примерам
(seed = 27 alien из класса 4, отобраны визуально). Порог берётся из самой глубокой
впадины гистограммы между модами.

Запуск:  python audit/detect_alien.py
Выход:   audit/cache/emb_*.npy, audit/alien_scores.csv, audit/hist_alien.png,
         audit/grids/alien_seeds.png
"""
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torchvision
from PIL import Image

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "audit"
CACHE = OUT / "cache"

# 27 явных alien в классе 4 (отобраны вручную по полной сетке класса 4)
SEEDS = [f"train_{i:05d}" for i in (
    112, 146, 665, 745, 826, 947, 1040, 1131, 1320, 1423, 1513, 1840, 2345, 2671,
    2684, 2730, 2795, 2813, 2853, 2975, 3085, 3176, 3295, 3363, 3617, 4102, 4148)]
K = 5


def load_ids():
    tr = pd.read_csv(DATA / "train.csv")
    te = pd.read_csv(DATA / "sample_submission.csv")[["id"]]
    tr["split"], te["split"] = "train", "test"
    te["label"] = np.nan
    return pd.concat([tr, te], ignore_index=True)


@torch.no_grad()
def embed(df):
    CACHE.mkdir(parents=True, exist_ok=True)
    f = CACHE / "emb_convnext_tiny.npy"
    if f.exists():
        e = np.load(f)
        if len(e) == len(df):
            return e
    dev = "mps" if torch.backends.mps.is_available() else "cpu"
    w = torchvision.models.ConvNeXt_Tiny_Weights.IMAGENET1K_V1
    m = torchvision.models.convnext_tiny(weights=w)
    m.classifier[2] = torch.nn.Identity()  # оставляем LayerNorm+Flatten -> 768-d
    m.eval().to(dev)
    mean = torch.tensor([0.485, 0.456, 0.406], device=dev).view(1, 3, 1, 1)
    std = torch.tensor([0.229, 0.224, 0.225], device=dev).view(1, 3, 1, 1)
    out, bs = [], 64
    for i in range(0, len(df), bs):
        rows = df.iloc[i:i + bs]
        x = np.stack([np.asarray(Image.open(DATA / s / f"{d}.png").convert("RGB").resize((224, 224), Image.BILINEAR))
                      for d, s in zip(rows.id, rows.split)])
        x = torch.from_numpy(x).to(dev).permute(0, 3, 1, 2).float() / 255
        out.append(m((x - mean) / std).float().cpu().numpy())
        if (i // bs) % 40 == 0:
            print(f"  embed {i}/{len(df)}", flush=True)
    e = np.concatenate(out)
    np.save(f, e)
    return e


def gap_threshold(s, q=0.9):
    """Порог = середина самого широкого промежутка между соседними скорами в верхнем хвосте.
    Минимум сглаженной гистограммы здесь не годится: верхняя мода маленькая (~2%),
    и минимум попадает на одиночные выбросы (пустые серые кадры, cos ~0.51)."""
    v = np.sort(s[s > np.quantile(s, q)])
    i = int(np.argmax(np.diff(v)))
    return float((v[i] + v[i + 1]) / 2), float(v[i]), float(v[i + 1])


def main():
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    df = load_ids()
    e = embed(df)
    e = e - e.mean(0, keepdims=True)  # убираем общую компоненту, иначе все cos > 0.5
    e = e / np.linalg.norm(e, axis=1, keepdims=True)
    seed_idx = df.index[df.id.isin(SEEDS)].to_numpy()
    sims = e @ e[seed_idx].T
    # не считаем seed похожим на самого себя
    for j, i in enumerate(seed_idx):
        sims[i, j] = -1
    score = np.sort(sims, axis=1)[:, -K:].mean(1)
    df["alien_score"] = score

    thr, gap_lo, gap_hi = gap_threshold(score)
    df["is_alien"] = score > thr
    df[["id", "split", "label", "alien_score", "is_alien"]].to_csv(OUT / "alien_scores.csv", index=False)

    fig, ax = plt.subplots(1, 2, figsize=(13, 4))
    for sp, c in (("train", "C0"), ("test", "C1")):
        ax[0].hist(df.loc[df.split == sp, "alien_score"], bins=100, alpha=.6, label=sp, color=c)
        ax[1].hist(df.loc[df.split == sp, "alien_score"], bins=100, alpha=.6, label=sp, color=c, log=True)
    for a in ax:
        a.axvline(thr, color="r", ls="--", label=f"thr={thr:.3f}")
        a.axvspan(gap_lo, gap_hi, color="r", alpha=.08, label="empty gap")
        a.set_xlabel(f"alien_score (mean cos to top-{K} seeds)")
        a.legend()
    ax[1].set_title("log scale")
    fig.tight_layout()
    fig.savefig(OUT / "hist_alien.png", dpi=110)

    print(f"threshold = {thr:.3f}  (empty gap {gap_lo:.3f} .. {gap_hi:.3f})")
    for sp in ("train", "test"):
        d = df[df.split == sp]
        print(f"{sp}: is_alien = {d.is_alien.sum()} / {len(d)}")
    print(pd.crosstab(df[df.split == "train"].label, df[df.split == "train"].is_alien))
    print("borderline (|score-thr|<0.1):", int((np.abs(score - thr) < 0.1).sum()))
    print("score quantiles:", np.round(np.quantile(score, [.5, .9, .95, .97, .98, .99]), 3))
    print("seed min score:", score[seed_idx].min().round(3))


if __name__ == "__main__":
    main()
