"""Сводит результаты detect_alien.py и detect_grey_bg.py в audit/flags.csv и печатает сводку.

Запуск (после двух детекторов):  python audit/make_flags.py
"""
from pathlib import Path

import pandas as pd

OUT = Path(__file__).resolve().parent

COLS = ["id", "split", "label", "alien_score", "is_alien", "bg_mean", "bg_std", "is_grey_bg",
        "corner_min", "corner_range", "bg_noise_sigma", "is_blank"]


def main():
    a = pd.read_csv(OUT / "alien_scores.csv")
    b = pd.read_csv(OUT / "bg_stats.csv").drop(columns=["split", "label"])
    df = a.merge(b, on="id", validate="1:1")
    df["label"] = df.label.astype("Int64")
    df["is_grey_bg"] = df.is_grey_bg.astype("boolean")  # в test пусто (NaN): бинарный флаг не определён
    df = df[COLS]
    df.to_csv(OUT / "flags.csv", index=False, float_format="%.4f")

    tr, te = df[df.split == "train"], df[df.split == "test"]
    print(f"flags.csv: {len(df)} строк (train {len(tr)}, test {len(te)})\n")
    s = pd.DataFrame({
        "n": tr.groupby("label").size(),
        "is_alien": tr.groupby("label").is_alien.sum(),
        "is_grey_bg": tr.groupby("label").is_grey_bg.sum(),
        "alien&grey": tr.groupby("label").apply(lambda d: int((d.is_alien & d.is_grey_bg).sum())),
        "is_blank": tr.groupby("label").is_blank.sum(),
    })
    s.loc["всего"] = s.sum()
    print("TRAIN по классам:\n", s.to_string(), "\n")
    print("TEST: is_alien =", int(te.is_alien.sum()), "| is_blank =", int(te.is_blank.sum()),
          "| is_grey_bg = не определён (уровень фона непрерывный)")
    for t in (40, 45, 50):
        print(f"  test corner_min > {t}: {int((te.corner_min > t).sum())}")
    print("\nПересечение флагов в train:")
    print(pd.crosstab(tr.is_alien.rename("is_alien"), tr.is_grey_bg.rename("is_grey_bg")))


if __name__ == "__main__":
    main()
