"""Сетки 8x8 для визуальной проверки (по flags.csv) -> audit/grids/*.png

Запуск:  python audit/make_grids.py
"""
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image, ImageDraw

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
OUT = ROOT / "audit" / "grids"
T = 128


def grid(rows: pd.DataFrame, fn: str, text, title: str, cols: int = 8):
    rows = rows.head(64)
    n = max(len(rows), 1)
    r = (n + cols - 1) // cols
    g = Image.new("RGB", (cols * T, r * T + 18), (25, 25, 25))
    ImageDraw.Draw(g).text((4, 3), f"{title}  (n={len(rows)})", fill=(255, 255, 255))
    for k, q in enumerate(rows.itertuples()):
        im = Image.open(DATA / q.split / f"{q.id}.png").convert("RGB").resize((T, T))
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, T, 12), fill=0)
        d.text((2, 1), text(q), fill=(255, 255, 0))
        g.paste(im, ((k % cols) * T, (k // cols) * T + 18))
    g.save(OUT / fn)


def lab(q):
    return "?" if pd.isna(q.label) else str(int(q.label))


def main():
    OUT.mkdir(parents=True, exist_ok=True)
    df = pd.read_csv(ROOT / "audit" / "flags.csv")
    tr = df[df.split == "train"]
    rng = np.random.RandomState(0)

    a_txt = lambda q: f"{q.id[:2]}{q.id[-5:]} L{lab(q)} a{q.alien_score:.2f}"
    a_thr = (df[df.is_alien].alien_score.min() + df[~df.is_alien].alien_score.max()) / 2
    # заголовки латиницей: в стандартном шрифте PIL нет кириллицы
    grid(df[df.is_alien].nlargest(64, "alien_score"), "alien_1_top.png", a_txt, "alien: top by score")
    near = df.assign(d=(df.alien_score - a_thr).abs()).nsmallest(64, "d").sort_values("alien_score", ascending=False)
    grid(near, "alien_2_borderline.png", a_txt, f"alien: 64 closest to threshold {a_thr:.3f} (sorted by score desc)")
    grid(df[~df.is_alien].sample(64, random_state=rng), "alien_3_not.png", a_txt, "alien: random NOT alien (train+test)")

    g_txt = lambda q: f"{q.id[:2]}{q.id[-5:]} L{lab(q)} m{q.corner_min:.0f} r{q.corner_range:.0f}"
    grey = tr[tr.is_grey_bg == True]
    norm = tr[tr.is_grey_bg == False]
    grid(grey.nlargest(64, "corner_min"), "grey_1_top.png", g_txt, "grey bg train: brightest corners")
    border = pd.concat([grey.nsmallest(32, "corner_min"), norm.nlargest(32, "corner_min")]).sort_values("corner_min", ascending=False)
    grid(border, "grey_2_borderline.png", g_txt, "grey bg train borderline: 32 darkest grey (top) + 32 brightest normal (bottom)")
    grid(norm.sample(64, random_state=rng), "grey_3_normal.png", g_txt, "train: normal background (random)")

    te = df[df.split == "test"]
    bad = te[te.is_alien | te.is_blank]
    grid(pd.concat([bad, te.nlargest(64 - len(bad), "corner_min")]), "test_bad.png", g_txt,
         f"test: alien={int(te.is_alien.sum())}, blank={int(te.is_blank.sum())}, then brightest background")
    print("сохранено в", OUT)


if __name__ == "__main__":
    main()
