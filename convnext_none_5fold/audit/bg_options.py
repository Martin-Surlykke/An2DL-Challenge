"""Варианты обработки фона: чистые функции PIL.Image -> PIL.Image (только numpy + PIL) и превью.

Что показал аудит (см. REPORT.md): это два разных механизма.
  * серые train-кадры (996, классы 2/3/5/6) = яркость умножена на ~1.6–2.8 с обрезкой на 255:
    уровень фона 31 -> 51..88, шум 14 -> ~30, насыщенных пикселей в 13 раз больше;
  * светлый или тёмный фон в test (уровень 15..60) = аддитивный сдвиг: контраст и шум почти как в норме.

(a) normalize_background(img): уровень и шум по самому тёмному углу -> вычесть уровень ->
    поделить на коэффициент усиления, оценённый по шуму (только если шум выше нормы, то есть отменяем
    ×2) -> подавить зерно там, где нет объекта (мягкая маска). Применять КО ВСЕМ картинкам.
(b) add_background(img, level, sigma, mode, rng):
    mode="gain"   — умножить яркость так, чтобы фон стал level (как серые train-кадры);
    mode="offset" — сдвинуть фон на level и добавить шум до sigma (как в test).
    Шум устроен как в данных: каналы скоррелированы на ~0.3, соседние пиксели на ~0.35.
    sample_bg_params(rng) случайно выбирает режим и параметры.

Функции самодостаточны: блок между «НАЧАЛО/КОНЕЦ ДЛЯ НОУТБУКА» можно скопировать целиком.

Запуск:  python audit/bg_options.py   -> audit/grids/bg_a_*.png, audit/grids/bg_b_*.png
"""
# ======================= НАЧАЛО ДЛЯ НОУТБУКА =======================
import numpy as np
from PIL import Image

_CORNER = 32


def _gauss_blur(x: np.ndarray, s: float) -> np.ndarray:
    """Разделимый гауссов blur по осям 0 и 1 (numpy, края отражаются)."""
    r = max(1, int(3 * s))
    k = np.exp(-0.5 * (np.arange(-r, r + 1) / s) ** 2)
    k /= k.sum()
    for ax in (0, 1):
        pad = [(0, 0)] * x.ndim
        pad[ax] = (r, r)
        xp = np.pad(x, pad, mode="reflect")
        x = np.apply_along_axis(lambda v: np.convolve(v, k, mode="valid"), ax, xp)
    return x


REF_LEVEL = 31.4   # медиана corner_min нормальных train-кадров
REF_SIGMA = 14.3   # медиана bg_noise_sigma нормальных train-кадров (по каналам, как в flags.csv)


def estimate_background(a: np.ndarray, c: int = _CORNER):
    """a: HxWx3 float. -> (уровень по каналам [3], sigma шума: среднее по каналам MAD*1.4826),
    оба по самому тёмному углу (так же считается bg_noise_sigma в flags.csv)."""
    y = a.mean(2)
    sl = [(slice(None, c), slice(None, c)), (slice(None, c), slice(-c, None)),
          (slice(-c, None), slice(None, c)), (slice(-c, None), slice(-c, None))]
    k = int(np.argmin([np.median(y[s]) for s in sl]))
    patch = a[sl[k]].reshape(-1, 3)
    level = np.median(patch, 0)
    sigma = 1.4826 * np.median(np.abs(patch - level), 0).mean() + 1e-6
    return level, float(sigma)


def normalize_background(img: Image.Image, target_level: float = 0.0, z_lo: float = 2.0, z_hi: float = 5.0,
                         blur: float = 2.0, undo_gain: bool = True) -> Image.Image:
    """(a) Фон -> target_level (по умолчанию чёрный), зерно в фоне сглаживается, объект не трогается.

    undo_gain: если шум фона выше нормы (REF_SIGMA), картинку считаем усиленной в sigma/REF_SIGMA раз
    и делим (x - level) на этот коэффициент (не больше 3). Так серые train-кадры возвращаются к обычному
    контрасту. У test-кадров шум близок к норме, и они почти не масштабируются. Насыщенные (255) области
    после деления остаются плоскими: информация там уже потеряна.

    Маска объекта m строится по яркости, сглаженной blur'ом, в единицах шума фона:
    m = 0 при z < z_lo (чистый фон), m = 1 при z > z_hi (объект), между ними плавный переход.
    out = m * (x - level) + (1 - m) * blur(x - level): у галактики меняется только уровень,
    у фона пропадает высокочастотное зерно, а тусклые гало остаются, только размытыми.
    """
    a = np.asarray(img.convert("RGB"), dtype=np.float32)
    level, sigma = estimate_background(a)
    d = a - level
    if undo_gain:
        d = d / float(np.clip(sigma / REF_SIGMA, 1.0, 3.0))
    ds = _gauss_blur(d, blur)
    ys = ds.mean(2)
    # шум сглаженного фона оцениваем в том же углу, что и уровень
    c = _CORNER
    corners = [ys[:c, :c], ys[:c, -c:], ys[-c:, :c], ys[-c:, -c:]]
    cs = min(corners, key=lambda p: np.median(np.abs(p)))
    s_bl = 1.4826 * np.median(np.abs(cs - np.median(cs))) + 1e-6
    z = ys / s_bl
    t = np.clip((z - z_lo) / (z_hi - z_lo), 0, 1)
    m = (t * t * (3 - 2 * t))[..., None]
    out = m * d + (1 - m) * ds + target_level
    return Image.fromarray(np.clip(out + 0.5, 0, 255).astype(np.uint8))


def _correlated_noise(h: int, w: int, rng: np.random.Generator, rho: float = 0.3, spatial: float = 0.6):
    """Нормированный шум HxWx3: корреляция каналов ~rho, лёгкая пространственная корреляция."""
    common = rng.standard_normal((h, w, 1))
    n = np.sqrt(rho) * common + np.sqrt(1 - rho) * rng.standard_normal((h, w, 3))
    if spatial > 0:
        n = _gauss_blur(n, spatial)
    return n / n.std()


def add_background(img: Image.Image, level: float, sigma: float = None, mode: str = "offset", rng=None) -> Image.Image:
    """(b) Переводит фон картинки на уровень `level` (0..255).

    mode="gain":   x * (level / текущий уровень), обрезка 0..255. Шум и контраст растут вместе с уровнем,
                   а яркие области насыщаются, как у серых train-кадров. sigma не нужен.
    mode="offset": x + (level - текущий уровень), затем коррелированный шум до `sigma`
                   (sigma_add = sqrt(sigma^2 - текущий^2)), как сдвиг фона в test. level может быть
                   ниже текущего (тёмный фон).
    """
    rng = np.random.default_rng() if rng is None else rng
    a = np.asarray(img.convert("RGB"), dtype=np.float32)
    cur_level, cur_sigma = estimate_background(a)
    if mode == "gain":
        a = a * (level / max(cur_level.mean(), 1.0))
        return Image.fromarray(np.clip(a + 0.5, 0, 255).astype(np.uint8))
    a = a + (level - cur_level.mean())
    add = np.sqrt(max((sigma or cur_sigma) ** 2 - cur_sigma ** 2, 0.0))
    if add > 0:
        a = a + add * _correlated_noise(a.shape[0], a.shape[1], rng)
    return Image.fromarray(np.clip(a + 0.5, 0, 255).astype(np.uint8))


# Диапазоны из audit/flags.csv (печатаются при запуске): серые train corner_min p1..p99 ≈ 55..80;
# test corner_min p1..p99 ≈ 15..54, bg_noise_sigma в test p5..p95 ≈ 6..20.
GAIN_LEVEL_RANGE = (55.0, 80.0)
OFFSET_LEVEL_RANGE = (15.0, 55.0)
OFFSET_SIGMA_RANGE = (6.0, 20.0)


def sample_bg_params(rng=None, p_gain: float = 0.5):
    """-> dict(level=..., sigma=..., mode=...) для add_background(img, **params, rng=rng)."""
    rng = np.random.default_rng() if rng is None else rng
    if rng.random() < p_gain:
        return dict(level=float(rng.uniform(*GAIN_LEVEL_RANGE)), sigma=None, mode="gain")
    return dict(level=float(rng.uniform(*OFFSET_LEVEL_RANGE)), sigma=float(rng.uniform(*OFFSET_SIGMA_RANGE)),
                mode="offset")
# ======================= КОНЕЦ ДЛЯ НОУТБУКА =======================


def _preview():
    from pathlib import Path

    import pandas as pd
    from PIL import ImageDraw

    root = Path(__file__).resolve().parent.parent
    data, out = root / "data", root / "audit" / "grids"
    f = pd.read_csv(root / "audit" / "flags.csv")
    ok = ~f.is_alien & ~f.is_blank
    gr = f[(f.split == "train") & (f.is_grey_bg == True)]
    t = f[ok & (f.split == "test")]
    print(f"серые train corner_min p1..p99 = {gr.corner_min.quantile([.01, .99]).round(1).tolist()}; "
          f"test corner_min p1..p99 = {t.corner_min.quantile([.01, .99]).round(1).tolist()}, "
          f"test sigma p5..p95 = {t.bg_noise_sigma.quantile([.05, .95]).round(1).tolist()}")
    print(f"в коде: GAIN {GAIN_LEVEL_RANGE}, OFFSET {OFFSET_LEVEL_RANGE}, sigma {OFFSET_SIGMA_RANGE}")

    T = 160

    def tile(im, txt):
        im = im.resize((T, T))
        d = ImageDraw.Draw(im)
        d.rectangle((0, 0, T, 12), fill=0)
        d.text((2, 1), txt, fill=(255, 255, 0))
        return im

    def save(rows, fn, title):
        cols = max(len(r) for r in rows)
        g = Image.new("RGB", (cols * T, len(rows) * T + 18), (25, 25, 25))
        ImageDraw.Draw(g).text((4, 3), title, fill=(255, 255, 255))
        for i, r in enumerate(rows):
            for j, im in enumerate(r):
                g.paste(im, (j * T, i * T + 18))
        g.save(out / fn)

    def stats(im):
        a = np.asarray(im, dtype=np.float32)
        lv, s = estimate_background(a)
        return lv.mean(), s

    # (a): пары до|после по уровням фона
    rng = np.random.RandomState(0)
    tr, te = f[ok & (f.split == "train")], f[ok & (f.split == "test")]
    groups = [("test~15", te.iloc[(te.corner_min - 15).abs().argsort()[:40]]),
              ("test~35", te.iloc[(te.corner_min - 35).abs().argsort()[:40]]),
              ("test~45", te.iloc[(te.corner_min - 45).abs().argsort()[:40]]),
              ("test~58", te.iloc[(te.corner_min - 58).abs().argsort()[:40]]),
              ("train normal", tr[tr.is_grey_bg == False]),
              ("train grey", tr[tr.is_grey_bg == True]),
              ("train grey big", tr[(tr.is_grey_bg == True) & (tr.corner_range > 15)])]
    rows, rep = [], []
    for name, sub in groups:
        row = []
        for x in sub.sample(4, random_state=rng).itertuples():
            im = Image.open(data / x.split / f"{x.id}.png").convert("RGB")
            na = normalize_background(im)
            (l0, s0), (l1, s1) = stats(im), stats(na)
            rep.append((name, l0, s0, l1, s1))
            row += [tile(im, f"{x.id[:2]}{x.id[-5:]} bg{l0:.0f} s{s0:.0f}"), tile(na, f"  (a) bg{l1:.0f} s{s1:.0f}")]
        rows.append(row)
    save(rows, "bg_a_normalize.png", "(a) normalize_background: pairs BEFORE | AFTER; rows: test ~15/35/45/58, train normal, train grey, train grey w/ big objects")
    r = pd.DataFrame(rep, columns=["group", "lvl_before", "sig_before", "lvl_after", "sig_after"]).groupby("group", sort=False).mean().round(1)
    print("\n(a) уровень/шум фона до и после:\n", r.to_string())

    # (a) крупно: центр 128x128 в натуральном размере, чтобы видеть, не испорчена ли галактика
    rows = []
    for x in pd.concat([groups[5][1].sample(3, random_state=1), groups[3][1].sample(2, random_state=1),
                        groups[4][1].sample(2, random_state=1)]).itertuples():
        im = Image.open(data / x.split / f"{x.id}.png").convert("RGB")
        na = normalize_background(im)
        box = (64, 64, 192, 192)
        rows.append([tile(im.crop(box), f"{x.id[:2]}{x.id[-5:]} center"), tile(na.crop(box), "(a) center"),
                     tile(im.crop((0, 0, 64, 64)).resize((128, 128), Image.NEAREST), "corner x2"),
                     tile(na.crop((0, 0, 64, 64)).resize((128, 128), Image.NEAREST), "(a) corner x2")])
    save(rows, "bg_a_zoom.png", "(a) zoom: galaxy center 1:1 and corner x2, before/after")

    # (b): чистые train-картинки разных классов -> разные уровни фона
    g = np.random.default_rng(0)
    levels = [(15, 9, "offset"), (45, 14, "offset"), (60, 17, "offset"), (55, None, "gain"), (70, None, "gain"), (85, None, "gain")]
    rows = []
    for lab in range(10):
        x = tr[(tr.is_grey_bg == False) & (tr.label == lab)].sample(1, random_state=lab).iloc[0]
        im = Image.open(data / "train" / f"{x.id}.png").convert("RGB")
        row = [tile(im, f"{x.id[-5:]} L{lab} orig")]
        for lv, sg, md in levels:
            row.append(tile(add_background(im, lv, sg, md, g), f"(b) {md} {lv}" + (f" s{sg}" if sg else "")))
        rows.append(row)
    ref = tr[tr.is_grey_bg == True].sample(7, random_state=3)
    rows.append([tile(Image.open(data / "train" / f"{i}.png").convert("RGB"), f"REAL grey L{l}") for i, l in zip(ref.id, ref.label)])
    save(rows, "bg_b_augment.png", "(b) add_background: cols 2-4 offset (test-like), cols 5-7 gain (train-grey-like); last row = REAL grey train")
    print("\nсохранено: grids/bg_a_normalize.png, grids/bg_a_zoom.png, grids/bg_b_augment.png")


if __name__ == "__main__":
    _preview()
