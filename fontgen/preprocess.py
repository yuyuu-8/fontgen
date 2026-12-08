"""Предобработка пользовательских изображений букв — повторяет конвейер датасета.

Шаги: оттенки серого → бинаризация по Оцу → инверсия, если фон тёмный → обрезка по рамке →
единый масштаб для всех загруженных букв → вертикальное положение по статистике train (медианные
верх/низ каждого символа в кадре 64×64, так что выносные Q, J, Д, Ц, Щ встают ниже базовой линии) →
центрирование по горизонтали.
"""

from __future__ import annotations

import base64
import io
import json
from pathlib import Path

import numpy as np
from PIL import Image
from skimage.filters import threshold_otsu

from fontgen.data.charsets import CHAR_ID, N_CHARS
from fontgen.data.loaders import DEFAULT_ROOT, load_arrays

SIZE = 64
MAX_WIDTH = 60


def glyph_stats(root=DEFAULT_ROOT, cache: Path | None = None) -> dict:
    """Медианы по train: верхняя и нижняя строка, высота и ширина глифа каждого символа в кадре 64×64."""
    if cache and Path(cache).exists():
        return json.loads(Path(cache).read_text())
    images, mask, df = load_arrays(str(root))
    tr = df[(df.split == "train") & ~df.is_extra.astype(bool)].font_id.to_numpy()
    st = {"top": [], "bottom": [], "height": [], "width": []}
    for c in range(N_CHARS):
        fs = tr[mask[tr, c]]
        im = images[fs, c] > 0
        rows, cols = im.any(2), im.any(1)
        top = rows.argmax(1)
        bottom = SIZE - 1 - rows[:, ::-1].argmax(1)
        left = cols.argmax(1)
        right = SIZE - 1 - cols[:, ::-1].argmax(1)
        st["top"].append(float(np.median(top)))
        st["bottom"].append(float(np.median(bottom)))
        st["height"].append(float(np.median(bottom - top + 1)))
        st["width"].append(float(np.median(right - left + 1)))
    if cache:
        Path(cache).parent.mkdir(parents=True, exist_ok=True)
        Path(cache).write_text(json.dumps(st))
    return st


def decode_image(data: str | bytes) -> Image.Image:
    """base64 (можно с префиксом data:image/...;base64,) или байты → PIL.Image."""
    if isinstance(data, str):
        if "," in data[:100]:
            data = data.split(",", 1)[1]
        data = base64.b64decode(data)
    from PIL import ImageOps

    img = ImageOps.exif_transpose(Image.open(io.BytesIO(data)))  # поворот по EXIF, как в браузере
    if img.mode in ("RGBA", "LA") or "transparency" in img.info:
        bg = Image.new("RGBA", img.size, (255, 255, 255, 255))
        bg.alpha_composite(img.convert("RGBA"))
        img = bg
    return img.convert("L")


def binarize(img: Image.Image) -> np.ndarray:
    """→ float [H, W] в [0, 1], 1 — штрих. Порог Оцу решает, где фон и где штрих; если рамка изображения
    темнее порога — фон тёмный, изображение инвертируется. Края сохраняют сглаживание: уровень фона → 0,
    уровень штриха (95-й перцентиль) → 1."""
    a = np.asarray(img, dtype=np.float32) / 255.0
    if a.max() - a.min() < 1e-3:
        raise ValueError("изображение пустое (одного цвета)")
    t = threshold_otsu(a)
    border = np.concatenate([a[0], a[-1], a[:, 0], a[:, -1]])
    ink = a if border.mean() < t else 1.0 - a
    t_ink = t if border.mean() < t else 1.0 - t
    bg = float(np.median(ink[ink < t_ink])) if (ink < t_ink).any() else 0.0
    fg = float(np.percentile(ink[ink >= t_ink], 95)) if (ink >= t_ink).any() else 1.0
    ink = np.clip((ink - bg) / max(1e-6, fg - bg), 0.0, 1.0)
    ink[ink < 0.15] = 0.0
    return ink


def crop(ink: np.ndarray) -> np.ndarray:
    ys, xs = np.nonzero(ink > 0.5)
    if len(ys) == 0:
        raise ValueError("на изображении не найден штрих")
    return ink[ys.min():ys.max() + 1, xs.min():xs.max() + 1]


def preprocess_letters(items: list[tuple[str, Image.Image]], stats: dict) -> tuple[np.ndarray, list[int]]:
    """items: [(символ, изображение)] → (uint8 [K, 64, 64] в формате датасета, char_ids)."""
    crops, cids = [], []
    for ch, img in items:
        if ch not in CHAR_ID:
            raise ValueError(f"символ «{ch}» не входит в набор (только заглавные латиница и кириллица)")
        cids.append(CHAR_ID[ch])
        crops.append(crop(binarize(img)))
    # единый масштаб: медиана отношений «типичная высота символа в кадре / высота на картинке»
    ratios = [stats["height"][c] / cr.shape[0] for c, cr in zip(cids, crops)]
    s = float(np.median(ratios))
    out = np.zeros((len(crops), SIZE, SIZE), np.uint8)
    for k, (c, cr) in enumerate(zip(cids, crops)):
        h, w = cr.shape
        nh, nw = max(1, round(h * s)), max(1, round(w * s))
        nw = min(nw, MAX_WIDTH)
        small = np.asarray(Image.fromarray((cr * 255).astype(np.uint8)).resize((nw, nh), Image.Resampling.BOX))
        bottom = stats["bottom"][c]
        y0 = int(round(bottom - nh + 1))
        x0 = (SIZE - nw) // 2
        ys, ye = max(0, y0), min(SIZE, y0 + nh)
        if ye > ys:
            out[k, ys:ye, x0:x0 + nw] = small[ys - y0:ye - y0]
    return out, cids


def to_png_b64(img: np.ndarray, invert: bool = True) -> str:
    """uint8/float [64,64] (1 — штрих) → base64 PNG, чёрный штрих на белом."""
    a = np.asarray(img, dtype=np.float32)
    if a.max() > 1.5:
        a = a / 255.0
    a = 1.0 - a if invert else a
    buf = io.BytesIO()
    Image.fromarray((np.clip(a, 0, 1) * 255).astype(np.uint8)).save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode()
