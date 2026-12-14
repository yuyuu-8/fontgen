"""Смысловые направления в пространстве стилей условного VAE (редактирование стиля «ползунками»).

Жирность — средняя парная разница μ(жирное начертание) − μ(обычное) по семействам обучающей части, где есть
оба (и μ(обычное) − μ(светлое) для светлых начертаний): так разница не смешивается с другими признаками
семейства. Засечки, рукописность, моноширинность — разница средних μ категории и μ рубленых шрифтов
(только обычные начертания train). Сдвиг z + α·d при α = 1 переносит шрифт ровно на среднюю разницу.
"""

from __future__ import annotations

import re

import numpy as np
import pandas as pd

DIRECTIONS_RU = {"weight": "жирность", "serif": "засечки", "handwriting": "рукописность", "monospace": "моноширинность"}


def weight_of(file: str) -> int | None:
    """Насыщенность начертания по имени файла: 300 — светлое, 700 — жирное, 400 — обычное."""
    m = re.search(r"@wght=(\d+)", file)
    if m:
        return int(m.group(1))
    name = file.rsplit("/", 1)[-1].removesuffix(".ttf")
    for key, w in (("SemiBold", 600), ("ExtraBold", 800), ("Bold", 700), ("ExtraLight", 200), ("Light", 300),
                   ("Regular", 400)):
        if name.endswith(key):
            return w
    return None


def compute_directions(mu: np.ndarray, df: pd.DataFrame) -> tuple[dict[str, np.ndarray], dict]:
    """mu — μ для строк df (в том же порядке), df — строки train с колонками family, file, category, is_extra."""
    df = df.reset_index(drop=True)
    extra = df.is_extra.astype(bool)
    reg = {f: i for i, f in df[~extra].family.items()}  # обычное начертание семейства (не доп.)
    diffs = []
    for i, r in df[extra].iterrows():
        w = weight_of(r.file)
        if r.family in reg and w and w != 400:
            sign = 1.0 if w > 400 else -1.0
            diffs.append(sign * (mu[i] - mu[reg[r.family]]))
    base = ~extra
    cat_mean = {c: mu[(base & (df.category == c)).to_numpy()].mean(0) for c in df.category.unique()}
    dirs = {"weight": np.mean(diffs, 0),
            "serif": cat_mean["SERIF"] - cat_mean["SANS_SERIF"],
            "handwriting": cat_mean["HANDWRITING"] - cat_mean["SANS_SERIF"],
            "monospace": cat_mean["MONOSPACE"] - cat_mean["SANS_SERIF"]}
    info = {"weight_pairs": len(diffs), "category_fonts": {c: int((base & (df.category == c)).sum()) for c in cat_mean}}
    return dirs, info
