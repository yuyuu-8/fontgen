"""Проверки собранного датасета: контракт, маска, разбиение без утечки."""

import numpy as np
import pandas as pd
import pytest

from fontgen.data.charsets import CHAR_ID, LATIN_IDS


def _load(root):
    d = np.load(root / "glyphs64.npz")
    return d["images"], d["mask"], pd.read_csv(root / "fonts.csv")


def test_contract_shapes(mini_root):
    images, mask, df = _load(mini_root)
    assert images.dtype == np.uint8 and images.shape[1:] == (61, 64, 64)
    assert mask.dtype == bool and mask.shape == images.shape[:2] == (len(df), 61)
    assert set(df.columns) >= {"font_id", "family", "file", "category", "has_cyrillic", "split"}
    assert (df.font_id.to_numpy() == np.arange(len(df))).all()


def test_mask_matches_images(mini_root):
    images, mask, _ = _load(mini_root)
    ink = images.reshape(*images.shape[:2], -1).max(-1) > 0
    assert not (ink & ~mask).any(), "есть изображение у отсутствующего символа"
    assert not (mask & ~ink).any(), "символ отмечен, но картинка пустая"


def test_latin_scale_rule(mini_root):
    """объединённая рамка латиницы начинается на строке 13 и имеет высоту ≈44 px."""
    images, mask, _ = _load(mini_root)
    for f in range(len(images)):
        lat = images[f, LATIN_IDS][mask[f, LATIN_IDS]]
        rows = np.flatnonzero(lat.max(axis=(0, 2)) > 0)
        assert abs(rows[0] - 13) <= 1 and 41 <= rows[-1] - rows[0] + 1 <= 46


def test_proportions_kept(mini_root):
    """«I» не растягивается до ширины «W»."""
    images, mask, _ = _load(mini_root)
    i, w = CHAR_ID["I"], CHAR_ID["W"]
    width = lambda im: np.ptp(np.flatnonzero(im.max(0) > 0)) + 1  # noqa: E731
    fonts = np.flatnonzero(mask[:, i] & mask[:, w])
    narrower = [width(images[f, i]) < width(images[f, w]) for f in fonts]
    # у отдельных декоративных шрифтов «I» с засечками шире «W», но не у большинства
    assert np.mean(narrower) >= 0.9


@pytest.mark.slow
def test_split_no_family_leak(full_root):
    _, _, df = _load(full_root)
    per_family = df.groupby("family").split.nunique()
    assert (per_family == 1).all(), "семейство в нескольких выборках"
    frac = df[~df.get("is_extra", False).astype(bool)].split.value_counts(normalize=True)
    assert abs(frac["train"] - 0.8) < 0.03
    assert (df[df.has_cyrillic].split == "test").sum() >= 30
