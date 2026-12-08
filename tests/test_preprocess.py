"""Предобработка загрузок повторяет конвейер датасета (главный риск веб-демо по ТЗ)."""

import io

import numpy as np
import pytest
from PIL import Image

from fontgen.data.charsets import CHAR_ID
from fontgen.preprocess import binarize, decode_image, glyph_stats, preprocess_letters, to_png_b64


def _as_upload(glyph_u8, scale=3, pad=(20, 35), dark=False, noise=0.0, seed=0):
    """Глиф датасета → «фото»: увеличение, поля, чёрный по белому (или наоборот), шум."""
    rng = np.random.default_rng(seed)
    big = np.asarray(Image.fromarray(glyph_u8).resize((64 * scale, 64 * scale), Image.Resampling.BICUBIC),
                     np.float32) / 255
    ys, xs = np.nonzero(big > 0.5)
    big = big[ys.min():ys.max() + 1, xs.min():xs.max() + 1]
    canvas = np.zeros((big.shape[0] + 2 * pad[0], big.shape[1] + 2 * pad[1]), np.float32)
    canvas[pad[0]:pad[0] + big.shape[0], pad[1]:pad[1] + big.shape[1]] = big
    img = canvas if dark else 1 - canvas
    img = np.clip(img + noise * rng.normal(size=img.shape), 0, 1)
    return Image.fromarray((img * 255).astype(np.uint8))


@pytest.fixture(scope="module")
def stats(mini_root):
    return glyph_stats(mini_root)


def test_binarize_light_and_dark():
    a = np.full((50, 50), 255, np.uint8)
    a[10:40, 20:30] = 0
    for img in (Image.fromarray(a), Image.fromarray(255 - a)):
        ink = binarize(img)
        assert ink[25, 25] > 0.95 and ink[2, 2] == 0


def test_roundtrip_matches_dataset(mini_root, stats):
    """Загрузки, сделанные из глифов датасета, после предобработки близки к исходным глифам."""
    d = np.load(mini_root / "glyphs64.npz")
    images, mask = d["images"], d["mask"]
    errs = []
    for f in range(len(images)):
        letters = [c for c in "AHORS" if mask[f, CHAR_ID[c]]]
        items = [(c, _as_upload(images[f, CHAR_ID[c]], dark=(i % 2 == 1), noise=0.03, seed=i))
                 for i, c in enumerate(letters)]
        out, cids = preprocess_letters(items, stats)
        ref = images[f, cids].astype(np.float32) / 255
        errs.append(np.abs(out.astype(np.float32) / 255 - ref).mean())
    # масштаб и положение оцениваются по медианам train, поэтому точного совпадения нет — но близко
    assert np.median(errs) < 0.06, np.round(errs, 3)


def test_descender_sits_lower(stats):
    assert stats["bottom"][CHAR_ID["Q"]] > stats["bottom"][CHAR_ID["O"]]
    assert stats["bottom"][CHAR_ID["Щ"]] > stats["bottom"][CHAR_ID["Ш"]]


def test_decode_and_errors(stats):
    buf = io.BytesIO()
    Image.new("RGB", (20, 20), "white").save(buf, format="PNG")
    import base64

    blank = "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()
    with pytest.raises(ValueError):
        preprocess_letters([("A", decode_image(blank))], stats)
    with pytest.raises(ValueError):
        preprocess_letters([("a", Image.new("L", (5, 5)))], stats)
    assert len(to_png_b64(np.zeros((64, 64)))) > 10
