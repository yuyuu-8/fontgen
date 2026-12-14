"""Файл шрифта из веб-демо (web/src/vectorize.ts + web/src/ttf.ts): корректный TrueType, буквы повторяют растр."""

import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pytest
from PIL import Image, ImageDraw, ImageFont

from fontgen.data.charsets import CHAR_ID

ROOT = Path(__file__).resolve().parents[1]
GEO = {"baseline": 48.5, "capTop": 14.5}


def _render(ttf: Path, ch: str, x0: float, ss: int = 4) -> np.ndarray:
    s = 700 / (GEO["baseline"] - GEO["capTop"])
    font = ImageFont.truetype(str(ttf), size=ss * 1000 / s)
    im = Image.new("L", (64 * ss, 64 * ss), 0)
    ImageDraw.Draw(im).text((ss * (x0 - 56 / s), ss * GEO["baseline"]), ch, fill=255, font=font, anchor="ls")
    return np.asarray(im.resize((64, 64), Image.Resampling.BOX), dtype=np.float32) / 255


@pytest.mark.skipif(shutil.which("node") is None, reason="нет Node.js")
def test_ttf_roundtrip(mini_root, tmp_path):
    from fontTools.ttLib import TTFont

    d = np.load(mini_root / "glyphs64.npz")
    images, mask = d["images"], d["mask"]
    f = int(np.argmax(mask.sum(1)))
    chars = [c for c in "HOБЖЩЯAR" if mask[f, CHAR_ID[c]]]
    fx = tmp_path / "fx.json"
    fx.write_text(json.dumps({"geo": GEO, "fonts": [{"name": "Fontgen Test",
                                                     "glyphs": {c: images[f, CHAR_ID[c]].astype(int).ravel().tolist() for c in chars}}]}))
    r = subprocess.run(["node", str(ROOT / "web/tests/font.test.ts"), str(fx), str(tmp_path)], capture_output=True,
                       text=True, timeout=120)
    assert r.returncode == 0, r.stderr
    info = json.loads(r.stdout)[0]
    ttf = tmp_path / "0.ttf"
    font = TTFont(str(ttf))
    cmap = font.getBestCmap()
    assert all(ord(c) in cmap and cmap[ord(c)] == cmap[ord(c.lower())] for c in chars)  # строчные → те же глифы
    assert font["maxp"].numGlyphs == len(chars) + 2  # .notdef и пробел
    ious = []
    for c in chars:
        a, b = _render(ttf, c, info[c]["x0"]) >= 0.5, images[f, CHAR_ID[c]] >= 128
        ious.append((a & b).sum() / (a | b).sum())
    assert min(ious) > 0.8 and np.mean(ious) > 0.9, dict(zip(chars, ious))
