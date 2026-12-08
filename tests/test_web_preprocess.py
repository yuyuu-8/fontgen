"""Предобработка в браузере (web/src/preprocess.ts) совпадает с Python-версией (fontgen/preprocess.py)."""

import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from fontgen.data.charsets import CHAR_ID
from fontgen.preprocess import decode_image, glyph_stats, preprocess_letters

sys.path.insert(0, str(Path(__file__).parent))
from test_preprocess import _as_upload  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.skipif(shutil.which("node") is None, reason="нет Node.js")
def test_ts_matches_python(mini_root, tmp_path):
    stats = glyph_stats(mini_root)
    d = np.load(mini_root / "glyphs64.npz")
    images, mask = d["images"], d["mask"]
    cases = []
    for f in range(0, len(images), 2):
        letters = [c for c in "AHOQRSЖЩ" if mask[f, CHAR_ID[c]]][:5]
        pil = [(c, _as_upload(images[f, CHAR_ID[c]], scale=2 + (i % 3), dark=(i % 2 == 1), noise=0.03, seed=i))
               for i, c in enumerate(letters)]
        out, cids = preprocess_letters(pil, stats)
        cases.append({"items": [{"charId": CHAR_ID[c], "h": im.height, "w": im.width,
                                 "data": (np.asarray(im, np.float32) / 255).round(6).ravel().tolist()} for c, im in pil],
                      "expected": [o.ravel().tolist() for o in out]})
    fx = tmp_path / "fx.json"
    fx.write_text(json.dumps({"stats": stats, "cases": cases}))
    r = subprocess.run(["node", str(ROOT / "web/tests/preprocess.test.ts"), str(fx)], capture_output=True, text=True,
                       timeout=120)
    assert r.returncode == 0, r.stderr
    res = json.loads(r.stdout.strip().splitlines()[-1])
    # различия допустимы только на уровне округлений ресайза
    assert res["mean"] < 0.005 and res["max"] < 0.03, res
    _ = decode_image
