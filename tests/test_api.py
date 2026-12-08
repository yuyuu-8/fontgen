"""API веб-демо на модели со случайными весами и мини-датасете."""

import base64
import io

import numpy as np
import pytest
from fastapi.testclient import TestClient
from PIL import Image

import server.app as srv
from fontgen.models.cvae import FontCVAE
from fontgen.utils import save_checkpoint


@pytest.fixture(scope="module")
def client(mini_root, tmp_path_factory):
    p = tmp_path_factory.mktemp("ck") / "m.pt"
    save_checkpoint(p, FontCVAE(), {"z_dim": 128, "inject_char": False})
    st = srv.State(p, mini_root)
    orig = srv.state
    srv.state = lambda: st
    yield TestClient(srv.app), st
    srv.state = orig


def _png_b64(arr):
    buf = io.BytesIO()
    Image.fromarray(arr).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode()


def test_fonts_and_generate(client):
    c, st = client
    fonts = c.get("/api/fonts").json()
    assert fonts and {"id", "name", "preview"} <= set(fonts[0])
    r = c.post("/api/generate/from-font", json={"font_id": fonts[0]["id"], "target": "all"}).json()
    assert len(r["glyphs"]) == 61 and set(r["real"]) == set(r["glyphs"])
    assert c.post("/api/generate/from-font", json={"font_id": 99999}).status_code == 404
    assert c.post("/api/generate/from-font", json={"font_id": fonts[0]["id"], "target": "greek"}).status_code == 422


def test_from_images(client):
    c, st = client
    a = np.full((120, 90), 255, np.uint8)
    a[20:100, 40:52] = 0  # «I»
    h = np.full((120, 100), 255, np.uint8)
    h[20:100, 15:25] = 0
    h[20:100, 75:85] = 0
    h[55:65, 15:85] = 0
    r = c.post("/api/generate/from-images", json={"images": [{"char": "I", "data": _png_b64(a)},
                                                            {"char": "H", "data": _png_b64(h)}]})
    assert r.status_code == 200 and len(r.json()["glyphs"]) == 35 and set(r.json()["preprocessed"]) == {"I", "H"}
    bad = c.post("/api/generate/from-images", json={"images": [{"char": "I", "data": _png_b64(np.full((9, 9), 255, np.uint8))}]})
    assert bad.status_code == 422


def test_interpolate_render_zip(client):
    c, st = client
    ids_ = [f["id"] for f in c.get("/api/fonts").json()][:2]
    r = c.post("/api/interpolate", json={"font_a": ids_[0], "font_b": ids_[-1], "steps": 4, "chars": "ЖЫ"}).json()
    assert len(r["grid"]) == 4 and set(r["grid"][0]) == {"Ж", "Ы"}
    g = c.post("/api/generate/from-font", json={"font_id": ids_[0], "target": "all"}).json()["glyphs"]
    img = c.post("/api/render-text", json={"glyphs": g, "text": "ШРЫФТ ДЛЯ БЕЛАРУСІ"}).json()
    assert img["height"] == 96 and img["width"] > 300
    z = c.post("/api/zip", json={"glyphs": {"Ж": g["Ж"]}})
    assert z.status_code == 200 and z.content[:2] == b"PK"


def test_bad_input_is_422(client):
    c, _ = client
    assert c.post("/api/render-text", json={"glyphs": {"А": "не base64!"}, "text": "А"}).status_code == 422
    assert c.post("/api/zip", json={"glyphs": {"АБ": "AAAA"}}).status_code == 422
    assert c.post("/api/zip", json={"glyphs": {"А": "не base64!"}}).status_code == 422
    fid = c.get("/api/fonts").json()[0]["id"]
    assert c.post("/api/generate/from-font", json={"font_id": fid, "refs": "ЖЩ"}).status_code == 422
    tall = _png_b64(np.full((128, 40), 255, np.uint8)).split(",", 1)[1]
    assert c.post("/api/render-text", json={"glyphs": {"А": tall}, "text": "А"}).status_code == 200
