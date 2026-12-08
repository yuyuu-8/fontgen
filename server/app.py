"""Веб-API генерации шрифтов (FastAPI). Модель загружается один раз при старте, на CPU, генерация под no_grad.

Запуск:  .venv/bin/uvicorn server.app:app --port 8000
Переменные окружения: FONTGEN_MODEL (путь к чекпойнту генератора), FONTGEN_CORS (адрес фронтенда).
"""

from __future__ import annotations

import base64
import io
import os
import zipfile
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from PIL import Image
from pydantic import BaseModel, Field

from fontgen.data.charsets import CHAR_ID, CHARSET, CYRILLIC, LATIN
from fontgen.data.loaders import DEFAULT_ROOT, load_arrays
from fontgen.models.cvae import FontCVAE
from fontgen.preprocess import decode_image, glyph_stats, preprocess_letters, to_png_b64
from fontgen.utils import CKPT_ROOT, load_checkpoint

TARGETS = {"latin": LATIN, "cyrillic": CYRILLIC, "all": LATIN + CYRILLIC}
DEFAULT_REFS = "AHORS"


def _default_model_path() -> Path:
    env = os.environ.get("FONTGEN_MODEL")
    if env:
        return Path(env)
    for p in (CKPT_ROOT / "vaegan" / "best.pt", CKPT_ROOT / "cvae_base" / "best.pt"):
        if p.exists():
            return p
    raise RuntimeError("нет чекпойнта генератора (checkpoints/vaegan или checkpoints/cvae_base)")


class State:
    def __init__(self, model_path: Path | None = None, root=DEFAULT_ROOT):
        self.model_path = model_path or _default_model_path()
        ck = load_checkpoint(self.model_path)
        cfg = ck["config"]
        self.model = FontCVAE(z_dim=cfg.get("z_dim", 128), inject_char=cfg.get("inject_char", False)).eval()
        self.model.load_state_dict(ck["state_dict"])
        self.images, self.mask, df = load_arrays(str(root))
        ok = df[(df.split == "test") & ~df.is_extra.astype(bool)]
        ref_ids = [CHAR_ID[c] for c in DEFAULT_REFS]
        self.fonts = ok[self.mask[np.ix_(ok.font_id.to_numpy(), ref_ids)].all(1)].sort_values("family")
        self.stats = glyph_stats(root, cache=Path(root) / "glyph_stats.json")

    def font(self, font_id: int):
        if font_id not in set(self.fonts.font_id):
            raise HTTPException(404, f"шрифт {font_id} не найден среди тестовых")
        return self.fonts.set_index("font_id").loc[font_id]

    @torch.no_grad()
    def z_for(self, imgs_u8: np.ndarray, cids: list[int]) -> torch.Tensor:
        refs = torch.from_numpy(imgs_u8.astype(np.float32) / 255.0)[None, :, None]
        mu, _ = self.model.encode(refs, torch.tensor([cids]))
        return mu

    @torch.no_grad()
    def decode(self, z: torch.Tensor, chars: str) -> np.ndarray:
        tid = torch.tensor([[CHAR_ID[c] for c in chars]]).expand(z.shape[0], -1)
        return self.model.decode_many(z, tid)[:, :, 0].numpy()  # [B, T, 64, 64]


@lru_cache(maxsize=1)
def state() -> State:
    return State()


app = FastAPI(title="fontgen", version="0.1.0")
app.add_middleware(CORSMiddleware, allow_origins=[os.environ.get("FONTGEN_CORS", "http://localhost:5173")],
                   allow_methods=["GET", "POST"], allow_headers=["*"])


# --- схемы -------------------------------------------------------------------------------------
class FromFont(BaseModel):
    font_id: int
    refs: str = Field(DEFAULT_REFS, description="буквы-образцы, 1–5 латинских")
    target: str = Field("cyrillic", pattern="^(latin|cyrillic|all)$")


class Upload(BaseModel):
    char: str = Field(..., min_length=1, max_length=1)
    data: str = Field(..., description="изображение в base64 (можно data URL)")


class FromImages(BaseModel):
    images: list[Upload] = Field(..., min_length=1, max_length=5)
    target: str = Field("cyrillic", pattern="^(latin|cyrillic|all)$")


class Interpolate(BaseModel):
    font_a: int
    font_b: int
    steps: int = Field(8, ge=2, le=12)
    chars: str = Field("ШРЫФТ", min_length=1, max_length=20)
    mode: str = Field("slerp", pattern="^(lerp|slerp)$")


class RenderText(BaseModel):
    glyphs: dict[str, str]
    text: str = Field(..., max_length=80)
    height: int = Field(96, ge=32, le=256)


class ZipReq(BaseModel):
    glyphs: dict[str, str]


# --- эндпоинты ---------------------------------------------------------------------------------
@app.get("/api/health")
def health():
    s = state()
    try:
        model = str(s.model_path.relative_to(CKPT_ROOT))
    except ValueError:
        model = s.model_path.name
    return {"ok": True, "model": model, "fonts": len(s.fonts)}


@app.get("/api/fonts")
def fonts():
    s = state()
    out = []
    for r in s.fonts.itertuples():
        prev = np.concatenate([s.images[r.font_id, CHAR_ID[c]] for c in "AB"], axis=1)
        out.append({"id": int(r.font_id), "name": r.family, "category": r.category,
                    "has_cyrillic": bool(r.has_cyrillic), "preview": to_png_b64(prev)})
    return out


def _glyph_dict(chars: str, imgs: np.ndarray) -> dict[str, str]:
    return {c: to_png_b64(im) for c, im in zip(chars, imgs)}


@app.post("/api/generate/from-font")
def generate_from_font(req: FromFont):
    s = state()
    s.font(req.font_id)
    refs = "".join(dict.fromkeys(req.refs.upper()))
    if not (1 <= len(refs) <= 5) or any(c not in LATIN for c in refs):
        raise HTTPException(422, "образцы: 1–5 латинских заглавных букв")
    if any(not s.mask[req.font_id, CHAR_ID[c]] for c in refs):
        raise HTTPException(422, "в шрифте нет одной из букв-образцов")
    cids = [CHAR_ID[c] for c in refs]
    z = s.z_for(s.images[req.font_id, cids], cids)
    chars = TARGETS[req.target]
    gen = s.decode(z, chars)[0]
    real = {c: (to_png_b64(s.images[req.font_id, CHAR_ID[c]]) if s.mask[req.font_id, CHAR_ID[c]] else None)
            for c in chars}
    return {"glyphs": _glyph_dict(chars, gen), "real": real, "refs": refs}


@app.post("/api/generate/from-images")
def generate_from_images(req: FromImages):
    s = state()
    try:
        items = [(u.char.upper(), decode_image(u.data)) for u in req.images]
        imgs, cids = preprocess_letters(items, s.stats)
    except (ValueError, OSError) as e:
        raise HTTPException(422, f"не удалось обработать изображение: {e}") from e
    z = s.z_for(imgs, cids)
    chars = TARGETS[req.target]
    gen = s.decode(z, chars)[0]
    return {"glyphs": _glyph_dict(chars, gen), "preprocessed": {CHARSET[c]: to_png_b64(im) for c, im in zip(cids, imgs)}}


def _slerp(a: torch.Tensor, b: torch.Tensor, t: float) -> torch.Tensor:
    an, bn = a / a.norm(), b / b.norm()
    omega = torch.arccos((an * bn).sum().clamp(-1, 1))
    if omega.abs() < 1e-4:
        return (1 - t) * a + t * b
    return (torch.sin((1 - t) * omega) * a + torch.sin(t * omega) * b) / torch.sin(omega)


@app.post("/api/interpolate")
@torch.no_grad()
def interpolate(req: Interpolate):
    s = state()
    chars = req.chars.upper()
    if any(c not in CHAR_ID for c in chars):
        raise HTTPException(422, "строка содержит символы вне набора")
    zs = []
    for fid in (req.font_a, req.font_b):
        s.font(fid)
        cids = [CHAR_ID[c] for c in DEFAULT_REFS]
        zs.append(s.z_for(s.images[fid, cids], cids)[0])
    ts = np.linspace(0, 1, req.steps)
    z = torch.stack([_slerp(zs[0], zs[1], t) if req.mode == "slerp" else (1 - t) * zs[0] + t * zs[1] for t in ts])
    gen = s.decode(z, chars)
    return {"steps": [float(t) for t in ts], "chars": chars,
            "grid": [_glyph_dict(chars, row) for row in gen]}


def _render_line(glyphs: dict[str, str], text: str, height: int) -> Image.Image:
    cells = []
    for ch in text.upper():
        if ch == " ":
            cells.append(np.zeros((64, 24), np.float32))
            continue
        if ch not in glyphs:
            raise HTTPException(422, f"нет глифа для «{ch}»")
        try:
            img = decode_image(glyphs[ch])
        except Exception as e:  # noqa: BLE001 — битый base64 или не изображение
            raise HTTPException(422, f"глиф «{ch}» не читается как изображение") from e
        if img.height != 64:
            img = img.resize((max(1, round(img.width * 64 / img.height)), 64), Image.Resampling.LANCZOS)
        a = 1.0 - np.asarray(img, np.float32) / 255.0  # 1 — штрих
        cols = np.nonzero(a.max(0) > 0.1)[0]
        a = a[:, max(0, cols.min() - 2):cols.max() + 3] if len(cols) else a[:, :16]
        cells.append(a)
    line = np.concatenate(cells or [np.zeros((64, 8), np.float32)], axis=1)
    img = Image.fromarray(((1 - line) * 255).astype(np.uint8))
    return img.resize((max(1, img.width * height // 64), height), Image.Resampling.LANCZOS)


@app.post("/api/render-text")
def render_text(req: RenderText):
    img = _render_line(req.glyphs, req.text, req.height)
    buf = io.BytesIO()
    img.save(buf, format="PNG")
    return {"png": base64.b64encode(buf.getvalue()).decode(), "width": img.width, "height": img.height}


@app.post("/api/zip")
def zip_glyphs(req: ZipReq):
    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", zipfile.ZIP_DEFLATED) as z:
        for ch, b64 in req.glyphs.items():
            if len(ch) != 1:
                raise HTTPException(422, "ключ словаря глифов — ровно один символ")
            try:
                data = base64.b64decode(b64.split(",", 1)[-1], validate=True)
            except ValueError as e:
                raise HTTPException(422, f"глиф «{ch}»: некорректный base64") from e
            z.writestr(f"U+{ord(ch):04X}_{ch}.png", data)
    return Response(buf.getvalue(), media_type="application/zip",
                    headers={"Content-Disposition": 'attachment; filename="glyphs.zip"'})
