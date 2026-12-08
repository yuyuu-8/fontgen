"""Экспорт ресурсов статического веб-демо (GitHub Pages): ONNX-модели, тестовые шрифты, статистика предобработки.

Запуск:  python -m fontgen.export_web [--model checkpoints/vaegan/best.pt] [--out web/public/assets]
Энкодер всегда получает 5 слотов образцов и маску (реальное K = числу единиц в маске).
"""

from __future__ import annotations

import argparse
import json
import warnings
from pathlib import Path

import numpy as np
import torch
from PIL import Image

from fontgen.data.charsets import CHARSET, EVAL_REFS, ids
from fontgen.data.loaders import load_arrays
from fontgen.models.cvae import FontCVAE
from fontgen.preprocess import glyph_stats
from fontgen.utils import CKPT_ROOT, PROJECT_ROOT, load_checkpoint


class _Enc(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, refs, ref_ids, ref_mask):
        return self.m.encode(refs, ref_ids, ref_mask > 0.5)[0]


class _Dec(torch.nn.Module):
    def __init__(self, m):
        super().__init__()
        self.m = m

    def forward(self, z, char_ids):
        return torch.sigmoid(self.m.decoder(z, char_ids))


def export_models(ckpt: Path, out: Path) -> dict:
    import onnxruntime as ort

    ck = load_checkpoint(ckpt)
    cfg = ck["config"]
    m = FontCVAE(z_dim=cfg.get("z_dim", 128), inject_char=cfg.get("inject_char", False)).eval()
    m.load_state_dict(ck["state_dict"])
    warnings.filterwarnings("ignore")
    refs, rid = torch.rand(1, 5, 1, 64, 64), torch.tensor([ids(EVAL_REFS)])
    msk = torch.tensor([[1.0, 1, 1, 0, 0]])
    torch.onnx.export(_Enc(m), (refs, rid, msk), out / "encoder.onnx", input_names=["refs", "ref_ids", "ref_mask"],
                      output_names=["mu"], dynamo=True, external_data=False)
    n = torch.export.Dim("n", min=1, max=1024)
    torch.onnx.export(_Dec(m), (torch.randn(35, m.z_dim), torch.arange(26, 61)), out / "decoder.onnx",
                      input_names=["z", "char_ids"], output_names=["img"],
                      dynamic_shapes={"z": {0: n}, "char_ids": {0: n}}, dynamo=True, external_data=False)
    # проверка совпадения с PyTorch
    se, sd = ort.InferenceSession(str(out / "encoder.onnx")), ort.InferenceSession(str(out / "decoder.onnx"))
    worst = 0.0
    for mk in ([1, 1, 1, 1, 1], [1, 0, 0, 0, 0], [1, 1, 1, 0, 0]):
        r, mm = torch.rand(1, 5, 1, 64, 64), torch.tensor([mk], dtype=torch.float32)
        with torch.no_grad():
            mu = _Enc(m)(r, rid, mm)
            img = _Dec(m)(mu.repeat(61, 1), torch.arange(61)).numpy()
        o = se.run(None, {"refs": r.numpy(), "ref_ids": rid.numpy(), "ref_mask": mm.numpy()})[0]
        oi = sd.run(None, {"z": np.repeat(o, 61, 0), "char_ids": np.arange(61)})[0]
        worst = max(worst, float(np.abs(oi - img).max()))
    assert worst < 1e-3, f"ONNX расходится с PyTorch: {worst}"
    return {"checkpoint": str(ckpt.relative_to(PROJECT_ROOT)) if ckpt.is_relative_to(PROJECT_ROOT) else ckpt.name,
            "z_dim": m.z_dim, "max_abs_diff": worst, "epoch": ck.get("epoch")}


def export_fonts(out: Path) -> int:
    """Тестовые шрифты (без доп. начертаний, есть A H O R S): атлас 61 глифа в строку, PNG, белый фон."""
    images, mask, df = load_arrays()
    t = df[(df.split == "test") & ~df.is_extra.astype(bool)]
    t = t[mask[np.ix_(t.font_id, ids(EVAL_REFS))].all(1)].sort_values("family")
    (out / "fonts").mkdir(parents=True, exist_ok=True)
    meta = []
    for r in t.itertuples():
        strip = np.concatenate(list(255 - images[r.font_id]), axis=1)  # [64, 61*64], чёрный штрих на белом
        Image.fromarray(strip).save(out / "fonts" / f"{r.font_id}.png", optimize=True)
        meta.append({"id": int(r.font_id), "name": r.family, "category": r.category, "has_cyrillic": bool(r.has_cyrillic),
                     "mask": "".join("1" if x else "0" for x in mask[r.font_id])})
    (out / "fonts.json").write_text(json.dumps({"charset": CHARSET, "fonts": meta}, ensure_ascii=False), encoding="utf-8")
    return len(meta)


def export_blind(ckpt: Path, out: Path, n: int = 30, seed: int = 0) -> int:
    """Слепой тест: n пар «настоящая / сгенерированная» кириллическая буква тестовых шрифтов (образцы A H O R S).
    Половина пар — уникальные кириллические буквы, половина — остальные кириллические. Сторона — случайная."""
    import base64
    import io

    from fontgen.data.charsets import CYRILLIC_IDS, UNIQUE_CYR_IDS

    ck = load_checkpoint(ckpt)
    m = FontCVAE(z_dim=ck["config"].get("z_dim", 128), inject_char=ck["config"].get("inject_char", False)).eval()
    m.load_state_dict(ck["state_dict"])
    images, mask, df = load_arrays()
    t = df[(df.split == "test") & ~df.is_extra.astype(bool) & df.has_cyrillic]
    t = t[mask[np.ix_(t.font_id, ids(EVAL_REFS))].all(1)]
    rng = np.random.default_rng(seed)
    other = [c for c in CYRILLIC_IDS if c not in UNIQUE_CYR_IDS]
    pairs = []
    for k in range(n):
        pool = UNIQUE_CYR_IDS if k < n // 2 else other
        while True:
            f, c = int(rng.choice(t.font_id)), int(rng.choice(pool))
            if mask[f, c] and (f, c) not in {(p["f"], p["c"]) for p in pairs}:
                break
        pairs.append({"f": f, "c": c})

    def b64(a):
        buf = io.BytesIO()
        Image.fromarray(np.clip(a, 0, 255).astype(np.uint8)).save(buf, format="PNG")
        return base64.b64encode(buf.getvalue()).decode()

    rows = []
    with torch.no_grad():
        for p in pairs:
            r = torch.from_numpy(images[p["f"], ids(EVAL_REFS)].astype(np.float32) / 255)[None, :, None]
            g = m.complete_alphabet(r, torch.tensor([ids(EVAL_REFS)]), [p["c"]])[0, 0, 0].numpy()
            # без «технических» подсказок: контраст растянут так, что самый тёмный пиксель чёрный, как у настоящих;
            # фон ниже 0.04 обнулён у обеих букв пары. Различать остаётся форму и резкость.
            g = g / max(float(g.max()), 1e-6)
            real_ink = images[p["f"], p["c"]].astype(np.float32) / 255
            g[g < 0.04] = 0.0
            real_ink[real_ink < 0.04] = 0.0
            fake, real = b64(255 * (1 - g)), b64(255 * (1 - real_ink))
            fake_left = bool(rng.random() < 0.5)
            rows.append({"char": CHARSET[p["c"]], "unique": p["c"] in UNIQUE_CYR_IDS,
                         "left": fake if fake_left else real, "right": real if fake_left else fake,
                         "fake": "left" if fake_left else "right"})
    rng.shuffle(rows)
    import hashlib

    version = hashlib.sha256(ckpt.read_bytes()).hexdigest()[:8]  # новая модель → новый набор пар и ответов
    (out / "blind.json").write_text(json.dumps({"version": version, "pairs": rows}, ensure_ascii=False), encoding="utf-8")
    return len(rows)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--out", default=str(PROJECT_ROOT / "web" / "public" / "assets"))
    a = ap.parse_args()
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    ckpt = Path(a.model) if a.model else next(p for p in (CKPT_ROOT / "vaegan" / "best.pt", CKPT_ROOT / "cvae_base" / "best.pt")
                                               if p.exists())
    info = export_models(ckpt.resolve(), out)
    info["fonts"] = export_fonts(out)
    info["blind_pairs"] = export_blind(ckpt.resolve(), out)
    (out / "glyph_stats.json").write_text(json.dumps(glyph_stats()), encoding="utf-8")
    (out / "model.json").write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(info, ensure_ascii=False))


if __name__ == "__main__":
    main()
