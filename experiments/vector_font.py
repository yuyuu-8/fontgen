"""Векторизация и сборка шрифта .ttf (как в веб-демо): насколько файл шрифта повторяет растр модели.

Запуск:  python -m experiments.vector_font [--fonts 24] [--out reports/vector_font.json]
                                           [--fig reports/figures/vector_font.png]
Для тестовых шрифтов модель веб-демо рисует весь алфавит по образцам A H O R S (с плавной бинаризацией, как
на сайте). Векторизацию и сборку .ttf делает тот же TypeScript-код, что и в браузере (web/src/vectorize.ts,
web/src/ttf.ts; запускается через node). Затем файл открывается fontTools (проверка структуры и таблицы cmap),
каждая буква рисуется FreeType (Pillow) обратно в растр 64×64 и сравнивается с исходным по IoU штриха (порог 0.5).
Для сравнения то же для настоящих букв шрифтов — так видно, сколько теряет сама векторизация.
"""

from __future__ import annotations

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch
from PIL import Image, ImageDraw, ImageFont

from fontgen.data.charsets import CHARSET, EVAL_REFS, ids
from fontgen.data.loaders import load_arrays
from fontgen.models.cvae import FontCVAE
from fontgen.postprocess import sharpen
from fontgen.utils import CKPT_ROOT, PROJECT_ROOT, load_checkpoint

SS = 4  # суперсэмплинг при отрисовке FreeType


def iou(a: np.ndarray, b: np.ndarray) -> float:
    a, b = a >= 0.5, b >= 0.5
    u = (a | b).sum()
    return float((a & b).sum() / u) if u else 1.0


def render(ttf: Path, ch: str, x0: float, geo: dict) -> np.ndarray:
    """Буква из .ttf → покрытие [64, 64] в той же геометрии, что и исходный растр."""
    s = 700 / (geo["baseline"] - geo["capTop"])  # единиц шрифта на пиксель
    font = ImageFont.truetype(str(ttf), size=SS * 1000 / s)
    im = Image.new("L", (64 * SS, 64 * SS), 0)
    sb = round(0.08 * 700)  # левое поле буквы в ttf.ts
    ImageDraw.Draw(im).text((SS * (x0 - sb / s), SS * geo["baseline"]), ch, fill=255, font=font, anchor="ls")
    return np.asarray(im.resize((64, 64), Image.Resampling.BOX), dtype=np.float32) / 255


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--fonts", type=int, default=24)
    ap.add_argument("--model", default=str(CKPT_ROOT / "cvae_base" / "best.pt"))
    ap.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "vector_font.json"))
    ap.add_argument("--fig", default=str(PROJECT_ROOT / "reports" / "figures" / "vector_font.png"))
    a = ap.parse_args()

    from fontTools.ttLib import TTFont

    ck = load_checkpoint(Path(a.model))
    m = FontCVAE(z_dim=ck["config"].get("z_dim", 128), inject_char=ck["config"].get("inject_char", False)).eval()
    m.load_state_dict(ck["state_dict"])
    images, mask, df = load_arrays()
    t = df[(df.split == "test") & ~df.is_extra.astype(bool) & df.has_cyrillic]
    t = t[mask[np.ix_(t.font_id, ids(EVAL_REFS))].all(1)].sort_values("family")
    fonts = t.iloc[np.linspace(0, len(t) - 1, min(a.fonts, len(t))).round().astype(int)]
    stats = json.loads((PROJECT_ROOT / "web" / "public" / "assets" / "glyph_stats.json").read_text())
    h = CHARSET.index("H")
    geo = {"baseline": stats["bottom"][h] + 0.5, "capTop": stats["top"][h] + 0.5}  # как в web/src/engine.ts

    fx, src = {"geo": geo, "fonts": []}, []
    for r in fonts.itertuples():
        with torch.no_grad():
            refs = torch.from_numpy(images[r.font_id, ids(EVAL_REFS)].astype(np.float32) / 255)[None, :, None]
            gen = sharpen(m.complete_alphabet(refs, torch.tensor([ids(EVAL_REFS)]), list(range(len(CHARSET))))[0, :, 0].numpy())
        real = images[r.font_id].astype(np.float32) / 255
        for kind, arr in (("gen", gen), ("real", real)):
            chars = [c for k, c in enumerate(CHARSET) if kind == "gen" or mask[r.font_id, k]]
            g = {c: np.clip(np.round(255 * arr[CHARSET.index(c)]), 0, 255).astype(int).ravel().tolist() for c in chars}
            fx["fonts"].append({"name": f"Fontgen {r.family}", "glyphs": g})
            src.append((kind, r.family, {c: arr[CHARSET.index(c)] for c in chars}))

    with tempfile.TemporaryDirectory() as tmp:
        tmp = Path(tmp)
        (tmp / "fx.json").write_text(json.dumps(fx))
        out = subprocess.run(["node", str(PROJECT_ROOT / "web" / "tests" / "font.test.ts"), str(tmp / "fx.json"), str(tmp)],
                             capture_output=True, text=True, check=True)
        meta = json.loads(out.stdout)
        res = {"gen": [], "real": []}
        pts = {"gen": [], "real": []}
        for i, ((kind, fam, glyphs), info) in enumerate(zip(src, meta)):
            ttf = tmp / f"{i}.ttf"
            f = TTFont(str(ttf))  # падает, если структура файла неверна
            cmap = f.getBestCmap()
            assert all(ord(c) in cmap and ord(c.lower()) in cmap for c in glyphs), "не все буквы в cmap"
            for c, ink in glyphs.items():
                if info[c]["x0"] is None:
                    continue
                back = render(ttf, c, info[c]["x0"], geo)
                res[kind].append(iou(back, ink))
                pts[kind].append(info[c]["points"])
            if kind == "gen" and fam == fonts.iloc[len(fonts) // 2].family:
                example, ex_ttf, ex_glyphs = fam, ttf.read_bytes(), glyphs

        summary = {k: {"glyphs": len(v), "iou_mean": float(np.mean(v)), "iou_median": float(np.median(v)),
                       "iou_p05": float(np.percentile(v, 5)), "points_mean": float(np.mean(pts[k]))} for k, v in res.items()}
        summary.update(fonts=len(fonts), model=Path(a.model).parent.name, geometry=geo,
                       ttf_bytes_example=len(ex_ttf), example_font=example)
        Path(a.out).write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
        print(json.dumps(summary, ensure_ascii=False, indent=2))

        # рисунок: растр модели → контуры (точки на кривой и управляющие) → буквы, набранные готовым шрифтом
        (tmp / "ex.ttf").write_bytes(ex_ttf)
        plot(ex_glyphs, tmp / "ex.ttf", example, Path(a.fig))


def plot(glyphs: dict, ttf: Path, family: str, path: Path) -> None:
    import matplotlib.pyplot as plt
    from fontTools.pens.basePen import BasePen
    from fontTools.ttLib import TTFont
    from matplotlib.patches import PathPatch
    from matplotlib.path import Path as MPath

    class MplPen(BasePen):  # BasePen сам раскрывает неявные середины между точками вне кривой
        def __init__(self, gs):
            super().__init__(gs)
            self.verts, self.codes = [], []

        def _moveTo(self, p):
            self.verts.append(p); self.codes.append(MPath.MOVETO)

        def _lineTo(self, p):
            self.verts.append(p); self.codes.append(MPath.LINETO)

        def _qCurveToOne(self, p1, p2):
            self.verts += [p1, p2]; self.codes += [MPath.CURVE3, MPath.CURVE3]

        def _closePath(self):
            self.verts.append((0, 0)); self.codes.append(MPath.CLOSEPOLY)

    chars = "БЖДФЯ"
    f = TTFont(str(ttf))
    gs, cmap, glyf = f.getGlyphSet(), f.getBestCmap(), f["glyf"]
    fig, axes = plt.subplots(2, len(chars), figsize=(7.2, 3.6))
    for j, c in enumerate(chars):
        axes[0, j].imshow(1 - glyphs[c], cmap="gray", vmin=0, vmax=1)
        axes[0, j].set_title(c, fontsize=11)
        ax = axes[1, j]
        pen = MplPen(gs)
        gs[cmap[ord(c)]].draw(pen)
        ax.add_patch(PathPatch(MPath(pen.verts, pen.codes), facecolor="#dfe6fb", edgecolor="#2a5bd7", lw=1))
        coords, _, _ = glyf[cmap[ord(c)]].getCoordinates(glyf)
        flags = np.array(glyf[cmap[ord(c)]].flags) & 1
        xy = np.array(coords)
        ax.plot(*xy[flags == 0].T, "o", ms=2, color="#e07b00", label="управляющие точки")
        ax.plot(*xy[flags == 1].T, "s", ms=2.5, color="#111111", label="углы (на кривой)")
        ax.set_xlim(-50, 1000); ax.set_ylim(-320, 1000); ax.set_aspect("equal")
    for ax in axes.ravel():
        ax.set_xticks([]); ax.set_yticks([])
        for s in ax.spines.values():
            s.set_visible(False)
    axes[0, 0].set_ylabel("растр модели", fontsize=10)
    axes[1, 0].set_ylabel("контуры .ttf", fontsize=10)
    axes[1, -1].legend(loc="lower center", bbox_to_anchor=(-1.9, -0.32), ncol=2, fontsize=8, frameon=False)
    fig.suptitle(f"Векторизация: {family}", fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)


if __name__ == "__main__":
    main()
