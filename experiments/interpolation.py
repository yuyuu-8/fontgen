"""Интерполяция в латентном пространстве (часть итогового отчёта).

Для пар тестовых шрифтов A и B: z_A, z_B = μ энкодера по A H O R S; 9 шагов lerp и slerp; сетка «шаг × буква»;
точность судьи вдоль пути; сравнение с поэлементным смешиванием изображений A и B.
Запуск:  python experiments/interpolation.py --model cvae_base
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402

from fontgen.data.charsets import CYRILLIC, UNIQUE_CYR, ids  # noqa: E402
from fontgen.data.loaders import load_arrays  # noqa: E402
from fontgen.metrics import GlyphJudge  # noqa: E402
from fontgen.utils import FIG_ROOT, seed_everything  # noqa: E402
from fontgen.viz import glyph_grid, save_fig  # noqa: E402

REFS = "AHORS"
STEPS = 9


def slerp(a, b, t):
    an, bn = a / a.norm(), b / b.norm()
    om = torch.arccos((an * bn).sum().clamp(-1, 1))
    if om.abs() < 1e-4:
        return (1 - t) * a + t * b
    return (torch.sin((1 - t) * om) * a + torch.sin(t * om) * b) / torch.sin(om)


@torch.no_grad()
def main():
    from experiments.cvae_figures import load_model

    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cvae_base")
    ap.add_argument("--pairs", type=int, default=20)
    a = ap.parse_args()
    seed_everything(0)
    model = load_model(a.model)
    judge = GlyphJudge(device="cpu")
    images, mask, df = load_arrays()
    test = df[(df.split == "test") & ~df.is_extra.astype(bool) & df.has_cyrillic]
    test = test[mask[np.ix_(test.font_id, ids(REFS))].all(1) & mask[np.ix_(test.font_id, ids(CYRILLIC))].all(1)]
    rng = np.random.default_rng(1)
    fonts = test.font_id.to_numpy()
    pairs = [tuple(rng.choice(fonts, 2, replace=False)) for _ in range(a.pairs)]
    ts = [float(t) for t in np.linspace(0, 1, STEPS)]
    word = "ЖЩФЫЮЯБД"
    acc = {"lerp": np.zeros(STEPS), "slerp": np.zeros(STEPS), "pixels": np.zeros(STEPS)}
    gray = {k: np.zeros(STEPS) for k in acc}  # доля «серых» пикселей среди штриха: двойные края при наложении

    def gray_frac(x):
        x = np.asarray(x)
        ink = (x > 0.15).sum()
        return float(((x > 0.15) & (x < 0.85)).sum() / max(ink, 1))
    uniq = ids(UNIQUE_CYR)

    def z_of(f):
        r = torch.from_numpy(images[f, ids(REFS)].astype(np.float32) / 255)[None, :, None]
        return model.encode(r, torch.tensor([ids(REFS)]))[0][0]

    for pi, (fa, fb) in enumerate(pairs):
        za, zb = z_of(fa), z_of(fb)
        for mode in ("lerp", "slerp"):
            z = torch.stack([slerp(za, zb, t) if mode == "slerp" else (1 - t) * za + t * zb for t in ts])
            out = model.decode_many(z, torch.tensor([uniq] * STEPS))[:, :, 0]
            for s in range(STEPS):
                acc[mode][s] += judge.char_accuracy(out[s][:, None], torch.tensor(uniq))
                gray[mode][s] += gray_frac(out[s].numpy())
            if pi < 3:
                w = model.decode_many(z, torch.tensor([ids(word)] * STEPS))[:, :, 0].numpy()
                glyph_grid(w, row_labels=[f"t = {t:.2f}" for t in ts], col_chars=word,
                           title=f"{mode}: «{df.family[fa]}» → «{df.family[fb]}»", name=f"interp_{mode}_pair{pi + 1}.png")
        pa = images[fa, uniq].astype(np.float32) / 255
        pb = images[fb, uniq].astype(np.float32) / 255
        for s, t in enumerate(ts):
            blend = torch.from_numpy((1 - t) * pa + t * pb)[:, None]
            acc["pixels"][s] += judge.char_accuracy(blend, torch.tensor(uniq))
            gray["pixels"][s] += gray_frac(blend.numpy())
        if pi < 3:
            pw_a, pw_b = images[fa, ids(word)] / 255, images[fb, ids(word)] / 255
            glyph_grid(np.stack([(1 - t) * pw_a + t * pw_b for t in ts]), row_labels=[f"t = {t:.2f}" for t in ts],
                       col_chars=word, title=f"Смешивание пикселей: «{df.family[fa]}» → «{df.family[fb]}»",
                       name=f"interp_pixels_pair{pi + 1}.png")
    for k in acc:
        acc[k] /= len(pairs)
        gray[k] /= len(pairs)
    fig, axes = plt.subplots(1, 2, figsize=(12, 4))
    for k, lab in (("lerp", "линейная интерполяция z"), ("slerp", "сферическая интерполяция z (slerp)"),
                   ("pixels", "смешивание пикселей A и B")):
        axes[0].plot(ts, acc[k], marker="o", label=lab)
        axes[1].plot(ts, gray[k], marker="o", label=lab)
    axes[0].set_ylabel("точность судьи (23 уникальные кириллические)")
    axes[0].set_title(f"Читаемость вдоль пути, {len(pairs)} пар test-шрифтов")
    axes[1].set_ylabel("доля серых пикселей в штрихе")
    axes[1].set_title("Чёткость: наложение картинок даёт серые двойные края")
    for ax in axes:
        ax.set_xlabel("t (доля шрифта B)")
        ax.grid(alpha=0.3)
        ax.legend(fontsize=8)
    save_fig(fig, f"interp_accuracy_{a.model}.png")
    out = {k: v.round(4).tolist() for k, v in acc.items()} | {f"gray_{k}": v.round(4).tolist() for k, v in gray.items()} | {"t": [round(t, 3) for t in ts], "pairs": len(pairs)}
    (FIG_ROOT.parent / f"interpolation_{a.model}.json").write_text(json.dumps(out, ensure_ascii=False, indent=2))
    print(json.dumps(out, ensure_ascii=False))


if __name__ == "__main__":
    main()
