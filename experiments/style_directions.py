"""Проверка смысловых направлений стиля (fontgen/style_directions.py) на тестовых шрифтах.

Запуск:  python -m experiments.style_directions [--out reports/style_directions.json] [--fig reports/figures/style_directions.png]
Направления считаются по train; проверка — на 150 тестовых шрифтах: к μ каждого прибавляется α·d, модель
рисует кириллицу Б Г Д Ж З Л Ф Я, и
- жирность: доля штриха (средняя яркость буквы) при α = −1, 0, 1;
- засечки, рукописность, моноширинность: доля шрифтов, которые замороженный классификатор гарнитур
  (по тем же восьми кириллическим буквам) относит к целевой категории, при α = 0, 0.5, 1, 1.5 — только среди
  шрифтов, которые не относятся к ней ни по разметке, ни по предсказанию при α = 0.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from experiments.style_map import load_model
from fontgen.data.charsets import CATEGORIES, CHARSET, EVAL_REFS, STYLE_LETTERS_CYR, ids
from fontgen.data.loaders import load_arrays
from fontgen.export_web import style_vectors
from fontgen.metrics import GlyphJudge
from fontgen.postprocess import sharpen
from fontgen.style_directions import DIRECTIONS_RU, compute_directions
from fontgen.utils import PROJECT_ROOT

TARGET = {"serif": "SERIF", "handwriting": "HANDWRITING", "monospace": "MONOSPACE"}


@torch.no_grad()
def draw(m, z: np.ndarray, chars: str) -> np.ndarray:
    cid = torch.tensor([CHARSET.index(c) for c in chars])
    zt = torch.from_numpy(z.astype(np.float32))
    return sharpen(m.decode_many(zt, cid.expand(len(z), -1))[:, :, 0]).numpy()


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cvae_base")
    ap.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "style_directions.json"))
    ap.add_argument("--fig", default=str(PROJECT_ROOT / "reports" / "figures" / "style_directions.png"))
    a = ap.parse_args()

    m = load_model(a.model)
    images, mask, df = load_arrays()
    ok = mask[np.ix_(df.font_id, ids(EVAL_REFS))].all(1)
    tr = df[ok & (df.split == "train")].reset_index(drop=True)
    te = df[ok & (df.split == "test") & ~df.is_extra.astype(bool)].sort_values("family").reset_index(drop=True)
    dirs, info = compute_directions(style_vectors(m, images, tr.font_id.to_numpy()), tr)
    mu = style_vectors(m, images, te.font_id.to_numpy())
    judge = GlyphJudge(style_ckpt=None)
    pred = lambda z: judge.predict_style(torch.from_numpy(draw(m, z, STYLE_LETTERS_CYR)), "cyr").numpy()

    res = {"model": a.model, "test_fonts": len(te), **info,
           "norms": {k: float(np.linalg.norm(v)) for k, v in dirs.items()}, "checks": {}}
    ink = {al: float(draw(m, mu + al * dirs["weight"], STYLE_LETTERS_CYR).mean()) for al in (-1.0, 0.0, 1.0)}
    res["checks"]["weight"] = {"ink_share_by_alpha": ink}
    p0 = pred(mu)
    for name, cat in TARGET.items():
        c = CATEGORIES.index(cat)
        sel = (te.category.to_numpy() != cat) & (p0 != c)
        res["checks"][name] = {"fonts": int(sel.sum()), "share_target_by_alpha": {
            str(al): float((pred(mu[sel] + al * dirs[name]) == c).mean()) for al in (0.0, 0.5, 1.0, 1.5)}}
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    plot(m, mu[te.family.to_numpy() == "Nunito Sans"][0], dirs, Path(a.fig))


def plot(m, z0: np.ndarray, dirs: dict, path: Path, word: str = "ШРИФТ") -> None:
    import matplotlib.pyplot as plt

    alphas = (-1.0, -0.5, 0.0, 0.5, 1.0, 1.5)
    fig, axes = plt.subplots(len(dirs), len(alphas), figsize=(10, 1.15 * len(dirs) + 0.6))
    for i, (name, d) in enumerate(dirs.items()):
        for j, al in enumerate(alphas):
            img = np.concatenate(list(draw(m, (z0 + al * d)[None], word)[0]), 1)
            ax = axes[i, j]
            ax.imshow(1 - img, cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            for s in ax.spines.values():
                s.set_visible(al == 0)
            if i == 0:
                ax.set_title(f"α = {al:+.1f}".replace(".", ",").replace("+0,0", "0"), fontsize=10)
            if j == 0:
                ax.set_ylabel(DIRECTIONS_RU[name], fontsize=10, rotation=0, ha="right", va="center")
    fig.suptitle("Редактирование стиля: z + α·d (в рамке — исходный шрифт)", fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
