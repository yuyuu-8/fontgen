"""Визуализация: сетки глифов, сравнение «образцы → генерация → оригинал», кривые обучения."""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from fontgen.data.charsets import CHARSET  # noqa: E402
from fontgen.utils import FIG_ROOT  # noqa: E402

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 10, "figure.dpi": 110})


def _to_np(x) -> np.ndarray:
    if hasattr(x, "detach"):
        x = x.detach().cpu().numpy()
    x = np.asarray(x, dtype=np.float32)
    if x.max() > 1.5:
        x = x / 255.0
    return x.squeeze()


def tile(images, nrow: int, ncol: int, pad: int = 2, mask=None) -> np.ndarray:
    """images [N, H, W] (0..1 или 0..255) → один массив-мозаика. Ячейки с mask=False — серые."""
    imgs = _to_np(images).reshape(-1, *np.shape(_to_np(images))[-2:])
    h, w = imgs.shape[-2:]
    out = np.full((nrow * (h + pad) + pad, ncol * (w + pad) + pad), 0.25, dtype=np.float32)
    for k in range(min(len(imgs), nrow * ncol)):
        r, c = divmod(k, ncol)
        cell = 1.0 - imgs[k]  # штрих чёрный на белом
        if mask is not None and not np.asarray(mask).reshape(-1)[k]:
            cell = np.full_like(cell, 0.85)
        out[pad + r * (h + pad): pad + r * (h + pad) + h, pad + c * (w + pad): pad + c * (w + pad) + w] = cell
    return out


def save_fig(fig, name: str) -> Path:
    FIG_ROOT.mkdir(parents=True, exist_ok=True)
    path = FIG_ROOT / name
    fig.savefig(path, bbox_inches="tight")
    plt.close(fig)
    return path


def glyph_grid(images, mask=None, row_labels=None, col_chars: str | None = None, title: str = "",
               name: str | None = None, cell_inch: float = 0.32):
    """images [F, C, 64, 64] → сетка шрифты × символы."""
    imgs = _to_np(images)
    if imgs.ndim == 3:
        imgs = imgs[None]
    nf, nc = imgs.shape[:2]
    fig, ax = plt.subplots(figsize=(max(4, nc * cell_inch + 1.5), max(1.5, nf * cell_inch + 0.6)))
    ax.imshow(tile(imgs.reshape(-1, *imgs.shape[-2:]), nf, nc, mask=mask), cmap="gray", vmin=0, vmax=1)
    ax.set_xticks([]), ax.set_yticks([])
    h = imgs.shape[-1] + 2
    if col_chars:
        ax.set_xticks([2 + h * i + h / 2 - 1 for i in range(nc)], list(col_chars), fontsize=8)
        ax.xaxis.tick_top()
    if row_labels is not None:
        ax.set_yticks([2 + h * i + h / 2 - 1 for i in range(nf)], [str(s)[:22] for s in row_labels], fontsize=7)
    if title:
        ax.set_title(title, fontsize=11, pad=14 if col_chars else 4)
    for s in ax.spines.values():
        s.set_visible(False)
    if name:
        return save_fig(fig, name)
    return fig


def compare_rows(refs, gen, real, ref_chars: str, tgt_chars: str, title: str = "", name: str | None = None,
                 real_mask=None):
    """Одна строка на шрифт: образцы | сгенерированные | настоящие."""
    refs, gen, real = _to_np(refs), _to_np(gen), _to_np(real)
    if refs.ndim == 3:
        refs, gen, real = refs[None], gen[None], real[None]
    nf, k, t = refs.shape[0], refs.shape[1], gen.shape[1]
    blank = np.zeros((nf, 1, *refs.shape[-2:]), dtype=np.float32)
    rows = []
    for f in range(nf):
        rows.append(np.concatenate([refs[f], blank[f], gen[f], blank[f], real[f]]))
    grid = np.stack(rows)
    cols = ref_chars + " " + tgt_chars + " " + tgt_chars
    m = None
    if real_mask is not None:
        rm = np.asarray(real_mask).reshape(nf, t)
        m = np.concatenate([np.ones((nf, k + 1 + t + 1), bool), rm], axis=1)
    return glyph_grid(grid, mask=m, col_chars=cols, title=title, name=name)


def training_curves(csv_path, cols: list[str], title: str = "", name: str | None = None, x: str = "epoch"):
    df = pd.read_csv(csv_path)
    fig, axes = plt.subplots(1, len(cols), figsize=(4.2 * len(cols), 3.2))
    axes = np.atleast_1d(axes)
    for ax, col in zip(axes, cols):
        for c in [c for c in df.columns if c == col or c.startswith(col + "_")]:
            ax.plot(df[x], df[c], label=c)
        ax.set_title(col), ax.set_xlabel(x), ax.grid(alpha=0.3), ax.legend(fontsize=8)
    if title:
        fig.suptitle(title)
    fig.tight_layout()
    if name:
        return save_fig(fig, name)
    return fig


ALL_CHARS = CHARSET
