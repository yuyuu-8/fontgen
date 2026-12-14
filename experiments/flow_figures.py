"""Диффузионный доводчик (flow matching): рисунки и мера размытости.

Запуск:  python -m experiments.flow_figures [--model flow_refiner] [--steps 8]
- reports/figures/flow_compare.png — VAE, VAE + плавная бинаризация, VAE + диффузия и оригинал для тестовых шрифтов;
- reports/figures/flow_trajectory.png — путь от шума к букве по шагам метода Эйлера;
- reports/flow_sharpness.json — доля серых пикселей в штрихе (0.15 < x < 0.85 среди x > 0.15, как в
  experiments/interpolation.py) для уникальной кириллицы 31 тестового шрифта при K = 5: у настоящих букв и
  у каждой модели; плюс зависимость от числа шагов.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fontgen.data.charsets import CHARSET, EVAL_REFS, UNIQUE_CYR, ids
from fontgen.data.loaders import load_arrays
from fontgen.postprocess import sharpen
from fontgen.train_flow import load_refiner
from fontgen.utils import CKPT_ROOT, PROJECT_ROOT


def gray_frac(x: np.ndarray) -> float:
    ink = (x > 0.15).sum()
    return float(((x > 0.15) & (x < 0.85)).sum() / max(ink, 1))


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="flow_refiner")
    ap.add_argument("--steps", type=int, default=8)
    ap.add_argument("--figdir", default=str(PROJECT_ROOT / "reports" / "figures"))
    a = ap.parse_args()
    fr = load_refiner(CKPT_ROOT / a.model / "best.pt")
    images, mask, df = load_arrays()
    t = df[(df.split == "test") & ~df.is_extra.astype(bool) & df.has_cyrillic]
    t = t[mask[np.ix_(t.font_id, ids(EVAL_REFS))].all(1)].sort_values("family")
    rid = torch.tensor([ids(EVAL_REFS)])
    uniq = ids(UNIQUE_CYR)

    def run(f, chars, steps):
        refs = torch.from_numpy(images[f, ids(EVAL_REFS)].astype(np.float32) / 255)[None, :, None]
        mu, draft = fr.condition(refs, rid, torch.tensor([chars]))
        g = torch.Generator().manual_seed(0)
        out, traj = fr.sample(draft[0], mu.expand(len(chars), -1), torch.tensor(chars), steps=steps, generator=g,
                              trajectory=True)
        return draft[0, :, 0].numpy(), out[:, 0].numpy(), [x[:, 0].numpy() for x in traj]

    res = {"model": a.model, "steps": a.steps, "fonts": len(t), "gray_frac": {}, "gray_frac_by_steps": {}}
    acc = {"real": [], "vae": [], "vae_sharp8": [], "flow": []}
    for f in t.font_id:
        ok = [c for c in uniq if mask[f, c]]
        d, o, _ = run(f, ok, a.steps)
        for j, c in enumerate(ok):
            acc["real"].append(gray_frac(images[f, c] / 255))
            acc["vae"].append(gray_frac(d[j]))
            acc["vae_sharp8"].append(gray_frac(sharpen(d[j])))
            acc["flow"].append(gray_frac(o[j]))
    res["gray_frac"] = {k: float(np.mean(v)) for k, v in acc.items()}
    sub = t.font_id.to_numpy()[::3]
    for s in (1, 2, 4, 8, 16):
        res["gray_frac_by_steps"][str(s)] = float(np.mean([gray_frac(x) for f in sub
                                                           for x in run(f, [c for c in uniq if mask[f, c]], s)[1]]))
    out = PROJECT_ROOT / "reports" / "flow_sharpness.json"
    out.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))
    figs = Path(a.figdir)
    plot_compare(run, images, t, figs / "flow_compare.png", a.steps)
    plot_traj(run, t, figs / "flow_trajectory.png", a.steps)


def plot_compare(run, images, t, path: Path, steps: int, chars: str = "БДЖФЯЫ",
                 fonts=("Nunito Sans", "Noto Serif", "Alumni Sans Collegiate One", "Fira Mono")) -> None:
    import matplotlib.pyplot as plt

    cid = [CHARSET.index(c) for c in chars]
    fams = [f for f in fonts if (t.family == f).any()]
    labels = ("VAE", "VAE + бинаризация", "VAE + диффузия", "оригинал")
    fig, axes = plt.subplots(len(fams), 4, figsize=(11, 0.62 * len(fams) + 0.5))
    for i, fam in enumerate(fams):
        f = int(t[t.family == fam].font_id.iloc[0])
        d, o, _ = run(f, cid, steps)
        rows = (d, sharpen(d), o, images[f, cid] / 255)
        for j, r in enumerate(rows):
            ax = axes[i, j]
            ax.imshow(1 - np.concatenate(list(r), 1), cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(labels[j], fontsize=11)
            if j == 0:
                ax.set_ylabel(fam, fontsize=9, rotation=0, ha="right", va="center")
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


def plot_traj(run, t, path: Path, steps: int, chars: str = "ЖФЯ", font: str = "Noto Serif") -> None:
    import matplotlib.pyplot as plt

    f = int(t[t.family == font].font_id.iloc[0]) if (t.family == font).any() else int(t.font_id.iloc[0])
    d, _, traj = run(f, [CHARSET.index(c) for c in chars], steps)
    cols = [("черновик VAE", d)] + [(f"шаг {s}" if s else "шум", traj[s]) for s in range(0, steps + 1, max(1, steps // 4))]
    fig, axes = plt.subplots(len(chars), len(cols), figsize=(1.45 * len(cols), 1.5 * len(chars) + 0.4))
    for j, (lab, x) in enumerate(cols):
        for i in range(len(chars)):
            ax = axes[i, j]
            ax.imshow(1 - x[i], cmap="gray", vmin=0, vmax=1)
            ax.set_xticks([]); ax.set_yticks([])
            if i == 0:
                ax.set_title(lab, fontsize=10)
    fig.suptitle(f"От шума к букве: {steps} шагов метода Эйлера ({font})", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
