"""Лучшие и худшие тестовые шрифты для модели при K = 5 (образцы A H O R S): латинские образцы, настоящая
и сгенерированная кириллица.

Запуск:  python -m experiments.best_worst_fonts [--model cvae_base+sharp8] [--n 5]
Мера — как в отчёте (§4.6, evaluate_all → fonts_best_worst_<модель>.json): средний SSIM по всем 35
кириллическим буквам шрифта, по reports/metrics_glyphs.csv. Сначала проверяется, что для vaegan так
получается список из отчёта. Пишет reports/best_worst_fonts.json и reports/figures/best_worst_fonts.png.
"""

from __future__ import annotations

import argparse
import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from experiments.evaluate_all import REPORTS, load_generator
from fontgen.data.charsets import EVAL_REFS, ids
from fontgen.data.loaders import load_arrays
from fontgen.utils import get_device
from fontgen.viz import save_fig

SHOW = "БЖДФЯЫ"
TITLES = {"cvae_base+sharp8": "VAE + плавная бинаризация", "cvae_base": "Условный VAE", "vaegan": "VAE-GAN"}


def per_font(model: str, families: pd.Series) -> pd.DataFrame:
    g = pd.read_csv(REPORTS / "metrics_glyphs.csv")
    g = g[(g.model == model) & (g.scenario == "lat2cyr") & (g.K == 5)]
    pf = g.groupby("font_id").agg(ssim=("ssim", "mean"), char_acc=("correct", "mean"))
    pf["family"] = families.loc[pf.index]
    return pf.sort_values("ssim", ascending=False)


def check_report_list(families: pd.Series) -> bool:
    """Список отчёта (посчитан для VAE-GAN) воспроизводится той же мерой."""
    path = REPORTS / "fonts_best_worst_vaegan.json"
    if not path.exists():
        return False
    rep = json.loads(path.read_text(encoding="utf-8"))
    pf = per_font("vaegan", families)
    ours = [(r.family, round(r.ssim, 6)) for r in pf.itertuples()]
    theirs = [(r["family"], round(r["ssim"], 6)) for r in rep["best"][::-1]] + \
             [(r["family"], round(r["ssim"], 6)) for r in rep["worst"][::-1]]
    return ours[:10] == theirs[:10] and ours[-10:] == theirs[10:]


def strip(imgs: np.ndarray, have: np.ndarray, pad: int = 4) -> np.ndarray:
    """[N, 64, 64] в 0..1 (штрих = 1) → полоса чёрных букв на белом; отсутствующие — светло-серые."""
    cells = [1.0 - im if ok else np.full_like(im, 0.92) for im, ok in zip(imgs, have)]
    gap = np.ones((64, pad), np.float32)
    return np.concatenate([c for cell in cells for c in (cell, gap)][:-1], axis=1)


def fmt(v: float) -> str:
    return f"{v:.3f}".replace(".", ",")


def plot(rows: list[tuple[str, pd.Series]], images, mask, gen, device, model: str, path_name: str) -> None:
    ref_ids, show_ids = ids(EVAL_REFS), ids(SHOW)
    n = len(rows) // 2
    fig = plt.figure(figsize=(15, 1.0 * len(rows) + 1.6), dpi=150)
    gs = fig.add_gridspec(len(rows) + 2, 3, width_ratios=[5, 6, 6], height_ratios=[0.45] + [1] * n + [0.45] + [1] * n,
                          wspace=0.06, hspace=0.12, left=0.2, right=0.99, top=0.95, bottom=0.01)
    heads = ["Образцы: латиница", "Настоящая кириллица", "Сгенерировано моделью"]
    for gi, label in ((0, f"{n} лучших"), (n + 1, f"{n} худших")):
        ax = fig.add_subplot(gs[gi, :])
        ax.axis("off")
        ax.text(-0.25, 0.1, label, transform=ax.transAxes, fontsize=16, weight="bold", va="bottom")
        if gi == 0:
            for j, h in enumerate(heads):
                fig.add_subplot(gs[gi, j]).axis("off")
                fig.axes[-1].text(0.5, 0.1, h, ha="center", va="bottom", fontsize=14,
                                  transform=fig.axes[-1].transAxes)
    for i, (group, r) in enumerate(rows):
        gi = i + 1 if i < n else i + 2
        f = int(r.name)
        refs = torch.from_numpy(images[f, ref_ids].astype(np.float32) / 255)[None, :, None]
        with torch.no_grad():
            fake = gen.generate(refs.to(device), torch.tensor([ref_ids]).to(device),
                                torch.tensor([show_ids]).to(device))[0, :, 0].float().cpu().numpy()
        panels = [strip(images[f, ref_ids] / 255, np.ones(5, bool)),
                  strip(images[f, show_ids] / 255, mask[f, show_ids]),
                  strip(fake, np.ones(len(SHOW), bool))]
        for j, p in enumerate(panels):
            ax = fig.add_subplot(gs[gi, j])
            ax.imshow(p, cmap="gray", vmin=0, vmax=1, interpolation="lanczos")
            ax.set_xticks([]), ax.set_yticks([])
            ax.spines[:].set_color("#bbbbbb")
            if j == 0:
                ax.text(-0.04, 0.5, f"{r.family}\nSSIM {fmt(r.ssim)}", transform=ax.transAxes, ha="right",
                        va="center", fontsize=13, linespacing=1.3)
    fig.suptitle(f"{TITLES.get(model, model)}: тестовые шрифты по среднему SSIM кириллицы "
                 f"(35 букв, K = 5, образцы {' '.join(EVAL_REFS)})", fontsize=16, y=0.995)
    save_fig(fig, path_name)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cvae_base+sharp8")
    ap.add_argument("--n", type=int, default=5)
    a = ap.parse_args()
    images, mask, df = load_arrays()
    families = df.set_index("font_id").family
    ok = check_report_list(families)
    pf = per_font(a.model, families)
    best, worst = pf.head(a.n), pf.tail(a.n)
    device = get_device()
    gen = load_generator(a.model, device)
    plot([("best", r) for _, r in best.iterrows()] + [("worst", r) for _, r in worst.iterrows()],
         images, mask, gen, device, a.model, "best_worst_fonts.png")

    def rec(x: pd.DataFrame) -> list[dict]:
        return [dict(font_id=int(f), family=r.family, ssim=round(float(r.ssim), 4), char_acc=round(float(r.char_acc), 4))
                for f, r in x.iterrows()]

    res = {"model": a.model, "metric": "средний SSIM по 35 кириллическим буквам шрифта, K = 5, образцы AHORS (test)",
           "report_list_vaegan_reproduced": ok, "n_fonts": len(pf), "best": rec(best), "worst": rec(worst[::-1]),
           "all": rec(pf)}
    (REPORTS / "best_worst_fonts.json").write_text(json.dumps(res, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print("список отчёта (vaegan) воспроизведён:", ok)
    for name, x in (("лучшие", best), ("худшие", worst[::-1])):
        print(name, "; ".join(f"{r.family} {r.ssim:.3f}" for _, r in x.iterrows()))


if __name__ == "__main__":
    main()
