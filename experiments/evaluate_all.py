"""Единая оценка всех генеративных моделей на test (ТЗ, «Оценка качества»).

Запуск:  python experiments/evaluate_all.py [--models copy_twin nearest_font cvae_base vaegan ...] [--ks 1 3 5]
Пишет reports/metrics.csv (длинный формат), reports/metrics_glyphs.csv (по каждому глифу) и графики.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from fontgen.data.charsets import CYRILLIC, TWIN_CYR_IDS  # noqa: E402
from fontgen.data.loaders import load_arrays  # noqa: E402
from fontgen.metrics import GlyphJudge, evaluate_generation  # noqa: E402
from fontgen.models.baselines import CopyTwinBaseline, NearestFontBaseline  # noqa: E402
from fontgen.models.cvae import FontCVAE  # noqa: E402
from fontgen.utils import CKPT_ROOT, FIG_ROOT, PROJECT_ROOT, get_device, get_logger, load_checkpoint  # noqa: E402
from fontgen.viz import save_fig  # noqa: E402

REPORTS = PROJECT_ROOT / "reports"
NAMES_RU = {"copy_twin": "копия двойника", "nearest_font": "ближайший шрифт", "cvae_base": "условный VAE",
            "vaegan": "VAE-GAN", "rbm": "RBM", "stroke_lstm_base": "LSTM по штрихам",
            "stroke_lstm_style": "LSTM по штрихам + z", "cvae_inject": "условный VAE + символ",
            "cvae_base+sharp8": "VAE + бинаризация", "cvae_noextra": "VAE без доп. начертаний",
            "flow_refiner": "VAE + диффузия (flow matching)"}


def load_generator(name: str, device):
    if "+sharp" in name:  # например cvae_base+sharp8 — выход после плавной бинаризации
        from fontgen.postprocess import Sharpened

        base, k = name.split("+sharp")
        return Sharpened(load_generator(base, device), float(k))
    if name == "copy_twin":
        return CopyTwinBaseline()
    if name == "nearest_font":
        return NearestFontBaseline()
    if name.startswith("flow"):  # диффузионный доводчик поверх замороженного VAE
        from fontgen.train_flow import load_refiner

        return load_refiner(CKPT_ROOT / name / "best.pt", device)
    if name == "rbm":
        from fontgen.models.rbm import RBMGenerator

        return RBMGenerator.load(CKPT_ROOT / "rbm_all" / "best.pt")
    if name.startswith("stroke_lstm_"):  # stroke_lstm_base, stroke_lstm_style
        from fontgen.models.lstm_strokes import StrokeLSTMGenerator

        return StrokeLSTMGenerator.load(CKPT_ROOT / "stroke_lstm" / name.removeprefix("stroke_lstm_") / "best.pt")
    ck = load_checkpoint(CKPT_ROOT / name / "best.pt")
    m = FontCVAE(z_dim=ck["config"].get("z_dim", 128), inject_char=ck["config"].get("inject_char", False))
    m.load_state_dict(ck["state_dict"])
    return m.to(device).eval()


def plot_summary(df: pd.DataFrame) -> None:
    """Главный график: точность символов и SSIM на уникальной кириллице и на латинице, K = 5."""
    d = df[(df.K == 5)]
    panels = [("lat2cyr", "unique", "char_acc", "Уникальная кириллица: точность символов"),
              ("lat2cyr", "unique", "ssim", "Уникальная кириллица: SSIM"),
              ("lat2cyr", "twins", "char_acc", "Кириллица-двойники: точность символов"),
              ("latin", "all", "char_acc", "Латиница (21 буква): точность символов")]
    fig, axes = plt.subplots(1, len(panels), figsize=(4.4 * len(panels), 3.6))
    for ax, (sc, sub, met, title) in zip(axes, panels):
        x = d[(d.scenario == sc) & (d.subset == sub) & (d.metric == met)].sort_values("value")
        if x.empty:
            ax.set_visible(False)
            continue
        labels = [NAMES_RU.get(m, m) for m in x.model]
        err = np.array([x.value - x.ci_low, x.ci_high - x.value])
        ax.barh(labels, x.value, xerr=np.nan_to_num(err), color="#1d2bd8", alpha=0.8, capsize=3)
        for i, v in enumerate(x.value):
            ax.text(v, i, f" {v:.3f}", va="center", fontsize=9)
        ax.set_title(title, fontsize=10)
        ax.set_xlim(0, 1.15 if met != "fid" else None)
        ax.grid(axis="x", alpha=0.3)
    fig.suptitle("Сравнение моделей на test, 5 образцов A H O R S (95% бутстреп-интервалы по шрифтам)")
    fig.tight_layout()
    save_fig(fig, "eval_summary.png")


def plot_k(df: pd.DataFrame) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    for ax, (sc, sub, title) in zip(axes, [("latin", "all", "Латиница"), ("lat2cyr", "unique", "Уникальная кириллица")]):
        for m, g in df[(df.scenario == sc) & (df.subset == sub) & (df.metric == "char_acc")].groupby("model"):
            g = g.sort_values("K")
            ax.plot(g.K, g.value, marker="o", label=NAMES_RU.get(m, m))
        ax.set_title(f"{title}: точность символов от числа образцов K")
        ax.set_xlabel("K")
        ax.set_xticks([1, 3, 5])
        ax.grid(alpha=0.3)
    axes[0].legend(fontsize=8)
    fig.tight_layout()
    save_fig(fig, "eval_vs_k.png")


def per_letter(glyphs: pd.DataFrame, model: str) -> pd.DataFrame:
    g = glyphs[(glyphs.model == model) & (glyphs.scenario == "lat2cyr") & (glyphs.K == 5)]
    t = g.groupby("char").agg(char_acc=("correct", "mean"), ssim=("ssim", "mean"), l1=("l1", "mean"),
                              n=("correct", "size")).reindex(list(CYRILLIC))
    t["двойник"] = [c in {CYRILLIC[i - 26] for i in TWIN_CYR_IDS} for c in t.index]
    return t


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["copy_twin", "nearest_font", "cvae_base", "vaegan", "rbm",
                                                     "stroke_lstm_base", "stroke_lstm_style"])
    ap.add_argument("--ks", nargs="*", type=int, default=[1, 3, 5])
    ap.add_argument("--n-boot", type=int, default=1000)
    a = ap.parse_args()
    log = get_logger("evaluate_all", PROJECT_ROOT / "logs" / "runs" / f"evaluate_all_{time.strftime('%Y%m%d_%H%M%S')}.log")
    device = get_device()
    judge = GlyphJudge()
    log.info("судья символов: checkpoints/judge_char/best.pt; судьи стиля: %s", list(judge.style))
    old = pd.read_csv(REPORTS / "metrics.csv") if (REPORTS / "metrics.csv").exists() else pd.DataFrame()
    oldg = pd.read_csv(REPORTS / "metrics_glyphs.csv") if (REPORTS / "metrics_glyphs.csv").exists() else pd.DataFrame()
    res_all, gl_all, missing = [], [], []
    for name in a.models:
        try:
            gen = load_generator(name, device)
        except (FileNotFoundError, ImportError, AttributeError) as e:
            log.error("модель %s не загружена: %s", name, e)
            missing.append(name)
            continue
        t0 = time.time()
        res, gl = evaluate_generation(gen, judge, model_name=name, ks=a.ks, n_boot=a.n_boot, device=device,
                                      return_glyphs=True)
        log.info("%s: оценено за %.0f с", name, time.time() - t0)
        res_all.append(res)
        gl_all.append(gl)
    if not res_all:
        raise SystemExit(f"ни одна модель не загружена: {missing}")
    new = pd.concat(res_all, ignore_index=True)
    newg = pd.concat(gl_all, ignore_index=True)
    if not old.empty:
        new = pd.concat([old[~old.model.isin(new.model.unique())], new], ignore_index=True)
    if not oldg.empty:
        newg = pd.concat([oldg[~oldg.model.isin(newg.model.unique())], newg], ignore_index=True)
    REPORTS.mkdir(exist_ok=True)
    new.to_csv(REPORTS / "metrics.csv", index=False)
    newg.to_csv(REPORTS / "metrics_glyphs.csv", index=False)
    plot_summary(new)
    plot_k(new)
    # краткая сводная таблица
    pivot = new[new.K == 5].pivot_table(index="model", columns=["scenario", "subset", "metric"], values="value")
    log.info("сводка K=5:\n%s", pivot.round(3).to_string())
    # анализ ошибок по буквам для лучшей модели (по точности уникальной кириллицы)
    # лучшая обученная модель (не базовый метод) — по SSIM на уникальной кириллице: точность символов
    # обманывается средним глифом «копии двойника»
    u = new[(new.K == 5) & (new.scenario == "lat2cyr") & (new.subset == "unique") & (new.metric == "ssim")
            & ~new.model.isin(["copy_twin", "nearest_font"]) & ~new.model.str.contains("sharp")]
    if not u.empty:
        best = u.sort_values("value").model.iloc[-1]
        pl = per_letter(newg, best)
        pl.to_csv(REPORTS / f"per_letter_{best}.csv")
        log.info("по буквам (%s):\n%s", best, pl.round(3).to_string())
        g = newg[(newg.model == best) & (newg.scenario == "lat2cyr") & (newg.K == 5)]
        _, _, df = load_arrays()
        pf = g.groupby("font_id").agg(ssim=("ssim", "mean"), char_acc=("correct", "mean"))
        pf["family"] = df.set_index("font_id").loc[pf.index, "family"]
        pf = pf.sort_values("ssim")
        (REPORTS / f"fonts_best_worst_{best}.json").write_text(json.dumps(
            {"worst": pf.head(10).reset_index().to_dict("records"), "best": pf.tail(10).reset_index().to_dict("records")},
            ensure_ascii=False, indent=2), encoding="utf-8")
    torch.cuda.empty_cache() if torch.cuda.is_available() else None
    print(pivot.round(3).to_string())
    if missing:
        raise SystemExit(f"не оценены (нет чекпойнта): {missing}")


if __name__ == "__main__":
    main()
