"""Парное сравнение VAE с «ближайшим шрифтом»: одни и те же 31 тестовый шрифт с кириллицей и одни и те же
образцы (первые K букв A H O R S), разница считается по каждому шрифту.

Запуск:  python -m experiments.paired_vs_nearest [--models cvae_base cvae_base+sharp8] [--out reports/paired_vs_nearest.json]

SSIM и точность символов уникальной кириллицы берутся из reports/metrics_glyphs.csv (по глифам — те же
числа, что в отчёте); стиль кириллицы по шрифтам там не сохранён и пересчитывается той же процедурой,
что в fontgen.metrics.evaluate_generation (все модели детерминированы: VAE берёт μ, без сэмплирования).
Средние без пары сверяются с reports/metrics.csv. Для каждой метрики и K: средняя разница VAE − ближайший
шрифт, 95% парный бутстреп-интервал по шрифтам, доли шрифтов, где VAE лучше / хуже / так же, и p-значение
критерия знаковых рангов Уилкоксона (нули отбрасываются; у стиля разница по шрифту — −1, 0 или 1, поэтому
добавлен и точный критерий знаков).
Строка K = «1,3,5» — средняя по трём K разница на шрифт (шрифт — единица анализа, K не считаются независимыми).
"""

from __future__ import annotations

import argparse
import json

import numpy as np
import pandas as pd
import torch
from scipy.stats import binomtest, wilcoxon

from experiments.evaluate_all import REPORTS, load_generator
from fontgen.data.charsets import CYRILLIC_IDS, EVAL_REFS, STYLE_LETTERS_CYR, UNIQUE_CYR_IDS, ids
from fontgen.data.loaders import load_arrays
from fontgen.metrics import GlyphJudge
from fontgen.utils import get_device

BASE = "nearest_font"
KS = (1, 3, 5)
METRICS = {"style_acc": "стиль кириллицы (совпадение категории)", "ssim": "SSIM уникальной кириллицы",
           "char_acc": "точность символов уникальной кириллицы"}


@torch.no_grad()
def style_per_font(gen, judge: GlyphJudge, k: int, device, batch: int = 32) -> pd.Series:
    """Как в evaluate_generation (сценарий lat2cyr): 1, если категория по сгенерированным Б Г Д Ж З Л Ф Я
    совпала с категорией по настоящим."""
    images, mask, df = load_arrays()
    df = df[(df.split == "test") & ~df.is_extra.astype(bool) & df.has_cyrillic.astype(bool)]
    fonts = df.font_id.to_numpy()
    fonts = fonts[mask[np.ix_(fonts, ids(EVAL_REFS))].all(1)]
    ref_ids = ids(EVAL_REFS[:k])
    outs = []
    for i in range(0, len(fonts), batch):
        fb = fonts[i:i + batch]
        r = torch.from_numpy(images[np.ix_(fb, ref_ids)].astype(np.float32) / 255.0)[:, :, None]
        rid = torch.tensor(ref_ids).expand(len(fb), -1)
        tid = torch.tensor(CYRILLIC_IDS).expand(len(fb), -1)
        outs.append(gen.generate(r.to(device), rid.to(device), tid.to(device)).float().cpu())
    fake = torch.cat(outs)[:, :, 0]
    scol = [CYRILLIC_IDS.index(c) for c in ids(STYLE_LETTERS_CYR)]
    ok = mask[np.ix_(fonts, ids(STYLE_LETTERS_CYR))].all(1)
    real = torch.from_numpy(images[np.ix_(fonts[ok], ids(STYLE_LETTERS_CYR))].astype(np.float32) / 255.0)
    same = judge.predict_style(real, "cyr") == judge.predict_style(fake[torch.from_numpy(ok)][:, scol], "cyr")
    return pd.Series(same.float().numpy(), index=fonts[ok])


def per_font_table(models: list[str], device) -> pd.DataFrame:
    """Длинная таблица model, K, metric, font_id, value."""
    g = pd.read_csv(REPORTS / "metrics_glyphs.csv")
    g = g[(g.scenario == "lat2cyr") & g.char_id.isin(UNIQUE_CYR_IDS) & g.model.isin(models)]
    pf = g.groupby(["model", "K", "font_id"]).agg(ssim=("ssim", "mean"), char_acc=("correct", "mean"))
    rows = [pf.reset_index().melt(id_vars=["model", "K", "font_id"], var_name="metric")]
    judge = GlyphJudge()
    for name in models:
        gen = load_generator(name, device)
        for k in KS:
            s = style_per_font(gen, judge, k, device)
            rows.append(pd.DataFrame({"model": name, "K": k, "metric": "style_acc", "font_id": s.index, "value": s.values}))
    return pd.concat(rows, ignore_index=True)


def check_against_report(t: pd.DataFrame) -> list[dict]:
    """Средние без пары против reports/metrics.csv."""
    m = pd.read_csv(REPORTS / "metrics.csv")
    m = m[(m.scenario == "lat2cyr") & (m.subset == m.metric.map({"style_acc": "all"}).fillna("unique"))]
    out = []
    for (model, k, metric), x in t.groupby(["model", "K", "metric"]):
        rep = m[(m.model == model) & (m.K == k) & (m.metric == metric)].value.iloc[0]
        out.append(dict(model=model, K=int(k), metric=metric, n_fonts=len(x), recomputed=round(float(x.value.mean()), 4),
                        report=round(float(rep), 4), match=bool(abs(x.value.mean() - rep) < 1e-4)))
    return out


def paired(d: np.ndarray, n_boot: int, seed: int) -> dict:
    rng = np.random.default_rng(seed)
    boot = d[rng.integers(0, len(d), (n_boot, len(d)))].mean(1)
    lo, hi = np.percentile(boot, [2.5, 97.5])
    return dict(n_fonts=len(d), mean_diff=round(float(d.mean()), 4), ci95=[round(float(lo), 4), round(float(hi), 4)],
                share_better=round(float((d > 0).mean()), 4), share_worse=round(float((d < 0).mean()), 4),
                share_equal=round(float((d == 0).mean()), 4), boot_share_diff_le_0=round(float((boot <= 0).mean()), 4),
                wilcoxon_p=float(wilcoxon(d).pvalue) if np.any(d != 0) else None,
                sign_test_p=float(binomtest(int((d > 0).sum()), int((d != 0).sum())).pvalue) if np.any(d != 0) else None)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="*", default=["cvae_base", "cvae_base+sharp8"])
    ap.add_argument("--n-boot", type=int, default=10000)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", default=str(REPORTS / "paired_vs_nearest.json"))
    a = ap.parse_args()
    t = per_font_table(a.models + [BASE], get_device())
    check = check_against_report(t)
    wide = t.pivot_table(index=["metric", "K", "font_id"], columns="model", values="value")
    results = []
    for name in a.models:
        for metric in METRICS:
            w = wide.loc[metric]
            diffs = {k: (w.loc[k][name] - w.loc[k][BASE]) for k in KS}
            diffs["1,3,5"] = pd.concat(diffs.values(), axis=1).mean(axis=1)
            for k, d in diffs.items():
                means = w.loc[list(KS) if k == "1,3,5" else k][[name, BASE]].mean()
                results.append(dict(model=name, K=str(k), metric=metric, model_mean=round(float(means[name]), 4),
                                    nearest_mean=round(float(means[BASE]), 4), **paired(d.to_numpy(), a.n_boot, a.seed)))
    res = {"baseline": BASE, "models": a.models, "test_fonts": int(t.font_id.nunique()), "refs": EVAL_REFS,
           "n_boot": a.n_boot, "seed": a.seed, "metrics": METRICS,
           "note": "mean_diff = модель − ближайший шрифт (> 0 — модель лучше); ci95 — парный бутстреп по шрифтам; "
                   "boot_share_diff_le_0 — доля бутстреп-выборок с разницей ≤ 0; wilcoxon_p — двусторонний, нули "
                   "отброшены; sign_test_p — точный критерий знаков. K = «1,3,5» — разница на шрифт, усреднённая по трём K.",
           "unpaired_check": check, "all_match_report": all(c["match"] for c in check), "results": results}
    text = json.dumps(res, ensure_ascii=False, indent=2)
    with open(a.out, "w", encoding="utf-8") as f:
        f.write(text + "\n")
    tab = pd.DataFrame(results)[["model", "metric", "K", "model_mean", "nearest_mean", "mean_diff", "ci95",
                                 "share_better", "share_worse", "wilcoxon_p", "sign_test_p"]]
    print(tab.to_string(index=False))
    print("средние без пары совпадают с отчётом:", res["all_match_report"])


if __name__ == "__main__":
    main()
