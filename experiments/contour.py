"""Аппроксимация контуров букв нейросетями и рядом Фурье.

Запуск: .venv/bin/python experiments/contour.py [--config configs/contour.yaml] [--root data/mini] [--quick]
Графики — reports/figures/contour_*.png, итоги — reports/contour_results.json.

(1) сравнение MLP без признаков Фурье / MLP с признаками Фурье K = 4, 8, 16 / SIREN на случайных
    глифах (по 12 на категорию), каждый замкнутый контур — отдельная сеть;
(2) ошибка от числа нейронов единственного скрытого слоя (теорема универсальной аппроксимации);
(3) сравнение с усечённым рядом Фурье (то же K и то же число параметров);
(4) иллюстрации «истинный контур и аппроксимация» для «O», «Ж» и буквы рукописного шрифта.
"""

from __future__ import annotations

import argparse
import json
import pickle
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

from fontgen.data.charsets import CATEGORIES, CHAR_ID, CHARSET
from fontgen.data.loaders import load_arrays
from fontgen.models.contour import FourierSeries, contour_error, fit_contours, predict, resample_arclength
from fontgen.utils import PROJECT_ROOT, get_logger, load_config, seed_everything
from fontgen.viz import save_fig

log = get_logger("contour")
CAT_RU = {"SERIF": "с засечками", "SANS_SERIF": "без засечек", "DISPLAY": "декоративные",
          "HANDWRITING": "рукописные", "MONOSPACE": "моноширинные"}


# --- данные ------------------------------------------------------------------------------------
def load_outlines(root: Path) -> dict:
    with open(root / "outlines.pkl", "rb") as f:
        return pickle.load(f)


def sample_glyphs(df, outlines, per_cat: int, rng, max_contours: int = 6) -> list[tuple[int, int]]:
    """По per_cat случайных пар (шрифт, символ) из каждой категории (шрифты без is_extra).

    Глифы, у которых больше max_contours контуров (точечные, штрихованные и узорные декоративные
    шрифты — у них бывают сотни мелких контуров), не берутся: иначе они доминируют в статистике."""
    keys = np.array(list(outlines.keys()))
    meta = df.set_index("font_id")
    ncont = np.array([len(outlines[tuple(k)]) for k in keys])
    ok = ~meta.loc[keys[:, 0], "is_extra"].to_numpy(bool) & (ncont <= max_contours)
    cats = meta.loc[keys[:, 0], "category"].to_numpy()
    out = []
    for c in CATEGORIES:
        idx = np.flatnonzero(ok & (cats == c))
        for i in rng.choice(idx, size=min(per_cat, len(idx)), replace=False):
            out.append((int(keys[i, 0]), int(keys[i, 1])))
    return out


def pick_font(df, outlines, char: str, family: str | None, category: str | None = None) -> int:
    cid = CHAR_ID[char]
    d = df[~df.is_extra]
    cand = d[d.family == family] if family else d.iloc[:0]
    if not len(cand):  # на мини-наборе нужного семейства может не быть
        cand = d[d.category == category] if category else d
    for f in cand.font_id:
        if (int(f), cid) in outlines:
            return int(f)
    for f in d.font_id:
        if (int(f), cid) in outlines:
            return int(f)
    raise KeyError(char)


def prepare(glyphs, outlines, n: int):
    """→ исходные контуры, равномерные выборки [B, n, 2], номер глифа для каждого контура."""
    conts, owner = [], []
    for gi, key in enumerate(glyphs):
        for c in outlines[key]:
            if len(c) >= 3:
                conts.append(np.asarray(c, np.float64))
                owner.append(gi)
    T = np.stack([resample_arclength(c, n)[0] for c in conts])
    return conts, T, np.array(owner)


# --- модели ------------------------------------------------------------------------------------
def net_variants(cfg) -> dict[str, dict]:
    v = {"MLP без Фурье": dict(kind="mlp", lr=cfg["lr"])}
    for k in cfg["fourier_K"]:
        v[f"MLP + Фурье K={k}"] = dict(kind="fourier", n_freq=k, lr=cfg["lr"])
    v["SIREN"] = dict(kind="siren", lr=cfg["siren"]["lr"], w0=cfg["siren"]["w0"])
    return v


def errors_of(P: np.ndarray, conts) -> dict:
    e = [contour_error(P[i], conts[i]) for i in range(len(conts))]
    return {k: np.array([x[k] for x in e]) for k in ("mean", "sym", "max")}


def summarize(err: dict) -> dict:
    m = err["mean"]
    return {"mean": float(m.mean()), "median": float(np.median(m)), "std": float(m.std()),
            "sem": float(m.std() / np.sqrt(len(m))), "sym_mean": float(err["sym"].mean()),
            "max_mean": float(err["max"].mean())}


def run_nets(T, conts, t, te, cfg, spec: dict, hidden=None, n_layers=None, steps=None, log_every=0):
    t0 = time.time()
    kw = dict(kind=spec["kind"], n_freq=spec.get("n_freq", 0), w0=spec.get("w0", 30.0),
              hidden=hidden or cfg["hidden"], n_layers=n_layers or cfg["n_layers"], act=cfg["act"],
              steps=steps or cfg["steps"], lr=spec["lr"], device=cfg["device"], seed=cfg["seed"],
              log_every=log_every)
    net, hist = fit_contours(T, t, **kw)
    P = predict(net, te)
    return P, errors_of(P, conts), hist, net.n_params_per_net(), time.time() - t0


def run_series(T, conts, te, k: int):
    P = np.stack([FourierSeries(k).fit(T[i])(te) for i in range(len(T))])
    return P, errors_of(P, conts)


# --- графики -----------------------------------------------------------------------------------
def plot_models(res: dict, name: str):
    labels = list(res)
    means = [res[k]["mean"] for k in labels]
    sems = [res[k]["sem"] for k in labels]
    meds = [res[k]["median"] for k in labels]
    colors = ["#4C72B0" if k.startswith("MLP") or k == "SIREN" else "#C44E52" for k in labels]
    colors = ["#55A868" if k == "SIREN" else c for k, c in zip(labels, colors)]
    fig, ax = plt.subplots(figsize=(9, 4.2))
    x = np.arange(len(labels))
    ax.bar(x, means, yerr=sems, color=colors, alpha=0.85, capsize=3, label="среднее ± ст. ошибка")
    ax.scatter(x, meds, color="k", marker="_", s=200, zorder=3, label="медиана")
    for xi, m in zip(x, means):
        ax.text(xi, m * 1.15, f"{m:.4f}", ha="center", fontsize=8)
    ax.set_yscale("log")
    ax.set_xticks(x, labels, rotation=25, ha="right")
    ax.set_ylabel("ср. расстояние до контура, ед. em/2")
    ax.set_title("Аппроксимация контуров: нейросети (синие, SIREN — зелёный) и усечённый ряд Фурье (красные)")
    ax.legend(fontsize=8)
    ax.grid(axis="y", alpha=0.3, which="both")
    return save_fig(fig, name)


def plot_width(width_res: dict, widths, name: str):
    fig, ax = plt.subplots(figsize=(7, 4.5))
    for label, vals in width_res.items():
        m = np.array([v["mean"] for v in vals])
        s = np.array([v["sem"] for v in vals])
        ax.errorbar(widths, m, yerr=s, marker="o", capsize=3, label=label)
    ax.set_xscale("log", base=2)
    ax.set_yscale("log")
    ax.set_xlabel("число нейронов скрытого слоя (один слой, tanh)")
    ax.set_ylabel("ср. расстояние до контура, ед. em/2")
    ax.set_title("Ошибка от ширины сети (теорема универсальной аппроксимации)")
    ax.grid(alpha=0.3, which="both")
    ax.legend()
    return save_fig(fig, name)


def plot_params(series_res: dict, net_res: dict, width_res: dict, widths, width_params, name: str):
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ks = sorted(series_res)
    ax.plot([4 * k + 2 for k in ks], [series_res[k]["mean"] for k in ks], "o-", color="#C44E52",
            label="усечённый ряд Фурье (4K+2 коэфф.)")
    for k in ks:
        if k in (4, 8, 16):
            ax.annotate(f"K={k}", (4 * k + 2, series_res[k]["mean"]), textcoords="offset points",
                        xytext=(4, 6), fontsize=8, color="#C44E52")
    for (label, vals), mk in zip(width_res.items(), ["s--", "^--"]):
        ax.plot(width_params[label], [v["mean"] for v in vals], mk, alpha=0.7,
                label=f"{label}: 1 скрытый слой, ширина {widths[0]}…{widths[-1]}")
    for label, r in net_res.items():
        ax.scatter(r["n_params"], r["mean"], s=60, zorder=3, edgecolor="k")
        ax.annotate(label, (r["n_params"], r["mean"]), textcoords="offset points", xytext=(5, -3), fontsize=7)
    ax.set_xscale("log")
    ax.set_yscale("log")
    ax.set_xlabel("число параметров на один контур")
    ax.set_ylabel("ср. расстояние до контура, ед. em/2")
    ax.set_title("Точность и число параметров: сети против ряда Фурье")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=7, loc="lower left")
    return save_fig(fig, name)


def plot_examples(show, name: str):
    """show: список dict(title, conts, preds={метод: [P_контура...]}, errs={метод: ошибка})."""
    methods = list(show[0]["preds"])
    fig, axes = plt.subplots(len(show), len(methods), figsize=(2.3 * len(methods), 2.6 * len(show)))
    axes = np.atleast_2d(axes)
    for r, s in enumerate(show):
        for c, m in enumerate(methods):
            ax = axes[r, c]
            for cont in s["conts"]:
                cc = np.vstack([cont, cont[:1]])
                ax.plot(cc[:, 0], cc[:, 1], color="0.65", lw=3.5, solid_capstyle="round")
            for p in s["preds"][m]:
                ax.plot(p[:, 0], p[:, 1], color="#C44E52" if m.startswith("ряд") else "#2B59C3", lw=0.9)
            ax.set_aspect("equal")
            ax.set_xticks([]), ax.set_yticks([])
            ax.set_title(f"{m}\nошибка {s['errs'][m]:.4f}", fontsize=8)
            if c == 0:
                ax.set_ylabel(s["title"], fontsize=9)
    fig.suptitle("Истинный контур (серый) и аппроксимация (синий — сеть, красный — ряд Фурье)", fontsize=11)
    fig.tight_layout()
    return save_fig(fig, name)


def plot_training(hists: dict, every: int, name: str):
    fig, ax = plt.subplots(figsize=(7, 4))
    for label, h in hists.items():
        ax.plot(np.arange(len(h)) * every, h, label=label)
    ax.set_yscale("log")
    ax.set_xlabel("шаг Adam (полный батч)")
    ax.set_ylabel("MSE на контур")
    ax.set_title("Кривые обучения сетей-аппроксиматоров")
    ax.grid(alpha=0.3, which="both")
    ax.legend(fontsize=8)
    return save_fig(fig, name)


# --- main --------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/contour.yaml")
    ap.add_argument("--root", default=None)
    ap.add_argument("--quick", action="store_true", help="мало шагов и глифов — для отладки")
    ap.add_argument("--out", default=None, help="путь для JSON (по умолчанию reports/contour_results.json)")
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.root:
        cfg["root"] = args.root
    if args.quick:
        cfg.update(steps=300, glyphs_per_category=2, series_K=[1, 4, 8, 16])
        cfg["width_sweep"].update(widths=[4, 16, 64], n_glyphs=3, steps=300)
    seed_everything(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    root = Path(cfg["root"])
    root = root if root.is_absolute() else PROJECT_ROOT / root
    _, _, df = load_arrays(root)
    outlines = load_outlines(root)
    n, te = cfg["n_points"], (np.arange(cfg["n_eval"]) + 0.5) / cfg["n_eval"]
    t = np.arange(n) / n
    prefix = "contour_quick_" if args.quick else "contour_"
    results: dict = {"config": {k: v for k, v in cfg.items() if not k.startswith("_")}}

    # (1) + (3): сравнение моделей на случайных глифах
    glyphs = sample_glyphs(df, outlines, cfg["glyphs_per_category"], rng, cfg.get("max_contours", 6))
    conts, T, owner = prepare(glyphs, outlines, n)
    cats = df.set_index("font_id").loc[[g[0] for g in glyphs], "category"].to_numpy()[owner]
    log.info("глифов %d, контуров %d", len(glyphs), len(conts))
    results["sample"] = {"n_glyphs": len(glyphs), "n_contours": len(conts),
                         "glyphs": [[f, CHARSET[c]] for f, c in glyphs]}
    main_res, hists, by_cat = {}, {}, {}
    every = 50
    for label, spec in net_variants(cfg).items():
        P, err, hist, npar, dt = run_nets(T, conts, t, te, cfg, spec, log_every=every)
        main_res[label] = summarize(err) | {"n_params": npar, "train_sec": round(dt, 1)}
        hists[label] = hist
        by_cat[label] = {c: float(err["mean"][cats == c].mean()) for c in CATEGORIES if (cats == c).any()}
        log.info("%-18s ошибка %.5f (медиана %.5f), параметров %d, %.0f с", label, main_res[label]["mean"],
                 main_res[label]["median"], npar, dt)
    series_res = {}
    for k in cfg["series_K"]:
        if k > n // 2 - 1:
            continue
        _, err = run_series(T, conts, te, k)
        series_res[k] = summarize(err) | {"n_params": 4 * k + 2}
        if k in cfg["fourier_K"]:
            by_cat[f"ряд Фурье K={k}"] = {c: float(err["mean"][cats == c].mean())
                                         for c in CATEGORIES if (cats == c).any()}
    log.info("ряд Фурье: %s", {k: round(v["mean"], 5) for k, v in series_res.items()})
    cmp_res = dict(main_res)
    for k in cfg["fourier_K"]:
        if k in series_res:
            cmp_res[f"ряд Фурье K={k}"] = series_res[k]
    results["models"] = cmp_res
    results["series"] = {str(k): v for k, v in series_res.items()}
    results["by_category"] = by_cat
    plot_models(cmp_res, f"{prefix}models.png")
    plot_training(hists, every, f"{prefix}training.png")

    # (2) ширина скрытого слоя
    ws = cfg["width_sweep"]
    sub = glyphs[:: max(1, len(glyphs) // ws["n_glyphs"])][: ws["n_glyphs"]]  # равномерно по категориям
    conts_w, T_w, _ = prepare(sub, outlines, n)
    width_res, width_params = {}, {}
    for v in ws["variants"]:
        spec = dict(kind="mlp", lr=cfg["lr"]) if v == "mlp" else dict(kind="fourier", n_freq=int(v[7:]), lr=cfg["lr"])
        label = "MLP без Фурье" if v == "mlp" else f"MLP + Фурье K={int(v[7:])}"
        width_res[label], width_params[label] = [], []
        for w in ws["widths"]:
            _, err, _, npar, dt = run_nets(T_w, conts_w, t, te, cfg, spec, hidden=w, n_layers=ws["n_layers"],
                                           steps=ws["steps"])
            width_res[label].append(summarize(err) | {"width": w, "n_params": npar})
            width_params[label].append(npar)
            log.info("ширина %4d %-18s ошибка %.5f (%.0f с)", w, label, width_res[label][-1]["mean"], dt)
    results["width_sweep"] = {"n_glyphs": len(sub), "n_contours": len(conts_w), "n_layers": ws["n_layers"],
                              "results": width_res}
    plot_width(width_res, ws["widths"], f"{prefix}width.png")
    plot_params(series_res, main_res, width_res, ws["widths"], width_params, f"{prefix}vs_series.png")

    # (4) иллюстрации
    show_keys, titles = [], []
    for s in cfg["showcase"]:
        cat = "HANDWRITING" if s["char"] not in "OЖ" else "SERIF"
        f = pick_font(df, outlines, s["char"], s.get("family"), cat)
        row = df.set_index("font_id").loc[f]
        show_keys.append((f, CHAR_ID[s["char"]]))
        titles.append(f"«{s['char']}», {row.family}\n({CAT_RU.get(row.category, row.category)})")
    conts_s, T_s, owner_s = prepare(show_keys, outlines, n)
    show = [{"title": tt, "conts": [c for c, o in zip(conts_s, owner_s) if o == i], "preds": {}, "errs": {}}
            for i, tt in enumerate(titles)]
    show_res: dict = {tt.split("\n")[0]: {} for tt in titles}
    methods = dict(net_variants(cfg))
    for label, spec in methods.items():
        P, err, *_ = run_nets(T_s, conts_s, t, te, cfg, spec)
        for i, s in enumerate(show):
            sel = owner_s == i
            s["preds"][label] = list(P[sel])
            s["errs"][label] = float(err["mean"][sel].mean())
            show_res[titles[i].split("\n")[0]][label] = s["errs"][label]
    k_ser = 8 if 8 in cfg["fourier_K"] else cfg["fourier_K"][0]
    P, err = run_series(T_s, conts_s, te, k_ser)
    for i, s in enumerate(show):
        sel = owner_s == i
        s["preds"][f"ряд Фурье K={k_ser}"] = list(P[sel])
        s["errs"][f"ряд Фурье K={k_ser}"] = float(err["mean"][sel].mean())
        show_res[titles[i].split("\n")[0]][f"ряд Фурье K={k_ser}"] = s["errs"][f"ряд Фурье K={k_ser}"]
        show_res[titles[i].split("\n")[0]]["n_contours"] = int(sel.sum())
    results["showcase"] = show_res
    plot_examples(show, f"{prefix}examples.png")

    results["notes"] = {
        "error": "mean — среднее расстояние от n_eval точек аппроксимации (t между обучающими узлами) до "
                 "исходной ломаной контура (метрика ТЗ); sym_mean — полусумма прямого и обратного расстояний; "
                 "единицы — em/2 (высота заглавной ≈ 1.4 ед.)",
        "multi_contour": "каждый замкнутый контур буквы — отдельная независимая сеть (пачка сетей в одном bmm)",
        "series_vs_nets": "ряд Фурье с тем же K имеет 4K+2 коэффициентов, сеть — тысячи параметров; см. "
                          f"{prefix}vs_series.png для сравнения при равном числе параметров",
    }
    out = Path(args.out) if args.out else PROJECT_ROOT / "reports" / ("contour_quick_results.json" if args.quick
                                                                       else "contour_results.json")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("готово: %s", out)


if __name__ == "__main__":
    main()
