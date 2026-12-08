"""Эксперименты с сетью Хопфилда на буквах 16×16.

Запуск: .venv/bin/python experiments/hopfield.py [--config configs/hopfield.yaml] [--root data/mini]
Графики — reports/figures/hopfield_*.png, итоги — reports/hopfield_results.json.

(1) восстановление букв одного шрифта после инверсии 10–40% пикселей и стирания половины;
(2) доля успешных восстановлений от числа образов P и шума, сравнение с ёмкостью 0.138·N;
(3) выбор наименее похожих букв и рост ёмкости;
(4) правило Хебба против псевдоинверсии (и сеть Хэмминга);
(5) ложные аттракторы и энергия по проходам.
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.ticker import MaxNLocator

from fontgen.data.charsets import CHARSET, ids
from fontgen.data.loaders import load_arrays
from fontgen.models.hopfield import (
    HammingNetwork,
    HopfieldNetwork,
    erase_half,
    flip_noise,
    glyphs_to_bipolar,
    overlap_matrix,
    select_dissimilar,
)
from fontgen.utils import PROJECT_ROOT, get_logger, load_config, seed_everything
from fontgen.viz import save_fig, tile

RULE_RU = {"hebb": "Хебб", "pinv": "псевдоинверсия", "hamming": "сеть Хэмминга"}


# --- вспомогательное -------------------------------------------------------------------------------
def to_img(s: np.ndarray, size: int) -> np.ndarray:
    """±1 → [0,1] (1 — штрих) для tile()."""
    return (np.asarray(s).reshape(-1, size, size) + 1) / 2


def success(states: np.ndarray, targets: np.ndarray, tol: float) -> np.ndarray:
    return (states != targets).mean(-1) <= tol + 1e-12


def capacity_from_curve(p_values, rates, level: float) -> int:
    """Наибольшее P, до которого (включительно) доля успехов не падала ниже level."""
    cap = 0
    for p, r in zip(p_values, rates):
        if r >= level:
            cap = p
        else:
            break
    return cap


def run_trial(net, xi: np.ndarray, noise: float, rng, cfg, erase: bool = False) -> np.ndarray:
    """Каждый образ искажается и восстанавливается; возвращает bool [P] — успех по каждому образу."""
    start = erase_half(xi, cfg["erase_side"], cfg["size"]) if erase else flip_noise(xi, noise, rng)
    if isinstance(net, HammingNetwork):
        out = net.recall(start)["states"]
    else:
        out = net.recall(start, cfg["max_sweeps"], rng)["states"]
    return success(out, xi, cfg["success_tol"])


def make_net(rule: str, xi: np.ndarray, n: int):
    if rule == "hamming":
        return HammingNetwork(n).fit(xi)
    return HopfieldNetwork(n, rule).fit(xi)


# --- (1) демонстрация ------------------------------------------------------------------------------
def demo_figure(pats_font: np.ndarray, letters: str, rule: str, cfg, rng, name: str, title: str) -> dict:
    size = cfg["size"]
    xi = pats_font[ids(letters)]
    net = HopfieldNetwork(size * size, rule).fit(xi)
    cols, labels, stats = [to_img(xi, size)], ["оригинал"], {}
    damages = [(f"шум {int(q * 100)}%", flip_noise(xi, q, rng)) for q in cfg["demo_noise"]]
    damages.append(("стёрта половина", erase_half(xi, cfg["erase_side"], size)))
    for lab, bad in damages:
        out = net.recall(bad, cfg["max_sweeps"], rng)["states"]
        ok = success(out, xi, cfg["success_tol"])
        stats[lab] = float(ok.mean())
        cols += [to_img(bad, size), to_img(out, size)]
        labels += [lab, "→ восст."]
    grid = np.stack(cols, axis=1)  # [P, C, s, s]
    P, C = grid.shape[:2]
    fig, ax = plt.subplots(figsize=(C * 0.62 + 1, P * 0.62 + 1))
    ax.imshow(tile(grid.reshape(-1, size, size), P, C, pad=1), cmap="gray", vmin=0, vmax=1)
    h = size + 1
    ax.set_xticks([1 + h * i + size / 2 for i in range(C)], labels, rotation=55, ha="right", fontsize=7)
    ax.set_yticks([1 + h * i + size / 2 for i in range(P)], list(letters))
    ax.set_title(title, fontsize=10)
    save_fig(fig, name)
    return stats


# --- (2)–(4) кривые успеха --------------------------------------------------------------------------
def success_curve(font_pats: list[np.ndarray], rule: str, p_values, noise: float, rng, cfg,
                  selection: str = "random", erase: bool = False) -> list[float]:
    rates = []
    for P in p_values:
        hits = []
        for pats in font_pats:
            if P > len(pats):
                continue
            if selection == "greedy":
                idx = select_dissimilar(pats, P) if P > 1 else [int(rng.integers(len(pats)))]
            else:
                idx = rng.choice(len(pats), P, replace=False)
            xi = pats[idx]
            hits.append(run_trial(make_net(rule, xi, xi.shape[1]), xi, noise, rng, cfg, erase))
        rates.append(float(np.concatenate(hits).mean()) if hits else float("nan"))
    return rates


def random_curve(p_values, noise: float, density: float, rng, cfg) -> list[float]:
    """Случайные образы: штрих с вероятностью density (0.5 — классический несмещённый случай)."""
    n = cfg["size"] ** 2
    rates = []
    for P in p_values:
        hits = []
        for _ in range(cfg["n_random_trials"]):
            xi = np.where(rng.random((P, n)) < density, 1.0, -1.0).astype(np.float32)
            hits.append(run_trial(HopfieldNetwork(n, "hebb").fit(xi), xi, noise, rng, cfg))
        rates.append(float(np.concatenate(hits).mean()))
    return rates


# --- main -----------------------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="hopfield.yaml")
    ap.add_argument("--root", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.root:
        cfg["root"] = args.root
    seed_everything(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    log = get_logger("hopfield")
    t0 = time.time()
    size = cfg["size"]
    N = size * size
    root = Path(cfg["root"])
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    images, mask, df = load_arrays(str(root))
    extra = df["is_extra"].astype(bool)
    full = df[(df.split == "train") & ~extra & mask.all(1)].font_id.to_numpy()
    if len(full) == 0:  # мини-набор: берём любые шрифты со всеми символами
        full = df[mask.all(1)].font_id.to_numpy()
    fonts = rng.choice(full, min(cfg["n_fonts"], len(full)), replace=False)
    font_pats = [glyphs_to_bipolar(images[f], size, cfg["threshold"]) for f in fonts]
    log.info("шрифтов для ёмкости: %d, N = %d", len(fonts), N)

    demo = df[(df.family == cfg["demo_family"]) & ~extra & mask.all(1)].font_id.to_numpy()
    demo_font = int(demo[0]) if len(demo) else int(full[0])
    demo_name = df.set_index("font_id").loc[demo_font, "family"]
    demo_pats = glyphs_to_bipolar(images[demo_font], size, cfg["threshold"])

    res: dict = {"config": {k: v for k, v in cfg.items() if not k.startswith("_")}, "N": N,
                 "theory": {"0.138N": 0.138 * N, "0.15N": 0.15 * N, "N/(2lnN)": N / (2 * math.log(N))}}
    density = float(np.mean([(p > 0).mean() for p in font_pats]))
    ov = np.concatenate([overlap_matrix(p)[np.triu_indices(len(p), 1)] for p in font_pats])
    res["letters"] = {"stroke_density": density, "mean_overlap": float(ov.mean()),
                      "mean_abs_overlap": float(np.abs(ov).mean()),
                      "random_pm1_expected_abs_overlap": float(math.sqrt(2 / (math.pi * N)))}
    log.info("плотность штриха %.3f, среднее перекрытие букв %.3f", density, ov.mean())

    # (1) ------------------------------------------------------------------------------------------
    res["demo"] = {"family": demo_name, "font_id": demo_font}
    for rule, letters, nm in [("hebb", cfg["demo_letters_small"], "hopfield_demo_hebb_p2.png"),
                              ("hebb", cfg["demo_letters"], "hopfield_demo_hebb.png"),
                              ("pinv", cfg["demo_letters"], "hopfield_demo_pinv.png")]:
        st = demo_figure(demo_pats, letters, rule, cfg, rng, nm,
                         f"{demo_name}: {RULE_RU[rule]}, P = {len(letters)} — оригинал → искажение → восстановление")
        res["demo"][f"{rule}_P{len(letters)}"] = st
        log.info("демо %s P=%d: %s", rule, len(letters), st)

    # (2) ------------------------------------------------------------------------------------------
    pv = cfg["p_values"]
    curves = {}
    for q in cfg["noise_levels"]:
        curves[q] = success_curve(font_pats, "hebb", pv, q, rng, cfg)
    rand_unb = random_curve(pv, cfg["noise_main"], 0.5, rng, cfg)
    rand_bias = random_curve(pv, cfg["noise_main"], density, rng, cfg)
    lvl = cfg["capacity_level"]
    res["capacity_hebb"] = {
        "p_values": pv,
        "letters": {str(q): r for q, r in curves.items()},
        "random_unbiased": rand_unb,
        "random_same_density": rand_bias,
        "capacity_letters": {str(q): capacity_from_curve(pv, r, lvl) for q, r in curves.items()},
        "capacity_random_unbiased": capacity_from_curve(pv, rand_unb, lvl),
        "capacity_random_same_density": capacity_from_curve(pv, rand_bias, lvl),
        "p_at_half_random_unbiased": capacity_from_curve(pv, rand_unb, 0.5),
    }
    log.info("ёмкость Хебба (буквы): %s; случайные ±1: %d", res["capacity_hebb"]["capacity_letters"],
             res["capacity_hebb"]["capacity_random_unbiased"])
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    for q, r in curves.items():
        axes[0].plot(pv, r, "o-", ms=3, label=f"шум {int(q * 100)}%")
    axes[0].set_title("Хебб, буквы одного шрифта")
    axes[1].plot(pv, curves[cfg["noise_main"]], "o-", ms=3, label="буквы")
    axes[1].plot(pv, rand_bias, "s-", ms=3, label=f"случайные, плотность {density:.2f}")
    axes[1].plot(pv, rand_unb, "^-", ms=3, label="случайные ±1 (плотность 0.5)")
    axes[1].set_title(f"Хебб, шум {int(cfg['noise_main'] * 100)}%: буквы против случайных образов")
    for ax in axes:
        ax.axvline(0.138 * N, color="k", ls="--", lw=1)
        ax.axvline(0.15 * N, color="gray", ls=":", lw=1)
        ax.text(0.138 * N, 0.5, " 0.138·N", fontsize=8, rotation=90, va="center", ha="right")
        ax.text(0.15 * N, 0.5, " 0.15·N", fontsize=8, rotation=90, va="center", ha="left")
        ax.set_xlabel("число образов P"), ax.set_ylabel("доля успешных восстановлений")
        ax.set_ylim(-0.03, 1.03), ax.grid(alpha=0.3)
        ax.legend(fontsize=8, loc="center left", bbox_to_anchor=(0.12, 0.55))
    fig.tight_layout()
    save_fig(fig, "hopfield_capacity.png")

    # (3) ------------------------------------------------------------------------------------------
    q = cfg["noise_main"]
    sel = {}
    for rule in ("hebb", "pinv"):
        for how in ("random", "greedy"):
            sel[f"{rule}_{how}"] = success_curve(font_pats, rule, pv, q, rng, cfg, selection=how)
    # среднее |перекрытие| в наборах
    mean_abs = {}
    for P in (3, 5, 10, 20):
        g = [np.abs(overlap_matrix(p[select_dissimilar(p, P)])[np.triu_indices(P, 1)]).mean() for p in font_pats]
        r = [np.abs(overlap_matrix(p[rng.choice(len(p), P, replace=False)])[np.triu_indices(P, 1)]).mean()
             for p in font_pats]
        mean_abs[str(P)] = {"greedy": float(np.mean(g)), "random": float(np.mean(r))}
    greedy_demo = [CHARSET[i] for i in select_dissimilar(demo_pats, 10)]
    res["dissimilar"] = {
        "noise": q, "p_values": pv, "curves": sel, "mean_abs_overlap": mean_abs,
        "capacity": {k: capacity_from_curve(pv, v, lvl) for k, v in sel.items()},
        "demo_font_greedy_order": "".join(greedy_demo),
    }
    log.info("ёмкость при выборе непохожих: %s", res["dissimilar"]["capacity"])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.6), gridspec_kw={"width_ratios": [1.1, 1]})
    m = overlap_matrix(demo_pats)
    im = axes[0].imshow(m, cmap="viridis", vmin=min(0, m.min()), vmax=1)
    axes[0].set_xticks(range(len(CHARSET)), list(CHARSET), fontsize=5)
    axes[0].set_yticks(range(len(CHARSET)), list(CHARSET), fontsize=5)
    axes[0].set_title(f"{demo_name}: перекрытия ξᵃ·ξᵇ/N\nжадный порядок: {''.join(greedy_demo)}", fontsize=9)
    fig.colorbar(im, ax=axes[0], fraction=0.046)
    sty = {"hebb_random": "o-", "hebb_greedy": "o--", "pinv_random": "s-", "pinv_greedy": "s--"}
    for k, v in sel.items():
        rule, how = k.split("_")
        axes[1].plot(pv, v, sty[k], ms=3, label=f"{RULE_RU[rule]}, {'непохожие' if how == 'greedy' else 'случайные'}")
    axes[1].set_xlabel("число образов P"), axes[1].set_ylabel("доля успехов")
    axes[1].set_title(f"Выбор наименее похожих букв, шум {int(q * 100)}%")
    axes[1].grid(alpha=0.3), axes[1].legend(fontsize=8)
    fig.tight_layout()
    save_fig(fig, "hopfield_dissimilar.png")

    # (4) ------------------------------------------------------------------------------------------
    cmp_ = {}
    fig, axes = plt.subplots(1, 3, figsize=(15, 3.8))
    for ax, (lab, qq, er) in zip(axes, [(f"шум {int(cfg['noise_main'] * 100)}%", cfg["noise_main"], False),
                                        (f"шум {int(cfg['noise_hard'] * 100)}%", cfg["noise_hard"], False),
                                        ("стёрта половина", 0.0, True)]):
        cmp_[lab] = {}
        for rule, st in (("hebb", "o-"), ("pinv", "s-"), ("hamming", "^-")):
            r = success_curve(font_pats, rule, pv, qq, rng, cfg, erase=er)
            cmp_[lab][rule] = {"rates": r, "capacity": capacity_from_curve(pv, r, lvl)}
            ax.plot(pv, r, st, ms=3, label=RULE_RU[rule])
        ax.set_title(f"Буквы: {lab}"), ax.set_xlabel("число образов P"), ax.set_ylabel("доля успехов")
        ax.axvline(0.138 * N, color="k", ls="--", lw=1)
        ax.set_ylim(-0.03, 1.03), ax.grid(alpha=0.3), ax.legend(fontsize=8)
    fig.tight_layout()
    save_fig(fig, "hopfield_hebb_vs_pinv.png")
    res["hebb_vs_pinv"] = {"p_values": pv, **cmp_}
    log.info("Хебб/псевдоинверсия/Хэмминг: %s",
             {k: {r: v[r]["capacity"] for r in v} for k, v in cmp_.items()})

    # (5) ------------------------------------------------------------------------------------------
    P = cfg["spurious_p"]
    xi = demo_pats[ids(cfg["demo_letters"][:P])]
    res["spurious"] = {"letters": cfg["demo_letters"][:P]}
    fig_e, axes_e = plt.subplots(1, 2, figsize=(11, 3.6))
    spur_examples = {}
    for j, rule in enumerate(("hebb", "pinv")):
        net = HopfieldNetwork(N, rule).fit(xi)
        starts = np.where(rng.random((cfg["spurious_starts"], N)) < 0.5, 1.0, -1.0)
        out = net.recall(starts, cfg["max_sweeps"], rng)
        idx, dist = net.classify(out["states"])
        is_pat = (dist <= cfg["success_tol"]) & (idx >= 0)
        is_inv = (dist <= cfg["success_tol"]) & (idx < 0)
        is_sp = out["converged"] & ~is_pat & ~is_inv
        uniq, cnt = np.unique(out["states"][is_sp], axis=0, return_counts=True)
        order = np.argsort(-cnt)
        uniq, cnt = uniq[order], cnt[order]
        e_pat = net.energy(xi)
        e_sp = net.energy(uniq) if len(uniq) else np.array([])
        mix = np.sign(xi.sum(0) + 1e-9)  # смесь всех образов
        res["spurious"][rule] = {
            "frac_pattern": float(is_pat.mean()), "frac_inverse": float(is_inv.mean()),
            "frac_spurious": float(is_sp.mean()), "frac_not_converged": float((~out["converged"]).mean()),
            "n_unique_spurious": int(len(uniq)),
            "energy_patterns": e_pat.tolist(),
            "energy_spurious_top": e_sp[:10].tolist(),
            "energy_spurious_min": float(e_sp.min()) if len(e_sp) else None,
            "n_spurious_below_all_patterns": int((e_sp < e_pat.min()).sum()) if len(e_sp) else 0,
            "patterns_are_fixed_points": [net.is_fixed_point(x) for x in xi],
            "energy_mixture_all": float(net.energy(mix)),
            "mixture_is_fixed_point": net.is_fixed_point(mix),
            "mean_sweeps": float(out["sweeps"].mean()),
        }
        spur_examples[rule] = (uniq[:8], e_sp[:8], cnt[:8], e_pat)
        log.info("ложные аттракторы %s: %s", rule, {k: v for k, v in res["spurious"][rule].items()
                                                    if k.startswith("frac") or k.startswith("n_")})
        # энергия по проходам: старты — образы с 30% шума
        noisy = flip_noise(np.repeat(xi, math.ceil(cfg["energy_curves"] / P), 0)[: cfg["energy_curves"]],
                           cfg["noise_hard"], rng)
        r = net.recall(noisy, cfg["max_sweeps"], rng)
        rid, rd = net.classify(r["states"])
        ok = (rd <= cfg["success_tol"]) & (rid >= 0)
        for e, good, sw in zip(r["energies"], ok, r["sweeps"]):
            axes_e[j].plot(range(sw + 1), e[: sw + 1], color="tab:green" if good else "tab:red", alpha=0.6, lw=1)
        for e in e_pat:
            axes_e[j].axhline(e, color="k", ls=":", lw=0.8)
        axes_e[j].set_title(f"{RULE_RU[rule]}, P = {P}, старт — шум {int(cfg['noise_hard'] * 100)}%\n"
                            "зелёные — к образу, красные — к ложному аттрактору; пунктир — E образов", fontsize=9)
        axes_e[j].set_xlabel("проход"), axes_e[j].set_ylabel("E = −½ sᵀWs"), axes_e[j].grid(alpha=0.3)
        axes_e[j].xaxis.set_major_locator(MaxNLocator(integer=True))
        res["spurious"][rule]["energy_monotone"] = bool((np.diff(r["energies"], axis=1) <= 1e-9).all())
    fig_e.tight_layout()
    save_fig(fig_e, "hopfield_energy.png")

    # картинка: образы и ложные аттракторы с энергиями
    n_sp = 7
    fig, axes = plt.subplots(2, P + n_sp, figsize=(1.15 * (P + n_sp), 3.6))
    for r_i, rule in enumerate(("hebb", "pinv")):
        uniq, e_sp, cnt, e_pat = spur_examples[rule]
        for k in range(P + n_sp):
            ax = axes[r_i, k]
            ax.set_xticks([]), ax.set_yticks([])
            if k < P:
                ax.imshow(1 - to_img(xi[k], size)[0], cmap="gray", vmin=0, vmax=1)
                ax.set_title(f"образ\nE = {e_pat[k]:.1f}", fontsize=7)
                for sp in ax.spines.values():
                    sp.set_color("tab:green"), sp.set_linewidth(2)
            elif k - P < len(uniq):
                ax.imshow(1 - to_img(uniq[k - P], size)[0], cmap="gray", vmin=0, vmax=1)
                ax.set_title(f"ложный, ×{cnt[k - P]}\nE = {e_sp[k - P]:.1f}", fontsize=7)
                for sp in ax.spines.values():
                    sp.set_color("tab:red"), sp.set_linewidth(2)
            else:
                ax.axis("off")
        axes[r_i, 0].set_ylabel(RULE_RU[rule], fontsize=8)
    fig.suptitle(f"Ложные аттракторы (из {cfg['spurious_starts']} случайных стартов), {demo_name}", fontsize=10)
    fig.tight_layout()
    save_fig(fig, "hopfield_spurious.png")

    res["time_sec"] = round(time.time() - t0, 1)
    out_path = PROJECT_ROOT / "reports" / "hopfield_results.json"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("готово за %.1f с → %s", res["time_sec"], out_path)


if __name__ == "__main__":
    main()
