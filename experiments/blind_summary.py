"""Сводка слепого теста переноса стиля: строки «fontgen-blind <версия>: 17/30; 1010…» (по одной в файле).
1 — респондент выбрал букву, сгенерированную по образцам этого шрифта (или настоящую — в контроле).

Запуск:  python -m experiments.blind_summary answers.txt [--pairs web/public/assets/blind.json]
                                              [--out reports/blind_results.json] [--fig reports/figures/blind_results.png]
Единица анализа — респондент (ответы одного человека не независимы): доля верных по каждому, t-тест
против 0.5 и бутстреп-интервал по респондентам, отдельно по типам заданий. ≈ 50% — стиль не узнаётся.
В выходной файл попадают только доли по респондентам и число ошибок по заданиям, без самих строк ответов.
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path

import numpy as np
from scipy.stats import ttest_1samp, ttest_rel

KINDS = {
    "main": ("same", "diff"),  # обе буквы нарисованы моделью — основной результат
    "same": ("same",),  # чужой шрифт той же категории — трудные пары
    "diff": ("diff",),  # чужой шрифт другой категории той же группы
    "control": ("control",),  # обе буквы настоящие — для сравнения с узнаваемостью настоящих букв
}


def load_answers(path: str, version: str, n_pairs: int) -> tuple[np.ndarray, int]:
    rows, skipped = [], 0
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        m = re.search(r"fontgen-blind (\S+):.*?;\s*([01]+)", line)
        if not m:
            continue
        if m.group(1) != version or len(m.group(2)) != n_pairs:
            skipped += 1  # ответы на другой набор пар
            continue
        rows.append([int(b) for b in m.group(2)])
    if not rows:
        raise SystemExit(f"нет ответов для версии {version} (пропущено чужих: {skipped})")
    return np.array(rows, dtype=float), skipped


def summarize(x: np.ndarray, pairs: list[dict], n_boot: int = 10000, seed: int = 0) -> dict:
    kind = np.array([p["kind"] for p in pairs])
    n = len(x)
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, n, (n_boot, n))  # одни и те же бутстреп-выборки респондентов для всех типов
    groups, per_kind = {}, {}
    for name, kinds in KINDS.items():
        cols = np.isin(kind, kinds)
        per = x[:, cols].mean(1)
        per_kind[name] = per
        boot = per[idx].mean(1)
        groups[name] = {
            "pairs": int(cols.sum()),
            "correct": int(x[:, cols].sum()),
            "answers": int(x[:, cols].size),
            "accuracy_mean": round(float(per.mean()), 4),
            "ci95": [round(float(v), 4) for v in np.percentile(boot, [2.5, 97.5])],
            "min": round(float(per.min()), 4),
            "max": round(float(per.max()), 4),
            "t_test_vs_0.5_p": float(ttest_1samp(per, 0.5).pvalue) if n > 1 else None,
            "per_respondent": per.round(4).tolist(),
        }
    errors = (1 - x).sum(0).astype(int)
    by_letter: dict[str, list[int]] = {}
    for p, e in zip(pairs, errors):
        if p["kind"] != "control":
            s = by_letter.setdefault(p["char"], [0, 0])
            s[0] += int(e)
            s[1] += n
    return {
        "respondents": n,
        "groups": groups,
        "main_minus_control_paired_t_p": float(ttest_rel(per_kind["main"], per_kind["control"]).pvalue) if n > 1 else None,
        "same_minus_diff_paired_t_p": float(ttest_rel(per_kind["same"], per_kind["diff"]).pvalue) if n > 1 else None,
        "errors_by_pair": [{"i": i, "char": p["char"], "kind": p["kind"], "errors": int(e)} for i, (p, e) in enumerate(zip(pairs, errors))],
        "errors_by_letter_generated": {c: f"{e}/{t}" for c, (e, t) in sorted(by_letter.items(), key=lambda kv: -kv[1][0] / kv[1][1])},
        "note": "0.5 — стиль не узнаётся; выше — узнаётся. Нужно ≥ 10 респондентов, автор не участвует.",
    }


def plot(res: dict, path: Path, figsize: tuple[float, float] = (7.2, 4.2)) -> None:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    order = [("main", "все пары\nиз модели"), ("same", "та же\nкатегория"), ("diff", "другая\nкатегория"), ("control", "контроль:\nобе настоящие")]
    fig, ax = plt.subplots(figsize=figsize, dpi=200)
    rng = np.random.default_rng(1)
    for k, (key, label) in enumerate(order):
        g = res["groups"][key]
        color = "#2a5bd7" if key != "control" else "#888888"
        lo, hi = g["ci95"]
        pts = np.array(g["per_respondent"])
        ax.scatter(k - 0.12 + rng.uniform(-0.08, 0.08, len(pts)), pts, s=22, color=color, alpha=0.55, zorder=2)
        ax.errorbar(k + 0.12, g["accuracy_mean"], yerr=[[g["accuracy_mean"] - lo], [hi - g["accuracy_mean"]]],
                    fmt="D", ms=8, color=color, capsize=6, lw=2, zorder=3)
        ax.text(k, 1.02, f"{100 * g['accuracy_mean']:.1f}".replace(".", ",") + " %", ha="center", va="bottom", fontsize=12)
    ax.axhline(0.5, color="#c0392b", ls="--", lw=1.5)
    ax.text(-0.45, 0.51, "угадывание", color="#c0392b", ha="left", va="bottom", fontsize=11)
    ax.set_xlim(-0.5, len(order) - 0.5)
    ax.set_xticks(range(len(order)), [lbl for _, lbl in order], fontsize=11)
    ax.set_ylim(0.3, 1.1)
    ticks = [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]
    ax.set_yticks(ticks, [f"{t:.1f}".replace(".", ",") for t in ticks])
    ax.set_ylabel("доля верных ответов", fontsize=12)
    ax.tick_params(axis="y", labelsize=11)
    ax.spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("answers")
    ap.add_argument("--pairs", default="web/public/assets/blind.json")
    ap.add_argument("--out")
    ap.add_argument("--fig")
    a = ap.parse_args()
    blind = json.loads(Path(a.pairs).read_text(encoding="utf-8"))
    pairs, version = blind["pairs"], str(blind["version"])
    x, skipped = load_answers(a.answers, version, len(pairs))
    res = {"version": version, "skipped_other_versions": skipped, **summarize(x, pairs)}
    text = json.dumps(res, ensure_ascii=False, indent=2)
    print(text)
    if a.out:
        Path(a.out).write_text(text + "\n", encoding="utf-8")
    if a.fig:
        plot(res, Path(a.fig))


if __name__ == "__main__":
    main()
