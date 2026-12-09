"""Сводка слепого теста переноса стиля: строки «fontgen-blind <версия>: 17/30; 1010…» (по одной в файле).
1 — респондент выбрал букву, сгенерированную по образцам этого шрифта (или настоящую — в контроле).

Запуск:  python -m experiments.blind_summary answers.txt [--pairs web/public/assets/blind.json]
Единица анализа — респондент (ответы одного человека не независимы): доля верных по каждому, t-тест
против 0.5 и бутстреп-интервал по респондентам. ≈ 50% — подделку не отличить.
"""

from __future__ import annotations

import argparse
import json
import re

import numpy as np
from scipy.stats import ttest_1samp


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("answers")
    ap.add_argument("--pairs", default="web/public/assets/blind.json")
    a = ap.parse_args()
    blind = json.load(open(a.pairs, encoding="utf-8"))
    pairs, version = blind["pairs"], str(blind["version"])
    rows, skipped = [], 0
    for line in open(a.answers, encoding="utf-8"):
        m = re.search(r"fontgen-blind (\S+):.*?;\s*([01]+)", line)
        if not m:
            continue
        if m.group(1) != version or len(m.group(2)) != len(pairs):
            skipped += 1  # ответы на другой набор пар
            continue
        rows.append([int(b) for b in m.group(2)])
    if not rows:
        raise SystemExit(f"нет ответов для версии {version} (пропущено чужих: {skipped})")
    x = np.array(rows, dtype=float)
    per = x.mean(1)
    rng = np.random.default_rng(0)
    boot = [per[rng.integers(0, len(per), len(per))].mean() for _ in range(5000)]
    groups = np.array([f'{p.get("kind", "all")}' for p in pairs] if "kind" in pairs[0] else [p.get("group", "all") for p in pairs])
    by_group = {}
    for g in sorted(set(groups)):
        pg = x[:, groups == g].mean(1)
        by_group[g] = {"pairs": int((groups == g).sum()), "accuracy_mean": float(pg.mean()),
                       "t_test_vs_0.5_p": float(ttest_1samp(pg, 0.5).pvalue) if len(pg) > 1 else None}
    res = {"version": version, "by_group": by_group,
           "primary": "same + diff (обе буквы от модели) — виден ли перенос стиля (>0.5); same — трудные пары (та же категория); control — обе настоящие, потолок", "respondents": len(per), "skipped_other_versions": skipped,
           "accuracy_mean": float(per.mean()), "ci95": [float(np.percentile(boot, 2.5)), float(np.percentile(boot, 97.5))],
           "t_test_vs_0.5_p": float(ttest_1samp(per, 0.5).pvalue) if len(per) > 1 else None,
           "accuracy_main": float(x[:, np.isin(groups, ["same", "diff"])].mean()) if "kind" in pairs[0] else None,
           "per_respondent": per.round(3).tolist(),
           "note": "0.5 — стиль не узнаётся; выше — узнаётся. Нужно ≥ 10 респондентов, автор не участвует."}
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
