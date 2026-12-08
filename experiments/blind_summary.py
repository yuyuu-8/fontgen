"""Сводка слепого теста: строки «fontgen-blind v1: 17/30; 1010…» от респондентов (по одной в файле).

Запуск:  python -m experiments.blind_summary answers.txt [--pairs web/public/assets/blind.json]
Доля верных ответов ≈ 50% — подделку не отличить; биномиальный тест против p = 0.5.
"""

from __future__ import annotations

import argparse
import json
import re

from scipy.stats import binomtest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("answers")
    ap.add_argument("--pairs", default="web/public/assets/blind.json")
    a = ap.parse_args()
    pairs = json.load(open(a.pairs, encoding="utf-8"))["pairs"]
    rows = [m.group(1) for line in open(a.answers, encoding="utf-8")
            if (m := re.search(r"fontgen-blind v1:.*?;\s*([01]+)", line))]
    hits = [int(b) for r in rows for b in r]
    uniq = [int(b) for r in rows for k, b in enumerate(r) if pairs[k]["unique"]]
    rest = [int(b) for r in rows for k, b in enumerate(r) if not pairs[k]["unique"]]
    res = {"respondents": len(rows), "answers": len(hits),
           "accuracy": sum(hits) / max(1, len(hits)),
           "p_value_vs_50": binomtest(sum(hits), len(hits), 0.5).pvalue if hits else None,
           "accuracy_unique": sum(uniq) / max(1, len(uniq)), "accuracy_other": sum(rest) / max(1, len(rest)),
           "per_respondent": [sum(map(int, r)) / len(r) for r in rows]}
    print(json.dumps(res, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
