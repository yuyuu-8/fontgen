"""Пространство стилей: что кодирует вектор стиля μ и можно ли из него рисовать «несуществующие» шрифты.

Запуск:  python -m experiments.style_map [--out reports/style_map.json] [--figdir reports/figures]
1. Категория шрифта (с засечками, без засечек, акцидентный, рукописный, моноширинный) по μ: k ближайших
   соседей (косинусная мера, k = 5) с исключением самого шрифта, по тестовым шрифтам; для сравнения — те же
   соседи по пикселям образцов A H O R S и доля самой частой категории. Категорий модель при обучении не видела.
2. Карта стилей (t-SNE по μ тестовых шрифтов) — та же, что в веб-демо.
3. Случайные стили: z ~ N(μ̄, Σ) по μ обучающих шрифтов; их буквы оценивает замороженный классификатор символов
   («судья»): доля узнанных букв — по сравнению со стилями настоящих тестовых шрифтов (буквы рисует модель);
   отдельно — z ~ N(0, I), априорное распределение VAE.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from fontgen.data.charsets import CHARSET, EVAL_REFS, ids
from fontgen.data.loaders import load_arrays
from fontgen.export_web import style_vectors, tsne_2d
from fontgen.models.cvae import FontCVAE
from fontgen.postprocess import sharpen
from fontgen.utils import CKPT_ROOT, PROJECT_ROOT, load_checkpoint

CAT_RU = {"SERIF": "с засечками", "SANS_SERIF": "без засечек", "DISPLAY": "акцидентный", "HANDWRITING": "рукописный",
          "MONOSPACE": "моноширинный"}
CAT_COLOR = {"SERIF": "#2a5bd7", "SANS_SERIF": "#1a9e77", "DISPLAY": "#e07b00", "HANDWRITING": "#c2185b",
             "MONOSPACE": "#7b3fb5"}


def load_model(name: str) -> FontCVAE:
    ck = load_checkpoint(CKPT_ROOT / name / "best.pt")
    m = FontCVAE(z_dim=ck["config"].get("z_dim", 128), inject_char=ck["config"].get("inject_char", False)).eval()
    m.load_state_dict(ck["state_dict"])
    return m


def knn_loo(x: np.ndarray, y: np.ndarray, k: int = 5) -> np.ndarray:
    """Точность k-NN (косинусная мера, голосование) с исключением самого объекта."""
    xn = x / np.linalg.norm(x, axis=1, keepdims=True)
    sim = xn @ xn.T
    np.fill_diagonal(sim, -np.inf)
    nb = np.argsort(-sim, axis=1)[:, :k]
    pred = [max(set(y[r]), key=lambda c: (list(y[r]).count(c), -list(y[r]).index(c))) for r in nb]
    return np.array(pred) == y  # верно ли угадана категория каждого шрифта


def boot_ci(hits: np.ndarray, n: int = 10000, seed: int = 0) -> list[float]:
    rng = np.random.default_rng(seed)
    m = hits[rng.integers(0, len(hits), (n, len(hits)))].mean(1)
    return [float(np.percentile(m, 2.5)), float(np.percentile(m, 97.5))]


@torch.no_grad()
def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", nargs="+", default=["cvae_base", "vaegan"])
    ap.add_argument("--n-random", type=int, default=200)
    ap.add_argument("--out", default=str(PROJECT_ROOT / "reports" / "style_map.json"))
    ap.add_argument("--figdir", default=str(PROJECT_ROOT / "reports" / "figures"))
    a = ap.parse_args()

    images, mask, df = load_arrays()
    ok = ~df.is_extra.astype(bool) & mask[np.ix_(df.font_id, ids(EVAL_REFS))].all(1)
    tr = df[ok & (df.split == "train")]
    te = df[ok & (df.split == "test")].sort_values("family")
    y = te.category.to_numpy()
    pix = images[te.font_id.to_numpy()][:, ids(EVAL_REFS)].reshape(len(te), -1).astype(np.float32) / 255
    vals, counts = np.unique(y, return_counts=True)
    res = {"test_fonts": len(te), "categories": {CAT_RU[v]: int(c) for v, c in zip(vals, counts)},
           "majority": float(counts.max() / counts.sum()), "knn_k": 5, "models": {}}
    hit_pix = knn_loo(pix, y)
    res["knn_pixels"] = float(hit_pix.mean())

    from fontgen.metrics import GlyphJudge

    judge = GlyphJudge(style_ckpt=None, style_cyr_ckpt=None)  # замороженный «судья» символов (двойники — один класс)
    letters = np.arange(len(CHARSET))
    for name in a.models:
        m = load_model(name)
        mu_te = style_vectors(m, images, te.font_id.to_numpy())
        mu_tr = style_vectors(m, images, tr.font_id.to_numpy())
        from scipy.stats import binomtest

        hit = knn_loo(mu_te, y)
        b, c = int((hit & ~hit_pix).sum()), int((~hit & hit_pix).sum())  # точный тест Макнемара
        r = {"knn_style": float(hit.mean()), "knn_style_vs_pixels": {"only_style": b, "only_pixels": c,
                                                                    "mcnemar_p": float(binomtest(b, b + c).pvalue)}}
        # случайные стили против стилей настоящих тестовых шрифтов: доля букв, которые узнаёт судья
        rng = np.random.default_rng(0)
        cov = np.cov(mu_tr.T) + 1e-4 * np.eye(mu_tr.shape[1])
        for kind, z in (("real_test_styles", mu_te),
                        ("random_styles", rng.multivariate_normal(mu_tr.mean(0), cov, a.n_random)),
                        ("prior_N01", rng.standard_normal((a.n_random, mu_tr.shape[1])))):
            zt = torch.from_numpy(z.astype(np.float32))
            imgs = sharpen(m.decode_many(zt, torch.from_numpy(letters).expand(len(z), -1))[:, :, 0]).numpy()
            per_font = [judge.char_accuracy(torch.from_numpy(imgs[i])[:, None], torch.from_numpy(letters))
                        for i in range(len(z))]
            r[kind] = {"n": len(z), "char_acc": float(np.mean(per_font)), "ci95": boot_ci(np.array(per_font))}
        res["models"][name] = r
        if name == "cvae_base":  # модель веб-демо: рисунки карты и случайных шрифтов
            plot_map(tsne_2d(mu_te), y, Path(a.figdir) / "style_map.png")
            plot_random(m, mu_tr, Path(a.figdir) / "random_fonts.png")
    Path(a.out).write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(res, ensure_ascii=False, indent=2))


def plot_map(xy: np.ndarray, y: np.ndarray, path: Path) -> None:
    import matplotlib.pyplot as plt

    fig, ax = plt.subplots(figsize=(6.4, 5.2))
    for c, col in CAT_COLOR.items():
        s = y == c
        ax.scatter(*xy[s].T, s=22, color=col, label=CAT_RU[c], edgecolors="white", linewidths=0.4)
    ax.invert_yaxis()  # как на странице: ось y вниз
    ax.set_xticks([]); ax.set_yticks([])
    for s in ax.spines.values():
        s.set_color("#cccccc")
    ax.legend(loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=3, frameon=False, fontsize=9)
    ax.set_title("Карта стилей тестовых шрифтов (t-SNE по векторам стиля)", fontsize=11)
    fig.tight_layout()
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, dpi=200)
    plt.close(fig)


@torch.no_grad()
def plot_random(m: FontCVAE, mu_tr: np.ndarray, path: Path, n: int = 6, chars: str = "AGRБДЖЛФЩЯ") -> None:
    import matplotlib.pyplot as plt

    rng = np.random.default_rng(7)
    z = rng.multivariate_normal(mu_tr.mean(0), np.cov(mu_tr.T), n).astype(np.float32)
    cid = torch.tensor([CHARSET.index(c) for c in chars])
    rows = [np.concatenate(list(sharpen(m.decode_many(torch.from_numpy(zz[None]), cid[None])[0, :, 0]).numpy()), 1)
            for zz in z]
    fig, ax = plt.subplots(figsize=(7.2, 0.72 * n))
    ax.imshow(1 - np.concatenate(rows, 0), cmap="gray", vmin=0, vmax=1)
    ax.set_xticks([]); ax.set_yticks([])
    ax.set_title("Шрифты, которых нет: случайные векторы стиля", fontsize=11)
    fig.tight_layout()
    fig.savefig(path, dpi=200)
    plt.close(fig)


if __name__ == "__main__":
    main()
