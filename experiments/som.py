"""Карта Кохонена (SOM) шрифтов.

Запуск: .venv/bin/python experiments/som.py [--config configs/som.yaml] [--root data/mini] [--features pixels]
Графики — reports/figures/som_*.png, итоги — reports/som_results.json.

Для каждого вида признаков (pixels — глифы ABEGOQRS 16×16 → PCA 64; style — μ условного VAE по A H O R S):
(1) карта 15×15: в ячейке — слово «AB» (или «ШРИФТ» для шрифтов с кириллицей), набранное шрифтом,
    ближайшим к весам нейрона; цвет ячейки — категория этого шрифта;
(2) U-матрица с положениями шрифтов и плотности категорий на карте;
(3) снимки решётки в плоскости двух главных компонент данных по ходу обучения;
(4) ошибка квантования и топографическая ошибка по эпохам и в зависимости от размера сетки;
(5) насколько карта разделяет категории: чистота нейронов и точность классификации по соседям на карте
    в сравнении со случайной перестановкой меток.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.collections import LineCollection
from matplotlib.patches import Patch
from PIL import Image

from fontgen.data.charsets import CATEGORIES, CHAR_ID
from fontgen.data.loaders import load_arrays
from fontgen.models.som import SOM, font_features
from fontgen.utils import PROJECT_ROOT, get_logger, load_config, seed_everything
from fontgen.viz import save_fig

log = get_logger("som")
CAT_RU = {"SERIF": "с засечками", "SANS_SERIF": "без засечек", "DISPLAY": "декоративные",
          "HANDWRITING": "рукописные", "MONOSPACE": "моноширинные"}
CAT_COLOR = {"SERIF": "#4C72B0", "SANS_SERIF": "#DD8452", "DISPLAY": "#55A868", "HANDWRITING": "#C44E52",
             "MONOSPACE": "#8172B3"}
KIND_RU = {"pixels": "пиксели ABEGOQRS → PCA 64", "style": "стиль: μ условного VAE (A H O R S)"}


def _rgb(hex_color: str) -> np.ndarray:
    return np.array([int(hex_color[i:i + 2], 16) for i in (1, 3, 5)], float) / 255


def make_som(cfg, dim: int, size: int | None = None) -> SOM:
    rows, cols = (size, size) if size else (cfg["rows"], cfg["cols"])
    s0 = cfg["sigma"][0] * max(rows, cols) / 15 if size else cfg["sigma"][0]
    return SOM(rows, cols, dim, topology=cfg["topology"], lr=tuple(cfg["lr"]),
               sigma=(s0, cfg["sigma"][1]), seed=cfg["seed"])


# --- слово, набранное шрифтом ------------------------------------------------------------------
def word_image(images, mask, f: int, word: str, h: int = 64, w: int = 170, gap: int = 3) -> np.ndarray:
    """Склеивает глифы word шрифта f (обрезая пустые столбцы) и вписывает в поле h × w. [h, w] в [0, 1]."""
    parts = []
    for ch in word:
        g = images[f, CHAR_ID[ch]].astype(np.float32) / 255
        cols = np.flatnonzero(g.max(0) > 0.05)
        if len(cols):
            parts.append(g[:, cols[0]:cols[-1] + 1])
            parts.append(np.zeros((64, gap), np.float32))
    img = np.concatenate(parts[:-1], 1) if parts else np.zeros((64, 8), np.float32)
    scale = min(1.0, (w - 6) / img.shape[1], (h - 4) / img.shape[0])
    if scale < 1.0:
        nw, nh = max(1, round(img.shape[1] * scale)), max(1, round(img.shape[0] * scale))
        img = np.asarray(Image.fromarray((img * 255).astype(np.uint8)).resize((nw, nh), Image.LANCZOS)) / 255
    out = np.zeros((h, w), np.float32)
    y0, x0 = (h - img.shape[0]) // 2, (w - img.shape[1]) // 2
    out[y0:y0 + img.shape[0], x0:x0 + img.shape[1]] = img
    return out


def choose_word(mask, f: int, has_cyr: bool, cfg) -> str:
    cands = ([cfg["word_cyr"]] if has_cyr else []) + list(cfg["word_lat"])
    for wd in cands:
        if all(mask[f, CHAR_ID[c]] for c in wd):
            return wd
    return "".join(c for c in "AHORS" if mask[f, CHAR_ID[c]])[:2] or "A"


def representatives(W: np.ndarray, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Шрифт-представитель каждого нейрона: ближайший к весам среди шрифтов, для которых нейрон — BMU;
    у нейрона без попаданий — просто ближайший шрифт. → (индексы [N], есть ли попадания [N])."""
    d2 = (W ** 2).sum(1)[:, None] - 2 * W @ X.T + (X ** 2).sum(1)[None]  # [N, n]
    bmu = d2.argmin(0)
    own = np.zeros_like(d2, dtype=bool)
    own[bmu, np.arange(len(X))] = True
    hit = own.any(1)
    rep = np.where(hit, np.where(own, d2, np.inf).argmin(1), d2.argmin(1))
    return rep, hit


# --- графики -----------------------------------------------------------------------------------
def plot_word_map(som: SOM, X, meta, images, mask, cfg, title: str, name: str, hits=None):
    """Главная картинка: в каждой ячейке — слово, набранное ближайшим к нейрону шрифтом (среди шрифтов,
    попавших в этот нейрон; ячейки нейронов без попаданий бледнее, в них — ближайший шрифт вообще)."""
    near, _ = representatives(som.weights, X)
    ch, cw, pad = 64, 170, 4
    H, W = som.rows * (ch + pad) + pad, som.cols * (cw + pad) + pad
    canvas = np.ones((H, W, 3), np.float32)
    has_cyr = meta["has_cyrillic"].to_numpy(bool)
    words = []
    for k in range(som.n_units):
        i, j = divmod(k, som.cols)
        fi = near[k]
        f = int(meta.font_id.iloc[fi])
        wd = choose_word(mask, f, has_cyr[fi], cfg)
        words.append(wd)
        a = word_image(images, mask, f, wd, ch, cw)[..., None]
        bg = 0.55 * _rgb(CAT_COLOR[meta.category.iloc[fi]]) + 0.45  # пастельный цвет категории
        if hits is not None and hits.ravel()[k] == 0:
            bg = 0.25 * bg + 0.75  # нейрон без попаданий — бледнее
        cell = bg[None, None] * (1 - a)  # штрих чёрный
        y0, x0 = pad + i * (ch + pad), pad + j * (cw + pad)
        canvas[y0:y0 + ch, x0:x0 + cw] = cell
    fig, ax = plt.subplots(figsize=(W / 95, H / 95 + 0.9))
    ax.imshow(canvas, interpolation="lanczos")
    ax.set_xticks([pad + j * (cw + pad) + cw / 2 for j in range(som.cols)], range(som.cols), fontsize=7)
    ax.set_yticks([pad + i * (ch + pad) + ch / 2 for i in range(som.rows)], range(som.rows), fontsize=7)
    handles = [Patch(color=0.55 * _rgb(CAT_COLOR[c]) + 0.45, label=CAT_RU[c]) for c in CATEGORIES]
    ax.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, -0.02), ncol=5, fontsize=11,
              frameon=False)
    ax.set_title(title, fontsize=14)
    save_fig(fig, name)
    return near, words


def plot_umatrix(som: SOM, X, cats, title: str, name: str, rng):
    u = som.u_matrix()
    rc = som.bmu_rc(X).astype(float) + rng.uniform(-0.3, 0.3, size=(len(X), 2))
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    im = axes[0].imshow(u, cmap="bone_r")
    fig.colorbar(im, ax=axes[0], fraction=0.046, label="ср. расстояние до соседей")
    axes[0].set_title("U-матрица (тёмное — границы кластеров)")
    axes[1].imshow(u, cmap="Greys", alpha=0.5)
    for c in CATEGORIES:
        m = cats == c
        axes[1].scatter(rc[m, 1], rc[m, 0], s=7, color=CAT_COLOR[c], label=f"{CAT_RU[c]} ({m.sum()})", alpha=0.8)
    axes[1].set_title("Шрифты в своих BMU (с небольшим разбросом)")
    axes[1].legend(fontsize=8, loc="upper left", bbox_to_anchor=(1.01, 1))
    for ax in axes:
        ax.set_xlabel("столбец"), ax.set_ylabel("строка")
    fig.suptitle(title)
    fig.tight_layout()
    return save_fig(fig, name)


def plot_category_density(som: SOM, X, cats, title: str, name: str):
    k = som.bmu(X)
    fig, axes = plt.subplots(1, len(CATEGORIES), figsize=(3.1 * len(CATEGORIES), 3.4))
    for ax, c in zip(axes, CATEGORIES):
        hm = np.bincount(k[cats == c], minlength=som.n_units).reshape(som.rows, som.cols)
        ax.imshow(hm, cmap="magma_r")
        ax.set_title(f"{CAT_RU[c]} ({(cats == c).sum()})", color=CAT_COLOR[c], fontsize=10)
        ax.set_xticks([]), ax.set_yticks([])
    fig.suptitle(title + ": где на карте шрифты каждой категории (число шрифтов в нейроне)")
    fig.tight_layout()
    return save_fig(fig, name)


def plot_snapshots(som: SOM, X, cats, title: str, name: str):
    """Верхний ряд — решётка в плоскости двух главных компонент данных; нижний — категория шрифта,
    ближайшего к весам каждого нейрона (видно, как из «каши» складываются области категорий)."""
    mean = X.mean(0)
    _, _, vt = np.linalg.svd(X - mean, full_matrices=False)
    proj = lambda A: (A - mean) @ vt[:2].T
    P = proj(X)
    eps = sorted(som.snapshots)
    fig, axes = plt.subplots(2, len(eps), figsize=(3.6 * len(eps), 7.4))
    axes = axes.reshape(2, -1)
    lim = np.percentile(np.abs(P), 99.5, axis=0) * 1.15
    cat_rgb = np.stack([_rgb(CAT_COLOR[c]) for c in CATEGORIES])
    ci = np.array([CATEGORIES.index(c) for c in cats])
    for col, ep in enumerate(eps):
        ax = axes[0, col]
        for c in CATEGORIES:
            m = cats == c
            ax.scatter(P[m, 0], P[m, 1], s=3, color=CAT_COLOR[c], alpha=0.35)
        W = som.snapshots[ep]
        G = proj(W).reshape(som.rows, som.cols, 2)
        segs = [G[i] for i in range(som.rows)] + [G[:, j] for j in range(som.cols)]
        ax.add_collection(LineCollection(segs, colors="k", linewidths=0.6))
        ax.scatter(G[..., 0].ravel(), G[..., 1].ravel(), s=4, color="k")
        ax.set_xlim(-lim[0], lim[0]), ax.set_ylim(-lim[1], lim[1])
        ax.set_title("инициализация (PCA)" if ep == 0 else f"после эпохи {ep}", fontsize=10)
        ax.set_xticks([]), ax.set_yticks([])
        near, _ = representatives(W, X)
        axes[1, col].imshow(cat_rgb[ci[near]].reshape(som.rows, som.cols, 3))
        axes[1, col].set_xticks([]), axes[1, col].set_yticks([])
        axes[1, col].set_title(f"различных шрифтов-прототипов: {len(np.unique(near))}", fontsize=8)
    axes[0, 0].set_ylabel("решётка в плоскости PC1–PC2")
    axes[1, 0].set_ylabel("категория шрифта-представителя")
    handles = [Patch(color=CAT_COLOR[c], label=CAT_RU[c]) for c in CATEGORIES]
    fig.legend(handles=handles, loc="lower center", ncol=5, fontsize=9, frameon=False)
    fig.suptitle(title + ": снимки решётки по ходу обучения", fontsize=11)
    fig.tight_layout(rect=(0, 0.04, 1, 1))
    return save_fig(fig, name)


def plot_training(som: SOM, title: str, name: str):
    h = som.history
    fig, axes = plt.subplots(1, 2, figsize=(11, 3.8))
    axes[0].plot(h["epoch"], h["qe"], "o-", ms=3, label="ошибка квантования")
    axes[0].set_xlabel("эпоха"), axes[0].set_ylabel("QE = ср. ‖x − w_BMU‖")
    ax2 = axes[0].twinx()
    ax2.plot(h["epoch"], h["te"], "s-", ms=3, color="#C44E52", label="топографическая ошибка")
    ax2.set_ylabel("TE (доля)", color="#C44E52")
    axes[0].set_title("Ошибки по ходу обучения")
    axes[0].grid(alpha=0.3)
    axes[1].plot(h["epoch"], h["lr"], label="η(t)")
    axes[1].plot(h["epoch"], h["sigma"], label="σ(t)")
    axes[1].set_yscale("log"), axes[1].set_xlabel("эпоха"), axes[1].legend(), axes[1].grid(alpha=0.3, which="both")
    axes[1].set_title("Экспоненциальное расписание")
    fig.suptitle(title)
    fig.tight_layout()
    return save_fig(fig, name)


def plot_grid_sizes(sizes, qe, te, title: str, name: str):
    fig, ax = plt.subplots(figsize=(6, 3.8))
    ax.plot(sizes, qe, "o-", label="ошибка квантования")
    ax.set_xlabel("размер сетки n (n × n нейронов)"), ax.set_ylabel("QE")
    ax2 = ax.twinx()
    ax2.plot(sizes, te, "s--", color="#C44E52", label="топографическая ошибка")
    ax2.set_ylabel("TE (доля)", color="#C44E52")
    ax.set_xticks(sizes)
    ax.grid(alpha=0.3)
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax2.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, fontsize=8)
    ax.set_title(title, fontsize=10)
    return save_fig(fig, name)


# --- разделение категорий ----------------------------------------------------------------------
def category_separation(som: SOM, X, cats, n_shuffles: int, rng) -> dict:
    """purity — доля шрифтов, чья категория совпадает с самой частой категорией их нейрона;
    knn_acc — точность предсказания категории шрифта большинством других шрифтов в его нейроне и
    соседних нейронах (сам шрифт исключён); базовые уровни — те же величины при перемешанных метках."""
    k = som.bmu(X)
    ci = np.array([CATEGORIES.index(c) for c in cats])
    nc = len(CATEGORIES)

    def stats(lbl):
        cnt = np.zeros((som.n_units, nc))
        np.add.at(cnt, (k, lbl), 1)
        purity = cnt.max(1).sum() / len(lbl)
        area = cnt + som.neighbors.astype(float) @ cnt  # нейрон + соседи
        votes = area[k].copy()
        votes[np.arange(len(lbl)), lbl] -= 1  # исключаем сам шрифт
        acc = float((votes.argmax(1) == lbl).mean())
        return float(purity), acc

    pur, acc = stats(ci)
    sh = np.array([stats(rng.permutation(ci)) for _ in range(n_shuffles)])
    major = float(np.bincount(ci).max() / len(ci))
    per_cat = {}
    cnt = np.zeros((som.n_units, nc))
    np.add.at(cnt, (k, ci), 1)
    area = cnt + som.neighbors.astype(float) @ cnt
    votes = area[k].copy()
    votes[np.arange(len(ci)), ci] -= 1
    pred = votes.argmax(1)
    for j, c in enumerate(CATEGORIES):
        m = ci == j
        if m.any():
            per_cat[c] = {"n": int(m.sum()), "recall": float((pred[m] == j).mean())}
    return {"purity": pur, "purity_shuffled": float(sh[:, 0].mean()), "knn_acc": acc,
            "knn_acc_shuffled": float(sh[:, 1].mean()), "majority_class_acc": major, "per_category": per_cat,
            "occupied_units": int((np.bincount(k, minlength=som.n_units) > 0).sum())}


# --- один вид признаков ------------------------------------------------------------------------
def run_kind(kind: str, cfg, root: Path, images, mask, suffix: str) -> dict:
    t0 = time.time()
    ckpt = cfg.get("style_ckpt")
    ckpt = (PROJECT_ROOT / ckpt) if ckpt and not Path(ckpt).is_absolute() else ckpt
    feats = font_features(kind, root=root, n_components=cfg["n_components"], ckpt=ckpt, seed=cfg["seed"])
    X, meta = feats["X"], feats["meta"]
    cats = meta.category.to_numpy()
    rng = np.random.default_rng(cfg["seed"])
    log.info("[%s] шрифтов %d, размерность %d", kind, *X.shape)
    title = f"Карта Кохонена {cfg['rows']}×{cfg['cols']} — {KIND_RU[kind]}"

    som = make_som(cfg, X.shape[1]).init_pca(X, scale=cfg["init_scale"])
    som.train(X, epochs=cfg["epochs"], snapshot_epochs=cfg["snapshot_epochs"])
    qe, te = som.history["qe"][-1], som.history["te"][-1]
    log.info("[%s] %d×%d: QE %.4f, TE %.4f (%.0f с)", kind, som.rows, som.cols, qe, te, time.time() - t0)
    hits = som.hit_map(X)
    near, words = plot_word_map(som, X, meta, images, mask, cfg, title, f"som_map{suffix}.png", hits=hits)
    plot_umatrix(som, X, cats, title, f"som_umatrix{suffix}.png", rng)
    plot_category_density(som, X, cats, title, f"som_categories{suffix}.png")
    plot_snapshots(som, X, cats, title, f"som_snapshots{suffix}.png")
    plot_training(som, title, f"som_training{suffix}.png")
    sep = category_separation(som, X, cats, cfg["n_shuffles"], rng)
    log.info("[%s] чистота нейронов %.3f (перемешано %.3f), точность по соседям %.3f (перемешано %.3f, "
             "самый частый класс %.3f)", kind, sep["purity"], sep["purity_shuffled"], sep["knn_acc"],
             sep["knn_acc_shuffled"], sep["majority_class_acc"])

    sizes, qes, tes = [], [], []
    for n in cfg["grid_sizes"]:
        s = make_som(cfg, X.shape[1], size=n).init_pca(X, scale=cfg["init_scale"])
        s.train(X, epochs=cfg["epochs"], log=False)
        sizes.append(n)
        qes.append(s.quantization_error(X))
        tes.append(s.topographic_error(X))
        log.info("[%s] сетка %d×%d: QE %.4f, TE %.4f", kind, n, n, qes[-1], tes[-1])
    plot_grid_sizes(sizes, qes, tes, f"{KIND_RU[kind]}: ошибки от размера сетки ({cfg['epochs']} эпох)",
                    f"som_grid_size{suffix}.png")

    cell = [{"row": k // som.cols, "col": k % som.cols, "font_id": int(meta.font_id.iloc[near[k]]),
             "family": str(meta.family.iloc[near[k]]), "category": str(cats[near[k]]), "word": words[k],
             "hits": int(hits.ravel()[k])} for k in range(som.n_units)]
    return {
        "features": feats["info"],
        "grid": [som.rows, som.cols], "topology": som.topology, "epochs": cfg["epochs"],
        "quantization_error": qe, "topographic_error": te,
        "init_quantization_error": som.history["qe"][0],
        "history": {k: [float(x) for x in v] for k, v in som.history.items()},
        "grid_sizes": {str(n): {"qe": q, "te": t} for n, q, t in zip(sizes, qes, tes)},
        "category_separation": sep,
        "u_matrix_mean": float(som.u_matrix().mean()),
        "cells": cell,
        "seconds": round(time.time() - t0, 1),
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="configs/som.yaml")
    ap.add_argument("--root", default=None)
    ap.add_argument("--features", nargs="*", default=None, help="pixels и/или style")
    ap.add_argument("--quick", action="store_true", help="мало эпох — для отладки")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.root:
        cfg["root"] = args.root
    if args.features:
        cfg["features"] = args.features
    if args.quick:
        cfg.update(epochs=5, snapshot_epochs=[0, 1, 5], grid_sizes=[4, 6], rows=6, cols=6, n_shuffles=3,
                   n_components=16)
    seed_everything(cfg["seed"])
    root = Path(cfg["root"])
    root = root if root.is_absolute() else PROJECT_ROOT / root
    images, mask, _ = load_arrays(root)
    out = Path(args.out) if args.out else PROJECT_ROOT / "reports" / "som_results.json"
    results = json.loads(out.read_text(encoding="utf-8")) if out.exists() else {}
    results["config"] = {k: v for k, v in cfg.items() if not k.startswith("_")}
    for kind in cfg["features"]:
        suffix = ("_quick" if args.quick else "") + ("" if kind == "pixels" else f"_{kind}")
        try:
            results[kind] = run_kind(kind, cfg, root, images, mask, suffix)
        except FileNotFoundError as e:
            log.warning("[%s] пропущено: %s", kind, e)
            results[kind] = {"skipped": str(e)}
    results["notes"] = {
        "word": "в датасете только заглавные буквы, поэтому в ячейках «AB» вместо «Ab»; «ШРИФТ» — для шрифтов "
                "с кириллицей",
        "topographic_error": "соседи на прямоугольной сетке — 8 окружающих клеток (как в MiniSom)",
        "sigma_for_other_sizes": "σ₀ = 7 · n / 15 для сетки n × n",
        "cell_font": "в ячейке — ближайший к весам нейрона шрифт среди тех, для кого нейрон — BMU; для нейронов "
                     "без попаданий (бледные ячейки) — ближайший шрифт вообще",
        "training": "онлайн-обучение по одному примеру, η и σ убывают экспоненциально по итерациям",
    }
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("готово: %s", out)


if __name__ == "__main__":
    main()
