"""Эксперименты с RBM на глифах 28×28 и обучение набора RBM на все 61 символ.

Запуск: .venv/bin/python experiments/rbm.py [--part explore|train|all] [--root data/mini]
Графики — reports/figures/rbm_*.png, итоги — reports/rbm_results.json,
чекпойнт набора — checkpoints/rbm_all/best.pt (RBMGenerator.load(path)).

explore: ошибка реконструкции по эпохам, веса, влияние k (CD-1 / CD-10 / PCD) и числа скрытых нейронов.
train:   набор RBM на 61 символ (train-шрифты без is_extra), сэмплы всех букв, точность судьи,
         реконструкция зашумлённых глифов (расстояние Хэмминга до и после).
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch

from fontgen.data.charsets import CHARSET, CYRILLIC_IDS, LATIN_IDS, N_CHARS, ids
from fontgen.data.loaders import load_arrays
from fontgen.models.rbm import RBM, RBMGenerator, _upscale, glyphs_to_binary
from fontgen.utils import (
    CKPT_ROOT,
    LOG_ROOT,
    PROJECT_ROOT,
    CSVLogger,
    get_logger,
    load_config,
    seed_everything,
)
from fontgen.viz import glyph_grid, save_fig, tile

RESULTS = PROJECT_ROOT / "reports" / "rbm_results.json"


def get_judge(log):
    """Замороженный классификатор символов (если есть) — для точности на сгенерированных буквах."""
    ck = CKPT_ROOT / "judge_char_cnn" / "best.pt"
    if not ck.exists():
        log.warning("нет %s — точность символов не считается", ck)
        return None
    from fontgen.metrics import GlyphJudge

    return GlyphJudge(char_ckpt=ck, style_ckpt=None, style_cyr_ckpt=None, device="cpu")


def diversity(x: torch.Tensor) -> float:
    """Среднее попарное расстояние Хэмминга между бинаризованными сэмплами (доля пикселей)."""
    b = (x > 0.5).float()
    return float(torch.cdist(b, b, p=1).mean() / b.shape[1])


def judge_acc(judge, samples: torch.Tensor, size: int, char_id: int) -> float | None:
    if judge is None:
        return None
    return judge.char_accuracy(_upscale(samples, size), torch.full((len(samples),), char_id))


def train_fonts(df) -> np.ndarray:
    return df[(df.split == "train") & ~df["is_extra"].astype(bool)].font_id.to_numpy()


def load_results() -> dict:
    return json.loads(RESULTS.read_text(encoding="utf-8")) if RESULTS.exists() else {}


def save_results(res: dict) -> None:
    RESULTS.parent.mkdir(parents=True, exist_ok=True)
    RESULTS.write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")


# --- исследование ----------------------------------------------------------------------------------
def explore(cfg, images, mask, df, judge, log) -> dict:
    size, steps = cfg["size"], cfg["gibbs_steps"]
    tr = train_fonts(df)
    base_train = {k: v for k, v in cfg["train"].items()}
    out: dict = {"chars": cfg["explore_chars"], "variants": {}, "hidden": {}}
    chars = ids(cfg["explore_chars"])
    fig_r, axes_r = plt.subplots(1, len(chars), figsize=(5.2 * len(chars), 3.6), squeeze=False)
    rows_k, labels_k = [], []
    for ci, c in enumerate(chars):
        fs = tr[mask[tr, c]]
        data = glyphs_to_binary(images[fs, c], size, cfg["threshold"])
        ch = CHARSET[c]
        out["variants"][ch] = {"n_train": len(fs), "data_diversity": diversity(data[:500]),
                               "data_ink": float(data.mean())}
        # влияние k: CD-1, CD-10, PCD
        for name, kw in cfg["variants"].items():
            seed_everything(cfg["seed"])
            rbm = RBM(size * size, cfg["explore_hidden"], seed=cfg["seed"])
            params = {**base_train, **kw, "epochs": cfg["explore_epochs"]}
            t0 = time.time()
            hist = rbm.fit(data, seed=cfg["seed"], **params)
            dt = time.time() - t0
            g = torch.Generator().manual_seed(cfg["seed"])
            s = rbm.sample(cfg["n_samples"], steps, g, init=cfg["chain_init"])
            out["variants"][ch][name] = {
                "recon_error": [h["recon_error"] for h in hist], "recon_bits_final": hist[-1]["recon_bits"],
                "train_sec": dt, "judge_acc": judge_acc(judge, s, size, c), "diversity": diversity(s),
                "ink": float(s.mean()), "params": params,
            }
            axes_r[0, ci].plot(range(1, len(hist) + 1), [h["recon_error"] for h in hist], label=name)
            rows_k.append(s[:12].reshape(-1, size, size).numpy())
            labels_k.append(f"{ch}: {name}")
            log.info("%s %s: ошибка %.4f, %.1f с, судья %s, разнообразие %.3f (данные %.3f)", ch, name,
                     hist[-1]["recon_error"], dt, out["variants"][ch][name]["judge_acc"],
                     out["variants"][ch][name]["diversity"], out["variants"][ch]["data_diversity"])
            if ci == 0 and name == cfg["weights_variant"]:
                weights_figure(rbm, cfg, ch)
        axes_r[0, ci].set_title(f"«{ch}», {len(fs)} глифов, {cfg['explore_hidden']} скрытых")
        axes_r[0, ci].set_xlabel("эпоха"), axes_r[0, ci].set_ylabel("ошибка реконструкции (MSE)")
        axes_r[0, ci].set_yscale("log"), axes_r[0, ci].grid(alpha=0.3), axes_r[0, ci].legend(fontsize=8)
    fig_r.tight_layout()
    save_fig(fig_r, "rbm_recon_error.png")
    samples_rows_figure(rows_k, labels_k, size, f"Сэмплы после {steps} шагов Гиббса: влияние k (CD-1 / CD-10 / PCD)",
                        "rbm_k_comparison.png")

    # число скрытых нейронов — на первом символе, метод обучения как у итогового набора
    c = chars[0]
    ch = CHARSET[c]
    fs = tr[mask[tr, c]]
    data = glyphs_to_binary(images[fs, c], size, cfg["threshold"])
    fig, ax = plt.subplots(figsize=(5.5, 3.6))
    rows_h, labels_h = [], []
    for nh in cfg["hidden_sizes"]:
        seed_everything(cfg["seed"])
        rbm = RBM(size * size, nh, seed=cfg["seed"])
        params = {**base_train, "epochs": cfg["explore_epochs"]}
        t0 = time.time()
        hist = rbm.fit(data, seed=cfg["seed"], **params)
        dt = time.time() - t0
        g = torch.Generator().manual_seed(cfg["seed"])
        s = rbm.sample(cfg["n_samples"], steps, g, init=cfg["chain_init"])
        out["hidden"][str(nh)] = {"recon_error": [h["recon_error"] for h in hist], "train_sec": dt,
                                  "judge_acc": judge_acc(judge, s, size, c), "diversity": diversity(s)}
        ax.plot(range(1, len(hist) + 1), [h["recon_error"] for h in hist], label=f"{nh} скрытых")
        rows_h.append(s[:12].reshape(-1, size, size).numpy())
        labels_h.append(f"{nh} скрытых")
        log.info("скрытых %d: ошибка %.4f, %.1f с, судья %s", nh, hist[-1]["recon_error"], dt,
                 out["hidden"][str(nh)]["judge_acc"])
    ax.set_title(f"«{ch}»: число скрытых нейронов (PCD)"), ax.set_xlabel("эпоха")
    ax.set_ylabel("ошибка реконструкции (MSE)"), ax.set_yscale("log"), ax.grid(alpha=0.3), ax.legend(fontsize=8)
    fig.tight_layout()
    save_fig(fig, "rbm_hidden_recon.png")
    samples_rows_figure(rows_h, labels_h, size, f"«{ch}»: сэмплы при разном числе скрытых нейронов",
                        "rbm_hidden_samples.png")
    return out


def weights_figure(rbm: RBM, cfg, ch: str) -> None:
    size, n = cfg["size"], cfg["n_weight_images"]
    W = rbm.W.T[:n].reshape(-1, size, size).numpy()  # столбцы W — «рецептивные поля» скрытых нейронов
    ncol = 16
    nrow = int(np.ceil(n / ncol))
    fig, axes = plt.subplots(nrow, ncol, figsize=(ncol * 0.7, nrow * 0.75))
    for k, ax in enumerate(axes.flat):
        ax.axis("off")
        if k < len(W):
            lim = np.abs(W[k]).max()
            ax.imshow(W[k], cmap="RdBu_r", vmin=-lim, vmax=lim)
    fig.suptitle(f"«{ch}»: веса первых {n} скрытых нейронов (столбцы W, 28×28; красный > 0, синий < 0)", fontsize=10)
    fig.tight_layout()
    save_fig(fig, "rbm_weights.png")


def samples_rows_figure(rows: list[np.ndarray], labels: list[str], size: int, title: str, name: str) -> None:
    ncol = max(len(r) for r in rows)
    grid = np.zeros((len(rows), ncol, size, size), np.float32)
    for i, r in enumerate(rows):
        grid[i, : len(r)] = r
    fig, ax = plt.subplots(figsize=(ncol * 0.55 + 1.5, len(rows) * 0.55 + 0.8))
    ax.imshow(tile(grid.reshape(-1, size, size), len(rows), ncol, pad=2), cmap="gray", vmin=0, vmax=1)
    h = size + 2
    ax.set_xticks([])
    ax.set_yticks([2 + h * i + size / 2 for i in range(len(rows))], labels, fontsize=8)
    ax.set_title(title, fontsize=10)
    save_fig(fig, name)


# --- набор на все символы --------------------------------------------------------------------------
def train_all(cfg, images, mask, df, judge, log) -> dict:
    size = cfg["size"]
    tr = train_fonts(df)
    gen = RBMGenerator(n_hidden=cfg["n_hidden"], size=size, gibbs_steps=cfg["gibbs_steps"],
                       threshold=cfg["threshold"], chain_init=cfg["chain_init"], seed=cfg["seed"])
    csv = CSVLogger(LOG_ROOT / "rbm_all.csv")
    t0 = time.time()
    hists = gen.fit(images, mask, tr, cfg["train"], log=log.info)
    train_sec = time.time() - t0
    for c, h in hists.items():
        csv.log(char_id=c, char=CHARSET[c], n_train=int(mask[tr, c].sum()), recon_error=h[-1]["recon_error"],
                recon_bits=h[-1]["recon_bits"], sec=sum(r["time"] for r in h))
    ck = PROJECT_ROOT / cfg["checkpoint"]
    gen.save(ck, {k: v for k, v in cfg.items() if not k.startswith("_")},
             extra={"recon_error": {CHARSET[c]: h[-1]["recon_error"] for c, h in hists.items()},
                    "train_sec": train_sec})
    log.info("набор из %d RBM обучен за %.1f с → %s", len(hists), train_sec, ck)
    gen = RBMGenerator.load(ck)  # проверяем, что чекпойнт загружается

    out = {"train_sec": train_sec, "checkpoint": cfg["checkpoint"], "n_trained": int(gen.trained.sum()),
           "recon_error_final_mean": float(np.mean([h[-1]["recon_error"] for h in hists.values()])),
           "recon_bits_final_mean": float(np.mean([h[-1]["recon_bits"] for h in hists.values()])),
           "recon_error_first_epoch_mean": float(np.mean([h[0]["recon_error"] for h in hists.values()])),
           "recon_error_per_char": {CHARSET[c]: h[-1]["recon_error"] for c, h in hists.items()}}

    # сэмплы всех букв через протокол Generator
    n = cfg["samples_per_char"]
    tgt = torch.arange(N_CHARS).repeat(n, 1)  # [n, 61]: «шрифт» × символ
    dummy = torch.zeros(n, 1, 1, 64, 64)
    t1 = time.time()
    fake = gen.generate(dummy, torch.zeros(n, 1, dtype=torch.long), tgt)  # [n, 61, 1, 64, 64]
    out["generate_sec"] = time.time() - t1
    assert fake.shape == (n, N_CHARS, 1, 64, 64)
    glyph_grid(fake[:8, :, 0], col_chars=CHARSET,
               title=f"RBM: по 8 сэмплов каждой буквы ({cfg['gibbs_steps']} шагов Гиббса, 28×28 → 64×64)",
               name="rbm_samples.png")
    if judge is not None:
        correct = judge.char_correct(fake.reshape(-1, 1, 64, 64), tgt.reshape(-1)).reshape(n, N_CHARS).float()
        per = correct.mean(0)
        out["judge_acc"] = {"all": float(per.mean()), "latin": float(per[LATIN_IDS].mean()),
                            "cyrillic": float(per[CYRILLIC_IDS].mean()),
                            "per_char": {CHARSET[c]: float(per[c]) for c in range(N_CHARS)}}
        log.info("точность судьи на сэмплах: %s", {k: v for k, v in out["judge_acc"].items() if k != "per_char"})
    out["diversity_mean"] = float(np.mean([diversity(fake[:, c, 0].reshape(n, -1)) for c in range(N_CHARS)]))

    # реконструкция зашумлённых глифов (test-шрифты): расстояние Хэмминга до и после
    te = df[(df.split == "test") & ~df["is_extra"].astype(bool)].font_id.to_numpy()
    if len(te) == 0:
        te = df[df.split != "train"].font_id.to_numpy()
    rng = torch.Generator().manual_seed(cfg["seed"])
    out["denoise"] = {}
    show_clean, show_noisy, show_rec = [], [], []
    demo_chars = ids("AGRЖЯФДЩ")
    test_err = []
    for q in cfg["denoise_noise"]:
        before, after = [], []
        for c in range(N_CHARS):
            fs = te[mask[te, c]]
            if len(fs) == 0:
                continue
            v = glyphs_to_binary(images[fs, c], size, cfg["threshold"])
            flip = (torch.rand(v.shape, generator=rng) < q).float()
            noisy = (v + flip) % 2
            rec = (gen.rbms[c].reconstruct(noisy, cfg["denoise_steps"]) > 0.5).float()
            before.append((noisy != v).float().sum(1))
            after.append((rec != v).float().sum(1))
            if q == cfg["denoise_noise"][0]:
                test_err.append(float(((v - gen.rbms[c].reconstruct(v, 1)) ** 2).mean()))
            if q == 0.1 and c in demo_chars:
                show_clean.append(v[0]), show_noisy.append(noisy[0]), show_rec.append(rec[0])
        b, a = torch.cat(before), torch.cat(after)
        out["denoise"][str(q)] = {"hamming_before": float(b.mean()), "hamming_after": float(a.mean()),
                                  "hamming_after_median": float(a.median()), "n_glyphs": len(b)}
        log.info("шум %.2f: Хэмминг %.1f → %.1f пикселей из %d", q, b.mean(), a.mean(), size * size)
    out["recon_error_test_mean"] = float(np.mean(test_err))
    if show_clean:
        grid = torch.stack([torch.stack(show_clean), torch.stack(show_noisy), torch.stack(show_rec)], 1)
        k = len(show_clean)
        fig, ax = plt.subplots(figsize=(3.2, k * 0.75 + 0.8))
        ax.imshow(tile(grid.reshape(-1, size, size), k, 3, pad=2), cmap="gray", vmin=0, vmax=1)
        h = size + 2
        ax.set_xticks([2 + h * i + size / 2 for i in range(3)], ["чистый", "шум 10%", "RBM"], fontsize=8)
        ax.xaxis.tick_top()
        d = out["denoise"].get("0.1", {})
        ax.set_yticks([])
        ax.set_title(f"Очистка от шума (test): Хэмминг {d.get('hamming_before', 0):.0f} → "
                     f"{d.get('hamming_after', 0):.0f} пикс.", fontsize=9, pad=18)
        save_fig(fig, "rbm_denoise.png")
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="rbm.yaml")
    ap.add_argument("--root", default=None)
    ap.add_argument("--part", default="all", choices=["explore", "train", "all"])
    args = ap.parse_args()
    cfg = load_config(args.config)
    if args.root:
        cfg["root"] = args.root
    torch.set_num_threads(cfg["num_threads"])
    seed_everything(cfg["seed"])
    log = get_logger("rbm", LOG_ROOT / "rbm.log")
    root = Path(cfg["root"])
    if not root.is_absolute():
        root = PROJECT_ROOT / root
    images, mask, df = load_arrays(str(root))
    judge = get_judge(log)
    res = load_results()
    res["config"] = {k: v for k, v in cfg.items() if not k.startswith("_")}
    if args.part in ("explore", "all"):
        res["explore"] = explore(cfg, images, mask, df, judge, log)
        save_results(res)
    if args.part in ("train", "all"):
        res["all_chars"] = train_all(cfg, images, mask, df, judge, log)
        save_results(res)
    log.info("готово → %s", RESULTS)


if __name__ == "__main__":
    main()
