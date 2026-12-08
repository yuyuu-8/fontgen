"""Шумоподавляющий автокодировщик (ТЗ, модуль 2): обучение, сравнение с обычным AE, латентные размерности, t-SNE.

Запуск:  python -m fontgen.train_dae configs/dae.yaml [--fast]
Обученный энкодер (latent 64) можно использовать для инициализации энкодера стиля условного VAE.
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn.functional as F
import yaml
from torch.utils.data import DataLoader

from fontgen.data.loaders import GlyphDataset, worker_init_fn
from fontgen.models.autoencoder import DenoisingAE, add_noise
from fontgen.utils import (CKPT_ROOT, DATA_ROOT, FIG_ROOT, LOG_ROOT, CSVLogger, get_device, get_logger, load_config,
                           save_checkpoint, seed_everything)

NOISES = ("gauss", "sp", "erase", "blur")


def noisy(x: torch.Tensor, gen: torch.Generator | None = None) -> torch.Tensor:
    """Каждому изображению батча — случайный тип шума из ТЗ."""
    kinds = torch.randint(0, len(NOISES), (x.shape[0],), generator=gen)
    out = x.clone()
    for k, name in enumerate(NOISES):
        sel = kinds == k
        if sel.any():
            out[sel] = add_noise(x[sel], name)
    return out


def train_one(cfg, latent: int, denoise: bool, log, tag: str):
    device = get_device(cfg.get("device"))
    root = cfg.get("data_root") or DATA_ROOT / "processed" / "v1"
    ds = GlyphDataset(root, "train", augment=False)
    dl = DataLoader(ds, batch_size=cfg["batch_size"], shuffle=True, num_workers=cfg["num_workers"],
                    worker_init_fn=worker_init_fn, persistent_workers=cfg["num_workers"] > 0, drop_last=True)
    model = DenoisingAE(latent).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    csv = CSVLogger(LOG_ROOT / "runs" / f"dae_{tag}.csv")
    csv.rows = []
    for ep in range(1, cfg["epochs"] + 1):
        model.train()
        t0, tot, n = time.time(), 0.0, 0
        for x, _, _ in dl:
            x = x.to(device)
            inp = noisy(x) if denoise else x
            loss = F.binary_cross_entropy_with_logits(model(inp), x)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(x)
            n += len(x)
        csv.log(epoch=ep, bce_train=tot / n, sec=round(time.time() - t0, 1))
        log.info("%s эпоха %d: BCE %.4f (%.0f с)", tag, ep, tot / n, time.time() - t0)
    save_checkpoint(CKPT_ROOT / "dae" / f"{tag}.pt", model, {**cfg, "latent": latent, "denoise": denoise}, epoch=ep)
    return model


@torch.no_grad()
def evaluate(model, cfg, device, n=2000, seed=0):
    """BCE и L1 восстановления чистого глифа по зашумлённому входу на val, по типам шума."""
    root = cfg.get("data_root") or DATA_ROOT / "processed" / "v1"
    ds = GlyphDataset(root, "val")
    idx = np.random.default_rng(seed).choice(len(ds), min(n, len(ds)), replace=False)
    x = torch.stack([ds[i][0] for i in idx]).to(device)
    model.eval()
    torch.manual_seed(seed)
    res = {}
    for name in ("clean",) + NOISES:
        inp = x if name == "clean" else add_noise(x, name)
        out = torch.sigmoid(model(inp))
        res[name] = {"l1": float((out - x).abs().mean()), "bce": float(F.binary_cross_entropy(out.clamp(1e-6, 1 - 1e-6), x))}
    return res


@torch.no_grad()
def figures(model, cfg, device):
    import matplotlib.pyplot as plt
    from sklearn.manifold import TSNE

    from fontgen.data.charsets import CHARSET, VISUAL_CLASS
    from fontgen.viz import save_fig, tile

    root = cfg.get("data_root") or DATA_ROOT / "processed" / "v1"
    ds = GlyphDataset(root, "val")
    rng = np.random.default_rng(0)
    idx = rng.choice(len(ds), 8, replace=False)
    x = torch.stack([ds[i][0] for i in idx]).to(device)
    model.eval()
    rows = []
    for name in NOISES:
        inp = add_noise(x, name)
        rows += [inp.cpu(), torch.sigmoid(model(inp)).cpu()]
    fig, ax = plt.subplots(figsize=(8, 8))
    ax.imshow(tile(torch.cat([x.cpu()] + rows)[:, 0], 9, 8), cmap="gray")
    ax.set_yticks([35 + 66 * i for i in range(9)],
                  ["оригинал"] + [f"{a} {b}" for a in ("гаусс", "соль-перец", "стирание", "размытие") for b in ("шум", "→ восст.")])
    ax.set_xticks([])
    ax.set_title("Шумоподавляющий автокодировщик (denoising autoencoder): шум → восстановление")
    save_fig(fig, "dae_denoise_examples.png")

    # t-SNE латентных векторов
    idx = rng.choice(len(ds), min(3000, len(ds)), replace=False)
    xs = torch.stack([ds[i][0] for i in idx]).to(device)
    chars = np.array([ds[i][1] for i in idx])
    fonts = np.array([ds[i][2] for i in idx])
    z = torch.cat([model.encode(xs[i:i + 512]) for i in range(0, len(xs), 512)]).cpu().numpy()
    emb = TSNE(n_components=2, init="pca", random_state=0, perplexity=30).fit_transform(z)
    cats = ds.df.set_index("font_id").loc[fonts, "category"].to_numpy()
    fig, axes = plt.subplots(1, 2, figsize=(13, 6))
    vc = np.array(VISUAL_CLASS)[chars]
    axes[0].scatter(emb[:, 0], emb[:, 1], c=vc, cmap="nipy_spectral", s=4)
    for c in np.unique(vc)[::3]:
        m = emb[vc == c].mean(0)
        axes[0].text(m[0], m[1], CHARSET[chars[vc == c][0]], fontsize=11, weight="bold")
    axes[0].set_title("t-SNE латентных векторов: цвет — символ")
    for cat in np.unique(cats):
        axes[1].scatter(*emb[cats == cat].T, s=4, label=cat)
    axes[1].legend(markerscale=4)
    axes[1].set_title("t-SNE латентных векторов: цвет — категория шрифта")
    for a in axes:
        a.set_xticks([]), a.set_yticks([])
    save_fig(fig, "dae_tsne.png")


def run(cfg: dict) -> dict:
    seed_everything(cfg.get("seed", 0))
    device = get_device(cfg.get("device"))
    log = get_logger("train.dae", LOG_ROOT / "runs" / f"dae_{time.strftime('%Y%m%d_%H%M%S')}.log")
    results = {}
    main = None
    for latent in cfg["latents"]:
        for denoise in (True, False) if latent == cfg["main_latent"] else (True,):
            tag = f"{'dae' if denoise else 'ae'}_z{latent}"
            m = train_one(cfg, latent, denoise, log, tag)
            results[tag] = evaluate(m, cfg, device)
            log.info("%s: %s", tag, json.dumps(results[tag]))
            if denoise and latent == cfg["main_latent"]:
                main = m
    figures(main, cfg, device)
    import matplotlib.pyplot as plt

    from fontgen.viz import save_fig

    fig, ax = plt.subplots(figsize=(6, 4))
    lat = cfg["latents"]
    for name in ("clean",) + NOISES:
        ax.plot(lat, [results[f"dae_z{z}"][name]["l1"] for z in lat], marker="o", label=name)
    ax.set_xscale("log", base=2)
    ax.set_xlabel("размерность латентного пространства")
    ax.set_ylabel("L1 восстановления (val)")
    ax.set_title("Качество восстановления от размерности латентного пространства")
    ax.legend()
    ax.grid(alpha=0.3)
    save_fig(fig, "dae_latent_dim.png")
    out = FIG_ROOT.parent / "dae_results.json"
    out.write_text(json.dumps(results, ensure_ascii=False, indent=2), encoding="utf-8")
    return results


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    over = {k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in a.set)}
    cfg = load_config(a.config, **over)
    if a.fast:
        cfg.update(data_root=str(DATA_ROOT / "mini"), epochs=1, latents=[16, 64], num_workers=0)
    run(cfg)


if __name__ == "__main__":
    main()
