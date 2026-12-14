"""Обучение условного VAE.

Запуск:  python -m fontgen.train_cvae configs/cvae_base.yaml [--fast] [--set key=value ...]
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

from fontgen.data.loaders import FewShotFontDataset, worker_init_fn
from fontgen.models.classifiers import count_params
from fontgen.models.cvae import FontCVAE, kl_divergence
from fontgen.utils import (CKPT_ROOT, DATA_ROOT, LOG_ROOT, CSVLogger, get_device, get_logger, load_checkpoint,
                           load_config, save_checkpoint, seed_everything)

DEFAULTS = dict(epochs=60, steps_per_epoch=500, batch_size=64, lr=2e-4, beta_max=1.0, kl_anneal_epochs=10,
                l1_weight=0.0, k_min=1, k_max=5, t=8, p_cross=0.5, augment=True, num_workers=4, val_episodes=1024,
                patience=10, inject_char=False, z_dim=128, free_bits=0.0, init_encoder_from=None, seed=0,
                resume=True, grad_clip=5.0, include_extra=True)


def episode_loss(model, batch, device, beta, cfg):
    refs, ref_ids, ref_mask = batch["refs"].to(device), batch["ref_ids"].to(device), batch["ref_mask"].to(device)
    tg, tid, tmask = batch["targets"].to(device), batch["target_ids"].to(device), batch["target_mask"].to(device)
    logits, mu, logvar = model(refs, ref_ids, tid, ref_mask)
    bce = F.binary_cross_entropy_with_logits(logits, tg, reduction="none").sum((2, 3, 4))  # [B, T]
    m = tmask.float()
    n_t = m.sum(1).clamp_min(1)
    recon = (bce * m).sum(1) / n_t  # средняя по целям BCE на изображение
    kl_dims = 0.5 * (mu.pow(2) + logvar.exp() - 1 - logvar)
    if cfg["free_bits"] > 0:
        kl_dims = kl_dims.clamp_min(cfg["free_bits"])
    kl = kl_dims.sum(1)
    loss = recon + beta * kl / n_t  # ELBO эпизода, делённая на число целей
    if cfg["l1_weight"] > 0:
        l1 = ((torch.sigmoid(logits) - tg).abs().sum((2, 3, 4)) * m).sum(1) / n_t
        loss = loss + cfg["l1_weight"] * l1
    return loss.mean(), recon.mean(), kl_divergence(mu, logvar).mean(), mu


@torch.no_grad()
def validate(model, loader, device, cfg):
    model.eval()
    rs, ks, mus = [], [], []
    for batch in loader:
        _, r, k, mu = episode_loss(model, batch, device, 1.0, cfg)
        rs.append(r.item())
        ks.append(k.item())
        mus.append(mu.cpu())
    mus = torch.cat(mus)
    active = int((mus.var(0) > 0.01).sum())  # «активные» измерения z — контроль posterior collapse
    return float(np.mean(rs)), float(np.mean(ks)), active


@torch.no_grad()
def sample_grid(model, ds, device, path, n=6):
    from fontgen.viz import compare_rows

    model.eval()
    eps = [ds[i] for i in range(n)]
    refs = torch.stack([e["refs"] for e in eps]).to(device)
    rid = torch.stack([e["ref_ids"] for e in eps]).to(device)
    rm = torch.stack([e["ref_mask"] for e in eps]).to(device)
    tid = torch.stack([e["target_ids"] for e in eps]).to(device)
    gen = model.generate(refs, rid, tid, rm).cpu()
    real = torch.stack([e["targets"] for e in eps])
    refs = refs.cpu() * rm.cpu()[:, :, None, None, None]
    fig = compare_rows(refs, gen, real, " " * 5, " " * 8, title="образцы | генерация | оригинал")
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(path, bbox_inches="tight")
    import matplotlib.pyplot as plt

    plt.close(fig)


def run(cfg: dict) -> dict:
    cfg = {**DEFAULTS, **cfg}
    seed_everything(cfg["seed"])
    device = get_device(cfg.get("device"))
    name = cfg["name"]
    log = get_logger(f"train.{name}", LOG_ROOT / "runs" / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.log")
    root = cfg.get("data_root") or (DATA_ROOT / "processed" / "v1")
    bs = cfg["batch_size"]
    ds_tr = FewShotFontDataset(root, "train", k=(cfg["k_min"], cfg["k_max"]), t=cfg["t"], cross_alphabet_p=cfg["p_cross"],
                               augment=cfg["augment"], epoch_size=cfg["steps_per_epoch"] * bs, seed=cfg["seed"],
                               include_extra=cfg["include_extra"])
    ds_va = FewShotFontDataset(root, "val", k=(cfg["k_min"], cfg["k_max"]), t=cfg["t"], cross_alphabet_p=cfg["p_cross"],
                               epoch_size=cfg["val_episodes"], fixed=True, seed=1234)
    nw = cfg["num_workers"]
    tr = DataLoader(ds_tr, batch_size=bs, num_workers=nw, worker_init_fn=worker_init_fn, persistent_workers=nw > 0,
                    drop_last=True)
    va = DataLoader(ds_va, batch_size=bs, num_workers=0)

    model = FontCVAE(z_dim=cfg["z_dim"], inject_char=cfg["inject_char"]).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    ckpt_dir = CKPT_ROOT / name
    start_ep, best, best_ep = 1, float("inf"), 0
    csv = CSVLogger(LOG_ROOT / "runs" / f"{name}.csv")
    if cfg["resume"] and (ckpt_dir / "last.pt").exists():
        ck = load_checkpoint(ckpt_dir / "last.pt")
        model.load_state_dict(ck["state_dict"])
        opt.load_state_dict(ck["optimizer"])
        start_ep, best, best_ep = ck["epoch"] + 1, ck.get("best", best), ck.get("best_epoch", 0)
        if ck.get("finished"):
            log.info("обучение %s уже завершено (эпоха %d) — пропуск", name, ck["epoch"])
            return json.loads((ckpt_dir / "result.json").read_text(encoding="utf-8"))
        csv.rows = [r for r in csv.rows if int(r["epoch"]) < start_ep]
        seed_everything(cfg["seed"] * 1000 + start_ep)  # иначе эпизоды повторяются с начала
        log.info("продолжение с эпохи %d (лучшая val %.3f на эпохе %d)", start_ep, best, best_ep)
    else:
        csv.rows = []
        if cfg["init_encoder_from"]:
            sd = load_checkpoint(cfg["init_encoder_from"])["state_dict"]
            conv = {k.removeprefix("encoder.conv."): v for k, v in sd.items() if k.startswith("encoder.conv.")}
            missing = model.encoder.conv.conv.load_state_dict(conv, strict=False)
            log.info("энкодер инициализирован из %s (%s)", cfg["init_encoder_from"], missing)
    log.info("FontCVAE: %d параметров; train шрифтов %d (семейств %d), val эпизодов %d; устройство %s; cfg %s",
             count_params(model), len(ds_tr.fonts), len(ds_tr.family_groups), len(ds_va), device,
             json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")}, ensure_ascii=False, default=str))

    anneal = cfg["kl_anneal_epochs"] * cfg["steps_per_epoch"]
    ep = start_ep - 1
    for ep in range(start_ep, cfg["epochs"] + 1):
        model.train()
        t0 = time.time()
        sums = np.zeros(3)
        for i, batch in enumerate(tr):
            step = (ep - 1) * cfg["steps_per_epoch"] + i
            beta = cfg["beta_max"] * min(1.0, step / max(1, anneal))
            loss, recon, kl, _ = episode_loss(model, batch, device, beta, cfg)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
            sums += [loss.item(), recon.item(), kl.item()]
        n = i + 1
        v_recon, v_kl, active = validate(model, va, device, cfg)
        v_loss = v_recon + v_kl / cfg["t"]
        csv.log(epoch=ep, step=ep * cfg["steps_per_epoch"], beta=round(beta, 4), loss_train=sums[0] / n,
                recon_train=sums[1] / n, kl_train=sums[2] / n, recon_val=v_recon, kl_val=v_kl, elbo_val=v_loss,
                active_dims=active, sec=round(time.time() - t0, 1))
        log.info("эпоха %d/%d β=%.2f: train loss %.2f recon %.2f KL %.1f | val recon %.2f KL %.1f ELBO/T %.2f | "
                 "активных z %d | %.0f с", ep, cfg["epochs"], beta, sums[0] / n, sums[1] / n, sums[2] / n, v_recon,
                 v_kl, v_loss, active, time.time() - t0)
        # best.pt — эпоха с лучшей val ELBO (в том числе во время KL-отжига);
        # ранняя остановка — только после окончания отжига (до него ELBO несопоставима)
        improved = v_loss < best
        if improved:
            best, best_ep = v_loss, ep
            save_checkpoint(ckpt_dir / "best.pt", model, cfg, epoch=ep, step=ep * cfg["steps_per_epoch"],
                            extra={"best": best})
        save_checkpoint(ckpt_dir / "last.pt", model, cfg, epoch=ep, optimizer=opt, extra={"best": best, "best_epoch": best_ep})
        if ep % 5 == 0 or ep == 1:
            sample_grid(model, ds_va, device, LOG_ROOT / "runs" / f"{name}_samples" / f"epoch_{ep:03d}.png")
        if ep > cfg["kl_anneal_epochs"] and ep - best_ep >= cfg["patience"]:
            log.info("ранняя остановка: нет улучшения val %d эпох", cfg["patience"])
            break
    last = load_checkpoint(ckpt_dir / "last.pt")
    last["finished"] = True
    torch.save(last, ckpt_dir / "last.pt")
    res = {"name": name, "best_epoch": best_ep, "best_val_elbo_per_target": best, "epochs_run": ep,
           "steps": ep * cfg["steps_per_epoch"], "params": count_params(model)}
    (ckpt_dir / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("итог: %s", res)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    over = {k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in a.set)}
    cfg = load_config(a.config, **over)
    if a.fast:
        cfg.update(data_root=str(DATA_ROOT / "mini"), epochs=2, steps_per_epoch=5, val_episodes=32, num_workers=0,
                   name=cfg["name"] + "_fast", resume=False, batch_size=8)
    run(cfg)


if __name__ == "__main__":
    main()
