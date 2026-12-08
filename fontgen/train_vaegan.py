"""VAE-GAN: генератор — условный VAE (старт с его весов), дискриминатор штрафует за размытость.

L_D = hinge;  L_G = BCE + β·KL/T + λ_adv·L_adv + λ_fm·L_fm  (λ_adv = 0.05, λ_fm = 1 — ТЗ).
Запуск:  python -m fontgen.train_vaegan configs/vaegan.yaml [--fast]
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
from fontgen.models.cvae import FontCVAE
from fontgen.models.discriminator import PatchDiscriminator
from fontgen.train_cvae import sample_grid, validate
from fontgen.utils import (CKPT_ROOT, DATA_ROOT, LOG_ROOT, CSVLogger, get_device, get_logger, load_checkpoint,
                           load_config, save_checkpoint, seed_everything)

DEFAULTS = dict(epochs=20, steps_per_epoch=500, batch_size=32, lr=2e-4, betas=(0.5, 0.999), beta_kl=1.0,
                lambda_adv=0.05, lambda_fm=1.0, k_min=1, k_max=5, t=8, p_cross=0.5, augment=True, num_workers=4,
                val_episodes=512, init_from=str(CKPT_ROOT / "cvae_base" / "best.pt"), seed=0, resume=True,
                free_bits=0.0, l1_weight=0.0)


def run(cfg: dict) -> dict:
    cfg = {**DEFAULTS, **cfg}
    seed_everything(cfg["seed"])
    device = get_device(cfg.get("device"))
    name = cfg["name"]
    log = get_logger(f"train.{name}", LOG_ROOT / "runs" / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.log")
    root = cfg.get("data_root") or (DATA_ROOT / "processed" / "v1")
    bs = cfg["batch_size"]
    ds_tr = FewShotFontDataset(root, "train", k=(cfg["k_min"], cfg["k_max"]), t=cfg["t"], cross_alphabet_p=cfg["p_cross"],
                               augment=cfg["augment"], epoch_size=cfg["steps_per_epoch"] * bs, seed=cfg["seed"])
    ds_va = FewShotFontDataset(root, "val", k=(cfg["k_min"], cfg["k_max"]), t=cfg["t"], cross_alphabet_p=cfg["p_cross"],
                               epoch_size=cfg["val_episodes"], fixed=True, seed=1234)
    nw = cfg["num_workers"]
    tr = DataLoader(ds_tr, batch_size=bs, num_workers=nw, worker_init_fn=worker_init_fn, persistent_workers=nw > 0,
                    drop_last=True)
    va = DataLoader(ds_va, batch_size=64, num_workers=0)

    ck = load_checkpoint(cfg["init_from"])
    G = FontCVAE(z_dim=ck["config"].get("z_dim", 128), inject_char=ck["config"].get("inject_char", False)).to(device)
    G.load_state_dict(ck["state_dict"])
    D = PatchDiscriminator().to(device)
    opt_g = torch.optim.Adam(G.parameters(), lr=cfg["lr"], betas=tuple(cfg["betas"]))
    opt_d = torch.optim.Adam(D.parameters(), lr=cfg["lr"], betas=tuple(cfg["betas"]))
    ckpt_dir = CKPT_ROOT / name
    csv = CSVLogger(LOG_ROOT / "runs" / f"{name}.csv")
    start = 1
    if cfg["resume"] and (ckpt_dir / "last.pt").exists():
        last = load_checkpoint(ckpt_dir / "last.pt")
        G.load_state_dict(last["state_dict"])
        D.load_state_dict(last["disc"])
        opt_g.load_state_dict(last["optimizer"])
        opt_d.load_state_dict(last["opt_d"])
        start = last["epoch"] + 1
        if last.get("finished"):
            if (ckpt_dir / "result.json").exists() and (ckpt_dir / "best.pt").exists():
                log.info("обучение %s уже завершено — пропуск", name)
                return json.loads((ckpt_dir / "result.json").read_text(encoding="utf-8"))
            log.info("обучение %s завершено, но эпоха не выбрана — выбор заново", name)
            res = {"name": name, "epochs": last["epoch"], **select_best_epoch(name, log)}
            (ckpt_dir / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
            return res
        seed_everything(cfg["seed"] * 1000 + start)
        csv.rows = [r for r in csv.rows if int(r["epoch"]) < start]
        log.info("продолжение с эпохи %d", start)
    else:
        csv.rows = []
    log.info("VAE-GAN: генератор из %s; cfg %s", cfg["init_from"],
             json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")}, ensure_ascii=False, default=str))

    ep = start - 1
    for ep in range(start, cfg["epochs"] + 1):
        G.train()
        D.train()
        t0 = time.time()
        acc = np.zeros(6)
        for i, b in enumerate(tr):
            refs, rid, rmask = b["refs"].to(device), b["ref_ids"].to(device), b["ref_mask"].to(device)
            tg, tid, tmask = b["targets"].to(device), b["target_ids"].to(device), b["target_mask"].to(device)
            logits, mu, logvar = G(refs, rid, tid, rmask)
            sel = tmask.reshape(-1)
            real = tg.reshape(-1, 1, 64, 64)[sel]
            fake = torch.sigmoid(logits).reshape(-1, 1, 64, 64)[sel]
            cid = tid.reshape(-1)[sel]
            # --- D: hinge
            d_real = D(real, cid)
            d_fake = D(fake.detach(), cid)
            loss_d = F.relu(1 - d_real).mean() + F.relu(1 + d_fake).mean()
            opt_d.zero_grad(set_to_none=True)
            loss_d.backward()
            opt_d.step()
            # --- G
            m = tmask.float()
            n_t = m.sum(1).clamp_min(1)
            bce = (F.binary_cross_entropy_with_logits(logits, tg, reduction="none").sum((2, 3, 4)) * m).sum(1) / n_t
            kl = 0.5 * (mu.pow(2) + logvar.exp() - 1 - logvar).sum(1)
            g_fake, f_fake = D(fake, cid, return_features=True)
            with torch.no_grad():
                _, f_real = D(real, cid, return_features=True)
            l_adv = -g_fake.mean()
            l_fm = sum(F.l1_loss(a, b_) for a, b_ in zip(f_fake, f_real)) / len(f_real)
            loss_g = (bce + cfg["beta_kl"] * kl / n_t).mean() + cfg["lambda_adv"] * l_adv + cfg["lambda_fm"] * l_fm
            opt_g.zero_grad(set_to_none=True)
            loss_g.backward()
            torch.nn.utils.clip_grad_norm_(G.parameters(), 5.0)
            opt_g.step()
            acc += [loss_d.item(), loss_g.item(), bce.mean().item(), l_adv.item(), l_fm.item(),
                    (d_real.mean() - d_fake.mean()).item()]
        n = i + 1
        v_recon, v_kl, active = validate(G, va, device, cfg)
        a = acc / n
        csv.log(epoch=ep, loss_d=a[0], loss_g=a[1], recon_train=a[2], adv=a[3], fm=a[4], d_gap=a[5],
                recon_val=v_recon, kl_val=v_kl, active_dims=active, sec=round(time.time() - t0, 1))
        log.info("эпоха %d/%d: L_D %.3f L_G %.1f BCE %.1f adv %.3f fm %.3f D(real)-D(fake) %.3f | val recon %.2f "
                 "KL %.1f активных z %d | %.0f с", ep, cfg["epochs"], *a, v_recon, v_kl, active, time.time() - t0)
        if a[0] < 0.05:
            log.warning("потеря D почти 0 — дискриминатор слишком силён (ТЗ: уменьшить λ_adv)")
        save_checkpoint(ckpt_dir / "last.pt", G, cfg, epoch=ep, optimizer=opt_g,
                        extra={"disc": D.state_dict(), "opt_d": opt_d.state_dict()})
        save_checkpoint(ckpt_dir / f"epoch_{ep:03d}.pt", G, cfg, epoch=ep)
        sample_grid(G, ds_va, device, LOG_ROOT / "runs" / f"{name}_samples" / f"epoch_{ep:03d}.png")
    last = load_checkpoint(ckpt_dir / "last.pt")
    last["finished"] = True  # обучение закончено; выбор эпохи — отдельный шаг (при сбое повторяется)
    torch.save(last, ckpt_dir / "last.pt")
    # лучшая эпоха GAN выбирается не по val-ELBO (её GAN ухудшает), а по метрикам судьи на val
    res = {"name": name, "epochs": ep, **select_best_epoch(name, log)}
    (ckpt_dir / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    return res


def select_best_epoch(name: str, log=None, every: int = 2) -> dict:
    """Оценка epoch_*.pt на **val** (K = 5): score = точность символов + SSIM на уникальной кириллице
    + точность символов на латинице. Лучшая эпоха копируется в best.pt."""
    import shutil

    from fontgen.metrics import GlyphJudge, evaluate_generation

    ckpt_dir = CKPT_ROOT / name
    judge = GlyphJudge()
    scores = {}
    epochs = sorted(ckpt_dir.glob("epoch_*.pt"))
    for p in epochs[every - 1::every] if len(epochs) > every else epochs:
        ck = load_checkpoint(p)
        g = FontCVAE(z_dim=ck["config"].get("z_dim", 128), inject_char=ck["config"].get("inject_char", False))
        g.load_state_dict(ck["state_dict"])
        g = g.to(get_device())  # evaluate_generation подаёт входы на то же устройство
        r = evaluate_generation(g, judge, split="val", ks=(5,), n_boot=10, model_name=p.stem)
        v = r.set_index(["scenario", "subset", "metric"]).value
        scores[p.name] = float(v[("lat2cyr", "unique", "char_acc")] + v[("lat2cyr", "unique", "ssim")]
                               + v[("latin", "all", "char_acc")])
        if log:
            log.info("выбор эпохи: %s score %.4f", p.name, scores[p.name])
    best = max(scores, key=scores.get)
    shutil.copy(ckpt_dir / best, ckpt_dir / "best.pt")
    return {"selected": best, "val_scores": scores}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--fast", action="store_true")
    ap.add_argument("--set", nargs="*", default=[])
    a = ap.parse_args()
    over = {k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in a.set)}
    cfg = load_config(a.config, **over)
    if a.fast:
        cfg.update(data_root=str(DATA_ROOT / "mini"), epochs=1, steps_per_epoch=3, val_episodes=16, num_workers=0,
                   name=cfg["name"] + "_fast", resume=False, batch_size=4)
    run(cfg)


if __name__ == "__main__":
    main()
