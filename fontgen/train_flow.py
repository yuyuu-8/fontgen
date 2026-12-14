"""Обучение диффузионного «доводчика» (flow matching) поверх замороженного условного VAE.

Запуск:  python -m fontgen.train_flow configs/flow.yaml [--fast] [--set key=value ...]
Эпизоды — как у VAE (1–5 образцов, половина эпизодов с образцами другого алфавита), но по 4 цели (configs/flow.yaml).
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import yaml
from torch.utils.data import DataLoader

from fontgen.data.loaders import FewShotFontDataset, worker_init_fn
from fontgen.models.classifiers import count_params
from fontgen.models.cvae import FontCVAE
from fontgen.models.flow import FlowRefiner, FlowUNet
from fontgen.utils import (
    CKPT_ROOT,
    DATA_ROOT,
    LOG_ROOT,
    CSVLogger,
    get_device,
    get_logger,
    load_checkpoint,
    load_config,
    save_checkpoint,
    seed_everything,
)

DEFAULTS = dict(epochs=40, steps_per_epoch=400, batch_size=32, lr=3e-4, k_min=1, k_max=5, t=4, p_cross=0.5,
                augment=True, num_workers=4, val_episodes=256, base="cvae_base", channels=[32, 64, 128, 128],
                sample_steps=8, time_budget_min=0, seed=0, resume=True, grad_clip=1.0, include_extra=True,
                ema=0.999)


def load_refiner(path, device=None) -> FlowRefiner:
    ck = load_checkpoint(path)
    cfg = ck["config"]
    vck = load_checkpoint(CKPT_ROOT / cfg["base"] / "best.pt")
    vae = FontCVAE(z_dim=vck["config"].get("z_dim", 128), inject_char=vck["config"].get("inject_char", False))
    vae.load_state_dict(vck["state_dict"])
    unet = FlowUNet(z_dim=vae.z_dim, ch=tuple(cfg["channels"]))
    unet.load_state_dict(ck["state_dict"])
    m = FlowRefiner(vae, unet, steps=cfg.get("sample_steps", 8))
    return m.to(device or "cpu").eval()


def batch_loss(model, batch, device):
    return model.loss(batch["refs"].to(device), batch["ref_ids"].to(device), batch["target_ids"].to(device),
                      batch["targets"].to(device), batch["target_mask"].to(device), batch["ref_mask"].to(device))


@torch.no_grad()
def validate(model, loader, device):
    model.eval()
    torch.manual_seed(0)  # один и тот же шум и t — сравнимые эпохи
    return float(np.mean([batch_loss(model, b, device).item() for b in loader]))


@torch.no_grad()
def sample_grid(model, ds, device, path, n=6):
    from PIL import Image

    model.eval()
    eps = [ds[i] for i in range(n)]
    st = lambda k: torch.stack([e[k] for e in eps]).to(device)
    out = model.generate(st("refs"), st("ref_ids"), st("target_ids"), st("ref_mask")).cpu()
    _, draft = model.condition(st("refs"), st("ref_ids"), st("target_ids"), st("ref_mask"))
    rows = [torch.cat([draft[i].cpu(), out[i], st("targets")[i].cpu()], 0)[:, 0] for i in range(n)]  # черновик|итог|оригинал
    g = torch.cat([torch.cat(list(r), 1) for r in rows], 0).numpy()
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.fromarray((255 * (1 - g)).clip(0, 255).astype(np.uint8)).save(path)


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

    vck = load_checkpoint(cfg.get("base_ckpt") or CKPT_ROOT / cfg["base"] / "best.pt")
    vae = FontCVAE(z_dim=vck["config"].get("z_dim", 128), inject_char=vck["config"].get("inject_char", False))
    vae.load_state_dict(vck["state_dict"])
    unet = FlowUNet(z_dim=vae.z_dim, ch=tuple(cfg["channels"]))
    model = FlowRefiner(vae, unet, steps=cfg["sample_steps"]).to(device)
    ema = FlowUNet(z_dim=vae.z_dim, ch=tuple(cfg["channels"])).to(device)  # скользящее среднее весов — для вывода
    ema.load_state_dict(unet.state_dict())
    ema.requires_grad_(False)
    opt = torch.optim.AdamW(unet.parameters(), lr=cfg["lr"], weight_decay=0.0)
    ckpt_dir = CKPT_ROOT / name
    start_ep, best, best_ep = 1, float("inf"), 0
    csv = CSVLogger(LOG_ROOT / "runs" / f"{name}.csv")
    if cfg["resume"] and (ckpt_dir / "last.pt").exists():
        ck = load_checkpoint(ckpt_dir / "last.pt")
        unet.load_state_dict(ck["state_dict"])
        ema.load_state_dict(ck["ema"])
        opt.load_state_dict(ck["optimizer"])
        start_ep, best, best_ep = ck["epoch"] + 1, ck.get("best", best), ck.get("best_epoch", 0)
        if ck.get("finished"):
            log.info("обучение %s уже завершено — пропуск", name)
            return json.loads((ckpt_dir / "result.json").read_text(encoding="utf-8"))
        csv.rows = [r for r in csv.rows if int(r["epoch"]) < start_ep]
        seed_everything(cfg["seed"] * 1000 + start_ep)
    else:
        csv.rows = []
    log.info("FlowUNet: %d параметров; база %s (заморожена); устройство %s; cfg %s", count_params(unet), cfg["base"],
             device, json.dumps({k: v for k, v in cfg.items() if not k.startswith("_")}, ensure_ascii=False, default=str))

    t_start, ep = time.time(), start_ep - 1
    ema_model = FlowRefiner(vae, ema, steps=cfg["sample_steps"]).to(device)
    for ep in range(start_ep, cfg["epochs"] + 1):
        unet.train()
        t0, s, n = time.time(), 0.0, 0
        for batch in tr:
            loss = batch_loss(model, batch, device)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(unet.parameters(), cfg["grad_clip"])
            opt.step()
            with torch.no_grad():
                for pe, p in zip(ema.parameters(), unet.parameters()):
                    pe.lerp_(p, 1 - cfg["ema"])
            s, n = s + loss.item(), n + 1
        v = validate(ema_model, va, device)
        csv.log(epoch=ep, step=ep * cfg["steps_per_epoch"], loss_train=s / n, loss_val=v, sec=round(time.time() - t0, 1))
        log.info("эпоха %d/%d: train %.4f | val (EMA) %.4f | %.0f с", ep, cfg["epochs"], s / n, v, time.time() - t0)
        if v < best:
            best, best_ep = v, ep
            save_checkpoint(ckpt_dir / "best.pt", ema, cfg, epoch=ep, step=ep * cfg["steps_per_epoch"], extra={"best": best})
        save_checkpoint(ckpt_dir / "last.pt", unet, cfg, epoch=ep, optimizer=opt,
                        extra={"best": best, "best_epoch": best_ep, "ema": ema.state_dict()})
        if ep % 5 == 0 or ep == 1:
            sample_grid(ema_model, ds_va, device, LOG_ROOT / "runs" / f"{name}_samples" / f"epoch_{ep:03d}.png")
        if cfg["time_budget_min"] and (time.time() - t_start) / 60 > cfg["time_budget_min"]:
            log.info("остановка по бюджету времени (%.0f мин)", (time.time() - t_start) / 60)
            break
    last = load_checkpoint(ckpt_dir / "last.pt")
    last["finished"] = True
    torch.save(last, ckpt_dir / "last.pt")
    res = {"name": name, "best_epoch": best_ep, "best_val_loss": best, "epochs_run": ep,
           "steps": ep * cfg["steps_per_epoch"], "params": count_params(unet),
           "minutes": round((time.time() - t_start) / 60, 1)}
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
        cfg.update(data_root=str(DATA_ROOT / "mini"), epochs=2, steps_per_epoch=5, val_episodes=16, num_workers=0,
                   name=cfg["name"] + "_fast", resume=False, batch_size=4,
                   base_ckpt=str(CKPT_ROOT / "cvae_base" / "best.pt"))
    run(cfg)


if __name__ == "__main__":
    main()
