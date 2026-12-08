"""Обучение классификаторов: символы (МСП, CNN) и гарнитуры (латинский / кириллический вход).

Запуск:  python -m fontgen.train_classifiers configs/char_cnn.yaml [--fast]
"""

from __future__ import annotations

import argparse
import json
import time

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, confusion_matrix, f1_score
from torch.utils.data import DataLoader

from fontgen.data.charsets import VISUAL_CLASS
from fontgen.data.loaders import FontStackDataset, GlyphDataset, worker_init_fn
from fontgen.models.classifiers import CharCNN, MLPClassifier, TypefaceCNN, count_params
from fontgen.utils import CKPT_ROOT, LOG_ROOT, CSVLogger, get_device, get_logger, load_config, save_checkpoint, seed_everything

VC = torch.tensor(VISUAL_CLASS)


def build(cfg: dict):
    task = cfg["task"]
    root = cfg.get("data_root") or None
    kw = {"root": root} if root else {}
    if task in ("mlp", "char_cnn"):
        size = 32 if task == "mlp" else 64
        mk = lambda split, aug: GlyphDataset(split=split, size=size, augment=aug, **kw)  # noqa: E731
        if task == "mlp":
            model = MLPClassifier(hidden=tuple(cfg.get("hidden", (512, 256))), activation=cfg.get("activation", "relu"),
                                  dropout=cfg.get("dropout", 0.3), batchnorm=cfg.get("batchnorm", False))
        else:
            model = CharCNN(dropout=cfg.get("dropout", 0.3))
    elif task == "typeface":
        mk = lambda split, aug: FontStackDataset(split=split, alphabet=cfg["alphabet"], augment=aug, **kw)  # noqa: E731
        model = TypefaceCNN(dropout=cfg.get("dropout", 0.3))
    else:
        raise ValueError(task)
    return model, mk(cfg.get("train_split", "train"), cfg.get("augment", False)), mk("val", False), mk("test", False)


def target_of(task: str, y: torch.Tensor) -> torch.Tensor:
    return VC[y] if task in ("mlp", "char_cnn") else y


@torch.no_grad()
def predict(model, loader, task, device):
    model.eval()
    ys, ps = [], []
    for batch in loader:
        x, y = batch[0].to(device), target_of(task, batch[1])
        ps.append(model(x).argmax(1).cpu())
        ys.append(y)
    if not ys:
        return np.zeros(0, int), np.zeros(0, int)
    return torch.cat(ys).numpy(), torch.cat(ps).numpy()


def run(cfg: dict) -> dict:
    seed_everything(cfg.get("seed", 0))
    device = get_device(cfg.get("device"))
    name = cfg["name"]
    log = get_logger(f"train.{name}", LOG_ROOT / "runs" / f"{name}_{time.strftime('%Y%m%d_%H%M%S')}.log")
    model, ds_tr, ds_va, ds_te = build(cfg)
    task = cfg["task"]
    log.info("модель %s: %d параметров; train %d, val %d, test %d; устройство %s", type(model).__name__,
             count_params(model), len(ds_tr), len(ds_va), len(ds_te), device)
    bs = cfg.get("batch_size", 256)
    nw = cfg.get("num_workers", 4)
    dl = lambda ds, sh: DataLoader(ds, batch_size=bs, shuffle=sh, num_workers=nw, worker_init_fn=worker_init_fn,  # noqa: E731
                                   persistent_workers=nw > 0, drop_last=sh and len(ds) > bs)
    tr, va, te = dl(ds_tr, True), dl(ds_va, False), dl(ds_te, False)

    weight = None
    if task == "typeface" and cfg.get("class_weights", True):
        counts = np.bincount(ds_tr.labels, minlength=5).astype(np.float32)
        weight = torch.tensor(counts.sum() / (5 * np.maximum(counts, 1)), device=device)
        log.info("веса классов: %s", weight.cpu().numpy().round(2).tolist())
    if task in ("mlp", "char_cnn") and cfg.get("class_weights", False):
        # взвешивание по частоте визуальных классов (кириллицы в ~6 раз меньше): w_c ∝ (N / (C·n_c))^power
        counts = np.bincount(VC[torch.as_tensor(ds_tr.pairs[:, 1])].numpy(), minlength=int(VC.max()) + 1).astype(np.float32)
        w = (counts.sum() / (len(counts) * np.maximum(counts, 1))) ** cfg.get("class_weight_power", 0.5)
        weight = torch.tensor(w / w.mean(), device=device)
        log.info("веса классов символов: min %.2f max %.2f", weight.min().item(), weight.max().item())
    model.to(device)
    crit = nn.CrossEntropyLoss(weight=weight, label_smoothing=cfg.get("label_smoothing", 0.0))
    opt = torch.optim.Adam(model.parameters(), lr=cfg.get("lr", 1e-3), weight_decay=cfg.get("weight_decay", 0.0))
    epochs = cfg.get("epochs", 20)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs)
    csv = CSVLogger(LOG_ROOT / "runs" / f"{name}.csv")
    csv.rows = []
    best, best_ep, patience = -1.0, -1, cfg.get("patience", 6)
    ckpt_dir = CKPT_ROOT / name
    for ep in range(1, epochs + 1):
        model.train()
        t0, tot, n, correct = time.time(), 0.0, 0, 0
        for batch in tr:
            x, y = batch[0].to(device), target_of(task, batch[1]).to(device)
            logits = model(x)
            loss = crit(logits, y)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            tot += loss.item() * len(y)
            n += len(y)
            correct += (logits.argmax(1) == y).sum().item()
        sched.step()
        # val loss и метрики
        model.eval()
        vl, vn = 0.0, 0
        with torch.no_grad():
            for batch in va:
                x, y = batch[0].to(device), target_of(task, batch[1]).to(device)
                vl += nn.functional.cross_entropy(model(x), y, weight=weight, reduction="sum").item()
                vn += len(y)
        yv, pv = predict(model, va, task, device)
        acc = accuracy_score(yv, pv) if len(yv) else float("nan")
        f1 = f1_score(yv, pv, average="macro") if len(yv) else float("nan")
        vn = max(vn, 1)
        csv.log(epoch=ep, loss_train=tot / n, loss_val=vl / vn, acc_train=correct / n, acc_val=acc,
                f1_val=f1, lr=sched.get_last_lr()[0], sec=round(time.time() - t0, 1))
        log.info("эпоха %d: loss %.4f/%.4f acc %.4f/%.4f f1 %.4f (%.0f с)", ep, tot / n, vl / vn, correct / n,
                 acc, f1, time.time() - t0)
        score = f1 if task == "typeface" else acc
        save_checkpoint(ckpt_dir / "last.pt", model, cfg, epoch=ep, optimizer=opt)
        if score > best or (best_ep < 0):
            best, best_ep = score, ep
            save_checkpoint(ckpt_dir / "best.pt", model, cfg, epoch=ep)
        elif ep - best_ep >= patience:
            log.info("ранняя остановка: нет улучшения %d эпох", patience)
            break
    from fontgen.utils import load_checkpoint

    model.load_state_dict(load_checkpoint(ckpt_dir / "best.pt")["state_dict"])
    yt, pt = predict(model, te, task, device)
    ok = len(yt) > 0
    res = {"name": name, "params": count_params(model), "best_epoch": best_ep, "val_best": best,
           "test_acc": float(accuracy_score(yt, pt)) if ok else None,
           "test_f1_macro": float(f1_score(yt, pt, average="macro")) if ok else None,
           "n_test": int(len(yt))}
    np.save(ckpt_dir / "test_confusion.npy", confusion_matrix(yt, pt))
    (ckpt_dir / "result.json").write_text(json.dumps(res, ensure_ascii=False, indent=2), encoding="utf-8")
    log.info("итог: %s", res)
    return res


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("config")
    ap.add_argument("--fast", action="store_true", help="мини-датасет, 1 эпоха — проверка конвейера")
    ap.add_argument("--set", nargs="*", default=[], help="переопределения key=value (yaml-значения)")
    a = ap.parse_args()
    import yaml

    over = {k: yaml.safe_load(v) for k, v in (s.split("=", 1) for s in a.set)}
    cfg = load_config(a.config, **over)
    if a.fast:
        from fontgen.utils import DATA_ROOT

        cfg.update(data_root=str(DATA_ROOT / "mini"), epochs=1, name=cfg["name"] + "_fast", num_workers=0)
    run(cfg)


if __name__ == "__main__":
    main()
