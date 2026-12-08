"""Прогноз следующих шагов контура буквы: LSTM / GRU / простая RNN / МСП и базовые методы.

Запуск:
  python experiments/stroke_forecast.py                  # обучение (с продолжением по last.pt) + оценка
  python experiments/stroke_forecast.py --stage eval     # только оценка по best.pt
  python experiments/stroke_forecast.py --mini           # отладка на data/mini (1 эпоха, мини-чекпойнты)

Результаты: reports/figures/strokes_forecast_*.png, reports/strokes_forecast.json,
чекпойнты checkpoints/stroke_forecast/<модель>/{last,best}.pt, логи logs/runs/stroke_forecast_<модель>.csv.

Ошибка (MAE) считается в единицах данных (1 = em/2; ≈ 31 px на растре 64×64) для горизонтов m:
  step_mae — средняя абсолютная ошибка по (Δx, Δy) m-го прогнозируемого шага;
  pos_mae  — евклидово расстояние между предсказанной и настоящей вершиной через m шагов (ошибки копятся).
Начала прогноза t: все вершины с t ≥ 1 (линейной экстраполяции нужны два шага), для которых шаг t + m ещё
не терминатор.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch
import torch.nn.functional as F

from fontgen.data.charsets import CHARSET
from fontgen.data.strokes import (
    EPS,
    FIXED_SCALE,
    MAX_LEN,
    PEN_UP,
    StrokeDataset,
    bucket_batches,
    delta_scale,
    stroke3_to_contours,
)
from fontgen.models.lstm_strokes import baseline_rollout, encode_steps, forecast_targets, make_forecaster
from fontgen.utils import (
    CKPT_ROOT,
    DATA_ROOT,
    FIG_ROOT,
    LOG_ROOT,
    PROJECT_ROOT,
    CSVLogger,
    get_device,
    get_logger,
    load_checkpoint,
    load_config,
    save_checkpoint,
    seed_everything,
)

NAMES = {"lstm": "LSTM", "gru": "GRU", "rnn": "простая RNN", "mlp": "МСП (окно 8)",
         "repeat": "повтор последнего шага", "linear": "линейная экстраполяция"}
COLORS = {"lstm": "#1f77b4", "gru": "#2ca02c", "rnn": "#9467bd", "mlp": "#ff7f0e", "repeat": "#7f7f7f",
          "linear": "#bcbd22"}


# --- обучение ----------------------------------------------------------------------------------
def batch_loss(model, b, scale, device):
    seq, lengths = b["seq"].to(device), b["length"].to(device)
    x = encode_steps(seq, scale)
    pred, _ = model(x)
    tgt, mask = forecast_targets(seq, lengths)
    err = ((pred - tgt / scale) ** 2).sum(-1)
    return (err * mask).sum() / mask.sum().clamp_min(1) / 2


@torch.no_grad()
def validate(model, ds, scale, device, bs):
    model.eval()
    tot, n = 0.0, 0
    for idx in bucket_batches(ds.lengths(), bs):
        b = ds.batch(idx)
        tot += batch_loss(model, b, scale, device).item() * len(idx)
        n += len(idx)
    model.train()
    return tot / max(n, 1)


def train_one(kind: str, cfg: dict, root: Path, ckpt_dir: Path, device, log) -> None:
    seed_everything(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    train = StrokeDataset(root, "train", cfg["eps"], cfg["max_len"], cfg["include_extra"])
    val = StrokeDataset(root, "val", cfg["eps"], cfg["max_len"], include_extra=False, max_items=cfg["val_max_items"])
    model = make_forecaster(kind, cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    d = ckpt_dir / kind
    start_epoch, best, bad, elapsed = 0, float("inf"), 0, 0.0
    if (d / "last.pt").exists():
        ck = load_checkpoint(d / "last.pt")
        model.load_state_dict(ck["state_dict"])
        opt.load_state_dict(ck["optimizer"])
        start_epoch, best, bad, elapsed = ck["epoch"] + 1, ck["best_val"], ck["bad_epochs"], ck["elapsed"]
        rng = np.random.default_rng((cfg["seed"], start_epoch))
        log.info("%s: продолжаем с эпохи %d (прошло %.1f мин)", kind, start_epoch, elapsed / 60)
    csv = CSVLogger(LOG_ROOT / "runs" / f"{cfg['name']}_{kind}.csv")
    n_par = sum(p.numel() for p in model.parameters())
    log.info("%s: %d параметров, train %d глифов, val %d", kind, n_par, len(train), len(val))
    batches: list = []
    for epoch in range(start_epoch, cfg["epochs"]):
        if elapsed > cfg["max_minutes"] * 60 or bad >= cfg["patience"]:
            break
        t0 = time.time()
        losses = []
        model.train()
        for _ in range(cfg["steps_per_epoch"]):
            if not batches:
                batches = bucket_batches(train.lengths(), cfg["batch_size"], rng, drop_last=True)
            loss = batch_loss(model, train.batch(batches.pop()), cfg["delta_scale"], device)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
            losses.append(loss.item())
        vl = validate(model, val, cfg["delta_scale"], device, 256)
        elapsed += time.time() - t0
        improved = vl < best
        best, bad = (vl, 0) if improved else (best, bad + 1)
        extra = {"best_val": best, "bad_epochs": bad, "elapsed": elapsed, "n_params": n_par}
        save_checkpoint(d / "last.pt", model, cfg | {"kind": kind}, epoch=epoch, optimizer=opt, extra=extra)
        if improved:
            save_checkpoint(d / "best.pt", model, cfg | {"kind": kind}, epoch=epoch, extra=extra)
        csv.log(epoch=epoch, train_mse=float(np.mean(losses)), val_mse=vl, minutes=round(elapsed / 60, 2))
        log.info("%s эпоха %d: train %.4f val %.4f %s (%.1f мин)", kind, epoch, np.mean(losses), vl,
                 "*" if improved else "", elapsed / 60)


# --- оценка ------------------------------------------------------------------------------------
@torch.no_grad()
def collect_rollouts(models: dict, ds: StrokeDataset, scale: float, horizon: int, device, bs: int = 128):
    """Для каждого глифа теста и каждой модели — прогнозы [L, horizon, 2] (в единицах данных)."""
    res = {k: [] for k in models}
    seqs, order = [], []
    for idx in bucket_batches(ds.lengths(), bs):
        b = ds.batch(idx)
        seq, lengths = b["seq"].to(device), b["length"]
        x = encode_steps(seq, scale)
        L = seq.shape[1]
        # перо будущих шагов: для начала t и шага k — перо шага t + 1 + k
        j = (torch.arange(L)[:, None] + 1 + torch.arange(horizon)[None]).clamp_max(L - 1).to(device)
        pen_future = F.one_hot(seq[..., 2].round().long().clamp(0, 2), 3).float()[:, j]  # [B, L, H, 3]
        for k, m in models.items():
            if k in ("repeat", "linear"):
                r = baseline_rollout(seq[..., :2], horizon, k)
            else:
                r = m.rollout(x, pen_future, horizon) * scale
            r = r.cpu().numpy()
            res[k] += [r[i, :lengths[i]] for i in range(len(idx))]
        s = seq.cpu().numpy()
        seqs += [s[i, :lengths[i]] for i in range(len(idx))]
        order += list(idx)
    return res, seqs, np.array(order)  # order[i] — номер глифа в ds для i-й последовательности


def turn_angle(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Угол поворота между векторами a и b, градусы (0 — прямо, 180 — разворот)."""
    na, nb = np.linalg.norm(a, axis=-1), np.linalg.norm(b, axis=-1)
    cos = (a * b).sum(-1) / np.maximum(na * nb, 1e-12)
    return np.degrees(np.arccos(np.clip(cos, -1, 1)))


def evaluate(models: dict, seqs, rolls, horizons, max_h):
    """Сводные MAE по горизонтам, по типам шагов и по углам поворота."""
    # суммы ошибок по горизонтам (векторно по началам t и шагам h внутри каждого глифа)
    s_step = {k: np.zeros(max_h) for k in models}
    s_pos = {k: np.zeros(max_h) for k in models}
    cnt = np.zeros(max_h)
    m1 = {k: [] for k in models}
    angles, jump = [], []
    h_idx = np.arange(max_h)
    for gi, s in enumerate(seqs):
        L = len(s)
        if L < 4:
            continue
        d = s[:, :2]
        t_idx = np.arange(1, L - 2)  # начала: t ≥ 1 и шаг t + 1 — ещё не терминатор
        j = t_idx[:, None] + 1 + h_idx[None]  # номер прогнозируемого шага
        valid = j <= L - 2
        true = d[np.minimum(j, L - 1)] * valid[..., None]
        cnt += valid.sum(0)
        for k in models:
            pr = rolls[k][gi][t_idx] * valid[..., None]
            e = np.abs(pr - true).mean(-1)
            pe = np.linalg.norm(np.cumsum(pr, 1) - np.cumsum(true, 1), axis=-1)
            s_step[k] += (e * valid).sum(0)
            s_pos[k] += (pe * valid).sum(0)
            m1[k].append(e[:, 0])
        # следующий шаг — перелёт к новому контуру, или последний известный шаг — перелёт
        jump.append((s[t_idx, 2] == PEN_UP) | (s[t_idx - 1, 2] == PEN_UP))
        angles.append(turn_angle(d[t_idx], d[t_idx + 1]))
    angles, jump = np.concatenate(angles), np.concatenate(jump)
    m1 = {k: np.concatenate(v) for k, v in m1.items()}
    step_err = {k: s_step[k] / cnt for k in models}
    pos_err = {k: s_pos[k] / cnt for k in models}
    out = {"by_horizon": {}, "curves": {}, "by_angle": {}, "by_type": {}}
    for k in models:
        out["curves"][k] = {"step_mae": step_err[k].tolist(), "pos_mae": pos_err[k].tolist(),
                            "n": cnt.astype(int).tolist()}
        out["by_horizon"][k] = {f"m={h}": {"step_mae": out["curves"][k]["step_mae"][h - 1],
                                           "pos_mae": out["curves"][k]["pos_mae"][h - 1],
                                           "step_mae_px": out["curves"][k]["step_mae"][h - 1] * FIXED_SCALE,
                                           "n": out["curves"][k]["n"][h - 1]} for h in horizons}
        e1 = np.array(m1[k])
        out["by_type"][k] = {"inside_contour": float(e1[~jump].mean()), "around_pen_lift": float(e1[jump].mean())}
    bins = [0, 15, 45, 90, 135, 180.1]
    sel = ~jump
    for k in models:
        e1 = np.array(m1[k])
        out["by_angle"][k] = {f"{bins[i]:g}–{min(bins[i + 1], 180):g}°": float(e1[sel & (angles >= bins[i])
                                                                                 & (angles < bins[i + 1])].mean())
                              for i in range(len(bins) - 1)}
    out["angle_bin_counts"] = {f"{bins[i]:g}–{min(bins[i + 1], 180):g}°": int((sel & (angles >= bins[i])
                                                                                & (angles < bins[i + 1])).sum())
                               for i in range(len(bins) - 1)}
    out["share_pen_lift_targets"] = float(jump.mean())
    return out


# --- графики -----------------------------------------------------------------------------------
def plot_curves(res, path):
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for k, c in res["curves"].items():
        h = np.arange(1, len(c["step_mae"]) + 1)
        axes[0].plot(h, c["step_mae"], "o-", ms=3, color=COLORS[k], label=NAMES[k])
        axes[1].plot(h, c["pos_mae"], "o-", ms=3, color=COLORS[k], label=NAMES[k])
    axes[0].set_title("MAE m-го прогнозируемого шага (Δx, Δy)")
    axes[1].set_title("Ошибка положения вершины через m шагов (накопленная)")
    for a in axes:
        a.set_xlabel("горизонт прогноза m, шагов")
        a.set_ylabel("ед. em/2 (≈31 px на растре 64×64)")
        a.set_yscale("log")
        a.grid(alpha=0.3, which="both")
    axes[0].legend(fontsize=8)
    fig.suptitle("Прогноз контура буквы: ошибка в зависимости от горизонта (тест)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_bars(res, horizons, path):
    keys = list(res["by_horizon"])
    fig, ax = plt.subplots(figsize=(10, 4.5))
    w = 0.8 / len(keys)
    for i, k in enumerate(keys):
        v = [res["by_horizon"][k][f"m={h}"]["step_mae"] for h in horizons]
        ax.bar(np.arange(len(horizons)) + i * w, v, w, color=COLORS[k], label=NAMES[k])
    ax.set_xticks(np.arange(len(horizons)) + 0.4 - w / 2, [f"m = {h}" for h in horizons])
    ax.set_yscale("log")
    ax.set_ylabel("MAE шага, ед. em/2")
    ax.set_title("MAE прогноза шага на горизонтах m = 1, 5, 20")
    ax.legend(fontsize=8, ncol=3)
    ax.grid(alpha=0.3, axis="y", which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_angles(res, path):
    fig, ax = plt.subplots(figsize=(9, 4.5))
    bins = list(res["angle_bin_counts"])
    keys = list(res["by_angle"])
    w = 0.8 / len(keys)
    for i, k in enumerate(keys):
        ax.bar(np.arange(len(bins)) + i * w, [res["by_angle"][k][b] for b in bins], w, color=COLORS[k],
               label=NAMES[k])
    ax.set_xticks(np.arange(len(bins)) + 0.4 - w / 2,
                  [f"{b}\n(n={res['angle_bin_counts'][b]})" for b in bins])
    ax.set_xlabel("угол поворота контура в следующей вершине")
    ax.set_ylabel("MAE шага (m = 1), ед. em/2")
    ax.set_yscale("log")
    ax.set_title("Где прогноз ломается: ошибка на 1 шаг растёт на резких углах")
    ax.legend(fontsize=8, ncol=3)
    ax.grid(alpha=0.3, axis="y", which="both")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_examples(ds, seqs, order, rolls, path, horizon=5, n=6, seed=0):
    """Буквы с резкими углами: прогноз LSTM и повтора на horizon шагов из вершины перед углом."""
    rng = np.random.default_rng(seed)
    cand = []
    for gi, s in enumerate(seqs):
        d = s[:, :2]
        for t in range(1, len(s) - 2 - horizon):
            if s[t, 2] == PEN_UP or s[t - 1, 2] == PEN_UP or (s[t:t + horizon, 2] == PEN_UP).any():
                continue
            ang = turn_angle(d[t], d[t + 1])
            if ang > 80 and np.linalg.norm(d[t]) > 0.1 and np.linalg.norm(d[t + 1]) > 0.1:
                cand.append((gi, t))
    pick = [cand[i] for i in rng.choice(len(cand), min(n, len(cand)), replace=False)]
    fig, axes = plt.subplots(1, len(pick), figsize=(3.2 * len(pick), 3.6))
    for ax, (gi, t) in zip(np.atleast_1d(axes), pick):
        s = seqs[gi]
        for c in stroke3_to_contours(s):
            c = np.vstack([c, c[:1]])
            ax.plot(c[:, 0], c[:, 1], "-", color="0.8", lw=1)
        xy = np.cumsum(s[:, :2], 0)
        ax.plot(xy[t - 2:t + 1, 0], xy[t - 2:t + 1, 1], "k.-", lw=1.5, label="история")
        ax.plot(xy[t:t + 1 + horizon, 0], xy[t:t + 1 + horizon, 1], "g.-", lw=1.5, label="настоящее")
        for k, st in (("lstm", "-"), ("mlp", "--"), ("repeat", ":")):
            p = xy[t] + np.cumsum(rolls[k][gi][t, :horizon], 0)
            p = np.vstack([xy[t], p])
            ax.plot(p[:, 0], p[:, 1], st, marker=".", color=COLORS[k], lw=1.2, label=NAMES[k])
        f, c = ds.data["keys"][ds.index[order[gi]]]
        ax.set_title(f"«{CHARSET[c]}», шрифт {f}, шаг {t}", fontsize=9)
        allp = np.concatenate(stroke3_to_contours(s))
        lo, hi = allp.min(0), allp.max(0)
        pad = 0.25 * (hi - lo).max()
        ax.set_xlim(lo[0] - pad, hi[0] + pad)  # прогнозы, «улетевшие» за пределы буквы, обрезаются
        ax.set_ylim(lo[1] - pad, hi[1] + pad)
        ax.set_aspect("equal")
        ax.axis("off")
    fig.legend(*np.atleast_1d(axes)[0].get_legend_handles_labels(), fontsize=8, loc="lower center", ncol=5)
    fig.suptitle(f"Прогноз на {horizon} шагов из вершины перед резким углом (> 80°)")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_training(cfg, kinds, path):
    import pandas as pd

    fig, ax = plt.subplots(figsize=(7, 4))
    for k in kinds:
        p = LOG_ROOT / "runs" / f"{cfg['name']}_{k}.csv"
        if p.exists():
            df = pd.read_csv(p)
            ax.plot(df.epoch, df.train_mse, "--", color=COLORS[k], alpha=0.6)
            ax.plot(df.epoch, df.val_mse, "-", color=COLORS[k], label=NAMES[k])
    ax.set_xlabel("эпоха")
    ax.set_ylabel("MSE (нормированные Δ)")
    ax.set_title("Обучение прогнозных моделей (пунктир — train, линия — val)")
    ax.legend(fontsize=8)
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


# --- главная -------------------------------------------------------------------------------------
def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="stroke_forecast.yaml")
    ap.add_argument("--stage", choices=["train", "eval", "all"], default="all")
    ap.add_argument("--mini", action="store_true", help="отладка на data/mini")
    ap.add_argument("--models", nargs="*")
    ap.add_argument("--device")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    cfg.setdefault("val_max_items", 3000)
    root = DATA_ROOT / "processed" / "v1"
    ckpt_dir = CKPT_ROOT / "stroke_forecast"
    fig_prefix, report = FIG_ROOT / "strokes_forecast", PROJECT_ROOT / "reports" / "strokes_forecast.json"
    if args.mini:
        root, ckpt_dir = DATA_ROOT / "mini", CKPT_ROOT / "stroke_forecast" / "mini"
        cfg.update(name=cfg["name"] + "_mini", epochs=1, steps_per_epoch=5, eval_max_items=200, eval_split="test")
        fig_prefix = ckpt_dir / "strokes_forecast"
        report = ckpt_dir / "strokes_forecast.json"
    kinds = args.models or cfg["models"]
    device = get_device(args.device)
    log = get_logger("stroke_forecast", LOG_ROOT / "runs" / f"{cfg['name']}_{time.strftime('%Y%m%d_%H%M%S')}.log")
    cfg["delta_scale"] = delta_scale(root, cfg["eps"], cfg["max_len"])
    cfg["root"] = str(root)
    log.info("устройство %s, нормировка Δ s = %.4f", device, cfg["delta_scale"])

    if args.stage in ("train", "all"):
        t0 = time.time()
        for k in kinds:
            train_one(k, cfg, root, ckpt_dir, device, log)
        log.info("обучение заняло %.1f мин", (time.time() - t0) / 60)
    if args.stage == "train":
        return

    seed_everything(cfg["seed"])
    models, train_info = {}, {}
    for k in kinds:
        ck = load_checkpoint(ckpt_dir / k / "best.pt")
        m = make_forecaster(k, ck["config"]).to(device)
        m.load_state_dict(ck["state_dict"])
        models[k] = m.eval()
        last = load_checkpoint(ckpt_dir / k / "last.pt")
        train_info[k] = {"best_epoch": ck["epoch"], "epochs": last["epoch"] + 1, "val_mse": ck["best_val"],
                         "minutes": round(last["elapsed"] / 60, 2), "n_params": ck.get("n_params")}
    models["repeat"] = models["linear"] = None
    ds = StrokeDataset(root, cfg["eval_split"], cfg["eps"], cfg["max_len"], include_extra=False,
                       max_items=cfg["eval_max_items"], seed=cfg["seed"])
    horizons = cfg["horizons"]
    max_h = max(horizons)
    rolls, seqs, order = collect_rollouts(models, ds, cfg["delta_scale"], max_h, device)
    res = evaluate(models, seqs, rolls, horizons, max_h)
    plot_curves(res, f"{fig_prefix}_mae.png")
    plot_bars(res, horizons, f"{fig_prefix}_bars.png")
    plot_angles(res, f"{fig_prefix}_corners.png")
    plot_examples(ds, seqs, order, rolls, f"{fig_prefix}_examples.png")
    plot_training(cfg, kinds, f"{fig_prefix}_training.png")
    out = {"config": {k: v for k, v in cfg.items() if not k.startswith("_")},
           "units": "единицы данных: 1 = em/2 (≈ 31 px на растре 64×64); step_mae_px — в пикселях",
           "eps_em": EPS / 2, "max_len": MAX_LEN, "n_glyphs": len(seqs), "split": cfg["eval_split"],
           "train": train_info, **{k: v for k, v in res.items() if k != "curves"}, "curves": res["curves"]}
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(out, ensure_ascii=False, indent=1), encoding="utf-8")
    for k in res["by_horizon"]:
        log.info("%-8s %s", k, "  ".join(f"m={h}: {res['by_horizon'][k][f'm={h}']['step_mae']:.4f}"
                                         for h in horizons))
    log.info("отчёт: %s", report)


if __name__ == "__main__":
    sys.exit(main())
