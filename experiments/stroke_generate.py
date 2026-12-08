"""Генерация букв как последовательностей штрихов (SketchRNN-декодер + смесь гауссиан).

Запуск:
  python experiments/stroke_generate.py train [--variant base|style] [--mini]   # с продолжением по last.pt
  python experiments/stroke_generate.py eval [--mini]                           # оценка всех обученных вариантов

Варианты: base — без стиля (z_dim = 0, буква задаётся только эмбеддингом символа);
style — условие на вектор стиля z = μ условного VAE (checkpoints/cvae_base/best.pt) по буквам A H O R S шрифта
(обучается, только если чекпойнт VAE существует; его веса копируются в чекпойнт модели).
Чекпойнты: checkpoints/stroke_lstm/<вариант>/{last,best}.pt. Результаты: reports/figures/strokes_gen_*.png,
reports/strokes_gen.json.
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
import pandas as pd
import torch

from fontgen.data.charsets import CHARSET, LATIN_IDS, UNIQUE_CYR_IDS, ids
from fontgen.data.loaders import load_arrays
from fontgen.data.strokes import (
    MAX_LEN,
    PEN_UP,
    StrokeDataset,
    bucket_batches,
    delta_scale,
    get_sequence,
    rasterize_stroke3,
    stroke3_to_contours,
)
from fontgen.models.lstm_strokes import StrokeLSTMGenerator, build_sketch_rnn, encode_steps, start_token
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

TAUS = [0.1, 0.4, 0.7, 1.0]
SHOW_LAT = "ABGKMRSW"
SHOW_CYR = "БДЖЗЛФЩЯ"


# --- стиль ---------------------------------------------------------------------------------------
def load_cvae(path: Path):
    from fontgen.models.cvae import FontCVAE

    ck = load_checkpoint(path)
    c = ck["config"]
    m = FontCVAE(c.get("z_dim", 128), c.get("inject_char", False))
    m.load_state_dict(ck["state_dict"])
    return m.eval(), ck


@torch.no_grad()
def font_styles(cvae, root, letters: str, device) -> tuple[torch.Tensor, np.ndarray]:
    """μ условного VAE по буквам letters для каждого шрифта → (Z [F, z], есть ли хоть один образец [F])."""
    images, mask, _ = load_arrays(str(root))
    rid = ids(letters)
    cvae = cvae.to(device)
    zs = []
    for i in range(0, len(images), 256):
        r = torch.from_numpy(images[i:i + 256][:, rid].astype(np.float32) / 255.0)[:, :, None].to(device)
        m = torch.from_numpy(mask[i:i + 256][:, rid]).to(device)
        ref_ids = torch.tensor(rid, device=device).expand(len(r), -1)
        mu, _ = cvae.encode(r, ref_ids, m)
        zs.append(mu.cpu())
    return torch.cat(zs), mask[:, rid].any(1)


# --- обучение ------------------------------------------------------------------------------------
def batch_loss(model, b, scale, device, Z=None):
    seq, lengths = b["seq"].to(device), b["length"].to(device)
    x_in = encode_steps(torch.cat([start_token(len(seq), device), seq[:, :-1]], 1), scale)
    z = None if Z is None else Z[b["font_id"]].to(device)
    params, _ = model(x_in, b["char_id"].to(device), z)
    mask = torch.arange(seq.shape[1], device=device)[None] < lengths[:, None]
    return model.loss(params, seq, mask, scale)


@torch.no_grad()
def validate(model, ds, scale, device, Z=None, bs=256):
    model.eval()
    nll, ce, n = 0.0, 0.0, 0
    for idx in bucket_batches(ds.lengths(), bs):
        a, b = batch_loss(model, ds.batch(idx), scale, device, Z)
        nll, ce, n = nll + a.item() * len(idx), ce + b.item() * len(idx), n + len(idx)
    model.train()
    return nll / n, ce / n


def train(cfg: dict, root: Path, ckpt_dir: Path, device, log) -> None:
    seed_everything(cfg["seed"])
    rng = np.random.default_rng(cfg["seed"])
    Z, extra_ck = None, {}
    train_ds = StrokeDataset(root, "train", cfg["eps"], cfg["max_len"], cfg["include_extra"])
    val_ds = StrokeDataset(root, "val", cfg["eps"], cfg["max_len"], include_extra=False,
                           max_items=cfg.get("val_max_items", 3000))
    if cfg["z_dim"]:
        cvae, cvae_ck = load_cvae(PROJECT_ROOT / cfg["cvae_ckpt"])
        assert cvae.z_dim == cfg["z_dim"], "z_dim не совпадает с условным VAE"
        Z, has = font_styles(cvae, root, cfg["style_refs"], device)
        cfg["cvae_epoch"] = int(cvae_ck.get("epoch", -1))
        cfg["cvae_inject_char"] = bool(cvae_ck["config"].get("inject_char", False))
        extra_ck["cvae_state_dict"] = cvae.cpu().state_dict()
        for ds in (train_ds, val_ds):  # шрифты без единого образца A H O R S — без стиля, исключаем
            ds.index = ds.index[has[ds.data["keys"][ds.index, 0]]]
        log.info("стиль: условный VAE эпохи %d, z = μ по %s", cfg["cvae_epoch"], cfg["style_refs"])
    model = build_sketch_rnn(cfg).to(device)
    opt = torch.optim.Adam(model.parameters(), lr=cfg["lr"])
    sched = torch.optim.lr_scheduler.ExponentialLR(opt, cfg["lr_decay"])
    start_epoch, best, bad, elapsed = 0, float("inf"), 0, 0.0
    if (ckpt_dir / "last.pt").exists():
        ck = load_checkpoint(ckpt_dir / "last.pt")
        model.load_state_dict(ck["state_dict"])
        opt.load_state_dict(ck["optimizer"])
        sched.load_state_dict(ck["scheduler"])
        start_epoch, best, bad, elapsed = ck["epoch"] + 1, ck["best_val"], ck["bad_epochs"], ck["elapsed"]
        if cfg["z_dim"]:  # продолжаем с тем же энкодером стиля, что и начинали
            cvae, _ = load_cvae(PROJECT_ROOT / cfg["cvae_ckpt"])
            cvae.load_state_dict(ck["cvae_state_dict"])
            Z, _ = font_styles(cvae, root, cfg["style_refs"], device)
            extra_ck["cvae_state_dict"] = ck["cvae_state_dict"]
            cfg["cvae_epoch"] = ck["config"]["cvae_epoch"]
        rng = np.random.default_rng((cfg["seed"], start_epoch))
        log.info("продолжаем с эпохи %d (прошло %.1f мин)", start_epoch, elapsed / 60)
    n_par = sum(p.numel() for p in model.parameters())
    log.info("%s: %d параметров, train %d глифов, val %d", cfg["variant"], n_par, len(train_ds), len(val_ds))
    csv = CSVLogger(LOG_ROOT / "runs" / f"{cfg['name']}_{cfg['variant']}.csv")
    batches: list = []
    for epoch in range(start_epoch, cfg["epochs"]):
        if elapsed > cfg["max_minutes"] * 60 or bad >= cfg["patience"]:
            log.info("остановка: %s", "бюджет времени" if bad < cfg["patience"] else "нет улучшения на val")
            break
        t0 = time.monotonic()
        nlls, ces = [], []
        model.train()
        for _ in range(cfg["steps_per_epoch"]):
            if not batches:
                batches = bucket_batches(train_ds.lengths(), cfg["batch_size"], rng, drop_last=True)
            nll, ce = batch_loss(model, train_ds.batch(batches.pop()), cfg["delta_scale"], device, Z)
            loss = nll + ce
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), cfg["grad_clip"])
            opt.step()
            nlls.append(nll.item())
            ces.append(ce.item())
        sched.step()
        v_nll, v_ce = validate(model, val_ds, cfg["delta_scale"], device, Z)
        elapsed += time.monotonic() - t0
        vl = v_nll + v_ce
        improved = vl < best
        best, bad = (vl, 0) if improved else (best, bad + 1)
        extra = extra_ck | {"best_val": best, "bad_epochs": bad, "elapsed": elapsed, "n_params": n_par,
                            "scheduler": sched.state_dict()}
        save_checkpoint(ckpt_dir / "last.pt", model, cfg, epoch=epoch, optimizer=opt, extra=extra)
        if improved:
            save_checkpoint(ckpt_dir / "best.pt", model, cfg, epoch=epoch, extra=extra)
        csv.log(epoch=epoch, train_nll=float(np.mean(nlls)), train_ce=float(np.mean(ces)), val_nll=v_nll,
                val_ce=v_ce, lr=sched.get_last_lr()[0], minutes=round(elapsed / 60, 2))
        log.info("эпоха %d: train NLL %.3f CE %.3f | val NLL %.3f CE %.3f %s (%.1f мин)", epoch, np.mean(nlls),
                 np.mean(ces), v_nll, v_ce, "*" if improved else "", elapsed / 60)


# --- оценка --------------------------------------------------------------------------------------
def seq_stats(seqs) -> dict:
    lens = np.array([len(s) for s in seqs])
    n_cont = np.array([int((s[:, 2] == PEN_UP).sum()) for s in seqs])
    return {"len_mean": float(lens.mean()), "contours_mean": float(n_cont.mean()),
            "terminated_naturally": float(np.mean(lens < MAX_LEN))}


def acc_by_alphabet(judge, imgs: np.ndarray, cids: np.ndarray) -> dict:
    x = torch.from_numpy(imgs)[:, None].float()
    ok = judge.char_correct(x, torch.from_numpy(cids)).numpy()
    lat = np.isin(cids, LATIN_IDS)
    uniq = np.isin(cids, UNIQUE_CYR_IDS)
    return {"all": float(ok.mean()), "latin": float(ok[lat].mean()) if lat.any() else None,
            "cyrillic": float(ok[~lat].mean()) if (~lat).any() else None,
            "cyrillic_unique": float(ok[uniq].mean()) if uniq.any() else None, "n": len(ok)}


def draw_cell(ax, img=None, seq=None):
    if img is not None:
        ax.imshow(1 - img, cmap="gray", vmin=0, vmax=1)
    if seq is not None:
        for c in stroke3_to_contours(seq):
            c = np.vstack([c, c[:1]])
            ax.plot(32 + 31 * c[:, 0], 35 - 31 * c[:, 1], "-", lw=0.7)
        ax.set_xlim(0, 63)
        ax.set_ylim(63, 0)
    ax.set_xticks([])
    ax.set_yticks([])


def fig_tau_grid(gen, letters: str, path: Path, title: str, n_samples: int = 2):
    """Строки — τ, столбцы — буквы (по n_samples образца): залитый растр + контур."""
    cids = ids(letters)
    fig, axes = plt.subplots(len(TAUS), len(cids) * n_samples,
                             figsize=(1.1 * len(cids) * n_samples, 1.25 * len(TAUS)))
    for i, tau in enumerate(TAUS):
        z = None
        if gen.uses_style:
            z = gen._style_z[:n_samples].repeat(len(cids), 1)
        cc = torch.tensor(cids).repeat_interleave(n_samples)  # c0 c0 c1 c1 …; у стилевой — z0 z1 z0 z1 …
        seqs = gen.generate_strokes(cc, z, tau)
        for j, s in enumerate(seqs):
            ax = axes[i, j]
            draw_cell(ax, rasterize_stroke3(s), s)
            if i == 0:
                ax.set_title(f"«{CHARSET[int(cc[j])]}»", fontsize=8)
            if j == 0:
                ax.set_ylabel(f"τ = {tau}", fontsize=9)
    fig.suptitle(title, fontsize=10)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_real_vs_gen(gen, root, ds_keys: dict, path: Path, letters: str, fonts: list[int], tau: float, z=None):
    """Для стилевой модели: строки — шрифты; сверху настоящий контур, снизу сгенерированный."""
    cids = ids(letters)
    fig, axes = plt.subplots(2 * len(fonts), len(cids), figsize=(1.05 * len(cids), 2.2 * len(fonts)))
    data = ds_keys["data"]
    for r, f in enumerate(fonts):
        zz = None if z is None else z[f][None].repeat(len(cids), 1)
        seqs = gen.generate_strokes(torch.tensor(cids), zz, tau)
        for j, c in enumerate(cids):
            g = ds_keys["map"].get((f, c))
            ax = axes[2 * r, j]
            if g is not None:
                s = get_sequence(data, g)
                draw_cell(ax, rasterize_stroke3(s))
            else:
                draw_cell(ax)
            if j == 0:
                ax.set_ylabel(f"шрифт {f}\nнастоящая", fontsize=7)
            if r == 0:
                ax.set_title(f"«{CHARSET[c]}»", fontsize=8)
            ax = axes[2 * r + 1, j]
            draw_cell(ax, rasterize_stroke3(seqs[j]))
            if j == 0:
                ax.set_ylabel("LSTM", fontsize=7)
    fig.suptitle(f"Настоящие и сгенерированные контуры (стиль — μ условного VAE по A H O R S), τ = {tau}",
                 fontsize=9)
    fig.tight_layout()
    fig.savefig(path, dpi=110)
    plt.close(fig)


def fig_accuracy(res: dict, path: Path):
    fig, ax = plt.subplots(figsize=(7.5, 4.3))
    styles = {"latin": "-", "cyrillic": "--"}
    colors = {"base": "#1f77b4", "style": "#d62728"}
    for v, r in res["variants"].items():
        for a, st in styles.items():
            ax.plot(TAUS, [r["by_tau"][str(t)]["judge_acc"][a] for t in TAUS], st, marker="o",
                    color=colors.get(v, "k"), label=f"{'без стиля' if v == 'base' else 'со стилем'}: "
                                                    f"{'латиница' if a == 'latin' else 'кириллица'}")
    ref = res.get("reference", {})
    if "real_outlines" in ref:
        for a, st in styles.items():
            ax.axhline(ref["real_outlines"][a], ls=st, color="0.5", lw=1,
                       label=f"настоящие контуры: {'латиница' if a == 'latin' else 'кириллица'}")
    ax.set_xlabel("температура τ")
    ax.set_ylabel("точность судьи (CharCNN)")
    ax.set_ylim(0, 1.02)
    ax.set_title("Узнаваемость сгенерированных букв судьёй в зависимости от τ")
    ax.grid(alpha=0.3)
    ax.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def fig_training(cfg, variants, path):
    fig, axes = plt.subplots(1, 2, figsize=(11, 4))
    for v in variants:
        p = LOG_ROOT / "runs" / f"{cfg['name']}_{v}.csv"
        if not p.exists():
            continue
        df = pd.read_csv(p)
        for ax, col in zip(axes, ("nll", "ce")):
            ax.plot(df.epoch, df[f"train_{col}"], "--", alpha=0.6, label=f"{v}: train")
            ax.plot(df.epoch, df[f"val_{col}"], "-", label=f"{v}: val")
    axes[0].set_title("NLL смеси гауссиан для (Δx, Δy), на шаг")
    axes[1].set_title("Перекрёстная энтропия пера (3 класса), на шаг")
    for a in axes:
        a.set_xlabel("эпоха")
        a.grid(alpha=0.3)
        a.legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def evaluate(cfg, root, ckpt_root: Path, fig_prefix: str, report: Path, device, log, n_per_char: int,
             n_fonts: int, run_protocol: bool):
    from fontgen.metrics import GlyphJudge

    judge_path = CKPT_ROOT / "judge_char_cnn" / "best.pt"
    judge = GlyphJudge(device=str(device)) if judge_path.exists() else None
    if judge is None:
        log.warning("судьи нет — точность не считается")
    images, mask, df = load_arrays(str(root))
    test = StrokeDataset(root, "test", cfg["eps"], cfg["max_len"], include_extra=False)
    data = test.data
    kmap = {tuple(map(int, data["keys"][g])): g for g in test.index}
    res = {"reference": {}, "variants": {}, "taus": TAUS, "split": "test"}
    # опорная точность: изображения датасета и наши растры настоящих контуров (одно нормирование)
    if judge is not None:
        keys = data["keys"][test.index]
        real = np.stack([rasterize_stroke3(get_sequence(data, g)) for g in test.index])
        res["reference"]["real_outlines"] = acc_by_alphabet(judge, real, keys[:, 1])
        real_eo = np.stack([rasterize_stroke3(get_sequence(data, g), fill="evenodd") for g in test.index])
        res["reference"]["real_outlines_evenodd"] = acc_by_alphabet(judge, real_eo, keys[:, 1])
        ds_imgs = images[keys[:, 0], keys[:, 1]].astype(np.float32) / 255.0
        res["reference"]["dataset_images"] = acc_by_alphabet(judge, ds_imgs, keys[:, 1])
        log.info("опорная точность судьи: растры контуров %.3f, изображения датасета %.3f",
                 res["reference"]["real_outlines"]["all"], res["reference"]["dataset_images"]["all"])
    res["reference"]["real_stats"] = seq_stats([get_sequence(data, g) for g in test.index])
    variants = [v for v in ("base", "style") if (ckpt_root / v / "best.pt").exists()]
    rng = np.random.default_rng(cfg["seed"])
    # тестовые шрифты с кириллицей и всеми A H O R S — для стилевой модели
    tdf = df[(df.split == "test") & ~df.is_extra.astype(bool) & df.has_cyrillic.astype(bool)]
    tf = tdf.font_id.to_numpy()
    tf = tf[mask[np.ix_(tf, ids(cfg["style_refs"]))].all(1)]
    tf = np.sort(rng.choice(tf, min(n_fonts, len(tf)), replace=False))
    for v in variants:
        seed_everything(cfg["seed"])
        path = ckpt_root / v / "best.pt"
        gen = StrokeLSTMGenerator.load(path, device=str(device))
        ck = load_checkpoint(path)
        last = load_checkpoint(ckpt_root / v / "last.pt")
        r = {"best_epoch": ck["epoch"], "epochs": last["epoch"] + 1, "minutes": round(last["elapsed"] / 60, 2),
             "val_loss": ck["best_val"], "n_params": ck.get("n_params"), "by_tau": {}}
        z_all = None
        if gen.uses_style:
            r["cvae_epoch"] = ck["config"].get("cvae_epoch")
            refs = torch.from_numpy(images[np.ix_(tf, ids(cfg["style_refs"]))].astype(np.float32) / 255.0)[:, :, None]
            z_f = gen.style(refs, torch.tensor(ids(cfg["style_refs"])).expand(len(tf), -1)).cpu()
            z_all = {int(f): z_f[i] for i, f in enumerate(tf)}
            cids = np.tile(np.arange(len(CHARSET)), len(tf))
            fids = np.repeat(tf, len(CHARSET))
            zz = z_f.repeat_interleave(len(CHARSET), 0)
            gen._style_z = z_f
        else:
            cids = np.repeat(np.arange(len(CHARSET)), n_per_char)
            fids, zz = None, None
        for tau in TAUS:
            t0 = time.monotonic()
            seqs = gen.generate_strokes(torch.from_numpy(cids), zz, tau)
            imgs = np.stack([rasterize_stroke3(s) for s in seqs])
            rt = {"stats": seq_stats(seqs), "seconds": round(time.monotonic() - t0, 1)}
            if judge is not None:
                rt["judge_acc"] = acc_by_alphabet(judge, imgs, cids)
                imgs_eo = np.stack([rasterize_stroke3(s, fill="evenodd") for s in seqs])
                rt["judge_acc_evenodd"] = acc_by_alphabet(judge, imgs_eo, cids)
            if fids is not None:  # L1 к растру настоящего контура того же шрифта (одно нормирование)
                l1 = [np.abs(imgs[i] - rasterize_stroke3(get_sequence(data, kmap[(int(f), int(c))]))).mean()
                      for i, (f, c) in enumerate(zip(fids, cids)) if (int(f), int(c)) in kmap]
                rt["l1_vs_real_outline"] = float(np.mean(l1))
            r["by_tau"][str(tau)] = rt
            log.info("%s τ=%.1f: %s", v, tau, json.dumps(rt, ensure_ascii=False))
        # рисунки
        name = "без стиля" if v == "base" else "со стилем (μ условного VAE)"
        if not gen.uses_style:
            fig_tau_grid(gen, SHOW_LAT, Path(f"{fig_prefix}_{v}_latin.png"),
                         f"LSTM-генератор {name}: латиница при разных τ (по 2 образца на букву)")
            fig_tau_grid(gen, SHOW_CYR, Path(f"{fig_prefix}_{v}_cyrillic.png"),
                         f"LSTM-генератор {name}: кириллица при разных τ (по 2 образца на букву)")
        else:
            fig_tau_grid(gen, SHOW_LAT, Path(f"{fig_prefix}_{v}_latin.png"),
                         f"LSTM-генератор {name}: латиница при разных τ (2 тестовых шрифта)")
            fig_tau_grid(gen, SHOW_CYR, Path(f"{fig_prefix}_{v}_cyrillic.png"),
                         f"LSTM-генератор {name}: кириллица при разных τ (2 тестовых шрифта)")
            fig_real_vs_gen(gen, root, {"data": data, "map": kmap}, Path(f"{fig_prefix}_{v}_fonts.png"),
                            "AHORS" + SHOW_CYR, [int(f) for f in tf[:4]], 0.1, z_all)
        if run_protocol and judge is not None:  # единая оценка проекта (сценарии latin и lat2cyr, K = 5)
            from fontgen.metrics import evaluate_generation

            best_tau = max(TAUS, key=lambda t: r["by_tau"][str(t)]["judge_acc"]["all"])
            gen.tau = best_tau
            t0 = time.monotonic()
            table = evaluate_generation(gen, judge, root, "test", ks=(5,), model_name=f"stroke_lstm_{v}",
                                        n_boot=200, device=str(device))
            r["protocol"] = {"tau": best_tau, "rows": table.to_dict("records"),
                             "seconds": round(time.monotonic() - t0, 1)}
            log.info("единая оценка (%s, τ=%.1f):\n%s", v, best_tau,
                     table[["scenario", "subset", "metric", "value"]].to_string())
        res["variants"][v] = r
    if judge is not None and variants:
        fig_accuracy(res, Path(f"{fig_prefix}_accuracy.png"))
    fig_training(cfg, variants, Path(f"{fig_prefix}_training.png"))
    res["config"] = {k: v for k, v in cfg.items() if not k.startswith("_")}
    report.parent.mkdir(parents=True, exist_ok=True)
    report.write_text(json.dumps(res, ensure_ascii=False, indent=1, default=float), encoding="utf-8")
    log.info("отчёт: %s", report)


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["train", "eval"])
    ap.add_argument("--config", default="stroke_lstm.yaml")
    ap.add_argument("--variant", choices=["base", "style"], default="base")
    ap.add_argument("--mini", action="store_true")
    ap.add_argument("--device")
    ap.add_argument("--max-minutes", type=float)
    ap.add_argument("--n-per-char", type=int, default=50)
    ap.add_argument("--n-fonts", type=int, default=50)
    ap.add_argument("--no-protocol", action="store_true", help="не запускать evaluate_generation")
    args = ap.parse_args(argv)
    cfg = load_config(args.config)
    root = DATA_ROOT / "processed" / "v1"
    ckpt_root = CKPT_ROOT / "stroke_lstm"
    fig_prefix, report = str(FIG_ROOT / "strokes_gen"), PROJECT_ROOT / "reports" / "strokes_gen.json"
    if args.mini:
        root, ckpt_root = DATA_ROOT / "mini", CKPT_ROOT / "stroke_lstm" / "mini"
        cfg.update(name=cfg["name"] + "_mini", epochs=1, steps_per_epoch=5)
        fig_prefix, report = str(ckpt_root / "strokes_gen"), ckpt_root / "strokes_gen.json"
        args.n_per_char, args.n_fonts = 4, 3
    if args.max_minutes is not None:
        cfg["max_minutes"] = args.max_minutes
    device = get_device(args.device)
    cfg["delta_scale"] = delta_scale(root, cfg["eps"], cfg["max_len"])
    cfg["root"] = str(root)
    log = get_logger("stroke_generate",
                     LOG_ROOT / "runs" / f"{cfg['name']}_{args.stage}_{time.strftime('%Y%m%d_%H%M%S')}.log")
    if args.stage == "train":
        cfg["variant"] = args.variant
        if args.variant == "style":
            if not (PROJECT_ROOT / cfg["cvae_ckpt"]).exists():
                log.warning("нет чекпойнта условного VAE %s — вариант со стилем не обучается", cfg["cvae_ckpt"])
                return
            cfg["z_dim"] = cfg.get("style_z_dim", 128)
        else:
            cfg["z_dim"] = 0
        log.info("устройство %s, вариант %s, нормировка Δ s = %.4f", device, args.variant, cfg["delta_scale"])
        train(cfg, root, ckpt_root / args.variant, device, log)
    else:
        evaluate(cfg, root, ckpt_root, fig_prefix, report, device, log, args.n_per_char, args.n_fonts,
                 not args.no_protocol and not args.mini)


if __name__ == "__main__":
    sys.exit(main())
