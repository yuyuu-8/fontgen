"""Графики для отчёта по генератору (условный VAE / VAE-GAN): сетки, K = 1/3/5, сэмплы из N(0, I), кривые.

Запуск:  python experiments/cvae_figures.py --model cvae_base
"""

from __future__ import annotations

import argparse

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402

from fontgen.data.charsets import CHAR_ID, CYRILLIC, LATIN, ids  # noqa: E402
from fontgen.data.loaders import load_arrays  # noqa: E402
from fontgen.models.cvae import FontCVAE  # noqa: E402
from fontgen.utils import CKPT_ROOT, LOG_ROOT, load_checkpoint, seed_everything  # noqa: E402
from fontgen.viz import compare_rows, glyph_grid, save_fig  # noqa: E402

REFS = "AHORS"


def load_model(name):
    ck = load_checkpoint(CKPT_ROOT / name / "best.pt")
    m = FontCVAE(z_dim=ck["config"].get("z_dim", 128), inject_char=ck["config"].get("inject_char", False))
    m.load_state_dict(ck["state_dict"])
    return m.eval()


@torch.no_grad()
def gen_for(model, images, f, ref_chars, tgt_chars):
    rid = ids(ref_chars)
    refs = torch.from_numpy(images[f, rid].astype(np.float32) / 255)[None, :, None]
    out = model.complete_alphabet(refs, torch.tensor([rid]), ids(tgt_chars))
    return out[0, :, 0].numpy()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="cvae_base")
    ap.add_argument("--n-fonts", type=int, default=8)
    a = ap.parse_args()
    seed_everything(0)
    model = load_model(a.model)
    tag = a.model
    images, mask, df = load_arrays()
    test = df[(df.split == "test") & ~df.is_extra.astype(bool)]
    ref_ids = ids(REFS)
    cyr_test = test[test.has_cyrillic & mask[np.ix_(test.font_id, ref_ids)].all(1)]
    rng = np.random.default_rng(0)
    pick = rng.choice(cyr_test.font_id.to_numpy(), min(a.n_fonts, len(cyr_test)), replace=False)

    # 1. латиница → кириллица на тестовых шрифтах
    for part, chars in (("cyr_a", CYRILLIC[:18]), ("cyr_b", CYRILLIC[18:])):
        refs = np.stack([images[f, ref_ids] for f in pick]) / 255
        gen = np.stack([gen_for(model, images, f, REFS, chars) for f in pick])
        real = np.stack([images[f, ids(chars)] for f in pick]) / 255
        rmask = np.stack([mask[f, ids(chars)] for f in pick])
        compare_rows(refs, gen, real, REFS, chars, real_mask=rmask,
                     title=f"{tag}: образцы A H O R S → сгенерированная кириллица → настоящая (test)",
                     name=f"{tag}_lat2cyr_{part}.png")

    # 2. внутри алфавита — латиница
    lat_targets = "".join(c for c in LATIN if c not in REFS)
    lat_test = test[mask[np.ix_(test.font_id, ref_ids)].all(1)]
    pick_l = rng.choice(lat_test.font_id.to_numpy(), a.n_fonts, replace=False)
    compare_rows(np.stack([images[f, ref_ids] for f in pick_l]) / 255,
                 np.stack([gen_for(model, images, f, REFS, lat_targets) for f in pick_l]),
                 np.stack([images[f, ids(lat_targets)] for f in pick_l]) / 255, REFS, lat_targets,
                 real_mask=np.stack([mask[f, ids(lat_targets)] for f in pick_l]),
                 title=f"{tag}: внутри алфавита — образцы A H O R S → остальная латиница (test)",
                 name=f"{tag}_latin.png")

    # 3. K = 1, 3, 5
    show = "ЖЩФЫЮБДЯ"
    rows, labels = [], []
    for f in pick[:4]:
        for k in (1, 3, 5):
            rows.append(gen_for(model, images, f, REFS[:k], show))
            labels.append(f"{df.family[f][:14]}, K={k}")
        rows.append(images[f, ids(show)] / 255)
        labels.append(f"{df.family[f][:14]}, оригинал")
    glyph_grid(np.stack(rows), row_labels=labels, col_chars=show,
               title=f"{tag}: влияние числа образцов K (образцы — первые K из A H O R S)", name=f"{tag}_k_compare.png")

    # 4. несуществующие шрифты: z ~ N(0, I)
    torch.manual_seed(0)
    word = "ШРИФТАБЖЯ"
    z = torch.randn(8, model.z_dim)
    with torch.no_grad():
        smp = model.decode_many(z, torch.tensor([ids(word)] * 8))[:, :, 0].numpy()
    glyph_grid(smp, row_labels=[f"z ~ N(0, I) #{i + 1}" for i in range(8)], col_chars=word,
               title=f"{tag}: несуществующие шрифты — z из априорного распределения", name=f"{tag}_prior_samples.png")

    # 5. кривые обучения (BCE, KL, ELBO отдельно)
    csv = LOG_ROOT / "runs" / f"{a.model}.csv"
    if csv.exists():
        d = pd.read_csv(csv)
        cols = [("recon", "Реконструкция (BCE на изображение)"), ("kl", "KL(q(z|образцы) ‖ N(0, I))"),
                ("elbo_val", "−ELBO / T на val"), ("beta", "β (KL-отжиг)")]
        cols = [(c, t) for c, t in cols if any(x.startswith(c) for x in d.columns)]
        fig, axes = plt.subplots(1, len(cols), figsize=(4.2 * len(cols), 3.3))
        for ax, (c, title) in zip(axes, cols):
            for col in [x for x in d.columns if x.startswith(c)]:
                ax.plot(d["epoch"], d[col], label=col)
            ax.set_title(title, fontsize=10)
            ax.set_xlabel("эпоха (500 шагов)")
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8)
        fig.tight_layout()
        save_fig(fig, f"{tag}_curves.png")
    _ = CHAR_ID
    print("готово:", tag)


if __name__ == "__main__":
    main()
