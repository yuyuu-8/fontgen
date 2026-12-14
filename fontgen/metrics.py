"""Метрики и единая оценка генеративных моделей (ТЗ, раздел «Оценка качества»).

GlyphJudge — замороженные классификаторы («судьи»). evaluate_generation — одна функция для всех моделей.
Стиль кириллицы оценивается кириллическим классификатором гарнитур; модели без вектора стиля (RBM, LSTM
без z) — только точностью символов и FID; FID считается по всему набору сценария, не по отдельным буквам.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Protocol

import numpy as np
import pandas as pd
import torch
from scipy import linalg
from skimage.metrics import structural_similarity

from fontgen.data.charsets import (
    CHARSET,
    CYRILLIC_IDS,
    EVAL_REFS,
    LATIN_IDS,
    STYLE_LETTERS_CYR,
    STYLE_LETTERS_LAT,
    TWIN_CYR_IDS,
    UNIQUE_CYR_IDS,
    VISUAL_CLASS,
    ids,
)
from fontgen.data.loaders import DEFAULT_ROOT, load_arrays
from fontgen.models.classifiers import CharCNN, TypefaceCNN
from fontgen.utils import CKPT_ROOT, get_device, load_checkpoint

VC = torch.tensor(VISUAL_CLASS)


class Generator(Protocol):
    uses_style: bool

    def generate(self, refs: torch.Tensor, ref_ids: torch.Tensor, target_ids: torch.Tensor,
                 ref_mask: torch.Tensor | None = None) -> torch.Tensor:
        """refs [B,K,1,64,64], ref_ids [B,K], target_ids [B,T] → [B,T,1,64,64] в [0, 1]."""


# --- судья -------------------------------------------------------------------------------------
class GlyphJudge:
    def __init__(self, char_ckpt: str | Path = CKPT_ROOT / "judge_char" / "best.pt",
                 style_ckpt: str | Path | None = CKPT_ROOT / "judge_style_lat" / "best.pt",
                 style_cyr_ckpt: str | Path | None = CKPT_ROOT / "judge_style_cyr" / "best.pt",
                 device: str | None = None):
        self.device = get_device(device)
        self.char = self._load(CharCNN(), char_ckpt)
        self.style = {}
        if style_ckpt and Path(style_ckpt).exists():
            self.style["lat"] = self._load(TypefaceCNN(), style_ckpt)
        if style_cyr_ckpt and Path(style_cyr_ckpt).exists():
            self.style["cyr"] = self._load(TypefaceCNN(), style_cyr_ckpt)

    def _load(self, model, path):
        ck = load_checkpoint(path)
        model.load_state_dict(ck["state_dict"])
        return model.to(self.device).eval()

    @torch.no_grad()
    def _batched(self, fn, x: torch.Tensor, bs: int = 512) -> torch.Tensor:
        return torch.cat([fn(x[i:i + bs].to(self.device)).cpu() for i in range(0, len(x), bs)])

    def predict_visual(self, images: torch.Tensor) -> torch.Tensor:
        return self._batched(lambda x: self.char(x).argmax(1), images)

    def char_correct(self, images: torch.Tensor, char_ids: torch.Tensor) -> torch.Tensor:
        return self.predict_visual(images) == VC[char_ids.cpu()]

    def char_accuracy(self, images: torch.Tensor, char_ids: torch.Tensor) -> float:
        return float(self.char_correct(images, char_ids).float().mean())

    def predict_style(self, font_images: torch.Tensor, alphabet: str = "lat") -> torch.Tensor:
        """font_images [B, 8, 64, 64] (буквы STYLE_LETTERS_LAT или _CYR) → категория [B]."""
        return self._batched(lambda x: self.style[alphabet](x).argmax(1), font_images, 256)

    def style_accuracy(self, font_images: torch.Tensor, categories: torch.Tensor, alphabet: str = "lat") -> float:
        return float((self.predict_style(font_images, alphabet) == categories.cpu()).float().mean())

    def features(self, images: torch.Tensor) -> torch.Tensor:
        """Предпоследний слой CNN (256) — для FID."""
        return self._batched(self.char.features, images)


def frechet_distance(f1: np.ndarray, f2: np.ndarray) -> float:
    mu1, mu2 = f1.mean(0), f2.mean(0)
    s1, s2 = np.cov(f1, rowvar=False), np.cov(f2, rowvar=False)
    covmean = linalg.sqrtm(s1 @ s2)
    covmean = (covmean[0] if isinstance(covmean, tuple) else covmean).real
    return float(((mu1 - mu2) ** 2).sum() + np.trace(s1 + s2 - 2 * covmean))


def ssim(a: np.ndarray, b: np.ndarray) -> float:
    return float(structural_similarity(a, b, data_range=1.0))


def bootstrap_ci(per_font: np.ndarray, n_boot: int = 1000, seed: int = 0) -> tuple[float, float]:
    per_font = per_font[~np.isnan(per_font)]
    if len(per_font) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    means = per_font[rng.integers(0, len(per_font), (n_boot, len(per_font)))].mean(1)
    return float(np.percentile(means, 2.5)), float(np.percentile(means, 97.5))


# --- единая оценка -----------------------------------------------------------------------------
@dataclass
class Scenario:
    name: str
    gen_ids: list[int]  # что генерировать (для стиля нужны и буквы-образцы)
    target_ids: list[int]  # по чему считать L1/SSIM/точность символов
    subsets: dict[str, list[int]]
    style_alphabet: str
    cyrillic_only: bool


def scenarios(refs: str = EVAL_REFS) -> dict[str, Scenario]:
    ref_ids = set(ids(refs))
    lat_targets = [i for i in LATIN_IDS if i not in ref_ids]  # 21 буква
    return {
        "latin": Scenario("latin", LATIN_IDS, lat_targets, {"all": lat_targets}, "lat", False),
        "lat2cyr": Scenario("lat2cyr", CYRILLIC_IDS, CYRILLIC_IDS,
                            {"all": CYRILLIC_IDS, "twins": TWIN_CYR_IDS, "unique": UNIQUE_CYR_IDS}, "cyr", True),
    }


@torch.no_grad()
def evaluate_generation(gen: Generator, judge: GlyphJudge, root: str | Path = DEFAULT_ROOT, split: str = "test",
                        scenario_names=("latin", "lat2cyr"), ks=(1, 3, 5), refs: str = EVAL_REFS,
                        model_name: str = "model", batch: int = 32, n_boot: int = 1000, device=None,
                        return_glyphs: bool = False):
    """Возвращает таблицу метрик (и, при return_glyphs, таблицу по каждому глифу для анализа ошибок).

    Строки: model, scenario, K, subset, metric, value, ci_low, ci_high, n_fonts, n_glyphs.
    """
    device = get_device(device)
    if hasattr(gen, "eval"):
        gen.eval()  # BatchNorm/Dropout — в режиме вывода
    images, mask, df = load_arrays(str(root))
    df = df[(df.split == split) & (~df.get("is_extra", pd.Series(False, index=df.index)).astype(bool))]
    rows, glyph_rows = [], []
    for sname in scenario_names:
        sc = scenarios(refs)[sname]
        for k in ks:
            ref_ids = ids(refs[:k])
            sub = df[df.has_cyrillic.astype(bool)] if sc.cyrillic_only else df
            fonts = sub.font_id.to_numpy()
            # один и тот же набор шрифтов при любом K: у каждого есть все буквы-образцы (A H O R S)
            fonts = fonts[mask[np.ix_(fonts, ids(refs))].all(1)]
            if len(fonts) == 0:
                continue
            gen_ids = torch.tensor(sc.gen_ids)
            outs = []
            for i in range(0, len(fonts), batch):
                fb = fonts[i:i + batch]
                r = torch.from_numpy(images[np.ix_(fb, ref_ids)].astype(np.float32) / 255.0)[:, :, None]
                rid = torch.tensor(ref_ids).expand(len(fb), -1)
                tid = gen_ids.expand(len(fb), -1)
                outs.append(gen.generate(r.to(device), rid.to(device), tid.to(device)).float().cpu())
            fake = torch.cat(outs)[:, :, 0]  # [F, G, 64, 64]
            col = {c: j for j, c in enumerate(sc.gen_ids)}
            real = images[np.ix_(fonts, sc.gen_ids)].astype(np.float32) / 255.0
            m = mask[np.ix_(fonts, sc.gen_ids)]
            tcols = [col[c] for c in sc.target_ids]
            # по каждому глифу
            fi, ti = np.nonzero(m[:, tcols])
            gcols = np.array(tcols)[ti]
            f_imgs = fake[fi, gcols][:, None]
            r_imgs = torch.from_numpy(real[fi, gcols])[:, None]
            char_ids = torch.tensor([sc.gen_ids[c] for c in gcols])
            correct = judge.char_correct(f_imgs, char_ids).numpy()
            l1 = (f_imgs - r_imgs).abs().mean((1, 2, 3)).numpy() if gen.uses_style else np.full(len(fi), np.nan)
            ss = (np.array([ssim(a[0].numpy(), b[0].numpy()) for a, b in zip(f_imgs, r_imgs)]) if gen.uses_style
                  else np.full(len(fi), np.nan))
            g = pd.DataFrame({"font_id": fonts[fi], "char_id": char_ids.numpy(), "char": [CHARSET[c] for c in char_ids],
                              "l1": l1, "ssim": ss, "correct": correct.astype(float)})
            feats_f = judge.features(f_imgs).numpy()
            feats_r = judge.features(r_imgs).numpy()
            for subset, sids in sc.subsets.items():
                sel = g.char_id.isin(sids).to_numpy()
                gs = g[sel]
                per_font = gs.groupby("font_id")
                for metric in (["l1", "ssim"] if gen.uses_style else []) + ["correct"]:
                    pf = per_font[metric].mean().to_numpy()
                    lo, hi = bootstrap_ci(pf, n_boot)
                    rows.append(dict(model=model_name, scenario=sname, K=k, subset=subset,
                                     metric={"correct": "char_acc"}.get(metric, metric), value=float(np.nanmean(pf)),
                                     ci_low=lo, ci_high=hi, n_fonts=len(pf), n_glyphs=int(len(gs))))
                rows.append(dict(model=model_name, scenario=sname, K=k, subset=subset, metric="fid",
                                 value=frechet_distance(feats_r[sel], feats_f[sel]) if sel.sum() > 2 else np.nan,
                                 ci_low=np.nan, ci_high=np.nan,
                                 n_fonts=int(gs.font_id.nunique()), n_glyphs=int(sel.sum())))
            # точность стиля: категория по сгенерированным буквам == категории по настоящим
            if gen.uses_style and sc.style_alphabet in judge.style:
                letters = STYLE_LETTERS_LAT if sc.style_alphabet == "lat" else STYLE_LETTERS_CYR
                scol = [col[c] for c in ids(letters)]
                ok = m[:, scol].all(1)
                if ok.sum():
                    p_real = judge.predict_style(torch.from_numpy(real[ok][:, scol]), sc.style_alphabet)
                    p_fake = judge.predict_style(fake[torch.from_numpy(ok)][:, scol], sc.style_alphabet)
                    same = (p_real == p_fake).float().numpy()
                    lo, hi = bootstrap_ci(same, n_boot)
                    rows.append(dict(model=model_name, scenario=sname, K=k, subset="all", metric="style_acc",
                                     value=float(same.mean()), ci_low=lo, ci_high=hi, n_fonts=int(ok.sum()),
                                     n_glyphs=int(ok.sum()) * 8))
            if return_glyphs:
                glyph_rows.append(g.assign(model=model_name, scenario=sname, K=k))
    res = pd.DataFrame(rows)
    if return_glyphs:
        return res, pd.concat(glyph_rows, ignore_index=True)
    return res
