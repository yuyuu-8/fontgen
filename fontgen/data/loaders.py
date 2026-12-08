"""Загрузчики данных PyTorch.

Изображение в модели: float32 [1, 64, 64] в [0, 1], 1 — штрих (контракт данных).
"""

from __future__ import annotations

import math
from functools import lru_cache
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import Dataset

from fontgen.data.charsets import (
    CATEGORY_ID,
    LATIN_IDS,
    N_CHARS,
    STYLE_LETTERS_CYR,
    STYLE_LETTERS_LAT,
    ids,
)
from fontgen.utils import DATA_ROOT

DEFAULT_ROOT = DATA_ROOT / "processed" / "v1"
K_MAX = 5


@lru_cache(maxsize=4)
def load_arrays(root: str | Path = DEFAULT_ROOT) -> tuple[np.ndarray, np.ndarray, pd.DataFrame]:
    root = Path(root)
    d = np.load(root / "glyphs64.npz")
    df = pd.read_csv(root / "fonts.csv")
    return d["images"], d["mask"], df


def split_ids(df: pd.DataFrame, split: str | None) -> np.ndarray:
    return df.font_id.to_numpy() if split in (None, "all") else df[df.split == split].font_id.to_numpy()


def to_tensor(img_u8: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(img_u8.astype(np.float32) / 255.0)


# --- аугментация: одна и та же для всех букв одного шрифта в примере ----------------------------
def augment_font(x: torch.Tensor, rng: np.random.Generator, p_morph: float = 0.4) -> torch.Tensor:
    """x [N, 1, H, W] — буквы одного шрифта. Масштаб ±10%, сдвиг ±3 px, поворот ±3°, толщина штриха."""
    n, _, h, w = x.shape
    s = rng.uniform(0.9, 1.1)
    a = math.radians(rng.uniform(-3, 3))
    tx, ty = rng.uniform(-3, 3) * 2 / w, rng.uniform(-3, 3) * 2 / h
    # affine_grid задаёт отображение выход → вход, поэтому обратный масштаб
    theta = torch.tensor([[math.cos(a) / s, -math.sin(a) / s, -tx], [math.sin(a) / s, math.cos(a) / s, -ty]],
                         dtype=x.dtype)
    grid = F.affine_grid(theta.expand(n, 2, 3), list(x.shape), align_corners=False)
    x = F.grid_sample(x, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
    if rng.random() < p_morph:
        if rng.random() < 0.5:
            x = F.max_pool2d(x, 3, 1, 1)  # утолщение
        else:
            x = -F.max_pool2d(-x, 3, 1, 1)  # утончение
    return x.clamp(0, 1)


class _ArraysMixin:
    """Массивы не пиклятся в воркеры DataLoader (на macOS это ~0.5 ГБ на воркер): воркер читает их сам."""

    root: str

    def __getstate__(self):
        st = self.__dict__.copy()
        for k in ("images", "mask", "df"):
            st.pop(k, None)
        return st

    def __setstate__(self, st):
        self.__dict__.update(st)
        self.images, self.mask, self.df = load_arrays(self.root)


# --- одиночные глифы (классификатор символов, автокодировщик) -----------------------------------
class GlyphDataset(_ArraysMixin, Dataset):
    """Пары (шрифт, символ), которые есть в шрифте. Возвращает (image [1,s,s], char_id, font_id)."""

    def __init__(self, root=DEFAULT_ROOT, split: str | None = "train", size: int = 64, augment: bool = False,
                 char_ids: list[int] | None = None, seed: int = 0):
        self.root = str(root)
        self.images, self.mask, self.df = load_arrays(self.root)
        fonts = split_ids(self.df, split)
        chars = np.array(char_ids if char_ids is not None else range(N_CHARS))
        m = self.mask[np.ix_(fonts, chars)]
        fi, ci = np.nonzero(m)
        self.pairs = np.stack([fonts[fi], chars[ci]], axis=1)
        self.size, self.augment = size, augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, idx: int):
        f, c = self.pairs[idx]
        x = to_tensor(self.images[f, c])[None]
        if self.augment:
            x = augment_font(x[None], self.rng)[0]
        if self.size != x.shape[-1]:
            x = F.interpolate(x[None], size=(self.size, self.size), mode="area")[0]
        return x, int(c), int(f)


# --- стопка букв шрифта (классификатор гарнитур) ------------------------------------------------
class FontStackDataset(_ArraysMixin, Dataset):
    """8 фиксированных букв шрифта как 8 каналов. alphabet='lat' (ABEGOQRS) или 'cyr' (БГДЖЗЛФЯ)."""

    def __init__(self, root=DEFAULT_ROOT, split: str | None = "train", alphabet: str = "lat",
                 augment: bool = False, seed: int = 0):
        self.root = str(root)
        self.images, self.mask, self.df = load_arrays(self.root)
        self.chars = ids(STYLE_LETTERS_LAT if alphabet == "lat" else STYLE_LETTERS_CYR)
        fonts = split_ids(self.df, split)
        ok = self.mask[np.ix_(fonts, self.chars)].all(1)
        self.fonts = fonts[ok]
        cats = self.df.set_index("font_id").loc[self.fonts, "category"]
        self.labels = np.array([CATEGORY_ID[c] for c in cats])
        self.augment = augment
        self.rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return len(self.fonts)

    def __getitem__(self, idx: int):
        f = self.fonts[idx]
        x = to_tensor(self.images[f, self.chars])[:, None]  # [8,1,64,64]
        if self.augment:
            x = augment_font(x, self.rng)
        return x[:, 0], int(self.labels[idx])


# --- эпизоды few-shot (условный VAE и др.) ------------------------------------------------------
class FewShotFontDataset(_ArraysMixin, Dataset):
    """Эпизод: K образцов шрифта и T целей того же шрифта.

    Возвращает dict:
      refs [K_MAX,1,64,64] (лишние слоты нулевые), ref_ids [K_MAX], ref_mask [K_MAX] bool,
      targets [T,1,64,64], target_ids [T], target_mask [T] bool, font_id.
    Для обучения (fixed=False) эпизоды случайны, длина = epoch_size; для валидации (fixed=True)
    эпизод idx детерминирован.
    """

    def __init__(self, root=DEFAULT_ROOT, split: str = "train", k: tuple[int, int] = (1, 5), t: int = 8,
                 cross_alphabet_p: float = 0.5, augment: bool = False, epoch_size: int = 32000,
                 fixed: bool = False, seed: int = 0, include_extra: bool = True):
        self.root = str(root)
        self.images, self.mask, self.df = load_arrays(self.root)
        fonts = split_ids(self.df, split)
        if not include_extra and "is_extra" in self.df:
            fonts = fonts[~self.df.set_index("font_id").loc[fonts, "is_extra"].to_numpy(bool)]
        self.fonts = fonts[self.mask[fonts].sum(1) >= 10]
        meta = self.df.set_index("font_id").loc[self.fonts]
        self.has_cyr = meta["has_cyrillic"].to_numpy(bool)  # тот же порог, что при сборке (≥ 30 из 35)
        # сначала равновероятно семейство, затем файл внутри него
        fam = meta["family"].to_numpy()
        self.family_groups = [np.flatnonzero(fam == f) for f in pd.unique(fam)]
        # для кросс-эпизодов — только семейства и файлы с кириллицей
        self.cyr_groups = [g[self.has_cyr[g]] for g in self.family_groups if self.has_cyr[g].any()]
        self.k, self.t, self.p_cross = k, t, cross_alphabet_p
        self.augment, self.epoch_size, self.fixed, self.seed = augment, epoch_size, fixed, seed
        self._rng = np.random.default_rng(seed)

    def __len__(self) -> int:
        return self.epoch_size

    def _sample(self, rng: np.random.Generator) -> dict:
        # сначала решаем, кросс-эпизод это или нет, потом выбираем семейство из подходящих
        cross = bool(self.cyr_groups) and rng.random() < self.p_cross
        groups = self.cyr_groups if cross else self.family_groups
        group = groups[rng.integers(len(groups))]
        j = group[rng.integers(len(group))]
        f = self.fonts[j]
        present = np.flatnonzero(self.mask[f])
        k = int(rng.integers(self.k[0], self.k[1] + 1))
        if cross:
            lat = present[present < len(LATIN_IDS)]
            cyr = present[present >= len(LATIN_IDS)]
            ref = rng.choice(lat, size=min(k, len(lat)), replace=False)
            tgt_pool = cyr
        else:
            ref = rng.choice(present, size=k, replace=False)
            tgt_pool = np.setdiff1d(present, ref)
        tgt = rng.choice(tgt_pool, size=min(self.t, len(tgt_pool)), replace=False)
        return self._pack(f, ref, tgt, rng)

    def _pack(self, f: int, ref: np.ndarray, tgt: np.ndarray, rng: np.random.Generator) -> dict:
        k, t = len(ref), len(tgt)
        all_ids = np.concatenate([ref, tgt])
        x = to_tensor(self.images[f, all_ids])[:, None]
        if self.augment:
            x = augment_font(x, rng)
        refs = torch.zeros(K_MAX, 1, 64, 64)
        refs[:k] = x[:k]
        targets = torch.zeros(self.t, 1, 64, 64)
        targets[:t] = x[k:]
        ref_ids = torch.zeros(K_MAX, dtype=torch.long)
        ref_ids[:k] = torch.as_tensor(ref)
        target_ids = torch.zeros(self.t, dtype=torch.long)
        target_ids[:t] = torch.as_tensor(tgt)
        return {
            "refs": refs, "ref_ids": ref_ids, "ref_mask": torch.arange(K_MAX) < k,
            "targets": targets, "target_ids": target_ids, "target_mask": torch.arange(self.t) < t,
            "font_id": int(f),
        }

    def __getitem__(self, idx: int) -> dict:
        rng = np.random.default_rng((self.seed, idx)) if self.fixed else self._rng
        return self._sample(rng)


def worker_init_fn(worker_id: int) -> None:
    """У каждого воркера DataLoader свой генератор случайных чисел."""
    info = torch.utils.data.get_worker_info()
    ds = info.dataset
    if hasattr(ds, "_rng"):
        ds._rng = np.random.default_rng((ds.seed, worker_id, torch.initial_seed() % 2**31))
    if hasattr(ds, "rng"):
        ds.rng = np.random.default_rng((worker_id, torch.initial_seed() % 2**31))
