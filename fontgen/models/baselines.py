"""Базовые методы для сравнения в evaluate_generation (без них нельзя сказать, хороши ли числа моделей).

CopyTwinBaseline — буква, которая есть среди образцов или чей латинский двойник есть среди образцов,
копируется; остальные — средний глиф этого символа по train.
NearestFontBaseline — шрифт train, ближайший к образцам по L1, отдаёт свои буквы.
"""

from __future__ import annotations

import numpy as np
import torch

from fontgen.data.charsets import N_CHARS, TWINS
from fontgen.data.loaders import DEFAULT_ROOT, load_arrays


def _train_fonts(df):
    extra = df["is_extra"].astype(bool) if "is_extra" in df else False
    return df[(df.split == "train") & ~extra].font_id.to_numpy()


class CopyTwinBaseline:
    uses_style = True

    def __init__(self, root=DEFAULT_ROOT):
        images, mask, df = load_arrays(str(root))
        tr = _train_fonts(df)
        self.mean = np.zeros((N_CHARS, 64, 64), np.float32)
        for c in range(N_CHARS):
            fs = tr[mask[tr, c]]
            self.mean[c] = images[fs, c].astype(np.float32).mean(0) / 255.0
        self.mean_t = torch.from_numpy(self.mean)

    @torch.no_grad()
    def generate(self, refs, ref_ids, target_ids, ref_mask=None):
        refs, ref_ids, target_ids = refs.cpu(), ref_ids.cpu(), target_ids.cpu()
        b, t = target_ids.shape
        out = self.mean_t[target_ids].clone()[:, :, None]
        for i in range(b):
            have = {int(c): j for j, c in enumerate(ref_ids[i]) if ref_mask is None or ref_mask[i, j]}
            for j, c in enumerate(target_ids[i].tolist()):
                src = c if c in have else TWINS.get(c)
                if src is not None and src in have:
                    out[i, j] = refs[i, have[src]]
        return out


class NearestFontBaseline:
    uses_style = True

    def __init__(self, root=DEFAULT_ROOT):
        images, mask, df = load_arrays(str(root))
        self.tr = _train_fonts(df)
        self.images = images[self.tr]  # uint8 [N, 61, 64, 64]
        self.mask = mask[self.tr]

    @torch.no_grad()
    def generate(self, refs, ref_ids, target_ids, ref_mask=None):
        refs, ref_ids, target_ids = refs.cpu().numpy(), ref_ids.cpu().numpy(), target_ids.cpu().numpy()
        b, t = target_ids.shape
        out = np.zeros((b, t, 1, 64, 64), np.float32)
        for i in range(b):
            k = len(ref_ids[i]) if ref_mask is None else int(ref_mask[i].sum())
            rid = ref_ids[i, :k]
            ok = self.mask[:, rid].all(1)
            cand = np.flatnonzero(ok)
            cand_imgs = self.images[cand][:, rid].astype(np.float32) / 255.0  # [C, k, 64, 64]
            d = np.abs(cand_imgs - refs[i, :k, 0][None]).mean((1, 2, 3))
            order = cand[np.argsort(d)]
            for j, c in enumerate(target_ids[i]):
                f = order[self.mask[order, c]][0]
                out[i, j, 0] = self.images[f, c] / 255.0
        return torch.from_numpy(out)
