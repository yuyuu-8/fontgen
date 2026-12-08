"""Условный PatchGAN-дискриминатор D(x, c) для VAE-GAN (ТЗ, модуль 2).

Conv(64, 4, s2) → 128 → 256 → Conv(1): карта 8×8 оценок реальности. Spectral normalization во всех свёртках.
Условие на символ — проекционное: <emb(c), h> добавляется к каждой клетке карты.
"""

from __future__ import annotations

import torch
import torch.nn as nn
from torch.nn.utils import spectral_norm as sn

from fontgen.data.charsets import N_CHARS


class PatchDiscriminator(nn.Module):
    def __init__(self, widths=(64, 128, 256)):
        super().__init__()
        self.blocks = nn.ModuleList()
        c = 1
        for w in widths:
            self.blocks.append(nn.Sequential(sn(nn.Conv2d(c, w, 4, 2, 1)), nn.LeakyReLU(0.2, inplace=True)))
            c = w
        self.out = sn(nn.Conv2d(c, 1, 3, 1, 1))
        self.emb = sn(nn.Embedding(N_CHARS, c))

    def forward(self, x: torch.Tensor, c: torch.Tensor, return_features: bool = False):
        feats = []
        h = x
        for b in self.blocks:
            h = b(h)
            feats.append(h)
        logit = self.out(h) + (h * self.emb(c)[:, :, None, None]).sum(1, keepdim=True)  # [N, 1, 8, 8]
        return (logit, feats) if return_features else logit
