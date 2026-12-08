"""Постобработка выхода генератора: плавная бинаризация (повышение резкости размытых букв VAE)."""

from __future__ import annotations

import numpy as np
import torch


def sharpen(x, k: float = 12.0):
    """sigmoid((x − 0.5)·k), нормированная так, что 0 → 0 и 1 → 1. Работает с torch.Tensor и numpy."""
    if isinstance(x, torch.Tensor):
        s = torch.sigmoid((x - 0.5) * k)
    else:
        s = 1.0 / (1.0 + np.exp(-(np.asarray(x, dtype=np.float32) - 0.5) * k))
    lo, hi = 1.0 / (1.0 + np.exp(0.5 * k)), 1.0 / (1.0 + np.exp(-0.5 * k))
    return (s - lo) / (hi - lo)


class Sharpened:
    """Обёртка генератора (протокол Generator): тот же выход после sharpen."""

    def __init__(self, gen, k: float = 12.0):
        self.gen, self.k = gen, k
        self.uses_style = getattr(gen, "uses_style", True)

    def eval(self):
        if hasattr(self.gen, "eval"):
            self.gen.eval()
        return self

    @torch.no_grad()
    def generate(self, refs, ref_ids, target_ids, ref_mask=None):
        return sharpen(self.gen.generate(refs, ref_ids, target_ids, ref_mask), self.k)
