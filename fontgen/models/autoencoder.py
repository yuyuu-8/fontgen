"""Свёрточный энкодер/декодер 64×64 и шумоподавляющий автокодировщик.

Энкодер (ТЗ): Conv(1→32, 4, s2) → 64 → 128 → 256 (64 → 32 → 16 → 8 → 4), BN, LeakyReLU(0.2);
Flatten → Linear(4096 → out_dim). Декодер — зеркально через ConvTranspose2d.
"""

from __future__ import annotations

import torch
import torch.nn as nn


class ConvEncoder(nn.Module):
    def __init__(self, out_dim: int = 64, in_ch: int = 1, widths=(32, 64, 128, 256)):
        super().__init__()
        layers, c = [], in_ch
        for i, w in enumerate(widths):
            layers += [nn.Conv2d(c, w, 4, 2, 1, bias=i == 0)]
            if i > 0:
                layers += [nn.BatchNorm2d(w)]
            layers += [nn.LeakyReLU(0.2, inplace=True)]
            c = w
        self.conv = nn.Sequential(*layers)
        self.fc = nn.Linear(c * 4 * 4, out_dim)
        self.out_dim = out_dim

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.fc(self.conv(x).flatten(1))


class ConvDecoder(nn.Module):
    """Вектор → 256×4×4 → 128×8 → 64×16 → 32×32 → 1×64. Возвращает логиты."""

    def __init__(self, in_dim: int = 64, widths=(256, 128, 64, 32), out_ch: int = 1):
        super().__init__()
        self.fc = nn.Linear(in_dim, widths[0] * 4 * 4)
        self.w0 = widths[0]
        layers = [nn.BatchNorm2d(widths[0]), nn.ReLU(inplace=True)]
        for a, b in zip(widths[:-1], widths[1:]):
            layers += [nn.ConvTranspose2d(a, b, 4, 2, 1, bias=False), nn.BatchNorm2d(b), nn.ReLU(inplace=True)]
        layers += [nn.ConvTranspose2d(widths[-1], out_ch, 4, 2, 1)]
        self.net = nn.Sequential(*layers)

    def forward(self, h: torch.Tensor) -> torch.Tensor:
        return self.net(self.fc(h).view(-1, self.w0, 4, 4))


class DenoisingAE(nn.Module):
    def __init__(self, latent: int = 64):
        super().__init__()
        self.encoder = ConvEncoder(latent)
        self.decoder = ConvDecoder(latent)

    def encode(self, x):
        return self.encoder(x)

    def forward(self, x):  # логиты
        return self.decoder(self.encoder(x))


def add_noise(x: torch.Tensor, kind: str, gen: torch.Generator | None = None) -> torch.Tensor:
    """Шумы ТЗ: gauss (σ 0.1–0.4), sp (соль и перец 5–20%), erase (стирание прямоугольников), blur."""
    b = x.shape[0]
    dev = x.device
    u = lambda *s: torch.rand(*s, device=dev, generator=gen)  # noqa: E731
    if kind == "gauss":
        sigma = 0.1 + 0.3 * u(b, 1, 1, 1)
        return (x + sigma * torch.randn(x.shape, device=dev, generator=gen)).clamp(0, 1)
    if kind == "sp":
        p = 0.05 + 0.15 * u(b, 1, 1, 1)
        r = u(*x.shape)
        y = x.clone()
        y[r < p / 2] = 0.0
        y[(r >= p / 2) & (r < p)] = 1.0
        return y
    if kind == "erase":
        y = x.clone()
        for i in range(b):
            for _ in range(int(1 + 2 * u(1).item())):
                h, w = int(8 + 16 * u(1).item()), int(8 + 16 * u(1).item())
                y0, x0 = int((64 - h) * u(1).item()), int((64 - w) * u(1).item())
                y[i, :, y0:y0 + h, x0:x0 + w] = 0.0
        return y
    if kind == "blur":
        k = torch.tensor([1.0, 4.0, 6.0, 4.0, 1.0], device=dev)
        k = (k[:, None] * k[None, :]) / 256.0
        y = nn.functional.conv2d(nn.functional.pad(x, (2, 2, 2, 2), mode="replicate"), k[None, None])
        return nn.functional.conv2d(nn.functional.pad(y, (2, 2, 2, 2), mode="replicate"), k[None, None])
    raise ValueError(kind)
