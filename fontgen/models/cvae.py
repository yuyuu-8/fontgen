"""Условный VAE — центральная модель проекта (ТЗ, модуль 2).

Энкодер стиля применяется к каждому образцу: свёрточная часть (как в DAE) → 512; конкатенация с
эмбеддингом символа образца Embedding(61, 32) → MLP → h_i (512). Агрегация — среднее по образцам
(с маской: K в батче разное). μ, log σ² — 128. Декодер: [z; Embedding(61, 64)] →
Linear → 256×4×4 → ConvTranspose до 1×64×64.

Параметр inject_char: эмбеддинг целевого символа дополнительно подаётся на каждый уровень
декодера (каналами). По умолчанию выключен — это вариант ТЗ; включённый — эксперимент.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from fontgen.data.charsets import N_CHARS
from fontgen.models.autoencoder import ConvEncoder


class StyleEncoder(nn.Module):
    def __init__(self, z_dim: int = 128, feat: int = 512, char_emb: int = 32):
        super().__init__()
        self.conv = ConvEncoder(feat)
        self.emb = nn.Embedding(N_CHARS, char_emb)
        self.mlp = nn.Sequential(nn.Linear(feat + char_emb, feat), nn.LeakyReLU(0.2, inplace=True),
                                 nn.Linear(feat, feat), nn.LeakyReLU(0.2, inplace=True))
        self.mu = nn.Linear(feat, z_dim)
        self.logvar = nn.Linear(feat, z_dim)

    def forward(self, refs: torch.Tensor, ref_ids: torch.Tensor, ref_mask: torch.Tensor | None = None):
        b, k = refs.shape[:2]
        h = self.conv(refs.reshape(b * k, *refs.shape[2:]))
        h = self.mlp(torch.cat([h, self.emb(ref_ids.reshape(-1))], 1)).view(b, k, -1)
        if ref_mask is None:
            h = h.mean(1)
        else:
            m = ref_mask.float().unsqueeze(-1)
            h = (h * m).sum(1) / m.sum(1).clamp_min(1.0)
        return self.mu(h), self.logvar(h).clamp(-10, 10)


class GlyphDecoder(nn.Module):
    def __init__(self, z_dim: int = 128, char_emb: int = 64, widths=(256, 128, 64, 32), inject_char: bool = False,
                 inject_dim: int = 16):
        super().__init__()
        self.emb = nn.Embedding(N_CHARS, char_emb)
        self.fc = nn.Linear(z_dim + char_emb, widths[0] * 4 * 4)
        self.w0 = widths[0]
        self.inject = inject_char
        self.bn0 = nn.BatchNorm2d(widths[0])
        extra = inject_dim if inject_char else 0
        if inject_char:
            self.inj = nn.Linear(char_emb + z_dim, inject_dim * len(widths))
            self.inject_dim = inject_dim
        self.ups = nn.ModuleList()
        for i, (a, b) in enumerate(zip(widths[:-1], widths[1:])):
            self.ups.append(nn.Sequential(nn.ConvTranspose2d(a + extra, b, 4, 2, 1, bias=False), nn.BatchNorm2d(b),
                                          nn.ReLU(inplace=True)))
        self.out = nn.ConvTranspose2d(widths[-1] + extra, 1, 4, 2, 1)

    def forward(self, z: torch.Tensor, char_ids: torch.Tensor) -> torch.Tensor:
        """z [N, z_dim], char_ids [N] → логиты [N, 1, 64, 64]."""
        e = self.emb(char_ids)
        zc = torch.cat([z, e], 1)
        x = F.relu(self.bn0(self.fc(zc).view(-1, self.w0, 4, 4)))
        inj = self.inj(zc).chunk(len(self.ups) + 1, dim=1) if self.inject else None
        for i, up in enumerate(self.ups):
            if self.inject:
                x = torch.cat([x, inj[i][:, :, None, None].expand(-1, -1, *x.shape[-2:])], 1)
            x = up(x)
        if self.inject:
            x = torch.cat([x, inj[-1][:, :, None, None].expand(-1, -1, *x.shape[-2:])], 1)
        return self.out(x)


class FontCVAE(nn.Module):
    uses_style = True

    def __init__(self, z_dim: int = 128, inject_char: bool = False):
        super().__init__()
        self.z_dim = z_dim
        self.encoder = StyleEncoder(z_dim)
        self.decoder = GlyphDecoder(z_dim, inject_char=inject_char)

    # --- API из ТЗ -------------------------------------------------------------------------------
    def encode(self, refs: torch.Tensor, ref_ids: torch.Tensor, ref_mask: torch.Tensor | None = None):
        """refs [B, K, 1, 64, 64] → μ, logvar [B, 128]."""
        return self.encoder(refs, ref_ids, ref_mask)

    def decode(self, z: torch.Tensor, char_ids: torch.Tensor) -> torch.Tensor:
        """z [B, 128], char_ids [B] → [B, 1, 64, 64] в [0, 1]."""
        return torch.sigmoid(self.decoder(z, char_ids))

    def decode_many(self, z: torch.Tensor, target_ids: torch.Tensor, logits: bool = False) -> torch.Tensor:
        """z [B, z], target_ids [B, T] → [B, T, 1, 64, 64]."""
        b, t = target_ids.shape
        out = self.decoder(z.repeat_interleave(t, 0), target_ids.reshape(-1)).view(b, t, 1, 64, 64)
        return out if logits else torch.sigmoid(out)

    @torch.no_grad()
    def complete_alphabet(self, refs: torch.Tensor, ref_ids: torch.Tensor, target_ids: list[int],
                          ref_mask: torch.Tensor | None = None) -> torch.Tensor:
        """Детерминированно (z = μ) рисует target_ids для каждого шрифта батча → [B, T, 1, 64, 64]."""
        mu, _ = self.encode(refs, ref_ids, ref_mask)
        tid = torch.as_tensor(target_ids, device=mu.device).expand(mu.shape[0], -1)
        return self.decode_many(mu, tid)

    # --- протокол Generator ----------------------------------------------------------------------
    @torch.no_grad()
    def generate(self, refs, ref_ids, target_ids, ref_mask=None):
        mu, _ = self.encode(refs, ref_ids, ref_mask)
        return self.decode_many(mu, target_ids)

    def forward(self, refs, ref_ids, target_ids, ref_mask=None):
        mu, logvar = self.encode(refs, ref_ids, ref_mask)
        z = mu + torch.randn_like(mu) * (0.5 * logvar).exp() if self.training else mu
        return self.decode_many(z, target_ids, logits=True), mu, logvar


def kl_divergence(mu: torch.Tensor, logvar: torch.Tensor) -> torch.Tensor:
    """KL(q || N(0, I)) по латентным координатам, [B]."""
    return 0.5 * (mu.pow(2) + logvar.exp() - 1 - logvar).sum(1)
