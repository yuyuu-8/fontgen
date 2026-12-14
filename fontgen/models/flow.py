"""Диффузионный «доводчик» на flow matching (rectified flow): из шума — чёткая буква.

Условия: черновик буквы от замороженного условного VAE (размытый, но верной формы), вектор стиля μ и номер
символа. Сеть — небольшой U-Net, предсказывает скорость v(x_t, t) прямого пути x_t = (1 − t)·x₀ + t·x₁ от шума
x₀ ~ N(0, I) к букве x₁ (в масштабе [−1, 1]); генерация — интегрирование dx/dt = v методом Эйлера за n шагов.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F
from torch import nn

from fontgen.data.charsets import N_CHARS


def timestep_embedding(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    f = torch.exp(-math.log(10000) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    a = 1000 * t[:, None].float() * f[None]
    return torch.cat([a.sin(), a.cos()], 1)


class ResBlock(nn.Module):
    """Остаточный блок с модуляцией нормировки по условию (scale-shift, как в DDPM/ADM)."""

    def __init__(self, cin: int, cout: int, emb: int):
        super().__init__()
        self.n1, self.c1 = nn.GroupNorm(8, cin), nn.Conv2d(cin, cout, 3, padding=1)
        self.n2, self.c2 = nn.GroupNorm(8, cout), nn.Conv2d(cout, cout, 3, padding=1)
        self.emb = nn.Linear(emb, 2 * cout)
        self.skip = nn.Conv2d(cin, cout, 1) if cin != cout else nn.Identity()

    def forward(self, x, e):
        h = self.c1(F.silu(self.n1(x)))
        s, b = self.emb(e)[:, :, None, None].chunk(2, 1)
        h = self.c2(F.silu(self.n2(h) * (1 + s) + b))
        return h + self.skip(x)


class FlowUNet(nn.Module):
    def __init__(self, z_dim: int = 128, ch=(32, 64, 128, 128), emb: int = 256):
        super().__init__()
        self.emb_t = nn.Sequential(nn.Linear(ch[0] * 2, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.emb_z = nn.Sequential(nn.Linear(z_dim, emb), nn.SiLU(), nn.Linear(emb, emb))
        self.emb_c = nn.Embedding(N_CHARS, emb)
        self.t_dim = ch[0] * 2
        self.inp = nn.Conv2d(2, ch[0], 3, padding=1)  # шумная буква + черновик VAE
        self.down = nn.ModuleList()
        c = ch[0]
        for i, co in enumerate(ch):
            self.down.append(nn.ModuleList([ResBlock(c, co, emb), nn.Conv2d(co, co, 3, stride=2, padding=1)
                                            if i < len(ch) - 1 else nn.Identity()]))
            c = co
        self.mid = nn.ModuleList([ResBlock(c, c, emb), ResBlock(c, c, emb)])
        self.up = nn.ModuleList()
        for i, co in reversed(list(enumerate(ch))):
            self.up.append(nn.ModuleList([ResBlock(c + co, co, emb), nn.Upsample(scale_factor=2, mode="nearest")
                                          if i > 0 else nn.Identity()]))
            c = co
        self.out = nn.Sequential(nn.GroupNorm(8, c), nn.SiLU(), nn.Conv2d(c, 1, 3, padding=1))

    def forward(self, x, t, draft, z, char_ids):
        e = self.emb_t(timestep_embedding(t, self.t_dim)) + self.emb_z(z) + self.emb_c(char_ids)
        h = self.inp(torch.cat([x, draft], 1))
        skips = []
        for blk, down in self.down:
            h = blk(h, e)
            skips.append(h)
            h = down(h)
        for blk in self.mid:
            h = blk(h, e)
        for blk, up in self.up:
            h = blk(torch.cat([h, skips.pop()], 1), e)
            h = up(h)
        return self.out(h)


class FlowRefiner(nn.Module):
    """Замороженный условный VAE + U-Net flow matching. Протокол Generator (fontgen.metrics)."""

    uses_style = True

    def __init__(self, vae, unet: FlowUNet, steps: int = 8, seed: int = 0, chunk: int = 256):
        super().__init__()
        self.vae, self.unet, self.steps, self.seed, self.chunk = vae.eval(), unet, steps, seed, chunk
        for p in self.vae.parameters():
            p.requires_grad_(False)

    @torch.no_grad()
    def condition(self, refs, ref_ids, target_ids, ref_mask=None):
        """→ μ [B, z] и черновики VAE [B, T, 1, 64, 64] в [0, 1]."""
        mu, _ = self.vae.encode(refs, ref_ids, ref_mask)
        return mu, self.vae.decode_many(mu, target_ids)

    def loss(self, refs, ref_ids, target_ids, targets, target_mask, ref_mask=None):
        mu, draft = self.condition(refs, ref_ids, target_ids, ref_mask)
        b, t = target_ids.shape
        m = target_mask.reshape(-1).bool()
        x1 = (targets.reshape(b * t, 1, 64, 64) * 2 - 1)[m]
        d = (draft.reshape(b * t, 1, 64, 64) * 2 - 1)[m]
        z = mu[:, None].expand(b, t, -1).reshape(b * t, -1)[m]
        cid = target_ids.reshape(-1)[m]
        x0 = torch.randn_like(x1)
        tt = torch.sigmoid(torch.randn(len(x1), device=x1.device))  # логит-нормальное t, как в SD3
        xt = (1 - tt)[:, None, None, None] * x0 + tt[:, None, None, None] * x1
        return F.mse_loss(self.unet(xt, tt, d, z, cid), x1 - x0)

    @torch.no_grad()
    def sample(self, draft, z, char_ids, steps: int | None = None, generator=None, trajectory: bool = False):
        """draft [N, 1, 64, 64] в [0, 1], z [N, z_dim], char_ids [N] → буквы [N, 1, 64, 64] в [0, 1]."""
        n = steps or self.steps
        d = draft * 2 - 1
        x = torch.randn(d.shape, generator=generator, device="cpu").to(d.device)
        traj = [x]
        for i in range(n):
            t = torch.full((len(x),), i / n, device=x.device)
            # порциями: активации U-Net на тысячу букв 64×64 не помещаются в память
            v = torch.cat([self.unet(x[j:j + self.chunk], t[j:j + self.chunk], d[j:j + self.chunk], z[j:j + self.chunk],
                                     char_ids[j:j + self.chunk]) for j in range(0, len(x), self.chunk)])
            x = x + v / n
            traj.append(x)
        out = ((x.clamp(-1, 1) + 1) / 2)
        return (out, [((y.clamp(-1, 1) + 1) / 2) for y in traj]) if trajectory else out

    @torch.no_grad()
    def generate(self, refs, ref_ids, target_ids, ref_mask=None):
        mu, draft = self.condition(refs, ref_ids, target_ids, ref_mask)
        b, t = target_ids.shape
        g = torch.Generator().manual_seed(self.seed)  # одинаковый шум — воспроизводимая оценка
        out = self.sample(draft.reshape(b * t, 1, 64, 64), mu[:, None].expand(b, t, -1).reshape(b * t, -1),
                          target_ids.reshape(-1), generator=g)
        return out.reshape(b, t, 1, 64, 64)
