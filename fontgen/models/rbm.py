"""Ограниченная машина Больцмана (Restricted Boltzmann Machine, RBM) вручную: тензоры torch без autograd.

Видимый слой — глиф 28×28, бинаризованный в {0, 1} (784 нейрона), скрытый — 256–500 бинарных нейронов.
Энергия E(v, h) = −aᵀv − bᵀh − vᵀWh; условные распределения факторизуются:
  p(h_j = 1 | v) = σ(b_j + Σ_i v_i W_ij),   p(v_i = 1 | h) = σ(a_i + Σ_j W_ij h_j).

Обучение — контрастивная дивергенция (contrastive divergence, CD-k):
  положительная фаза — p(h|v) на данных; отрицательная — k шагов Гиббса (Gibbs sampling) от данных (CD-k)
  или от постоянных цепей, которые живут между мини-пакетами (persistent CD, PCD);
  ΔW = lr (⟨v hᵀ⟩_data − ⟨v' h'ᵀ⟩_model), Δa = lr (⟨v⟩ − ⟨v'⟩), Δb = lr (⟨h⟩ − ⟨h'⟩);
  момент (momentum) 0.5 в первые эпохи, затем 0.9; небольшой L2-штраф на W.

Генерация — цепь Гиббса из случайного состояния (500–1000 шагов; старт — независимые пиксели
Bernoulli(0.5) или Bernoulli(σ(a))); на выходе вероятности p(v|h)
последнего шага (они глаже бинарного сэмпла).

RBMGenerator — набор RBM, по одной на каждый из 61 символа (на смеси символов генерация смешивает буквы).
Стиль шрифта он не переносит (uses_style = False).
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Callable

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from fontgen.data.charsets import N_CHARS
from fontgen.utils import load_checkpoint, save_checkpoint


def glyphs_to_binary(images, size: int = 28, threshold: float = 0.5) -> torch.Tensor:
    """images uint8 [..., 64, 64] (255 — штрих) или float [0,1] → float32 [..., size*size] в {0, 1}.

    Уменьшение — усреднением по областям (F.interpolate mode='area'), затем порог.
    """
    x = torch.as_tensor(np.asarray(images), dtype=torch.float32)
    if x.max() > 1.5:
        x = x / 255.0
    lead = x.shape[:-2]
    x = x.reshape(-1, 1, *x.shape[-2:])
    x = F.interpolate(x, size=(size, size), mode="area")
    return (x > threshold).float().reshape(*lead, size * size)


class RBM(nn.Module):
    """Бернулли-RBM. Параметры — буферы (а не nn.Parameter): градиенты считаются вручную."""

    def __init__(self, n_visible: int = 784, n_hidden: int = 256, init_std: float = 0.01, seed: int = 0):
        super().__init__()
        g = torch.Generator().manual_seed(seed)
        self.n_visible, self.n_hidden = n_visible, n_hidden
        self.register_buffer("W", torch.randn(n_visible, n_hidden, generator=g) * init_std)
        self.register_buffer("a", torch.zeros(n_visible))  # смещения видимых
        self.register_buffer("b", torch.zeros(n_hidden))  # смещения скрытых
        self.chain: torch.Tensor | None = None  # постоянные цепи PCD (скрытые состояния)

    # --- условные распределения и сэмплирование ---
    def p_h(self, v: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.b + v @ self.W)

    def p_v(self, h: torch.Tensor) -> torch.Tensor:
        return torch.sigmoid(self.a + h @ self.W.T)

    @staticmethod
    def bernoulli(p: torch.Tensor, g: torch.Generator | None = None) -> torch.Tensor:
        return (torch.rand(p.shape, generator=g) < p).float()

    def energy(self, v: torch.Tensor, h: torch.Tensor) -> torch.Tensor:
        return -(v @ self.a) - (h @ self.b) - ((v @ self.W) * h).sum(-1)

    def free_energy(self, v: torch.Tensor) -> torch.Tensor:
        """F(v) = −aᵀv − Σ_j softplus(b_j + vᵀW_:j); p(v) ∝ exp(−F(v))."""
        return -(v @ self.a) - F.softplus(self.b + v @ self.W).sum(-1)

    @torch.no_grad()
    def reconstruct(self, v: torch.Tensor, steps: int = 1, g: torch.Generator | None = None,
                    mean_field: bool = True) -> torch.Tensor:
        """v → h → v' (steps раз). mean_field: на промежуточных шагах вероятности вместо сэмплов."""
        x = v
        for _ in range(steps):
            ph = self.p_h(x)
            h = ph if mean_field else self.bernoulli(ph, g)
            x = self.p_v(h)
        return x

    def random_visible(self, n: int, init: str = "bias", g: torch.Generator | None = None) -> torch.Tensor:
        """Случайное стартовое состояние: init='uniform' — v_i ~ Bernoulli(0.5);
        init='bias' — v_i ~ Bernoulli(σ(a_i)) (независимые пиксели с частотами, близкими к данным)."""
        p = torch.full((n, self.n_visible), 0.5) if init == "uniform" else torch.sigmoid(self.a).expand(n, -1)
        return self.bernoulli(p, g)

    @torch.no_grad()
    def sample(self, n: int, steps: int = 1000, g: torch.Generator | None = None,
               v0: torch.Tensor | None = None, init: str = "bias") -> torch.Tensor:
        """Цепь Гиббса из случайного состояния (см. random_visible); возвращает p(v|h) последнего шага [n, nv]."""
        v = self.random_visible(n, init, g) if v0 is None else v0.clone()
        pv = v
        for _ in range(steps):
            h = self.bernoulli(self.p_h(v), g)
            pv = self.p_v(h)
            v = self.bernoulli(pv, g)
        return pv

    # --- обучение ---
    @torch.no_grad()
    def fit(self, data: torch.Tensor, epochs: int = 50, lr: float = 0.05, batch_size: int = 64, k: int = 1,
            persistent: bool = False, momentum_initial: float = 0.5, momentum_final: float = 0.9,
            momentum_switch: int = 5, weight_decay: float = 1e-4, init_visible_bias: bool = True,
            seed: int = 0, callback: Callable[[int, dict], None] | None = None) -> list[dict]:
        """data [n, nv] в {0,1}. Возвращает историю по эпохам: recon_error (средний квадрат ошибки
        реконструкции v → h ~ p(h|v) → p(v|h)), recon_bits (доля неверных пикселей после порога 0.5),
        free_energy (средняя F(v) на данных), time."""
        g = torch.Generator().manual_seed(seed)
        data = data.float()
        n = len(data)
        if init_visible_bias:  # совет Хинтона: a_i = log(p_i / (1 − p_i))
            p = data.mean(0).clamp(1e-3, 1 - 1e-3)
            self.a.copy_(torch.log(p / (1 - p)))
        vW, va, vb = torch.zeros_like(self.W), torch.zeros_like(self.a), torch.zeros_like(self.b)
        if persistent and self.chain is None:
            self.chain = self.bernoulli(torch.full((batch_size, self.n_hidden), 0.5), g)
        history = []
        for ep in range(epochs):
            t0 = time.time()
            mom = momentum_initial if ep < momentum_switch else momentum_final
            perm = torch.randperm(n, generator=g)
            err_sum, bits_sum = 0.0, 0.0
            for s in range(0, n, batch_size):
                v0 = data[perm[s:s + batch_size]]
                B = len(v0)
                # положительная фаза
                ph0 = self.p_h(v0)
                h = self.chain if persistent else self.bernoulli(ph0, g)
                # отрицательная фаза: k шагов Гиббса
                for _ in range(k):
                    pv = self.p_v(h)
                    vk = self.bernoulli(pv, g)
                    phk = self.p_h(vk)
                    h = self.bernoulli(phk, g)
                if persistent:
                    self.chain = h
                Bc = len(vk)
                dW = v0.T @ ph0 / B - vk.T @ phk / Bc - weight_decay * self.W
                da = v0.mean(0) - vk.mean(0)
                db = ph0.mean(0) - phk.mean(0)
                vW.mul_(mom).add_(dW, alpha=lr)
                va.mul_(mom).add_(da, alpha=lr)
                vb.mul_(mom).add_(db, alpha=lr)
                self.W.add_(vW)
                self.a.add_(va)
                self.b.add_(vb)
                # ошибка реконструкции (один шаг v → h → v)
                rec = self.p_v(self.bernoulli(ph0, g))
                err_sum += float(((v0 - rec) ** 2).mean(1).sum())
                bits_sum += float(((rec > 0.5).float() != v0).float().mean(1).sum())
            row = {"epoch": ep + 1, "recon_error": err_sum / n, "recon_bits": bits_sum / n,
                   "free_energy": float(self.free_energy(data[:512]).mean()), "time": time.time() - t0}
            history.append(row)
            if callback:
                callback(ep, row)
        return history


def _upscale(x: torch.Tensor, size: int, out: int = 64) -> torch.Tensor:
    """[n, size*size] → [n, 1, out, out] билинейной интерполяцией, в [0, 1]."""
    x = x.reshape(-1, 1, size, size)
    return F.interpolate(x, size=(out, out), mode="bilinear", align_corners=False).clamp(0, 1)


class RBMGenerator(nn.Module):
    """Набор RBM, по одной на символ. Протокол Generator из fontgen/metrics.py; образцы игнорируются."""

    uses_style = False

    def __init__(self, n_hidden: int = 256, size: int = 28, gibbs_steps: int = 1000, n_chars: int = N_CHARS,
                 threshold: float = 0.5, chain_init: str = "bias", seed: int = 0):
        super().__init__()
        self.n_hidden, self.size, self.gibbs_steps, self.n_chars = n_hidden, size, gibbs_steps, n_chars
        self.threshold, self.chain_init, self.seed = threshold, chain_init, seed
        self.rbms = nn.ModuleList([RBM(size * size, n_hidden, seed=seed + c) for c in range(n_chars)])
        self.register_buffer("trained", torch.zeros(n_chars, dtype=torch.bool))
        self._g: torch.Generator | None = None

    def hparams(self) -> dict:
        return {"n_hidden": self.n_hidden, "size": self.size, "gibbs_steps": self.gibbs_steps,
                "n_chars": self.n_chars, "threshold": self.threshold, "chain_init": self.chain_init,
                "seed": self.seed}

    # --- обучение всего набора ---
    def fit(self, images: np.ndarray, mask: np.ndarray, font_ids: np.ndarray, train_cfg: dict,
            char_ids: list[int] | None = None, log: Callable[[str], None] | None = None) -> dict:
        """images uint8 [F,61,64,64], mask [F,61]; обучает RBM каждого символа на font_ids, где он есть.
        train_cfg — аргументы RBM.fit (epochs, lr, batch_size, k, persistent, ...). Возвращает истории."""
        histories = {}
        for c in (char_ids if char_ids is not None else range(self.n_chars)):
            fs = font_ids[mask[font_ids, c]]
            if len(fs) == 0:
                continue
            data = glyphs_to_binary(images[fs, c], self.size, self.threshold)
            t0 = time.time()
            h = self.rbms[c].fit(data, seed=self.seed + c, **train_cfg)
            self.rbms[c].chain = None
            self.trained[c] = True
            histories[c] = h
            if log:
                log(f"символ {c}: {len(fs)} глифов, ошибка реконструкции {h[-1]['recon_error']:.4f}, "
                    f"{time.time() - t0:.1f} с")
        return histories

    # --- генерация ---
    @torch.no_grad()
    def sample_chars(self, char_ids: torch.Tensor, steps: int | None = None,
                     g: torch.Generator | None = None) -> torch.Tensor:
        """char_ids [M] → [M, size*size] (вероятности p(v|h) после steps шагов Гиббса).

        Все нужные RBM крутятся одновременно батчевым матричным умножением: W [U, nv, nh]."""
        steps = self.gibbs_steps if steps is None else steps
        if g is None:
            if self._g is None:
                self._g = torch.Generator().manual_seed(self.seed)
            g = self._g
        char_ids = char_ids.reshape(-1).cpu()
        uniq, inv = torch.unique(char_ids, return_inverse=True)
        counts = torch.bincount(inv, minlength=len(uniq))
        m = int(counts.max())
        W = torch.stack([self.rbms[c].W for c in uniq.tolist()])  # [U, nv, nh]
        a = torch.stack([self.rbms[c].a for c in uniq.tolist()])[:, None]  # [U, 1, nv]
        b = torch.stack([self.rbms[c].b for c in uniq.tolist()])[:, None]  # [U, 1, nh]
        nv = W.shape[1]
        p0 = torch.full_like(a, 0.5) if self.chain_init == "uniform" else torch.sigmoid(a)
        v = (torch.rand((len(uniq), m, nv), generator=g) < p0).float()
        pv = v
        for _ in range(steps):
            ph = torch.sigmoid(b + torch.bmm(v, W))
            h = (torch.rand(ph.shape, generator=g) < ph).float()
            pv = torch.sigmoid(a + torch.bmm(h, W.transpose(1, 2)))
            v = (torch.rand(pv.shape, generator=g) < pv).float()
        # раскладываем обратно: j-е вхождение символа u берёт j-ю цепь u
        out = torch.empty(len(char_ids), nv)
        slot = torch.zeros(len(uniq), dtype=torch.long)
        for i, u in enumerate(inv.tolist()):
            out[i] = pv[u, slot[u]]
            slot[u] += 1
        return out

    @torch.no_grad()
    def generate(self, refs: torch.Tensor, ref_ids: torch.Tensor, target_ids: torch.Tensor,
                 ref_mask: torch.Tensor | None = None) -> torch.Tensor:
        """target_ids [B,T] → [B,T,1,64,64] в [0,1]. refs/ref_ids/ref_mask не используются (стиля нет)."""
        B, T = target_ids.shape
        x = self.sample_chars(target_ids.reshape(-1))
        out = _upscale(x, self.size).reshape(B, T, 1, 64, 64)
        return out.to(target_ids.device)

    # --- сохранение ---
    def save(self, path: str | Path, config: dict | None = None, extra: dict | None = None) -> None:
        cfg = {**(config or {}), "generator": self.hparams()}
        save_checkpoint(path, self, cfg, extra=extra)

    @classmethod
    def load(cls, path: str | Path, map_location: str = "cpu") -> "RBMGenerator":
        ck = load_checkpoint(path, map_location=map_location)
        hp = ck["config"]["generator"]
        model = cls(**hp)
        model.load_state_dict(ck["state_dict"])
        return model.eval()


def n_params(n_visible: int, n_hidden: int) -> int:
    return n_visible * n_hidden + n_visible + n_hidden


__all__ = ["RBM", "RBMGenerator", "glyphs_to_binary", "n_params"]
