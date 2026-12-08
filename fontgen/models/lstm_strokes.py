"""Рекуррентные модели для букв в формате stroke-3 (ТЗ, модуль «LSTM»).

а) Прогноз следующих шагов (forecasting): по уже нарисованной части контура предсказать (Δx, Δy) следующих
   вершин. RNNForecaster — LSTM / GRU / простая RNN (2 слоя по 256) → Linear(2), MSE, обучение с
   принуждением учителя (teacher forcing: на входе всегда настоящий предыдущий шаг). MLPForecaster —
   многослойный перцептрон (МСП) по скользящему окну из W последних шагов. Базовые методы без обучения:
   «повторить последний шаг» и линейная экстраполяция приращений.
   Многошаговый прогноз на горизонт m — авторегрессионный: предсказанный шаг подаётся на вход вместо
   настоящего; состояние пера p будущих шагов берётся настоящим (прогнозируем геометрию, а не структуру
   контуров) — одинаково для всех моделей.
б) Генеративная модель по образцу SketchRNN (Ha & Eck, 2017; только декодер): LSTM 2×512, вход на шаге —
   предыдущий шаг (Δx/s, Δy/s, one-hot пера из 3 классов) + эмбеддинг символа (+ вектор стиля z).
   Выход — смесь M = 5 двумерных гауссиан для (Δx, Δy) (mixture density network, MDN) и 3 логита пера
   (продолжить / поднять перо / конец буквы). Потеря — отрицательное лог-правдоподобие (NLL) смеси
   + перекрёстная энтропия (CE) пера. Генерация — по шагам с температурой τ до терминатора.
в) StrokeLSTMGenerator — обёртка с протоколом Generator из fontgen/metrics.py: контур → растр 64×64.

s — нормировка приращений (ст. отклонение Δ по train), хранится в конфиге чекпойнта.
"""

from __future__ import annotations

import itertools
import math
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from fontgen.data.charsets import N_CHARS
from fontgen.data.strokes import MAX_LEN, PEN_END, PEN_UP, rasterize_stroke3
from fontgen.utils import get_device, load_checkpoint

STEP_DIM = 5  # Δx/s, Δy/s, one-hot пера (3)
# Нижняя граница log σ компонент смеси (в нормированных единицах). У букв много строго вертикальных и
# горизонтальных отрезков (Δx или Δy ровно 0): без границы σ → 0, NLL → −∞, и обучение «скачет».
# σ ≥ e^−4 · s ≈ 0.006 ед. ≈ 0.2 px — точнее, чем различимо на растре 64×64.
LOG_SIGMA_MIN = -4.0


def encode_steps(seq: torch.Tensor, scale: float) -> torch.Tensor:
    """stroke-3 [..., 3] → вход сети [..., 5]."""
    pen = F.one_hot(seq[..., 2].round().long().clamp(0, 2), 3).to(seq.dtype)
    return torch.cat([seq[..., :2] / scale, pen], -1)


def start_token(n: int, device=None) -> torch.Tensor:
    """Стартовый шаг (0, 0, p = 1): «перо поднято, сейчас начнётся контур»."""
    s = torch.zeros(n, 1, 3, device=device)
    s[..., 2] = PEN_UP
    return s


# =================================================================================================
# а) прогноз следующих шагов
# =================================================================================================
class RNNForecaster(nn.Module):
    """cell ∈ {lstm, gru, rnn}; 2 слоя по 256 → Linear(2): прогноз (Δx, Δy)/s следующего шага."""

    def __init__(self, cell: str = "lstm", hidden: int = 256, layers: int = 2, dropout: float = 0.0):
        super().__init__()
        cls = {"lstm": nn.LSTM, "gru": nn.GRU, "rnn": nn.RNN}[cell]
        kw = {"nonlinearity": "tanh"} if cell == "rnn" else {}
        self.cell = cell
        self.rnn = cls(STEP_DIM, hidden, layers, batch_first=True, dropout=dropout if layers > 1 else 0.0, **kw)
        self.head = nn.Linear(hidden, 2)

    def forward(self, x: torch.Tensor, state=None):
        """x [B, L, 5] → прогноз [B, L, 2] (на позиции t — шаг t + 1), state."""
        out, state = self.rnn(x, state)
        return self.head(out), state

    @torch.no_grad()
    def rollout(self, x: torch.Tensor, pen_future: torch.Tensor, horizon: int) -> torch.Tensor:
        """Многошаговый прогноз из каждой позиции.

        x [B, L, 5] — настоящие шаги; pen_future [B, L, horizon, 3] — one-hot пера будущих шагов
        (для начала t и шага k — перо шага t + 1 + k). Возвращает [B, L, horizon, 2]:
        out[b, t, k] — прогноз Δ шага t + 1 + k по истории s_0..s_t.
        """
        b, length, _ = x.shape
        states, preds = [], []
        state = None
        for t in range(length):  # состояния всех слоёв после каждого шага
            o, state = self.rnn(x[:, t:t + 1], state)
            preds.append(self.head(o[:, 0]))
            states.append(state)
        if self.cell == "lstm":
            h = torch.stack([s[0] for s in states], 2)  # [layers, B, L, H]
            c = torch.stack([s[1] for s in states], 2)
            state = (h.flatten(1, 2).contiguous(), c.flatten(1, 2).contiguous())
        else:
            state = torch.stack(states, 2).flatten(1, 2).contiguous()
        pred = torch.stack(preds, 1).reshape(b * length, 2)
        pen = pen_future.reshape(b * length, horizon, 3)
        out = [pred]
        for k in range(1, horizon):
            inp = torch.cat([pred, pen[:, k - 1]], -1)[:, None]
            o, state = self.rnn(inp, state)
            pred = self.head(o[:, 0])
            out.append(pred)
        return torch.stack(out, 1).view(b, length, horizon, 2)


class MLPForecaster(nn.Module):
    """МСП по скользящему окну из window последних шагов (слева дополнение нулями)."""

    def __init__(self, window: int = 8, hidden: int = 256, layers: int = 3):
        super().__init__()
        self.window = window
        dims = [window * STEP_DIM] + [hidden] * (layers - 1)
        mods = []
        for a, b in itertools.pairwise(dims):
            mods += [nn.Linear(a, b), nn.ReLU(inplace=True)]
        self.net = nn.Sequential(*mods, nn.Linear(dims[-1], 2))

    def windows(self, x: torch.Tensor) -> torch.Tensor:
        """[B, L, 5] → [B, L, W, 5]: окно, заканчивающееся на шаге t."""
        xp = F.pad(x, (0, 0, self.window - 1, 0))
        return xp.unfold(1, self.window, 1).permute(0, 1, 3, 2)

    def forward(self, x: torch.Tensor, state=None):
        w = self.windows(x)
        return self.net(w.flatten(2)), None

    @torch.no_grad()
    def rollout(self, x: torch.Tensor, pen_future: torch.Tensor, horizon: int) -> torch.Tensor:
        b, length, _ = x.shape
        w = self.windows(x).reshape(b * length, self.window, STEP_DIM)
        pen = pen_future.reshape(b * length, horizon, 3)
        out = []
        for k in range(horizon):
            pred = self.net(w.flatten(1))
            out.append(pred)
            if k + 1 < horizon:
                w = torch.cat([w[:, 1:], torch.cat([pred, pen[:, k]], -1)[:, None]], 1)
        return torch.stack(out, 1).view(b, length, horizon, 2)


def baseline_rollout(x: torch.Tensor, horizon: int, kind: str = "repeat") -> torch.Tensor:
    """Базовые прогнозы [B, L, horizon, 2] из каждой позиции t (в тех же нормированных единицах).

    repeat — «повторить последний шаг»: Δ̂_{t+k} = Δ_t (движение с постоянной скоростью);
    linear — линейная экстраполяция приращений по двум последним шагам:
             Δ̂_{t+k} = Δ_t + k·(Δ_t − Δ_{t−1}) (постоянное «ускорение»).
    """
    d = x[..., :2]
    k = torch.arange(1, horizon + 1, device=x.device, dtype=x.dtype)[None, None, :, None]
    last = d[:, :, None]
    if kind == "repeat":
        return last.expand(-1, -1, horizon, -1).clone()
    prev = F.pad(d, (0, 0, 1, 0))[:, :-1, None]
    return last + k * (last - prev)


def make_forecaster(kind: str, cfg: dict) -> nn.Module:
    if kind == "mlp":
        return MLPForecaster(cfg.get("window", 8), cfg.get("mlp_hidden", 256), cfg.get("mlp_layers", 3))
    return RNNForecaster(kind, cfg.get("hidden", 256), cfg.get("layers", 2), cfg.get("dropout", 0.0))


def forecast_targets(seq: torch.Tensor, lengths: torch.Tensor):
    """Цели прогноза на 1 шаг: на позиции t — Δ шага t + 1; маска — t + 1 < L − 1 (без терминатора)."""
    tgt = F.pad(seq[:, 1:, :2], (0, 0, 0, 1))
    pos = torch.arange(seq.shape[1], device=seq.device)[None]
    mask = pos + 1 < (lengths[:, None] - 1)
    return tgt, mask


# =================================================================================================
# б) генеративная модель (SketchRNN-декодер + MDN)
# =================================================================================================
class StrokeSketchRNN(nn.Module):
    def __init__(self, hidden: int = 512, layers: int = 2, n_mix: int = 5, char_emb: int = 32, z_dim: int = 0,
                 dropout: float = 0.0):
        super().__init__()
        self.hidden, self.layers, self.n_mix, self.z_dim = hidden, layers, n_mix, z_dim
        self.emb = nn.Embedding(N_CHARS, char_emb)
        cond = char_emb + z_dim
        self.init = nn.Linear(cond, 2 * layers * hidden)  # начальное состояние из условия (как в SketchRNN)
        self.rnn = nn.LSTM(STEP_DIM + cond, hidden, layers, batch_first=True,
                           dropout=dropout if layers > 1 else 0.0)
        self.head = nn.Linear(hidden, 6 * n_mix + 3)

    def condition(self, char_ids: torch.Tensor, z: torch.Tensor | None) -> torch.Tensor:
        c = self.emb(char_ids)
        if self.z_dim:
            if z is None:
                raise ValueError("модель обучена со стилем: нужен z")
            c = torch.cat([c, z], -1)
        return c

    def init_state(self, cond: torch.Tensor):
        hc = torch.tanh(self.init(cond)).view(-1, 2, self.layers, self.hidden).permute(1, 2, 0, 3)
        return hc[0].contiguous(), hc[1].contiguous()

    def forward(self, x: torch.Tensor, char_ids: torch.Tensor, z: torch.Tensor | None = None, state=None):
        """x [B, L, 5] — предыдущие шаги (первый — стартовый) → параметры [B, L, 6M + 3], state."""
        cond = self.condition(char_ids, z)
        if state is None:
            state = self.init_state(cond)
        inp = torch.cat([x, cond[:, None].expand(-1, x.shape[1], -1)], -1)
        out, state = self.rnn(inp, state)
        return self.head(out), state

    def split_params(self, p: torch.Tensor):
        m = self.n_mix
        logit_pi, mu, log_sigma, rho_raw, pen = torch.split(p, [m, 2 * m, 2 * m, m, 3], -1)
        mu = mu.unflatten(-1, (m, 2))
        log_sigma = log_sigma.unflatten(-1, (m, 2)).clamp(LOG_SIGMA_MIN, 3)
        rho = 0.95 * torch.tanh(rho_raw)
        return logit_pi, mu, log_sigma, rho, pen

    def loss(self, params: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, scale: float):
        """target [B, L, 3] (stroke-3), mask [B, L]. Возвращает (NLL смеси на шаг, CE пера на шаг)."""
        logit_pi, mu, log_sigma, rho, pen = self.split_params(params)
        xy = (target[..., :2] / scale)[..., None, :]  # [B, L, 1, 2]
        pen_t = target[..., 2].round().long().clamp(0, 2)
        lp = mixture_log_prob(xy, logit_pi, mu, log_sigma, rho)  # [B, L]
        m_xy = mask & (pen_t != PEN_END)  # у терминатора смещения нет
        nll = -(lp * m_xy).sum() / m_xy.sum().clamp_min(1)
        ce = F.cross_entropy(pen.flatten(0, 1), pen_t.flatten(), reduction="none").view_as(lp)
        ce = (ce * mask).sum() / mask.sum().clamp_min(1)
        return nll, ce

    @torch.no_grad()
    def sample(self, char_ids: torch.Tensor, z: torch.Tensor | None, scale: float, tau: float = 0.4,
               max_len: int = MAX_LEN, generator: torch.Generator | None = None) -> list[np.ndarray]:
        """Генерация по шагам до терминатора. Возвращает список stroke-3 (с терминатором в конце)."""
        n, dev = len(char_ids), char_ids.device
        cond = self.condition(char_ids, z)
        state = self.init_state(cond)
        x = encode_steps(start_token(n, dev), scale)
        out = torch.zeros(n, max_len, 3, device=dev)
        done = torch.zeros(n, dtype=torch.bool, device=dev)
        lengths = torch.full((n,), max_len, dtype=torch.long, device=dev)
        for t in range(max_len):
            inp = torch.cat([x, cond[:, None]], -1)
            o, state = self.rnn(inp, state)
            step = sample_step(*self.split_params(self.head(o[:, 0])), tau, generator)
            if t == max_len - 1:
                step[:, 2] = PEN_END
            step[done] = 0.0
            out[:, t] = step
            ended = (step[:, 2] == PEN_END) & ~done
            lengths[ended] = t + 1
            done |= ended
            if bool(done.all()):
                break
            x = encode_steps(step[:, None], 1.0)
        out[..., :2] *= scale
        out, lengths = out.cpu().numpy(), lengths.cpu().numpy()
        return [out[i, :lengths[i]] for i in range(n)]


def mixture_log_prob(xy, logit_pi, mu, log_sigma, rho):
    """log p(xy) смеси двумерных гауссиан. xy [..., 1, 2], mu/log_sigma [..., M, 2], rho/logit_pi [..., M]."""
    z = (xy - mu) * torch.exp(-log_sigma)
    zx, zy = z[..., 0], z[..., 1]
    one_m = 1 - rho ** 2
    q = (zx ** 2 + zy ** 2 - 2 * rho * zx * zy) / one_m
    log_n = -q / 2 - log_sigma.sum(-1) - 0.5 * torch.log(one_m) - math.log(2 * math.pi)
    return torch.logsumexp(F.log_softmax(logit_pi, -1) + log_n, -1)


def sample_step(logit_pi, mu, log_sigma, rho, pen, tau: float, generator=None) -> torch.Tensor:
    """Один шаг [N, 3] в нормированных единицах: компонента ~ softmax(π/τ), N(μ, σ²τ), перо ~ softmax(pen/τ)."""
    tau = max(float(tau), 1e-3)
    n = logit_pi.shape[0]
    idx = torch.multinomial(F.softmax(logit_pi / tau, -1), 1, generator=generator)[:, 0]
    ar = torch.arange(n, device=mu.device)
    m, s, r = mu[ar, idx], torch.exp(log_sigma[ar, idx]) * math.sqrt(tau), rho[ar, idx]
    e = torch.randn(n, 2, device=mu.device, generator=generator)
    dx = m[:, 0] + s[:, 0] * e[:, 0]
    dy = m[:, 1] + s[:, 1] * (r * e[:, 0] + torch.sqrt(1 - r ** 2) * e[:, 1])
    p = torch.multinomial(F.softmax(pen / tau, -1), 1, generator=generator)[:, 0].float()
    return torch.stack([dx, dy, p], -1)


# =================================================================================================
# в) обёртка-генератор (протокол fontgen.metrics.Generator)
# =================================================================================================
class StrokeLSTMGenerator:
    """Рисует контур StrokeSketchRNN и растеризует его. С z_dim > 0 стиль — μ условного VAE по образцам."""

    def __init__(self, model: StrokeSketchRNN, scale: float, cvae: nn.Module | None = None, tau: float = 0.4,
                 raster: str = "fixed", max_len: int = MAX_LEN, device=None, seed: int = 0, fill: str = "nonzero"):
        self.device = get_device(device)
        self.model = model.to(self.device).eval()
        self.cvae = cvae.to(self.device).eval() if cvae is not None else None
        self.scale, self.tau, self.raster, self.max_len, self.fill = scale, tau, raster, max_len, fill
        self.gen = torch.Generator(device="cpu").manual_seed(seed)
        if model.z_dim and cvae is None:
            raise ValueError("для модели со стилем нужен энкодер стиля (FontCVAE)")

    @property
    def uses_style(self) -> bool:
        return self.model.z_dim > 0

    @torch.no_grad()
    def style(self, refs, ref_ids, ref_mask=None) -> torch.Tensor | None:
        if not self.uses_style:
            return None
        mu, _ = self.cvae.encode(refs.to(self.device).float(), ref_ids.to(self.device), None if ref_mask is None
                                 else ref_mask.to(self.device))
        return mu

    @torch.no_grad()
    def generate_strokes(self, char_ids: torch.Tensor, z: torch.Tensor | None = None, tau: float | None = None,
                         batch: int = 2048) -> list[np.ndarray]:
        char_ids = char_ids.to(self.device)
        out = []
        for i in range(0, len(char_ids), batch):
            zb = None if z is None else z[i:i + batch].to(self.device)
            # сэмплирование на CPU-генераторе даёт воспроизводимость; шум переносим на устройство
            g = None if self.device.type != "cpu" else self.gen
            out += self.model.sample(char_ids[i:i + batch], zb, self.scale, self.tau if tau is None else tau,
                                     self.max_len, g)
        return out

    @torch.no_grad()
    def generate(self, refs, ref_ids, target_ids, ref_mask=None) -> torch.Tensor:
        """refs [B,K,1,64,64], ref_ids [B,K], target_ids [B,T] → [B,T,1,64,64] в [0, 1]."""
        b, t = target_ids.shape
        z = self.style(refs, ref_ids, ref_mask)
        zz = None if z is None else z.repeat_interleave(t, 0)
        seqs = self.generate_strokes(target_ids.reshape(-1), zz)
        imgs = np.stack([rasterize_stroke3(s, 64, self.raster, self.fill) for s in seqs])
        return torch.from_numpy(imgs).view(b, t, 1, 64, 64).to(refs.device)

    @classmethod
    def load(cls, path: str | Path, device=None, tau: float | None = None, raster: str | None = None,
             seed: int = 0) -> StrokeLSTMGenerator:
        ck = load_checkpoint(path)
        cfg = ck["config"]
        model = build_sketch_rnn(cfg)
        model.load_state_dict(ck["state_dict"])
        cvae = None
        if cfg.get("z_dim", 0):
            from fontgen.models.cvae import FontCVAE

            cvae = FontCVAE(cfg["z_dim"], cfg.get("cvae_inject_char", False))
            cvae.load_state_dict(ck["cvae_state_dict"])  # энкодер стиля хранится вместе с моделью
        return cls(model, cfg["delta_scale"], cvae, cfg.get("tau", 0.4) if tau is None else tau,
                   raster or cfg.get("raster", "fixed"), cfg.get("max_len", MAX_LEN), device, seed,
                   cfg.get("fill", "nonzero"))


def build_sketch_rnn(cfg: dict) -> StrokeSketchRNN:
    return StrokeSketchRNN(cfg.get("hidden", 512), cfg.get("layers", 2), cfg.get("n_mix", 5), cfg.get("char_emb", 32),
                           cfg.get("z_dim", 0), cfg.get("dropout", 0.0))
