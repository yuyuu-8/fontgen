"""Аппроксимация контура буквы нейросетью (ТЗ, модуль «контуры»).

Каждый замкнутый контур буквы рассматривается как функция t ↦ (x(t), y(t)), t ∈ [0, 1).
Контур перепараметризуется по длине дуги (arc-length reparametrization): берётся n точек на равных
расстояниях вдоль ломаной, t = доля пройденной длины. Затем сеть учится восстанавливать (x, y) по t.

Модели:
  * MLP без признаков Фурье — вход 2t − 1, скрытые слои tanh;
  * MLP с признаками Фурье (Fourier features) [sin 2πkt, cos 2πkt], k = 1…K, — вход периодичен,
    поэтому аппроксимация автоматически замкнута;
  * SIREN (sinusoidal representation network) — синусоидальная активация sin(ω₀·(Wx + b))
    с инициализацией из статьи Sitzmann et al., 2020;
  * классический метод: усечённый ряд Фурье (truncated Fourier series) с K гармониками —
    4K + 2 вещественных коэффициента на контур.

Буквы с несколькими контурами (у «O» два, у «B» три) аппроксимируются по контурам отдельно:
каждый контур — своя независимая сеть. Чтобы это было быстро, B независимых сетей хранятся как
«пачка» весов [B, in, out] и считаются одним batched-умножением (torch.baddbmm); градиент суммы
потерь по весам сети b равен градиенту её собственной потери, поэтому это ровно B отдельных обучений.

Ошибка — среднее расстояние (mean distance) от точек аппроксимации до истинного контура (исходной
ломаной из outlines.pkl); дополнительно считается симметричный вариант (полусумма расстояний
«аппроксимация → контур» и «контур → аппроксимация»), который не обмануть «схлопнутой» кривой.
Координаты — в единицах em/2 (см. fontgen.data.build_dataset).
"""

from __future__ import annotations

import math

import numpy as np
import torch
from torch import nn

# --- геометрия ---------------------------------------------------------------------------------


def _clean_polygon(pts: np.ndarray) -> np.ndarray:
    """Убирает повтор первой точки в конце и подряд идущие совпадающие точки."""
    p = np.asarray(pts, dtype=np.float64)
    if len(p) > 1 and np.allclose(p[0], p[-1]):
        p = p[:-1]
    keep = np.ones(len(p), bool)
    keep[1:] = np.linalg.norm(np.diff(p, axis=0), axis=1) > 1e-12
    return p[keep]


def contour_length(pts: np.ndarray) -> float:
    p = _clean_polygon(pts)
    closed = np.vstack([p, p[:1]])
    return float(np.linalg.norm(np.diff(closed, axis=0), axis=1).sum())


def resample_arclength(pts: np.ndarray, n: int = 256) -> tuple[np.ndarray, np.ndarray]:
    """Перепараметризация замкнутой ломаной по длине дуги.

    Возвращает (points [n, 2], t [n]), t_k = k / n — доля пройденной длины; соседние точки отстоят
    друг от друга на L / n вдоль контура (L — его длина).
    """
    p = _clean_polygon(pts)
    closed = np.vstack([p, p[:1]])
    seg = np.linalg.norm(np.diff(closed, axis=0), axis=1)
    s = np.concatenate([[0.0], np.cumsum(seg)])
    t = np.arange(n) / n
    u = t * s[-1]
    out = np.stack([np.interp(u, s, closed[:, 0]), np.interp(u, s, closed[:, 1])], axis=1)
    return out, t


def point_to_polyline(q: np.ndarray, poly: np.ndarray, closed: bool = True) -> np.ndarray:
    """Расстояние от каждой точки q [N, 2] до ломаной poly [M, 2] (по отрезкам, не по вершинам)."""
    q = np.asarray(q, dtype=np.float64)
    a = _clean_polygon(poly) if closed else np.asarray(poly, dtype=np.float64)
    b = np.roll(a, -1, axis=0) if closed else a[1:]
    a = a if closed else a[:-1]
    ab = b - a  # [M, 2]
    ab2 = np.maximum((ab ** 2).sum(-1), 1e-18)
    out = np.empty(len(q))
    for i in range(0, len(q), 512):  # по кускам, чтобы не раздувать память
        ap = q[i:i + 512, None, :] - a[None]  # [n, M, 2]
        tt = np.clip((ap * ab).sum(-1) / ab2, 0.0, 1.0)
        d = ap - tt[..., None] * ab
        out[i:i + 512] = np.sqrt((d ** 2).sum(-1).min(1))
    return out


def contour_error(pred: np.ndarray, true_poly: np.ndarray) -> dict:
    """mean — среднее расстояние от точек аппроксимации до истинного контура (метрика ТЗ);
    sym — полусумма этого и обратного расстояния (от точек истинного контура до аппроксимации);
    max — максимальное отклонение аппроксимации (аналог расстояния Хаусдорфа в одну сторону)."""
    d1 = point_to_polyline(pred, true_poly)
    dense_true, _ = resample_arclength(true_poly, max(512, len(pred)))
    d2 = point_to_polyline(dense_true, pred)
    return {"mean": float(d1.mean()), "sym": float(0.5 * (d1.mean() + d2.mean())), "max": float(d1.max())}


# --- признаки Фурье и ряд Фурье ----------------------------------------------------------------


def fourier_features(t: torch.Tensor | np.ndarray, k: int) -> torch.Tensor:
    """t [N] → [N, 2K]: [sin 2πkt, cos 2πkt], k = 1…K. Периодичны по t с периодом 1."""
    t = torch.as_tensor(t, dtype=torch.float32)
    freqs = torch.arange(1, k + 1, dtype=torch.float32, device=t.device)
    ang = 2 * math.pi * t[:, None] * freqs[None]
    return torch.cat([torch.sin(ang), torch.cos(ang)], dim=1)


class FourierSeries:
    """Усечённый ряд Фурье замкнутой кривой: z(t) = Σ_{|k| ≤ K} c_k e^{2πikt}, отдельно для x и y.

    Коэффициенты считаются по равномерной (по длине дуги) выборке через БПФ (FFT) — это проекция
    в L², т. е. наилучшее приближение тригонометрическим многочленом степени K в среднеквадратичном.
    Число вещественных коэффициентов: 2 · (2K + 1) = 4K + 2.
    """

    def __init__(self, k: int):
        self.k = k
        self.coef: np.ndarray | None = None  # [K+1, 2] complex

    @property
    def n_params(self) -> int:
        return 4 * self.k + 2

    def fit(self, points: np.ndarray) -> FourierSeries:
        n = len(points)
        if self.k > n // 2 - 1:
            raise ValueError(f"K={self.k} больше предела Найквиста для {n} точек")
        c = np.fft.rfft(np.asarray(points, dtype=np.float64), axis=0) / n
        self.coef = c[: self.k + 1]
        return self

    def __call__(self, t: np.ndarray) -> np.ndarray:
        t = np.asarray(t, dtype=np.float64)
        k = np.arange(self.k + 1)
        e = np.exp(2j * math.pi * t[:, None] * k[None])  # [N, K+1]
        w = np.full(self.k + 1, 2.0)
        w[0] = 1.0  # c_{-k} = conj(c_k) для вещественного сигнала
        return np.real(e @ (self.coef * w[:, None]))


# --- нейросети: B независимых сетей в одной «пачке» --------------------------------------------


class BatchedLinear(nn.Module):
    """B независимых полносвязных слоёв: x [B, N, in] → [B, N, out]."""

    def __init__(self, n_nets: int, fin: int, fout: int, init: str = "default", w0: float = 30.0):
        super().__init__()
        self.weight = nn.Parameter(torch.empty(n_nets, fin, fout))
        self.bias = nn.Parameter(torch.empty(n_nets, 1, fout))
        if init == "siren_first":
            bound_w = 1.0 / fin
        elif init == "siren_hidden":
            bound_w = math.sqrt(6.0 / fin) / w0
        else:  # как у nn.Linear по умолчанию
            bound_w = 1.0 / math.sqrt(fin)
        nn.init.uniform_(self.weight, -bound_w, bound_w)
        nn.init.uniform_(self.bias, -1.0 / math.sqrt(fin), 1.0 / math.sqrt(fin))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return torch.baddbmm(self.bias, x, self.weight)


class ContourNet(nn.Module):
    """B независимых сетей t ↦ (x, y).

    kind: "mlp" — вход 2t − 1; "fourier" — вход fourier_features(t, n_freq); "siren" — вход 2t − 1,
    активация sin(ω₀ ·), последний слой линейный.
    """

    def __init__(self, n_nets: int = 1, kind: str = "fourier", n_freq: int = 8, hidden: int = 64,
                 n_layers: int = 2, act: str = "tanh", w0: float = 30.0):
        super().__init__()
        self.kind, self.n_freq, self.w0, self.n_nets = kind, n_freq, w0, n_nets
        fin = 2 * n_freq if kind == "fourier" else 1
        dims = [fin] + [hidden] * n_layers
        layers = []
        for i, (a, b) in enumerate(zip(dims[:-1], dims[1:])):
            init = ("siren_first" if i == 0 else "siren_hidden") if kind == "siren" else "default"
            layers.append(BatchedLinear(n_nets, a, b, init=init, w0=w0))
        self.hidden = nn.ModuleList(layers)
        self.out = BatchedLinear(n_nets, hidden, 2, init="siren_hidden" if kind == "siren" else "default", w0=w0)
        self.act = {"tanh": torch.tanh, "relu": torch.relu}[act] if kind != "siren" else None

    def features(self, t: torch.Tensor) -> torch.Tensor:
        if self.kind == "fourier":
            return fourier_features(t, self.n_freq).to(t.device)
        return (2 * t - 1)[:, None]

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """t [N] → [B, N, 2]."""
        h = self.features(t.float()).unsqueeze(0).expand(self.n_nets, -1, -1)
        for layer in self.hidden:
            h = layer(h)
            h = torch.sin(self.w0 * h) if self.kind == "siren" else self.act(h)
        return self.out(h)

    def n_params_per_net(self) -> int:
        return sum(p.numel() for p in self.parameters()) // self.n_nets


def fit_contours(targets: np.ndarray, t: np.ndarray, *, kind: str = "fourier", n_freq: int = 8,
                 hidden: int = 64, n_layers: int = 2, act: str = "tanh", w0: float = 30.0,
                 steps: int = 3000, lr: float = 3e-3, device: str = "cpu", seed: int = 0,
                 log_every: int = 0) -> tuple[ContourNet, list[float]]:
    """Обучает по одной сети на каждый контур: targets [B, n, 2] — равномерные выборки, t [n].

    Полный батч, MSE, Adam с косинусным уменьшением шага до lr/100. Возвращает (сеть, история потерь).
    """
    torch.manual_seed(seed)
    dev = torch.device(device)
    y = torch.as_tensor(targets, dtype=torch.float32, device=dev)
    tt = torch.as_tensor(t, dtype=torch.float32, device=dev)
    net = ContourNet(len(y), kind=kind, n_freq=n_freq, hidden=hidden, n_layers=n_layers, act=act, w0=w0).to(dev)
    opt = torch.optim.Adam(net.parameters(), lr=lr)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps, eta_min=lr / 100)
    hist = []
    for step in range(steps):
        opt.zero_grad(set_to_none=True)
        # сумма по сетям средних MSE: каждая сеть получает градиент только своей потери
        loss = ((net(tt) - y) ** 2).mean(dim=(1, 2)).sum()
        loss.backward()
        opt.step()
        sched.step()
        if log_every and (step % log_every == 0 or step == steps - 1):
            hist.append(loss.item() / len(y))
    return net.cpu(), hist


@torch.no_grad()
def predict(net: ContourNet, t: np.ndarray) -> np.ndarray:
    """→ [B, N, 2] numpy."""
    net.eval()
    return net(torch.as_tensor(t, dtype=torch.float32)).numpy().astype(np.float64)
