"""Аппроксимация контура: перепараметризация, признаки Фурье, ряд Фурье, обучение сети."""

import math

import numpy as np
import pytest
import torch

from fontgen.models.contour import (
    ContourNet,
    FourierSeries,
    contour_error,
    fit_contours,
    fourier_features,
    point_to_polyline,
    predict,
    resample_arclength,
)


def _circle(n=400, r=0.7, cx=0.1, cy=-0.2, phase=0.3):
    a = 2 * np.pi * np.arange(n) / n + phase
    return np.stack([cx + r * np.cos(a), cy + r * np.sin(a)], 1)


def test_resample_uniform_steps_on_square():
    # квадрат со стороной 1, длина 4; при n кратном 4 точки попадают в углы — все шаги ровно 4/n
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    p, t = resample_arclength(sq, 200)
    steps = np.linalg.norm(np.diff(np.vstack([p, p[:1]]), axis=0), axis=1)
    assert np.allclose(steps, 4 / 200, atol=1e-12)
    assert np.allclose(t, np.arange(200) / 200)


def test_resample_uniform_steps_on_irregular_polygon():
    # окружность с неравномерно расставленными вершинами → после перепараметризации шаги равны
    rng = np.random.default_rng(0)
    a = np.sort(rng.uniform(0, 2 * np.pi, 3000))
    poly = np.stack([np.cos(a), np.sin(a)], 1)
    p, _ = resample_arclength(poly, 300)
    steps = np.linalg.norm(np.diff(np.vstack([p, p[:1]]), axis=0), axis=1)
    assert steps.std() / steps.mean() < 1e-3
    # закрывающая точка, совпадающая с первой, и повторы не ломают результат
    p2, _ = resample_arclength(np.vstack([poly, poly[:1], poly[:1]]), 300)
    assert np.allclose(p, p2)


def test_fourier_features_periodic():
    t = torch.linspace(0, 1, 101)
    f = fourier_features(t, 16)
    assert f.shape == (101, 32)
    assert torch.allclose(f[0], f[-1], atol=1e-5)  # t = 0 и t = 1 — одна точка
    assert torch.allclose(fourier_features(t + 3.0, 16), f, atol=1e-4)
    # сеть с признаками Фурье тоже периодична
    net = ContourNet(2, kind="fourier", n_freq=8)
    y = net(torch.tensor([0.0, 1.0, 0.25, 2.25]))
    assert torch.allclose(y[:, 0], y[:, 1], atol=1e-5) and torch.allclose(y[:, 2], y[:, 3], atol=1e-4)


def test_fourier_series_restores_circle():
    c = _circle()
    pts, t = resample_arclength(c, 256)
    fs = FourierSeries(1).fit(pts)
    assert fs.n_params == 6
    te = (np.arange(1000) + 0.5) / 1000
    rec = fs(te)
    r = np.linalg.norm(rec - np.array([0.1, -0.2]), axis=1)
    assert np.allclose(r, 0.7, atol=1e-4)  # отклонение только от вписанного 400-угольника
    assert np.allclose(fs(t), pts, atol=1e-4)
    # больше гармоник не нужно: старшие коэффициенты нулевые
    assert np.abs(FourierSeries(8).fit(pts).coef[2:]).max() < 1e-5


def test_point_to_polyline_and_error():
    sq = np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float)
    q = np.array([[0.5, -0.2], [0.5, 0.5], [2, 2], [0.5, 0.0]])
    assert np.allclose(point_to_polyline(q, sq), [0.2, 0.5, math.sqrt(2), 0.0])
    e = contour_error(resample_arclength(sq, 400)[0], sq)
    assert e["mean"] < 1e-12 and e["sym"] < 1e-3


def test_contour_net_shapes():
    for kind in ("mlp", "fourier", "siren"):
        net = ContourNet(3, kind=kind, n_freq=4, hidden=16, n_layers=2)
        assert net(torch.rand(50)).shape == (3, 50, 2)
    assert ContourNet(1, kind="fourier", n_freq=8, hidden=64, n_layers=2).n_params_per_net() == 16 * 64 + 64 + 64 * 64 + 64 + 64 * 2 + 2


@pytest.mark.slow
def test_fit_circle_and_independence():
    c = _circle()
    pts, t = resample_arclength(c, 128)
    sq, _ = resample_arclength(np.array([[0, 0], [1, 0], [1, 1], [0, 1]], float) - 0.5, 128)
    net, hist = fit_contours(np.stack([pts, sq]), t, kind="fourier", n_freq=4, hidden=32, steps=1500, lr=1e-2,
                             log_every=100)
    assert hist[-1] < hist[0] * 1e-2
    p = predict(net, (np.arange(500) + 0.5) / 500)
    assert contour_error(p[0], c)["mean"] < 5e-3
    assert contour_error(p[1], sq)["mean"] < 2e-2
