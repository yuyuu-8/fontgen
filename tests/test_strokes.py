"""Буква как последовательность штрихов: РДП, stroke-3, растеризация, MDN и обёртка-генератор."""

import numpy as np
import pytest
import torch

from fontgen.data.strokes import (
    EPS,
    PEN_END,
    PEN_UP,
    StrokeDataset,
    contours_to_stroke3,
    rasterize_contours,
    rasterize_stroke3,
    rdp,
    rdp_closed,
    stroke3_to_contours,
)
from fontgen.models.lstm_strokes import (
    MLPForecaster,
    RNNForecaster,
    StrokeLSTMGenerator,
    StrokeSketchRNN,
    baseline_rollout,
    encode_steps,
    mixture_log_prob,
    start_token,
)


def _circle(n=200, r=0.5):
    a = np.linspace(0, 2 * np.pi, n, endpoint=False)
    return np.column_stack([r * np.cos(a), r * np.sin(a)]).astype(np.float32)


def _square(h=0.5):
    return np.array([[-h, -h], [h, -h], [h, h], [-h, h]], dtype=np.float32)


# --- РДП ---------------------------------------------------------------------------------------
def test_rdp_keeps_ends_and_reduces():
    rng = np.random.default_rng(0)
    pts = np.cumsum(rng.normal(size=(300, 2)) * 0.01, 0).astype(np.float32)
    for eps in (0.0, 0.005, EPS, 0.1):
        s = rdp(pts, eps)
        assert 2 <= len(s) <= len(pts)
        np.testing.assert_allclose(s[0], pts[0])
        np.testing.assert_allclose(s[-1], pts[-1])
    # прямая с лишними точками → два конца
    line = np.column_stack([np.linspace(0, 1, 50), np.linspace(0, 2, 50)])
    assert len(rdp(line, 1e-6)) == 2
    # точки упрощённой ломаной — подмножество исходных, порядок сохранён
    s = rdp(pts, EPS)
    idx = [int(np.flatnonzero((pts == p).all(1))[0]) for p in s]
    assert idx == sorted(idx)


def test_rdp_closed():
    c = _circle()
    s = rdp_closed(c, EPS)
    assert 3 <= len(s) < len(c)
    np.testing.assert_allclose(s[0], c[0])
    # отклонение упрощённого контура от окружности не больше допуска (с запасом на хорду)
    r = np.linalg.norm(s, axis=1)
    assert np.all(np.abs(r - 0.5) < 1e-5)
    assert len(rdp_closed(np.zeros((5, 2), np.float32))) < 3  # вырожденный контур


# --- stroke-3 -----------------------------------------------------------------------------------
def test_stroke3_roundtrip():
    rng = np.random.default_rng(1)
    conts = [rng.normal(size=(n, 2)).astype(np.float32) for n in (5, 3, 9)]
    s = contours_to_stroke3(conts)
    assert s.shape == (5 + 3 + 9 + 1, 3)
    assert s[-1, 2] == PEN_END and (s[:-1, 2] != PEN_END).all()
    assert (s[:, 2] == PEN_UP).sum() == 3
    back = stroke3_to_contours(s)
    assert len(back) == 3
    for a, b in zip(conts, back):
        np.testing.assert_allclose(a, b, atol=1e-5)
    np.testing.assert_allclose(contours_to_stroke3(back), s, atol=1e-5)


def test_stroke3_tail_without_terminator():
    s = contours_to_stroke3([_square()])[:-2]  # обрезанная генерация: нет терминатора и p = 1
    back = stroke3_to_contours(s)
    assert len(back) == 1 and len(back[0]) == 3


# --- растеризация -------------------------------------------------------------------------------
def test_rasterize_square_filled():
    img = rasterize_contours([_square(0.5)])
    assert img.shape == (64, 64) and img.min() >= 0 and img.max() <= 1
    assert img[35, 32] == 1.0 and img[2, 2] == 0.0
    # площадь ≈ (31 px)², сторона квадрата 1 ед. = 31 px
    assert abs(img.sum() - 31 ** 2) < 0.05 * 31 ** 2
    # чёт-нечет: внутренний контур — дырка при любом направлении обхода
    ring = rasterize_contours([_square(0.5), _square(0.25)], fill="evenodd")
    assert ring[35, 32] == 0.0 and ring[35, 32 + 12] == 1.0
    # ненулевое число оборотов: дырка, только если внутренний контур обходится в другую сторону
    ring = rasterize_contours([_square(0.5), _square(0.25)[::-1]], fill="nonzero")
    assert ring[35, 32] == 0.0 and ring[35, 32 + 12] == 1.0
    assert rasterize_contours([_square(0.5), _square(0.25)], fill="nonzero")[35, 32] == 1.0
    # перекрывающиеся контуры одного направления (как в вариативных шрифтах): объединение без дырки
    a, b = _square(0.3) + [-0.2, 0], _square(0.3) + [0.2, 0]
    assert rasterize_contours([a, b], fill="nonzero")[35, 32] == 1.0
    assert rasterize_contours([a, b], fill="evenodd")[35, 32] == 0.0
    # bbox-нормирование: квадрат почти во всё поле
    assert rasterize_contours([_square(0.1)], raster="bbox").mean() > 0.7
    np.testing.assert_allclose(rasterize_stroke3(contours_to_stroke3([_square(0.5)])), img)
    assert rasterize_stroke3(np.zeros((0, 3))).sum() == 0


# --- датасет -------------------------------------------------------------------------------------
def test_stroke_dataset_mini(mini_root):
    ds = StrokeDataset(mini_root, "train")
    assert len(ds) > 0
    item = ds[0]
    L = item["length"]
    assert item["seq"].shape == (250, 3) and item["mask"].sum() == L <= 250
    assert item["seq"][L - 1, 2] == PEN_END and (item["seq"][L:] == 0).all()
    b = ds.batch([0, 1, 2])
    assert b["seq"].shape[0] == 3 and b["seq"].shape[1] == int(b["length"].max())


# --- модели --------------------------------------------------------------------------------------
def test_mixture_log_prob_matches_torch():
    torch.manual_seed(0)
    mu, ls, rho = torch.randn(4, 1, 2), torch.randn(4, 1, 2) * 0.3, torch.rand(4, 1) * 1.8 - 0.9
    xy = torch.randn(4, 1, 2)
    lp = mixture_log_prob(xy, torch.zeros(4, 1), mu, ls, rho)
    s = ls.exp()
    for i in range(4):
        cov = torch.tensor([[s[i, 0, 0] ** 2, rho[i, 0] * s[i, 0, 0] * s[i, 0, 1]],
                            [rho[i, 0] * s[i, 0, 0] * s[i, 0, 1], s[i, 0, 1] ** 2]])
        ref = torch.distributions.MultivariateNormal(mu[i, 0], cov).log_prob(xy[i, 0])
        assert torch.allclose(lp[i], ref, atol=1e-4)


@pytest.mark.parametrize("cell", ["lstm", "gru", "rnn", "mlp"])
def test_forecaster_rollout_consistent(cell):
    torch.manual_seed(0)
    m = (MLPForecaster(4, 32) if cell == "mlp" else RNNForecaster(cell, 32, 2)).eval()
    seq = torch.randn(3, 12, 3)
    seq[..., 2] = 0
    x = encode_steps(seq, 0.3)
    pred, _ = m(x)
    pen = torch.zeros(3, 12, 5, 3)
    pen[..., 0] = 1
    roll = m.rollout(x, pen, 5)
    assert roll.shape == (3, 12, 5, 2)
    assert torch.allclose(roll[:, :, 0], pred, atol=1e-5)  # первый шаг прогноза = обычный прямой проход
    # второй шаг из начала t = прямой проход по истории + подставленный прогноз
    t = 4
    x2 = torch.cat([x[:1, :t + 1], torch.cat([pred[0, t], pen[0, t, 0]], -1)[None, None]], 1)
    p2, _ = m(x2)
    assert torch.allclose(roll[0, t, 1], p2[0, -1], atol=1e-5)
    assert baseline_rollout(seq, 4, "repeat").shape == (3, 12, 4, 2)
    lin = baseline_rollout(seq[..., :2], 3, "linear")
    d = seq[0, 5, :2] - seq[0, 4, :2]
    assert torch.allclose(lin[0, 5, 2], seq[0, 5, :2] + 3 * d, atol=1e-5)


def _toy_batch():
    conts = [[_square(0.5), _square(0.2)], [_circle(12, 0.6)]]
    seqs = [torch.from_numpy(contours_to_stroke3(c)) for c in conts]
    L = max(len(s) for s in seqs)
    seq = torch.zeros(2, L, 3)
    for i, s in enumerate(seqs):
        seq[i, :len(s)] = s
    lengths = torch.tensor([len(s) for s in seqs])
    return seq, lengths


@pytest.mark.slow
def test_mdn_overfits_one_batch():
    """NLL смеси конечна и падает почти до предела при переобучении одного батча (σ упирается в LOG_SIGMA_MIN)."""
    from fontgen.models.lstm_strokes import LOG_SIGMA_MIN

    torch.manual_seed(1)
    seq, lengths = _toy_batch()
    sc = 1.0
    model = StrokeSketchRNN(hidden=64, layers=2, n_mix=5, char_emb=8)
    cid = torch.tensor([3, 14])
    x_in = encode_steps(torch.cat([start_token(2), seq[:, :-1]], 1), sc)
    mask = torch.arange(seq.shape[1])[None] < lengths[:, None]
    opt = torch.optim.Adam(model.parameters(), lr=3e-3)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, 800)
    losses = []
    for _ in range(800):
        nll, ce = model.loss(model(x_in, cid)[0], seq, mask, sc)
        loss = nll + ce
        assert torch.isfinite(loss)
        opt.zero_grad()
        loss.backward()
        opt.step()
        sched.step()
        losses.append(loss.item())
    # NLL на шаг падает на несколько нат, но ограничена снизу: σ ≥ e^LOG_SIGMA_MIN, |ρ| ≤ 0.95
    floor = 2 * LOG_SIGMA_MIN + np.log(2 * np.pi) + 0.5 * np.log(1 - 0.95 ** 2)
    assert floor - 1e-3 < np.mean(losses[-50:]) < np.mean(losses[:10]) - 5
    assert ce.item() < 0.25  # перо почти запомнено
    out = model.sample(cid, None, sc, tau=0.01, max_len=30)
    assert all(len(o) <= 30 and o[-1, 2] == PEN_END for o in out)
    # гладкий контур (окружность) при τ → 0 воспроизводится
    o = out[1]
    assert len(o) == lengths[1] and np.abs(o[:-1] - seq[1, :len(o) - 1].numpy()).max() < 0.05


@pytest.mark.parametrize("z_dim", [0, 16])
def test_generator_output_shape(z_dim):
    from fontgen.models.cvae import FontCVAE

    torch.manual_seed(0)
    model = StrokeSketchRNN(hidden=32, layers=2, n_mix=3, char_emb=8, z_dim=z_dim)
    cvae = FontCVAE(z_dim) if z_dim else None
    gen = StrokeLSTMGenerator(model, 0.3, cvae, tau=0.7, max_len=20, device="cpu")
    assert gen.uses_style == bool(z_dim)
    refs, rid = torch.rand(2, 5, 1, 64, 64), torch.randint(0, 61, (2, 5))
    out = gen.generate(refs, rid, torch.tensor([[0, 30, 60], [1, 2, 3]]))
    assert out.shape == (2, 3, 1, 64, 64) and out.dtype == torch.float32
    assert 0 <= out.min() and out.max() <= 1
    seqs = gen.generate_strokes(torch.tensor([5, 6]), None if not z_dim else torch.zeros(2, z_dim))
    assert all(len(s) <= 20 and s[-1, 2] == PEN_END for s in seqs)


def test_generator_save_load(tmp_path):
    from fontgen.utils import save_checkpoint

    model = StrokeSketchRNN(hidden=32, layers=2, n_mix=3, char_emb=8)
    cfg = {"hidden": 32, "layers": 2, "n_mix": 3, "char_emb": 8, "z_dim": 0, "delta_scale": 0.3, "max_len": 15}
    save_checkpoint(tmp_path / "m.pt", model, cfg)
    gen = StrokeLSTMGenerator.load(tmp_path / "m.pt", device="cpu")
    assert not gen.uses_style and gen.max_len == 15
    assert gen.generate(torch.rand(1, 1, 1, 64, 64), torch.zeros(1, 1, dtype=torch.long),
                        torch.tensor([[7]])).shape == (1, 1, 1, 64, 64)
