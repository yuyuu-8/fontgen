import numpy as np
import pytest

from fontgen.models.hopfield import (
    HammingNetwork,
    HopfieldNetwork,
    erase_half,
    flip_noise,
    glyphs_to_bipolar,
    select_dissimilar,
)

N = 256


def random_patterns(p: int, density: float = 0.5, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.where(rng.random((p, N)) < density, 1.0, -1.0).astype(np.float32)


def test_glyphs_to_bipolar():
    img = np.zeros((2, 64, 64), np.uint8)
    img[0, :32] = 255
    x = glyphs_to_bipolar(img)
    assert x.shape == (2, 256)
    assert set(np.unique(x)) <= {-1.0, 1.0}
    assert (x[0].reshape(16, 16)[:8] == 1).all() and (x[0].reshape(16, 16)[8:] == -1).all()
    assert (x[1] == -1).all()


def test_noise_and_erase():
    rng = np.random.default_rng(0)
    xi = random_patterns(3)
    noisy = flip_noise(xi, 0.2, rng)
    assert ((noisy != xi).sum(1) == round(0.2 * N)).all()
    er = erase_half(xi).reshape(3, 16, 16)
    assert (er[:, 8:] == -1).all() and (er[:, :8] == xi.reshape(3, 16, 16)[:, :8]).all()


@pytest.mark.parametrize("rule", ["hebb", "pinv"])
@pytest.mark.parametrize("density", [0.5, 0.15])
def test_energy_non_increasing(rule, density):
    rng = np.random.default_rng(1)
    xi = random_patterns(20, density, seed=2)
    net = HopfieldNetwork(N, rule).fit(xi)
    starts = np.concatenate([flip_noise(xi, 0.3, rng), np.where(rng.random((20, N)) < 0.5, 1.0, -1.0)])
    out = net.recall(starts, max_sweeps=100, rng=rng)
    assert out["converged"].all()
    assert (np.diff(out["energies"], axis=1) <= 1e-9).all()
    # итоговые состояния — неподвижные точки
    assert all(net.is_fixed_point(s) for s in out["states"])


@pytest.mark.parametrize("rule", ["hebb", "pinv"])
def test_single_pattern_is_fixed_point(rule):
    rng = np.random.default_rng(0)
    xi = random_patterns(1, 0.15, seed=3)
    net = HopfieldNetwork(N, rule).fit(xi)
    assert net.is_fixed_point(xi[0])
    out = net.recall(xi[0], rng=rng)
    assert np.array_equal(out["states"], xi[0]) and out["sweeps"] == 1
    # и восстанавливается из 30% шума
    out = net.recall(flip_noise(xi[0][None], 0.3, rng)[0], rng=rng)
    assert np.array_equal(out["states"], xi[0])


def test_pinv_stores_correlated_patterns_hebb_fails():
    """Смещённые (коррелированные) образы, как буквы: штрих ~15% пикселей, общий фон."""
    xi = random_patterns(8, density=0.15, seed=4)
    hebb = HopfieldNetwork(N, "hebb").fit(xi)
    pinv = HopfieldNetwork(N, "pinv").fit(xi)
    assert all(pinv.is_fixed_point(x) for x in xi)
    assert not all(hebb.is_fixed_point(x) for x in xi)
    rng = np.random.default_rng(5)
    noisy = flip_noise(xi, 0.05, rng)
    ok_p = (pinv.recall(noisy, rng=rng)["states"] == xi).all(1)
    ok_h = (hebb.recall(noisy, rng=rng)["states"] == xi).all(1)
    assert ok_p.all() and ok_h.mean() < 0.5


def test_projection_matrix_properties():
    xi = random_patterns(10, 0.2, seed=6)
    W = HopfieldNetwork(N, "pinv").fit(xi).W
    assert np.allclose(W, W.T, atol=1e-8)
    assert np.allclose(W @ W, W, atol=1e-6)  # проектор
    assert np.allclose(W @ xi.T, xi.T, atol=1e-6)


def test_hebb_capacity_random_patterns():
    """Несмещённые случайные образы при P = 10 << 0.138·N запоминаются правилом Хебба."""
    xi = random_patterns(10, 0.5, seed=7)
    net = HopfieldNetwork(N, "hebb").fit(xi)
    rng = np.random.default_rng(8)
    out = net.recall(flip_noise(xi, 0.1, rng), rng=rng)
    assert ((out["states"] != xi).mean(1) <= 0.02).all()


def test_hamming_network():
    xi = random_patterns(30, 0.15, seed=9)
    rng = np.random.default_rng(10)
    out = HammingNetwork(N).fit(xi).recall(flip_noise(xi, 0.1, rng))
    assert (out["winner"] == np.arange(30)).all()


def test_select_dissimilar():
    xi = random_patterns(12, 0.3, seed=11)
    xi[1] = xi[0]  # дубликат не должен попасть в набор вместе с оригиналом
    sel = select_dissimilar(xi, 5)
    assert len(set(sel)) == 5 and not {0, 1} <= set(sel)


@pytest.mark.slow
def test_letters_pinv_vs_hebb(mini_root):
    from fontgen.data.charsets import ids
    from fontgen.data.loaders import load_arrays

    images, mask, df = load_arrays(str(mini_root))
    f = int(np.flatnonzero(mask[:, ids("AHOЖЯФ")].all(1))[0])
    xi = glyphs_to_bipolar(images[f, ids("AHOЖЯФ")])
    rng = np.random.default_rng(0)
    noisy = flip_noise(xi, 0.1, rng)
    pinv = HopfieldNetwork(N, "pinv").fit(xi).recall(noisy, rng=rng)["states"]
    hebb = HopfieldNetwork(N, "hebb").fit(xi).recall(noisy, rng=rng)["states"]
    assert ((pinv != xi).mean(1) <= 0.02).all()
    assert ((hebb != xi).mean(1) > 0.02).any()
