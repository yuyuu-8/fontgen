"""Карта Кохонена: BMU, ошибки, U-матрица, обучение на простых данных."""

import numpy as np
import pytest

from fontgen.models.som import SOM, font_features


def _blobs(n=300, seed=0):
    rng = np.random.default_rng(seed)
    centers = np.array([[0, 0, 0], [5, 0, 0], [0, 5, 0], [0, 0, 5]], float)
    return np.concatenate([c + rng.normal(scale=0.5, size=(n // 4, 3)) for c in centers])


@pytest.mark.parametrize("topology", ["rect", "hex"])
def test_bmu_matches_brute_force(topology):
    rng = np.random.default_rng(1)
    X = rng.normal(size=(200, 7))
    som = SOM(6, 5, 7, topology=topology, seed=0).init_random(X)
    som.weights += rng.normal(scale=0.1, size=som.weights.shape)
    brute = np.array([np.argmin([np.linalg.norm(x - w) for w in som.weights]) for x in X])
    assert np.array_equal(som.bmu(X), brute)
    rc = som.bmu_rc(X)
    assert np.array_equal(rc[:, 0] * som.cols + rc[:, 1], brute)
    qe = np.mean([np.linalg.norm(x - som.weights[b]) for x, b in zip(X, brute)])
    assert np.isclose(som.quantization_error(X), qe)


def test_neighbors_and_umatrix():
    rect = SOM(4, 4, 2, topology="rect")
    assert rect.neighbors.sum(1).reshape(4, 4)[1, 1] == 8 and rect.neighbors.sum(1)[0] == 3
    hexs = SOM(4, 4, 2, topology="hex")
    assert hexs.neighbors.sum(1).reshape(4, 4)[1, 1] == 6
    rect.weights = rect.coords.copy()  # веса = координаты сетки → соседние расстояния 1 и √2
    u = rect.u_matrix()
    assert u.shape == (4, 4) and np.isclose(u[0, 0], (1 + 1 + np.sqrt(2)) / 3)


def test_pca_init_spans_main_plane():
    X = _blobs()
    som = SOM(5, 5, 3).init_pca(X)
    assert np.allclose(som.weights.mean(0), X.mean(0))
    # углы сетки разнесены, все веса лежат в плоскости двух главных компонент
    _, _, vt = np.linalg.svd(X - X.mean(0))
    resid = (som.weights - X.mean(0)) @ vt[2]
    assert np.abs(resid).max() < 1e-9


def test_schedule():
    som = SOM(3, 3, 2, lr=(0.5, 0.01), sigma=(7, 1))
    assert np.allclose(som.schedule(0.0), (0.5, 7)) and np.allclose(som.schedule(1.0), (0.01, 1))
    lr, s = som.schedule(0.5)
    assert np.isclose(lr, np.sqrt(0.5 * 0.01)) and np.isclose(s, np.sqrt(7))


def test_quantization_error_decreases():
    X = _blobs()
    som = SOM(6, 6, 3, sigma=(3, 0.5), seed=0).init_random(X)
    som.weights = som.weights + 3.0  # заведомо плохое начало
    som.train(X, epochs=10, snapshot_epochs=(0, 5, 10))
    qe = som.history["qe"]
    assert qe[-1] < 0.5 * qe[0] and qe[-1] < 1.0
    assert set(som.snapshots) == {0, 5, 10}
    assert 0.0 <= som.history["te"][-1] <= 1.0
    assert som.hit_map(X).sum() == len(X)


def test_font_features_pixels_mini(mini_root):
    f = font_features("pixels", root=mini_root, n_components=16)
    X = f["X"]
    assert X.shape == (len(f["font_ids"]), min(16, len(f["font_ids"]) - 1))
    assert np.allclose(X.mean(0), 0, atol=1e-6)
    assert not f["meta"]["is_extra"].any()


@pytest.mark.slow
def test_font_features_style():
    from fontgen.utils import CKPT_ROOT

    if not (CKPT_ROOT / "cvae_base" / "best.pt").exists():
        pytest.skip("нет чекпойнта условного VAE")
    f = font_features("style")
    assert f["X"].shape[1] == 128 and len(f["X"]) == len(f["meta"])


@pytest.mark.slow
def test_som_on_fonts_full(full_root):
    f = font_features("pixels", root=full_root)
    som = SOM(8, 8, f["X"].shape[1], sigma=(4, 1)).init_pca(f["X"])
    q0 = som.quantization_error(f["X"])
    som.train(f["X"], epochs=5)
    assert som.history["qe"][-1] < q0
