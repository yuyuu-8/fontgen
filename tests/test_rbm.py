import itertools

import numpy as np
import pytest
import torch

from fontgen.models.rbm import RBM, RBMGenerator, glyphs_to_binary


def toy_data(n: int = 400, side: int = 8, seed: int = 0) -> torch.Tensor:
    """4 прототипа 8×8 (полосы и рамки) + 2% шума."""
    g = torch.Generator().manual_seed(seed)
    protos = torch.zeros(4, side, side)
    protos[0, :, 2:4] = 1
    protos[1, 5:7, :] = 1
    protos[2, 0, :] = protos[2, -1, :] = protos[2, :, 0] = protos[2, :, -1] = 1
    protos[3] = torch.eye(side)
    x = protos[torch.randint(0, 4, (n,), generator=g)].reshape(n, -1)
    flip = (torch.rand(x.shape, generator=g) < 0.02).float()
    return (x + flip) % 2


def test_glyphs_to_binary():
    img = np.zeros((3, 64, 64), np.uint8)
    img[0, :, :32] = 255
    x = glyphs_to_binary(img)
    assert x.shape == (3, 784)
    assert set(torch.unique(x).tolist()) <= {0.0, 1.0}
    assert x[0].reshape(28, 28)[:, :14].all() and not x[0].reshape(28, 28)[:, 14:].any()


@pytest.mark.parametrize("k,persistent", [(1, False), (10, False), (1, True)])
def test_recon_error_decreases(k, persistent):
    data = toy_data()
    rbm = RBM(64, 32, seed=0)
    hist = rbm.fit(data, epochs=30, lr=0.05 if not persistent else 0.02, batch_size=32, k=k,
                   persistent=persistent, momentum_final=0.5 if persistent else 0.9, seed=0)
    errs = [h["recon_error"] for h in hist]
    assert errs[-1] < 0.6 * errs[0]
    assert errs[-1] < 0.05


def test_free_energy_matches_brute_force():
    """p(v) ∝ Σ_h exp(−E(v,h)) = exp(−F(v)) — проверка перебором на крошечной RBM."""
    torch.manual_seed(0)
    rbm = RBM(3, 2, init_std=0.5)
    rbm.a.normal_(), rbm.b.normal_()
    vs = torch.tensor(list(itertools.product([0.0, 1.0], repeat=3)))
    hs = torch.tensor(list(itertools.product([0.0, 1.0], repeat=2)))
    for v in vs:
        e = torch.stack([rbm.energy(v, h) for h in hs])
        assert torch.allclose(-torch.logsumexp(-e, 0), rbm.free_energy(v), atol=1e-5)
    # p(h_j=1|v) совпадает с маргиналом
    v = vs[5]
    e = torch.stack([rbm.energy(v, h) for h in hs])
    p = torch.softmax(-e, 0)
    ph = (p[:, None] * hs).sum(0)
    assert torch.allclose(ph, rbm.p_h(v), atol=1e-5)


def test_sampling_reproduces_toy_prototypes():
    data = toy_data(600)
    rbm = RBM(64, 32, seed=0)
    rbm.fit(data, epochs=40, lr=0.02, batch_size=32, k=1, persistent=True, momentum_final=0.5, seed=0)
    s = (rbm.sample(64, 300, torch.Generator().manual_seed(0)) > 0.5).float()
    d = torch.cdist(s, data[:200], p=1).min(1).values  # до ближайшего обучающего примера
    assert (d <= 6).float().mean() > 0.8


def test_generator_output_shape_and_load(tmp_path):
    gen = RBMGenerator(n_hidden=16, gibbs_steps=5, seed=0)
    assert gen.uses_style is False
    refs = torch.rand(2, 3, 1, 64, 64)
    ref_ids = torch.tensor([[0, 1, 2], [0, 1, 2]])
    tgt = torch.tensor([[5, 30, 5, 60], [7, 7, 7, 0]])
    out = gen.generate(refs, ref_ids, tgt)
    assert out.shape == (2, 4, 1, 64, 64)
    assert out.min() >= 0 and out.max() <= 1
    path = tmp_path / "rbm.pt"
    gen.rbms[5].W.fill_(0.1)
    gen.save(path, {"note": "test"})
    gen2 = RBMGenerator.load(path)
    assert gen2.n_hidden == 16 and gen2.gibbs_steps == 5
    assert torch.equal(gen2.rbms[5].W, gen.rbms[5].W)
    g = torch.Generator().manual_seed(1)
    a = gen.sample_chars(torch.tensor([5, 6]), g=g)
    g = torch.Generator().manual_seed(1)
    b = gen2.sample_chars(torch.tensor([5, 6]), g=g)
    assert torch.allclose(a, b)


@pytest.mark.slow
def test_generator_fit_on_mini(mini_root):
    from fontgen.data.charsets import ids
    from fontgen.data.loaders import load_arrays

    images, mask, df = load_arrays(str(mini_root))
    tr = df[df.split == "train"].font_id.to_numpy()
    gen = RBMGenerator(n_hidden=64, gibbs_steps=50)
    hist = gen.fit(images, mask, tr, {"epochs": 15, "lr": 0.05, "batch_size": 16, "k": 1}, char_ids=ids("OЖ"))
    for h in hist.values():
        assert h[-1]["recon_error"] < h[0]["recon_error"]
    assert gen.trained[ids("OЖ")].all() and gen.trained.sum() == 2
    out = gen.generate(torch.zeros(1, 1, 1, 64, 64), torch.zeros(1, 1, dtype=torch.long),
                       torch.tensor([ids("OЖO")]))
    assert out.shape == (1, 3, 1, 64, 64)
