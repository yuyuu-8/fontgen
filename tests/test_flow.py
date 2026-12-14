"""Диффузионный доводчик (flow matching) и смысловые направления стиля."""

import numpy as np
import pandas as pd
import torch

from fontgen.models.cvae import FontCVAE
from fontgen.models.flow import FlowRefiner, FlowUNet
from fontgen.style_directions import compute_directions, weight_of


def _refiner():
    torch.manual_seed(0)
    return FlowRefiner(FontCVAE(z_dim=16), FlowUNet(z_dim=16, ch=(8, 16, 16, 16), emb=32), steps=3)


def test_flow_loss_and_generate_shapes():
    m = _refiner()
    refs, rid = torch.rand(2, 5, 1, 64, 64), torch.tensor([[0, 7, 14, 17, 18]] * 2)
    tid, tg = torch.tensor([[26, 27, 30], [40, 41, 42]]), torch.rand(2, 3, 1, 64, 64).round()
    loss = m.loss(refs, rid, tid, tg, torch.ones(2, 3, dtype=torch.bool))
    loss.backward()
    assert torch.isfinite(loss) and all(p.grad is None for p in m.vae.parameters())  # VAE заморожен
    a, b = m.generate(refs, rid, tid), m.generate(refs, rid, tid)
    assert a.shape == (2, 3, 1, 64, 64) and float(a.min()) >= 0 and float(a.max()) <= 1
    assert torch.equal(a, b)  # фиксированный шум — воспроизводимая оценка


def test_flow_trajectory_starts_from_noise():
    m = _refiner()
    d, z, c = torch.rand(4, 1, 64, 64), torch.randn(4, 16), torch.arange(4)
    out, traj = m.sample(d, z, c, steps=3, generator=torch.Generator().manual_seed(1), trajectory=True)
    assert len(traj) == 4 and torch.allclose(traj[-1], out)


def test_weight_of_and_directions():
    assert weight_of("ofl/a/A-Bold.ttf") == 700 and weight_of("ofl/a/A-Light.ttf") == 300
    assert weight_of("ofl/a/A[wght].ttf@wght=300") == 300 and weight_of("ofl/a/A-Italic.ttf") is None
    df = pd.DataFrame({"family": ["A", "A", "B", "B", "C", "D", "E"],
                       "file": ["A-Regular.ttf", "A-Bold.ttf", "B-Regular.ttf", "B-Light.ttf", "C.ttf", "D.ttf", "E.ttf"],
                       "category": ["SANS_SERIF", "SANS_SERIF", "SANS_SERIF", "SANS_SERIF", "SERIF", "HANDWRITING",
                                    "MONOSPACE"],
                       "is_extra": [False, True, False, True, False, False, False]})
    mu = np.zeros((7, 2))
    mu[1] = [2, 0]  # жирное A правее обычного на 2
    mu[3] = [-4, 0]  # светлое B левее обычного на 4
    d, info = compute_directions(mu, df)
    assert info["weight_pairs"] == 2 and np.allclose(d["weight"], [3, 0])  # среднее (2 и 4)
