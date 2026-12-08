"""Формы выходов, чекпойнты и переобучение одного батча (указание ТЗ: если потеря не уходит почти в ноль — ошибка)."""

import pytest
import torch
import torch.nn.functional as F

from fontgen.models.autoencoder import DenoisingAE, add_noise
from fontgen.models.classifiers import CharCNN, MLPClassifier, TypefaceCNN
from fontgen.models.cvae import FontCVAE
from fontgen.utils import load_checkpoint, save_checkpoint


def test_classifier_shapes():
    assert MLPClassifier()(torch.rand(4, 1, 32, 32)).shape == (4, 49)
    cnn = CharCNN()
    assert cnn(torch.rand(4, 1, 64, 64)).shape == (4, 49) and cnn.features(torch.rand(2, 1, 64, 64)).shape == (2, 256)
    assert TypefaceCNN()(torch.rand(3, 8, 64, 64)).shape == (3, 5)


def test_dae_and_noise():
    x = torch.rand(4, 1, 64, 64)
    assert DenoisingAE(32)(x).shape == x.shape
    for k in ("gauss", "sp", "erase", "blur"):
        y = add_noise(x, k)
        assert y.shape == x.shape and y.min() >= 0 and y.max() <= 1


@pytest.mark.parametrize("inject", [False, True])
def test_cvae_api(inject):
    m = FontCVAE(inject_char=inject).eval()
    refs, rid = torch.rand(2, 5, 1, 64, 64), torch.randint(0, 61, (2, 5))
    rmask = torch.tensor([[1, 1, 0, 0, 0], [1, 1, 1, 1, 1]], dtype=torch.bool)
    mu, lv = m.encode(refs, rid, rmask)
    assert mu.shape == lv.shape == (2, 128)
    assert m.decode(mu, torch.tensor([3, 40])).shape == (2, 1, 64, 64)
    out = m.complete_alphabet(refs, rid, list(range(26, 61)), rmask)
    assert out.shape == (2, 35, 1, 64, 64) and 0 <= out.min() and out.max() <= 1
    # маска: лишние образцы не влияют на z
    refs2 = refs.clone()
    refs2[0, 2:] = torch.rand(3, 1, 64, 64)
    assert torch.allclose(m.encode(refs2, rid, rmask)[0][0], mu[0], atol=1e-5)


def test_checkpoint_roundtrip(tmp_path):
    m = FontCVAE()
    save_checkpoint(tmp_path / "c.pt", m, {"a": 1}, epoch=3)
    ck = load_checkpoint(tmp_path / "c.pt")
    assert ck["config"] == {"a": 1} and ck["charset_version"] == "v1" and ck["model_class"] == "FontCVAE"
    m2 = FontCVAE()
    m2.load_state_dict(ck["state_dict"])


@pytest.mark.slow
def test_cvae_overfits_one_batch(mini_root):
    """Один фиксированный батч настоящих эпизодов: потеря реконструкции должна упасть в разы."""
    from fontgen.data.loaders import FewShotFontDataset

    torch.manual_seed(0)
    ds = FewShotFontDataset(mini_root, "train", fixed=True, epoch_size=8)
    eps = [ds[i] for i in range(8)]
    b = {k: torch.stack([e[k] for e in eps]) for k in ("refs", "ref_ids", "ref_mask", "targets", "target_ids")}
    m = FontCVAE()
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    m.train()
    losses = []
    for _ in range(300):
        logits, mu, lv = m(b["refs"], b["ref_ids"], b["target_ids"], b["ref_mask"])
        loss = F.binary_cross_entropy_with_logits(logits, b["targets"])
        opt.zero_grad()
        loss.backward()
        opt.step()
        losses.append(loss.item())
    assert losses[-1] < 0.2 * losses[0], (losses[0], losses[-1])


@pytest.mark.slow
def test_charcnn_overfits_one_batch():
    torch.manual_seed(0)
    m = CharCNN(dropout=0.0)
    x, y = torch.rand(32, 1, 64, 64), torch.randint(0, 49, (32,))
    opt = torch.optim.Adam(m.parameters(), lr=1e-3)
    for _ in range(150):
        loss = F.cross_entropy(m(x), y)
        opt.zero_grad()
        loss.backward()
        opt.step()
    assert loss.item() < 0.05
