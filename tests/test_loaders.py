import numpy as np
import torch

from fontgen.data.charsets import N_LATIN
from fontgen.data.loaders import FewShotFontDataset, FontStackDataset, GlyphDataset, augment_font


def test_glyph_dataset(mini_root):
    ds = GlyphDataset(mini_root, split=None)
    x, c, f = ds[0]
    assert x.shape == (1, 64, 64) and x.dtype == torch.float32 and 0 <= x.min() and x.max() <= 1
    ds32 = GlyphDataset(mini_root, split=None, size=32)
    assert ds32[0][0].shape == (1, 32, 32)


def test_font_stack(mini_root):
    for alphabet in ("lat", "cyr"):
        ds = FontStackDataset(mini_root, split=None, alphabet=alphabet)
        if len(ds):
            x, y = ds[0]
            assert x.shape == (8, 64, 64) and 0 <= y < 5


def test_augment_same_for_all_letters():
    rng = np.random.default_rng(0)
    one = torch.zeros(1, 1, 64, 64)
    one[0, 0, 20:44, 30:34] = 1
    x = augment_font(one.repeat(4, 1, 1, 1), rng)
    assert torch.allclose(x[0], x[3])


def test_fewshot_episode(mini_root):
    ds = FewShotFontDataset(mini_root, split="train", fixed=True, epoch_size=200, cross_alphabet_p=1.0)
    cross_seen = 0
    for i in range(200):
        e = ds[i]
        k = int(e["ref_mask"].sum())
        assert 1 <= k <= 5 and e["refs"].shape == (5, 1, 64, 64) and e["targets"].shape == (8, 1, 64, 64)
        r = set(e["ref_ids"][:k].tolist())
        t = set(e["target_ids"][e["target_mask"]].tolist())
        assert not (r & t), "цель совпадает с образцом"
        if all(i < N_LATIN for i in r) and t and all(i >= N_LATIN for i in t):
            cross_seen += 1
    assert cross_seen > 0
    e1, e2 = ds[5], ds[5]
    assert torch.equal(e1["refs"], e2["refs"])


def test_cross_fraction(mini_root):
    """в половине эпизодов образцы — латиница, цели — кириллица."""
    ds = FewShotFontDataset(mini_root, split=None, fixed=True, epoch_size=1000, cross_alphabet_p=0.5)
    cross = 0
    for i in range(1000):
        e = ds[i]
        r = e["ref_ids"][e["ref_mask"]]
        t = e["target_ids"][e["target_mask"]]
        cross += bool((r < N_LATIN).all() and (t >= N_LATIN).all())
    assert 0.42 < cross / 1000 < 0.6
