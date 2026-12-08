"""Оракул: генератор, возвращающий настоящие глифы шрифта, должен давать идеальные метрики."""

import numpy as np
import pytest
import torch

from fontgen.data.loaders import load_arrays
from fontgen.metrics import GlyphJudge, evaluate_generation
from fontgen.models.classifiers import CharCNN, TypefaceCNN
from fontgen.utils import save_checkpoint


class Oracle:
    uses_style = True

    def __init__(self, root, shift=0):
        self.images, _, _ = load_arrays(str(root))
        self.shift = shift

    def generate(self, refs, ref_ids, target_ids, ref_mask=None):
        refs = (refs.cpu().numpy()[:, :, 0] * 255).round().astype(np.uint8)
        out = []
        for i in range(len(refs)):
            rid = ref_ids[i].cpu().numpy()
            f = next(f for f in range(len(self.images)) if (self.images[f, rid] == refs[i]).all())
            out.append(self.images[f, target_ids[i].cpu().numpy()].astype(np.float32) / 255)
        return torch.roll(torch.from_numpy(np.stack(out))[:, :, None], self.shift, 0)


@pytest.fixture(scope="module")
def judge(tmp_path_factory):
    d = tmp_path_factory.mktemp("j")
    torch.manual_seed(0)
    for n, m in (("c", CharCNN()), ("l", TypefaceCNN()), ("y", TypefaceCNN())):
        save_checkpoint(d / f"{n}.pt", m, {})
    return GlyphJudge(d / "c.pt", d / "l.pt", d / "y.pt", device="cpu")


def test_oracle_is_perfect(mini_root, judge):
    r = evaluate_generation(Oracle(mini_root), judge, root=mini_root, split="train", n_boot=50, device="cpu")
    v = r.set_index(["scenario", "K", "subset", "metric"]).value
    assert np.allclose(v.xs("l1", level="metric"), 0)
    assert np.allclose(v.xs("ssim", level="metric"), 1)
    assert np.allclose(v.xs("style_acc", level="metric"), 1)
    assert (v.xs("fid", level="metric").abs() < 1e-3).all()
    # один набор шрифтов при любом K
    n = r[r.metric == "l1"].groupby(["scenario", "subset"]).n_fonts.nunique()
    assert (n == 1).all()


def test_shifted_oracle_is_worse(mini_root, judge):
    r = evaluate_generation(Oracle(mini_root, shift=1), judge, root=mini_root, split="train", n_boot=50,
                            device="cpu", scenario_names=("latin",), ks=(5,))
    assert r[r.metric == "l1"].value.iloc[0] > 0.02
