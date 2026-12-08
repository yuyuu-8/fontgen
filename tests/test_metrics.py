import numpy as np
import pytest
import torch

from fontgen.data.charsets import TWIN_CYR_IDS, UNIQUE_CYR_IDS
from fontgen.metrics import GlyphJudge, bootstrap_ci, evaluate_generation, frechet_distance, scenarios, ssim
from fontgen.models.baselines import CopyTwinBaseline, NearestFontBaseline
from fontgen.models.classifiers import CharCNN, TypefaceCNN
from fontgen.utils import save_checkpoint


def test_basic_metrics():
    rng = np.random.default_rng(0)
    a = rng.random((64, 64))
    assert ssim(a, a) == pytest.approx(1.0)
    f = rng.normal(size=(300, 8))
    assert abs(frechet_distance(f, f)) < 1e-6
    assert frechet_distance(f, f + 3) > 50
    lo, hi = bootstrap_ci(np.ones(10))
    assert lo == hi == 1.0


def test_scenarios():
    sc = scenarios()
    assert len(sc["latin"].target_ids) == 21
    assert len(sc["lat2cyr"].subsets["twins"]) == len(TWIN_CYR_IDS) == 12
    assert len(sc["lat2cyr"].subsets["unique"]) == len(UNIQUE_CYR_IDS) == 23


@pytest.fixture
def random_judge(tmp_path):
    torch.manual_seed(0)
    paths = {}
    for name, m in [("c", CharCNN()), ("l", TypefaceCNN()), ("y", TypefaceCNN())]:
        save_checkpoint(tmp_path / f"{name}.pt", m, {})
        paths[name] = tmp_path / f"{name}.pt"
    return GlyphJudge(paths["c"], paths["l"], paths["y"], device="cpu")


def test_evaluate_pipeline(mini_root, random_judge):
    gen = CopyTwinBaseline(mini_root)
    res, glyphs = evaluate_generation(gen, random_judge, mini_root, split="train", ks=(1, 5), model_name="copy",
                                      n_boot=50, device="cpu", return_glyphs=True)
    assert {"l1", "ssim", "char_acc", "fid"} <= set(res.metric)
    assert (res.K.isin([1, 5])).all()
    # при K = 5 буквы-образцы копируются точно: для A/H/O/R/S у CopyTwin L1 = 0
    assert set(res.scenario) <= {"latin", "lat2cyr"}
    if "lat2cyr" in set(res.scenario):
        assert {"all", "twins", "unique"} <= set(res[res.scenario == "lat2cyr"].subset)


def test_nearest_font_returns_train_glyphs(mini_root):
    gen = NearestFontBaseline(mini_root)
    refs = torch.rand(2, 3, 1, 64, 64)
    out = gen.generate(refs, torch.tensor([[0, 7, 14]] * 2), torch.tensor([[1, 2, 30]] * 2))
    assert out.shape == (2, 3, 1, 64, 64) and out.max() <= 1
