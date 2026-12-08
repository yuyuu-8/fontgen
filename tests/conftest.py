from pathlib import Path

import pytest

from fontgen.utils import DATA_ROOT

MINI = DATA_ROOT / "mini"
FULL = DATA_ROOT / "processed" / "v1"


@pytest.fixture(scope="session")
def mini_root() -> Path:
    if not (MINI / "glyphs64.npz").exists():
        pytest.skip("нет мини-датасета: python -m fontgen.data.build_dataset")
    return MINI


@pytest.fixture(scope="session")
def full_root() -> Path:
    if not (FULL / "glyphs64.npz").exists():
        pytest.skip("нет полного датасета")
    return FULL
