from pathlib import Path

import pytest

from acuity.core.generate import BuiltScene, build_scene, generate_run
from acuity.core.types import Knobs
from acuity.families._dummy import FAMILY


@pytest.fixture
def built() -> BuiltScene:
    return build_scene(FAMILY, "_dummy-7-000000", 99, Knobs())


@pytest.fixture
def run_dir(tmp_path: Path) -> Path:
    out = tmp_path / "run"
    generate_run("_dummy", 6, 7, out)
    return out
