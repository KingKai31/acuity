import json
import subprocess
import sys
from pathlib import Path

import numpy as np

from acuity.core.generate import build_scene, generate_run
from acuity.core.io import encode_png
from acuity.core.rng import make_scene_id, scene_seed
from acuity.core.types import Knobs
from acuity.families.base import Family
from acuity.families.lcd7 import FAMILY, selftest_hook
from acuity.families.lcd7.render import FIELDS
from acuity.verify.gates import run_gates
from acuity.verify.mutation import run_mutation

ROOT = Path(__file__).resolve().parents[2]


def _built(index: int, knobs: Knobs | None = None):
    scene_id = make_scene_id("lcd7", 5, index)
    return build_scene(FAMILY, scene_id, scene_seed(5, "lcd7", index), knobs or Knobs())


def test_protocol_and_selftest() -> None:
    assert isinstance(FAMILY, Family)
    ok, message = selftest_hook()
    assert ok, message


def test_determinism() -> None:
    knobs = Knobs(size_px=20, contrast=0.6, blur_sigma=0.5, tilt_deg=20)
    for index in range(10):
        assert encode_png(_built(index, knobs).image) == encode_png(_built(index, knobs).image)


def test_clean_decode_200() -> None:
    for index in range(200):
        built = _built(index)
        decoded = FAMILY.decode(built.image, built.geometry)
        assert dict(decoded.fields) == dict(built.scene.values), index
        for qa in built.qas:
            report = run_gates(FAMILY, built.image, built.geometry, qa, set())
            assert report.passed, (index, report.failures)


_CHILD = """
import json, sys
from pathlib import Path
from acuity.core.io import read_png
from acuity.core.types import Geometry
from acuity.families.lcd7 import FAMILY
out = []
for folder in sorted(Path(sys.argv[1]).iterdir()):
    g = json.loads((folder / "geometry.json").read_text(encoding="utf-8"))
    regions = {k: tuple(tuple(p) for p in v) for k, v in g["regions"].items()}
    geometry = Geometry(g["width"], g["height"], regions, tuple(g["homography"]))
    out.append(dict(FAMILY.decode(read_png(folder / "image.png"), geometry).fields))
print(json.dumps(out))
"""


def test_decode_independent_in_subprocess(tmp_path: Path) -> None:
    expected = []
    for index in range(8):
        built = _built(index, Knobs(size_px=28, tilt_deg=25 if index % 2 else 0))
        folder = tmp_path / f"{index:02d}"
        folder.mkdir()
        (folder / "image.png").write_bytes(encode_png(built.image))
        g = built.geometry
        data = {
            "width": g.width,
            "height": g.height,
            "regions": dict(g.regions),
            "homography": g.homography,
        }
        (folder / "geometry.json").write_text(json.dumps(data), encoding="utf-8")
        expected.append(dict(built.scene.values))
    result = subprocess.run(
        [sys.executable, "-c", _CHILD, str(tmp_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(result.stdout) == expected


def test_blur_rejected() -> None:
    for index in range(20):
        built = _built(index, Knobs(size_px=16, blur_sigma=5.0))
        for qa in built.qas:
            report = run_gates(FAMILY, built.image, built.geometry, qa, set())
            assert not report.passed
            assert any(f.startswith("G3") for f in report.failures)


def test_mutation_kill_100_scenes(tmp_path: Path) -> None:
    grid = {"size_px": [16.0, 32.0], "tilt_deg": [0.0, 30.0], "blur_sigma": [0.0, 0.6]}
    for name, n, points in (("default", 100, None), ("grid", 24, grid)):
        out = tmp_path / name
        generate_run("lcd7", n, 11, out, grid=points)
        report = run_mutation(out)
        assert set(report.kinds) == {
            "claim_other_answer",
            "claim_perturbed",
            "segment_flip",
            "erase_digit",
            "swap_fields",
            "compare_flip",
        }
        assert report.all_killed, {k: s.survivors for k, s in report.kinds.items()}


def test_value_distribution() -> None:
    temps: list[float] = []
    for index in range(2000):
        scene = FAMILY.sample_scene(np.random.default_rng(index), "x", index)
        assert scene.values["set"] != scene.values["now"]
        for key in FIELDS[:2]:
            value = float(scene.values[key])
            assert 5.0 <= value <= 35.0
            assert scene.values[key] == f"{value:.1f}"
            temps.append(value)
        hours, minutes = scene.values["time"].split(":")
        assert len(hours) == len(minutes) == 2 and int(hours) < 24 and int(minutes) < 60
    assert abs(float(np.mean(temps)) - 20.0) < 0.5
    assert min(temps) < 5.5 and max(temps) > 34.5


def test_time_alias() -> None:
    for index in range(100):
        built = _built(index)
        time, qa = built.scene.values["time"], built.qas[2]
        assert qa.aliases == ((time[1:],) if time[0] == "0" else ())
