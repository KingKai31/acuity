import json
import re
import subprocess
import sys
from collections import Counter
from pathlib import Path

import pytest

from acuity.core.generate import BuiltScene, build_scene, generate_run
from acuity.core.io import encode_png
from acuity.core.types import Knobs
from acuity.families.board import FAMILY, selftest_hook
from acuity.families.board.decode import field_keys
from acuity.families.board.family import DESTINATIONS
from acuity.verify.gates import run_gates
from acuity.verify.mutation import run_mutation

ROOT = Path(__file__).resolve().parents[2]


def build(seed: int, knobs: Knobs | None = None) -> BuiltScene:
    return build_scene(FAMILY, f"board-1-{seed:06d}", seed, knobs or Knobs())


def test_determinism() -> None:
    knobs = Knobs(size_px=18, contrast=0.6, blur_sigma=1.0, tilt_deg=20)
    for seed in range(5):
        first, second = build(seed, knobs), build(seed, knobs)
        assert encode_png(first.image) == encode_png(second.image)
        assert first.qas == second.qas


def test_destination_list() -> None:
    assert len(set(DESTINATIONS)) == len(DESTINATIONS) == 40
    assert all(re.fullmatch(r"[A-Z][A-Z ]{0,11}", name) for name in DESTINATIONS)


def test_scene_invariants() -> None:
    for seed in range(300):
        built = build(seed, Knobs(size_px=6))
        values = built.scene.values
        names = [values[f"r{r}/dest"] for r in range(6)]
        assert sorted(Counter(names).values()) == [1, 1, 1, 1, 2]
        assert set(names) <= set(DESTINATIONS)
        times = [values[f"r{r}/time"] for r in range(6)]
        assert times == sorted(set(times))
        minutes = [int(t[:2]) * 60 + int(t[3:]) for t in times]
        assert minutes[-1] - minutes[0] < 180
        assert all(1 <= int(values[f"r{r}/plat"]) <= 12 for r in range(6))
        assert [qa.skill for qa in built.qas] == list(FAMILY.skills)
        assert all(set(qa.uses) <= set(values) for qa in built.qas)


def test_clean_decode_200_scenes() -> None:
    for seed in range(200):
        built = build(seed)
        decoded = FAMILY.decode(built.image, built.geometry)
        assert all(decoded.fields[k] == built.scene.values[k] for k, _ in field_keys()), seed
        for qa in built.qas:
            report = run_gates(FAMILY, built.image, built.geometry, qa, set())
            assert report.passed, (seed, report.failures)


def test_decode_independent_of_scene(tmp_path: Path) -> None:
    built = build(11, Knobs(size_px=24, contrast=0.7, blur_sigma=0.8, tilt_deg=20))
    (tmp_path / "image.png").write_bytes(encode_png(built.image))
    g = built.geometry
    layout = {"w": g.width, "h": g.height, "regions": dict(g.regions), "H": g.homography}
    (tmp_path / "geometry.json").write_text(json.dumps(layout))
    script = """
import json, sys
from pathlib import Path
from acuity.core.io import read_png
from acuity.core.types import Geometry
from acuity.families.board import FAMILY

d = Path(sys.argv[1])
g = json.loads((d / "geometry.json").read_text())
regions = {k: tuple(map(tuple, v)) for k, v in g["regions"].items()}
geometry = Geometry(g["w"], g["h"], regions, tuple(g["H"]))
sys.stdout.write(json.dumps(dict(FAMILY.decode(read_png(d / "image.png"), geometry).fields)))
"""
    output = subprocess.run(
        [sys.executable, "-c", script, str(tmp_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    ).stdout
    fields = json.loads(output)
    assert all(fields[k] == built.scene.values[k] for k, _ in field_keys())


@pytest.mark.parametrize("size", [10, 32])
def test_unreadable_blur_rejected(size: int) -> None:
    for seed in range(5):
        built = build(seed, Knobs(size_px=size, contrast=0.1 if size > 10 else 1, blur_sigma=6))
        for qa in built.qas:
            assert not run_gates(FAMILY, built.image, built.geometry, qa, set()).passed


def test_mutation_kill_100_scenes(tmp_path: Path) -> None:
    result = generate_run("board", 100, 5, tmp_path / "run")
    assert (result.published, result.rejected) == (300, 0)
    report = run_mutation(tmp_path / "run")
    assert set(report.kinds) >= {"char_swap", "erase_cell", "row_shift", "dup_wrong"}
    assert report.all_killed, {k: s.survivors for k, s in report.kinds.items() if s.survivors}
    for kind, stats in report.kinds.items():
        sys.stdout.write(f"{kind} {stats.killed}/{stats.total}\n")


def test_selftest_hook() -> None:
    ok, message = selftest_hook()
    assert ok, message


@pytest.mark.parametrize("size", [6, 10, 32])
def test_tilt_keeps_cells_on_canvas(size: int) -> None:
    for tilt in range(0, 61, 5):
        g = build(3, Knobs(size_px=size, tilt_deg=tilt)).geometry
        points = [p for polygon in g.regions.values() for p in polygon]
        assert all(0 <= x <= g.width and 0 <= y <= g.height for x, y in points), tilt
