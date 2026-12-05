import json
import subprocess
import sys
from pathlib import Path

import numpy as np
import pytest

from acuity.core import registry
from acuity.core.errors import KnobError, ManifestError, RegistryError, SchemaError, UsageError
from acuity.core.generate import build_scene, generate_run
from acuity.core.io import encode_png, read_json
from acuity.core.manifest import verify_manifest
from acuity.core.rng import scene_seed
from acuity.core.schema import validate_record
from acuity.core.types import KNOB_SPECS, Geometry, Knobs
from acuity.families._dummy import FAMILY

ROOT = Path(__file__).resolve().parents[1]


@pytest.mark.parametrize("name", list(KNOB_SPECS))
def test_knob_ranges(name: str) -> None:
    spec = KNOB_SPECS[name]
    Knobs.from_dict({name: spec.lo})
    Knobs.from_dict({name: spec.hi})
    for bad in (spec.lo - 0.01, spec.hi + 0.01, float("nan"), "1", True):
        with pytest.raises(KnobError):
            Knobs.from_dict({name: bad})


def test_knobs_roundtrip_and_unknown() -> None:
    knobs = Knobs(size_px=20)
    assert Knobs.from_dict(knobs.to_dict()) == knobs
    with pytest.raises(KnobError):
        Knobs.from_dict({"nope": 1})


def test_seeds_and_scene_determinism() -> None:
    assert scene_seed(1, "a", 0) == scene_seed(1, "a", 0)
    assert len({scene_seed(1, "a", 0), scene_seed(1, "a", 1), scene_seed(1, "b", 0)}) == 3
    expected = np.random.SeedSequence([1, 3904355907, 0]).generate_state(1)[0]  # crc32("a")
    assert scene_seed(1, "a", 0) == int(expected)
    a = build_scene(FAMILY, "s", 5, Knobs(blur_sigma=1, tilt_deg=20))
    b = build_scene(FAMILY, "s", 5, Knobs(blur_sigma=1, tilt_deg=20))
    assert a.scene == b.scene and a.qas == b.qas
    assert encode_png(a.image) == encode_png(b.image)


def test_geometry_transformed_composes() -> None:
    geometry = Geometry(10, 10, {"r": ((1.0, 2.0), (3.0, 2.0), (3.0, 4.0))})
    shift = np.array([[1, 0, 5], [0, 1, 1], [0, 0, 1]], dtype=float)
    scale = np.diag([2.0, 2.0, 1.0])
    out = geometry.transformed(shift, 20, 20).transformed(scale, 40, 40)
    assert out.regions["r"][0] == (12.0, 6.0)
    assert (out.width, out.height) == (40, 40)
    assert np.allclose(np.array(out.homography).reshape(3, 3), scale @ shift)


def test_manifest_stable_and_tamper_detected(tmp_path: Path) -> None:
    first = generate_run("_dummy", 4, 3, tmp_path / "a")
    second = generate_run("_dummy", 4, 3, tmp_path / "b")
    other = generate_run("_dummy", 4, 4, tmp_path / "c")
    assert first.manifest_sha256 == second.manifest_sha256 != other.manifest_sha256
    assert verify_manifest(tmp_path / "a") == first.manifest_sha256
    lines = (tmp_path / "a" / "manifest.jsonl").read_text().splitlines()
    paths = [json.loads(line)["path"] for line in lines]
    assert paths == sorted(paths)
    assert "run_log.txt" not in paths
    (tmp_path / "a" / "tasks" / "extra.txt").write_text("x")
    with pytest.raises(ManifestError):
        verify_manifest(tmp_path / "a")


def test_json_format_and_schema(run_dir: Path) -> None:
    path = next((run_dir / "tasks").glob("*/q0.json"))
    record = read_json(path)
    expected = json.dumps(record, sort_keys=True, indent=2, ensure_ascii=False) + "\n"
    assert path.read_bytes() == expected.encode()
    validate_record(record)
    assert record["task_id"] == f"{record['scene_id']}-q0"
    with pytest.raises(SchemaError):
        validate_record({**record, "answer_type": "bogus"})
    with pytest.raises(SchemaError):
        validate_record({k: v for k, v in record.items() if k != "gates"})


def test_grid_and_rejections(tmp_path: Path) -> None:
    generate_run("_dummy", 4, 1, tmp_path / "g", grid={"size_px": [16.0, 32.0]})
    records = [read_json(p) for p in sorted((tmp_path / "g" / "tasks").glob("*/q0.json"))]
    assert [r["knobs"]["size_px"] for r in records] == [16.0, 32.0, 16.0, 32.0]
    hopeless = Knobs(size_px=6, contrast=0.05, blur_sigma=6)
    result = generate_run("_dummy", 2, 1, tmp_path / "r", hopeless)
    rows = (tmp_path / "r" / "rejected.jsonl").read_text().splitlines()
    assert result.rejected == len(rows) > 0
    assert set(json.loads(rows[0])) == {"task_id", "failures", "margin", "knobs"}
    with pytest.raises(UsageError):
        generate_run("_dummy", 1, 1, tmp_path / "r")


def test_decode_in_fresh_process(tmp_path: Path) -> None:
    built = build_scene(FAMILY, "s", 11, Knobs(blur_sigma=0.8, tilt_deg=25))
    (tmp_path / "image.png").write_bytes(encode_png(built.image))
    g = built.geometry
    (tmp_path / "geometry.json").write_text(
        json.dumps({"width": g.width, "height": g.height, "regions": dict(g.regions)})
    )
    code = (
        "import json,sys\n"
        "from pathlib import Path\n"
        "from acuity.core.io import read_png\n"
        "from acuity.core.types import Geometry\n"
        "from acuity.families._dummy import FAMILY\n"
        "d=Path(sys.argv[1]); g=json.loads((d/'geometry.json').read_text())\n"
        "r={k:tuple(map(tuple,v)) for k,v in g['regions'].items()}\n"
        "out=FAMILY.decode(read_png(d/'image.png'),Geometry(g['width'],g['height'],r))\n"
        "print(json.dumps(dict(out.fields)))\n"
    )
    done = subprocess.run(
        [sys.executable, "-c", code, str(tmp_path)],
        cwd=ROOT,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(done.stdout) == dict(built.scene.values)


def test_registry_isolates_broken_family(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    package = tmp_path / "fakefam"
    for name, body in {
        "": "",
        "good": (
            "from acuity.families._dummy import DummyFamily\n"
            "FAMILY = DummyFamily()\nFAMILY.name = 'good'\n"
            "def selftest_hook():\n    return True, 'ok'\n"
        ),
        "broken": "raise RuntimeError('boom')\n",
    }.items():
        (package / name).mkdir(parents=True, exist_ok=True)
        (package / name / "__init__.py").write_text(body)
    monkeypatch.syspath_prepend(str(tmp_path))
    found = registry.discover("fakefam", extra=())
    assert list(found.families) == ["good"]
    assert "boom" in found.errors["fakefam.broken"]
    assert found.hooks["fakefam.good"]() == (True, "ok")
    monkeypatch.setattr(registry, "discover", lambda: found)
    with pytest.raises(RegistryError, match="boom"):
        registry.get("broken")
    with pytest.raises(UsageError):
        registry.get("absent")


def test_dummy_is_registered() -> None:
    assert registry.get("_dummy").name == "_dummy"
