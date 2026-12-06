from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from acuity.__main__ import main
from acuity.core.errors import UsageError
from acuity.core.generate import BuiltScene
from acuity.core.io import encode_png, sha256_hex
from acuity.core.types import QA, Knobs
from acuity.degrade.pipeline import apply
from acuity.families._dummy import FAMILY, DummyFamily
from acuity.stats import mcnemar_exact, wilson_interval
from acuity.verify.gates import run_gates
from acuity.verify.mutation import perturb, run_mutation


def test_degrade_deterministic_and_identity(built: BuiltScene) -> None:
    knobs = Knobs(contrast=0.5, blur_sigma=1.2, tilt_deg=30)
    a, ga = apply(built.image, built.geometry, knobs, background=(235, 235, 235))
    b, gb = apply(built.image, built.geometry, knobs, background=(235, 235, 235))
    assert np.array_equal(a, b) and ga == gb and a.shape == built.image.shape
    same, geometry = apply(built.image, built.geometry, Knobs(), background=(235, 235, 235))
    assert np.array_equal(same, built.image) and geometry == built.geometry


def test_contrast_formula() -> None:
    image = np.full((2, 2, 3), 20, dtype=np.uint8)
    geometry = FAMILY.render(FAMILY.sample_scene(np.random.default_rng(0), "s", 0), 12)[1]
    out, _ = apply(image, geometry, Knobs(contrast=0.5), background=(220, 220, 220))
    assert (out == 120).all()


@pytest.mark.parametrize("tilt", [15.0, 45.0, 60.0])
def test_tilt_geometry_tracks_pixels(tilt: float) -> None:
    scene = FAMILY.sample_scene(np.random.default_rng(1), "s", 1)
    clean, geometry = FAMILY.render(scene, 48)
    image, moved = apply(clean, geometry, Knobs(tilt_deg=tilt), background=(235, 235, 235))
    ys, xs = np.nonzero(image[..., 0] < 128)
    left = xs < np.mean([p[0] for p in moved.regions["d0_c0"]]) - 10
    ref = np.array(moved.regions["ref_fg"])
    assert abs(xs[left].min() - ref[:, 0].min()) <= 1.5
    assert abs(ys[left].min() - ref[:, 1].min()) <= 1.5
    assert abs(ys[left].max() + 1 - ref[:, 1].max()) <= 1.5


def _gates(built: BuiltScene, qa: QA, image=None, seen=None):  # type: ignore[no-untyped-def]
    pixels = built.image if image is None else image
    return run_gates(FAMILY, pixels, built.geometry, qa, seen or set())


def test_gates(built: BuiltScene) -> None:
    qa = built.qas[0]
    good = _gates(built, qa)
    assert good.passed and good.decoded_answer == qa.answer and good.margin > 0.9

    def codes(report) -> set[str]:  # type: ignore[no-untyped-def]
        return {f[:2] for f in report.failures}

    assert codes(_gates(built, replace(qa, question=" "))) == {"G1"}
    wrong = "100" if qa.answer != "100" else "101"
    assert codes(_gates(built, replace(qa, answer=wrong))) == {"G2"}
    assert _gates(built, replace(qa, answer=wrong, aliases=(qa.answer,))).passed
    assert codes(_gates(built, qa, seen={sha256_hex(encode_png(built.image))})) == {"G4"}
    faint, _ = apply(built.image, built.geometry, Knobs(), background=(235, 235, 235))
    strict = DummyFamily()
    strict.legibility_margin = 1.01
    report = run_gates(strict, faint, built.geometry, qa, set())
    assert codes(report) == {"G3"}
    blank = np.full_like(built.image, 235)
    assert codes(_gates(built, qa, image=blank)) == {"G2", "G3"}


@pytest.mark.parametrize(
    ("answer", "kind", "up", "expected"),
    [
        ("12.5", "number", True, "12.6"),
        ("100", "number", False, "99"),
        ("0", "number", False, "1"),
        ("09:59", "time", True, "10:00"),
        ("0:00", "time", False, "23:59"),
        ("yes", "yesno", True, "no"),
        ("abc", "text", True, None),
    ],
)
def test_perturb(answer: str, kind, up: bool, expected: str | None) -> None:  # type: ignore[no-untyped-def]
    assert perturb(QA("q", "s", "?", answer, kind), up) == expected


def test_mutation_kills_all(run_dir: Path) -> None:
    report = run_mutation(run_dir)
    assert report.n_tasks == 18 and report.all_killed
    assert set(report.kinds) == {
        "cell_flip",
        "claim_other_answer",
        "claim_perturbed",
        "erase_digit",
    }
    assert all(s.kill_rate == 1.0 and not s.survivors for s in report.kinds.values())
    assert (run_dir / "mutation_report.json").is_file()
    assert (run_dir / "mutation_report.md").is_file()
    assert main(["verify", str(run_dir)]) == 0  # reports do not disturb the manifest


def test_mutation_reports_survivors(run_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    from acuity.core.types import Mutant

    monkeypatch.setattr(
        type(FAMILY),
        "mutants",
        lambda self, scene, image, geometry, qa, rng: [Mutant("noop", qa, image, None)],
    )
    report = run_mutation(run_dir)
    assert not report.all_killed
    assert report.kinds["noop"].killed == 0 and len(report.kinds["noop"].survivors) == 18
    assert main(["mutate", str(run_dir)]) == 1


def test_stats() -> None:
    assert wilson_interval(8, 10) == pytest.approx((0.490162, 0.943318), abs=1e-5)
    assert wilson_interval(0, 10) == pytest.approx((0.0, 0.277533), abs=1e-5)
    assert wilson_interval(10, 10)[1] == 1.0
    assert mcnemar_exact(1, 9) == pytest.approx(0.021484375)
    assert mcnemar_exact(9, 1) == mcnemar_exact(1, 9)
    assert mcnemar_exact(5, 5) == 1.0 and mcnemar_exact(0, 0) == 1.0
    for bad in ((wilson_interval, 1, 0), (mcnemar_exact, -1, 0)):
        with pytest.raises(UsageError):
            bad[0](bad[1], bad[2])


def test_cli_exit_codes(tmp_path: Path, capsys: pytest.CaptureFixture[str]) -> None:
    out = str(tmp_path / "o")
    base = ["generate", "--family", "_dummy", "--n", "2", "--seed", "1"]
    assert main([*base, "--out", out, "--grid", "size_px=16,32"]) == 0
    assert main(["verify", out]) == 0
    assert main(["mutate", out]) == 0
    assert main([*base, "--out", out]) == 2
    assert main([*base, "--out", str(tmp_path / "k"), "--knobs", '{"size_px":1}']) == 2
    assert main([*base, "--out", str(tmp_path / "k"), "--knobs", "nope"]) == 2
    assert main(["verify", str(tmp_path / "missing")]) == 2
    assert main(["report", "--results", str(tmp_path / "missing")]) == 2
    for command in ("eval", "staircase"):
        with pytest.raises(SystemExit) as missing_args:
            main([command])
        assert missing_args.value.code == 2
    with pytest.raises(SystemExit) as exit_info:
        main([])
    assert exit_info.value.code == 2
    image = next((tmp_path / "o" / "tasks").glob("*/image.png"))
    image.write_bytes(b"broken")
    assert main(["verify", out]) == 1
    capsys.readouterr()


def test_cli_runtime_error(run_dir: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(self, image, geometry):  # type: ignore[no-untyped-def]
        raise RuntimeError("boom")

    monkeypatch.setattr(type(FAMILY), "decode", boom)
    assert main(["verify", str(run_dir)]) == 3


def test_selftest(capsys: pytest.CaptureFixture[str]) -> None:
    assert main(["selftest"]) == 0
    assert capsys.readouterr().out.splitlines()[-1] == "ACUITY SELFTEST: PASS"
