from pathlib import Path

import pytest

from acuity.core.io import read_json
from acuity.core.types import Knobs
from acuity.eval import selftest_hook
from acuity.eval.client import FakeClient
from acuity.eval.errors import LegibilityCeilingReached
from acuity.eval.runner import compare, evaluate_run, load_responses
from acuity.eval.staircase_bridge import make_trial_fn, make_trial_task
from acuity.stats import mcnemar_exact, wilson_interval


def _answers(run: Path) -> dict[tuple[str, str], str]:
    out = {}
    for p in run.glob("tasks/*/q*.json"):
        t = read_json(p)
        out[(t["image_sha256"], t["question"])] = t["answer"]
    return out


def test_end_to_end(run_dir: Path, tmp_path: Path) -> None:
    ans = _answers(run_dir)
    rows = evaluate_run(
        run_dir, FakeClient("oracle", ans, "o"), "live", tmp_path / "o", tmp_path / "c"
    )
    s = read_json(tmp_path / "o" / "summary.json")
    assert len(rows) == 18 and s["overall"]["accuracy"] == 1.0
    assert s["overall"]["ci95"] == list(wilson_interval(18, 18))
    assert set(s["by_family_skill"]) == {"_dummy/read_number", "_dummy/digit_sum", "_dummy/is_even"}
    assert s["by_knob"]["_dummy/is_even|size_px"]["32.0"]["n"] == 6
    assert len(load_responses(tmp_path / "o" / "responses.jsonl")) == 18
    # replay uses the cache only
    again = evaluate_run(
        run_dir, FakeClient("abstain", {}, "o"), "replay", tmp_path / "r", tmp_path / "c"
    )
    assert all(r["class"] == "correct" for r in again)
    ab = evaluate_run(
        run_dir, FakeClient("abstain", ans, "a"), "live", tmp_path / "a", tmp_path / "c"
    )
    assert {r["class"] for r in ab} == {"abstain"}
    wr = evaluate_run(
        run_dir, FakeClient("wrong", ans, "w"), "live", tmp_path / "w", tmp_path / "c"
    )
    assert {r["class"] for r in wr} == {"wrong"}
    assert read_json(tmp_path / "w" / "summary.json")["overall"]["confident_wrong_rate"] == 1.0


def test_compare() -> None:
    a = [{"task_id": str(i), "class": "correct"} for i in range(6)]
    b = [{"task_id": str(i), "class": "wrong"} for i in range(6)] + [
        {"task_id": "x", "class": "correct"}
    ]
    r = compare(a, b)
    assert (r["n_common"], r["b"], r["c"]) == (6, 6, 0)
    assert r["p"] == mcnemar_exact(6, 0) == pytest.approx(0.03125)


def test_selftest_hook() -> None:
    ok, msg = selftest_hook()
    assert ok, msg


def test_trial_fn_deterministic(tmp_path: Path) -> None:
    base = Knobs()
    t1 = make_trial_task("_dummy", "size_px", base, 5, 24.0, 3)
    t2 = make_trial_task("_dummy", "size_px", base, 5, 24.0, 3)
    assert t1 == t2 and t1.knobs.size_px == 24.0
    assert make_trial_task("_dummy", "size_px", base, 5, 24.0, 4).image_sha256 != t1.image_sha256
    ans = {(t1.image_sha256, t1.qa.question): t1.qa.answer}
    log = tmp_path / "r.jsonl"
    kw = {"responses_path": log, "cache_root": tmp_path / "c"}
    ok = make_trial_fn("_dummy", "size_px", base, 5, FakeClient("oracle", ans, "m"), "live", **kw)
    assert ok(24.0, 3) is True
    ab = make_trial_fn("_dummy", "size_px", base, 5, FakeClient("abstain", ans, "m2"), "live", **kw)
    assert ab(24.0, 3) is False
    rows = load_responses(log)
    assert [r["class"] for r in rows] == ["correct", "abstain"] and rows[0]["trial"] == 3


def test_ceiling(tmp_path: Path) -> None:
    fn = make_trial_fn(
        "_dummy",
        "contrast",
        Knobs(size_px=6.0, blur_sigma=6.0),
        1,
        FakeClient("oracle", {}, "m"),
        "live",
        responses_path=tmp_path / "r.jsonl",
        cache_root=tmp_path / "c",
    )
    with pytest.raises(LegibilityCeilingReached) as exc:
        fn(0.05, 0)
    assert exc.value.value == 0.05
