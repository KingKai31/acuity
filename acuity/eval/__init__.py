"""ACUITY eval package."""

from __future__ import annotations

import tempfile
from pathlib import Path


def selftest_hook() -> tuple[bool, str]:
    """Offline check: FakeClient oracle/abstain on a tiny _dummy run, summary math vs stats."""
    try:
        from acuity.core.generate import generate_run
        from acuity.core.io import read_json
        from acuity.eval.client import FakeClient
        from acuity.eval.runner import evaluate_run
        from acuity.stats import wilson_interval

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            run = root / "run"
            generate_run("_dummy", 3, 1, run)
            answers = {}
            for path in run.glob("tasks/*/q*.json"):
                task = read_json(path)
                answers[(task["image_sha256"], task["question"])] = task["answer"]
            oracle = FakeClient("oracle", answers, "selftest-oracle")
            rows = evaluate_run(run, oracle, "live", root / "o", root / "c")
            summary = read_json(root / "o" / "summary.json")["overall"]
            if not rows or summary["accuracy"] != 1.0:
                return False, f"eval: oracle accuracy {summary['accuracy']}"
            if summary["ci95"] != list(wilson_interval(summary["correct"], summary["n"])):
                return False, "eval: Wilson CI mismatch"
            quitter = FakeClient("abstain", answers, "selftest-abstain")
            evaluate_run(run, quitter, "live", root / "a", root / "c")
            share = read_json(root / "a" / "summary.json")["overall"]["shares"]["abstain"]
            if share != 1.0:
                return False, f"eval: abstain share {share}"
        return True, f"eval: oracle 1.0, abstain 1.0 on {len(rows)} tasks"
    except Exception as exc:
        return False, f"eval: {type(exc).__name__}: {exc}"
