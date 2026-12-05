"""End-to-end selftest on the dummy family plus plug-in hooks."""

from __future__ import annotations

import tempfile
from pathlib import Path

from acuity.core import registry
from acuity.core.generate import generate_run
from acuity.core.store import verify_run
from acuity.core.types import Knobs
from acuity.verify.mutation import run_mutation

N_SCENES = 20
SETTINGS = (
    Knobs(),
    Knobs(size_px=24, contrast=0.5, blur_sigma=0.8, tilt_deg=15),
    Knobs(size_px=48, contrast=0.35, blur_sigma=1.5, tilt_deg=35),
)
REQUIRED_KINDS = {"claim_other_answer", "claim_perturbed", "cell_flip", "erase_digit"}


def _pipeline_check(root: Path) -> str | None:
    for i, knobs in enumerate(SETTINGS):
        first, second = root / f"a{i}", root / f"b{i}"
        result = generate_run("_dummy", N_SCENES, 1234, first, knobs)
        if result.rejected:
            return f"setting {i}: {result.rejected} dummy tasks rejected"
        verify_run(first)
        report = run_mutation(first)
        if not set(report.kinds) >= REQUIRED_KINDS:
            return f"setting {i}: missing mutant kinds {sorted(REQUIRED_KINDS - set(report.kinds))}"
        if not report.all_killed:
            return f"setting {i}: mutation survivors"
        again = generate_run("_dummy", N_SCENES, 1234, second, knobs)
        if again.manifest_sha256 != result.manifest_sha256:
            return f"setting {i}: MANIFEST_SHA256 not reproducible"
    return None


def run_selftest() -> tuple[list[str], str | None]:
    """Return (messages, failure reason or None)."""
    messages: list[str] = []
    failures: list[str] = []
    try:
        with tempfile.TemporaryDirectory() as tmp:
            problem = _pipeline_check(Path(tmp))
    except Exception as exc:
        problem = f"{type(exc).__name__}: {exc}"
    if problem:
        failures.append(problem)
    found = registry.discover()
    for name, message in found.errors.items():
        failures.append(f"{name} failed to load: {message}")
    for name, hook in sorted(found.hooks.items()):
        try:
            ok, message = hook()
        except Exception as exc:
            ok, message = False, f"{type(exc).__name__}: {exc}"
        messages.append(f"{name}: {message}")
        if not ok:
            failures.append(f"hook {name} failed")
    reason = " ".join("; ".join(failures).split()) if failures else None
    return messages, reason
