"""LCD seven-segment panel family: SET and NOW temperatures plus a clock."""

import numpy as np

from acuity.core.generate import build_scene
from acuity.core.types import Knobs
from acuity.families.lcd7.family import Lcd7Family
from acuity.verify.gates import run_gates

__all__ = ["FAMILY", "Lcd7Family", "selftest_hook"]

FAMILY = Lcd7Family()


def selftest_hook() -> tuple[bool, str]:
    """Clean and mildly degraded scenes pass all gates; every family mutant is killed."""
    settings = (Knobs(), Knobs(size_px=24, contrast=0.5, blur_sigma=0.8, tilt_deg=15))
    tasks = mutants = 0
    for i, knobs in enumerate(settings):
        for index in range(3):
            built = build_scene(FAMILY, f"lcd7-0-{index:06d}", 100 * i + index, knobs)
            rng = np.random.default_rng(index)
            for qa in built.qas:
                report = run_gates(FAMILY, built.image, built.geometry, qa, set())
                if not report.passed:
                    return False, f"lcd7 gate failure: {report.failures}"
                tasks += 1
                for m in FAMILY.mutants(built.scene, built.image, built.geometry, qa, rng):
                    image = built.image if m.image is None else m.image
                    if run_gates(FAMILY, image, built.geometry, m.qa, set()).passed:
                        return False, f"lcd7 mutant survived: {m.kind}"
                    mutants += 1
    return True, f"lcd7 ok: {tasks} tasks, {mutants} mutants killed"
