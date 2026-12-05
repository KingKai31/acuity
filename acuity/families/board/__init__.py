"""Departure board family."""

import numpy as np

from acuity.core.generate import build_scene
from acuity.core.types import Knobs
from acuity.families.board.family import BoardFamily
from acuity.verify.gates import run_gates

__all__ = ["FAMILY", "BoardFamily", "selftest_hook"]

FAMILY = BoardFamily()


def selftest_hook() -> tuple[bool, str]:
    """Clean scenes pass the gates and every family mutant is killed."""
    tasks = mutants = 0
    for seed in range(3):
        built = build_scene(FAMILY, f"board-0-{seed:06d}", seed, Knobs())
        rng = np.random.default_rng(seed)
        for qa in built.qas:
            tasks += 1
            report = run_gates(FAMILY, built.image, built.geometry, qa, set())
            if not report.passed:
                return False, f"board: clean task rejected: {report.failures}"
            for m in FAMILY.mutants(built.scene, built.image, built.geometry, qa, rng):
                mutants += 1
                image = built.image if m.image is None else m.image
                geometry = m.geometry or built.geometry
                if run_gates(FAMILY, image, geometry, m.qa, set()).passed:
                    return False, f"board: {m.kind} survived"
    return True, f"board: {tasks} tasks passed, {mutants} mutants killed"
