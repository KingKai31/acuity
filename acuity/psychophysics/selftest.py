"""Simulated recovery study on the blur_sigma scale."""

from __future__ import annotations

import os
from concurrent.futures import ProcessPoolExecutor

import numpy as np

from acuity.psychophysics.bootstrap import P_TWO_DOWN, parametric_bootstrap_ci
from acuity.psychophysics.fit import Fit, fit_psychometric, threshold_u
from acuity.psychophysics.observer import SimulatedObserver
from acuity.psychophysics.staircase import StaircaseConfig, run_staircase
from acuity.psychophysics.units import from_u, to_u

KNOB = "blur_sigma"
N_RUNS = 40
N_BOOT = 200
BETA_U = 0.4
LAM = 0.02
SEED = 20261205
CONFIG = StaircaseConfig(
    knob=KNOB, start_value=0.5, initial_step_u=1.6, min_step_u=0.2, min_trials=80
)


def _one_run(index: int) -> tuple[bool, float, float]:
    """(true threshold inside CI, fit error in u, staircase error in u)."""
    rng = np.random.default_rng([SEED, index])
    alpha = float(rng.uniform(2.0, 4.0))
    truth = threshold_u(Fit(alpha, BETA_U, LAM, 0.0, 0.0, True), P_TWO_DOWN)
    run = run_staircase(CONFIG, SimulatedObserver(alpha, BETA_U, 0.0, LAM, rng, knob=KNOB))
    fit = fit_psychometric(run.u, run.correct, 0.0)
    lo, hi, _ = parametric_bootstrap_ci(
        fit, CONFIG, 0.0, B=N_BOOT, seed=int(rng.integers(2**32)), u=run.u, correct=run.correct
    )
    return (
        lo <= from_u(KNOB, truth) <= hi,
        threshold_u(fit, P_TWO_DOWN) - truth,
        to_u(KNOB, run.estimate_value) - truth,
    )


def selftest_hook() -> tuple[bool, str]:
    workers = min(4, os.cpu_count() or 1)
    with ProcessPoolExecutor(max_workers=workers) as pool:
        results = list(pool.map(_one_run, range(N_RUNS)))
    coverage = sum(r[0] for r in results) / N_RUNS
    fit_bias = float(np.mean([r[1] for r in results]))
    stair_bias = float(np.mean([r[2] for r in results]))
    limit = 0.25 * BETA_U
    # Both estimators must be unbiased; a nan staircase estimate fails the comparison.
    ok = coverage >= 0.85 and abs(fit_bias) < limit and abs(stair_bias) < limit
    return ok, (
        f"coverage={coverage:.3f} (>=0.85), bias_u fit={fit_bias:+.3f} "
        f"staircase={stair_bias:+.3f} (|.|<{limit:.3f}), runs={N_RUNS}, B={N_BOOT}"
    )
