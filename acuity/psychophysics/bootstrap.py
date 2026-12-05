"""Parametric bootstrap of the threshold, re-simulating the whole staircase."""

from __future__ import annotations

import numpy as np
import numpy.typing as npt

from acuity.core.errors import UsageError
from acuity.psychophysics.fit import Fit, fit_psychometric, threshold_u
from acuity.psychophysics.observer import SimulatedObserver
from acuity.psychophysics.staircase import StaircaseConfig, run_staircase
from acuity.psychophysics.units import from_u

P_TWO_DOWN = 0.5**0.5


def parametric_bootstrap_ci(
    fit: Fit,
    config: StaircaseConfig,
    gamma: float,
    p_target: float = P_TWO_DOWN,
    B: int = 1000,
    *,
    seed: int,
    lam_max: float = 0.06,
) -> tuple[float, float, npt.NDArray[np.float64]]:
    """Return (lo_value, hi_value, per-run threshold values), lo_value <= hi_value."""
    if B < 1:
        raise UsageError("B must be >= 1")
    observer = SimulatedObserver(
        fit.alpha_u,
        fit.beta_u,
        gamma,
        fit.lam,
        np.random.default_rng(seed),
        knob=config.knob,
    )
    thresholds = np.empty(B)
    for b in range(B):
        run = run_staircase(config, observer)
        refit = fit_psychometric(run.u, run.correct, gamma, lam_max)
        thresholds[b] = threshold_u(refit, p_target, gamma)
    ends = [from_u(config.knob, float(q)) for q in np.percentile(thresholds, (2.5, 97.5))]
    estimates = np.array([from_u(config.knob, float(t)) for t in thresholds])
    return min(ends), max(ends), estimates
