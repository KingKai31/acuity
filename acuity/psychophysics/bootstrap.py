"""Parametric BCa bootstrap of the threshold, re-simulating the whole staircase.

Bias correction z0 comes from the bootstrap distribution; acceleration from a
leave-one-trial-out jackknife of the observed data (Efron 1987).
"""

from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import numpy.typing as npt
from scipy.special import ndtr, ndtri

from acuity.core.errors import UsageError
from acuity.psychophysics.fit import Fit, fit_psychometric, threshold_u
from acuity.psychophysics.observer import SimulatedObserver
from acuity.psychophysics.staircase import StaircaseConfig, run_staircase
from acuity.psychophysics.units import from_u

P_TWO_DOWN = 0.5**0.5


def _acceleration(
    u: npt.NDArray[np.float64],
    correct: npt.NDArray[np.bool_],
    gamma: float,
    p_target: float,
    lam_max: float,
) -> float:
    # Trials with equal (u, correct) give the same leave-one-out fit: refit each pair once.
    pairs = np.column_stack([np.round(u, 9), correct])
    _, first, counts = np.unique(pairs, axis=0, return_index=True, return_counts=True)
    left_out = np.array(
        [
            threshold_u(
                fit_psychometric(np.delete(u, i), np.delete(correct, i), gamma, lam_max),
                p_target,
                gamma,
            )
            for i in first
        ]
    )
    d = np.average(left_out, weights=counts) - left_out
    spread = float(np.sum(counts * d**2))
    return float(np.sum(counts * d**3)) / (6 * spread**1.5) if spread > 0 else 0.0


def bca_levels(z0: float, a: float) -> npt.NDArray[np.float64]:
    """Adjusted quantile levels for a central 95% interval."""
    z = z0 + ndtri(np.array([0.025, 0.975]))
    return np.asarray(ndtr(z0 + z / (1 - a * z)), dtype=np.float64)


def parametric_bootstrap_ci(
    fit: Fit,
    config: StaircaseConfig,
    gamma: float,
    p_target: float = P_TWO_DOWN,
    B: int = 1000,
    *,
    seed: int,
    u: Sequence[float],
    correct: Sequence[bool],
    lam_max: float = 0.06,
) -> tuple[float, float, npt.NDArray[np.float64]]:
    """Return (lo_value, hi_value, per-run threshold values), lo_value <= hi_value.

    u and correct are the observed trials that produced `fit`.
    """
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
    theta = threshold_u(fit, p_target, gamma)
    below = np.mean(thresholds < theta) + 0.5 * np.mean(thresholds == theta)
    z0 = float(ndtri(np.clip(below, 0.5 / B, 1 - 0.5 / B)))
    accel = _acceleration(
        np.asarray(u, dtype=np.float64), np.asarray(correct, dtype=bool), gamma, p_target, lam_max
    )
    quantiles = np.quantile(thresholds, bca_levels(z0, accel))
    ends = [from_u(config.knob, float(q)) for q in quantiles]
    estimates = np.array([from_u(config.knob, float(t)) for t in thresholds])
    return min(ends), max(ends), estimates
