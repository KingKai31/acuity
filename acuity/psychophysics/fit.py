"""Maximum-likelihood fit of the logistic psychometric function."""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
import numpy.typing as npt
from scipy.optimize import minimize
from scipy.special import expit, xlogy

from acuity.core.errors import UsageError

Array = npt.NDArray[np.float64]
_EPS = 1e-12
# (alpha position as a fraction of the u range, beta as a fraction of it, lam fraction of lam_max)
_STARTS = ((0.5, 0.2, 0.3), (0.25, 0.1, 0.3), (0.75, 0.1, 0.3), (0.5, 0.05, 0.1), (0.5, 0.8, 0.5))


@dataclass(frozen=True, slots=True)
class Fit:
    alpha_u: float
    beta_u: float
    lam: float
    nll: float
    deviance: float
    converged: bool


def _nll(theta: Array, u: Array, k: Array, n: Array, gamma: float) -> tuple[float, Array]:
    alpha, log_beta, lam = theta
    beta = math.exp(log_beta)
    z = (u - alpha) / beta
    f = expit(-z)
    span = 1 - gamma - lam
    p = np.minimum(np.maximum(gamma + span * f, _EPS), 1 - _EPS)
    nll = -float(np.sum(k * np.log(p) + (n - k) * np.log1p(-p)))
    dp = -(k / p - (n - k) / (1 - p))
    slope = dp * span * f * (1 - f)
    grad = np.array([np.sum(slope) / beta, np.sum(slope * z), -np.sum(dp * f)])
    return nll, grad


def fit_psychometric(
    u: Sequence[float] | Array,
    correct: Sequence[bool] | npt.NDArray[np.bool_],
    gamma: float,
    lam_max: float = 0.06,
) -> Fit:
    x = np.asarray(u, dtype=np.float64)
    y = np.asarray(correct, dtype=np.float64)
    if x.ndim != 1 or x.shape != y.shape or x.size == 0 or not np.isfinite(x).all():
        raise UsageError("u and correct must be equal-length, non-empty, finite 1-D sequences")
    if gamma < 0 or lam_max < 0 or gamma + lam_max >= 1:
        raise UsageError("need gamma >= 0, lam_max >= 0, gamma + lam_max < 1")
    # Group repeated levels: same likelihood, fewer terms.
    levels, inverse = np.unique(np.round(x, 9), return_inverse=True)
    n = np.bincount(inverse).astype(np.float64)
    k = np.bincount(inverse, weights=y)
    lo = float(levels[0])
    width = float(levels[-1]) - lo or 1.0
    bounds = [
        (lo - width, lo + 2 * width),
        (math.log(width * 1e-2), math.log(width * 10)),
        (0.0, lam_max),
    ]
    results = [
        minimize(
            _nll,
            np.array([lo + a * width, math.log(b * width), c * lam_max]),
            args=(levels, k, n, gamma),
            jac=True,
            method="L-BFGS-B",
            bounds=bounds,
        )
        for a, b, c in _STARTS
    ]
    best = min(results, key=lambda r: float(r.fun))
    rate = k / n
    saturated = -float(np.sum(xlogy(k, rate) + xlogy(n - k, 1 - rate)))
    alpha, log_beta, lam = (float(v) for v in best.x)
    nll = float(best.fun)
    return Fit(
        alpha, math.exp(log_beta), lam, nll, max(0.0, 2 * (nll - saturated)), bool(best.success)
    )


def threshold_u(fit: Fit, p_target: float, gamma: float = 0.0) -> float:
    """u at which P(correct) = p_target."""
    if not gamma < p_target < 1 - fit.lam:
        raise UsageError(f"p_target={p_target} outside ({gamma}, {1 - fit.lam})")
    f = (p_target - gamma) / (1 - gamma - fit.lam)
    return fit.alpha_u - fit.beta_u * math.log(f / (1 - f))
