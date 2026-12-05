"""Simulated observer with a logistic psychometric function."""

from __future__ import annotations

import numpy as np
from scipy.special import expit

from acuity.core.errors import UsageError
from acuity.psychophysics.units import knob_spec, to_u


class SimulatedObserver:
    """Usable as a staircase trial_fn.

    With `knob` set, the call argument is a knob value; without it, it is already in u.
    """

    def __init__(
        self,
        alpha_u: float,
        beta_u: float,
        gamma: float,
        lam: float,
        rng: np.random.Generator,
        *,
        knob: str | None = None,
    ) -> None:
        if beta_u <= 0 or gamma < 0 or lam < 0 or gamma + lam >= 1:
            raise UsageError("need beta_u > 0, gamma >= 0, lam >= 0, gamma + lam < 1")
        if knob is not None:
            knob_spec(knob)
        self.alpha_u, self.beta_u, self.gamma, self.lam = alpha_u, beta_u, gamma, lam
        self.rng = rng
        self.knob = knob

    def p_correct(self, u: float) -> float:
        z = (u - self.alpha_u) / self.beta_u
        return float(self.gamma + (1 - self.gamma - self.lam) * expit(-z))

    def __call__(self, x: float, trial_index: int) -> bool:
        u = x if self.knob is None else to_u(self.knob, x)
        return bool(self.rng.random() < self.p_correct(u))
