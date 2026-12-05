"""Transformed up-down staircase (Levitt 1971)."""

from __future__ import annotations

import math
from collections.abc import Callable
from dataclasses import dataclass

from acuity.core.errors import UsageError
from acuity.psychophysics.units import from_u, to_u, u_bounds

BOUND_HIT_RUN = 3


@dataclass(frozen=True, slots=True, kw_only=True)
class StaircaseConfig:
    knob: str
    start_value: float
    initial_step_u: float
    min_step_u: float
    n_down: int = 2
    n_up: int = 1
    step_halving_after_reversals: tuple[int, ...] = (2, 4)
    min_trials: int = 60  # reversal target cannot stop a run earlier
    max_trials: int = 80
    target_reversals: int = 12
    discard_reversals: int = 4

    def __post_init__(self) -> None:
        u_bounds(self.knob)
        if not math.isfinite(self.start_value):
            raise UsageError("start_value must be finite")
        if not 0 < self.min_step_u <= self.initial_step_u:
            raise UsageError("need 0 < min_step_u <= initial_step_u")
        if min(self.n_down, self.n_up, self.max_trials, self.target_reversals) < 1:
            raise UsageError("n_down, n_up, max_trials, target_reversals must be >= 1")
        if self.discard_reversals < 0:
            raise UsageError("discard_reversals must be >= 0")
        if not 0 <= self.min_trials <= self.max_trials:
            raise UsageError("need 0 <= min_trials <= max_trials")


@dataclass(frozen=True, slots=True)
class StaircaseResult:
    values: tuple[float, ...]
    u: tuple[float, ...]
    correct: tuple[bool, ...]
    reversal_indices: tuple[int, ...]  # trial indices
    estimate_value: float  # nan if no reversal remains after discarding
    floor_hit: bool
    ceiling_hit: bool
    stopped_reason: str  # "target_reversals" | "max_trials"


def run_staircase(
    config: StaircaseConfig, trial_fn: Callable[[float, int], bool]
) -> StaircaseResult:
    """Run the staircase; trial_fn(knob_value, trial_index) returns correctness."""
    easiest, hardest = u_bounds(config.knob)
    level = to_u(config.knob, config.start_value)
    step = config.initial_step_u
    values: list[float] = []
    levels: list[float] = []
    correct: list[bool] = []
    reversals: list[int] = []
    n_right = n_wrong = direction = floor_run = ceiling_run = 0
    floor_hit = ceiling_hit = False
    reason = "max_trials"
    for i in range(config.max_trials):
        value = from_u(config.knob, level)
        ok = bool(trial_fn(value, i))
        values.append(value)
        levels.append(level)
        correct.append(ok)
        floor_run = floor_run + 1 if not ok and level <= easiest else 0
        ceiling_run = ceiling_run + 1 if ok and level >= hardest else 0
        floor_hit = floor_hit or floor_run >= BOUND_HIT_RUN
        ceiling_hit = ceiling_hit or ceiling_run >= BOUND_HIT_RUN
        n_right, n_wrong = (n_right + 1, 0) if ok else (0, n_wrong + 1)
        move = 1 if n_right >= config.n_down else -1 if n_wrong >= config.n_up else 0
        if move:
            n_right = n_wrong = 0
            if direction and move != direction:
                reversals.append(i)
                if len(reversals) in config.step_halving_after_reversals:
                    step = max(step / 2, config.min_step_u)
            direction = move
        if len(reversals) >= config.target_reversals and i + 1 >= config.min_trials:
            reason = "target_reversals"
            break
        level = min(max(level + move * step, easiest), hardest)
    kept = [levels[i] for i in reversals[config.discard_reversals :]]
    estimate = from_u(config.knob, sum(kept) / len(kept)) if kept else math.nan
    return StaircaseResult(
        tuple(values),
        tuple(levels),
        tuple(correct),
        tuple(reversals),
        estimate,
        floor_hit,
        ceiling_hit,
        reason,
    )
