import math
from dataclasses import replace

import numpy as np
import pytest

from acuity.core.errors import UsageError
from acuity.core.types import KNOB_NAMES, KNOB_SPECS
from acuity.psychophysics import (
    Fit,
    SimulatedObserver,
    StaircaseConfig,
    fit_psychometric,
    from_u,
    parametric_bootstrap_ci,
    run_staircase,
    selftest_hook,
    summarize_block,
    threshold_u,
    to_u,
    u_bounds,
    within_target,
)
from acuity.psychophysics.bootstrap import bca_levels

CONFIG = StaircaseConfig(knob="blur_sigma", start_value=2.0, initial_step_u=0.8, min_step_u=0.2)


@pytest.mark.parametrize("knob", KNOB_NAMES)
def test_unit_round_trip_direction_and_clamp(knob: str) -> None:
    spec = KNOB_SPECS[knob]
    for x in np.linspace(spec.lo, spec.hi, 7):
        assert from_u(knob, to_u(knob, float(x))) == pytest.approx(x)
    easy, hard = u_bounds(knob)
    assert from_u(knob, hard + 5) == pytest.approx(spec.hi if spec.harder_is_higher else spec.lo)
    assert from_u(knob, easy - 5) == pytest.approx(spec.lo if spec.harder_is_higher else spec.hi)
    assert to_u(knob, spec.hi + 100) == to_u(knob, spec.hi)


def test_staircase_rule_reversals_and_halving() -> None:
    script = [True, True, True, True, False, True, True, False, True, True]
    result = run_staircase(CONFIG, lambda value, i: script[i] if i < len(script) else False)
    # up after trials 1 and 3; down at 4; up at 6; down at 7; up at 9; then down.
    expected = [2.0, 2.0, 2.8, 2.8, 3.6, 2.8, 2.8, 3.2, 2.8, 2.8, 3.0]
    assert result.u[:11] == pytest.approx(expected)
    assert result.reversal_indices == (4, 6, 7, 9, 10)
    assert result.estimate_value == pytest.approx(3.0)  # only the 5th reversal survives


def test_target_reversals_stop() -> None:
    result = run_staircase(CONFIG, lambda value, i: i % 3 != 2)
    assert result.stopped_reason == "target_reversals"
    assert len(result.reversal_indices) >= CONFIG.target_reversals
    assert len(result.u) == CONFIG.min_trials == 60


def test_reversal_target_stops_without_floor() -> None:
    config = replace(CONFIG, min_trials=0)
    result = run_staircase(config, lambda value, i: i % 3 != 2)
    assert len(result.reversal_indices) == config.target_reversals
    assert len(result.u) < 60


def test_bca_levels() -> None:
    assert bca_levels(0.0, 0.0) == pytest.approx([0.025, 0.975])
    assert (bca_levels(0.3, 0.0) > [0.025, 0.975]).all()


@pytest.mark.parametrize("answer", [True, False])
def test_floor_and_ceiling(answer: bool) -> None:
    result = run_staircase(CONFIG, lambda value, i: answer)
    assert (result.ceiling_hit, result.floor_hit) == (answer, not answer)
    assert result.stopped_reason == "max_trials"
    assert math.isnan(result.estimate_value)


def test_fit_recovers_parameters_and_inverts() -> None:
    rng = np.random.default_rng(1)
    observer = SimulatedObserver(2.5, 0.5, 0.25, 0.03, rng)
    u = np.tile(np.linspace(0.5, 4.5, 10), 500)
    correct = [observer(float(x), i) for i, x in enumerate(u)]
    fit = fit_psychometric(u, correct, 0.25)
    assert fit.converged
    assert fit.alpha_u == pytest.approx(2.5, abs=0.1)
    assert fit.beta_u == pytest.approx(0.5, abs=0.08)
    assert fit.lam == pytest.approx(0.03, abs=0.02)
    assert 0 <= fit.deviance < 30
    at = threshold_u(fit, 0.7, 0.25)
    model = SimulatedObserver(fit.alpha_u, fit.beta_u, 0.25, fit.lam, rng)
    assert model.p_correct(at) == pytest.approx(0.7)


@pytest.mark.parametrize("p_target", [0.25, 0.1, 0.98, 1.0])
def test_threshold_out_of_range(p_target: float) -> None:
    with pytest.raises(UsageError):
        threshold_u(Fit(0, 1, 0.02, 0, 0, True), p_target, 0.25)


def test_bootstrap_deterministic() -> None:
    fit = Fit(3.0, 0.4, 0.02, 0, 0, True)
    run = run_staircase(CONFIG, lambda value, i: i % 3 != 2)
    first, again = (
        parametric_bootstrap_ci(fit, CONFIG, 0.0, B=20, seed=5, u=run.u, correct=run.correct)
        for _ in range(2)
    )
    assert first[:2] == again[:2]
    assert np.array_equal(first[2], again[2])
    assert first[0] <= first[1]


def test_wilson_block() -> None:
    summary = summarize_block([True] * 71 + [False] * 29)
    assert summary[:3] == (71, 100, 0.71)
    assert summary[3] < 0.71 < summary[4]
    assert within_target(summary, 0.5**0.5)
    assert not within_target(summary, 0.9)


def test_selftest_hook() -> None:
    ok, message = selftest_hook()
    assert ok, message
