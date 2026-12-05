"""Knob value <-> difficulty units u (higher u = harder), clamped to the knob range."""

from __future__ import annotations

import math

from acuity.core.errors import KnobError
from acuity.core.types import KNOB_SPECS, KnobSpec


def knob_spec(knob: str) -> KnobSpec:
    try:
        return KNOB_SPECS[knob]
    except KeyError:
        raise KnobError(f"unknown knob: {knob!r}") from None


def _signed(spec: KnobSpec, x: float) -> float:
    return (1.0 if spec.harder_is_higher else -1.0) * (math.log10(x) if spec.log_scale else x)


def u_bounds(knob: str) -> tuple[float, float]:
    """(easiest u, hardest u)."""
    spec = knob_spec(knob)
    a, b = _signed(spec, spec.lo), _signed(spec, spec.hi)
    return min(a, b), max(a, b)


def to_u(knob: str, value: float) -> float:
    spec = knob_spec(knob)
    return _signed(spec, min(max(value, spec.lo), spec.hi))


def from_u(knob: str, u: float) -> float:
    spec = knob_spec(knob)
    x = u if spec.harder_is_higher else -u
    if spec.log_scale:
        x = 10.0**x
    return float(min(max(x, spec.lo), spec.hi))
