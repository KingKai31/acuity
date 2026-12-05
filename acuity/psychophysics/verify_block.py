"""Verification block summary: accuracy with a Wilson interval."""

from __future__ import annotations

from collections.abc import Sequence

from acuity.stats import wilson_interval

Summary = tuple[int, int, float, float, float]  # k, n, acc, wilson_lo, wilson_hi


def summarize_block(correct_list: Sequence[bool]) -> Summary:
    n = len(correct_list)
    k = sum(bool(c) for c in correct_list)
    lo, hi = wilson_interval(k, n)  # raises UsageError for an empty block
    return k, n, k / n, lo, hi


def within_target(summary: Summary, p_target: float) -> bool:
    return summary[3] <= p_target <= summary[4]
