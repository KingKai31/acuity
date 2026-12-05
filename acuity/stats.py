"""wilson_interval and mcnemar_exact (CONTRACTS C10)."""

import math

from acuity.core.errors import UsageError


def wilson_interval(k: int, n: int, z: float = 1.959964) -> tuple[float, float]:
    if n <= 0 or not 0 <= k <= n:
        raise UsageError(f"need n > 0 and 0 <= k <= n, got k={k}, n={n}")
    p = k / n
    denominator = 1 + z * z / n
    centre = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / denominator
    lo = 0.0 if k == 0 else max(0.0, centre - half)
    hi = 1.0 if k == n else min(1.0, centre + half)
    return lo, hi


def mcnemar_exact(b: int, c: int) -> float:
    """Two-sided exact binomial p-value on the discordant counts."""
    if b < 0 or c < 0:
        raise UsageError(f"counts must be >= 0, got b={b}, c={c}")
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(b, c) + 1))
    return float(min(1.0, 2 * tail / 2**n))
