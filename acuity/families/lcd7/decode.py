"""Independent pixel decoder: reads segment darkness inside layout polygons, nothing else."""

import numpy as np
import numpy.typing as npt

from acuity.core.types import Decoded, Geometry, Image, Point
from acuity.families.lcd7.render import FIELD_DIGITS, FIELDS, PATTERNS, SEGMENTS, TEMPERATURES

Floats = npt.NDArray[np.float64]
SHRINK = 0.75
SAMPLE_STEP = 0.25  # px
MIN_SEPARATION = 0.015  # darkness units; below this a readout is flat
_DIGIT_OF = {frozenset(v): k for k, v in PATTERNS.items()} | {frozenset(): " "}


def sample_points(polygon: tuple[Point, ...]) -> Floats:
    """Dense (N, 2) points inside the convex polygon shrunk 25% toward its centroid."""
    points = np.array(polygon, dtype=np.float64)
    centre = points.mean(axis=0)
    points = centre + SHRINK * (points - centre)
    lo, hi = points.min(axis=0), points.max(axis=0)
    xs, ys = (np.arange(a + SAMPLE_STEP / 2, b, SAMPLE_STEP) for a, b in zip(lo, hi, strict=True))
    gx, gy = np.meshgrid(xs, ys)
    grid = np.column_stack([gx.ravel(), gy.ravel()])
    edges = np.roll(points, -1, axis=0) - points
    offsets = grid[:, None, :] - points[None, :, :]
    cross = edges[:, 0] * offsets[..., 1] - edges[:, 1] * offsets[..., 0]
    inside = (cross >= 0).all(axis=1) | (cross <= 0).all(axis=1)
    return np.asarray(grid[inside] if inside.any() else centre[None, :], dtype=np.float64)


def footprint(points: Floats, shape: tuple[int, ...]) -> tuple[npt.NDArray[np.intp], Floats]:
    """Bilinear neighbours (4, N, [row, col]) and weights (4, N); pixel centres are at +0.5."""
    height, width = shape[:2]
    x = np.clip(points[:, 0] - 0.5, 0, width - 1)
    y = np.clip(points[:, 1] - 0.5, 0, height - 1)
    x0, y0 = np.floor(x).astype(np.intp), np.floor(y).astype(np.intp)
    x1, y1 = np.minimum(x0 + 1, width - 1), np.minimum(y0 + 1, height - 1)
    fx, fy = x - x0, y - y0
    index = np.array([[y0, x0], [y0, x1], [y1, x0], [y1, x1]]).transpose(0, 2, 1)
    weights = np.array([(1 - fx) * (1 - fy), fx * (1 - fy), (1 - fx) * fy, fx * fy])
    return index, weights


def darkness_map(image: Image) -> Floats:
    luma = image.astype(np.float64) @ np.array([0.299, 0.587, 0.114])
    return np.asarray(1.0 - luma / 255.0, dtype=np.float64)


def segment_darkness(dark: Floats, polygon: tuple[Point, ...]) -> float:
    index, weights = footprint(sample_points(polygon), dark.shape)
    return float((dark[index[..., 0], index[..., 1]] * weights).sum(axis=0).mean())


def two_means(values: Floats) -> tuple[float, float]:
    """Exact 1-D 2-cluster split; returns (low centre, high centre)."""
    ordered = np.sort(values)
    best, centres = np.inf, (float(ordered[0]), float(ordered[-1]))
    for k in range(1, ordered.size):
        low, high = ordered[:k], ordered[k:]
        cost = float(((low - low.mean()) ** 2).sum() + ((high - high.mean()) ** 2).sum())
        if cost < best:
            best, centres = cost, (float(low.mean()), float(high.mean()))
    return centres


def field_levels(image: Image, geometry: Geometry, field: str) -> tuple[Floats, float, float]:
    """Darkness per segment (digits x 7), unlit level, lit level."""
    dark = darkness_map(image)
    values = np.array(
        [
            [segment_darkness(dark, geometry.regions[f"{field}/{d}/{s}"]) for s in SEGMENTS]
            for d in FIELD_DIGITS[field]
        ]
    )
    unlit, lit = two_means(values.ravel())
    return values, unlit, lit


def _assemble(field: str, chars: str) -> str | None:
    if field in TEMPERATURES:
        # Only a leading blank is legal, and a leading zero is never shown.
        if chars[0] == "0" or " " in chars[1:]:
            return None
        return f"{chars[:2].strip()}.{chars[2]}"
    return None if " " in chars else f"{chars[:2]}:{chars[2:]}"


def decode(image: Image, geometry: Geometry) -> Decoded:
    fields: dict[str, str] = {}
    margins: dict[str, float] = {}
    for field in FIELDS:
        margins[field] = 0.0
        values, unlit, lit = field_levels(image, geometry, field)
        if not lit - unlit > MIN_SEPARATION:
            continue
        middle = (lit + unlit) / 2
        chars = [
            _DIGIT_OF.get(frozenset(s for s, v in zip(SEGMENTS, row, strict=True) if v > middle))
            for row in values
        ]
        if any(c is None for c in chars):
            continue
        text = _assemble(field, "".join(c for c in chars if c is not None))
        if text is None:
            continue
        fields[field] = text
        margins[field] = float(np.clip(np.abs(values - middle).min() / (lit - unlit), 0.0, 1.0))
    return Decoded(fields, margins)
