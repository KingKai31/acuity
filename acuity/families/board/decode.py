"""Pixel decoder: rectify each cell and match it against font templates (NCC).

Templates are font glyphs, Gaussian-blurred by whichever bank sigma best explains the board.
"""

from functools import lru_cache

import numpy as np
import numpy.typing as npt
from scipy.ndimage import gaussian_filter, map_coordinates

from acuity.core.types import Decoded, Geometry, Image, Point
from acuity.families.board.layout import (
    CHARSET,
    ROWS,
    VALUE_WIDTH,
    glyph_tile,
    width_for,
)

Floats = npt.NDArray[np.float64]

# Peak text level (grey levels) below which the board carries no readable signal.
MIN_LEVEL = 4.0
# A cell whose peak reaches this fraction of the board's text level is certainly not blank.
INK_FRACTION = 0.5
# A winning score below this matches nothing well enough to trust: margin 0.
MIN_SCORE = 0.9
SIGMAS = (0.0, 0.5, 0.8, 1.1, 1.5, 2.0, 2.5, 3.0, 3.75, 4.5, 5.25, 6.0)


def clean_rect(geometry: Geometry, polygon: tuple[Point, ...]) -> tuple[int, int, int, int]:
    """Cell (x, y, width, height) in clean-render coordinates."""
    inverse = np.linalg.inv(np.array(geometry.homography).reshape(3, 3))
    points = np.array([(x, y, 1.0) for x, y in polygon]) @ inverse.T
    xy = points[:, :2] / points[:, 2:]
    x0, y0 = np.rint(xy.min(axis=0)).astype(int)
    x1, y1 = np.rint(xy.max(axis=0)).astype(int)
    return int(x0), int(y0), int(x1 - x0), int(y1 - y0)


def rectify(gray: Floats, geometry: Geometry, rect: tuple[int, int, int, int]) -> Floats:
    """Sample the image back onto the clean pixel grid of one cell."""
    x, y, width, height = rect
    xs, ys = np.meshgrid(x + np.arange(width) + 0.5, y + np.arange(height) + 0.5)
    H = np.array(geometry.homography).reshape(3, 3)
    points = np.stack([xs, ys, np.ones_like(xs)], axis=-1) @ H.T
    coords = [points[..., 1] / points[..., 2] - 0.5, points[..., 0] / points[..., 2] - 0.5]
    return np.asarray(map_coordinates(gray, coords, order=1, mode="nearest"), dtype=np.float64)


def _unit(vectors: Floats) -> Floats:
    centred = vectors - vectors.mean(axis=-1, keepdims=True)
    norms = np.linalg.norm(centred, axis=-1, keepdims=True)
    return np.asarray(centred / np.where(norms > 1e-9, norms, 1.0))


@lru_cache(maxsize=512)
def _templates(width: int, height: int, sigma: float) -> Floats:
    """One normalised template per non-blank character, in CHARSET order."""
    tiles = [glyph_tile(c, width, height) for c in CHARSET[:-1]]
    if sigma:
        tiles = [gaussian_filter(t, sigma, mode="constant") for t in tiles]
    return _unit(np.stack([t.ravel() for t in tiles]))


def _scores(cells: Floats, level: float) -> Floats:
    """Scores (cell x CHARSET) for polarity-normalised cells, under the best blur sigma.

    Glyph scores are NCC scaled by how much ink the cell holds; the space score is the
    complement, since correlation with a flat template is undefined.
    """
    count, height, width = cells.shape
    flat = cells.reshape(count, -1)
    ink = np.clip(np.percentile(flat, 98, axis=1) / (INK_FRACTION * level), 0.0, 1.0)
    unit = _unit(flat)
    inked = ink > 0.9
    banks = [ink[:, None] * (unit @ _templates(width, height, s).T) for s in SIGMAS]
    best = max(banks, key=lambda g: float(g[inked].max(axis=1).mean()) if inked.any() else 0.0)
    return np.column_stack([best, 1.0 - ink])


def _margin(scores: Floats) -> float:
    """Best minus second-best score; 0 when even the best is a poor match."""
    second, best = np.sort(scores)[-2:]
    return float(np.clip(best - second, 0.0, 1.0)) if best >= MIN_SCORE else 0.0


def field_keys() -> list[tuple[str, str]]:
    return [(f"r{row}/{column}", column) for row in range(ROWS) for column in VALUE_WIDTH]


def decode_board(image: Image, geometry: Geometry) -> Decoded:
    gray = image.astype(np.float64) @ np.array([0.299, 0.587, 0.114])
    background = float(gray[0, 0])  # the margin; also the fill colour of the tilt warp
    patches: dict[str, list[Floats]] = {}
    for key, column in field_keys():
        patches[key] = []
        for k in range(VALUE_WIDTH[column]):
            polygon = geometry.regions[f"{key}/c{k}"]
            x, y, _, height = clean_rect(geometry, polygon)
            rect = (x, y, width_for(height), height)
            patches[key].append(rectify(gray, geometry, rect) - background)
    cells = np.stack([p for group in patches.values() for p in group])
    sign = 1.0 if cells.mean() >= 0 else -1.0
    cells = sign * cells
    level = float(np.percentile(cells, 99))
    if level < MIN_LEVEL:
        return Decoded({}, dict.fromkeys(patches, 0.0))
    scores = _scores(cells, level)
    fields: dict[str, str] = {}
    margins: dict[str, float] = {}
    start = 0
    for key, group in patches.items():
        rows = scores[start : start + len(group)]
        start += len(group)
        fields[key] = "".join(CHARSET[int(i)] for i in rows.argmax(axis=1)).strip()
        margins[key] = min(_margin(row) for row in rows)
    return Decoded(fields, margins)
