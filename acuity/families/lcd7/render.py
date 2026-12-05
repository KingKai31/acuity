"""Layout and clean rendering of the LCD panel. All lengths scale with size_px (digit height)."""

import math
from pathlib import Path

import numpy as np
from PIL import Image as PILImage
from PIL import ImageDraw, ImageFont

from acuity.core.errors import AcuityError
from acuity.core.types import Geometry, Image, Point, Scene

FONT_PATH = Path(__file__).resolve().parents[3] / "assets" / "fonts" / "DejaVuSansMono.ttf"
SUPERSAMPLE = 4
TINTS: dict[str, tuple[int, int, int]] = {
    "greenish": (178, 198, 160),
    "greyish": (186, 190, 188),
    "bluish": (170, 194, 208),
    "amberish": (222, 196, 140),
}
SEGMENT_COLOUR = (22, 26, 22)
GHOSTS = (0.0, 0.08)
SLANTS = (0, 8)
SEGMENTS = "abcdefg"
PATTERNS: dict[str, str] = {
    "0": "abcdef",
    "1": "bc",
    "2": "abdeg",
    "3": "abcdg",
    "4": "bcfg",
    "5": "acdfg",
    "6": "acdefg",
    "7": "abc",
    "8": "abcdefg",
    "9": "abcdfg",
}
TEMPERATURES = ("set", "now")
FIELDS = ("set", "now", "time")
FIELD_DIGITS: dict[str, tuple[str, ...]] = {
    "set": ("d0", "d1", "d2"),
    "now": ("d0", "d1", "d2"),
    "time": ("d0", "d1", "d2", "d3"),
}

# Units of digit height.
DIGIT_W, THICK, GAP = 0.55, 0.14, 0.015
SPACE = 0.18
CANVAS_W, CANVAS_H = 7.0, 7.2
ROW_TOP = {"set": 1.6, "now": 3.1, "time": 4.6}
LABEL_X, DIGITS_X = 0.9, 2.35


def field_chars(field: str, value: str) -> str:
    """Characters shown per digit slot; a space is a blank digit."""
    if field == "time":
        return value.replace(":", "")
    return value.replace(".", "").rjust(3)


def _segment(name: str) -> list[Point]:
    """Hexagon of one segment in an upright digit cell (origin top-left, height 1)."""
    half = THICK / 2
    left, right, top, mid, bottom = half, DIGIT_W - half, half, 0.5, 1 - half

    def horizontal(y: float) -> list[Point]:
        x0, x1 = left + GAP, right - GAP
        return [
            (x0, y),
            (x0 + half, y - half),
            (x1 - half, y - half),
            (x1, y),
            (x1 - half, y + half),
            (x0 + half, y + half),
        ]

    def vertical(x: float, y0: float, y1: float) -> list[Point]:
        y0, y1 = y0 + GAP, y1 - GAP
        return [
            (x, y0),
            (x + half, y0 + half),
            (x + half, y1 - half),
            (x, y1),
            (x - half, y1 - half),
            (x - half, y0 + half),
        ]

    if name in "agd":
        return horizontal({"a": top, "g": mid, "d": bottom}[name])
    x = right if name in "bc" else left
    return vertical(x, top, mid) if name in "bf" else vertical(x, mid, bottom)


def _rect(x0: float, y0: float, x1: float, y1: float) -> list[Point]:
    return [(x0, y0), (x1, y0), (x1, y1), (x0, y1)]


def layout(size_px: float, slant_deg: float) -> tuple[Geometry, dict[str, list[Point]]]:
    """Return geometry plus the extra dot polygons (px) that make up the colon."""
    shear = math.tan(math.radians(slant_deg))

    def px(points: list[Point]) -> tuple[Point, ...]:
        return tuple((x * size_px, y * size_px) for x, y in points)

    def digit(prefix: str, x: float, y: float) -> None:
        for s in SEGMENTS:
            shifted = [(x + u + shear * (1 - v), y + v) for u, v in _segment(s)]
            regions[f"{prefix}/{s}"] = px(shifted)

    regions: dict[str, tuple[Point, ...]] = {}
    step = DIGIT_W + SPACE
    dot = THICK
    for field in TEMPERATURES:
        y = ROW_TOP[field]
        regions[f"{field}/label"] = px(_rect(LABEL_X, y + 0.2, LABEL_X + 1.15, y + 0.9))
        digit(f"{field}/d0", DIGITS_X, y)
        digit(f"{field}/d1", DIGITS_X + step, y)
        dp_x = DIGITS_X + step + DIGIT_W + 0.09
        regions[f"{field}/dp"] = px(_rect(dp_x, y + 1 - dot, dp_x + dot, y + 1))
        digit(f"{field}/d2", dp_x + dot + 0.11, y)
    y = ROW_TOP["time"]
    colon_x = DIGITS_X + step + DIGIT_W + 0.09
    for i, x in enumerate((DIGITS_X, DIGITS_X + step)):
        digit(f"time/d{i}", x, y)
    for i in range(2):
        digit(f"time/d{i + 2}", colon_x + dot + 0.2 + i * step, y)
    dots: dict[str, list[Point]] = {}
    for name, v in (("upper", 0.3), ("lower", 0.7)):
        x = colon_x + shear * (1 - v)
        dots[name] = list(px(_rect(x, y + v - dot / 2, x + dot, y + v + dot / 2)))
    xs = [p[0] for poly in dots.values() for p in poly]
    ys = [p[1] for poly in dots.values() for p in poly]
    regions["time/colon"] = tuple(_rect(min(xs), min(ys), max(xs), max(ys)))
    width, height = round(CANVAS_W * size_px), round(CANVAS_H * size_px)
    return Geometry(width, height, regions), dots


def render(scene: Scene, size_px: float) -> tuple[Image, Geometry]:
    if not FONT_PATH.is_file():
        raise AcuityError(f"missing label font {FONT_PATH}")
    background = TINTS[str(scene.style["tint"])]
    ghost = float(scene.style["ghost"])
    ghost_colour = tuple(
        round(b + ghost * (s - b)) for b, s in zip(background, SEGMENT_COLOUR, strict=True)
    )
    geometry, dots = layout(size_px, float(scene.style["slant_deg"]))
    canvas = PILImage.new(
        "RGB", (geometry.width * SUPERSAMPLE, geometry.height * SUPERSAMPLE), background
    )
    draw = ImageDraw.Draw(canvas)

    def fill(polygon: tuple[Point, ...] | list[Point], colour: tuple[int, ...]) -> None:
        draw.polygon([(x * SUPERSAMPLE, y * SUPERSAMPLE) for x, y in polygon], fill=colour)

    for field in FIELDS:
        chars = field_chars(field, scene.values[field])
        for slot, char in zip(FIELD_DIGITS[field], chars, strict=True):
            lit = PATTERNS.get(char, "")
            for s in SEGMENTS:
                colour = SEGMENT_COLOUR if s in lit else ghost_colour
                fill(geometry.regions[f"{field}/{slot}/{s}"], colour)
    for field in TEMPERATURES:
        fill(geometry.regions[f"{field}/dp"], SEGMENT_COLOUR)
    for polygon in dots.values():
        fill(polygon, SEGMENT_COLOUR)
    font = ImageFont.truetype(str(FONT_PATH), max(1, round(0.6 * size_px * SUPERSAMPLE)))
    scale = size_px * SUPERSAMPLE
    unit_x = geometry.regions["set/d2/b"][0][0] / size_px + 0.3
    for field in TEMPERATURES:
        middle = (ROW_TOP[field] + 0.55) * scale
        draw.text((LABEL_X * scale, middle), field.upper(), SEGMENT_COLOUR, font, anchor="lm")
        draw.text((unit_x * scale, middle), "°C", SEGMENT_COLOUR, font, anchor="lm")
    small = canvas.resize((geometry.width, geometry.height), PILImage.Resampling.BOX)
    return np.array(small, dtype=np.uint8), geometry
