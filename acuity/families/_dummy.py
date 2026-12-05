"""Test-only family: each digit of a 3-digit number is k dark cells of a 3x3 block.

Row layout: dark reference block, three digit blocks, blank reference block.
"""

import numpy as np
from PIL import Image as PILImage
from PIL import ImageDraw

from acuity.core.types import QA, Decoded, Geometry, Image, Mutant, Point, Scene

FG, BG = 20, 235
DIGITS = ("d0", "d1", "d2")
SUPERSAMPLE = 4


def _square(x: float, y: float, side: float) -> tuple[Point, ...]:
    return ((x, y), (x + side, y), (x + side, y + side), (x, y + side))


def _sample(gray: np.ndarray, polygon: tuple[Point, ...]) -> float:
    """Mean of a small window at the polygon centre."""
    points = np.array(polygon)
    cx, cy = points.mean(axis=0)
    radius = int(0.2 * float(np.ptp(points, axis=0).min()))
    x, y = int(cx), int(cy)
    window = gray[max(0, y - radius) : y + radius + 1, max(0, x - radius) : x + radius + 1]
    return float(window.mean()) if window.size else float("nan")


def _references(image: Image, geometry: Geometry) -> tuple[np.ndarray, float, float]:
    gray = image.astype(np.float64).mean(axis=2)
    dark = _sample(gray, geometry.regions["ref_fg"])
    light = _sample(gray, geometry.regions["ref_bg"])
    return gray, dark, light


def _paint(image: Image, polygon: tuple[Point, ...], colour: int) -> Image:
    canvas = PILImage.fromarray(image.copy())
    ImageDraw.Draw(canvas).polygon(list(polygon), fill=(colour, colour, colour))
    return np.array(canvas, dtype=np.uint8)


class DummyFamily:
    name = "_dummy"
    version = "1.0"
    skills: tuple[str, ...] = ("read_number", "digit_sum", "is_even")
    legibility_margin = 0.3

    def sample_scene(self, rng: np.random.Generator, scene_id: str, seed: int) -> Scene:
        number = str(int(rng.integers(100, 1000)))
        style: dict[str, str | float | int] = {
            f"order_{d}": "".join(str(i) for i in rng.permutation(9)) for d in DIGITS
        }
        values = dict(zip(DIGITS, number, strict=True))
        return Scene(self.name, self.version, scene_id, seed, values, style)

    def render(self, scene: Scene, size_px: float) -> tuple[Image, Geometry]:
        side, cell = size_px, size_px / 3
        width, height = round(9 * side), round(4 * side)
        left, top = (width - 7 * side) / 2, (height - side) / 2
        slots = [left + i * 1.5 * side for i in range(5)]
        regions: dict[str, tuple[Point, ...]] = {
            "ref_fg": _square(slots[0], top, side),
            "ref_bg": _square(slots[4], top, side),
        }
        dark = [regions["ref_fg"]]
        for x, digit in zip(slots[1:4], DIGITS, strict=True):
            for i in range(9):
                regions[f"{digit}_c{i}"] = _square(x + (i % 3) * cell, top + (i // 3) * cell, cell)
            order = str(scene.style[f"order_{digit}"])
            dark += [regions[f"{digit}_c{i}"] for i in order[: int(scene.values[digit])]]
        canvas = PILImage.new("RGB", (width * SUPERSAMPLE, height * SUPERSAMPLE), (BG,) * 3)
        draw = ImageDraw.Draw(canvas)
        for polygon in dark:
            (x0, y0), (x1, y1) = polygon[0], polygon[2]
            a, b, c, d = (round(v * SUPERSAMPLE) for v in (x0, y0, x1, y1))
            draw.rectangle((a, b, c - 1, d - 1), fill=(FG,) * 3)
        small = canvas.resize((width, height), PILImage.Resampling.BOX)
        return np.array(small, dtype=np.uint8), Geometry(width, height, regions)

    def questions(self, scene: Scene, rng: np.random.Generator) -> list[QA]:
        number = "".join(scene.values[d] for d in DIGITS)
        total = str(sum(map(int, number)))
        even = "yes" if int(number) % 2 == 0 else "no"
        return [
            QA("q0", "read_number", "What 3-digit number is shown?", number, "number", uses=DIGITS),
            QA("q1", "digit_sum", "What do the digits sum to?", total, "number", uses=DIGITS),
            QA("q2", "is_even", "Is the number even?", even, "yesno", uses=("d2",)),
        ]

    def decode(self, image: Image, geometry: Geometry) -> Decoded:
        gray, dark, light = _references(image, geometry)
        if not light - dark > 5:
            return Decoded({}, dict.fromkeys(DIGITS, 0.0))
        fields: dict[str, str] = {}
        margins: dict[str, float] = {}
        for digit in DIGITS:
            samples = [_sample(gray, geometry.regions[f"{digit}_c{i}"]) for i in range(9)]
            levels = (light - np.array(samples)) / (light - dark)
            fields[digit] = str(int((levels > 0.5).sum()))
            margins[digit] = float(np.clip(np.abs(levels - 0.5).min() * 2, 0.0, 1.0))
        return Decoded(fields, margins)

    def answer_from_decoded(self, decoded: Decoded, qa: QA) -> str | None:
        if any(d not in decoded.fields for d in qa.uses):
            return None
        if qa.skill == "is_even":
            return "yes" if int(decoded.fields["d2"]) % 2 == 0 else "no"
        # A block shows at most 9 dark cells, so every field is a single digit.
        digits = [decoded.fields[d] for d in DIGITS]
        if qa.skill == "read_number":
            return "".join(digits)
        if qa.skill == "digit_sum":
            return str(sum(map(int, digits)))
        return None

    def mutants(
        self,
        scene: Scene,
        image: Image,
        geometry: Geometry,
        qa: QA,
        rng: np.random.Generator,
    ) -> list[Mutant]:
        gray, dark, light = _references(image, geometry)
        # Flipping one cell of the last used digit changes number, sum and parity.
        cell = geometry.regions[f"{qa.uses[-1]}_c{int(rng.integers(9))}"]
        is_dark = _sample(gray, cell) < (dark + light) / 2
        flipped = _paint(image, cell, round(light if is_dark else dark))
        mutants = [Mutant("cell_flip", qa, flipped, None)]
        # Erasing must change the answer: non-zero digit, and odd when only parity is asked.
        candidates = [d for d in qa.uses if int(scene.values[d]) > 0]
        if qa.skill == "is_even":
            candidates = [d for d in candidates if int(scene.values[d]) % 2 == 1]
        if candidates:
            target = candidates[int(rng.integers(len(candidates)))]
            erased = image
            for i in range(9):
                erased = _paint(erased, geometry.regions[f"{target}_c{i}"], round(light))
            mutants.append(Mutant("erase_digit", qa, erased, None))
        return mutants


FAMILY = DummyFamily()
