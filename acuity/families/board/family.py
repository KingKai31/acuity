"""Departure board: scene sampling, rendering, questions and mutants."""

import re
from dataclasses import replace

import numpy as np
from scipy.ndimage import map_coordinates

from acuity.core.errors import AcuityError
from acuity.core.types import QA, Decoded, Geometry, Image, Mutant, Point, Scene
from acuity.families.board.decode import clean_rect, decode_board
from acuity.families.board.layout import (
    COLUMNS,
    GAP_CELLS,
    ROWS,
    VALUE_WIDTH,
    cell_size,
    glyph_tile,
)

DESTINATIONS = (
    "AMBERVOSK", "BRINDLEMOOR", "CALDERWYN", "DRAVENPORT", "ELDERQUILL",
    "FENNOWICK", "GLIMMERHOLT", "HARROWFEN", "IVORSTEAD", "JUNIPERGATE",
    "KESTRELMERE", "LANTERNBY", "MOSSVARRO", "NETTLECOMBE", "ORRINDALE",
    "PELLIWICK", "QUARNHOLM", "RAVENSQUILL", "SALTMARROW", "THISTLEVANE",
    "UMBERLYNN", "VELLACOURT", "WYRMSFORD", "XANTHEHOLLOW", "YARROWGLEN",
    "ZEPHYRMOUTH", "COPPER VALE", "DUSK HOLLOW", "EMBER REACH", "FROST BARROW",
    "GILDED FEN", "HOLLOW PIKE", "IRON TARN", "LARK SPINDLE", "MISTY QUORN",
    "OAKEN DRIFT", "PEWTER COVE", "QUIET MARSH", "SILVER NOOK", "WILLOW CRAG",
)  # fmt: skip
STATUSES = ("ON TIME", "DELAYED", "CANCELLED")
SCHEMES = {
    "amber_black": ((255, 176, 0), (0, 0, 0)),
    "white_navy": ((255, 255, 255), (10, 25, 80)),
    "yellow_black": ((255, 230, 0), (0, 0, 0)),
}
WINDOW_MINUTES = 180
# Left-edge content grows up to ~1.77x vertically at 60 degrees of tilt.
TILT_HEADROOM = 1.8
_TIME = re.compile(r"([01]\d|2[0-3]):[0-5]\d")
_DEST = re.compile(r"service to ([A-Z ]+) depart\?|departure time to ([A-Z ]+)\?")


def _clock(minutes: int) -> str:
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def _paint(
    image: Image, geometry: Geometry, region: str, char: str, fg: np.ndarray, bg: np.ndarray
) -> Image:
    """Replace one cell with a freshly drawn character, following the current perspective."""
    polygon = geometry.regions[region]
    x, y, width, height = clean_rect(geometry, polygon)
    points = np.array(polygon)
    x0, y0 = np.maximum(np.floor(points.min(axis=0)).astype(int), 0)
    x1, y1 = np.ceil(points.max(axis=0)).astype(int)
    x1, y1 = min(x1, image.shape[1]), min(y1, image.shape[0])
    xs, ys = np.meshgrid(np.arange(x0, x1) + 0.5, np.arange(y0, y1) + 0.5)
    inverse = np.linalg.inv(np.array(geometry.homography).reshape(3, 3))
    clean = np.stack([xs, ys, np.ones_like(xs)], axis=-1) @ inverse.T
    u = clean[..., 0] / clean[..., 2] - x
    v = clean[..., 1] / clean[..., 2] - y
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    alpha = map_coordinates(
        glyph_tile(char, width, height), [v - 0.5, u - 0.5], order=1, mode="nearest"
    )[..., None]
    out = image.copy()
    colours = np.clip(np.rint(bg + alpha * (fg - bg)), 0, 255).astype(np.uint8)
    out[y0:y1, x0:x1][inside] = colours[inside]
    return out


def _colours(image: Image, geometry: Geometry) -> tuple[np.ndarray, np.ndarray]:
    """(text, background) colour as seen in the image."""
    bg = image[0, 0].astype(np.float64)
    top = np.array([p for name, poly in geometry.regions.items() if "/c" in name for p in poly])
    x0, y0 = np.maximum(top.min(axis=0).astype(int), 0)
    x1, y1 = top.max(axis=0).astype(int) + 1
    pixels = image[y0:y1, x0:x1].reshape(-1, 3).astype(np.float64)
    distance = np.abs(pixels - bg).sum(axis=1)
    return pixels[distance >= np.percentile(distance, 99)].mean(axis=0), bg


class BoardFamily:
    name = "board"
    version = "1.0"
    skills: tuple[str, ...] = ("lookup_time", "lookup_platform", "earliest_to")
    # Calibrated: see samples/board/legibility_calibration.md.
    legibility_margin = 0.0271

    def sample_scene(self, rng: np.random.Generator, scene_id: str, seed: int) -> Scene:
        names = [str(n) for n in rng.choice(DESTINATIONS, size=ROWS - 1, replace=False)]
        names.append(names[int(rng.integers(len(names)))])
        names = [names[int(i)] for i in rng.permutation(ROWS)]
        start = int(rng.integers(24 * 60 - WINDOW_MINUTES + 1))
        offsets = np.sort(rng.choice(WINDOW_MINUTES, size=ROWS, replace=False))
        values: dict[str, str] = {}
        for row in range(ROWS):
            values[f"r{row}/dest"] = names[row]
            values[f"r{row}/time"] = _clock(start + int(offsets[row]))
            values[f"r{row}/plat"] = str(int(rng.integers(1, 13)))
            values[f"r{row}/status"] = STATUSES[int(rng.integers(len(STATUSES)))]
        schemes = tuple(SCHEMES)
        style: dict[str, str | float | int] = {
            "scheme": schemes[int(rng.integers(len(schemes)))],
            "separators": int(rng.integers(2)),
            "inverted": 1,
        }
        return Scene(self.name, self.version, scene_id, seed, values, style)

    def render(self, scene: Scene, size_px: float) -> tuple[Image, Geometry]:
        cw, ch = cell_size(size_px)
        gap = max(2, ch // 4)
        total = sum(w for _, w, _ in COLUMNS) + GAP_CELLS * (len(COLUMNS) - 1)
        content_w, content_h = total * cw, (ROWS + 1) * ch + ROWS * gap
        width = content_w + 6 * cw
        height = int(np.ceil(content_h * TILT_HEADROOM)) + 2 * ch
        left, top = 3 * cw, (height - content_h) // 2
        fg, bg = (np.array(c, dtype=np.float64) for c in SCHEMES[str(scene.style["scheme"])])
        alpha = np.zeros((height, width))
        regions: dict[str, tuple[Point, ...]] = {}
        for line in range(ROWS + 1):
            y = top + line * (ch + gap)
            x = left
            for column, span, header in COLUMNS:
                if line == 0:
                    prefix, text, cells = "header", header, span
                else:
                    prefix, cells = f"r{line - 1}", VALUE_WIDTH[column]
                    text = scene.values[f"{prefix}/{column}"]
                    if column == "plat":
                        text = text.rjust(cells)
                if len(text) > cells:
                    raise AcuityError(f"{scene.scene_id}: {text!r} does not fit {column}")
                for k, char in enumerate(text.ljust(cells)):
                    cx = x + k * cw
                    alpha[y : y + ch, cx : cx + cw] = glyph_tile(char, cw, ch)
                    regions[f"{prefix}/{column}/c{k}"] = (
                        (float(cx), float(y)),
                        (float(cx + cw), float(y)),
                        (float(cx + cw), float(y + ch)),
                        (float(cx), float(y + ch)),
                    )
                x += (span + GAP_CELLS) * cw
        if scene.style["separators"]:
            for line in range(1, ROWS + 1):
                y = top + line * (ch + gap) - gap // 2 - 1
                alpha[y : y + 1, left : left + content_w] = 0.4
        image = np.rint(bg + alpha[..., None] * (fg - bg)).astype(np.uint8)
        return image, Geometry(width, height, regions)

    def questions(self, scene: Scene, rng: np.random.Generator) -> list[QA]:
        values = scene.values
        names = [values[f"r{row}/dest"] for row in range(ROWS)]
        unique = [row for row in range(ROWS) if names.count(names[row]) == 1]
        twice = [row for row in range(ROWS) if names.count(names[row]) == 2]
        t = unique[int(rng.integers(len(unique)))]
        p = unique[int(rng.integers(len(unique)))]
        return [
            QA(
                "q0",
                "lookup_time",
                f"At what time does the service to {names[t]} depart? Answer as HH:MM.",
                values[f"r{t}/time"],
                "time",
                uses=(f"r{t}/dest", f"r{t}/time"),
            ),
            QA(
                "q1",
                "lookup_platform",
                f"From which platform does the service to {names[p]} depart? "
                "Answer with the number only.",
                values[f"r{p}/plat"],
                "number",
                uses=(f"r{p}/dest", f"r{p}/plat"),
            ),
            QA(
                "q2",
                "earliest_to",
                f"What is the earliest departure time to {names[twice[0]]}? Answer as HH:MM.",
                min(values[f"r{row}/time"] for row in twice),
                "time",
                uses=tuple(f"r{row}/{c}" for row in twice for c in ("dest", "time")),
            ),
        ]

    def decode(self, image: Image, geometry: Geometry) -> Decoded:
        return decode_board(image, geometry)

    def answer_from_decoded(self, decoded: Decoded, qa: QA) -> str | None:
        match = _DEST.search(qa.question)
        if not match:
            return None
        destination = match[1] or match[2]
        rows = [r for r in range(ROWS) if decoded.fields.get(f"r{r}/dest") == destination]
        if len(rows) != (2 if qa.skill == "earliest_to" else 1):
            return None
        column = "plat" if qa.skill == "lookup_platform" else "time"
        found = [decoded.fields.get(f"r{r}/{column}", "") for r in rows]
        if column == "plat":
            return found[0] if found[0] in {str(n) for n in range(1, 13)} else None
        if not all(_TIME.fullmatch(v) for v in found):
            return None
        return min(found)

    def mutants(
        self,
        scene: Scene,
        image: Image,
        geometry: Geometry,
        qa: QA,
        rng: np.random.Generator,
    ) -> list[Mutant]:
        column = "plat" if qa.skill == "lookup_platform" else "time"
        keys = [k for k in qa.uses if k.endswith(f"/{column}")]
        # The row carrying the answer: the only one, or the earlier of the duplicates.
        key = min(keys, key=lambda k: (scene.values[k] != qa.answer, k))
        row = int(key[1 : key.index("/")])
        text = scene.values[key].rjust(VALUE_WIDTH[column])
        digits = [k for k, c in enumerate(text) if c.isdigit()]
        fg, bg = _colours(image, geometry)

        k = digits[int(rng.integers(len(digits)))]
        others = [d for d in "0123456789" if d != text[k]]
        swapped = others[int(rng.integers(len(others)))]
        mutants = [
            Mutant("char_swap", qa, _paint(image, geometry, f"{key}/c{k}", swapped, fg, bg), None)
        ]
        k = digits[int(rng.integers(len(digits)))]
        erased = _paint(image, geometry, f"{key}/c{k}", " ", fg, bg)
        mutants.append(Mutant("erase_cell", qa, erased, None))

        neighbours = [
            scene.values[f"r{r}/{column}"]
            for r in (row - 1, row + 1)
            if 0 <= r < ROWS and scene.values[f"r{r}/{column}"] != qa.answer
        ]
        if neighbours:
            wrong = neighbours[int(rng.integers(len(neighbours)))]
            mutants.append(Mutant("row_shift", replace(qa, answer=wrong, aliases=()), None, None))
        if qa.skill == "earliest_to":
            later = max(scene.values[k] for k in keys)
            mutants.append(Mutant("dup_wrong", replace(qa, answer=later, aliases=()), None, None))
        return mutants
