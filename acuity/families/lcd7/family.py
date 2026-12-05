"""The lcd7 family: sampling, questions, answers and mutants."""

from dataclasses import replace

import numpy as np

from acuity.core.errors import AcuityError
from acuity.core.types import QA, Decoded, Geometry, Image, Mutant, Scene
from acuity.families.lcd7 import decode as decoder
from acuity.families.lcd7 import render as renderer
from acuity.families.lcd7.render import (
    FIELD_DIGITS,
    GHOSTS,
    PATTERNS,
    SEGMENTS,
    SLANTS,
    TEMPERATURES,
    TINTS,
    field_chars,
)

TEMP_LO, TEMP_HI = 50, 350  # tenths of a degree
# Calibrated: see samples/lcd7/legibility_calibration.md.
LEGIBILITY_MARGIN = 0.3865

_READ = "What is the {} temperature on the display, in °C? Answer with the number only."
_TIME = "What time does the display show? Answer as HH:MM."
_COMPARE = "Is the NOW temperature higher than the SET temperature? Answer yes or no."


def _higher(now: str, setpoint: str) -> str:
    return "yes" if float(now) > float(setpoint) else "no"


class Lcd7Family:
    name = "lcd7"
    version = "1.0"
    skills: tuple[str, ...] = ("read_set", "read_now", "read_time", "compare")
    legibility_margin = LEGIBILITY_MARGIN

    def sample_scene(self, rng: np.random.Generator, scene_id: str, seed: int) -> Scene:
        setpoint = int(rng.integers(TEMP_LO, TEMP_HI + 1))
        now = setpoint
        while now == setpoint:
            now = int(rng.integers(TEMP_LO, TEMP_HI + 1))
        minutes = int(rng.integers(24 * 60))
        values = {
            "set": f"{setpoint / 10:.1f}",
            "now": f"{now / 10:.1f}",
            "time": f"{minutes // 60:02d}:{minutes % 60:02d}",
        }
        style: dict[str, str | float | int] = {
            "tint": list(TINTS)[int(rng.integers(len(TINTS)))],
            "ghost": GHOSTS[int(rng.integers(len(GHOSTS)))],
            "slant_deg": SLANTS[int(rng.integers(len(SLANTS)))],
        }
        return Scene(self.name, self.version, scene_id, seed, values, style)

    def render(self, scene: Scene, size_px: float) -> tuple[Image, Geometry]:
        return renderer.render(scene, size_px)

    def questions(self, scene: Scene, rng: np.random.Generator) -> list[QA]:
        values = scene.values
        time = values["time"]
        aliases = (time[1:],) if time.startswith("0") else ()
        higher = _higher(values["now"], values["set"])
        return [
            QA("q0", "read_set", _READ.format("SET"), values["set"], "number", uses=("set",)),
            QA("q1", "read_now", _READ.format("NOW"), values["now"], "number", uses=("now",)),
            QA("q2", "read_time", _TIME, time, "time", aliases=aliases, uses=("time",)),
            QA("q3", "compare", _COMPARE, higher, "yesno", uses=("now", "set")),
        ]

    def decode(self, image: Image, geometry: Geometry) -> Decoded:
        return decoder.decode(image, geometry)

    def answer_from_decoded(self, decoded: Decoded, qa: QA) -> str | None:
        fields = decoded.fields
        if any(k not in fields for k in qa.uses):
            return None
        if qa.skill == "compare":
            return _higher(fields["now"], fields["set"])
        key = {"read_set": "set", "read_now": "now", "read_time": "time"}.get(qa.skill)
        return fields.get(key) if key else None

    def mutants(
        self,
        scene: Scene,
        image: Image,
        geometry: Geometry,
        qa: QA,
        rng: np.random.Generator,
    ) -> list[Mutant]:
        mutants = [
            Mutant("segment_flip", qa, self._flip(scene, image, geometry, qa, rng), None),
            Mutant("erase_digit", qa, self._erase(scene, image, geometry, qa, rng), None),
        ]
        if qa.skill in ("read_set", "read_now"):
            other = "now" if qa.skill == "read_set" else "set"
            claim = replace(qa, answer=scene.values[other], aliases=())
            mutants.append(Mutant("swap_fields", claim, None, None))
        if qa.skill == "compare":
            claim = replace(qa, answer="no" if qa.answer == "yes" else "yes")
            mutants.append(Mutant("compare_flip", claim, None, None))
        return mutants

    def _flip(
        self,
        scene: Scene,
        image: Image,
        geometry: Geometry,
        qa: QA,
        rng: np.random.Generator,
    ) -> Image:
        """Toggle one segment so that the correct answer is no longer shown.

        Prefers a flip that yields another valid reading with a different answer.
        """
        digit_of = {frozenset(v): k for k, v in PATTERNS.items()} | {frozenset(): " "}
        valid: list[tuple[str, str, str, bool]] = []
        broken: list[tuple[str, str, str, bool]] = []
        for field in qa.uses:
            chars = field_chars(field, scene.values[field])
            for i, slot in enumerate(FIELD_DIGITS[field]):
                lit = frozenset(PATTERNS.get(chars[i], ""))
                for segment in SEGMENTS:
                    new = digit_of.get(lit ^ {segment})
                    choice = (field, slot, segment, segment not in lit)
                    # A blank or leading zero is only legal as a temperature's first digit.
                    leading = field in TEMPERATURES and i == 0
                    if new is None or (new == " " and not leading) or (new == "0" and leading):
                        broken.append(choice)
                        continue
                    if qa.skill == "compare":
                        text = chars[:i] + new + chars[i + 1 :]
                        values = dict(scene.values)
                        values[field] = f"{text[:2].strip()}.{text[2]}"
                        if _higher(values["now"], values["set"]) == qa.answer:
                            continue
                    valid.append(choice)
        pool = valid or broken
        if not pool:
            raise AcuityError(f"{scene.scene_id}: no segment flip for {qa.qid}")
        field, slot, segment, turn_on = pool[int(rng.integers(len(pool)))]
        _, unlit_level, lit_level = decoder.field_levels(image, geometry, field)
        colour = self._colour_at(image, lit_level if turn_on else unlit_level)
        return self._paint(image, geometry, [f"{field}/{slot}/{segment}"], colour)

    def _erase(
        self,
        scene: Scene,
        image: Image,
        geometry: Geometry,
        qa: QA,
        rng: np.random.Generator,
    ) -> Image:
        """Paint a used digit to background. A temperature's first digit is skipped:
        blanking it can leave a legal reading that compares the same way."""
        targets = [
            f"{field}/{slot}"
            for field in qa.uses
            for slot in FIELD_DIGITS[field]
            if not (field in TEMPERATURES and slot == "d0")
        ]
        target = targets[int(rng.integers(len(targets)))]
        background = np.asarray(image[0, 0], dtype=np.uint8)
        return self._paint(image, geometry, [f"{target}/{s}" for s in SEGMENTS], background)

    @staticmethod
    def _colour_at(image: Image, level: float) -> Image:
        """A grey of the requested darkness, tinted like the background."""
        background = image[0, 0].astype(np.float64)
        luma = float(background @ np.array([0.299, 0.587, 0.114]))
        scale = (1.0 - level) * 255.0 / max(luma, 1.0)
        return np.asarray(np.clip(np.rint(background * scale), 0, 255), dtype=np.uint8)

    @staticmethod
    def _paint(image: Image, geometry: Geometry, names: list[str], colour: Image) -> Image:
        """Repaint every pixel the decoder reads for the named segments."""
        out = image.copy()
        for name in names:
            points = decoder.sample_points(geometry.regions[name])
            index, _ = decoder.footprint(points, image.shape)
            out[index[..., 0], index[..., 1]] = colour
        return out
