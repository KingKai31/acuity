"""Core value types (CONTRACTS C2)."""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import asdict, dataclass
from typing import Literal, get_args

import numpy as np
import numpy.typing as npt

from acuity.core.errors import KnobError

Image = npt.NDArray[np.uint8]

KNOB_NAMES = ("size_px", "contrast", "blur_sigma", "tilt_deg")


@dataclass(frozen=True, slots=True)
class KnobSpec:
    name: str
    lo: float
    hi: float
    harder_is_higher: bool
    log_scale: bool


KNOB_SPECS: dict[str, KnobSpec] = {
    "size_px": KnobSpec("size_px", 6.0, 64.0, harder_is_higher=False, log_scale=True),
    "contrast": KnobSpec("contrast", 0.05, 1.0, harder_is_higher=False, log_scale=True),
    "blur_sigma": KnobSpec("blur_sigma", 0.0, 6.0, harder_is_higher=True, log_scale=False),
    "tilt_deg": KnobSpec("tilt_deg", 0.0, 60.0, harder_is_higher=True, log_scale=False),
}


@dataclass(frozen=True, slots=True)
class Knobs:
    size_px: float = 32.0
    contrast: float = 1.0
    blur_sigma: float = 0.0
    tilt_deg: float = 0.0

    def __post_init__(self) -> None:
        for name in KNOB_NAMES:
            value = getattr(self, name)
            spec = KNOB_SPECS[name]
            if isinstance(value, bool) or not isinstance(value, int | float):
                raise KnobError(f"{name} must be a number, got {value!r}")
            if not math.isfinite(value) or not spec.lo <= value <= spec.hi:
                raise KnobError(f"{name}={value} outside [{spec.lo}, {spec.hi}]")
            object.__setattr__(self, name, float(value))

    def to_dict(self) -> dict[str, float]:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: Mapping[str, object]) -> Knobs:
        unknown = sorted(set(data) - set(KNOB_NAMES))
        if unknown:
            raise KnobError(f"unknown knobs: {unknown}")
        return cls(**dict(data))  # type: ignore[arg-type]  # __post_init__ checks types


Point = tuple[float, float]

IDENTITY = (1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)


@dataclass(frozen=True, slots=True)
class Geometry:
    """Layout only: must never encode an answer value.

    Coordinates are continuous image px (pixel (i, j) covers [i, i+1) x [j, j+1)).
    """

    width: int
    height: int
    regions: Mapping[str, tuple[Point, ...]]
    homography: tuple[float, ...] = IDENTITY

    def transformed(self, H: np.ndarray, width: int, height: int) -> Geometry:
        matrix = np.asarray(H, dtype=np.float64).reshape(3, 3)
        regions: dict[str, tuple[Point, ...]] = {}
        for name, polygon in self.regions.items():
            points = np.array([(x, y, 1.0) for x, y in polygon]) @ matrix.T
            regions[name] = tuple((float(x / w), float(y / w)) for x, y, w in points)
        composed = matrix @ np.array(self.homography).reshape(3, 3)
        composed /= composed[2, 2]
        return Geometry(width, height, regions, tuple(float(v) for v in composed.ravel()))


@dataclass(frozen=True, slots=True)
class Scene:
    family: str
    family_version: str
    scene_id: str
    seed: int
    values: Mapping[str, str]  # answer-bearing; never passed to decode()
    style: Mapping[str, str | float | int]


AnswerType = Literal["number", "time", "text", "yesno"]
ANSWER_TYPES: tuple[str, ...] = get_args(AnswerType)


@dataclass(frozen=True, slots=True)
class QA:
    qid: str
    skill: str
    question: str
    answer: str
    answer_type: AnswerType
    aliases: tuple[str, ...] = ()
    uses: tuple[str, ...] = ()  # keys of Scene.values the answer depends on


@dataclass(frozen=True, slots=True)
class Decoded:
    fields: Mapping[str, str]
    margins: Mapping[str, float]  # [0, 1]; 0 = ambiguous


@dataclass(frozen=True, slots=True)
class Mutant:
    kind: str
    qa: QA
    image: Image | None  # None => original image with a wrong claimed answer in qa
    geometry: Geometry | None
