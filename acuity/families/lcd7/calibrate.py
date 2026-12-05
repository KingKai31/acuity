"""Margin calibration data: decode outcomes over scenes drawn across the knob ranges."""

import numpy as np

from acuity.core.generate import build_scene
from acuity.core.rng import make_scene_id, scene_seed
from acuity.core.types import KNOB_SPECS, Knobs
from acuity.families.lcd7.family import Lcd7Family
from acuity.families.lcd7.render import FIELDS

ROOT_SEED = 2026


def sample_knobs(rng: np.random.Generator) -> Knobs:
    """Uniform per knob over its KNOB_SPECS range (log-uniform where log_scale)."""
    values: dict[str, float] = {}
    for name, spec in KNOB_SPECS.items():
        if spec.log_scale:
            values[name] = float(np.exp(rng.uniform(np.log(spec.lo), np.log(spec.hi))))
        else:
            values[name] = float(rng.uniform(spec.lo, spec.hi))
    return Knobs(**values)


def collect(n: int, root_seed: int = ROOT_SEED) -> list[tuple[str, float, bool]]:
    """(field, margin, correct) for every field that produced a reading."""
    family = Lcd7Family()
    knob_rng = np.random.default_rng(root_seed)
    rows: list[tuple[str, float, bool]] = []
    for index in range(n):
        seed = scene_seed(root_seed, family.name, index)
        scene_id = make_scene_id(family.name, root_seed, index)
        built = build_scene(family, scene_id, seed, sample_knobs(knob_rng))
        decoded = family.decode(built.image, built.geometry)
        for field in FIELDS:
            if field in decoded.fields:
                correct = decoded.fields[field] == built.scene.values[field]
                rows.append((field, decoded.margins[field], correct))
    return rows
