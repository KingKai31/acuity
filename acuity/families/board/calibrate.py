"""Reproduce the legibility calibration: python -m acuity.families.board.calibrate."""

import math
from pathlib import Path

import numpy as np

from acuity.core.generate import build_scene
from acuity.core.io import write_bytes
from acuity.core.types import KNOB_SPECS, Knobs
from acuity.families.board import FAMILY
from acuity.families.board.decode import field_keys

N_SCENES = 500
SEED = 20261205
REPORT = Path(__file__).resolve().parents[3] / "samples" / "board" / "legibility_calibration.md"


def calibrate() -> str:
    rng = np.random.default_rng(SEED)
    right: list[float] = []
    wrong: list[float] = []
    for index in range(N_SCENES):
        knobs = {
            name: float(np.exp(rng.uniform(np.log(s.lo), np.log(s.hi))))
            if s.log_scale
            else float(rng.uniform(s.lo, s.hi))
            for name, s in KNOB_SPECS.items()
        }
        built = build_scene(FAMILY, f"board-cal-{index:06d}", 10_000 + index, Knobs(**knobs))
        decoded = FAMILY.decode(built.image, built.geometry)
        for key, _ in field_keys():
            correct = decoded.fields.get(key) == built.scene.values[key]
            (right if correct else wrong).append(decoded.margins[key])
    good, bad = np.array(right), np.array(wrong)
    safe = float(good[good > bad.max()].min())
    threshold = math.ceil(safe * 1.5 * 1e4) / 1e4
    quantiles = (0, 5, 25, 50, 75, 95, 99, 100)
    rows = [
        f"| {name} | {len(m)} | "
        + " | ".join(f"{v:.4f}" for v in np.percentile(m, quantiles))
        + " |"
        for name, m in (("correct", good), ("incorrect", bad))
    ]
    lines = [
        "# Board legibility calibration",
        "",
        f"{N_SCENES} scenes, knobs uniform over KNOB_SPECS (log-uniform where log_scale), "
        f"rng seed {SEED}, scene seeds 10000+i. Unit: one field (6 rows x 4 columns).",
        "Reproduce: `python -m acuity.families.board.calibrate`.",
        "",
        "| margin | n | " + " | ".join(f"p{q}" for q in quantiles) + " |",
        "|---" * (len(quantiles) + 2) + "|",
        *rows,
        "",
        f"- Largest incorrect margin: {bad.max():.5f}",
        f"- Smallest margin with 100% decode accuracy at or above it: {safe:.5f}",
        f"- legibility_margin = that x 1.5, rounded up: **{threshold}**",
        f"- Correct fields at or above it: {(good >= threshold).mean():.1%}; "
        f"incorrect: {(bad >= threshold).mean():.1%}",
        "",
        "The closest clean glyph pair (O/Q) scores a margin near 0.034, so the threshold must",
        "stay below that. Two decoder choices make this possible:",
        "",
        "- Templates are blurred by the best-fitting sigma from a fixed bank.",
        "- A cell whose winning score is below 0.9 gets margin 0.",
        "",
        "With sharp templates and no score floor, the same rule gave 0.47 and rejected every task.",
    ]
    return "\n".join(lines) + "\n"


if __name__ == "__main__":
    write_bytes(REPORT, calibrate().encode())
