"""Read a run directory back and verify it.

The task store holds no geometry, so it is rebuilt from the recorded seed and knobs;
the rebuilt image, values and questions must match what is on disk.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from acuity.core import registry
from acuity.core.errors import UsageError, ValidationError
from acuity.core.generate import BuiltScene, build_scene
from acuity.core.io import read_json, read_png, sha256_hex
from acuity.core.manifest import verify_manifest
from acuity.core.schema import record_to_qa, validate_record
from acuity.core.types import Knobs
from acuity.families.base import Family
from acuity.verify.gates import run_gates


@dataclass(frozen=True, slots=True)
class StoredScene:
    built: BuiltScene  # image and qas come from disk
    image_sha256: str


def _family_of(run_dir: Path) -> Family:
    if not (run_dir / "run.json").is_file():
        raise UsageError(f"{run_dir} is not a run directory (no run.json)")
    run = read_json(run_dir / "run.json")
    if not isinstance(run, dict) or not isinstance(run.get("family"), str):
        raise ValidationError("run.json has no family")
    return registry.get(run["family"])


def _load_scene(family: Family, scene_dir: Path) -> StoredScene:
    records: list[dict[str, Any]] = [read_json(p) for p in sorted(scene_dir.glob("*.json"))]
    if not records:
        raise ValidationError(f"{scene_dir.name}: no task records")
    for record in records:
        validate_record(record)
    first = records[0]
    shared = ("scene_id", "seed", "knobs", "image_sha256", "values")
    if first["scene_id"] != scene_dir.name or any(
        r[k] != first[k] for r in records for k in shared
    ):
        raise ValidationError(f"{scene_dir.name}: inconsistent task records")
    path = scene_dir / "image.png"
    if not path.is_file() or sha256_hex(path.read_bytes()) != first["image_sha256"]:
        raise ValidationError(f"{scene_dir.name}: image missing or image_sha256 mismatch")
    built = build_scene(family, scene_dir.name, first["seed"], Knobs.from_dict(first["knobs"]))
    image = read_png(path)
    if not np.array_equal(image, built.image):
        raise ValidationError(f"{scene_dir.name}: image is not reproducible from its seed")
    if dict(built.scene.values) != first["values"]:
        raise ValidationError(f"{scene_dir.name}: values are not reproducible from the seed")
    expected = {qa.qid: qa for qa in built.qas}
    qas = [record_to_qa(r) for r in records]
    if any(expected.get(qa.qid) != qa for qa in qas):
        raise ValidationError(f"{scene_dir.name}: question/answer not reproducible")
    return StoredScene(BuiltScene(built.scene, qas, image, built.geometry), first["image_sha256"])


def load_run(run_dir: Path) -> tuple[Family, list[StoredScene]]:
    family = _family_of(run_dir)
    scene_dirs = sorted(p for p in (run_dir / "tasks").glob("*") if p.is_dir())
    return family, [_load_scene(family, p) for p in scene_dirs]


def verify_run(run_dir: Path) -> int:
    """Check manifest, schema, reproducibility and gates. Returns the number of tasks."""
    _family_of(run_dir)
    verify_manifest(run_dir)
    family, scenes = load_run(run_dir)
    seen: set[str] = set()
    count = 0
    for stored in scenes:
        built = stored.built
        for qa in built.qas:
            report = run_gates(family, built.image, built.geometry, qa, seen)
            if not report.passed:
                raise ValidationError(f"{built.scene.scene_id}-{qa.qid}: {report.failures}")
            count += 1
        seen.add(stored.image_sha256)
    if count == 0:
        raise ValidationError("run has no published tasks")
    return count
