"""Scene construction and run generation."""

from __future__ import annotations

import itertools
import logging
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

from acuity import __version__
from acuity.core import registry
from acuity.core.errors import UsageError, ValidationError
from acuity.core.io import dumps_json, dumps_jsonl, encode_png, sha256_hex, write_bytes
from acuity.core.manifest import write_manifest
from acuity.core.rng import make_scene_id, rng_for, scene_seed
from acuity.core.schema import SCHEMA_VERSION, build_record
from acuity.core.types import QA, Geometry, Image, Knobs, Scene
from acuity.degrade.pipeline import apply
from acuity.families.base import Family
from acuity.verify.gates import run_gates

log = logging.getLogger(__name__)


@dataclass(frozen=True, slots=True)
class BuiltScene:
    scene: Scene
    qas: list[QA]
    image: Image
    geometry: Geometry


@dataclass(frozen=True, slots=True)
class GenerateResult:
    published: int
    rejected: int
    manifest_sha256: str


def build_scene(family: Family, scene_id: str, seed: int, knobs: Knobs) -> BuiltScene:
    """Pure function of its arguments; one rng in the order sample_scene, questions, degrade."""
    rng = rng_for(seed)
    scene = family.sample_scene(rng, scene_id, seed)
    qas = family.questions(scene, rng)
    if len({qa.qid for qa in qas}) != len(qas):
        raise ValidationError(f"{scene_id}: duplicate qid")
    clean, geometry = family.render(scene, knobs.size_px)
    # The background colour is the clean render's top-left pixel (families keep a margin).
    background = (int(clean[0, 0, 0]), int(clean[0, 0, 1]), int(clean[0, 0, 2]))
    image, geometry = apply(clean, geometry, knobs, background=background)
    return BuiltScene(scene, qas, image, geometry)


def knob_points(base: Knobs, grid: Mapping[str, Sequence[float]] | None) -> list[Knobs]:
    if not grid:
        return [base]
    names = list(grid)
    return [
        Knobs.from_dict({**base.to_dict(), **dict(zip(names, combo, strict=True))})
        for combo in itertools.product(*(grid[n] for n in names))
    ]


def generate_run(
    family_name: str,
    n: int,
    root_seed: int,
    out_dir: Path,
    knobs: Knobs | None = None,
    grid: Mapping[str, Sequence[float]] | None = None,
) -> GenerateResult:
    """Write n scenes; with a grid, scene i uses grid point i modulo the number of points."""
    if n < 1 or root_seed < 0:
        raise UsageError("need n >= 1 and seed >= 0")
    if out_dir.exists() and (not out_dir.is_dir() or any(out_dir.iterdir())):
        raise UsageError(f"output directory {out_dir} is not empty")
    family = registry.get(family_name)
    base = knobs or Knobs()
    points = knob_points(base, grid)
    started = time.perf_counter()
    (out_dir / "tasks").mkdir(parents=True, exist_ok=True)
    seen: set[str] = set()
    rejected: list[dict[str, object]] = []
    published = 0
    for index in range(n):
        point = points[index % len(points)]
        seed = scene_seed(root_seed, family.name, index)
        built = build_scene(family, make_scene_id(family.name, root_seed, index), seed, point)
        png = encode_png(built.image)
        digest = sha256_hex(png)
        scene_dir = out_dir / "tasks" / built.scene.scene_id
        wrote = False
        for qa in built.qas:
            report = run_gates(family, built.image, built.geometry, qa, seen)
            if not report.passed:
                rejected.append(
                    {
                        "task_id": f"{built.scene.scene_id}-{qa.qid}",
                        "failures": list(report.failures),
                        "margin": report.margin,
                        "knobs": point.to_dict(),
                    }
                )
                continue
            record = build_record(
                built.scene, qa, point, digest, report.margin, report.decoded_answer
            )
            write_bytes(scene_dir / f"{qa.qid}.json", dumps_json(record))
            published += 1
            wrote = True
        if wrote:
            write_bytes(scene_dir / "image.png", png)
            seen.add(digest)  # per scene: its questions share one image
    run: dict[str, object] = {
        "schema_version": SCHEMA_VERSION,
        "acuity_version": __version__,
        "root_seed": root_seed,
        "family": family.name,
        "n_scenes": n,
        "knobs_mode": "grid" if grid else "fixed",
    }
    if grid:
        run["grid"] = {k: [float(v) for v in vs] for k, vs in grid.items()}
    run["knobs"] = base.to_dict()
    write_bytes(out_dir / "run.json", dumps_json(run))
    write_bytes(out_dir / "rejected.jsonl", dumps_jsonl(rejected))
    manifest = write_manifest(out_dir)
    elapsed = time.perf_counter() - started
    write_bytes(
        out_dir / "run_log.txt",
        f"published={published} rejected={len(rejected)} seconds={elapsed:.3f}\n".encode(),
    )
    log.info("generated %d tasks in %s", published, out_dir)
    return GenerateResult(published, len(rejected), manifest)
