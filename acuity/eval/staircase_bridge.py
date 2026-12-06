"""Trial function for the S5 staircase: fresh gate-passing scene per trial, one model call."""

from __future__ import annotations

import hashlib
import zlib
from collections.abc import Callable
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from acuity.core import registry
from acuity.core.generate import build_scene
from acuity.core.io import dumps_jsonl, encode_png
from acuity.core.types import QA, Knobs
from acuity.eval.cache import DEFAULT_CACHE, ask_cached
from acuity.eval.client import VLMClient
from acuity.eval.errors import LegibilityCeilingReached
from acuity.eval.runner import build_row
from acuity.verify.gates import run_gates

MAX_ALTERNATIVES = 10


@dataclass(frozen=True, slots=True)
class TrialTask:
    task_id: str
    family: str
    qa: QA
    knobs: Knobs
    png: bytes
    image_sha256: str


def _seed(root_seed: int, family: str, knob: str, i: int, j: int) -> int:
    entropy = [root_seed, zlib.crc32(family.encode()), zlib.crc32(knob.encode()), i]
    if j:
        entropy.append(j)
    return int(np.random.SeedSequence(entropy).generate_state(1)[0])


def make_trial_task(
    family_name: str, knob: str, base_knobs: Knobs, root_seed: int, value: float, i: int
) -> TrialTask:
    """Deterministic gate-passing task for trial i; raises LegibilityCeilingReached if none."""
    family = registry.get(family_name)
    knobs = Knobs.from_dict({**base_knobs.to_dict(), knob: value})
    for j in range(MAX_ALTERNATIVES + 1):
        seed = _seed(root_seed, family_name, knob, i, j)
        scene_id = f"{family_name}-{root_seed}-{knob}-{i:06d}" + (f"-{j}" if j else "")
        built = build_scene(family, scene_id, seed, knobs)
        qa = sorted(built.qas, key=lambda q: q.qid)[seed % len(built.qas)]
        if run_gates(family, built.image, built.geometry, qa, set()).passed:
            png = encode_png(built.image)
            sha = hashlib.sha256(png).hexdigest()
            return TrialTask(f"{scene_id}-{qa.qid}", family_name, qa, knobs, png, sha)
    raise LegibilityCeilingReached(value)


def make_trial_fn(
    family_name: str,
    knob: str,
    base_knobs: Knobs,
    root_seed: int,
    client: VLMClient,
    mode: str,
    *,
    responses_path: Path,
    cache_root: Path = DEFAULT_CACHE,
) -> Callable[[float, int], bool]:
    def trial(value: float, i: int) -> bool:
        task = make_trial_task(family_name, knob, base_knobs, root_seed, value, i)
        raw = ask_cached(client, mode, task.png, task.image_sha256, task.qa.question, cache_root)
        row = build_row(
            task_id=task.task_id,
            family=family_name,
            skill=task.qa.skill,
            knobs=task.knobs.to_dict(),
            model_id=client.model_id,
            answer_type=task.qa.answer_type,
            gold=task.qa.answer,
            aliases=task.qa.aliases,
            raw=raw,
        )
        row["staircase_knob"] = knob
        row["trial"] = i
        responses_path.parent.mkdir(parents=True, exist_ok=True)
        with responses_path.open("ab") as handle:
            handle.write(dumps_jsonl([row]))
        return bool(row["class"] == "correct")

    return trial
