"""Evaluate a generated run and summarise responses."""

from __future__ import annotations

import json
import logging
from collections import defaultdict
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path
from typing import Any

from acuity.core.errors import UsageError
from acuity.core.io import dumps_json, dumps_jsonl, read_json, write_bytes
from acuity.eval.cache import DEFAULT_CACHE, ask_cached
from acuity.eval.client import RawResponse, VLMClient
from acuity.eval.parse import CLASSES, classify
from acuity.eval.prompt import PROMPT_VERSION
from acuity.stats import mcnemar_exact, wilson_interval

log = logging.getLogger(__name__)

Row = dict[str, Any]


def build_row(
    *,
    task_id: str,
    family: str,
    skill: str,
    knobs: Mapping[str, float],
    model_id: str,
    answer_type: str,
    gold: str,
    aliases: Iterable[str],
    raw: RawResponse,
) -> Row:
    cls, parsed = classify(raw.text, answer_type, gold, aliases, ok=raw.status == "ok")
    return {
        "task_id": task_id,
        "family": family,
        "skill": skill,
        "knobs": dict(knobs),
        "model_id": model_id,
        "prompt_version": PROMPT_VERSION,
        "raw_text": raw.text,
        "parsed": parsed,
        "gold": gold,
        "class": cls,
        "latency_ms": raw.latency_ms,
        "attempts": raw.attempts,
        "error_type": raw.error_type,
    }


def evaluate_run(
    run_dir: Path,
    client: VLMClient,
    mode: str,
    out_dir: Path | None = None,
    cache_root: Path = DEFAULT_CACHE,
    limit: int | None = None,
) -> list[Row]:
    """Ask every task of a run; write responses.jsonl and summary.json into out_dir."""
    if not (run_dir / "tasks").is_dir():
        raise UsageError(f"{run_dir} has no tasks directory")
    out = out_dir or Path("results") / "eval" / run_dir.name / client.model_id
    rows: list[Row] = []
    for scene_dir in sorted(p for p in (run_dir / "tasks").iterdir() if p.is_dir()):
        png = (scene_dir / "image.png").read_bytes()
        for path in sorted(scene_dir.glob("*.json")):
            if limit is not None and len(rows) >= limit:
                break
            task = read_json(path)
            raw = ask_cached(client, mode, png, task["image_sha256"], task["question"], cache_root)
            rows.append(
                build_row(
                    task_id=task["task_id"],
                    family=task["family"],
                    skill=task["skill"],
                    knobs=task["knobs"],
                    model_id=client.model_id,
                    answer_type=task["answer_type"],
                    gold=task["answer"],
                    aliases=task["aliases"],
                    raw=raw,
                )
            )
    write_bytes(out / "responses.jsonl", dumps_jsonl(rows))
    write_bytes(out / "summary.json", dumps_json(summarise(rows, client.model_id)))
    return rows


def _stats(rows: Sequence[Row]) -> dict[str, Any]:
    n = len(rows)
    correct = sum(r["class"] == "correct" for r in rows)
    lo, hi = wilson_interval(correct, n)
    shares = {c: sum(r["class"] == c for r in rows) / n for c in CLASSES}
    return {
        "n": n,
        "correct": correct,
        "accuracy": correct / n,
        "ci95": [lo, hi],
        "shares": shares,
        "confident_wrong_rate": shares["wrong"],
    }


def summarise(rows: Sequence[Row], model_id: str) -> dict[str, Any]:
    by_skill: dict[str, list[Row]] = defaultdict(list)
    by_knob: dict[str, dict[str, list[Row]]] = defaultdict(lambda: defaultdict(list))
    for row in rows:
        key = f"{row['family']}/{row['skill']}"
        by_skill[key].append(row)
        for knob, value in row["knobs"].items():
            by_knob[key + "|" + knob][str(value)].append(row)
    return {
        "model_id": model_id,
        "prompt_version": PROMPT_VERSION,
        "overall": _stats(rows) if rows else None,
        "by_family_skill": {k: _stats(v) for k, v in sorted(by_skill.items())},
        "by_knob": {
            k: {v: _stats(rs) for v, rs in sorted(vals.items(), key=lambda kv: float(kv[0]))}
            for k, vals in sorted(by_knob.items())
        },
    }


def load_responses(path: Path) -> list[Row]:
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line]


def compare(responses_a: Sequence[Row], responses_b: Sequence[Row]) -> dict[str, Any]:
    """Paired McNemar exact test on common task_ids. b = A right/B wrong, c = A wrong/B right."""
    a = {r["task_id"]: r["class"] == "correct" for r in responses_a}
    b = {r["task_id"]: r["class"] == "correct" for r in responses_b}
    common = sorted(a.keys() & b.keys())
    only_a = sum(a[t] and not b[t] for t in common)
    only_b = sum(b[t] and not a[t] for t in common)
    return {"n_common": len(common), "b": only_a, "c": only_b, "p": mcnemar_exact(only_a, only_b)}
