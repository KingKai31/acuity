"""Task record build and validate, schema_version 1.0 (CONTRACTS C8)."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from acuity.core.errors import KnobError, SchemaError
from acuity.core.types import ANSWER_TYPES, KNOB_NAMES, QA, Knobs, Scene

SCHEMA_VERSION = "1.0"

_FIELDS: dict[str, type] = {
    "schema_version": str,
    "task_id": str,
    "family": str,
    "family_version": str,
    "scene_id": str,
    "seed": int,
    "knobs": dict,
    "image": str,
    "image_sha256": str,
    "question": str,
    "answer": str,
    "answer_type": str,
    "aliases": list,
    "skill": str,
    "uses": list,
    "values": dict,
    "gates": dict,
}


def build_record(
    scene: Scene,
    qa: QA,
    knobs: Knobs,
    image_sha256: str,
    margin: float,
    decoded_answer: str | None,
) -> dict[str, Any]:
    record: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "task_id": f"{scene.scene_id}-{qa.qid}",
        "family": scene.family,
        "family_version": scene.family_version,
        "scene_id": scene.scene_id,
        "seed": scene.seed,
        "knobs": knobs.to_dict(),
        "image": "image.png",
        "image_sha256": image_sha256,
        "question": qa.question,
        "answer": qa.answer,
        "answer_type": qa.answer_type,
        "aliases": list(qa.aliases),
        "skill": qa.skill,
        "uses": list(qa.uses),
        "values": dict(scene.values),
        "gates": {"passed": True, "margin": margin, "decoded_answer": decoded_answer},
    }
    validate_record(record)
    return record


def validate_record(record: Mapping[str, Any]) -> None:
    if not isinstance(record, Mapping) or set(record) != set(_FIELDS):
        raise SchemaError(f"record keys must be exactly {sorted(_FIELDS)}")
    for key, kind in _FIELDS.items():
        if not isinstance(record[key], kind):
            raise SchemaError(f"{key} must be {kind.__name__}")
    task_id = record["task_id"]
    if record["schema_version"] != SCHEMA_VERSION:
        raise SchemaError(f"{task_id}: unsupported schema_version")
    if not task_id.startswith(record["scene_id"] + "-"):
        raise SchemaError(f"{task_id}: task_id does not match scene_id")
    if record["image"] != "image.png":
        raise SchemaError(f"{task_id}: image must be image.png")
    if record["answer_type"] not in ANSWER_TYPES:
        raise SchemaError(f"{task_id}: bad answer_type")
    if set(record["knobs"]) != set(KNOB_NAMES):
        raise SchemaError(f"{task_id}: knobs must list {KNOB_NAMES}")
    try:
        Knobs.from_dict(record["knobs"])
    except KnobError as exc:
        raise SchemaError(f"{task_id}: {exc}") from exc
    if set(record["gates"]) != {"passed", "margin", "decoded_answer"}:
        raise SchemaError(f"{task_id}: bad gates block")


def record_to_qa(record: Mapping[str, Any]) -> QA:
    return QA(
        qid=record["task_id"][len(record["scene_id"]) + 1 :],
        skill=record["skill"],
        question=record["question"],
        answer=record["answer"],
        answer_type=record["answer_type"],
        aliases=tuple(record["aliases"]),
        uses=tuple(record["uses"]),
    )
