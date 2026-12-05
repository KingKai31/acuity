"""Publication gates G1-G4 (CONTRACTS C6)."""

import math
import re
from collections.abc import Set
from dataclasses import dataclass

from acuity.core.io import encode_png, sha256_hex
from acuity.core.types import ANSWER_TYPES, QA, Geometry, Image
from acuity.families.base import Family

_QID = re.compile(r"[A-Za-z0-9_]+")
_TIME = re.compile(r"([01]?\d|2[0-3]):[0-5]\d(:[0-5]\d)?")


@dataclass(frozen=True, slots=True)
class GateReport:
    passed: bool
    failures: tuple[str, ...]
    margin: float
    decoded_answer: str | None


def _schema_problem(family: Family, qa: QA) -> str | None:
    if not _QID.fullmatch(qa.qid):
        return f"bad qid {qa.qid!r}"
    if qa.skill not in family.skills:
        return f"unknown skill {qa.skill!r}"
    if not qa.question.strip():
        return "empty question"
    if not qa.answer.strip():
        return "empty answer"
    if qa.answer_type not in ANSWER_TYPES:
        return f"bad answer_type {qa.answer_type!r}"
    if qa.answer_type == "number":
        try:
            if not math.isfinite(float(qa.answer)):
                return "answer is not a finite number"
        except ValueError:
            return "answer is not a number"
    if qa.answer_type == "time" and not _TIME.fullmatch(qa.answer):
        return "answer is not a time"
    if qa.answer_type == "yesno" and qa.answer not in ("yes", "no"):
        return "answer is not yes/no"
    return None


def run_gates(
    family: Family,
    image: Image,
    geometry: Geometry,
    qa: QA,
    seen_hashes: Set[str],
) -> GateReport:
    failures: list[str] = []
    problem = _schema_problem(family, qa)
    if problem:
        failures.append(f"G1: {problem}")
    decoded = family.decode(image, geometry)
    answer = family.answer_from_decoded(decoded, qa)
    if answer is None or (answer != qa.answer and answer not in qa.aliases):
        failures.append(f"G2: decoded {answer!r} != {qa.answer!r}")
    # A QA that declares no uses is held to every decoded field.
    keys = qa.uses or tuple(decoded.margins)
    margin = float(min((decoded.margins.get(k, 0.0) for k in keys), default=0.0))
    if not margin >= family.legibility_margin:
        failures.append(f"G3: margin {margin:.3f} < {family.legibility_margin}")
    if sha256_hex(encode_png(image)) in seen_hashes:
        failures.append("G4: duplicate image")
    return GateReport(not failures, tuple(failures), margin, answer)
