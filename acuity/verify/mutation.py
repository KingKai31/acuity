"""Generic mutation runner and reports (CONTRACTS C7)."""

from __future__ import annotations

import re
import zlib
from dataclasses import asdict, dataclass, field, replace
from decimal import Decimal, InvalidOperation
from pathlib import Path

from acuity.core.errors import ValidationError
from acuity.core.io import dumps_json, write_bytes
from acuity.core.rng import rng_for
from acuity.core.store import load_run
from acuity.core.types import QA, Mutant
from acuity.verify.gates import run_gates


@dataclass(slots=True)
class KindStats:
    total: int = 0
    killed: int = 0
    kill_rate: float = 0.0
    survivors: list[str] = field(default_factory=list)


@dataclass(frozen=True, slots=True)
class MutationReport:
    n_tasks: int
    kinds: dict[str, KindStats]

    @property
    def all_killed(self) -> bool:
        return bool(self.kinds) and all(s.killed == s.total for s in self.kinds.values())


def perturb(qa: QA, up: bool) -> str | None:
    """Numeric +-1 in the last digit, time +-1 minute, yes<->no; None for text."""
    if qa.answer_type == "yesno":
        return "no" if qa.answer == "yes" else "yes"
    if qa.answer_type == "number":
        try:
            value = Decimal(qa.answer)
        except InvalidOperation:
            return None
        exponent = value.as_tuple().exponent
        if not isinstance(exponent, int):
            return None
        step = Decimal(1).scaleb(exponent)
        if not up and 0 <= value < step:
            up = True
        return format(value + step if up else value - step, "f")
    if qa.answer_type == "time":
        match = re.fullmatch(r"(\d{1,2}):(\d{2})(:\d{2})?", qa.answer)
        if not match:
            return None
        hours = match[1]
        total = (int(hours) * 60 + int(match[2]) + (1 if up else -1)) % (24 * 60)
        return f"{total // 60:0{len(hours)}d}:{total % 60:02d}{match[3] or ''}"
    return None


def run_mutation(run_dir: Path) -> MutationReport:
    family, stored = load_run(run_dir)
    answers: dict[str, list[str]] = {}
    for scene in stored:
        for qa in scene.built.qas:
            answers.setdefault(qa.skill, []).append(qa.answer)
    kinds: dict[str, KindStats] = {}
    position: dict[str, int] = {}
    n_tasks = 0
    for scene in stored:
        built = scene.built
        for qa in built.qas:
            task_id = f"{built.scene.scene_id}-{qa.qid}"
            n_tasks += 1
            rng = rng_for(zlib.crc32(task_id.encode()))
            mutants: list[Mutant] = []
            pool = answers[qa.skill]
            start = position.get(qa.skill, 0)
            position[qa.skill] = start + 1
            accepted = {qa.answer, *qa.aliases}
            other = next((a for a in pool[start + 1 :] + pool[:start] if a not in accepted), None)
            if other is not None:
                claim = replace(qa, answer=other, aliases=())
                mutants.append(Mutant("claim_other_answer", claim, None, None))
            wrong = perturb(qa, bool(rng.integers(2)))
            if wrong is not None:
                claim = replace(qa, answer=wrong, aliases=())
                mutants.append(Mutant("claim_perturbed", claim, None, None))
            mutants += family.mutants(built.scene, built.image.copy(), built.geometry, qa, rng)
            for mutant in mutants:
                report = run_gates(
                    family,
                    built.image if mutant.image is None else mutant.image,
                    mutant.geometry or built.geometry,
                    mutant.qa,
                    set(),
                )
                stats = kinds.setdefault(mutant.kind, KindStats())
                stats.total += 1
                if any(f.startswith(("G2", "G3")) for f in report.failures):
                    stats.killed += 1
                else:
                    stats.survivors.append(task_id)
    if n_tasks == 0:
        raise ValidationError("run has no published tasks to mutate")
    for stats in kinds.values():
        stats.kill_rate = stats.killed / stats.total
    result = MutationReport(n_tasks, dict(sorted(kinds.items())))
    _write_reports(run_dir, result)
    return result


def _write_reports(run_dir: Path, report: MutationReport) -> None:
    payload = {
        "n_tasks": report.n_tasks,
        "kinds": {k: asdict(s) for k, s in report.kinds.items()},
    }
    write_bytes(run_dir / "mutation_report.json", dumps_json(payload))
    lines = [
        "# Mutation report",
        "",
        f"Tasks: {report.n_tasks}",
        "",
        "| kind | total | killed | kill_rate | survivors |",
        "|---|---|---|---|---|",
    ]
    lines += [
        f"| {k} | {s.total} | {s.killed} | {s.kill_rate:.4f} | {', '.join(s.survivors) or '-'} |"
        for k, s in report.kinds.items()
    ]
    write_bytes(run_dir / "mutation_report.md", ("\n".join(lines) + "\n").encode())
