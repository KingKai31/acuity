"""Markdown summary of results/ (eval summaries and staircase outputs)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from acuity.core.errors import UsageError


def _fmt(x: Any) -> str:
    return f"{x:.3f}" if isinstance(x, float) else str(x)


def build_report(results: Path) -> str:
    if not results.is_dir():
        raise UsageError(f"{results} is not a directory")
    lines = ["# ACUITY results", ""]
    summaries = sorted(results.rglob("summary.json"))
    if summaries:
        lines += [
            "## Evaluation runs",
            "",
            "| run | model | n | accuracy | 95% CI | wrong | abstain |",
            "|---|---|---|---|---|---|---|",
        ]
        for path in summaries:
            data = json.loads(path.read_text(encoding="utf-8"))
            overall = data.get("overall")
            if not overall:
                continue
            lo, hi = overall["ci95"]
            shares = overall["shares"]
            run = path.parent.relative_to(results).as_posix()
            lines.append(
                f"| {run} | {data['model_id']} | {overall['n']} | {_fmt(overall['accuracy'])} "
                f"| {lo:.3f}-{hi:.3f} | {_fmt(shares['wrong'])} | {_fmt(shares['abstain'])} |"
            )
        lines.append("")
    stairs = sorted(results.rglob("staircase_*.json"))
    if stairs:
        lines += [
            "## Staircases",
            "",
            "| file | family | knob | model | trials | reversals | estimate | floor | ceiling |",
            "|---|---|---|---|---|---|---|---|---|",
        ]
        for path in stairs:
            d = json.loads(path.read_text(encoding="utf-8"))
            est = "n/a" if d["estimate_value"] is None else _fmt(d["estimate_value"])
            lines.append(
                f"| {path.relative_to(results).as_posix()} | {d['family']} | {d['knob']} "
                f"| {d['model_id']} | {d['n_trials']} | {d['n_reversals']} "
                f"| {est} | {d['floor_hit']} | {d['ceiling_hit']} ({d['stopped_reason']}) |"
            )
        lines.append("")
    if not summaries and not stairs:
        lines.append("No results found.")
    return "\n".join(lines) + "\n"
