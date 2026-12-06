"""CLI (CONTRACTS C9). Exit codes: 0 ok, 1 validation, 2 usage, 3 runtime."""

from __future__ import annotations

import argparse
import json
import logging
import math
import sys
from collections.abc import Sequence
from pathlib import Path
from typing import Any

from acuity.core.errors import AcuityError, UsageError, ValidationError
from acuity.core.generate import generate_run
from acuity.core.io import dumps_json
from acuity.core.selftest import run_selftest
from acuity.core.store import verify_run
from acuity.core.types import KNOB_NAMES, Knobs
from acuity.eval.cache import MODES
from acuity.report.summary import build_report
from acuity.verify.mutation import run_mutation


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="acuity")
    sub = parser.add_subparsers(dest="command", required=True)
    gen = sub.add_parser("generate")
    gen.add_argument("--family", required=True)
    gen.add_argument("--n", type=int, required=True)
    gen.add_argument("--seed", type=int, required=True)
    gen.add_argument("--out", type=Path, required=True)
    gen.add_argument("--knobs", help="JSON object of knob values")
    gen.add_argument("--grid", action="append", help="name=v1,v2,... (repeatable)")
    for name in ("verify", "mutate"):
        sub.add_parser(name).add_argument("run_dir", type=Path)
    sub.add_parser("selftest")
    ev = sub.add_parser("eval")
    ev.add_argument("run_dir", type=Path)
    ev.add_argument("--model", required=True)
    ev.add_argument("--mode", default="live", choices=MODES)
    ev.add_argument("--out", type=Path)
    ev.add_argument("--limit", type=int)
    ev.add_argument("--min-interval", type=float, default=6.0)
    st = sub.add_parser("staircase")
    st.add_argument("--family", required=True)
    st.add_argument("--knob", required=True)
    st.add_argument("--model", required=True)
    st.add_argument("--mode", default="live", choices=MODES)
    st.add_argument("--seed", type=int, default=2026)
    st.add_argument("--min-interval", type=float, default=6.0)
    st.add_argument("--max-trials", type=int, default=80)
    st.add_argument("--min-trials", type=int, default=60)
    st.add_argument("--out", type=Path, default=Path("results") / "staircase")
    rep = sub.add_parser("report")
    rep.add_argument("--results", type=Path, default=Path("results"))
    return parser


def _parse_knobs(text: str | None) -> Knobs:
    if text is None:
        return Knobs()
    try:
        data = json.loads(text)
    except ValueError as exc:
        raise UsageError(f"--knobs is not valid JSON: {exc}") from exc
    if not isinstance(data, dict):
        raise UsageError("--knobs must be a JSON object")
    return Knobs.from_dict(data)


def _parse_grid(items: list[str] | None) -> dict[str, list[float]] | None:
    grid: dict[str, list[float]] = {}
    for item in items or []:
        name, _, values = item.partition("=")
        if name not in KNOB_NAMES or name in grid:
            raise UsageError(f"bad or repeated --grid knob {name!r}")
        try:
            grid[name] = [float(v) for v in values.split(",")]
        except ValueError as exc:
            raise UsageError(f"bad --grid values {item!r}") from exc
    return grid or None


def _eval(args: argparse.Namespace) -> int:
    from acuity.eval.client import GeminiClient
    from acuity.eval.runner import evaluate_run

    rows = evaluate_run(
        args.run_dir,
        GeminiClient(args.model, min_interval_s=args.min_interval),
        args.mode,
        args.out,
        limit=args.limit,
    )
    correct = sum(r["class"] == "correct" for r in rows)
    print(f"evaluated={len(rows)} correct={correct}")
    return 0


def _staircase(args: argparse.Namespace) -> int:
    from acuity.eval.client import GeminiClient
    from acuity.eval.errors import LegibilityCeilingReached
    from acuity.eval.staircase_bridge import make_trial_fn
    from acuity.psychophysics.staircase import StaircaseConfig, run_staircase
    from acuity.psychophysics.units import from_u, u_bounds

    if args.knob not in KNOB_NAMES:
        raise UsageError(f"unknown knob {args.knob!r}")
    easiest, hardest = u_bounds(args.knob)
    span = hardest - easiest
    config = StaircaseConfig(
        knob=args.knob,
        start_value=from_u(args.knob, easiest + 0.25 * span),
        initial_step_u=0.2 * span,
        min_step_u=0.04 * span,
        min_trials=args.min_trials,
        max_trials=args.max_trials,
    )
    client = GeminiClient(args.model, min_interval_s=args.min_interval)
    stem = f"{args.family}_{args.knob}_{args.model}"
    responses = args.out / f"responses_{stem}.jsonl"
    responses.parent.mkdir(parents=True, exist_ok=True)
    responses.unlink(missing_ok=True)  # cache makes a rerun free; the log is rebuilt
    inner = make_trial_fn(
        args.family, args.knob, Knobs(), args.seed, client, args.mode, responses_path=responses
    )
    seen_values: list[float] = []
    seen_correct: list[bool] = []

    def trial(value: float, i: int) -> bool:
        ok = inner(value, i)
        seen_values.append(value)
        seen_correct.append(ok)
        return ok

    summary: dict[str, Any] = {
        "family": args.family,
        "knob": args.knob,
        "model_id": args.model,
        "seed": args.seed,
    }
    try:
        result = run_staircase(config, trial)
        summary |= {
            "n_reversals": len(result.reversal_indices),
            "estimate_value": None if math.isnan(result.estimate_value) else result.estimate_value,
            "floor_hit": result.floor_hit,
            "ceiling_hit": result.ceiling_hit,
            "stopped_reason": result.stopped_reason,
            "values": list(result.values),
            "correct": list(result.correct),
        }
    except LegibilityCeilingReached as exc:
        # Gates reject scenes beyond this value: record the partial run, no threshold.
        summary |= {
            "n_reversals": 0,
            "estimate_value": None,
            "floor_hit": False,
            "ceiling_hit": True,
            "stopped_reason": f"legibility_ceiling at {exc.value:.4g}",
            "values": seen_values,
            "correct": seen_correct,
        }
    summary["n_trials"] = len(summary["values"])
    out = args.out / f"staircase_{stem}.json"
    out.write_bytes(dumps_json(summary))
    print(f"{summary['stopped_reason']} trials={summary['n_trials']} -> {out}")
    return 0


def _run(args: argparse.Namespace) -> int:
    if args.command == "generate":
        result = generate_run(
            args.family,
            args.n,
            args.seed,
            args.out,
            _parse_knobs(args.knobs),
            _parse_grid(args.grid),
        )
        print(f"published={result.published} rejected={result.rejected}")
        print(f"MANIFEST_SHA256={result.manifest_sha256}")
        return 0 if result.published else 1
    if args.command == "verify":
        print(f"verified {verify_run(args.run_dir)} tasks")
        return 0
    if args.command == "mutate":
        report = run_mutation(args.run_dir)
        for kind, stats in report.kinds.items():
            print(f"{kind}: {stats.killed}/{stats.total} killed")
        return 0 if report.all_killed else 1
    if args.command == "eval":
        return _eval(args)
    if args.command == "staircase":
        return _staircase(args)
    if args.command == "report":
        print(build_report(args.results), end="")
        return 0
    messages, reason = run_selftest()
    for message in messages:
        print(message)
    print(f"ACUITY SELFTEST: FAIL ({reason})" if reason else "ACUITY SELFTEST: PASS")
    return 1 if reason else 0


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    args, extra = _parser().parse_known_args(argv)
    if extra:
        print(f"error: unrecognized arguments: {' '.join(extra)}", file=sys.stderr)
        return 2
    try:
        return _run(args)
    except UsageError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 2
    except ValidationError as exc:
        print(f"validation failed: {exc}", file=sys.stderr)
        return 1
    except AcuityError as exc:
        print(f"error: {exc}", file=sys.stderr)
        return 3
    except Exception as exc:
        print(f"runtime error: {type(exc).__name__}: {exc}", file=sys.stderr)
        return 3


if __name__ == "__main__":
    sys.exit(main())
