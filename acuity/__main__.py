"""CLI (CONTRACTS C9). Exit codes: 0 ok, 1 validation, 2 usage, 3 runtime."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from collections.abc import Sequence
from pathlib import Path

from acuity.core.errors import AcuityError, UsageError, ValidationError
from acuity.core.generate import generate_run
from acuity.core.selftest import run_selftest
from acuity.core.store import verify_run
from acuity.core.types import KNOB_NAMES, Knobs
from acuity.verify.mutation import run_mutation

STUBS = ("eval", "staircase", "report")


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
    for name in STUBS:
        sub.add_parser(name)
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
    messages, reason = run_selftest()
    for message in messages:
        print(message)
    print(f"ACUITY SELFTEST: FAIL ({reason})" if reason else "ACUITY SELFTEST: PASS")
    return 1 if reason else 0


def main(argv: Sequence[str] | None = None) -> int:
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
    args, extra = _parser().parse_known_args(argv)
    if args.command in STUBS:
        print(f"{args.command}: not implemented", file=sys.stderr)
        return 2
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
