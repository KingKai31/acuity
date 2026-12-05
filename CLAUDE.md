# ACUITY

Python 3.12 visual task factory (Innodata AI Hackathon, Track 2). Seeded families render scenes,
degrade them (contrast, blur, tilt), and publish a question only if gates G1-G4 pass: an
independent pixel decoder must recover the answer. Mutation testing proves the gates reject
wrong answers and damaged images. Psychophysics, eval and report plug in on top.

## Contracts

Contracts are frozen: see `CONTRACTS.md` at the repo root (prompts may call it
`docs/CONTRACTS.md`). Only the plan owner changes it.

## Quality bar (C11)

`ruff check . && ruff format --check . && mypy acuity && pytest -q` all pass. Type hints
everywhere in `acuity/`. No `print()` in library code (use logging; the CLI prints). Errors raise
`AcuityError` subclasses with clear messages. No network access in tests or selftest.

Python 3.12 is required. Without it on the host, run the checks in a container:

    docker run --rm -v "${PWD}:/src" -w /src python:3.12-slim-bookworm sh -c \
      "pip install -q -r requirements-dev.txt && ruff check . && mypy acuity && pytest -q"

## Session rules

- One task per session; edit only your owned paths.
- Shared-file changes go in HANDOFF REQUESTS, not in the file.
- No AI attribution in commits.
- Never print or commit secrets.
- No network in tests.

## Plug-in points

- Family: subpackage `acuity/families/<name>/` exposing `FAMILY` (an instance).
- Selftest: `selftest_hook() -> tuple[bool, str]` in `acuity.families.*`,
  `acuity.psychophysics` or `acuity.eval`.
- The degrade background colour is the clean render's top-left pixel: keep a margin, including
  room for tilt (content near the left edge grows up to ~1.8x at 60 degrees).

## HANDOFF format

    HANDOFF <session id>
    DONE: <what was delivered>
    VALIDATION: <check: result, one per line>
    DEVIATIONS/OPEN ISSUES: <or "none">
    HANDOFF REQUESTS: <shared-file changes needed, or "none">
    COMMIT: <hash>
