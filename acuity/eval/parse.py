"""Answer normalisation, abstain detection and classification."""

from __future__ import annotations

import re
from collections.abc import Iterable

CLASSES = ("correct", "abstain", "wrong", "parse_fail", "api_error")

_ABSTAIN = re.compile(
    r"\b(?:can\s*not|can'?t|cannot|unable\s+to)\s+(?:be\s+)?read"
    r"|\bnot\s+legible\b|\billegible\b|\bunreadable\b",
    re.IGNORECASE,
)
_NUMBER = re.compile(r"[-+]?\d+(?:[.,]\d+)?")
_TIME = re.compile(r"(?<!\d)(\d{1,2}):(\d{2})(?::\d{2})?(?!\d)")
_WORD = re.compile(r"[a-z]+")
_UNITS = re.compile(r"[°º]")


def is_abstain(text: str) -> bool:
    return _ABSTAIN.search(text) is not None


def _places(gold: str) -> int:
    return len(gold.split(".")[1]) if "." in gold else 0


def _number(text: str, gold: str | None) -> str | None:
    match = _NUMBER.search(_UNITS.sub("", text).replace(" ", ""))
    if match is None:
        return None
    token = match.group().replace(",", ".").lstrip("+")
    whole, _, frac = token.partition(".")
    if gold is None:
        return token
    places = _places(gold)
    # Extra non-zero decimals are kept so a rounded-away error stays wrong.
    if len(frac) > places and frac[places:].strip("0"):
        return token
    frac = (frac + "0" * places)[:places]
    value = f"{whole}.{frac}" if places else whole
    return "0" if value in ("-0", "-0.0") else value


def _time(text: str) -> str | None:
    match = _TIME.search(text)
    if match is None:
        return None
    hours, minutes = int(match.group(1)), int(match.group(2))
    if hours > 23 or minutes > 59:
        return None
    return f"{hours:02d}:{minutes:02d}"


def _yesno(text: str) -> str | None:
    words = _WORD.findall(text.lower())
    if not words:
        return None
    return {"yes": "yes", "true": "yes", "no": "no", "false": "no"}.get(words[0])


def _text(text: str) -> str | None:
    value = " ".join(text.upper().split()).strip("\"'`")
    value = value.rstrip(".").strip()
    return value or None


def normalise(text: str, answer_type: str, gold: str | None = None) -> str | None:
    """Canonical form of a model reply, or None if it cannot be parsed."""
    text = text.strip()
    if answer_type == "number":
        return _number(text, gold)
    if answer_type == "time":
        return _time(text)
    if answer_type == "yesno":
        return _yesno(text)
    if answer_type == "text":
        return _text(text)
    return None


def classify(
    text: str,
    answer_type: str,
    gold: str,
    aliases: Iterable[str] = (),
    *,
    ok: bool = True,
) -> tuple[str, str | None]:
    """Return (class, parsed). Abstain wins over any parse; confident-wrong is 'wrong'."""
    if not ok:
        return "api_error", None
    if is_abstain(text):
        return "abstain", None
    parsed = normalise(text, answer_type, gold)
    if parsed is None:
        return "parse_fail", None
    accepted = {normalise(a, answer_type, a) for a in (gold, *aliases)}
    return ("correct" if parsed in accepted else "wrong"), parsed
