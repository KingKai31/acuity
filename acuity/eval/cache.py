"""On-disk response cache. Modes: live (call on miss), replay (never call), offline (raise)."""

from __future__ import annotations

import hashlib
import json
from dataclasses import asdict
from pathlib import Path

from acuity.core.errors import UsageError
from acuity.eval.client import RawResponse, VLMClient
from acuity.eval.errors import CacheMissError
from acuity.eval.prompt import PROMPT_VERSION, build_prompt

MODES = ("live", "replay", "offline")
DEFAULT_CACHE = Path("results") / "raw_cache"


def cache_key(model_id: str, image_sha256: str, question: str) -> str:
    raw = f"{model_id}|{PROMPT_VERSION}|{image_sha256}|{question}"
    return hashlib.sha256(raw.encode("utf-8")).hexdigest()


def ask_cached(
    client: VLMClient,
    mode: str,
    png: bytes,
    image_sha256: str,
    question: str,
    cache_root: Path = DEFAULT_CACHE,
) -> RawResponse:
    if mode not in MODES:
        raise UsageError(f"mode must be one of {MODES}, got {mode!r}")
    path = (
        cache_root / client.model_id / f"{cache_key(client.model_id, image_sha256, question)}.json"
    )
    if path.is_file():
        return RawResponse(**json.loads(path.read_text(encoding="utf-8")))
    if mode == "offline":
        raise CacheMissError(f"cache miss for {client.model_id} {image_sha256[:12]} (offline)")
    if mode == "replay":
        return RawResponse("", 0, "error", "cache_miss", 0, {})
    response = client.ask(png, build_prompt(question))
    if response.status == "ok":
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(asdict(response), sort_keys=True), encoding="utf-8")
    return response
