"""Gemini client, rate limiter and a fake client for tests. No other providers."""

from __future__ import annotations

import hashlib
import importlib
import logging
import os
import re
import time
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from typing import Protocol

from acuity.core.errors import UsageError
from acuity.eval.prompt import TEMPLATE

log = logging.getLogger(__name__)

RETRY_CODES = frozenset({429, 503})
KEY_ENV = "GEMINI_API_KEY"


@dataclass(frozen=True, slots=True)
class RawResponse:
    text: str
    latency_ms: int
    status: str  # "ok" | "error"
    error_type: str | None
    attempts: int
    usage: dict[str, int] = field(default_factory=dict)


class VLMClient(Protocol):
    model_id: str

    def ask(self, png_bytes: bytes, prompt: str) -> RawResponse: ...


class ApiCallError(Exception):
    """Transport failure; ``code`` is the HTTP status when known. Never carries the key."""

    def __init__(self, code: int | None, kind: str) -> None:
        super().__init__(kind)
        self.code = code
        self.kind = kind


Transport = Callable[[bytes, str], tuple[str, dict[str, int]]]


def gemini_transport(
    model_id: str, max_output_tokens: int, timeout_s: float, api_key: str | None = None
) -> Transport:
    """Build the google-genai call. The SDK is imported lazily; the key is read from env only."""
    key = api_key or os.environ.get(KEY_ENV)
    if not key:
        raise UsageError(f"{KEY_ENV} is not set")
    genai = importlib.import_module("google.genai")
    types = importlib.import_module("google.genai.types")
    api_error = importlib.import_module("google.genai.errors").APIError
    sdk = genai.Client(api_key=key, http_options=types.HttpOptions(timeout=int(timeout_s * 1000)))
    config = types.GenerateContentConfig(temperature=0, max_output_tokens=max_output_tokens)

    def call(png: bytes, prompt: str) -> tuple[str, dict[str, int]]:
        parts = [types.Part.from_bytes(data=png, mime_type="image/png"), prompt]
        try:
            result = sdk.models.generate_content(model=model_id, contents=parts, config=config)
        except api_error as exc:
            raise ApiCallError(getattr(exc, "code", None), f"http_{exc.code}") from None
        except Exception as exc:
            name = type(exc).__name__
            kind = "timeout" if "timeout" in name.lower() else name
            raise ApiCallError(None, kind) from None
        meta = getattr(result, "usage_metadata", None)
        usage = {
            k: int(v)
            for k in ("prompt_token_count", "candidates_token_count", "total_token_count")
            if isinstance(v := getattr(meta, k, None), int)
        }
        return result.text or "", usage

    return call


class GeminiClient:
    def __init__(
        self,
        model_id: str,
        *,
        min_interval_s: float = 6.0,
        max_output_tokens: int = 256,
        timeout_s: float = 60.0,
        max_retries: int = 3,
        backoff_start_s: float = 5.0,
        backoff_cap_s: float = 60.0,
        transport: Transport | None = None,
        sleep: Callable[[float], None] = time.sleep,
        clock: Callable[[], float] = time.monotonic,
    ) -> None:
        self.model_id = model_id
        self.min_interval_s = min_interval_s
        self.max_retries = max_retries
        self.backoff_start_s = backoff_start_s
        self.backoff_cap_s = backoff_cap_s
        self._max_tokens = max_output_tokens
        self._timeout_s = timeout_s
        self._transport = transport
        self._sleep = sleep
        self._clock = clock
        self._last_call: float | None = None

    def _pace(self) -> None:
        if self._last_call is not None:
            wait = self._last_call + self.min_interval_s - self._clock()
            if wait > 0:
                self._sleep(wait)
        self._last_call = self._clock()

    def ask(self, png_bytes: bytes, prompt: str) -> RawResponse:
        if self._transport is None:
            self._transport = gemini_transport(self.model_id, self._max_tokens, self._timeout_s)
        error = "unknown"
        for attempt in range(1, self.max_retries + 2):
            self._pace()
            started = self._clock()
            try:
                text, usage = self._transport(png_bytes, prompt)
            except ApiCallError as exc:
                error = exc.kind
                latency = round((self._clock() - started) * 1000)
                if exc.code in RETRY_CODES and attempt <= self.max_retries:
                    delay = min(self.backoff_start_s * 2 ** (attempt - 1), self.backoff_cap_s)
                    log.info("%s: %s, retry in %.0fs", self.model_id, error, delay)
                    self._sleep(delay)
                    continue
                return RawResponse("", latency, "error", error, attempt, {})
            latency = round((self._clock() - started) * 1000)
            return RawResponse(text, latency, "ok", None, attempt, usage)
        return RawResponse("", 0, "error", error, self.max_retries + 1, {})  # pragma: no cover


def _wrong(gold: str) -> str:
    if gold in ("yes", "no"):
        return "no" if gold == "yes" else "yes"
    if re.fullmatch(r"\d{1,2}:\d{2}", gold):
        return "23:58" if gold != "23:58" else "23:57"
    return gold + ("9" if gold[-1:].isdigit() else "X")


class FakeClient:
    """Test client; policies oracle, abstain, wrong. Gold is keyed by (image_sha, question)."""

    def __init__(
        self,
        policy: str,
        answers: Mapping[tuple[str, str], str] | None = None,
        model_id: str = "fake",
    ) -> None:
        if policy not in ("oracle", "abstain", "wrong"):
            raise UsageError(f"unknown policy {policy!r}")
        self.policy = policy
        self.model_id = model_id
        self.answers: Mapping[tuple[str, str], str] = answers or {}
        self.calls = 0

    def ask(self, png_bytes: bytes, prompt: str) -> RawResponse:
        self.calls += 1
        sha = hashlib.sha256(png_bytes).hexdigest()
        head, tail = TEMPLATE.split("{question}")
        question = prompt.removeprefix(head).removesuffix(tail)
        gold = self.answers.get((sha, question), "")
        text = {"oracle": gold, "abstain": "CANNOT READ", "wrong": _wrong(gold)}[self.policy]
        return RawResponse(text, 1, "ok", None, 1, {})
