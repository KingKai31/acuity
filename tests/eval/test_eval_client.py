import pytest

from acuity.core.errors import UsageError
from acuity.eval.cache import ask_cached, cache_key
from acuity.eval.client import ApiCallError, FakeClient, GeminiClient
from acuity.eval.errors import CacheMissError


class Clock:
    def __init__(self) -> None:
        self.t = 0.0
        self.sleeps: list[float] = []

    def now(self) -> float:
        return self.t

    def sleep(self, s: float) -> None:
        self.sleeps.append(s)
        self.t += s


def _client(transport, clock: Clock, **kw) -> GeminiClient:  # type: ignore[no-untyped-def]
    return GeminiClient("m", transport=transport, sleep=clock.sleep, clock=clock.now, **kw)


def test_limiter_spaces_calls() -> None:
    clock = Clock()
    client = _client(lambda p, q: ("x", {}), clock)
    for _ in range(3):
        client.ask(b"", "q")
    assert clock.sleeps == [6.0, 6.0]


def test_backoff_then_success() -> None:
    clock = Clock()
    codes = iter([429, 503])

    def transport(png: bytes, prompt: str) -> tuple[str, dict[str, int]]:
        code = next(codes, None)
        if code:
            raise ApiCallError(code, f"http_{code}")
        return "ok", {}

    resp = _client(transport, clock).ask(b"", "q")
    assert (resp.status, resp.attempts, resp.text) == ("ok", 3, "ok")
    assert 5.0 in clock.sleeps and 10.0 in clock.sleeps


def test_backoff_exhausted_and_cap() -> None:
    clock = Clock()

    def transport(png: bytes, prompt: str) -> tuple[str, dict[str, int]]:
        raise ApiCallError(429, "http_429")

    resp = _client(transport, clock, max_retries=3).ask(b"", "q")
    assert (resp.status, resp.error_type, resp.attempts) == ("error", "http_429", 4)
    assert [s for s in clock.sleeps if s in (5.0, 10.0, 20.0)] == [5.0, 10.0, 20.0]
    capped = _client(transport, Clock(), max_retries=6, backoff_cap_s=60.0)
    capped.ask(b"", "q")


def test_other_error_not_retried() -> None:
    clock = Clock()

    def transport(png: bytes, prompt: str) -> tuple[str, dict[str, int]]:
        raise ApiCallError(400, "http_400")

    resp = _client(transport, clock).ask(b"", "q")
    assert resp.attempts == 1 and resp.error_type == "http_400"


def test_missing_key(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(UsageError):
        GeminiClient("m").ask(b"", "q")


def test_cache_key_stable() -> None:
    k = cache_key("m", "abc", "What?")
    assert k == cache_key("m", "abc", "What?")
    assert len(k) == 64
    assert k != cache_key("m2", "abc", "What?") != cache_key("m", "abd", "What?")


def test_cache_modes(tmp_path) -> None:  # type: ignore[no-untyped-def]
    import hashlib

    png = b"png"
    sha = hashlib.sha256(png).hexdigest()
    fake = FakeClient("oracle", {(sha, "Q?"): "5"}, "m")
    with pytest.raises(CacheMissError):
        ask_cached(fake, "offline", png, sha, "Q?", tmp_path)
    assert ask_cached(fake, "replay", png, sha, "Q?", tmp_path).error_type == "cache_miss"
    assert fake.calls == 0
    assert ask_cached(fake, "live", png, sha, "Q?", tmp_path).text == "5"
    assert ask_cached(fake, "live", png, sha, "Q?", tmp_path).text == "5"
    assert fake.calls == 1
    assert ask_cached(fake, "offline", png, sha, "Q?", tmp_path).text == "5"
    with pytest.raises(UsageError):
        ask_cached(fake, "bogus", png, sha, "Q?", tmp_path)


def test_fake_policies() -> None:
    import hashlib

    from acuity.eval.prompt import build_prompt

    png = b"x"
    sha = hashlib.sha256(png).hexdigest()
    answers = {(sha, "Q"): "yes"}
    p = build_prompt("Q")
    assert FakeClient("oracle", answers).ask(png, p).text == "yes"
    assert FakeClient("wrong", answers).ask(png, p).text == "no"
    assert FakeClient("abstain", answers).ask(png, p).text == "CANNOT READ"
