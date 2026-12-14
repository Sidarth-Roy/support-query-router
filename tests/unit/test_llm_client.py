"""Offline tests for the LLM helpers: key loader, cache, HTTP retries, Groq client, batching."""

import json
from pathlib import Path
from typing import Any

import httpx
import pytest

from support_query_router.llm import batch, http
from support_query_router.llm.cache import DiskCache
from support_query_router.llm.groq import GROQ_URL, GroqClient
from support_query_router.llm.keys import MissingKey, api_key


def test_api_key_prefers_environment(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("FAKE_KEY=from-file\n", encoding="utf-8")
    monkeypatch.setenv("FAKE_KEY", "from-env")
    assert api_key("FAKE_KEY", env) == "from-env"


def test_api_key_reads_env_file(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    env = tmp_path / ".env"
    env.write_text("# comment\nOTHER=x\nexport FAKE_KEY='from-file'\r\n", encoding="utf-8")
    monkeypatch.setenv("FAKE_KEY", "changeme")
    assert api_key("FAKE_KEY", env) == "from-file"


def test_api_key_missing_names_the_key_only(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    monkeypatch.delenv("FAKE_KEY", raising=False)
    (tmp_path / ".env").write_text("FAKE_KEY=changeme\n", encoding="utf-8")
    with pytest.raises(MissingKey, match="FAKE_KEY"):
        api_key("FAKE_KEY", tmp_path / ".env")


def test_cache_round_trip_and_key_parts(tmp_path: Path) -> None:
    cache = DiskCache(tmp_path)
    assert cache.get("m", "v1", "hello") is None
    cache.put("m", "v1", "hello", {"topic": "TOP_UP"})
    assert cache.get("m", "v1", "hello") == {"topic": "TOP_UP"}
    assert cache.get("m", "v2", "hello") is None  # prompt version is part of the key
    assert cache.get("other", "v1", "hello") is None  # so is the model
    assert cache.size() == 1
    stored = next(tmp_path.glob("*/*.json")).read_text(encoding="utf-8")
    assert "hello" not in stored  # only the text hash is kept
    assert DiskCache(tmp_path / "none").size() == 0


class Clock:
    def __init__(self) -> None:
        self.now = 0.0
        self.sleeps: list[float] = []

    def __call__(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


def _client(responses: list[Any]) -> tuple[httpx.Client, list[httpx.Request]]:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        item = responses.pop(0)
        if isinstance(item, Exception):
            raise item
        return item  # type: ignore[no-any-return]

    return httpx.Client(transport=httpx.MockTransport(handler)), seen


def _post(client: httpx.Client, clock: Clock, deadline: float = 3.0, retries: int = 1) -> Any:
    return http.post_json(client, "https://x.test", {}, {}, deadline, retries, clock.sleep, clock)


def test_post_json_retries_once_after_5xx() -> None:
    client, seen = _client([httpx.Response(503), httpx.Response(200, json={})])
    clock = Clock()
    assert _post(client, clock).status_code == 200
    assert len(seen) == 2 and clock.sleeps == [0.5]


def test_post_json_obeys_retry_after() -> None:
    client, _ = _client([httpx.Response(429, headers={"retry-after": "2"}), httpx.Response(200)])
    clock = Clock()
    _post(client, clock, deadline=10)
    assert clock.sleeps == [2.0]


def test_post_json_fails_fast_when_retry_after_exceeds_deadline() -> None:
    client, seen = _client([httpx.Response(429, headers={"retry-after": "30"})])
    clock = Clock()
    with pytest.raises(http.LlmError, match="429"):
        _post(client, clock)
    assert len(seen) == 1 and clock.sleeps == []


def test_post_json_gives_up_after_the_retry() -> None:
    req = httpx.Request("POST", "https://x.test")
    client, seen = _client(
        [httpx.ReadTimeout("slow", request=req), httpx.ConnectError("down", request=req)]
    )
    with pytest.raises(http.LlmError, match="transport error"):
        _post(client, Clock())
    assert len(seen) == 2


def test_post_json_does_not_retry_client_errors() -> None:
    client, seen = _client(
        [
            httpx.Response(
                400,
                json={
                    "error": {"code": "json_validate_failed", "message": "echoes the user query"}
                },
            )
        ]
    )
    with pytest.raises(http.LlmError, match="HTTP 400 \\(json_validate_failed\\)") as err:
        _post(client, Clock())
    assert "user query" not in str(err.value)  # provider messages can echo the query
    assert len(seen) == 1


def test_post_json_zero_deadline() -> None:
    client, seen = _client([])
    with pytest.raises(http.LlmError, match="deadline"):
        _post(client, Clock(), deadline=0)
    assert seen == []


def test_retry_after_parsing() -> None:
    assert http.retry_after(httpx.Response(429, headers={"retry-after": "1.5"})) == 1.5
    assert http.retry_after(httpx.Response(429, headers={"retry-after": "soon"})) is None
    assert http.retry_after(httpx.Response(429)) is None


def _chat(content: str, **headers: str) -> httpx.Response:
    body = {"choices": [{"message": {"content": content}}], "usage": {"total_tokens": 42}}
    return httpx.Response(200, json=body, headers=headers)


def test_groq_request_body_and_reply() -> None:
    client, seen = _client([_chat('{"answers": []}', **{"x-ratelimit-remaining-requests": "7"})])
    reply = GroqClient("secret", client).chat_json("m", "sys", "user", {"type": "object"}, 3.0)
    assert reply.data == {"answers": []}
    assert reply.total_tokens == 42 and reply.remaining_requests == 7
    request = seen[0]
    assert str(request.url) == GROQ_URL
    assert request.headers["authorization"] == "Bearer secret"
    body = json.loads(request.content)
    assert body["temperature"] == 0
    assert body["response_format"]["type"] == "json_schema"
    assert body["response_format"]["json_schema"]["strict"] is True
    assert [m["role"] for m in body["messages"]] == ["system", "user"]


@pytest.mark.parametrize("content", ["not json", "[1, 2]"])
def test_groq_malformed_reply(content: str) -> None:
    client, _ = _client([_chat(content)])
    with pytest.raises(http.LlmError):
        GroqClient("k", client).chat_json("m", "s", "u", {}, 3.0)


def test_numbered_keeps_one_query_per_line() -> None:
    assert batch.numbered(["a", 'two\nlines "q"']) == '1: "a"\n2: "two\\nlines \\"q\\""'


def test_answers_schema_is_strict() -> None:
    schema = batch.answers_schema({"topic": {"type": "string"}})
    item = schema["properties"]["answers"]["items"]
    assert item["required"] == ["id", "topic"]
    assert item["additionalProperties"] is False and schema["additionalProperties"] is False


def test_by_id_drops_bad_ids() -> None:
    data = {"answers": [{"id": 2, "t": "b"}, {"id": 2, "t": "x"}, {"id": 9}, "junk", {"t": 1}]}
    assert batch.by_id(data, 3) == [None, {"t": "b"}, None]


def test_cached_answers_only_asks_for_missing(tmp_path: Path) -> None:
    cache = DiskCache(tmp_path)
    cache.put("m", "v", "a", {"t": "cached"})
    asked: list[list[str]] = []

    def ask(texts: Any) -> dict[str, Any]:
        asked.append(list(texts))
        return {"answers": [{"id": 1, "t": "fresh"}]}  # answers "b" only, skips "c"

    out = batch.cached_answers(["a", "b", "c", "b"], cache, "m", "v", ask)
    assert asked == [["b", "c"]]
    assert out == [{"t": "cached"}, {"t": "fresh"}, None, {"t": "fresh"}]
    assert batch.cached_answers(["a", "b"], cache, "m", "v", ask) == out[:2]
    assert len(asked) == 1  # a rerun makes no call


def test_cache_treats_a_partial_file_as_a_miss(tmp_path: Path) -> None:
    cache = DiskCache(tmp_path)
    cache.put("m", "v1", "q", {"topic": "ACCOUNT", "confidence": 0.9})
    path = next(tmp_path.glob("*/*.json"))
    path.write_text('{"answer": {"top', encoding="utf-8")
    assert cache.get("m", "v1", "q") is None
    assert not list(tmp_path.glob("*/*.tmp"))


def test_by_id_rejects_bool_ids() -> None:
    assert batch.by_id({"answers": [{"id": True, "topic": "ACCOUNT"}]}, 1) == [None]


def test_post_json_enforces_a_wall_clock_deadline() -> None:
    import time as _time

    class Slow:
        def post(self, *args: object, **kwargs: object) -> httpx.Response:
            _time.sleep(1.0)
            return httpx.Response(200, json={})

    start = _time.monotonic()
    with pytest.raises(http.LlmError):
        http.post_json(Slow(), "https://x", {}, {}, deadline_s=0.2, retries=0)  # type: ignore[arg-type]
    assert _time.monotonic() - start < 0.8
