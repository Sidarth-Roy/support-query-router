"""LLM jury offline: Gemini client request/reply, consensus audit and the report run."""

import json
from pathlib import Path
from typing import Any

import httpx
import pandas as pd
import pytest

from support_query_router.llm import jury
from support_query_router.llm.gemini import GEMINI_URL, GeminiClient
from support_query_router.llm.groq import GroqClient
from support_query_router.llm.http import LlmError


def _gemini_reply(data: Any, thought: bool = True) -> httpx.Response:
    parts = [{"text": "thinking...", "thought": True}] if thought else []
    parts.append({"text": json.dumps(data)})
    body = {"candidates": [{"content": {"parts": parts}}], "usageMetadata": {"totalTokenCount": 9}}
    return httpx.Response(200, json=body)


def _texts(user: str) -> list[str]:
    return [json.loads(line.split(": ", 1)[1]) for line in user.splitlines()]


def test_gemini_request_body_and_reply() -> None:
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        return _gemini_reply({"answers": []})

    client = GeminiClient("secret", httpx.Client(transport=httpx.MockTransport(handler)))
    reply = client.chat_json("gemini-x", "sys", "user", {"type": "object"}, 3.0)
    assert reply.data == {"answers": []} and reply.total_tokens == 9
    request = seen[0]
    assert str(request.url) == GEMINI_URL.format(model="gemini-x")
    assert request.headers["x-goog-api-key"] == "secret"
    body = json.loads(request.content)
    assert body["systemInstruction"]["parts"][0]["text"] == "sys"
    assert body["contents"][0]["parts"][0]["text"] == "user"
    config = body["generationConfig"]
    assert config["temperature"] == 0
    assert config["responseMimeType"] == "application/json"
    assert config["responseJsonSchema"] == {"type": "object"}


@pytest.mark.parametrize("payload", [{"candidates": []}, {"x": 1}])
def test_gemini_malformed_reply(payload: dict[str, Any]) -> None:
    client = GeminiClient(
        "k",
        httpx.Client(transport=httpx.MockTransport(lambda r: httpx.Response(200, json=payload))),
    )
    with pytest.raises(LlmError):
        client.chat_json("m", "s", "u", {}, 3.0)


def test_gemini_reply_must_be_an_object() -> None:
    client = GeminiClient(
        "k", httpx.Client(transport=httpx.MockTransport(lambda r: _gemini_reply([1], False)))
    )
    with pytest.raises(LlmError, match="not a JSON object"):
        client.chat_json("m", "s", "u", {}, 3.0)


def test_audit_counts_only_agreed_judgements() -> None:
    votes = {
        "groq": ["TOP_UP", "REFUNDS", "TRANSFERS", None],
        "gemini": ["TOP_UP", "REFUNDS", "CASH_ATM", "TOP_UP"],
    }
    res = jury.audit(["a", "b", "c", "d"], ["TOP_UP", "TOP_UP", "TRANSFERS", "TOP_UP"], votes)
    assert res["both_answered"] == 3 and res["jurors_agree"] == 2
    assert res["consensus_differs_from_dataset"] == 1
    assert res["differing_rows"] == [
        {"id": "b", "dataset_topic": "TOP_UP", "jury_topic": "REFUNDS"}
    ]
    assert res["noise_rate"] == pytest.approx(0.5)
    assert res["per_juror"]["groq"] == {"answered": 3, "matches_dataset": 2}


def test_wilson_interval() -> None:
    lo, hi = jury.wilson(5, 100)
    assert 0.02 < lo < 0.05 < hi < 0.12
    assert jury.wilson(0, 0) != jury.wilson(0, 0)  # NaN when there is no data


def test_label_and_prompt() -> None:
    assert jury.label({"topic": "TOP_UP"}) == "TOP_UP"
    assert jury.label({"topic": "WEATHER"}) is None and jury.label(None) is None
    prompt = jury.render_prompt(jury.PROMPT_PATH.read_text(encoding="utf-8"), jury.load_taxonomy())
    assert "{{" not in prompt and "- REFUNDS: Refund_not_showing_up, request_refund" in prompt
    assert jury.prompt_version(prompt).startswith("jury_v1-")


def _fake_clients(groq_seen: list[int]) -> dict[str, Any]:
    def groq_handler(request: httpx.Request) -> httpx.Response:
        texts = _texts(json.loads(request.content)["messages"][1]["content"])
        groq_seen.append(len(texts))
        answers = [{"id": i, "topic": t.split()[0]} for i, t in enumerate(texts, 1)]
        content = json.dumps({"answers": answers})
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    def gemini_handler(request: httpx.Request) -> httpx.Response:
        texts = _texts(json.loads(request.content)["contents"][0]["parts"][0]["text"])
        answers = [
            {"id": i, "topic": "TRANSFERS" if "odd" in t else t.split()[0]}
            for i, t in enumerate(texts, 1)
        ]
        return _gemini_reply({"answers": answers})

    return {
        "groq": GroqClient("k", httpx.Client(transport=httpx.MockTransport(groq_handler))),
        "gemini": GeminiClient("k", httpx.Client(transport=httpx.MockTransport(gemini_handler))),
    }


def test_run_writes_report_and_reruns_from_cache(tmp_path: Path) -> None:
    rows = [{"id": f"r{i}", "text": f"TOP_UP question {i}", "topic": "TOP_UP"} for i in range(8)]
    rows += [{"id": "x1", "text": "REFUNDS mislabelled", "topic": "TOP_UP"}]
    rows += [{"id": "x2", "text": "CASH_ATM odd one", "topic": "CASH_ATM"}]
    (tmp_path / "data").mkdir()
    pd.DataFrame(rows).to_parquet(tmp_path / "data" / "b77_train.parquet")
    seen: list[int] = []
    clients = _fake_clients(seen)
    args = (tmp_path / "data", tmp_path / "out", tmp_path / "cache", clients, 10, 42, "jury test")
    res = jury.run(*args)
    audit = res["audit"]
    assert audit["rows"] == 10 and audit["jurors_agree"] == 9
    assert audit["differing_rows"] == [
        {"id": "x1", "dataset_topic": "TOP_UP", "jury_topic": "REFUNDS"}
    ]
    report = (tmp_path / "out" / "jury_audit_v1.md").read_text(encoding="utf-8")
    assert "TOP_UP -> REFUNDS" in report and "mislabelled" not in report
    assert seen == [10]
    jury.run(*args)
    assert seen == [10]  # rerun: no API calls (R5.9)


def test_main_stops_cleanly_on_budget(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    pd.DataFrame([{"id": "a", "text": "TOP_UP", "topic": "TOP_UP"}]).to_parquet(
        tmp_path / "b77_train.parquet"
    )
    monkeypatch.setenv("GROQ_API_KEY", "fake")
    monkeypatch.setenv("GEMINI_API_KEY", "fake")
    args = ["--data-dir", str(tmp_path), "--cache-dir", str(tmp_path / "c"), "--max-requests", "0"]
    assert jury.main([*args, "--out-dir", str(tmp_path / "out")]) == 3
