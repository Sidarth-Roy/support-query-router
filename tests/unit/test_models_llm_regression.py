"""Prompt regression (SPEC E3), offline: replay the recorded reply for the golden queries.

The cassette is recorded live with `python -m support_query_router.evaluation.llm_eval
--record-cassette tests/cassettes/classify_v1.json`.
It holds the golden queries (written for this test, not dataset rows), the expected labels and
the raw model reply; no keys and no prompt text.
"""

import hashlib
import json
from pathlib import Path

import httpx

from support_query_router.llm.groq import GroqClient
from support_query_router.models import llm

CASSETTE = Path("tests/cassettes/classify_v1.json")


def test_cassette_matches_the_current_prompt_template() -> None:
    cassette = json.loads(CASSETTE.read_text(encoding="utf-8"))
    template_sha = hashlib.sha256(llm.PROMPT_PATH.read_bytes()).hexdigest()
    assert cassette["template_sha256"] == template_sha, "prompt changed: re-record the cassette"
    assert cassette["model"] == llm.MODEL_ID


def test_recorded_answers_match_the_golden_labels() -> None:
    cassette = json.loads(CASSETTE.read_text(encoding="utf-8"))
    queries = cassette["queries"]

    def handler(request: httpx.Request) -> httpx.Response:
        user = json.loads(request.content)["messages"][1]["content"]
        assert user == llm.numbered([q["text"] for q in queries])
        content = json.dumps(cassette["reply"])
        return httpx.Response(200, json={"choices": [{"message": {"content": content}}]})

    client = GroqClient("offline", httpx.Client(transport=httpx.MockTransport(handler)))
    clf = llm.LlmClassifier(client, "offline replay")
    answers = clf.answers([q["text"] for q in queries])
    got = [(llm.raw_answer(a) or ("NO_ANSWER", 0.0))[0] for a in answers]
    assert got == [q["label"] for q in queries]
