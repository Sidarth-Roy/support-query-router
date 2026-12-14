import json
import re
from collections.abc import Sequence
from pathlib import Path

import pytest

from support_query_router.data.taxonomy import load_taxonomy
from support_query_router.llm.groq import Reply
from support_query_router.retrieval import judge
from support_query_router.retrieval.facts import FACTS
from support_query_router.retrieval.kb import Chunk

BODY = " ".join(["word"] * 100)


def write(root: Path, topic: str, chunk_id: str, body: str = BODY) -> None:
    path = root / topic / f"{chunk_id}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    front = f"id: {chunk_id}\ntopic: {topic}\ntitle: T {chunk_id}\nversion: 1\n"
    path.write_text(f"---\n{front}---\n{body}\n", encoding="utf-8", newline="\n")


class FakeJudge:
    """Flags any chunk whose text contains BAD; records each request's batch."""

    def __init__(self) -> None:
        self.batches: list[list[str]] = []

    def __call__(self, system: str, batch: Sequence[str]) -> Reply:
        assert "{{" not in system
        self.batches.append(list(batch))
        answers = [
            {"id": i, "one_topic": "BAD" not in t, "contradiction": "BAD" in t, "note": "n"}
            for i, t in enumerate(batch, 1)
        ]
        return Reply({"answers": answers}, total_tokens=100, remaining_requests=900)


def test_prompt_has_facts_and_every_topic() -> None:
    template = judge.PROMPT_PATH.read_text(encoding="utf-8")
    system = judge.render_prompt(template, load_taxonomy())
    assert FACTS.strip() in system
    assert all(f"- {t}:" in system for t in load_taxonomy().topics)
    assert re.fullmatch(r"kb_judge_v1-[0-9a-f]{12}", judge.prompt_version(system))


def test_summarise_counts_flags_and_unanswered() -> None:
    chunks = [Chunk(f"c{i}", "REFUNDS", "t", 1, "b", Path("x")) for i in range(4)]
    answers = [
        {"one_topic": True, "contradiction": False, "note": ""},
        {"one_topic": False, "contradiction": True, "note": "mixes topics"},
        {"error": "no valid answer"},
        None,
    ]
    s = judge.summarise(chunks, answers)
    assert (s["chunks"], s["judged"], s["not_one_topic"], s["contradiction"]) == (4, 2, 1, 1)
    assert [f["chunk_id"] for f in s["flagged"]] == ["c1"]
    assert s["unanswered"] == ["c2", "c3"]


def test_run_writes_report_and_rejudges_only_edited_chunks(tmp_path: Path) -> None:
    kb, out, cache = tmp_path / "kb", tmp_path / "out", tmp_path / "cache"
    write(kb, "REFUNDS", "refunds-001")
    write(kb, "TOP_UP", "top_up-001", BODY + " BAD")
    fake = FakeJudge()
    res = judge.run(kb, out, cache, fake, "test")
    assert len(fake.batches) == 1
    assert [f["chunk_id"] for f in res["summary"]["flagged"]] == ["top_up-001"]
    saved = json.loads((out / "kb_judge_v1.json").read_text(encoding="utf-8"))
    assert saved["summary"] == res["summary"]
    assert re.fullmatch(r"[0-9a-f]{64}", saved["meta"]["kb_sha256"])
    report = (out / "kb_judge_v1.md").read_text(encoding="utf-8")
    assert "| top_up-001 | False | True | n |" in report

    write(kb, "TOP_UP", "top_up-001")  # fix the flagged chunk
    res = judge.run(kb, out, cache, fake, "test")
    assert len(fake.batches) == 2 and len(fake.batches[1]) == 1
    assert res["summary"]["flagged"] == []
    assert res["meta"]["api"] == "1 requests, 100 tokens"
    assert res["meta"]["kb_sha256"] != saved["meta"]["kb_sha256"]
    assert "| none |" in (out / "kb_judge_v1.md").read_text(encoding="utf-8")


def test_main_without_key_stops_when_cache_is_incomplete(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    monkeypatch.delenv("GROQ_API_KEY", raising=False)
    kb = tmp_path / "kb"
    write(kb, "REFUNDS", "refunds-001")
    common = ["--kb-dir", str(kb), "--cache-dir", str(tmp_path / "cache")]
    args = [*common, "--out-dir", str(tmp_path / "out"), "--env-file", str(tmp_path / "none")]
    assert judge.main(args) == 3
    assert "GROQ_API_KEY is not set" in capsys.readouterr().out

    judge.run(kb, tmp_path / "out", tmp_path / "cache", FakeJudge(), "test")  # fill the cache
    assert judge.main(args) == 0
