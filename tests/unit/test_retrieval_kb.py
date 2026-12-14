import json
from pathlib import Path

import pytest

from support_query_router.retrieval.kb import (
    KbError,
    check_chunks,
    check_questions,
    chunk_paths,
    parse_chunk,
)

BODY = " ".join(["word"] * 100)
TOPICS = ["REFUNDS", "TOP_UP"]


def write(root: Path, topic: str, name: str, front: str, body: str = BODY) -> Path:
    path = root / topic / f"{name}.md"
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(f"---\n{front}---\n{body}\n", encoding="utf-8", newline="\n")
    return path


def front(chunk_id: str = "refunds-001", topic: str = "REFUNDS", version: int = 1) -> str:
    return f"id: {chunk_id}\ntopic: {topic}\ntitle: A title\nversion: {version}\n"


def test_parse_chunk_reads_front_matter_and_body(tmp_path: Path) -> None:
    chunk = parse_chunk(write(tmp_path, "REFUNDS", "a", front()))
    assert (chunk.id, chunk.topic, chunk.title, chunk.version) == (
        "refunds-001",
        "REFUNDS",
        "A title",
        1,
    )
    assert chunk.words == 100


@pytest.mark.parametrize(
    "text",
    [
        "no front matter",
        "---\nid: x\ntopic: REFUNDS\ntitle: t\n---\nbody",
        "---\nid: x\ntopic: REFUNDS\ntitle: t\nversion: 0\n---\nbody",
        "---\nid: ''\ntopic: REFUNDS\ntitle: t\nversion: 1\n---\nbody",
    ],
)
def test_parse_chunk_rejects_bad_front_matter(tmp_path: Path, text: str) -> None:
    path = tmp_path / "bad.md"
    path.write_text(text, encoding="utf-8")
    with pytest.raises(KbError):
        parse_chunk(path)


def test_clean_kb_has_no_errors(tmp_path: Path) -> None:
    write(tmp_path, "REFUNDS", "a", front())
    write(tmp_path, "TOP_UP", "b", front("top_up-001", "TOP_UP"))
    chunks, errors = check_chunks(chunk_paths(tmp_path), TOPICS)
    assert len(chunks) == 2
    assert errors == []


def test_each_rule_break_is_reported(tmp_path: Path) -> None:
    write(tmp_path, "REFUNDS", "short", front("dup"), "too short")
    write(tmp_path, "REFUNDS", "dup", front("dup"))
    write(tmp_path, "REFUNDS", "unknown", front("u", "LOANS"))
    write(tmp_path, "REFUNDS", "folder", front("f", "TOP_UP"))
    write(tmp_path, "REFUNDS", "bank", front("b"), BODY + " unlike Revolut")
    write(tmp_path, "REFUNDS", "broken", "id: [\n")
    _, errors = check_chunks(chunk_paths(tmp_path), TOPICS)
    text = "\n".join(errors)
    for expected in [
        "2 words",
        "duplicate chunk ids: ['dup']",
        "'LOANS' is not in",
        "match folder",
        "Revolut",
        "broken.md",
    ]:
        assert expected in text
    assert len(errors) == 6


def test_banned_names_match_whole_words_only(tmp_path: Path) -> None:
    write(tmp_path, "REFUNDS", "a", front(), BODY + " purchase otherwise citizens")
    assert check_chunks(chunk_paths(tmp_path), TOPICS)[1] == []


def test_check_questions(tmp_path: Path) -> None:
    path = tmp_path / "questions.jsonl"
    rows = [{"chunk_id": "a", "question": f"q{i}"} for i in range(3)]
    rows += [{"chunk_id": "b", "question": "q"}, {"chunk_id": "zzz", "question": "q"}]
    path.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    errors = check_questions(path, ["a", "b"])
    assert errors == [
        f"{path}:5: unknown chunk id or empty question",
        "b: 1 questions, expected 3-5",
    ]
