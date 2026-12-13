from pathlib import Path

import pandas as pd

from support_query_router.data.reports import count_table, md_table, write_text


def test_md_table() -> None:
    assert md_table(["a", "b"], [[1, "x"]]) == "| a | b |\n|---|---|\n| 1 | x |"


def test_count_table_fills_missing_keys_and_zero_columns() -> None:
    df = pd.DataFrame({"topic": ["A", "A", None], "split": ["dev", "test", "dev"]})
    rows = count_table(df, ["topic"], ["dev", "test", "other"], "split")
    assert rows == [["-", 1, 0, 0, 1], ["A", 1, 1, 0, 2]]


def test_write_text_uses_lf_and_single_trailing_newline(tmp_path: Path) -> None:
    path = tmp_path / "r" / "x.md"
    write_text(path, "line1\nline2\n\n")
    assert path.read_bytes() == b"line1\nline2\n"
