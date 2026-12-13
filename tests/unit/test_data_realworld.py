from pathlib import Path

import pytest

from support_query_router.data.realworld import LabelMapError, parse_class_label_names

REPO = Path(__file__).resolve().parents[2]
FIXTURES = REPO / "tests" / "fixtures" / "data"
README = (FIXTURES / "clinc_readme.md").read_text(encoding="utf-8")
NAMES = parse_class_label_names(README, "plus")


def test_parse_class_label_names_reads_the_requested_config() -> None:
    assert NAMES[0] == "book_flight"
    assert NAMES[4] == "oos"
    assert len(NAMES) == 17
    assert parse_class_label_names(README, "small") == ["weather"]


@pytest.mark.parametrize(
    ("text", "message"),
    [
        ("no front matter", "no YAML front matter"),
        ("---\ndataset_info: []\n---\n", "no class_label feature"),
        (
            "---\ndataset_info:\n  config_name: plus\n  features:\n  - name: intent\n"
            "    dtype:\n      class_label:\n        names:\n          '1': x\n---\n",
            "not 0..n-1",
        ),
    ],
)
def test_parse_class_label_names_failures(text: str, message: str) -> None:
    with pytest.raises(LabelMapError, match=message):
        parse_class_label_names(text, "plus")
