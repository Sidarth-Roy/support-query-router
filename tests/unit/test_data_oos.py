from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from support_query_router.data.oos import ClincOosMap, capped_sample, clinc_named_rows
from support_query_router.data.realworld import LabelMapError

REPO = Path(__file__).resolve().parents[2]
BANKING = {
    "account_blocked", "balance", "bill_balance", "bill_due", "freeze_account", "interest_rate",
    "min_payment", "order_checks", "pay_bill", "pin_change", "report_fraud", "routing",
    "spending_history", "transactions", "transfer",
}  # fmt: skip
CREDIT_CARDS = {
    "apr", "application_status", "card_declined", "credit_limit", "credit_limit_change",
    "credit_score", "damaged_card", "expiration_date", "improve_credit_score",
    "international_fees", "new_card", "redeem_rewards", "replacement_card_duration",
    "report_lost_card", "rewards_balance",
}  # fmt: skip


def _repo_raw() -> Any:
    return yaml.safe_load((REPO / "configs/label_maps/clinc_oos.yaml").read_text(encoding="utf-8"))


def _names(raw: Any) -> list[str]:
    groups = [*raw["excluded"].values(), *raw["included"].values()]
    return [raw["oos_label"], *(n for g in groups for n in g)]


def _small() -> dict[str, Any]:
    return {
        "source": "clinc150",
        "config": "plus",
        "oos_label": "oos",
        "excluded": {"banking": ["balance"]},
        "included": {"home": ["play_music", "todo_list"], "meta": ["yes"]},
    }


def test_repo_map_covers_151_intents_and_excludes_banking_and_credit_cards() -> None:
    raw = _repo_raw()
    names = _names(raw)
    assert len(names) == len(set(names)) == 151
    oos_map = ClincOosMap.parse(raw, names, "oos")
    assert oos_map.excluded_intents >= BANKING | CREDIT_CARDS
    assert not (BANKING | CREDIT_CARDS) & oos_map.included_intents
    assert {"exchange_rate", "find_phone", "direct_deposit"} <= oos_map.excluded_intents
    assert {"yes", "no"} <= oos_map.included_intents  # quoted in YAML, not booleans
    assert oos_map.group_of("oos") == "oos"
    assert oos_map.group_of("play_music") == "home"
    with pytest.raises(LabelMapError, match="not an out-of-scope training intent"):
        oos_map.group_of("balance")


@pytest.mark.parametrize(
    ("change", "names", "message"),
    [
        (lambda r: r.pop("config"), None, "needs exactly"),
        (lambda r: r.update(oos_label="none"), None, "!= params"),
        (lambda r: r["included"]["meta"].append("balance"), None, "more than once"),
        (lambda r: r["included"].update(x=["teleport"]), None, "not in the dataset card"),
        (lambda r: None, ["oos", "balance", "play_music", "todo_list", "yes", "w2"], "no bucket"),
        (lambda r: r.update(excluded={}), None, "non-empty mapping"),
        (lambda r: r["included"].update(x=[]), None, "non-empty list"),
        (lambda r: r["included"].update(x=[3]), None, "non-string"),
    ],
)
def test_bad_maps_fail(change: Any, names: list[str] | None, message: str) -> None:
    raw = _small()
    default_names = _names(raw)
    change(raw)
    with pytest.raises(LabelMapError, match=message):
        ClincOosMap.parse(raw, names or default_names, "oos")


def test_clinc_named_rows_and_capped_sample() -> None:
    df = pd.DataFrame({"text": ["  a   b ", "c", "d", "e", "f"], "intent": [0, 1, 1, 1, 0]})
    rows = clinc_named_rows(df, ["oos", "yes"], "train")
    assert rows["id"].tolist()[:2] == ["clinc-train-00000", "clinc-train-00001"]
    assert rows["text"].tolist()[0] == "a b"
    assert rows["intent"].tolist() == ["oos", "yes", "yes", "yes", "oos"]
    sample = capped_sample(rows, "intent", 2, seed=42)
    assert sample.groupby("intent").size().to_dict() == {"oos": 2, "yes": 2}
    assert sample["id"].is_monotonic_increasing
    assert sample.equals(capped_sample(rows, "intent", 2, seed=42))
    assert capped_sample(rows.iloc[0:0], "intent", 2, seed=42).empty
