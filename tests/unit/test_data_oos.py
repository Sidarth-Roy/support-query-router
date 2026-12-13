from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from support_query_router.data.oos import (
    ClincOosMap,
    capped_sample,
    clinc_named_rows,
    dev_candidates,
    dev_oos_target,
    draw_heldout_intents,
    oos_share,
)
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


def test_heldout_draw_is_seeded_whole_intents_per_domain() -> None:
    included = ClincOosMap.parse(_repo_raw(), _names(_repo_raw()), "oos").included
    one = draw_heldout_intents(included, per_domain=1, seed=42)
    assert one == draw_heldout_intents(included, per_domain=1, seed=42)
    assert list(one) == sorted(included)  # every domain, in a fixed order
    for domain, intents in one.items():
        assert len(intents) == 1 and set(intents) <= set(included[domain])
    two = draw_heldout_intents(included, per_domain=2, seed=42)
    assert all(two[d][:1] == one[d] and len(set(two[d])) == 2 for d in included)  # nested
    draws = {tuple(draw_heldout_intents(included, 1, seed).values()) for seed in range(20)}
    assert len(draws) > 1  # the seed matters
    reordered = {d: tuple(reversed(v)) for d, v in reversed(list(included.items()))}
    assert draw_heldout_intents(reordered, 1, 42) == one  # independent of YAML order
    with pytest.raises(ValueError, match="work"):
        draw_heldout_intents(included, per_domain=len(included["work"]) + 1, seed=42)
    with pytest.raises(ValueError, match="at least 1"):
        draw_heldout_intents(included, per_domain=0, seed=42)


def test_dev_oos_target_matches_the_test_share_within_tolerance() -> None:
    target = dev_oos_target(
        realworld_dev_rows=1491, realworld_test_rows=3076, oos_test_rows=998, tolerance=0.01
    )
    assert target.test_share == pytest.approx(998 / 4074)
    assert target.low <= target.target <= target.high

    def within(n: int) -> bool:
        return abs(oos_share(n, 1491) - target.test_share) <= 0.01

    assert within(target.low) and within(target.high)
    assert not within(target.low - 1) and not within(target.high + 1)
    best = min(
        range(target.low, target.high + 1), key=lambda n: abs(oos_share(n, 1491) - 998 / 4074)
    )
    assert target.target == best
    assert oos_share(0, 0) == 0.0


@pytest.mark.parametrize(
    "bad",
    [
        {"realworld_test_rows": pd.DataFrame({"text": ["x"]})},
        {"oos_test_rows": pd.Series(["x"])},
        {"oos_test_rows": 998.0},
        {"oos_test_rows": True},
        {"realworld_test_rows": "3076"},
    ],
)
def test_dev_oos_target_takes_only_integer_row_counts(bad: dict[str, Any]) -> None:
    """SPEC R5.13: the test sets enter the share only as row counts, never as data."""
    kwargs: dict[str, Any] = {
        "realworld_dev_rows": 1491,
        "realworld_test_rows": 3076,
        "oos_test_rows": 998,
        "tolerance": 0.01,
    }
    with pytest.raises(TypeError, match="row count"):
        dev_oos_target(**(kwargs | bad))


def test_dev_oos_target_rejects_impossible_inputs() -> None:
    with pytest.raises(ValueError, match="non-negative"):
        dev_oos_target(
            realworld_dev_rows=10, realworld_test_rows=-1, oos_test_rows=1, tolerance=0.01
        )
    with pytest.raises(ValueError, match="no rows"):
        dev_oos_target(
            realworld_dev_rows=10, realworld_test_rows=0, oos_test_rows=0, tolerance=0.01
        )
    with pytest.raises(ValueError, match="no oos_dev size"):
        dev_oos_target(
            realworld_dev_rows=10, realworld_test_rows=0, oos_test_rows=5, tolerance=0.01
        )


def test_dev_candidates_order_val_oos_then_heldout_val_then_seeded_heldout_train() -> None:
    names = ["oos", "yes", "no", "play_music"]
    val = clinc_named_rows(
        pd.DataFrame({"text": ["v0", "v1", "v2", "v3", "v4"], "intent": [1, 0, 3, 2, 0]}),
        names,
        "validation",
    )
    train = clinc_named_rows(
        pd.DataFrame({"text": [f"t{i}" for i in range(12)], "intent": [1, 3, 0, 1] * 3}),
        names,
        "train",
    )
    out = dev_candidates(val, train, "oos", frozenset({"yes", "play_music"}), seed=42)
    assert out["dev_source"].tolist()[:4] == ["oos_val", "oos_val", "heldout_val", "heldout_val"]
    assert out["id"].tolist()[:4] == [
        "clinc-validation-00001", "clinc-validation-00004",
        "clinc-validation-00000", "clinc-validation-00002",
    ]  # fmt: skip
    tail = out[out["dev_source"] == "heldout_train"]
    assert sorted(tail["id"]) == sorted(train.loc[train["intent"] != "oos", "id"])
    assert not tail["id"].is_monotonic_increasing  # shuffled ...
    assert out.equals(dev_candidates(val, train, "oos", frozenset({"yes", "play_music"}), 42))
    assert not set(out["intent"]) - {"oos", "yes", "play_music"}  # "no" is not held out
    assert not (out["id"].str.startswith("clinc-train-") & (out["intent"] == "oos")).any()
