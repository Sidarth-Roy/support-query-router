"""End-to-end run of the default (SPEC v1.1) pipeline on small synthetic fixtures (no network).

Fixtures mimic Banking77 (77 intents, train/test parquet with integer labels and a dataset card)
and CLINC150 `plus` (151 intents, train/validation/test). Planted rows check the dedupe and
leakage rules of SPEC R5.5 / R5.6 and ADR 0016, and the oos_* rules of SPEC 5.3 / ADR 0015,
including the held-out dev intents of SPEC R5.13 / ADR 0017.
"""

import hashlib
import shutil
from pathlib import Path
from typing import Any

import pandas as pd
import pytest
import yaml

from support_query_router.data import cli, sources
from support_query_router.data.config import load_params
from support_query_router.data.dedupe import build_index, cross_group_pairs
from support_query_router.data.oos import ClincOosMap, draw_heldout_intents, oos_share
from support_query_router.data.schemas import PROCESSED_COLUMNS, V11_SPLITS, SchemaViolation
from support_query_router.data.taxonomy import TaxonomyError, load_taxonomy

REPO = Path(__file__).resolve().parents[2]
WORDS = [
    "alpha", "bravo", "charlie", "delta", "echo", "foxtrot", "golf", "hotel", "india",
    "juliet", "kilo", "lima", "mike", "november", "oscar", "papa", "quebec", "romeo",
]  # fmt: skip
N_TRAIN = 22  # StratifiedGroupKFold needs at least 20 groups per intent
N_TEST = 4  # 77 x 4 = 308 >= the 300 realworld_test rows of R5.11
CAP = 3
TAXONOMY = load_taxonomy(REPO / "configs" / "taxonomy.yaml")
B77_NAMES = sorted(TAXONOMY.intents, key=str.lower)
OOS_RAW = yaml.safe_load((REPO / "configs/label_maps/clinc_oos.yaml").read_text(encoding="utf-8"))
CLINC_NAMES = sorted(
    [OOS_RAW["oos_label"]]
    + [n for v in OOS_RAW["excluded"].values() for n in v]
    + [n for v in OOS_RAW["included"].values() for n in v]
)
OOS_MAP = ClincOosMap.parse(OOS_RAW, CLINC_NAMES, "oos")
INCLUDED = sorted(OOS_MAP.included_intents)[:6]
N_OOS = {"train": 12, "validation": 6, "test": 60}
EXCLUDED = sorted(OOS_MAP.excluded_intents)[:3]


def _code(k: int) -> str:
    return f"{WORDS[k % 18]} {k} with ref {WORDS[(k * 5) % 18]}"


def _card(config: str | None, feature: str, names: list[str]) -> str:
    info: dict[str, Any] = {
        "features": [
            {"name": "text", "dtype": "string"},
            {
                "name": feature,
                "dtype": {"class_label": {"names": {str(i): n for i, n in enumerate(names)}}},
            },
        ]
    }
    if config is not None:
        info = {"config_name": config, **info}
    front = {"license": ["cc-by-4.0"], "dataset_info": info if config is None else [info]}
    return "---\n" + yaml.safe_dump(front, sort_keys=False) + "---\n\n# Fixture card\n"


def _b77_train_text(intent: str, k: int) -> str:
    return f"please help me {intent.replace('_', ' ')} code {_code(k)} for my bank account today"


def _b77_test_text(intent: str, k: int) -> str:
    return f"could you sort out {intent.replace('_', ' ')} number {_code(k + 40)} on the app now"


def _b77(split: str) -> pd.DataFrame:
    rows: list[dict[str, Any]] = []
    for label, intent in enumerate(B77_NAMES):
        if split == "train":
            rows += [{"text": _b77_train_text(intent, k), "label": label} for k in range(N_TRAIN)]
        else:
            rows += [{"text": _b77_test_text(intent, k), "label": label} for k in range(N_TEST)]
    first = B77_NAMES.index("activate_my_card")
    if split == "train":
        rows.append({"text": _b77_train_text(B77_NAMES[0], 0).upper(), "label": 0})  # exact dup
        rows.append({"text": _b77_test_text(B77_NAMES[1], 0) + "!", "label": 1})  # == a test row
        rows.append({"text": _b77_test_text(B77_NAMES[2], 1) + " ok", "label": 2})  # near test
        rows.append({"text": "  activate_my_card  ", "label": first})  # bare intent name
    else:
        rows.append({"text": _b77_test_text(B77_NAMES[3], 2), "label": 3})  # exact test dup
    return pd.DataFrame(rows)


def _clinc(split: str) -> pd.DataFrame:
    idx = {n: i for i, n in enumerate(CLINC_NAMES)}
    rows = [
        {"text": f"{split} unrelated oos request {_code(k)} about the moon", "intent": idx["oos"]}
        for k in range(N_OOS[split])
    ]
    if split == "train":
        for name in sorted(OOS_MAP.included_intents):  # every intent, so any can be held out
            rows += [
                {"text": f"train {name.replace('_', ' ')} {_code(k)} item", "intent": idx[name]}
                for k in range(CAP + 2)
            ]
        for name in EXCLUDED:
            rows.append({"text": f"banking style {name} {_code(1)}", "intent": idx[name]})
        rows.append({"text": _b77_test_text(B77_NAMES[5], 0), "intent": idx["oos"]})  # == b77
        rows.append({"text": "test unrelated oos request " + _code(0) + " about the moon",
                     "intent": idx["oos"]})  # fmt: skip  # == an oos_test row
    else:  # one validation / test row per included intent (test rows are never used)
        rows += [
            {"text": f"{split} {name} in domain {_code(2)}", "intent": idx[name]}
            for name in sorted(OOS_MAP.included_intents)
        ]
    return pd.DataFrame(rows)


def _write_sources(raw: Path) -> dict[str, Path]:
    raw.mkdir(parents=True)
    paths = {
        "b77_readme": raw / "b77_readme.md",
        "b77_train": raw / "b77_train.parquet",
        "b77_test": raw / "b77_test.parquet",
        "clinc_readme": raw / "clinc_readme.md",
        "clinc_train": raw / "clinc_train.parquet",
        "clinc_validation": raw / "clinc_validation.parquet",
        "clinc_test": raw / "clinc_test.parquet",
    }
    paths["b77_readme"].write_text(_card(None, "label", B77_NAMES), encoding="utf-8")
    paths["clinc_readme"].write_text(_card("plus", "intent", CLINC_NAMES), encoding="utf-8")
    _b77("train").to_parquet(paths["b77_train"], index=False)
    _b77("test").to_parquet(paths["b77_test"], index=False)
    for split in ("train", "validation", "test"):
        _clinc(split).to_parquet(paths[f"clinc_{split}"], index=False)
    return paths


def _params(paths: dict[str, Path]) -> dict[str, Any]:
    params: dict[str, Any] = yaml.safe_load((REPO / "params.yaml").read_text(encoding="utf-8"))
    for key, path in paths.items():
        params["sources"][key] |= {
            "repo": "fixture/ds",
            "revision": "0" * 40,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
        }
    params["oos"]["per_intent_cap"] = CAP
    params["eval_sets"]["min_topic_test_rows"] = 8  # REFUNDS has 2 intents x 4 test rows
    return params


@pytest.fixture
def workdir(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    shutil.copytree(REPO / "configs", tmp_path / "configs")
    paths = _write_sources(tmp_path / "data" / "raw")
    (tmp_path / "params.yaml").write_text(yaml.safe_dump(_params(paths)), encoding="utf-8")
    monkeypatch.chdir(tmp_path)

    def no_network(*args: Any, **kwargs: Any) -> None:
        raise AssertionError("unit tests must not touch the network")

    monkeypatch.setattr(sources.urllib.request, "urlopen", no_network)
    return tmp_path


def _run_all() -> None:
    for stage in cli.STAGES:
        assert cli.main([stage]) == 0


def _outputs(workdir: Path) -> dict[str, pd.DataFrame]:
    return {n: pd.read_parquet(workdir / f"data/processed/{n}.parquet") for n in V11_SPLITS}


def test_pipeline_end_to_end(workdir: Path, capsys: pytest.CaptureFixture[str]) -> None:
    _run_all()
    assert "leakage check passed" in capsys.readouterr().out
    out = _outputs(workdir)
    every = pd.concat(out.values(), ignore_index=True)
    assert all(list(df.columns) == PROCESSED_COLUMNS for df in out.values())
    assert every["id"].is_unique
    assert (every["label_source"] == "dataset_map").all()

    # Banking77: test split -> realworld_test; train split -> 70 / 15 / 15 grouped by cluster.
    assert out["realworld_test"]["id"].str.startswith("b77-test-").all()
    train_side = pd.concat([out[n] for n in ("b77_train", "b77_val", "realworld_dev")])
    assert train_side["id"].str.startswith("b77-train-").all()
    shares = train_side["split"].value_counts(normalize=True)
    assert shares["b77_train"] == pytest.approx(0.70, abs=0.03)
    assert shares["b77_val"] == pytest.approx(0.15, abs=0.03)
    assert shares["realworld_dev"] == pytest.approx(0.15, abs=0.03)
    assert all(out[n]["intent"].nunique() == 77 for n in ("b77_train", "realworld_test"))
    assert set(out["realworld_test"]["topic"]) == set(TAXONOMY.topics)
    assert every.groupby("cluster_id")["split"].nunique().max() == 1

    stats = pd.read_json(workdir / "data/interim/b77_dedupe_stats.json", typ="series")
    assert stats["intent_name_texts_dropped"] == 1
    assert stats["train_exact_duplicates_dropped"] == 1
    assert stats["train_rows_equal_to_a_test_row_dropped"] == 1
    assert stats["train_rows_near_duplicate_of_a_test_row_dropped"] == 1
    assert stats["test_exact_duplicates_dropped"] == 1
    assert len(out["realworld_test"]) == 77 * N_TEST  # the frozen test split loses only its dup

    # No near-duplicate pair spans two splits, Banking77 train vs test included (R5.5, R5.6).
    params = load_params(workdir / "params.yaml")
    index = build_index(every["text_norm"].tolist(), params.dedupe, params.seed)
    assert cross_group_pairs(index, every["split"].tolist()) == []
    train_norms = set(train_side["text_norm"])
    assert not train_norms & set(out["realworld_test"]["text_norm"])

    # Out-of-scope sets (SPEC 5.3, ADR 0015).
    oos_train, oos_dev, oos_test = out["oos_train"], out["oos_dev"], out["oos_test"]
    for df in (oos_train, oos_dev, oos_test):
        assert (df["topic"] == "OUT_OF_SCOPE").all() and (df["source"] == "clinc150").all()
    assert not set(oos_train["intent"]) & OOS_MAP.excluded_intents
    assert set(oos_train["intent"]) <= OOS_MAP.included_intents | {"oos"}
    assert oos_train.groupby("intent").size().drop("oos").max() == CAP
    assert oos_train["id"].str.startswith("clinc-train-").all()
    assert (oos_test["intent"] == "oos").all() and oos_test["id"].str.startswith(
        "clinc-test-"
    ).all()
    assert len(oos_test) == N_OOS["test"]
    assert (oos_train["intent"] == "oos").sum() == 12  # the copies of b77 / oos_test rows are gone
    banking_norms = set(every.loc[every["source"] == "banking77", "text_norm"])
    assert not set(oos_train["text_norm"]) & (banking_norms | set(oos_test["text_norm"]))

    # Held-out dev intents (SPEC R5.13, ADR 0017).
    held = draw_heldout_intents(OOS_MAP.included, 1, params.oos.dev_heldout.seed)
    heldout = {i for intents in held.values() for i in intents}
    assert len(heldout) == len(OOS_MAP.included) == 8  # one per domain
    assert not set(oos_train["intent"]) & heldout
    assert set(oos_dev["intent"]) == heldout | {"oos"}
    assert not oos_dev["id"].str.startswith("clinc-test-").any()
    val_oos = oos_dev[
        oos_dev["id"].str.startswith("clinc-validation-") & (oos_dev["intent"] == "oos")
    ]
    assert len(val_oos) == N_OOS["validation"]  # every CLINC oos val row comes first
    val_held = oos_dev[
        oos_dev["id"].str.startswith("clinc-validation-") & (oos_dev["intent"] != "oos")
    ]
    assert set(val_held["intent"]) == heldout  # then the held-out intents' val rows
    assert (oos_dev.loc[oos_dev["id"].str.startswith("clinc-train-"), "intent"] != "oos").all()
    test_share = oos_share(len(oos_test), len(out["realworld_test"]))
    dev_share = oos_share(len(oos_dev), len(out["realworld_dev"]))
    assert abs(dev_share - test_share) <= 0.01
    assert not set(oos_dev["text_norm"]) & (
        banking_norms | set(oos_test["text_norm"]) | set(oos_train["text_norm"])
    )

    split_report = (workdir / "reports/data/b77_split_report.md").read_text(encoding="utf-8")
    assert "leakage check passed" in split_report and "| **all** |" in split_report
    eval_report = (workdir / "reports/data/eval_sets_report.md").read_text(encoding="utf-8")
    assert "ADR 0014" in eval_report and "FAIL" not in eval_report
    assert "| OUT_OF_SCOPE | 0 | 0 | 0 | 0 |" in eval_report
    assert "## Held-out out-of-scope dev intents (SPEC R5.13, ADR 0017)" in eval_report
    assert all(f"| {d} | {i} |" in eval_report for d, (i,) in held.items())
    assert (
        f"| realworld_dev + oos_dev | {len(out['realworld_dev'])} | {len(oos_dev)} |" in eval_report
    )
    assert f"{test_share:.4f}" in eval_report and "after the logreg v2 test result" in eval_report
    assert "no extra intents were drawn" in eval_report
    assert "| oos dev heldout train rows unused |" in eval_report and "Limitation:" in eval_report


def test_pipeline_is_deterministic(workdir: Path) -> None:
    _run_all()
    outputs = sorted((workdir / "data").rglob("*.parquet")) + sorted(
        (workdir / "reports").rglob("*.md")
    )
    first = {p: p.read_bytes() for p in outputs}
    _run_all()
    assert {p: p.read_bytes() for p in outputs} == first


def test_map_taxonomy_fails_when_the_card_differs_from_the_taxonomy(workdir: Path) -> None:
    names = [*B77_NAMES[:-1], "teleport_money"]
    (workdir / "data/raw/b77_readme.md").write_text(_card(None, "label", names), encoding="utf-8")
    with pytest.raises(TaxonomyError, match=r"only in dataset \['teleport_money'\]"):
        cli.main(["map_taxonomy"])


def test_map_taxonomy_fails_with_row_ids_on_long_text(workdir: Path) -> None:
    raw = pd.read_parquet(workdir / "data/raw/b77_test.parquet")
    raw.loc[3, "text"] = "x" * 600
    raw.to_parquet(workdir / "data/raw/b77_test.parquet", index=False)
    with pytest.raises(SchemaViolation, match=r"text_max_512_chars.*b77-test-00003"):
        cli.main(["map_taxonomy"])


def test_build_eval_sets_enforces_r511_minimums(workdir: Path) -> None:
    for stage in ("map_taxonomy", "dedupe", "validate", "split", "build_oos_test"):
        cli.main([stage])
    params = yaml.safe_load((workdir / "params.yaml").read_text(encoding="utf-8"))
    params["eval_sets"]["min_topic_test_rows"] = 50
    (workdir / "params.yaml").write_text(yaml.safe_dump(params), encoding="utf-8")
    with pytest.raises(cli.CoverageError, match=r"REFUNDS \(8\)"):
        cli.main(["build_eval_sets"])


def test_default_taxonomy_must_reserve_out_of_scope(workdir: Path) -> None:
    raw = yaml.safe_load((workdir / "configs/taxonomy.yaml").read_text(encoding="utf-8"))
    raw["out_of_scope"] = "NOT_SUPPORTED"
    (workdir / "configs/taxonomy.yaml").write_text(yaml.safe_dump(raw), encoding="utf-8")
    with pytest.raises(TaxonomyError, match="out_of_scope must be 'OUT_OF_SCOPE'"):
        cli.main(["map_taxonomy"])


def test_dev_share_reads_only_test_row_counts(
    workdir: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """SPEC R5.13: the frozen test sets reach the oos_dev size only as integer row counts."""
    calls: list[dict[str, Any]] = []
    real = cli.dev_oos_target

    def spy(**kwargs: Any) -> Any:
        calls.append(kwargs)
        return real(**kwargs)

    monkeypatch.setattr(cli, "dev_oos_target", spy)
    _run_all()
    out = _outputs(workdir)
    assert len(calls) == 1
    assert all(type(v) is int for k, v in calls[0].items() if k.endswith("_rows"))
    assert calls[0]["realworld_test_rows"] == len(out["realworld_test"])
    assert calls[0]["oos_test_rows"] == len(out["oos_test"])
    assert calls[0]["realworld_dev_rows"] == len(out["realworld_dev"])


def test_dev_heldout_draws_more_intents_when_the_test_share_needs_them(workdir: Path) -> None:
    """More oos_test rows -> a larger dev share -> two intents per domain, recorded why."""
    raw = pd.read_parquet(workdir / "data/raw/clinc_test.parquet")
    oos = CLINC_NAMES.index("oos")
    extra = pd.DataFrame(
        {"text": [f"extra moon question {_code(k)} number {k}" for k in range(60)], "intent": oos}
    )
    pd.concat([raw, extra], ignore_index=True).to_parquet(
        workdir / "data/raw/clinc_test.parquet", index=False
    )
    params = yaml.safe_load((workdir / "params.yaml").read_text(encoding="utf-8"))
    path = workdir / "data/raw/clinc_test.parquet"
    params["sources"]["clinc_test"]["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
    (workdir / "params.yaml").write_text(yaml.safe_dump(params), encoding="utf-8")
    _run_all()
    out = _outputs(workdir)
    two = draw_heldout_intents(OOS_MAP.included, 2, 42)
    heldout = {i for intents in two.values() for i in intents}
    assert set(out["oos_dev"]["intent"]) <= heldout | {"oos"}
    assert not set(out["oos_train"]["intent"]) & heldout
    test_share = oos_share(len(out["oos_test"]), len(out["realworld_test"]))
    assert abs(oos_share(len(out["oos_dev"]), len(out["realworld_dev"])) - test_share) <= 0.01
    report = (workdir / "reports/data/eval_sets_report.md").read_text(encoding="utf-8")
    assert "1 per domain configured, 2 used" in report
    assert "per_domain=1 gave" in report


def test_dev_heldout_fails_when_no_draw_can_reach_the_test_share(workdir: Path) -> None:
    """Held-out intents without CLINC val / train rows cannot fill oos_dev: once every domain's
    intents are used up (work has 10), the stage stops with a SPEC R5.13 error."""
    params = yaml.safe_load((workdir / "params.yaml").read_text(encoding="utf-8"))
    params["oos"]["dev_heldout"]["per_domain"] = 10
    (workdir / "params.yaml").write_text(yaml.safe_dump(params), encoding="utf-8")
    for stage in ("map_taxonomy", "dedupe", "validate", "split", "build_oos_test"):
        cli.main([stage])
    for split in ("train", "validation"):  # keep only CLINC's own oos rows
        path = workdir / f"data/raw/clinc_{split}.parquet"
        raw = pd.read_parquet(path)
        raw[raw["intent"] == CLINC_NAMES.index("oos")].to_parquet(path, index=False)
    with pytest.raises(ValueError, match=r"SPEC R5.13: oos_dev cannot reach \d+ rows.*'work'"):
        cli.main(["build_eval_sets"])
