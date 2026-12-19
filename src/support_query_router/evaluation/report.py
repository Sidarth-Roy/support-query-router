"""Markdown eval report. Every number comes from the results dict and cites the eval run ID."""

from __future__ import annotations

from collections.abc import Sequence
from typing import Any

Cell = str | int | float | None


def fmt(value: Cell, digits: int = 3) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return "n/a" if value != value else f"{value:.{digits}f}"
    return str(value)


def table(headers: Sequence[str], rows: Sequence[Sequence[Cell]]) -> str:
    lines = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    lines += ["| " + " | ".join(fmt(c) for c in row) + " |" for row in rows]
    return "\n".join(lines)


def _ci(block: dict[str, float]) -> str:
    return f"{fmt(block['estimate'])} [{fmt(block['lower'])}, {fmt(block['upper'])}]"


def _per_topic(block: dict[str, Any]) -> str:
    rows = [
        [s["topic"], s["support"], s["precision"], s["recall"], s["f1"]] for s in block["per_topic"]
    ]
    return table(["topic", "n", "precision", "recall", "F1"], rows)


def _best_line(thr: dict[str, Any]) -> str:
    best = thr.get("dev_best_supported")
    if not best:
        return f"Dev diagnostic: no threshold routes >= {thr['min_routed']} dev rows."
    return (
        f"Dev diagnostic: the best routed precision on dev with >= {thr['min_routed']} rows "
        f"routed is {fmt(best['precision'])} ({best['routed']} rows routed at t = "
        f"{fmt(best['threshold'], 4)}), against a target of {thr['target_precision']}."
    )


def _targets_table(rows: Sequence[dict[str, Any]]) -> str:
    def result(t: dict[str, Any]) -> str:
        if t["met"] is None:
            return "not measurable yet"
        return "met" if t["met"] else "NOT met"

    return table(
        ["metric", "value", "target", "result", "note"],
        [
            [
                t["metric"],
                t["value"],
                f"{t['op']} {t['target']}" if t["target"] is not None else "-",
                result(t),
                t["note"],
            ]
            for t in rows
        ],
    )


COMPARED_METRICS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("Training run", ("meta", "train_run_id")),
    ("C (chosen on b77_val)", ("meta", "logreg_C")),
    ("Macro F1, realworld_test", ("realworld_test", "ci95", "macro_f1")),
    ("ECE, realworld_test, after calibration", ("realworld_test", "ci95", "ece_calibrated")),
    (
        "Routed precision at threshold, realworld_test + oos_test",
        ("routing_test", "realworld_plus_oos_precision_ci95"),
    ),
    ("Routed precision, realworld_test only", ("realworld_test", "routing", "precision")),
    ("Fallback rate, realworld_test", ("realworld_test", "ci95", "fallback_rate")),
    ("oos_test routed to fallback", ("routing_test", "oos_fallback_rate_ci95")),
    ("oos_test rows routed (share)", ("routing_test", "oos", "coverage")),
    ("Threshold t (fitted on dev)", ("threshold", "value")),
    ("Dev rows (realworld_dev + oos_dev)", ("threshold", "dev", "n")),
    ("Routed precision on dev (fit)", ("threshold", "dev", "precision")),
    ("oos_dev rows routed (share)", ("threshold", "dev_oos", "coverage")),
)
ROUTED_PRECISION = "Routed precision at threshold, realworld_test + oos_test"


class ComparisonError(ValueError):
    """The earlier report's JSON lacks a value the comparison needs."""


def _dig(res: dict[str, Any], path: Sequence[str]) -> Any:
    value: Any = res
    for key in path:
        value = value[key]
    return value


def check_comparable(prev: dict[str, Any], name: str) -> None:
    """Fail early (before any scoring) if `prev` misses a compared value."""
    paths = [p for _, p in COMPARED_METRICS] + [("meta", "eval_run_id"), ("meta", "data_md5")]
    paths += [("targets",)]
    missing = []
    for path in paths:
        try:
            _dig(prev, path)
        except (KeyError, TypeError):
            missing.append(".".join(path))
    if missing:
        raise ComparisonError(f"{name}: cannot compare, missing {missing}")


def _changed(cur: dict[str, str], prev: dict[str, str] | None, name: str) -> list[str]:
    if prev is None:
        return [f"`{k}` (not recorded in `{name}`)" for k in sorted(cur)]
    return [f"`{k}`" for k in sorted(cur) if prev.get(k) != cur[k]]


def comparison(res: dict[str, Any], prev: dict[str, Any], prev_name: str) -> dict[str, Any]:
    """Side-by-side numbers of this eval and an earlier report's JSON (no recomputation)."""
    check_comparable(prev, prev_name)
    meta, prev_meta = res["meta"], prev["meta"]

    def met(r: dict[str, Any]) -> bool | None:
        rows = [t for t in r["targets"] if t["metric"] == ROUTED_PRECISION]
        return rows[0]["met"] if rows else None

    return {
        "name": prev_name,
        "eval_run_id": prev_meta["eval_run_id"],
        "rows": [
            {"metric": m, "previous": _dig(prev, p), "current": _dig(res, p)}
            for m, p in COMPARED_METRICS
        ],
        "changed_eval_data": _changed(meta["data_md5"], prev_meta["data_md5"], prev_name),
        "changed_train_data": _changed(
            meta.get("train_data_md5", {}), prev_meta.get("train_data_md5"), prev_name
        ),
        "oos_dev_changed": prev_meta["data_md5"].get("data.oos_dev.md5")
        != meta["data_md5"].get("data.oos_dev.md5"),
        "routed_precision_met": {"previous": met(prev), "current": met(res)},
    }


def _cell(value: Any) -> str:
    return _ci(value) if isinstance(value, dict) else fmt(value, 4)


def _met_word(value: bool | None) -> str:
    return {True: "met", False: "NOT met", None: "not measured"}[value]


def comparison_section(cmp: dict[str, Any], tag: str) -> list[str]:
    name, prev_run = cmp["name"], cmp["eval_run_id"]
    rp = cmp["routed_precision_met"]
    out = [
        f"## Comparison with {name} {tag}",
        "",
        f"`{name}` numbers are copied from `reports/eval/{name}.json` (MLflow eval run "
        f"`{prev_run}`); this run's numbers from this report's JSON. 95% bootstrap CIs in "
        "brackets.",
        "",
        table(
            ["metric", f"{name} [95% CI]", "this run [95% CI]"],
            [[r["metric"], _cell(r["previous"]), _cell(r["current"])] for r in cmp["rows"]],
        ),
        "",
        f"Routed-precision target on realworld_test + oos_test: {name} "
        f"{_met_word(rp['previous'])}, this run {_met_word(rp['current'])}.",
        "",
    ]
    for label, changed in (
        ("Evaluation data", cmp["changed_eval_data"]),
        ("Training data (training-run tags)", cmp["changed_train_data"]),
    ):
        out += [f"{label} changed since `{name}`: {', '.join(changed) or 'none'}.", ""]
    if cmp["oos_dev_changed"]:
        out += [
            f"**Disclosure:** `oos_dev` differs from `{name}`'s. If it was rebuilt under SPEC "
            f"v1.2 R5.13 (ADR 0017), that decision was made after the `{name}` test result had "
            "been seen. R5.13 changes both `oos_dev` and `oos_train` (the held-out intents leave "
            "it), and the model was retrained (see the training run and C above), so a test "
            "difference cannot be put down to the dev-set change alone. Only the row counts of "
            "`realworld_test` and `oos_test` set the `oos_dev` size; the threshold rule (R6.5) "
            "and the 0.97 target are unchanged. Test numbers are not independent of that "
            "decision, so read them with that in mind.",
            "",
        ]
    return out


def _logreg_lines(meta: dict[str, Any]) -> list[str]:
    return [
        f"- Model: `{meta['model_uri']}` = `{meta['registered_name']}` version "
        f"{meta['registered_version']} (training run `{meta['train_run_id']}`)",
        f"- Embeddings `{meta['embedding_model']}`, C = {meta['logreg_C']}, seed {meta['seed']}, "
        f"{meta['n_bootstrap']} bootstrap resamples; classes: "
        f"{', '.join(meta.get('classes', []))}",
        "- Trained on `b77_train` + `oos_train`; C chosen on `b77_val`. Calibration and "
        "threshold fitted on `realworld_dev` + `oos_dev` only (ADR 0012). No `*_test` row was "
        "used for training, tuning, calibration, threshold or model selection.",
    ]


def render_report(res: dict[str, Any], stem: str) -> str:
    meta = res["meta"]
    run = meta["eval_run_id"]
    tag = f"(MLflow eval run `{run}`)"
    rw, rt, thr, cal = (
        res["realworld_test"],
        res["routing_test"],
        res["threshold"],
        res["calibration"],
    )
    alias = res.get("alias") or {}
    out: list[str] = [
        f"# Eval report: {stem}",
        "",
        "Generated by "
        f"`{meta['command'] or 'python -m support_query_router.evaluation.run_eval'}`. "
        "Do not edit by hand. Every number below comes from "
        f"`reports/eval/{stem}.json`, written by the same command {tag}.",
        "",
        *(meta.get("model_lines") or _logreg_lines(meta)),
        f"- Eval run: `{run}`; git SHA `{meta['git_sha']}`",
        "- **Same distribution:** `realworld_test` is Banking77's own test split, from the same "
        "distribution as the training data, so these scores are more optimistic than on an "
        "unseen domain (ADR 0014). `oos_test` comes from CLINC150 like `oos_train` (ADR 0015).",
        *(
            [
                f"- Registry alias rule (R6.2): {alias.get('action', '-')} "
                f"(before: {alias.get('before') or 'unset'}, "
                f"after: {alias.get('after') or 'unset'})."
            ]
            if alias
            else []
        ),
        "",
        f"## SPEC 10.1 targets {tag}",
        "",
        _targets_table(res["targets"]),
        "",
        f"## realworld_test, primary table (`label_source = dataset_map`, R5.12) {tag}",
        "",
        f"Rows: {rw['n']}. Topics measured: {rw['topics_measured']}. A prediction of "
        "OUT_OF_SCOPE on an in-scope row counts as an error. 95% bootstrap CIs in brackets.",
        "",
        table(
            ["metric", "value [95% CI]"],
            [
                ["accuracy", _ci(rw["ci95"]["accuracy"])],
                ["macro F1", _ci(rw["ci95"]["macro_f1"])],
                ["ECE, before calibration", _ci(rw["ci95"]["ece_raw"])],
                [f"ECE, after calibration ({cal['method']})", _ci(rw["ci95"]["ece_calibrated"])],
                ["fallback rate at threshold", _ci(rw["ci95"]["fallback_rate"])],
                ["in-scope rows predicted OUT_OF_SCOPE", fmt(rw["predicted_out_of_scope"])],
            ],
        ),
        "",
        "Per topic:",
        "",
        _per_topic(rw),
        "",
    ]
    jury = res.get("realworld_test_jury")
    out += [f"### Jury-labelled rows (second table, R5.12) {tag}", ""]
    if jury:
        out += [
            table(
                ["n", "accuracy", "macro F1 (measured)"],
                [[jury["n"], jury["accuracy"], jury["macro_f1"]]],
            ),
            "",
        ]
    else:
        out += ["No `jury_consensus` rows (the LLM jury has not labelled any test rows).", ""]

    out += [
        f"## Routing with fallback (R4.2, R6.5, R6.6) {tag}",
        "",
        f"Threshold t = {fmt(thr['value'], 4)} "
        f"({'qualified' if thr['qualified'] else 'NO t qualified: always fall back'}; "
        f"{thr['reason']}). Stored in `configs/thresholds.yaml` with sha256 "
        f"`{thr.get('sha256', '-')}`. Rows predicted OUT_OF_SCOPE are never routed; "
        "out-of-scope rows count as wrong when routed.",
        "",
        table(
            ["set", "rows", "routed", "routed precision", "coverage", "fallback rate"],
            [
                [
                    name,
                    b["n"],
                    b["routed"],
                    b["precision"] if b["routed"] else None,
                    b["coverage"],
                    b["fallback_rate"],
                ]
                for name, b in (
                    ("dev: realworld_dev + oos_dev (fit)", thr["dev"]),
                    ("test: realworld_test + oos_test", rt["realworld_plus_oos"]),
                    ("test: realworld_test", rw["routing"]),
                    ("test: oos_test", rt["oos"]),
                )
            ],
        ),
        "",
        _best_line(thr),
        "",
        "Routed precision, realworld_test + oos_test, 95% CI: "
        f"{_ci(rt['realworld_plus_oos_precision_ci95'])}. oos_test routed to fallback, 95% CI: "
        f"{_ci(rt['oos_fallback_rate_ci95'])}; oos_test rows predicted OUT_OF_SCOPE: "
        f"{fmt(rt['oos_predicted_out_of_scope'])}.",
        "",
        f"## Calibration (SPEC 6.2) {tag}",
        "",
        f"Chosen: **{cal['method']}** by {cal['cv_folds']}-fold cross-validated ECE on "
        "realworld_dev + oos_dev (top-label confidence; target: the top label is correct, "
        "where the correct label of an out-of-scope row is OUT_OF_SCOPE).",
        "",
        table(
            ["method", "CV ECE (dev)"],
            [[k, v] for k, v in cal["cv_ece"].items()],
        ),
        "",
        f"ECE on realworld_test: before {fmt(rw['ece_raw'])}, after "
        f"{fmt(rw['ece_calibrated'])}. On realworld_test + oos_test: before "
        f"{fmt(rt['ece_realworld_plus_oos_raw'])}, after "
        f"{fmt(rt['ece_realworld_plus_oos_calibrated'])}.",
        "",
        f"![reliability realworld_test]({stem}/{stem}-reliability-realworld_test.png)",
        f"![reliability dev]({stem}/{stem}-reliability-dev.png)",
        f"![confusion realworld_test]({stem}/{stem}-confusion-realworld_test.png)",
        "",
        f"## Validation and dev sets {tag}",
        "",
        table(
            ["set", "rows", "accuracy", "macro F1", "predicted OUT_OF_SCOPE"],
            [
                [
                    f"{n} (picked the model settings, so optimistic)" if n == "b77_val" else n,
                    res[n]["n"],
                    res[n]["accuracy"],
                    res[n]["macro_f1"],
                    res[n]["predicted_out_of_scope"],
                ]
                for n in ("b77_val", "realworld_dev")
            ],
        ),
        "",
    ]
    lat = res.get("latency")
    if lat:
        out += [
            f"## Latency (in-process, this machine, cache off) {tag}",
            "",
            table(
                ["case", "p50 ms", "p95 ms", "samples"],
                [
                    ["single query", lat["single_p50_ms"], lat["single_p95_ms"], lat["n_single"]],
                    [
                        f"batch of {lat['batch_size']}",
                        lat["batch_p50_ms"],
                        lat["batch_p95_ms"],
                        lat["n_batches"],
                    ],
                ],
            ),
            "",
            f"Per query in a batch of {lat['batch_size']} (p50): "
            f"{fmt(lat['batch_p50_per_query_ms'])} ms. "
            f"{meta.get('latency_note') or 'Embedding + logistic regression'}, "
            "end to end on a CPU-only laptop; SPEC N1 "
            f"(p95 <= {meta.get('n1_p95_ms', 30)} ms) is measured server-side in CI, not here.",
            "",
        ]
    if res.get("comparison"):
        out += comparison_section(res["comparison"], tag)
    out += [
        "## Data",
        "",
        table(["file", "md5 (DVC)"], [[k, v] for k, v in meta["data_md5"].items()]),
        "",
    ]
    return "\n".join(out)
