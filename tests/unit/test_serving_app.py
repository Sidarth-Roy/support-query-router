"""POST /v1/classify with a tiny fitted logreg and a keyword embedder (no real model)."""

import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from sklearn.linear_model import LogisticRegression

from support_query_router.evaluation.thresholds import write_threshold_entry
from support_query_router.models.types import Prediction
from support_query_router.serving import bundle as bundle_module
from support_query_router.serving import export
from support_query_router.serving.app import create_app, load_models
from support_query_router.serving.bundle import (
    BUNDLE_FILE,
    BundleHashMismatch,
    LinearModel,
    ServedModel,
    load_logreg,
    read_bundle,
    write_bundle,
)
from support_query_router.serving.settings import Settings
from support_query_router.training.registry import ResolvedModel

KEY = "test-key"
URI = "models:/support-router-logreg/7"
WORDS = ("card", "transfer")


class KeywordEmbedder:
    model_name = "fake/keyword"

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), 3), dtype=np.float32)
        for i, text in enumerate(texts):
            hits = [j for j, word in enumerate(WORDS) if word in text.lower()]
            out[i, hits[0] if hits else 2] = 1.0
        return out


def tiny_model() -> LogisticRegression:
    x = np.repeat(np.eye(3), 5, axis=0) + np.random.default_rng(0).normal(0, 0.05, (15, 3))
    y = ["CARD_ORDER"] * 5 + ["TRANSFERS"] * 5 + ["OUT_OF_SCOPE"] * 5
    return LogisticRegression().fit(x, y)


def write_model_files(
    tmp: Path, *, qualified: bool = True, uri: str = URI, **overrides: Any
) -> Settings:
    write_bundle(
        tmp / BUNDLE_FILE,
        tiny_model(),
        name="logreg",
        version="7",
        registry_uri=URI,
        run_id="run",
        source_sha256="abc",
        embedding_model="fake/keyword",
    )
    entry = {"threshold": 0.4, "qualified": qualified, "calibration": {"method": "none"}}
    write_threshold_entry("logreg", {**entry, "model_uri": uri}, tmp / "thresholds.yaml")
    values = {
        "api_key": KEY,
        "model_dir": tmp,
        "thresholds_path": tmp / "thresholds.yaml",
        "rate_limit_per_minute": 100,
    }
    return Settings(_env_file=None, **{**values, **overrides})  # type: ignore[call-arg]


def served(tmp: Path, **kwargs: Any) -> ServedModel:
    settings = write_model_files(tmp, **kwargs)
    return load_logreg(settings.model_dir, settings.thresholds_path, KeywordEmbedder())


def client(tmp: Path, models: dict[str, ServedModel] | None = None, **overrides: Any) -> TestClient:
    settings = write_model_files(tmp, **overrides)
    if models is None:
        models = {"logreg": served(tmp)}
    return TestClient(create_app(settings, models))


def post(c: TestClient, body: Any, key: str | None = KEY, **headers: str) -> Any:
    if key is not None:
        headers["X-API-Key"] = key
    return c.post("/v1/classify", json=body, headers=headers)


def test_classify_routes_a_confident_topic(tmp_path: Path) -> None:
    with client(tmp_path) as c:
        r = post(c, {"query": "I need a new card"})
    assert r.status_code == 200
    body = r.json()
    assert body["topic"] == "CARD_ORDER"
    assert body["routed"] is True
    assert body["confidence"] >= body["threshold"] == 0.4
    assert body["model"] == "logreg"
    assert body["model_version"] == "7"
    assert body["latency_ms"] >= 0
    assert r.headers["X-Request-ID"] == body["request_id"]


def test_out_of_scope_is_never_routed(tmp_path: Path) -> None:
    with client(tmp_path) as c:
        body = post(c, {"query": "what is the weather", "model": "logreg"}).json()
    assert body["topic"] == "OUT_OF_SCOPE"
    assert body["routed"] is False


def test_unqualified_threshold_never_routes(tmp_path: Path) -> None:
    models = {"logreg": served(tmp_path, qualified=False)}
    with client(tmp_path, models) as c:
        body = post(c, {"query": "I need a new card"}).json()
    assert body["topic"] == "CARD_ORDER"
    assert body["routed"] is False


def test_request_id_is_echoed_or_generated(tmp_path: Path) -> None:
    with client(tmp_path) as c:
        echoed = post(c, {"query": "card"}, **{"X-Request-ID": "abc-123"})
        replaced = post(c, {"query": "card"}, **{"X-Request-ID": "x" * 200})
        health = c.get("/healthz")
    assert echoed.headers["X-Request-ID"] == echoed.json()["request_id"] == "abc-123"
    assert len(replaced.headers["X-Request-ID"]) == 32
    assert "X-Request-ID" in health.headers


@pytest.mark.parametrize(
    ("key", "server_key"), [(None, KEY), ("wrong", KEY), (KEY, None), ("ключ", KEY)]
)
def test_401_without_a_valid_key(tmp_path: Path, key: str | None, server_key: Any) -> None:
    with client(tmp_path, api_key=server_key) as c:
        r = c.post(
            "/v1/classify",
            json={"query": "card"},
            headers={"X-API-Key": key.encode()} if key else {},
        )
    assert r.status_code == 401
    assert r.headers["content-type"] == "application/problem+json"
    assert "X-Request-ID" in r.headers


def test_auth_is_checked_before_the_body(tmp_path: Path) -> None:
    with client(tmp_path) as c:
        assert post(c, {"query": ""}, key=None).status_code == 401


@pytest.mark.parametrize(
    "body",
    [
        {},
        {"query": ""},
        {"query": "   "},
        {"query": "a" * 513},
        {"query": "card", "model": "gpt"},
        {"query": "card", "k": 5},
        {"query": 5},
    ],
)
def test_422_on_invalid_input(tmp_path: Path, body: Any) -> None:
    with client(tmp_path) as c:
        r = post(c, body)
    assert r.status_code == 422
    assert r.headers["content-type"] == "application/problem+json"
    assert r.json()["status"] == 422
    assert "aaaa" not in r.text  # the input is never echoed back


def test_512_chars_is_accepted(tmp_path: Path) -> None:
    with client(tmp_path) as c:
        assert post(c, {"query": "card " + "a" * 507}).status_code == 200


def test_429_above_the_rate_limit(tmp_path: Path) -> None:
    with client(tmp_path, rate_limit_per_minute=2) as c:
        codes = [post(c, {"query": "card"}).status_code for _ in range(3)]
        last = post(c, {"query": "card"})
    assert codes == [200, 200, 429]
    assert 1 <= int(last.headers["Retry-After"]) <= 60


class Counting:
    def __init__(self, inner: Any, result: list[Prediction] | None = None) -> None:
        self.inner = inner
        self.calls = 0
        self.result = result

    def predict(self, texts: Sequence[str]) -> list[Prediction]:
        self.calls += 1
        return self.inner.predict(texts) if self.result is None else self.result


def test_cache_reuses_the_classification(tmp_path: Path) -> None:
    model = served(tmp_path)
    counting = Counting(model.classifier)
    models = {"logreg": ServedModel(counting, "7", 0.4, True, "h")}
    with client(tmp_path, models) as c:
        warm = counting.calls
        first = post(c, {"query": "new  card"}).json()
        second = post(c, {"query": " new card "}).json()
    assert counting.calls - warm == 1
    assert first["topic"] == second["topic"]
    assert first["request_id"] != second["request_id"]


def test_cache_can_be_turned_off(tmp_path: Path) -> None:
    model = served(tmp_path)
    counting = Counting(model.classifier)
    models = {"logreg": ServedModel(counting, "7", 0.4, True, "h")}
    with client(tmp_path, models, cache_size=0) as c:
        warm = counting.calls
        post(c, {"query": "card"})
        post(c, {"query": "card"})
    assert counting.calls - warm == 2


def test_503_when_the_model_is_not_loaded(tmp_path: Path) -> None:
    with client(tmp_path) as c:
        r = post(c, {"query": "card", "model": "encoder"})
        ready = c.get("/readyz")
    assert r.status_code == 503
    assert ready.status_code == 200
    with client(tmp_path, models={}) as c:
        assert c.get("/readyz").status_code == 503


def test_504_when_the_classifier_returns_nothing(tmp_path: Path) -> None:
    models = {"logreg": ServedModel(Counting(None, result=[]), "7", 0.4, True, "h")}
    with client(tmp_path, models) as c:
        assert post(c, {"query": "card"}).status_code == 504


def test_500_is_a_problem_with_a_request_id(tmp_path: Path) -> None:
    class Broken:
        def predict(self, texts: Sequence[str]) -> list[Prediction]:
            raise RuntimeError("boom")

    c = client(tmp_path, {"logreg": ServedModel(Broken(), "7", 0.4, True, "h")})
    r = post(c, {"query": "card"})
    assert r.status_code == 500
    assert r.json()["detail"] == "internal error"
    assert "X-Request-ID" in r.headers


def test_body_size_limits(tmp_path: Path) -> None:
    headers = {"X-API-Key": KEY, "Content-Type": "application/json"}
    with client(tmp_path) as c:
        big = c.post("/v1/classify", content=b" " * 20_000, headers=headers)
        chunked = c.post("/v1/classify", content=iter([b'{"query": "card"}']), headers=headers)
    assert big.status_code == 413
    assert chunked.status_code == 411


def test_startup_loads_the_model_files(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    settings = write_model_files(tmp_path)
    monkeypatch.setattr(bundle_module, "FastEmbedEmbedder", lambda name: KeywordEmbedder())
    with TestClient(create_app(settings)) as c:
        assert c.get("/readyz").status_code == 200
        assert post(c, {"query": "send a transfer"}).json()["topic"] == "TRANSFERS"


def test_no_model_file_means_no_models(tmp_path: Path) -> None:
    assert load_models(Settings(_env_file=None, model_dir=tmp_path)) == {}  # type: ignore[call-arg]


def test_bundle_matches_sklearn_and_detects_edits(tmp_path: Path) -> None:
    clf = tiny_model()
    path = tmp_path / BUNDLE_FILE
    write_bundle(path, clf, version="1")
    data = read_bundle(path)
    copy = LinearModel(data["classes"], data["coef"], data["intercept"])
    x = np.random.default_rng(1).normal(size=(4, 3))
    np.testing.assert_allclose(copy.decision_function(x), clf.decision_function(x))
    data["version"] = "2"
    path.write_text(json.dumps(data), encoding="utf-8")
    with pytest.raises(BundleHashMismatch):
        read_bundle(path)


def test_thresholds_must_match_the_model_version(tmp_path: Path) -> None:
    write_model_files(tmp_path, uri="models:/support-router-logreg/8")
    with pytest.raises(ValueError, match="thresholds are for"):
        load_logreg(tmp_path, tmp_path / "thresholds.yaml", KeywordEmbedder())


def test_export_writes_a_loadable_bundle(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    resolved = ResolvedModel(
        uri="models:/support-router-logreg@champion",
        name="support-router-logreg",
        version="7",
        run_id="run",
        params={},
        tags={"model_sha256": "abc", "embedding_model": "fake/keyword"},
    )
    monkeypatch.setattr(export, "resolve_model", lambda uri: resolved)
    monkeypatch.setattr(export, "load_sklearn_checked", lambda r: tiny_model())
    monkeypatch.setattr(export.mlflow, "set_tracking_uri", lambda uri: None)
    assert export.main(["--model", resolved.uri, "--out", str(tmp_path)]) == 0
    data = read_bundle(tmp_path / BUNDLE_FILE)
    assert data["registry_uri"] == URI
    assert data["source_sha256"] == "abc"
