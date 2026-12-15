"""POST /v1/classify and /v1/search with a tiny fitted logreg, a keyword embedder (no real
model) and an in-process index over two KB chunks."""

import dataclasses
import json
from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from fastapi.testclient import TestClient
from qdrant_client import QdrantClient
from qdrant_client import models as qmodels
from sklearn.linear_model import LogisticRegression

from support_query_router.evaluation.thresholds import write_threshold_entry
from support_query_router.models.types import Prediction
from support_query_router.retrieval import index as index_module
from support_query_router.serving import bundle as bundle_module
from support_query_router.serving import export
from support_query_router.serving import kb_index as kb_index_module
from support_query_router.serving.app import create_app, index_for, load_models
from support_query_router.serving.bundle import (
    BUNDLE_FILE,
    BundleHashMismatch,
    LinearModel,
    ServedModel,
    load_logreg,
    read_bundle,
    write_bundle,
)
from support_query_router.serving.kb_index import KbIndex, SavedVectors, load_index, save_vectors
from support_query_router.serving.settings import Settings
from support_query_router.training.registry import ResolvedModel

KEY = "test-key"
URI = "models:/support-router-logreg/7"
WORDS = ("card", "transfer")
KB = {
    "CARD_ORDER/card_order-001.md": ("card_order-001", "CARD_ORDER", "Order a card"),
    "TRANSFERS/transfers-001.md": ("transfers-001", "TRANSFERS", "Send a transfer"),
}

pytestmark = pytest.mark.filterwarnings("ignore:Payload indexes have no effect")


@pytest.fixture(autouse=True)
def three_dims(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(index_module, "DIM", 3)  # KeywordEmbedder vectors have 3 dimensions


class KeywordEmbedder:
    model_name = "fake/keyword"

    def embed(self, texts: Sequence[str]) -> np.ndarray:
        out = np.zeros((len(texts), 3), dtype=np.float32)
        for i, text in enumerate(texts):
            hits = [j for j, word in enumerate(WORDS) if word in text.lower()]
            out[i, hits[0] if hits else 2] = 1.0
        return out


def write_kb(root: Path) -> Path:
    for rel, (chunk_id, topic, title) in KB.items():
        path = root / "kb" / rel
        path.parent.mkdir(parents=True, exist_ok=True)
        meta = f"id: {chunk_id}\ntopic: {topic}\ntitle: {title}\nversion: 1\n"
        path.write_text(f"---\n{meta}---\nAbout {title.lower()}.\n", encoding="utf-8")
    return root / "kb"


def kb_settings(tmp: Path, **overrides: Any) -> Settings:
    values = {"kb_dir": write_kb(tmp), "kb_vectors": tmp / "none.npz", "qdrant_url": None}
    values.update(overrides)
    return Settings(_env_file=None, **values)  # type: ignore[call-arg]


def kb_index(tmp: Path) -> KbIndex:
    index = load_index(kb_settings(tmp), KeywordEmbedder())
    assert index is not None and index.ready()
    return index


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
        "kb_dir": write_kb(tmp),
        "kb_vectors": tmp / "none.npz",
        "qdrant_url": None,
    }
    return Settings(_env_file=None, **{**values, **overrides})  # type: ignore[call-arg]


def served(tmp: Path, **kwargs: Any) -> ServedModel:
    settings = write_model_files(tmp, **kwargs)
    return load_logreg(settings.model_dir, settings.thresholds_path, KeywordEmbedder())


def client(
    tmp: Path,
    models: dict[str, ServedModel] | None = None,
    index: KbIndex | str | None = "build",
    **overrides: Any,
) -> TestClient:
    settings = write_model_files(tmp, **overrides)
    if models is None:
        models = {"logreg": served(tmp)}
    kb = kb_index(tmp) if index == "build" else index
    assert kb is None or isinstance(kb, KbIndex)
    return TestClient(create_app(settings, models, kb))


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
        hits = search(c, {"query": "send a transfer"}).json()["results"]
    assert [h["chunk_id"] for h in hits] == ["transfers-001"]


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


def search(c: TestClient, body: Any) -> Any:
    return c.post("/v1/search", json=body, headers={"X-API-Key": KEY})


def test_search_routed_query_uses_its_topic_only(tmp_path: Path) -> None:
    with client(tmp_path) as c:
        r = search(c, {"query": "I need a new card", "k": 5})
    assert r.status_code == 200
    body = r.json()
    assert body["classification"]["topic"] == "CARD_ORDER"
    assert body["classification"]["routed"] is True
    assert body["filter_applied"] is True
    assert [h["chunk_id"] for h in body["results"]] == ["card_order-001"]
    hit = body["results"][0]
    assert (hit["topic"], hit["title"], hit["text"]) == (
        "CARD_ORDER",
        "Order a card",
        "About order a card.",
    )
    assert r.headers["X-Request-ID"] == body["classification"]["request_id"]


@pytest.mark.parametrize(
    ("query", "threshold", "qualified"),
    [
        ("what is the weather", 0.4, True),  # predicts OUT_OF_SCOPE
        ("I need a new card", 0.999, True),  # confidence below the threshold
        ("I need a new card", 0.4, False),  # threshold not qualified
    ],
    ids=["out_of_scope", "low_confidence", "unqualified"],
)
def test_search_unrouted_query_searches_everything(
    tmp_path: Path, query: str, threshold: float, qualified: bool
) -> None:
    model = served(tmp_path)
    models = {"logreg": ServedModel(model.classifier, "7", threshold, qualified, "h")}
    with client(tmp_path, models) as c:
        body = search(c, {"query": query}).json()
    assert body["classification"]["routed"] is False
    assert body["filter_applied"] is False
    assert len(body["results"]) == 2


def test_search_429_above_the_rate_limit(tmp_path: Path) -> None:
    with client(tmp_path, rate_limit_per_minute=2) as c:
        codes = [search(c, {"query": "card"}).status_code for _ in range(3)]
    assert codes == [200, 200, 429]


def test_search_classifier_error_is_unfiltered(
    tmp_path: Path, caplog: pytest.LogCaptureFixture
) -> None:
    class Broken:
        def predict(self, texts: Sequence[str]) -> list[Prediction]:
            if texts != ["warm up"]:
                raise RuntimeError(texts[0])
            return []

    with client(tmp_path, {"logreg": ServedModel(Broken(), "7", 0.4, True, "h")}) as c:
        r = search(c, {"query": "secret card question"})
        logged = caplog.text
        classify = post(c, {"query": "secret card question"})
    assert r.status_code == 200
    assert r.json()["classification"] is None
    assert r.json()["filter_applied"] is False
    assert len(r.json()["results"]) == 2
    assert "RuntimeError" in logged
    assert "secret" not in logged
    assert classify.status_code == 500  # /v1/classify is unchanged


def test_search_k_limits_results_and_is_validated(tmp_path: Path) -> None:
    with client(tmp_path) as c:
        assert len(search(c, {"query": "weather", "k": 1}).json()["results"]) == 1
        for bad in (0, 21, "x"):
            assert search(c, {"query": "weather", "k": bad}).status_code == 422
        assert search(c, {"query": "weather", "extra": 1}).status_code == 422


def test_search_without_a_prediction_is_unfiltered(tmp_path: Path) -> None:
    models = {"logreg": ServedModel(Counting(None, result=[]), "7", 0.4, True, "h")}
    with client(tmp_path, models) as c:
        r = search(c, {"query": "I need a new card"})
    assert r.status_code == 200
    assert r.json()["classification"] is None
    assert r.json()["filter_applied"] is False
    assert len(r.json()["results"]) == 2


def test_search_needs_a_key(tmp_path: Path) -> None:
    with client(tmp_path) as c:
        assert c.post("/v1/search", json={"query": "card"}).status_code == 401


def test_search_503_and_not_ready_without_an_index(tmp_path: Path) -> None:
    with client(tmp_path, index=None) as c:
        assert search(c, {"query": "card"}).status_code == 503
        assert c.get("/readyz").status_code == 503
    with client(tmp_path, models={}) as c:
        assert search(c, {"query": "card"}).status_code == 503


def test_not_ready_when_the_collection_is_gone(tmp_path: Path) -> None:
    kb = kb_index(tmp_path)
    kb.client.delete_collection(index_module.COLLECTION)
    with client(tmp_path, index=kb) as c:
        assert c.get("/readyz").status_code == 503


def test_no_kb_files_means_no_index(tmp_path: Path) -> None:
    settings = Settings(_env_file=None, kb_dir=tmp_path)  # type: ignore[call-arg]
    assert load_index(settings, KeywordEmbedder()) is None


def test_no_logreg_means_no_index(tmp_path: Path) -> None:
    assert index_for(kb_settings(tmp_path), {}) is None


def server_index(tmp: Path, monkeypatch: pytest.MonkeyPatch, server: QdrantClient) -> KbIndex:
    monkeypatch.setattr(kb_index_module, "QdrantClient", lambda **kwargs: server)
    kb = load_index(kb_settings(tmp, qdrant_url="http://qdrant:6333"), KeywordEmbedder())
    assert kb is not None
    return kb


def kb_chunks(kb_dir: Path) -> list[Any]:
    return [kb_index_module.parse_chunk(p) for p in kb_index_module.chunk_paths(kb_dir)]


def test_server_collection_is_ready_only_when_it_matches(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    server = QdrantClient(location=":memory:")
    kb = server_index(tmp_path, monkeypatch, server)
    chunks = kb_chunks(tmp_path / "kb")
    index_module.build_index(server, chunks, KeywordEmbedder())  # as `task index` does
    assert kb.ready() is True

    edited = [chunks[0], dataclasses.replace(chunks[1], body="Edited.")]
    index_module.build_index(server, edited, KeywordEmbedder())  # same count, other text
    assert kb.ready() is False

    other = KeywordEmbedder()
    other.model_name = "other/model"
    index_module.build_index(server, chunks, other)
    assert kb.ready() is False

    server.delete_collection(index_module.COLLECTION)  # built before metadata was stored
    server.create_collection(
        index_module.COLLECTION,
        vectors_config=qmodels.VectorParams(size=3, distance=qmodels.Distance.COSINE),
    )
    server.upsert(
        index_module.COLLECTION,
        [qmodels.PointStruct(id=index_module.point_id(c.id), vector=[1, 0, 0]) for c in chunks],
    )
    assert kb.ready() is False


def test_qdrant_url_uses_the_server_collection(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    made: dict[str, Any] = {}

    def fake_client(**kwargs: Any) -> QdrantClient:
        made.update(kwargs)
        return QdrantClient(location=":memory:")  # empty: nothing is built for a server

    monkeypatch.setattr("support_query_router.serving.kb_index.QdrantClient", fake_client)
    settings = kb_settings(tmp_path, qdrant_url="http://qdrant:6333", qdrant_api_key="secret")
    kb = load_index(settings, KeywordEmbedder())
    assert kb is not None
    assert made == {"url": "http://qdrant:6333", "api_key": "secret"}
    assert kb.ready() is False  # `task index` builds the server collection, the API does not


@pytest.mark.parametrize("value", ["", "changeme"])
def test_placeholder_qdrant_url_means_local(tmp_path: Path, value: str) -> None:
    assert kb_settings(tmp_path, qdrant_url=value).qdrant_url is None


class Refusing(KeywordEmbedder):
    def embed(self, texts: Sequence[str]) -> np.ndarray:
        raise AssertionError("the KB must come from the saved vectors")


def test_saved_vectors_are_used_instead_of_embedding(tmp_path: Path) -> None:
    kb_dir = write_kb(tmp_path)
    chunks = [kb_index_module.parse_chunk(p) for p in kb_index_module.chunk_paths(kb_dir)]
    save_vectors(chunks, KeywordEmbedder(), tmp_path / "v.npz")
    kb = load_index(kb_settings(tmp_path, kb_vectors=tmp_path / "v.npz"), Refusing())
    assert kb is not None and kb.ready()


def test_saved_vectors_must_match_the_kb_and_the_model(tmp_path: Path) -> None:
    kb_dir = write_kb(tmp_path)
    chunks = [kb_index_module.parse_chunk(p) for p in kb_index_module.chunk_paths(kb_dir)]
    save_vectors(chunks[:1], KeywordEmbedder(), tmp_path / "v.npz")
    with pytest.raises(ValueError, match="do not match"):
        load_index(kb_settings(tmp_path, kb_vectors=tmp_path / "v.npz"), KeywordEmbedder())
    save_vectors(chunks, KeywordEmbedder(), tmp_path / "v.npz")
    other = KeywordEmbedder()
    other.model_name = "other/model"
    with pytest.raises(ValueError, match="KB vectors are from fake/keyword"):
        load_index(kb_settings(tmp_path, kb_vectors=tmp_path / "v.npz"), other)


def test_saved_vectors_for_an_edited_chunk_fail_startup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    vectors = tmp_path / "v.npz"
    settings = write_model_files(tmp_path, kb_vectors=vectors)
    save_vectors(kb_chunks(settings.kb_dir), KeywordEmbedder(), vectors)
    path = settings.kb_dir / "TRANSFERS" / "transfers-001.md"
    path.write_text(path.read_text(encoding="utf-8").replace("About", "Edited"), encoding="utf-8")
    with pytest.raises(ValueError, match="do not match"):
        load_index(settings, KeywordEmbedder())
    monkeypatch.setattr(bundle_module, "FastEmbedEmbedder", lambda name: KeywordEmbedder())
    with pytest.raises(ValueError, match="do not match"), TestClient(create_app(settings)):
        pass


def test_cli_writes_vectors(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(kb_index_module, "FastEmbedEmbedder", lambda *a, **k: KeywordEmbedder())
    out = tmp_path / "out" / "v.npz"
    assert kb_index_module.main([str(write_kb(tmp_path)), str(out)]) == 0
    assert SavedVectors(out).vectors.shape == (2, 3)
