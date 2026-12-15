"""GET /metrics: request, latency, confidence, fallback and cache metrics; never query text."""

from pathlib import Path

from fastapi.testclient import TestClient
from test_serving_app import client, post, three_dims  # noqa: F401  (autouse: 3-d test vectors)


def value(c: TestClient, name: str, **labels: str) -> float:
    registry = c.app.state.metrics.registry  # type: ignore[attr-defined]
    return registry.get_sample_value(name, labels) or 0.0


def test_classify_is_counted_by_model_topic_and_routing(tmp_path: Path) -> None:
    c = client(tmp_path)
    assert post(c, {"query": "order a new card"}).status_code == 200
    assert post(c, {"query": "order a new card"}).status_code == 200  # cache hit
    assert post(c, {"query": "what is the weather"}).status_code == 200
    assert post(c, {"query": "x"}, key="wrong").status_code == 401

    routed = {"model": "logreg", "topic": "CARD_ORDER", "routed": "true"}
    fallback = {"model": "logreg", "topic": "OUT_OF_SCOPE", "routed": "false"}
    assert value(c, "sqr_predictions_total", **routed) == 2
    assert value(c, "sqr_predictions_total", **fallback) == 1
    assert value(c, "sqr_cache_hits_total", model="logreg") == 1
    assert value(c, "sqr_classify_latency_seconds_count", model="logreg") == 3
    assert value(c, "sqr_confidence_count", model="logreg") == 3
    assert value(c, "sqr_http_requests_total", path="/v1/classify", status="200") == 3
    assert value(c, "sqr_http_requests_total", path="/v1/classify", status="401") == 1


def test_metrics_endpoint_is_open_and_has_only_sqr_metrics(tmp_path: Path) -> None:
    c = client(tmp_path)
    post(c, {"query": "order a card for jane.doe@example.com"})
    c.get("/no/such/path/jane")
    response = c.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert "sqr_predictions_total" in response.text
    assert 'path="other"' in response.text
    assert "jane" not in response.text
    assert "process_" not in response.text and "python_info" not in response.text
    assert "/metrics" not in c.get("/openapi.json").json()["paths"]


def test_metrics_can_be_turned_off(tmp_path: Path) -> None:
    c = client(tmp_path, metrics_enabled=False)
    assert c.get("/metrics").status_code == 404
    assert post(c, {"query": "order a new card"}).status_code == 200
