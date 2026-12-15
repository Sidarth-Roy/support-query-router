"""GET /metrics: request, latency, confidence, fallback and cache metrics; never query text."""

from pathlib import Path

from prometheus_client import REGISTRY
from test_serving_app import client, post


def value(name: str, **labels: str) -> float:
    return REGISTRY.get_sample_value(name, labels) or 0.0


def test_classify_is_counted_by_model_topic_and_routing(tmp_path: Path) -> None:
    c = client(tmp_path)
    routed = {"model": "logreg", "topic": "CARD_ORDER", "routed": "true"}
    fallback = {"model": "logreg", "topic": "OUT_OF_SCOPE", "routed": "false"}
    before = {
        "routed": value("sqr_predictions_total", **routed),
        "fallback": value("sqr_predictions_total", **fallback),
        "hits": value("sqr_cache_hits_total", model="logreg"),
        "latency": value("sqr_classify_latency_seconds_count", model="logreg"),
        "conf": value("sqr_confidence_count", model="logreg"),
        "ok": value("sqr_http_requests_total", path="/v1/classify", status="200"),
        "401": value("sqr_http_requests_total", path="/v1/classify", status="401"),
    }
    assert post(c, {"query": "order a new card"}).status_code == 200
    assert post(c, {"query": "order a new card"}).status_code == 200  # cache hit
    assert post(c, {"query": "what is the weather"}).status_code == 200
    assert post(c, {"query": "x"}, key="wrong").status_code == 401

    assert value("sqr_predictions_total", **routed) - before["routed"] == 2
    assert value("sqr_predictions_total", **fallback) - before["fallback"] == 1
    assert value("sqr_cache_hits_total", model="logreg") - before["hits"] == 1
    assert value("sqr_classify_latency_seconds_count", model="logreg") - before["latency"] == 3
    assert value("sqr_confidence_count", model="logreg") - before["conf"] == 3
    ok = value("sqr_http_requests_total", path="/v1/classify", status="200") - before["ok"]
    assert ok == 3
    assert value("sqr_http_requests_total", path="/v1/classify", status="401") - before["401"] == 1


def test_metrics_endpoint_is_open_and_has_no_query_text(tmp_path: Path) -> None:
    c = client(tmp_path)
    post(c, {"query": "order a card for jane.doe@example.com"})
    c.get("/no/such/path/jane")
    response = c.get("/metrics")
    assert response.status_code == 200
    assert response.headers["content-type"].startswith("text/plain")
    assert "sqr_predictions_total" in response.text
    assert 'path="other"' in response.text
    assert "jane" not in response.text
    assert "/metrics" not in c.get("/openapi.json").json()["paths"]
