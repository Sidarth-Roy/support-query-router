from fastapi.testclient import TestClient

from support_query_router.serving.app import app, create_app
from support_query_router.serving.settings import Settings


def test_healthz_returns_ok() -> None:
    response = TestClient(app).get("/healthz")
    assert response.status_code == 200
    assert response.json() == {"status": "ok"}


def test_create_app_accepts_settings() -> None:
    custom = create_app(Settings(environment="test"))
    assert custom.state.settings.environment == "test"
    assert TestClient(custom).get("/healthz").json() == {"status": "ok"}


def test_unknown_route_is_404() -> None:
    assert TestClient(app).get("/nope").status_code == 404
