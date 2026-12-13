"""FastAPI application. T-104 ships /healthz only (SPEC section 8)."""

from fastapi import FastAPI

from support_query_router import __version__
from support_query_router.serving.settings import Settings


def create_app(settings: Settings | None = None) -> FastAPI:
    """Build the application."""
    resolved = settings or Settings()
    app = FastAPI(title="support-query-router", version=__version__)
    app.state.settings = resolved

    @app.get("/healthz")
    def healthz() -> dict[str, str]:
        return {"status": "ok"}

    return app


app = create_app()
