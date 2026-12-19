"""Runtime settings, read from environment variables (and a local .env)."""

from pathlib import Path
from typing import Literal

from pydantic import Field, SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

from support_query_router.models.types import ModelName

PLACEHOLDERS = {"", "changeme"}


class Settings(BaseSettings):
    """Service configuration. Secrets use SecretStr so they never print."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    api_key: SecretStr | None = None
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    environment: str = "local"

    default_model: ModelName = "logreg"
    model_dir: Path = Path("models/serving")
    thresholds_path: Path = Path("configs/thresholds.yaml")
    rate_limit_per_minute: int = Field(default=30, ge=1)
    cache_size: int = Field(default=1000, ge=0)
    cache_ttl_s: float = Field(default=24 * 3600, gt=0)
    metrics_enabled: bool = True  # False: /metrics is not mounted (404)
    kb_dir: Path = Path("kb")
    kb_vectors: Path = Path("models/serving/kb_vectors.npz")  # embedded at image build
    qdrant_url: str | None = None  # unset: build the KB index in process (ADR 0023)
    qdrant_api_key: SecretStr | None = None

    @field_validator("log_level", mode="before")
    @classmethod
    def _upper_log_level(cls, value: object) -> object:
        return value.strip().upper() if isinstance(value, str) else value

    @field_validator("api_key", "qdrant_url", "qdrant_api_key", mode="before")
    @classmethod
    def _placeholder_key_is_unset(cls, value: object) -> object:
        """An empty or placeholder value means unset, never a key that matches."""
        if isinstance(value, SecretStr):
            value = value.get_secret_value()
        if isinstance(value, str) and value.strip() in PLACEHOLDERS:
            return None
        return value
