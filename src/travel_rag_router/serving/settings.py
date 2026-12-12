"""Runtime settings, read from environment variables (and a local .env)."""

from typing import Literal

from pydantic import SecretStr, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PLACEHOLDERS = {"", "changeme"}


class Settings(BaseSettings):
    """Service configuration. Secrets use SecretStr so they never print."""

    model_config = SettingsConfigDict(env_file=".env", extra="ignore")

    api_key: SecretStr | None = None
    log_level: Literal["DEBUG", "INFO", "WARNING", "ERROR", "CRITICAL"] = "INFO"
    environment: str = "local"

    @field_validator("log_level", mode="before")
    @classmethod
    def _upper_log_level(cls, value: object) -> object:
        return value.strip().upper() if isinstance(value, str) else value

    @field_validator("api_key", mode="before")
    @classmethod
    def _placeholder_key_is_unset(cls, value: object) -> object:
        """An empty or placeholder key means "no key", never a key that matches."""
        if isinstance(value, SecretStr):
            value = value.get_secret_value()
        if isinstance(value, str) and value.strip() in PLACEHOLDERS:
            return None
        return value
