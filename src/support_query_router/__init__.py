"""support-query-router: route bank support questions to the right help documents."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("support-query-router")
except PackageNotFoundError:  # pragma: no cover - only when running from a raw checkout
    __version__ = "0.2.0"

__all__ = ["__version__"]
