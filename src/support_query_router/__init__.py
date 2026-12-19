"""support-query-router: route bank support questions to the right help documents."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("support-query-router")
except PackageNotFoundError:  # pragma: no cover - only when running from a raw checkout
    __version__ = "0.7.1"

__all__ = ["__version__"]
