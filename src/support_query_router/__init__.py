"""support-query-router: route airline support questions to the right policy documents."""

from importlib.metadata import PackageNotFoundError, version

try:
    __version__ = version("support-query-router")
except PackageNotFoundError:  # pragma: no cover - only when running from a raw checkout
    __version__ = "0.0.0"

__all__ = ["__version__"]
