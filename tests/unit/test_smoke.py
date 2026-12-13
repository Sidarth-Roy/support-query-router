import importlib

import support_query_router

SUBPACKAGES = [
    "data",
    "features",
    "models",
    "training",
    "evaluation",
    "retrieval",
    "serving",
    "monitoring",
]


def test_version_is_a_string() -> None:
    assert isinstance(support_query_router.__version__, str)
    assert support_query_router.__version__


def test_all_subpackages_import() -> None:
    for name in SUBPACKAGES:
        importlib.import_module(f"support_query_router.{name}")
