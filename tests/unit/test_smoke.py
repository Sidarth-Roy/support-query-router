import importlib

import travel_rag_router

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
    assert isinstance(travel_rag_router.__version__, str)
    assert travel_rag_router.__version__


def test_all_subpackages_import() -> None:
    for name in SUBPACKAGES:
        importlib.import_module(f"travel_rag_router.{name}")
