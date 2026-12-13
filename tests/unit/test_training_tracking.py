import hashlib
from pathlib import Path

from support_query_router.training.tracking import (
    LOCAL_TRACKING_URI,
    data_hashes,
    file_md5,
    file_sha256,
    git_sha,
    resolve_tracking_uri,
)


def test_resolve_tracking_uri_defaults_to_local_sqlite() -> None:
    assert resolve_tracking_uri({}) == LOCAL_TRACKING_URI
    assert resolve_tracking_uri({"MLFLOW_TRACKING_URI": "  "}) == LOCAL_TRACKING_URI
    assert resolve_tracking_uri({"MLFLOW_TRACKING_URI": "changeme"}) == LOCAL_TRACKING_URI
    assert (
        resolve_tracking_uri(
            {"MLFLOW_TRACKING_URI": "https://mlflow.example.com/changeme/x.mlflow"}
        )
        == LOCAL_TRACKING_URI
    )
    assert (
        resolve_tracking_uri({"MLFLOW_TRACKING_URI": "https://h/x.mlflow"}) == "https://h/x.mlflow"
    )


def test_hashes_match_hashlib(tmp_path: Path) -> None:
    f = tmp_path / "f.bin"
    f.write_bytes(b"abc" * 1000)
    assert file_md5(f) == hashlib.md5(b"abc" * 1000, usedforsecurity=False).hexdigest()
    assert file_sha256(f) == hashlib.sha256(b"abc" * 1000).hexdigest()
    assert data_hashes({"x": f}) == {"data.x.md5": file_md5(f)}


def test_git_sha(tmp_path: Path) -> None:
    sha = git_sha(Path(__file__).parent)
    assert len(sha.split("-")[0]) == 40
    assert git_sha(tmp_path / "missing") == "unknown"
