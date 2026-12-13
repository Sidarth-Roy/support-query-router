import hashlib
import io
from pathlib import Path
from typing import Any

import pytest

from support_query_router.data import sources
from support_query_router.data.config import Source
from support_query_router.data.sources import (
    ChecksumError,
    fetch_source,
    http_download,
    sha256_file,
)

PAYLOAD = b"instruction,intent\nhello,check_in\n"
REV = "a" * 40


def _source(payload: bytes = PAYLOAD) -> Source:
    return Source(
        repo="org/ds",
        revision=REV,
        file="sub/data.csv",
        sha256=hashlib.sha256(payload).hexdigest(),
        licence="test",
    )


def test_url_and_local_name() -> None:
    source = _source()
    assert source.url == f"https://huggingface.co/datasets/org/ds/resolve/{REV}/sub/data.csv"
    assert source.local_name("bitext") == "bitext.csv"


def test_fetch_downloads_verifies_and_then_reuses(tmp_path: Path) -> None:
    calls: list[str] = []

    def fake(url: str, dest: Path) -> None:
        calls.append(url)
        dest.write_bytes(PAYLOAD)

    path = fetch_source("bitext", _source(), tmp_path / "raw", downloader=fake)
    assert path.read_bytes() == PAYLOAD
    assert sha256_file(path) == _source().sha256
    fetch_source("bitext", _source(), tmp_path / "raw", downloader=fake)
    assert len(calls) == 1  # second call reuses the verified file


def test_fetch_rejects_checksum_mismatch(tmp_path: Path) -> None:
    def fake(url: str, dest: Path) -> None:
        dest.write_bytes(b"tampered")

    with pytest.raises(ChecksumError, match="SHA-256 mismatch"):
        fetch_source("bitext", _source(), tmp_path, downloader=fake)
    assert list(tmp_path.iterdir()) == []


def test_http_download_refuses_non_https(tmp_path: Path) -> None:
    with pytest.raises(ValueError, match="non-https"):
        http_download("http://example.com/x", tmp_path / "x")


def test_http_download_streams_response(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    seen: dict[str, Any] = {}

    def fake_urlopen(request: Any, timeout: float) -> io.BytesIO:
        seen["agent"] = request.get_header("User-agent")
        seen["timeout"] = timeout
        return io.BytesIO(PAYLOAD)

    monkeypatch.setattr(sources.urllib.request, "urlopen", fake_urlopen)
    http_download("https://huggingface.co/x", tmp_path / "x", timeout=5)
    assert (tmp_path / "x").read_bytes() == PAYLOAD
    assert seen == {"agent": sources.USER_AGENT, "timeout": 5}


@pytest.mark.live
def test_live_download_of_pinned_clinc_readme(tmp_path: Path) -> None:
    from support_query_router.data.config import load_params

    repo = Path(__file__).resolve().parents[2]
    params = load_params(repo / "params.yaml")
    path = fetch_source("clinc_readme", params.sources["clinc_readme"], tmp_path)
    assert sha256_file(path) == params.sources["clinc_readme"].sha256
