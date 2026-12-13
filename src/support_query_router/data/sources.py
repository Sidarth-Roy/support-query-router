"""Download pinned source files and verify their SHA-256 (SPEC R5.2)."""

from __future__ import annotations

import hashlib
import shutil
import urllib.request
from collections.abc import Callable
from pathlib import Path
from urllib.parse import urlparse

from support_query_router.data.config import Source

USER_AGENT = "support-query-router-data-pipeline"
CHUNK_BYTES = 1 << 20

Downloader = Callable[[str, Path], None]


class ChecksumError(RuntimeError):
    """A downloaded file does not match the SHA-256 pinned in params.yaml."""


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(CHUNK_BYTES), b""):
            digest.update(chunk)
    return digest.hexdigest()


def http_download(url: str, dest: Path, timeout: float = 120.0) -> None:
    """Stream an https URL to dest."""
    if urlparse(url).scheme != "https":
        raise ValueError(f"refusing non-https URL: {url}")
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})  # noqa: S310
    with (
        urllib.request.urlopen(request, timeout=timeout) as response,  # noqa: S310
        dest.open("wb") as out,
    ):
        shutil.copyfileobj(response, out, CHUNK_BYTES)


def fetch_source(
    key: str, source: Source, raw_dir: Path, downloader: Downloader = http_download
) -> Path:
    """Return the verified local copy of a source, downloading it if needed.

    An existing file with the pinned hash is reused. A download that does not match the
    pinned hash is deleted and the stage fails.
    """
    raw_dir.mkdir(parents=True, exist_ok=True)
    dest = raw_dir / source.local_name(key)
    if dest.exists() and sha256_file(dest) == source.sha256:
        return dest
    partial = dest.with_name(dest.name + ".part")
    downloader(source.url, partial)
    actual = sha256_file(partial)
    if actual != source.sha256:
        partial.unlink()
        raise ChecksumError(
            f"{key}: SHA-256 mismatch for {source.url}: expected {source.sha256}, got {actual}"
        )
    partial.replace(dest)
    return dest
