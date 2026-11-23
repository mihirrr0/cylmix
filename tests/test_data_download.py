"""Storage logic of the download, without network access."""

import gzip
import hashlib
import json

import pytest

from cylmix.data import download


def test_paths():
    assert download.matches_source(2, 27) == "data/matches/2/27.json"
    assert download.events_source(3753972) == "data/events/3753972.json"
    assert download.local_path("data/events/3753972.json") == "events/3753972.json.gz"


def test_ensure_file_stores_skips_and_repairs(tmp_path, monkeypatch):
    content = json.dumps([{"id": "a"}, {"id": "b"}]).encode()
    calls = []

    def fake_fetch(url: str) -> bytes:
        calls.append(url)
        return content

    monkeypatch.setattr(download, "_fetch", fake_fetch)
    source = download.events_source(7)
    entry = download.ensure_file(tmp_path, "example/open-data", "abc123", source)
    path = tmp_path / "events" / "7.json.gz"

    assert calls == [
        "https://raw.githubusercontent.com/example/open-data/abc123/data/events/7.json"
    ]
    assert gzip.decompress(path.read_bytes()) == content
    assert entry == {
        "path": "events/7.json.gz",
        "source": source,
        "bytes_compressed": path.stat().st_size,
        "bytes_uncompressed": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
    }
    assert not list(tmp_path.rglob("*.tmp"))

    # A complete file is not fetched again, and its bytes do not depend on the time.
    stored = path.read_bytes()
    assert download.ensure_file(tmp_path, "example/open-data", "abc123", source) == entry
    assert len(calls) == 1
    assert stored == gzip.compress(content, compresslevel=6, mtime=0)

    # A damaged file (for example a cut-off write) is fetched again.
    path.write_bytes(stored[: len(stored) // 2])
    assert download.ensure_file(tmp_path, "example/open-data", "abc123", source) == entry
    assert len(calls) == 2
    assert path.read_bytes() == stored


def test_ensure_file_rejects_content_that_is_not_a_json_list(tmp_path, monkeypatch):
    monkeypatch.setattr(download, "_fetch", lambda url: b'{"message": "not found"}')
    with pytest.raises(ValueError, match="JSON list"):
        download.ensure_file(tmp_path, "example/open-data", "abc123", download.events_source(7))
    assert not (tmp_path / "events" / "7.json.gz").exists()
