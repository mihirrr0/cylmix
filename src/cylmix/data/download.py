"""Download the StatsBomb Open Data files of SPEC section 2 from one pinned commit.

Files are stored gzip-compressed under ``data/raw/``:

    matches/{competition_id}/{season_id}.json.gz    match list of one competition season
    events/{match_id}.json.gz                       all events of one match
    manifest.json                                   size and SHA-256 of each file

The download can be stopped and started again. A file is written under a temporary name
and renamed when it is complete, so a file with its final name is always whole. Files that
exist and still decode are not fetched again.
"""

import gzip
import hashlib
import json
import logging
import os
import time
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from cylmix.config import competitions

logger = logging.getLogger(__name__)

RAW_URL = "https://raw.githubusercontent.com/{repository}/{commit}/{source}"
MAX_PARALLEL_REQUESTS = 8
MAX_ATTEMPTS = 6
TIMEOUT_SECONDS = 120
# Statuses that say "this file is not there". Trying again cannot help.
PERMANENT_STATUS = frozenset({400, 401, 403, 404, 410})


class MissingFileError(RuntimeError):
    """A file that the match lists promise does not exist at the pinned commit."""


def matches_source(competition_id: int, season_id: int) -> str:
    """Path of a match list inside the data repository."""
    return f"data/matches/{competition_id}/{season_id}.json"


def events_source(match_id: int) -> str:
    """Path of the event file of one match inside the data repository."""
    return f"data/events/{match_id}.json"


def local_path(source: str) -> str:
    """Path under ``data/raw/`` for a repository path: drop ``data/``, add ``.gz``."""
    return source.removeprefix("data/") + ".gz"


def _fetch(url: str) -> bytes:
    """Fetch one URL, with retries and exponential backoff on temporary errors."""
    request = urllib.request.Request(
        url, headers={"Accept-Encoding": "gzip", "User-Agent": "python-urllib"}
    )
    for attempt in range(1, MAX_ATTEMPTS + 1):
        try:
            with urllib.request.urlopen(request, timeout=TIMEOUT_SECONDS) as response:
                body = response.read()
                if response.headers.get("Content-Encoding") == "gzip":
                    body = gzip.decompress(body)
                return body
        except urllib.error.HTTPError as error:
            if error.code in PERMANENT_STATUS:
                raise MissingFileError(f"HTTP {error.code} for {url}") from error
            problem: Exception = error
        except (urllib.error.URLError, TimeoutError, ConnectionError, OSError, EOFError) as error:
            problem = error
        if attempt == MAX_ATTEMPTS:
            raise RuntimeError(f"gave up on {url} after {attempt} attempts: {problem}")
        wait = 2.0**attempt
        logger.warning(
            "attempt %d failed for %s (%s), retry in %.0f s", attempt, url, problem, wait
        )
        time.sleep(wait)
    raise AssertionError("unreachable")


def _read_valid(path: Path) -> bytes | None:
    """Uncompressed content of a stored file, or None if it is absent or damaged."""
    if not path.exists():
        return None
    try:
        content = gzip.decompress(path.read_bytes())
        json.loads(content)
    except (OSError, EOFError, ValueError):
        logger.warning("stored file %s is damaged, fetching it again", path)
        return None
    return content


def _manifest_entry(raw_dir: Path, source: str, content: bytes) -> dict[str, Any]:
    path = raw_dir / local_path(source)
    return {
        "path": local_path(source),
        "source": source,
        "bytes_compressed": path.stat().st_size,
        "bytes_uncompressed": len(content),
        "sha256": hashlib.sha256(content).hexdigest(),
    }


def ensure_file(raw_dir: Path, repository: str, commit: str, source: str) -> dict[str, Any]:
    """Make sure one repository file is stored locally. Return its manifest entry.

    The SHA-256 is taken over the uncompressed content, so it does not depend on the
    compression. ``mtime=0`` keeps the gzip header free of the download time.
    """
    path = raw_dir / local_path(source)
    content = _read_valid(path)
    if content is None:
        content = _fetch(RAW_URL.format(repository=repository, commit=commit, source=source))
        if not isinstance(json.loads(content), list):
            raise ValueError(f"{source} is not a JSON list")
        path.parent.mkdir(parents=True, exist_ok=True)
        temporary = path.with_name(path.name + ".tmp")
        temporary.write_bytes(gzip.compress(content, compresslevel=6, mtime=0))
        os.replace(temporary, path)
    return _manifest_entry(raw_dir, source, content)


def download_all(config: dict[str, Any], raw_dir: Path) -> dict[str, Any]:
    """Download match lists and event files of all competitions and write the manifest.

    Raises if a competition does not list the number of matches fixed in the config
    (SPEC section 2), or if an event file is missing.
    """
    repository = config["data_source"]["repository"]
    commit = config["data_source"]["commit"]
    raw_dir.mkdir(parents=True, exist_ok=True)
    logger.info("source %s at commit %s", repository, commit)

    entries: list[dict[str, Any]] = []
    match_ids: list[int] = []
    for competition in competitions(config):
        source = matches_source(competition["competition_id"], competition["season_id"])
        entries.append(ensure_file(raw_dir, repository, commit, source))
        with gzip.open(raw_dir / local_path(source), "rt", encoding="utf-8") as f:
            ids = sorted(match["match_id"] for match in json.load(f))
        logger.info("%s: %d matches listed", competition["name"], len(ids))
        if len(ids) != competition["matches"] or len(set(ids)) != len(ids):
            raise RuntimeError(
                f"{competition['name']}: {len(ids)} matches listed ({len(set(ids))} unique), "
                f"expected {competition['matches']}"
            )
        match_ids.extend(ids)
    if len(set(match_ids)) != len(match_ids):
        raise RuntimeError("a match is listed in two competitions")

    def job(match_id: int) -> dict[str, Any]:
        return ensure_file(raw_dir, repository, commit, events_source(match_id))

    started = time.monotonic()
    with ThreadPoolExecutor(max_workers=MAX_PARALLEL_REQUESTS) as pool:
        for done, entry in enumerate(pool.map(job, match_ids), start=1):
            entries.append(entry)
            if done % 100 == 0 or done == len(match_ids):
                elapsed = time.monotonic() - started
                logger.info("event files %d / %d (%.0f s)", done, len(match_ids), elapsed)

    entries.sort(key=lambda entry: entry["path"])
    manifest = {
        "repository": repository,
        "commit": commit,
        "n_files": len(entries),
        "bytes_compressed": sum(entry["bytes_compressed"] for entry in entries),
        "bytes_uncompressed": sum(entry["bytes_uncompressed"] for entry in entries),
        "files": entries,
    }
    temporary = raw_dir / "manifest.json.tmp"
    temporary.write_text(json.dumps(manifest, indent=1) + "\n", encoding="utf-8")
    os.replace(temporary, raw_dir / "manifest.json")
    logger.info(
        "manifest written: %d files, %.1f MB compressed, %.1f MB uncompressed",
        manifest["n_files"],
        manifest["bytes_compressed"] / 1e6,
        manifest["bytes_uncompressed"] / 1e6,
    )
    return manifest
