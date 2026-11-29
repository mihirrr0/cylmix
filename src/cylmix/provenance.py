"""What a result file records about its inputs: file hashes and the state of the code."""

import hashlib
import subprocess
from pathlib import Path
from typing import Any

# Folders and files whose content decides what a script computes.
CODE_PATHS: tuple[str, ...] = ("src", "scripts", "configs", "pyproject.toml", "uv.lock")
_BLOCK_BYTES = 1 << 20


def file_sha256(path: str | Path) -> str:
    """SHA-256 of the bytes of a file, as hexadecimal text."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as f:
        while block := f.read(_BLOCK_BYTES):
            digest.update(block)
    return digest.hexdigest()


def shown(path: str | Path, repo: str | Path) -> str:
    """The path relative to the repository when it is inside it, else as given."""
    try:
        return str(Path(path).resolve().relative_to(Path(repo).resolve()))
    except ValueError:
        return str(path)


def _git(repo: str | Path, *arguments: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), *arguments], check=True, capture_output=True, text=True
    )
    return done.stdout.rstrip("\n")


def git_state(repo: str | Path) -> dict[str, Any]:
    """Commit and state of the code in the repository ``repo``.

    ``git_commit`` is the commit of HEAD. ``git_dirty`` is true when a tracked file differs
    from that commit. ``git_untracked_code`` lists the files under ``CODE_PATHS`` that git
    does not track yet: with such files the commit alone does not describe the code that
    ran, also when ``git_dirty`` is false.
    """
    status = _git(repo, "status", "--porcelain", "--untracked-files=all", "--", *CODE_PATHS)
    untracked = sorted(line[3:] for line in status.splitlines() if line.startswith("?? "))
    return {
        "git_commit": _git(repo, "rev-parse", "HEAD"),
        "git_dirty": bool(_git(repo, "status", "--porcelain", "--untracked-files=no")),
        "git_untracked_code": untracked,
    }
