"""Seeds: every random stream is derived from the master seed (SPEC section 2)."""

import zlib

import numpy as np

# Stream of the training subsample of the stable start. All families draw it from this
# stream, so they search on the same rows.
SUBSAMPLE_STREAM = "init-subsample"


def stream(master_seed: int, name: str, *keys: int) -> np.random.SeedSequence:
    """Seed sequence of the named child stream ``name``, with optional integer sub-keys.

    The spawn key is ``(crc32(name), *keys)``. It depends only on the name and the keys,
    not on how many other streams exist or on the order in which they are made. CRC-32 is
    used because the built-in ``hash`` of a string changes between Python processes.
    """
    key = (zlib.crc32(name.encode("utf-8")), *(int(k) for k in keys))
    return np.random.SeedSequence(entropy=int(master_seed), spawn_key=key)


def subsample_rows(n: int, size: int, seed: np.random.SeedSequence) -> np.ndarray:
    """Sorted row indices of a random subsample without replacement (all rows if n <= size)."""
    if n <= size:
        return np.arange(n)
    return np.sort(np.random.default_rng(seed).choice(n, size=size, replace=False))
