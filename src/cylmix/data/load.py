"""Guarded readers of the processed tables (SPEC section 2, "Test lock").

Development uses the training and validation splits only. The test split and the external
sets are scored one time, by the final scoring scripts, after the code is frozen. A reader
that returns all rows by default makes it easy to break this rule by accident, so these
readers return the training split by default and refuse the locked splits unless the
caller asks for them in an explicit way.
"""

from collections.abc import Sequence
from pathlib import Path

import pandas as pd

from cylmix.data.split import EXTERNAL, SPLITS, TEST, TRAIN

LOCKED_SPLITS: tuple[str, ...] = (TEST, EXTERNAL)


class LockedSplitError(PermissionError):
    """A locked split (test or external) was requested without ``allow_locked=True``."""


def check_splits(splits: Sequence[str] | str, allow_locked: bool = False) -> list[str]:
    """Validate a request for splits and return it as a list.

    Raises ``ValueError`` for an empty request or a name that is not a split, and
    ``LockedSplitError`` for "test" or "external" unless ``allow_locked`` is true.
    """
    requested = [splits] if isinstance(splits, str) else list(splits)
    if not requested:
        raise ValueError("at least one split is needed")
    unknown = sorted(set(requested) - set(SPLITS))
    if unknown:
        raise ValueError(f"unknown split names {unknown}, the splits are {list(SPLITS)}")
    locked = sorted(set(requested) & set(LOCKED_SPLITS))
    if locked and not allow_locked:
        raise LockedSplitError(
            f"the splits {locked} are locked (SPEC section 2, test lock). They are read only "
            "by the final scoring scripts, with allow_locked=True."
        )
    return requested


def _load(
    path: str | Path,
    splits: Sequence[str] | str,
    allow_locked: bool,
    columns: Sequence[str] | None,
) -> pd.DataFrame:
    requested = check_splits(splits, allow_locked)
    # The filter is applied while the file is read, so rows of the other splits never
    # reach the caller. The row order of the file is kept.
    return pd.read_parquet(
        path,
        columns=None if columns is None else list(columns),
        filters=[("split", "in", requested)],
    )


def load_passes(
    path: str | Path,
    splits: Sequence[str] | str = (TRAIN,),
    allow_locked: bool = False,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Rows of ``passes.parquet`` that belong to ``splits`` (default: training only).

    "test" and "external" raise ``LockedSplitError`` unless ``allow_locked=True``
    (SPEC section 2, "Test lock"). ``columns`` limits the columns that are read.
    """
    return _load(path, splits, allow_locked, columns)


def load_actions(
    path: str | Path,
    splits: Sequence[str] | str = (TRAIN,),
    allow_locked: bool = False,
    columns: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Rows of ``actions.parquet`` that belong to ``splits`` (default: training only).

    The same lock as in ``load_passes`` applies (SPEC section 2, "Test lock").
    """
    return _load(path, splits, allow_locked, columns)
