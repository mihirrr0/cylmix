"""Split by match, in time order, inside each competition (SPEC section 2)."""

import hashlib
import json
from fractions import Fraction
from typing import Any

import pandas as pd

TRAIN, VAL, TEST, EXTERNAL = "train", "val", "test", "external"
SPLITS: tuple[str, ...] = (TRAIN, VAL, TEST, EXTERNAL)
SORT_KEYS: list[str] = ["match_date", "kick_off", "match_id"]


def split_counts(n: int, train_fraction: float, val_fraction: float) -> tuple[int, int, int]:
    """Numbers of train, validation and test matches among n matches.

    n_train = floor(0.70 n), n_val = floor(0.15 n), n_test = n - n_train - n_val.
    The floors are taken with exact fractions (7 n // 10, 15 n // 100). In floating point
    the product can fall just below a whole number (0.70 * 90 = 62.99999999999999), and
    the floor is then one match too small.
    """
    train = Fraction(str(train_fraction))
    val = Fraction(str(val_fraction))
    n_train = n * train.numerator // train.denominator
    n_val = n * val.numerator // val.denominator
    return n_train, n_val, n - n_train - n_val


def assign_splits(matches: pd.DataFrame, train_fraction: float, val_fraction: float) -> pd.Series:
    """Split label of each match, indexed like ``matches``.

    ``matches`` needs the columns match_id, competition_id, group, match_date and kick_off.
    Inside each core competition the matches are sorted by (match_date, kick_off, match_id).
    The first n_train are "train", the next n_val are "val" and the rest are "test".
    Matches of an external competition are "external": they are never used for fitting.
    """
    if matches["match_id"].duplicated().any():
        raise ValueError("match ids must be unique")
    if matches[SORT_KEYS].isna().any().any():
        raise ValueError("a sort key of the split is missing")
    labels = pd.Series(EXTERNAL, index=matches.index, dtype=object)
    core = matches[matches["group"] == "core"]
    for _, group in core.groupby("competition_id", sort=True):
        ordered = group.sort_values(SORT_KEYS, kind="stable")
        n_train, n_val, _ = split_counts(len(ordered), train_fraction, val_fraction)
        labels.loc[ordered.index[:n_train]] = TRAIN
        labels.loc[ordered.index[n_train : n_train + n_val]] = VAL
        labels.loc[ordered.index[n_train + n_val :]] = TEST
    return labels


def mapping_sha256(mapping: dict[str, str]) -> str:
    """SHA-256 of the canonical JSON of the mapping match_id -> split.

    Canonical JSON: keys are strings, sorted, with separators "," and ":" and no spaces.
    """
    canonical = json.dumps(mapping, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(canonical.encode("utf-8")).hexdigest()


def splits_document(
    matches: pd.DataFrame, train_fraction: float, val_fraction: float
) -> dict[str, Any]:
    """Content of ``splits.json``.

    ``splits`` maps match_id to its split. ``sort_keys`` gives (match_date, kick_off) of
    each match, so that the time order can be checked from this file alone. A file cannot
    hold its own hash, so ``sha256`` is the hash of the canonical JSON of ``splits``
    (see ``mapping_sha256``), not of the file.
    """
    ordered = matches.sort_values("match_id")
    ids = [str(match_id) for match_id in ordered["match_id"]]
    splits = dict(zip(ids, ordered["split"], strict=True))
    sort_keys = {
        match_id: [date, kick_off]
        for match_id, date, kick_off in zip(
            ids, ordered["match_date"], ordered["kick_off"], strict=True
        )
    }
    competition = dict(zip(ids, (int(c) for c in ordered["competition_id"]), strict=True))
    return {
        "rule": (
            "inside each core competition: sort by (match_date, kick_off, match_id); "
            f"first floor({train_fraction} n) train, next floor({val_fraction} n) val, rest test; "
            "external competitions: external"
        ),
        "sha256": mapping_sha256(splits),
        "sha256_of": "canonical JSON of 'splits' (sorted keys, separators ',' and ':')",
        "splits": splits,
        "sort_keys": sort_keys,
        "competition_id": competition,
    }
