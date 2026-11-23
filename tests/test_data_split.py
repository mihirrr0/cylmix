"""The split rule of SPEC section 2."""

import json
import math

import numpy as np
import pandas as pd
import pytest

from cylmix.data.split import assign_splits, mapping_sha256, split_counts, splits_document


@pytest.mark.parametrize(
    ("n", "expected"),
    [(380, (266, 57, 57)), (377, (263, 56, 58)), (34, (23, 5, 6)), (10, (7, 1, 2))],
)
def test_split_counts(n, expected):
    assert split_counts(n, 0.70, 0.15) == expected


def test_split_counts_use_exact_fractions():
    # 0.70 * 90 is 62.99999999999999 in floating point, so a float floor gives 62.
    assert math.floor(0.70 * 90) == 62
    assert split_counts(90, 0.70, 0.15) == (63, 13, 14)
    for n in range(1, 2000):
        n_train, n_val, n_test = split_counts(n, 0.70, 0.15)
        assert n_train == 7 * n // 10
        assert n_val == 15 * n // 100
        assert n_train + n_val + n_test == n


def _matches(n_core_a: int, n_core_b: int, n_external: int, seed: int = 0) -> pd.DataFrame:
    """Synthetic match list in random row order, with ties in date and kick-off time."""
    rng = np.random.default_rng(seed)
    rows = []
    match_id = 1000
    for competition_id, group, n in (
        (2, "core", n_core_a),
        (7, "core", n_core_b),
        (9, "external", n_external),
    ):
        for _ in range(n):
            day = int(rng.integers(1, 15))
            hour = int(rng.choice([15, 18, 20]))
            rows.append(
                {
                    "match_id": match_id,
                    "competition_id": competition_id,
                    "group": group,
                    "match_date": f"2016-03-{day:02d}",
                    "kick_off": f"{hour:02d}:00:00.000",
                }
            )
            match_id += 1
    frame = pd.DataFrame(rows)
    return frame.sample(frac=1.0, random_state=seed).reset_index(drop=True)


def test_assign_splits_counts_and_time_order():
    matches = _matches(40, 37, 6)
    matches["split"] = assign_splits(matches, 0.70, 0.15)

    assert (matches.loc[matches["group"] == "external", "split"] == "external").all()
    for competition_id, n in ((2, 40), (7, 37)):
        group = matches[matches["competition_id"] == competition_id]
        counts = group["split"].value_counts().to_dict()
        n_train, n_val, n_test = split_counts(n, 0.70, 0.15)
        assert counts == {"train": n_train, "val": n_val, "test": n_test}

        # In sort order the labels are one block of train, then val, then test.
        ordered = group.sort_values(["match_date", "kick_off", "match_id"])
        rank = ordered["split"].map({"train": 0, "val": 1, "test": 2}).to_numpy()
        assert np.all(np.diff(rank) >= 0)
        key = list(
            zip(ordered["match_date"], ordered["kick_off"], ordered["match_id"], strict=True)
        )
        assert max(k for k, s in zip(key, ordered["split"], strict=True) if s == "train") < min(
            k for k, s in zip(key, ordered["split"], strict=True) if s == "val"
        )
        assert max(k for k, s in zip(key, ordered["split"], strict=True) if s == "val") < min(
            k for k, s in zip(key, ordered["split"], strict=True) if s == "test"
        )


def test_assign_splits_does_not_depend_on_row_order():
    matches = _matches(40, 37, 6)
    first = matches.assign(split=assign_splits(matches, 0.70, 0.15)).set_index("match_id")["split"]
    shuffled = matches.sample(frac=1.0, random_state=5)
    second = shuffled.assign(split=assign_splits(shuffled, 0.70, 0.15)).set_index("match_id")
    assert first.sort_index().equals(second["split"].sort_index())


def test_assign_splits_is_made_inside_each_competition():
    # The split of one competition must not change when another competition is removed.
    matches = _matches(40, 37, 6)
    both = matches.assign(split=assign_splits(matches, 0.70, 0.15))
    alone = matches[matches["competition_id"] == 2]
    alone = alone.assign(split=assign_splits(alone, 0.70, 0.15))
    merged = alone.merge(both, on="match_id", suffixes=("_alone", "_both"))
    assert (merged["split_alone"] == merged["split_both"]).all()


def test_tie_in_date_and_kick_off_is_broken_by_match_id():
    matches = pd.DataFrame(
        {
            "match_id": [5, 3, 9, 1, 7, 2, 8, 4, 6, 10],
            "competition_id": 2,
            "group": "core",
            "match_date": "2016-01-01",
            "kick_off": "15:00:00.000",
        }
    )
    matches["split"] = assign_splits(matches, 0.70, 0.15)
    by_id = matches.set_index("match_id")["split"]
    assert list(by_id.loc[[1, 2, 3, 4, 5, 6, 7]]) == ["train"] * 7
    assert by_id.loc[8] == "val"
    assert list(by_id.loc[[9, 10]]) == ["test"] * 2


def test_assign_splits_rejects_duplicates_and_missing_keys():
    matches = _matches(10, 10, 2)
    with pytest.raises(ValueError, match="unique"):
        assign_splits(pd.concat([matches, matches.iloc[:1]]), 0.70, 0.15)
    matches.loc[0, "kick_off"] = None
    with pytest.raises(ValueError, match="sort key"):
        assign_splits(matches, 0.70, 0.15)


def test_splits_document_and_hash():
    matches = _matches(40, 37, 6)
    matches["split"] = assign_splits(matches, 0.70, 0.15)
    document = splits_document(matches, 0.70, 0.15)

    assert set(document["splits"]) == {str(m) for m in matches["match_id"]}
    assert document["sha256"] == mapping_sha256(document["splits"])
    assert set(document["sort_keys"]) == set(document["splits"])
    json.dumps(document)

    # The hash is of the mapping only: it does not depend on the row order of the input
    # and it changes when one match moves to another split.
    shuffled = matches.sample(frac=1.0, random_state=3)
    assert splits_document(shuffled, 0.70, 0.15)["sha256"] == document["sha256"]
    changed = dict(document["splits"])
    first = next(iter(changed))
    changed[first] = "test" if changed[first] != "test" else "train"
    assert mapping_sha256(changed) != document["sha256"]


def test_mapping_hash_known_value():
    import hashlib

    mapping = {"2": "val", "1": "train"}
    canonical = '{"1":"train","2":"val"}'
    assert mapping_sha256(mapping) == hashlib.sha256(canonical.encode()).hexdigest()
