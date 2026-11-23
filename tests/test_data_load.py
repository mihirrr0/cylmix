"""The guarded readers keep the test lock of SPEC section 2."""

import pandas as pd
import pytest

from cylmix.data import LockedSplitError, load_actions, load_passes
from cylmix.data.load import check_splits


@pytest.fixture
def table(tmp_path):
    frame = pd.DataFrame(
        {
            "event_id": [f"e{i}" for i in range(12)],
            "match_id": [1, 1, 1, 2, 2, 3, 3, 3, 4, 4, 5, 5],
            "r": [float(i) for i in range(12)],
            "split": ["train"] * 3 + ["val"] * 2 + ["test"] * 3 + ["external"] * 2 + ["train"] * 2,
        }
    )
    path = tmp_path / "table.parquet"
    frame.to_parquet(path, index=False)
    return path, frame


@pytest.mark.parametrize("load", [load_passes, load_actions])
def test_default_is_the_training_split(table, load):
    path, frame = table
    loaded = load(path)
    assert set(loaded["split"]) == {"train"}
    # Row order of the file is kept, also for rows that are not next to each other.
    assert list(loaded["event_id"]) == ["e0", "e1", "e2", "e10", "e11"]
    assert list(loaded.columns) == list(frame.columns)


@pytest.mark.parametrize("load", [load_passes, load_actions])
def test_train_and_validation_are_open(table, load):
    path, frame = table
    both = load(path, splits=("train", "val"))
    assert len(both) == 7 and set(both["split"]) == {"train", "val"}
    assert list(load(path, splits="val")["event_id"]) == ["e3", "e4"]
    assert list(load(path, splits=["val"], columns=["r", "split"]).columns) == ["r", "split"]
    # The filter also works when the split column itself is not asked for.
    assert list(load(path, columns=["r"])["r"]) == [0.0, 1.0, 2.0, 10.0, 11.0]


@pytest.mark.parametrize("load", [load_passes, load_actions])
@pytest.mark.parametrize("splits", [("test",), ("external",), ("train", "test"), "external"])
def test_locked_splits_need_an_explicit_flag(table, load, splits):
    path, frame = table
    with pytest.raises(LockedSplitError, match="locked"):
        load(path, splits=splits)
    loaded = load(path, splits=splits, allow_locked=True)
    wanted = {splits} if isinstance(splits, str) else set(splits)
    assert set(loaded["split"]) == wanted
    assert len(loaded) == frame["split"].isin(wanted).sum()


@pytest.mark.parametrize("splits", [("training",), ("train", "dev"), "all", (), "tes"])
def test_unknown_or_empty_split_names_raise(table, splits):
    path, _ = table
    for allow_locked in (False, True):
        with pytest.raises(ValueError, match="split"):
            load_passes(path, splits=splits, allow_locked=allow_locked)


def test_the_lock_is_checked_before_the_file_is_opened(tmp_path):
    with pytest.raises(LockedSplitError):
        load_passes(tmp_path / "missing.parquet", splits=("test",))
    assert check_splits(("train", "val")) == ["train", "val"]
    assert check_splits("test", allow_locked=True) == ["test"]
