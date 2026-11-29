"""Score tables: means, the feasible-row rule, paired differences and the table layout.

The inputs are tiny hand-made per-pass tables, so every expected number is known by hand.
"""

import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cylmix.stats import paired_bootstrap
from cylmix.tables import (
    PAIRED_COLUMNS,
    difference_columns,
    is_conditioned,
    mean_table,
    paired_table,
    read_score_set,
    score_set,
    table1,
)

ROOT = Path(__file__).resolve().parents[1]
SEED = 7
INF = np.inf
# Six passes in three matches of one competition. Pass 3 is not feasible.
MATCH = [10, 10, 11, 11, 12, 12]
FEASIBLE = [True, True, True, False, True, True]


def _frame(J, J_B, extra=None):
    frame = pd.DataFrame(
        {
            "event_id": [f"e{i}" for i in range(6)],
            "match_id": MATCH,
            "competition_id": [1] * 6,
            "J": np.asarray(J, dtype=float),
            "J_B": np.asarray(J_B, dtype=float),
            "feasible": FEASIBLE,
        }
    )
    for name, values in (extra or {}).items():
        frame[name] = np.asarray(values, dtype=float)
    return frame


@pytest.fixture
def frames():
    """REF, a model that is 0.5 better on every pass, and a model with varying differences."""
    return {
        "REF": _frame([1, 2, 3, 4, 5, 6], [1, 2, 3, -INF, 5, 6]),
        "UP": _frame([1.5, 2.5, 3.5, 4.5, 5.5, 6.5], [2, 2, 4, -INF, 5, 7]),
        "MIX": _frame([2, 2, 2, 5, 5, 8], [0, 3, 3, -INF, 6, 6]),
    }


def test_conditioned_metrics_are_named_by_the_suffix():
    assert is_conditioned("F_B") and is_conditioned("J_B")
    assert not is_conditioned("F") and not is_conditioned("J")


def test_means_and_row_counts_by_hand(frames):
    scores = score_set(frames, {"REF": 95, "UP": 143})
    table = mean_table(scores, ["J", "J_B"], ["J", "J_B"]).set_index("model")
    assert list(table.index) == ["REF", "UP", "MIX"]
    assert (table["n"] == 6).all() and (table["n_feasible"] == 5).all()
    assert table.loc["REF", "q"] == 95 and table.loc["UP", "q"] == 143
    assert pd.isna(table.loc["MIX", "q"])
    # Raw score: all six passes.
    assert table.loc["REF", "J"] == pytest.approx(3.5)
    assert table.loc["UP", "J"] == pytest.approx(4.0)
    assert table.loc["MIX", "J"] == pytest.approx(4.0)
    # Conditioned score: the five feasible passes, the -inf of pass 3 is not used.
    assert table.loc["REF", "J_B"] == pytest.approx(17 / 5)
    assert table.loc["UP", "J_B"] == pytest.approx(20 / 5)
    assert table.loc["MIX", "J_B"] == pytest.approx(18 / 5)
    # Plain standard error: std(ddof=1) / sqrt(rows). Var of 1..6 is 3.5.
    assert table.loc["REF", "se_J"] == pytest.approx(np.sqrt(3.5 / 6))
    assert table.loc["REF", "se_J_B"] == pytest.approx(np.std([1, 2, 3, 5, 6], ddof=1) / np.sqrt(5))


def test_paired_differences_by_hand(frames):
    scores = score_set(frames)
    paired = paired_table(scores, ["REF"], ["J", "J_B"], master_seed=SEED, n_resamples=200)
    assert list(paired.columns) == list(PAIRED_COLUMNS)
    assert set(paired["model"]) == {"UP", "MIX"} and set(paired["reference"]) == {"REF"}
    rows = paired.set_index(["model", "metric"])
    # A constant difference of 0.5 has an interval of zero width.
    up = rows.loc[("UP", "J")]
    assert up[["mean_difference", "lower", "upper"]].tolist() == pytest.approx([0.5, 0.5, 0.5])
    assert up["n_rows"] == 6 and up["n_matches"] == 3
    # Feasible rows only: (1 + 0 + 1 + 0 + 1) / 5.
    up_b = rows.loc[("UP", "J_B")]
    assert up_b["mean_difference"] == pytest.approx(0.6)
    assert up_b["n_rows"] == 5 and up_b["n_matches"] == 3
    assert up_b["lower"] <= 0.6 <= up_b["upper"]
    # (1 + 0 - 1 + 1 + 0 + 2) / 6 and (-1 + 1 + 0 + 1 + 0) / 5.
    assert rows.loc[("MIX", "J"), "mean_difference"] == pytest.approx(0.5)
    assert rows.loc[("MIX", "J_B"), "mean_difference"] == pytest.approx(0.2)


def test_paired_interval_is_the_match_bootstrap_on_the_used_rows(frames):
    scores = score_set(frames)
    paired = paired_table(
        scores, ["REF"], ["J", "J_B"], master_seed=SEED, seed_keys=(3, 1), n_resamples=300
    ).set_index(["model", "metric"])
    used = np.array(FEASIBLE)
    direct = paired_bootstrap(
        frames["MIX"]["J_B"].to_numpy()[used],
        frames["REF"]["J_B"].to_numpy()[used],
        np.array(MATCH)[used],
        np.ones(5, dtype=int),
        master_seed=SEED,
        seed_keys=(3, 1),
        n_resamples=300,
    )
    row = paired.loc[("MIX", "J_B")]
    assert (row["lower"], row["upper"]) == (direct.lower, direct.upper)
    assert direct.lower < direct.upper
    # The raw score uses all rows, with the same seed keys.
    direct_raw = paired_bootstrap(
        frames["MIX"]["J"].to_numpy(),
        frames["REF"]["J"].to_numpy(),
        np.array(MATCH),
        np.ones(6, dtype=int),
        master_seed=SEED,
        seed_keys=(3, 1),
        n_resamples=300,
    )
    row = paired.loc[("MIX", "J")]
    assert (row["lower"], row["upper"]) == (direct_raw.lower, direct_raw.upper)


def test_reference_is_not_compared_with_itself_and_each_reference_gets_rows(frames):
    paired = paired_table(score_set(frames), ["REF", "UP"], ["J"], master_seed=SEED, n_resamples=50)
    pairs = set(zip(paired["model"], paired["reference"], strict=True))
    assert pairs == {("UP", "REF"), ("MIX", "REF"), ("REF", "UP"), ("MIX", "UP")}
    back = paired[(paired["model"] == "REF") & (paired["reference"] == "UP")]
    assert back["mean_difference"].item() == pytest.approx(-0.5)


def test_missing_reference_is_an_error(frames):
    scores = score_set(frames)
    with pytest.raises(ValueError, match="reference model.*IND-12.*not among"):
        paired_table(scores, ["IND-12"], ["J"], master_seed=SEED)
    with pytest.raises(ValueError, match="reference model.*IND-12.*not among"):
        table1(scores, "IND-12", ["J"], difference_metrics=["J"], master_seed=SEED)


def test_non_finite_value_on_a_used_row_is_an_error(frames):
    frames["UP"].loc[0, "J_B"] = -INF
    with pytest.raises(ValueError, match="J_B of UP minus REF"):
        paired_table(score_set(frames), ["REF"], ["J_B"], master_seed=SEED, n_resamples=50)
    # The mean shows the problem, it is not dropped.
    table = mean_table(score_set(frames), ["J_B"]).set_index("model")
    assert table.loc["UP", "J_B"] == -INF


def test_tables_of_different_passes_are_an_error(frames):
    shorter = {"REF": frames["REF"], "UP": frames["UP"].iloc[:5]}
    with pytest.raises(ValueError, match="not scored on the same passes"):
        score_set(shorter)
    moved = frames["UP"].copy()
    moved.loc[0, "event_id"] = "other"
    with pytest.raises(ValueError, match="event_id.*not scored on the same passes"):
        score_set({"REF": frames["REF"], "UP": moved})
    changed = frames["UP"].copy()
    changed.loc[3, "feasible"] = True
    with pytest.raises(ValueError, match="feasible.*not scored on the same passes"):
        score_set({"REF": frames["REF"], "UP": changed})
    with pytest.raises(ValueError, match="no column"):
        score_set({"REF": frames["REF"].drop(columns="feasible")})


def test_a_model_without_a_metric_has_an_empty_cell_and_no_pair(frames):
    frames["REF"]["D"] = 1.0
    frames["UP"]["D"] = 3.0
    scores = score_set(frames)
    table = mean_table(scores, ["J", "D"]).set_index("model")
    assert table.loc["UP", "D"] == pytest.approx(3.0) and np.isnan(table.loc["MIX", "D"])
    paired = paired_table(scores, ["REF"], ["D"], master_seed=SEED, n_resamples=50)
    assert paired["model"].tolist() == ["UP"]
    assert paired["mean_difference"].item() == pytest.approx(2.0)


def test_table1_layout(frames):
    scores = score_set(frames, {"REF": 95, "UP": 143, "MIX": 143})
    table = table1(
        scores,
        "REF",
        ["J", "J_B"],
        difference_metrics=["J", "J_B"],
        extra_references=["UP"],
        master_seed=SEED,
        n_resamples=100,
    )
    first = ["model", "q", "n", "n_feasible", "J", "J_B"]
    added = [
        name
        for reference in ("REF", "UP")
        for metric in ("J", "J_B")
        for name in difference_columns(metric, reference)
    ]
    assert list(table.columns) == first + added
    assert "J_B_minus_REF_lower" in added and "J_minus_UP_upper" in added
    rows = table.set_index("model")
    assert rows.loc["UP", "J_minus_REF"] == pytest.approx(0.5)
    assert rows.loc["UP", "J_B_minus_REF"] == pytest.approx(0.6)
    assert rows.loc["MIX", "J_minus_UP"] == pytest.approx(0.0)
    # A reference has no difference to itself.
    assert np.isnan(rows.loc["REF", "J_minus_REF"]) and np.isnan(rows.loc["UP", "J_B_minus_UP"])
    assert rows.loc["REF", "J_minus_UP"] == pytest.approx(-0.5)


def test_read_score_set_and_the_script_on_explicit_files(frames, tmp_path):
    score_args, summary_args = [], []
    for name, q in (("REF", 95), ("UP", 143), ("MIX", 143)):
        frames[name].to_parquet(tmp_path / f"{name}.parquet", index=False)
        (tmp_path / f"{name}.json").write_text(json.dumps({"n_params": q}))
        score_args.append(f"{name}={tmp_path / f'{name}.parquet'}")
        summary_args.append(f"{name}={tmp_path / f'{name}.json'}")
    scores = read_score_set(
        {name: tmp_path / f"{name}.parquet" for name in frames},
        {name: tmp_path / f"{name}.json" for name in frames},
    )
    assert scores.n == 6 and scores.n_feasible == 5
    assert scores.n_params == {"REF": 95, "UP": 143, "MIX": 143}

    spec = importlib.util.spec_from_file_location(
        "make_tables", ROOT / "scripts" / "05_make_tables.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    out = tmp_path / "out" / "table.csv"
    arguments = ["--scores", *score_args, "--summaries", *summary_args]
    arguments += ["--reference", "REF", "--metrics", "J", "J_B", "--out", str(out)]
    script.main(arguments)
    table = pd.read_csv(out).set_index("model")
    assert table.loc["UP", "q"] == 143 and table.loc["UP", "n_feasible"] == 5
    assert table.loc["UP", "J"] == pytest.approx(4.0)
    assert table.loc["UP", "J_B_minus_REF"] == pytest.approx(0.6)
    assert table.loc["UP", "J_minus_REF_lower"] == pytest.approx(0.5)
    with pytest.raises(ValueError, match="reference model"):
        script.main([*arguments[:-7], "--reference", "NONE", "--out", str(out)])
