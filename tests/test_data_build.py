"""Parsing and the full build on a small synthetic data set (no download needed)."""

import gzip
import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cylmix.data import card
from cylmix.data.build import (
    ACTION_TABLE_COLUMNS,
    PASS_TABLE_COLUMNS,
    BuildError,
    build_dataset,
    sha256_of_file,
)
from cylmix.data.download import events_source, local_path, matches_source
from cylmix.data.parse import parse_events
from cylmix.data.split import mapping_sha256

SET_PIECES = ["Corner", "Free Kick", "Goal Kick", "Throw-in", "Kick Off"]
HOME, AWAY = 1, 2


def _config() -> dict:
    return {
        "master_seed": 20261115,
        "data_source": {"repository": "example/open-data", "commit": "abc123"},
        "competitions": {
            "core": [
                {"name": "League A", "competition_id": 2, "season_id": 27, "matches": 10},
                {"name": "League B", "competition_id": 7, "season_id": 27, "matches": 10},
            ],
            "external": [{"name": "Cup", "competition_id": 43, "season_id": 3, "matches": 2}],
        },
        "pitch": {"length_m": 105, "width_m": 68, "statsbomb_x_max": 120, "statsbomb_y_max": 80},
        "min_pass_length_m": 1.0,
        "split": {
            "train_fraction": 0.70,
            "val_fraction": 0.15,
            "expected_matches": {"train": 14, "val": 2, "test": 4},
        },
    }


def _events(match_id: int, step: float, extra_type: str | None = None) -> list[dict]:
    """Synthetic events of one match on a grid of ``step`` units."""
    rng = np.random.default_rng(match_id)
    decimals = 1 if step < 1 else 0
    events = []

    def point(low: float = 5.0, high_x: float = 115.0, high_y: float = 75.0) -> list[float]:
        return [
            round(float(rng.uniform(low, high_x)), decimals),
            round(float(rng.uniform(low, high_y)), decimals),
        ]

    for index in range(1, 81):
        team = HOME if rng.random() < 0.5 else AWAY
        event = {
            "id": f"{match_id}-{index}",
            "index": index,
            "period": 1 if index <= 40 else 2,
            "minute": index,
            "second": int(rng.integers(0, 60)),
            "possession": 1 + index // 5,
            "possession_team": {"id": team},
            "team": {"id": team},
            "player": {"id": 100 + int(rng.integers(0, 11))},
            "position": {"name": "Left Back"},
            "location": point(),
        }
        kind = index % 10
        if kind == 8:
            event["type"] = {"name": "Carry"}
            event["carry"] = {"end_location": point()}
        elif kind == 9:
            event["type"] = {"name": "Shot"}
            outcome = "Goal" if index % 20 == 9 else "Saved"
            event["shot"] = {"end_location": [120.0, 40.0, 1.0], "outcome": {"name": outcome}}
        elif kind == 0:
            event["type"] = {"name": "Pressure"}
        else:
            start, end = event["location"], point()
            # Long enough that the noise cannot bring the pass below 1 m.
            while np.hypot(end[0] - start[0], end[1] - start[1]) < 5.0:
                end = point()
            detail = {
                "end_location": end,
                "length": float(np.hypot(end[0] - start[0], end[1] - start[1])),
                "angle": float(np.arctan2(end[1] - start[1], end[0] - start[0])),
                "height": {"name": "Ground Pass"},
            }
            if kind == 1:
                detail["type"] = {"name": SET_PIECES[(index // 10) % 5]}
            elif kind == 2:
                detail["type"] = {"name": "Recovery"}
            if kind == 3:
                detail["outcome"] = {"name": "Unknown" if index % 20 == 3 else "Injury Clearance"}
            elif kind == 4:
                detail["outcome"] = {
                    "name": ["Incomplete", "Out", "Pass Offside"][(index // 10) % 3]
                }
            if kind == 5:
                # Shorter than 1 m for every draw of the noise.
                detail["end_location"] = list(start)
                event["under_pressure"] = True
            event["type"] = {"name": "Pass"}
            event["pass"] = detail
        events.append(event)
    if extra_type is not None:
        events[1]["pass"]["type"] = {"name": extra_type}
    return events


def _write_raw(raw_dir: Path, config: dict, extra_type: str | None = None) -> None:
    entries = []

    def store(source: str, payload: list) -> None:
        content = json.dumps(payload).encode()
        path = raw_dir / local_path(source)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(gzip.compress(content, mtime=0))
        entries.append({"path": local_path(source), "sha256": hashlib.sha256(content).hexdigest()})

    match_id = 500
    for group in ("core", "external"):
        for competition in config["competitions"][group]:
            listed = []
            for k in range(competition["matches"]):
                match_id += 1
                listed.append(
                    {
                        "match_id": match_id,
                        "match_date": f"2016-01-{1 + (k * 7) % 9:02d}",
                        "kick_off": "15:00:00.000",
                        "home_team": {"home_team_id": HOME},
                        "away_team": {"away_team_id": AWAY},
                    }
                )
                step = 1.0 if group == "external" else 0.1
                store(events_source(match_id), _events(match_id, step, extra_type))
                extra_type = None
            store(matches_source(competition["competition_id"], competition["season_id"]), listed)
    manifest = {"repository": "example/open-data", "commit": "abc123", "n_files": len(entries)}
    (raw_dir / "manifest.json").write_text(json.dumps({**manifest, "files": entries}))


@pytest.fixture(scope="module")
def built(tmp_path_factory):
    root = tmp_path_factory.mktemp("build")
    config = _config()
    config_path = root / "experiment.yaml"
    config_path.write_text("master_seed: 20261115\n")
    _write_raw(root / "raw", config)
    summary = build_dataset(config, config_path, root / "raw", root / "processed", n_jobs=1)
    return root, config, config_path, summary


def test_parse_events_reads_the_fields_as_recorded():
    events = _events(501, 0.1)
    passes, others = parse_events(events, 501)
    assert len(passes) == 56 and len(others) == 16
    first = next(e for e in events if e["type"]["name"] == "Pass")
    row = passes.iloc[0]
    assert row["event_id"] == first["id"]
    assert [row["sb_start_x"], row["sb_start_y"]] == first["location"]
    assert [row["sb_end_x"], row["sb_end_y"]] == first["pass"]["end_location"]
    assert row["sb_length"] == first["pass"]["length"]
    assert set(passes["pass_type"].dropna()) == {*SET_PIECES, "Recovery"}
    assert passes["under_pressure"].sum() == 8
    assert passes["body_part"].isna().all()
    shots = others[others["action_type"] == "Shot"]
    assert shots["goal"].sum() == 4
    assert (shots["sb_end_x"] == 120.0).all() and (shots["sb_end_y"] == 40.0).all()


def test_build_filters_and_counts(built):
    root, _, _, summary = built
    passes = pd.read_parquet(root / "processed" / "passes.parquet")
    assert list(passes.columns) == PASS_TABLE_COLUMNS

    # Per match: 56 passes, 8 set pieces, 8 dropped outcomes, 8 passes of length zero.
    removed = [sum(step["removed"].values()) for step in summary["filters"]]
    assert sum(summary["pass_events"].values()) == 22 * 56
    assert removed == [22 * 8, 22 * 8, 22 * 8]
    assert len(passes) == 22 * 32
    assert summary["passes"]["League A"] == {
        "train": 7 * 32,
        "val": 32,
        "test": 2 * 32,
        "external": 0,
    }
    assert summary["passes"]["Cup"] == {"train": 0, "val": 0, "test": 0, "external": 2 * 32}
    assert set(summary["pass_type_counts"]) == {"(absent)", "Recovery", *SET_PIECES}
    assert summary["pass_outcome_counts"]["Unknown"]["League B"] == 40

    assert not passes["pass_type"].isin(SET_PIECES).any()
    assert not passes["outcome"].isin(["Unknown", "Injury Clearance"]).any()
    assert (passes["completed"] == passes["outcome"].isna()).all()
    assert passes["completed"].sum() == 22 * 24
    assert set(passes["opponent_id"] + passes["team_id"]) == {HOME + AWAY}


def test_build_model_columns(built):
    root, _, _, summary = built
    passes = pd.read_parquet(root / "processed" / "passes.parquet")
    assert summary["grid_step"] == {"League A": 0.1, "League B": 0.1, "Cup": 1.0}

    assert passes["event_id"].is_unique
    assert (
        passes[["s_x", "e_x"]].to_numpy().min() >= 0
        and passes[["s_x", "e_x"]].to_numpy().max() <= 105
    )
    assert (
        passes[["s_y", "e_y"]].to_numpy().min() >= 0
        and passes[["s_y", "e_y"]].to_numpy().max() <= 68
    )
    assert (passes["r"] >= 1.0).all()
    np.testing.assert_allclose(passes["ell"], np.log(passes["r"]))
    assert ((passes["theta"] > -np.pi) & (passes["theta"] <= np.pi)).all()
    np.testing.assert_allclose(passes["s_x"] + passes["r"] * np.cos(passes["theta"]), passes["e_x"])
    np.testing.assert_allclose(passes["s_y"] + passes["r"] * np.sin(passes["theta"]), passes["e_y"])

    # Each coordinate moved by less than half a grid step (in metres: x 0.875, y 0.85).
    step = passes["competition_id"].map({2: 0.1, 7: 0.1, 43: 1.0})
    assert (np.abs(passes["s_x"] / 0.875 - passes["sb_start_x"]) <= step / 2 + 1e-9).all()
    assert (np.abs((68 - passes["e_y"]) / 0.85 - passes["sb_end_y"]) <= step / 2 + 1e-9).all()
    # Without noise our values equal the recorded length, and the angle with opposite sign.
    d_x = passes["sb_end_x"] - passes["sb_start_x"]
    d_y = passes["sb_end_y"] - passes["sb_start_y"]
    np.testing.assert_allclose(np.hypot(d_x, d_y), passes["sb_length"])
    np.testing.assert_allclose(np.arctan2(-d_y, d_x), -passes["sb_angle"])

    order = passes[["competition_id", "match_id", "event_index"]]
    assert order.equals(order.sort_values(list(order.columns)).reset_index(drop=True))


def test_build_actions_and_splits(built):
    root, _, _, summary = built
    actions = pd.read_parquet(root / "processed" / "actions.parquet")
    passes = pd.read_parquet(root / "processed" / "passes.parquet")
    assert list(actions.columns) == ACTION_TABLE_COLUMNS
    assert actions["action_type"].value_counts().to_dict() == {
        "Pass": 22 * 56,
        "Carry": 22 * 8,
        "Shot": 22 * 8,
    }
    assert actions["event_id"].is_unique
    assert set(passes["event_id"]) <= set(actions["event_id"])
    carries = actions[actions["action_type"] == "Carry"]
    shots = actions[actions["action_type"] == "Shot"]
    assert carries["success"].all() and not carries["goal"].any()
    assert (shots["success"] == shots["goal"]).all() and shots["goal"].sum() == 22 * 4
    is_pass = actions["action_type"] == "Pass"
    assert not actions.loc[is_pass, "goal"].any()
    assert actions.loc[is_pass, "success"].sum() == 22 * 40
    np.testing.assert_allclose(actions["start_x_m"], actions["sb_start_x"] * 0.875)
    np.testing.assert_allclose(actions["end_y_m"], (80 - actions["sb_end_y"]) * 0.85)

    document = json.loads((root / "processed" / "splits.json").read_text())
    assert (
        document["sha256"]
        == mapping_sha256(document["splits"])
        == summary["sha256"]["splits mapping"]
    )
    assert len(document["splits"]) == 22
    by_match = passes.groupby("match_id")["split"].agg(["nunique", "first"])
    assert (by_match["nunique"] == 1).all()
    assert all(document["splits"][str(m)] == s for m, s in by_match["first"].items())
    assert (actions.groupby("match_id")["split"].nunique() == 1).all()


def test_second_build_gives_identical_files(built, tmp_path):
    root, config, config_path, summary = built
    again = build_dataset(config, config_path, root / "raw", tmp_path / "processed", n_jobs=2)
    assert again["sha256"] == summary["sha256"]
    for name in ("passes.parquet", "actions.parquet", "splits.json"):
        assert sha256_of_file(tmp_path / "processed" / name) == sha256_of_file(
            root / "processed" / name
        )


def test_noise_of_a_match_does_not_depend_on_the_other_competitions(built, tmp_path):
    root, config, config_path, _ = built
    passes = pd.read_parquet(root / "processed" / "passes.parquet")
    smaller = _config()
    smaller["competitions"]["core"] = smaller["competitions"]["core"][:1]
    smaller["competitions"]["external"] = []
    smaller["split"]["expected_matches"] = {"train": 7, "val": 1, "test": 2}
    build_dataset(smaller, config_path, root / "raw", tmp_path / "processed", n_jobs=1)
    alone = pd.read_parquet(tmp_path / "processed" / "passes.parquet")
    expected = passes[passes["competition_id"] == 2].reset_index(drop=True)
    pd.testing.assert_frame_equal(alone, expected)


def test_build_stops_on_an_unknown_pass_type(tmp_path):
    config = _config()
    _write_raw(tmp_path / "raw", config, extra_type="Drop Ball")
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text("master_seed: 20261115\n")
    with pytest.raises(BuildError, match="Drop Ball"):
        build_dataset(config, config_path, tmp_path / "raw", tmp_path / "processed", n_jobs=1)
    assert not (tmp_path / "processed").exists()


def test_build_stops_on_a_changed_raw_file(tmp_path):
    config = _config()
    _write_raw(tmp_path / "raw", config)
    config_path = tmp_path / "experiment.yaml"
    config_path.write_text("master_seed: 20261115\n")
    path = tmp_path / "raw" / local_path(events_source(501))
    path.write_bytes(gzip.compress(json.dumps(_events(999, 0.1)).encode(), mtime=0))
    with pytest.raises(ValueError, match="SHA-256"):
        build_dataset(config, config_path, tmp_path / "raw", tmp_path / "processed", n_jobs=1)


def test_data_card_uses_training_rows_only(built, tmp_path):
    root, _, _, summary = built
    passes_path = root / "processed" / "passes.parquet"
    train = card.read_train_passes(passes_path)
    all_rows = pd.read_parquet(passes_path)
    assert len(train) == (all_rows["split"] == "train").sum() == 14 * 32
    assert set(train["match_id"]) == set(all_rows.loc[all_rows["split"] == "train", "match_id"])

    card.write_data_card(summary, root / "processed", tmp_path)
    text = (tmp_path / "data_card.md").read_text()
    # Value tables: training columns of the core leagues and one column for all matches.
    assert "| pass.type | League A (train) | League B (train) | all 22 matches |" in text
    assert "| Unknown | 28 | 28 | 88 |" in text
    assert "Cup (train)" not in text
    assert summary["data_source"]["commit"] in text
    assert summary["sha256"]["passes.parquet"] in text
    assert "StatsBomb" in text
    for name in card.FIGURE_NAMES:
        for suffix in ("png", "pdf"):
            assert (tmp_path / "figures" / f"{name}.{suffix}").stat().st_size > 0
