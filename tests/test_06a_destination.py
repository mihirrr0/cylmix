"""The zone-forecast script: the stages on synthetic passes, and the lock of the test split."""

import csv
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from cylmix.data import LockedSplitError
from cylmix.decision import destination, metrics
from cylmix.decision.baselines import fit_baselines
from cylmix.decision.xt import XTSurface
from cylmix.decision.zones import ZoneControls, zone_probabilities
from cylmix.pitch import N_ZONES, zone_index
from cylmix.scoring import score_passes
from model_helpers import random_cyl, random_ind

ROOT = Path(__file__).resolve().parents[1]
PER_MATCH = 12
# Matches per competition and split; the passes of a match are 8 to 20.
MATCHES = {"train": 3, "val": 3, "test": 2}
COMPETITIONS = (2, 11)
MODELS = ("IND-2", "IND-3", "CYL-2")
STAGES_WITH_SPLIT = ("sample", "zones", "metrics", "tables", "figures")
LOG = "results/test_access_log.csv"


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _load_script("06a_destination")


def _git(repo, *arguments):
    # No hooks, no signing and no identity from the machine: the commit is self-contained.
    options = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    options += ["-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null"]
    done = subprocess.run(
        ["git", "-C", str(repo), *options, *arguments], check=True, capture_output=True, text=True
    )
    return done.stdout.strip()


def _passes(rng):
    frames = []
    match_id = 100
    for split, per_competition in MATCHES.items():
        for competition in COMPETITIONS:
            for _ in range(per_competition):
                n = int(rng.integers(8, 21))
                start = np.column_stack([rng.uniform(2, 103, n), rng.uniform(2, 66, n)])
                # An end point at 3 to 30 m from the start, pulled back onto the pitch.
                angle = rng.uniform(-np.pi, np.pi, n)
                length = rng.uniform(3, 30, n)
                end = start + length[:, None] * np.column_stack([np.cos(angle), np.sin(angle)])
                end = np.clip(end, [0.5, 0.5], [104.5, 67.5])
                move = end - start
                frames.append(
                    pd.DataFrame(
                        {
                            "match_id": match_id,
                            "competition_id": competition,
                            "s_x": start[:, 0],
                            "s_y": start[:, 1],
                            "e_x": end[:, 0],
                            "e_y": end[:, 1],
                            "ell": np.log(np.hypot(move[:, 0], move[:, 1])),
                            "theta": np.arctan2(move[:, 1], move[:, 0]),
                            "split": split,
                        }
                    )
                )
                match_id += 1
    frame = pd.concat(frames, ignore_index=True)
    # The rows of one match are not next to each other in the file.
    frame = frame.iloc[rng.permutation(len(frame))].reset_index(drop=True)
    frame.insert(0, "event_id", [f"event-{i}" for i in range(len(frame))])
    assert (np.exp(frame["ell"]) >= 1.0).all()
    return frame


def _configs(root):
    folder = root / "configs"
    folder.mkdir()

    def read(name):
        return yaml.safe_load((ROOT / "configs" / name).read_text())

    experiment = read("experiment.yaml")
    experiment["bootstrap"]["n_resamples"] = 200
    numerics = read("numerics.yaml")
    numerics["zones"]["convergence_starts"] = 30
    budgets = {
        "hier_children": 3,
        "gmm4_tolerance": 0.05,
        # IND-3: 2 + 3 * 11 = 35 free parameters, CYL-2: 1 + 2 * 17 = 35.
        "budgets": {"B1": {"q": 35, "K": {"IND": 3, "CYL": 2}}},
        "equal_k_ablation": {"CYL": [2], "IND": [2, 3]},
    }
    main = read("main_experiment.yaml")
    main["report"]["families"] = ["IND", "CYL"]
    main["report"]["figures"]["difference_panels"] = ["F_B"]
    forecasts = read("destination.yaml")
    block = forecasts["forecasts"]
    block["sample"]["passes_per_match"] = PER_MATCH
    block["feasible_check"]["passes"] = 25
    block["figures"]["budget"] = "B1"
    for name, content in [
        ("experiment.yaml", experiment),
        ("numerics.yaml", numerics),
        ("budgets.yaml", budgets),
        ("main_experiment.yaml", main),
        ("destination.yaml", forecasts),
    ]:
        (folder / name).write_text(yaml.safe_dump(content, sort_keys=False))
    return folder / "destination.yaml"


def make_workspace(root, tracked_log=False):
    """Synthetic passes, three models with score tables, xT, baselines, configs, a git tree.

    With ``tracked_log`` the access log of the locked splits is in the commit, with one
    row of an earlier scoring, as in the project after its first final scoring.
    """
    rng = np.random.default_rng(11)
    frame = _passes(rng)
    (root / "data" / "processed").mkdir(parents=True)
    frame.to_parquet(root / "data" / "processed" / "passes.parquet", index=False)
    config = _configs(root)

    models = {
        "IND-2": random_ind(np.random.default_rng(1), 2, spread=1.0),
        "IND-3": random_ind(np.random.default_rng(2), 3, spread=1.0),
        "CYL-2": random_cyl(np.random.default_rng(3), 2, spread=1.0),
    }
    for folder in ("results/models", "results/scores", "data/scores", "results/xt"):
        (root / folder).mkdir(parents=True)
    for name, model in models.items():
        (root / "results" / "models" / f"{name}.json").write_text(model.to_json())
        for split in ("val", "test"):
            rows = frame[frame["split"] == split]
            z = rows[["s_x", "s_y", "ell"]].to_numpy()
            table = score_passes(model, z, rows["theta"].to_numpy())
            scores = pd.DataFrame({"event_id": rows["event_id"], "log_G": table["log_G"]})
            scores.to_parquet(root / "data" / "scores" / f"{name}__{split}.parquet", index=False)
            leak = {
                "leak_total": 0.2,
                "leak_given_start": float(np.mean(1 - np.exp(table["log_G"]))),
            }
            (root / "results" / "scores" / f"{name}__{split}.json").write_text(
                json.dumps({"leak": leak})
            )

    zones = {
        split: (
            zone_index(rows[["s_x", "s_y"]].to_numpy()),
            zone_index(rows[["e_x", "e_y"]].to_numpy()),
        )
        for split, rows in frame.groupby("split")
    }
    baselines = fit_baselines(*zones["train"], *zones["val"])
    (root / "results" / "destination").mkdir(parents=True)
    (root / "results" / "destination" / "baselines.json").write_text(baselines.to_json())
    whole = np.zeros(N_ZONES, dtype=np.int64)
    surface = XTSurface(
        values=np.random.default_rng(4).uniform(0.0, 0.3, N_ZONES),
        shot_prob=np.zeros(N_ZONES),
        goal_prob=np.zeros(N_ZONES),
        move_prob=np.ones(N_ZONES),
        transition=np.zeros((N_ZONES, N_ZONES)),
        n_shots=whole,
        n_moves=whole + 1,
        n_goals=whole,
        iterations=1,
        max_change=0.0,
        converged=True,
        n_dropped=0,
    )
    (root / "results" / "xt" / "xt_surface.json").write_text(surface.to_json())

    # The code, the configs and the models are in the commit; data and results are not.
    (root / ".gitignore").write_text("data/\n")
    _git(root, "init", "-q")
    _git(root, "add", ".gitignore", "configs", "results/models")
    if tracked_log:
        log = root / LOG
        with log.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=destination.ACCESS_LOG_COLUMNS)
            writer.writeheader()
            writer.writerow(
                {
                    "utc_time": "2026-11-30T13:38:41+00:00",
                    "split": "test",
                    "model_file": "results/models/IND-2.json",
                    "model_sha256": "0" * 64,
                    "git_commit": "1" * 40,
                    "n_passes": 99,
                    "output": "results/scores/IND-2__test.json",
                }
            )
        _git(root, "add", LOG)
    _git(root, "commit", "-q", "-m", "first")

    def run(stage, *extra):
        arguments = [stage, "--config", str(config), "--root", str(root), "--repo", str(root)]
        return script.main([*arguments, "--jobs", "1", *extra])

    return {"root": root, "run": run, "frame": frame, "models": models, "config": config}


@pytest.fixture
def workspace(tmp_path):
    return make_workspace(tmp_path)


@pytest.fixture
def tracked(tmp_path):
    """A workspace whose access log is a tracked file with one earlier row."""
    return make_workspace(tmp_path, tracked_log=True)


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    """A workspace on which every stage ran one time on the validation split."""
    made = make_workspace(tmp_path_factory.mktemp("chain"))
    made["codes"] = {
        stage: made["run"](stage)
        for stage in ("sample", "convergence", "zones", "metrics", "tables", "figures")
    }
    return made


def _log_rows(root):
    log = root / LOG
    if not log.exists():
        return []
    with log.open(newline="") as f:
        return list(csv.DictReader(f))


# ----- the sample ----------------------------------------------------------------------


def test_draw_sample_takes_the_size_of_each_match_or_all():
    rng = np.random.default_rng(0)
    match_ids = rng.permutation(np.repeat([7, 8, 9, 10], [30, 5, 12, 13]))
    rows = destination.draw_sample(match_ids, 12, 20261115, "a-stream")
    assert (np.diff(rows) > 0).all()
    counts = dict(zip(*np.unique(match_ids[rows], return_counts=True), strict=True))
    assert counts == {7: 12, 8: 5, 9: 12, 10: 12}
    assert np.array_equal(rows, destination.draw_sample(match_ids, 12, 20261115, "a-stream"))
    assert not np.array_equal(rows, destination.draw_sample(match_ids, 12, 20261115, "b-stream"))
    assert not np.array_equal(rows, destination.draw_sample(match_ids, 12, 1, "a-stream"))


def test_the_draw_of_a_match_does_not_depend_on_the_other_matches():
    rng = np.random.default_rng(1)
    match_ids = rng.permutation(np.repeat([7, 8, 9], [30, 25, 40]))
    events = np.arange(match_ids.size)
    rows = destination.draw_sample(match_ids, 10, 5, "s")
    keep = match_ids != 8
    fewer = destination.draw_sample(match_ids[keep], 10, 5, "s")
    assert set(events[keep][fewer]) == set(events[rows][match_ids[rows] != 8])


def test_sample_stage(chain):
    assert chain["codes"]["sample"] == 0
    root, frame = chain["root"], chain["frame"]
    sample = pd.read_parquet(root / "data" / "zones" / "sample__val.parquet")
    val = frame[frame["split"] == "val"]
    assert set(sample["event_id"]) <= set(val["event_id"])
    expected = val.groupby("match_id").size().clip(upper=PER_MATCH)
    assert sample.groupby("match_id").size().to_dict() == expected.to_dict()
    assert (expected < PER_MATCH).any() and (val.groupby("match_id").size() > PER_MATCH).any()
    # The order of the pass table is kept.
    position = pd.Series(np.arange(len(val)), index=val["event_id"])
    assert (np.diff(position[sample["event_id"]].to_numpy()) > 0).all()
    assert (sample["end_zone"] == zone_index(sample[["e_x", "e_y"]].to_numpy())).all()
    record = json.loads((root / "results" / "destination" / "val" / "sample.json").read_text())
    assert record["n_sampled"] == len(sample) and record["n_matches"] == 6
    assert record["master_seed"] == 20261115 and record["passes_per_match"] == PER_MATCH
    assert record["event_ids_sha256"] == destination.ids_sha256(sample["event_id"])


def test_a_sample_of_other_settings_is_not_used(workspace):
    assert workspace["run"]("sample") == 0
    assert workspace["run"]("sample") == 0  # the same settings: skipped
    config = yaml.safe_load(workspace["config"].read_text())
    config["forecasts"]["sample"]["passes_per_match"] = PER_MATCH - 1
    workspace["config"].write_text(yaml.safe_dump(config, sort_keys=False))
    assert workspace["run"]("sample") == 1


# ----- the stages on the validation split ----------------------------------------------


def test_every_stage_ends_well(chain):
    assert chain["codes"] == dict.fromkeys(chain["codes"], 0)
    assert _log_rows(chain["root"]) == []


def test_convergence_table(chain):
    table = pd.read_csv(chain["root"] / "results" / "destination" / "zone_convergence.csv")
    assert list(table.columns) == destination.CONVERGENCE_COLUMNS
    assert set(table["model"]) == set(MODELS)
    first = table[table["n_panel"] == 180]
    assert len(first) == 3 and (first["doubled_panel"] == 360).all()
    assert (first["n_starts"] == 30).all()
    assert (first["mean_tv"] <= first["max_tv"]).all() and first["mean_below_tolerance"].all()


def test_zone_files_hold_the_probabilities_as_returned(chain):
    root = chain["root"]
    sample = pd.read_parquet(root / "data" / "zones" / "sample__val.parquet")
    starts = sample[["s_x", "s_y"]].to_numpy()
    for name, model in chain["models"].items():
        with np.load(root / "data" / "zones" / f"{name}__val.npz") as data:
            direct = zone_probabilities(model, starts)
            assert data["probabilities"].dtype == np.float64
            assert np.array_equal(data["probabilities"], direct.probabilities)
            assert np.array_equal(data["feasible"], direct.feasible)
            assert data["event_id"].tolist() == sample["event_id"].tolist()
            assert json.loads(str(data["meta"]))["model"] == name


def test_blocks_give_the_values_of_one_call(monkeypatch):
    model = random_cyl(np.random.default_rng(3), 2, spread=1.0)
    rng = np.random.default_rng(5)
    starts = np.column_stack([rng.uniform(1, 104, 40), rng.uniform(1, 67, 40)])
    controls = ZoneControls(chunk_rows=4)
    monkeypatch.setattr(destination, "BLOCK_CHUNKS", 3)
    probabilities, feasible = destination.compute_zones(model, starts, controls, 1)
    direct = zone_probabilities(model, starts, chunk_rows=4)
    assert np.array_equal(probabilities, direct.probabilities)
    assert np.array_equal(feasible, direct.feasible)


def test_a_finished_model_is_skipped(chain):
    files = sorted((chain["root"] / "data" / "zones").glob("*__val.npz"))
    before = [file.stat().st_mtime_ns for file in files]
    assert len(files) == 3
    assert chain["run"]("zones") == 0
    assert [file.stat().st_mtime_ns for file in files] == before


def test_metric_summaries(chain):
    root = chain["root"]
    folder = root / "results" / "destination" / "val"
    sample = pd.read_parquet(root / "data" / "zones" / "sample__val.parquet")
    end = sample["end_zone"].to_numpy()
    uniform = json.loads((folder / "uniform.json").read_text())
    assert uniform["log_loss"] == pytest.approx(np.log(N_ZONES), rel=1e-12)
    assert uniform["top5"] == pytest.approx(5 / N_ZONES, rel=1e-12)
    assert {file.stem for file in folder.glob("*.json")} == {
        "sample",
        *destination.BASELINES,
        *MODELS,
    }
    for name, model in chain["models"].items():
        summary = json.loads((folder / f"{name}.json").read_text())
        direct = zone_probabilities(model, sample[["s_x", "s_y"]].to_numpy()).probabilities
        floored = np.maximum(direct, 1.0e-12)
        floored /= floored.sum(axis=1, keepdims=True)
        own = floored[np.arange(len(end)), end]
        assert summary["n"] == len(sample)
        assert summary["log_loss"] == pytest.approx(-np.log(own).mean(), rel=1e-12)
        assert summary["top1"] == pytest.approx(
            metrics.top_k_credit(floored, end, 1).mean(), rel=1e-12
        )
        assert summary["master_seed"] == 20261115 and len(summary["git_commit"]) == 40
        assert summary["config"]["file"] == "configs/destination.yaml"
        check = summary["check"]
        assert check["ok"] and check["rows_non_negative"] and check["rows_sum_to_one"]
        assert check["feasible_mass"]["n"] == 25
        assert check["feasible_mass"]["max_abs_difference"] < 1.0e-9
        values = pd.read_parquet(root / "data" / "zones" / f"values__{name}__val.parquet")
        assert values["event_id"].tolist() == sample["event_id"].tolist()
        assert values["log_loss"].to_numpy() == pytest.approx(-np.log(own), rel=1e-12)
        assert set(metrics.VALUE_COLUMNS) <= set(values.columns)


def test_a_wrong_feasible_mass_fails_the_check(workspace):
    for stage in ("sample", "zones"):
        assert workspace["run"](stage, "--models", "CYL-2") == 0
    file = workspace["root"] / "data" / "scores" / "CYL-2__val.parquet"
    scores = pd.read_parquet(file)
    scores["log_G"] -= 0.01
    scores.to_parquet(file, index=False)
    assert workspace["run"]("metrics", "--models", "CYL-2") == 1
    summary = json.loads(
        (workspace["root"] / "results" / "destination" / "val" / "CYL-2.json").read_text()
    )
    assert not summary["check"]["ok"]
    assert summary["check"]["feasible_mass"]["max_abs_difference"] > 1.0e-3


def test_metrics_without_zones_report_the_missing_model(workspace):
    assert workspace["run"]("sample") == 0
    assert workspace["run"]("metrics", "--models", "IND-2") == 1


def test_tables(chain):
    root = chain["root"]
    folder = root / "results" / "tables" / "destination" / "val"
    values = {
        name: pd.read_parquet(root / "data" / "zones" / f"values__{name}__val.parquet")
        for name in (*destination.BASELINES, *MODELS)
    }
    levels = pd.read_csv(folder / "metrics_by_budget.csv")
    assert levels["model"].tolist() == [*destination.BASELINES, "IND-3", "CYL-2"]
    assert levels["budget"].tolist()[3:] == ["B1", "B1"]
    assert levels["leak_total"].tolist()[3:] == [0.2, 0.2]
    assert levels["leak_given_start"].notna().tolist() == [False, False, False, True, True]
    assert len(pd.read_csv(folder / "metrics_all.csv")) == 6

    paired = pd.read_csv(folder / "paired_vs_reference.csv", keep_default_na=False)
    assert paired["metric"].tolist() == list(metrics.VALUE_COLUMNS)
    assert set(paired["model"]) == {"CYL-2"} and set(paired["reference"]) == {"IND-3"}
    for _, row in paired.iterrows():
        difference = values["CYL-2"][row["metric"]] - values["IND-3"][row["metric"]]
        assert row["mean_difference"] == pytest.approx(difference.mean(), rel=1e-9, abs=1e-15)
        assert row["lower"] <= row["mean_difference"] <= row["upper"]
        assert row["n_matches"] == 6
    directions = dict(zip(paired["metric"], paired["direction"], strict=True))
    assert directions["log_loss"] == directions["brier"] == "lower is better"
    assert directions["top1"] == directions["top5"] == "higher is better"

    against = pd.read_csv(folder / "paired_vs_transition.csv", keep_default_na=False)
    assert set(against["reference"]) == {"transition"}
    assert against["model"].drop_duplicates().tolist() == ["uniform", "marginal", *MODELS]
    assert len(against) == 5 * len(metrics.VALUE_COLUMNS)
    for stem in ("metrics_by_budget", "paired_vs_reference", "paired_vs_transition"):
        text = (folder / f"{stem}.tex").read_text()
        assert "\\begin{tabular}" in text and text.startswith("% ")
    assert "model minus the reference family" in (folder / "paired_vs_reference.tex").read_text()
    record = json.loads((folder / "tables.json").read_text())
    assert record["bootstrap"]["seed_keys"] == [71] and record["bootstrap"]["n_resamples"] == 200


def test_who_an_interval_favours():
    from cylmix.decision.destination_tables import favours

    assert favours("log_loss", -0.2, -0.1) == "model"
    assert favours("log_loss", 0.1, 0.2) == "reference"
    assert favours("top1", 0.1, 0.2) == "model"
    assert favours("top5", -0.2, -0.1) == "reference"
    assert favours("brier", -0.1, 0.1) == "neither"


def test_figures(chain):
    folder = chain["root"] / "results" / "figures" / "destination" / "val"
    for stem in ("reliability", "manager", "xt_by_start_zone"):
        for suffix in (".pdf", ".png", ".csv"):
            assert (folder / f"{stem}{suffix}").stat().st_size > 0
    maps = pd.read_csv(folder / "manager.csv")
    assert len(maps) == 3 * 4 * N_ZONES
    assert maps["forecaster"].drop_duplicates().tolist() == [
        "Real end points",
        "transition",
        "IND-3",
        "CYL-2",
    ]
    forecasts = maps[maps["forecaster"] != "Real end points"]
    sums = forecasts.groupby(["location", "forecaster"])["probability"].sum()
    assert sums.to_numpy() == pytest.approx(1.0, abs=1e-9)
    reliability = pd.read_csv(folder / "reliability.csv")
    assert set(reliability["forecaster"]) == {"transition", "IND-3", "CYL-2"}
    equal_mass = reliability[reliability["panel"] == "pairs, equal-mass bins"]
    assert (equal_mass.groupby("forecaster").size() == 15).all()
    assert set(reliability["mark"]) <= {"filled", "hollow", "lower edge", "empty"}
    assert (reliability.loc[reliability["n"] == 0, "mark"] == "empty").all()
    drawn = reliability[reliability["n"] > 0]
    on_edge = (drawn["mean_outcome"] == 0) & (drawn["panel"] != "top label, equal-mass bins")
    assert (drawn.loc[on_edge, "mark"] == "lower edge").all() and on_edge.any()
    assert (
        drawn.loc[~on_edge, "mark"] == np.where(drawn.loc[~on_edge, "n"] < 1000, "hollow", "filled")
    ).all()
    xt = pd.read_csv(folder / "xt_by_start_zone.csv")
    n_sampled = len(pd.read_parquet(chain["root"] / "data" / "zones" / "sample__val.parquet"))
    assert (xt.groupby("forecaster")["n"].sum() == n_sampled).all()
    record = json.loads((folder / "figures.json").read_text())
    for name, rows in xt.groupby("forecaster"):
        gap = (rows["mean_forecast"] - rows["mean_realized"]) ** 2
        weighted = np.sqrt(np.average(gap, weights=rows["n"]))
        assert rows["rms_gap_pass_weighted"].to_numpy() == pytest.approx(weighted, rel=1e-12)
        assert rows["rms_gap_unweighted"].to_numpy() == pytest.approx(
            np.sqrt(gap.mean()), rel=1e-12
        )
        assert record["xt_rms_gap_of_zone_means"][name] == pytest.approx(
            {"rms_gap_pass_weighted": weighted, "rms_gap_unweighted": np.sqrt(gap.mean())}
        )
    assert record["reliability_min_bin_pairs"] == 1000


# ----- the lock of the test split ------------------------------------------------------


def test_the_access_log_has_the_columns_of_the_scoring_script():
    assert _load_script("score_model").ACCESS_LOG_COLUMNS == destination.ACCESS_LOG_COLUMNS


@pytest.mark.parametrize("stage", STAGES_WITH_SPLIT)
def test_the_test_split_is_refused_without_final(workspace, stage):
    with pytest.raises(LockedSplitError):
        workspace["run"](stage, "--split", "test")
    root = workspace["root"]
    assert _log_rows(root) == []
    assert not (root / "data" / "zones").exists()
    assert not (root / "results" / "destination" / "test").exists()


def test_final_needs_a_clean_tree(workspace):
    root = workspace["root"]
    with (root / "configs" / "budgets.yaml").open("a") as f:
        f.write("# a change\n")
    assert workspace["run"]("sample", "--split", "test", "--final") == 1
    _git(root, "checkout", "configs/budgets.yaml")
    # A code file that git does not track is not part of the commit either.
    (root / "configs" / "new.yaml").write_text("a: 1\n")
    assert workspace["run"]("sample", "--split", "test", "--final") == 1
    assert _log_rows(root) == []
    assert not (root / "data" / "zones").exists()


def test_final_logs_each_access_and_refuses_a_second_time(workspace):
    root, run = workspace["root"], workspace["run"]
    commit = _git(root, "rev-parse", "HEAD")
    test_rows = workspace["frame"]["split"] == "test"

    assert run("sample", "--split", "test", "--final") == 0
    sample = pd.read_parquet(root / "data" / "zones" / "sample__test.parquet")
    rows = _log_rows(root)
    assert len(rows) == 1
    assert rows[0]["split"] == "test" and rows[0]["model_file"] == ""
    assert rows[0]["output"] == "data/zones/sample__test.parquet"
    assert rows[0]["n_passes"] == str(int(test_rows.sum())) and rows[0]["git_commit"] == commit
    assert set(sample["event_id"]) <= set(workspace["frame"].loc[test_rows, "event_id"])
    # The sample of a locked split is drawn one time.
    assert run("sample", "--split", "test", "--final") == 0
    assert len(_log_rows(root)) == 1

    assert run("zones", "--split", "test", "--final") == 0
    rows = _log_rows(root)
    assert [row["output"] for row in rows[1:]] == [f"data/zones/{m}__test.npz" for m in MODELS]
    assert [row["model_file"] for row in rows[1:]] == [f"results/models/{m}.json" for m in MODELS]
    assert all(row["n_passes"] == str(len(sample)) for row in rows[1:])
    assert all(row["git_commit"] == commit and len(row["model_sha256"]) == 64 for row in rows[1:])

    files = sorted((root / "data" / "zones").glob("*__test.npz"))
    before = [file.stat().st_mtime_ns for file in files]
    assert run("zones", "--split", "test", "--final") == 0
    assert [file.stat().st_mtime_ns for file in files] == before
    assert len(_log_rows(root)) == 4
    # A model with a row in the log is refused also when its file is gone.
    files[0].unlink()
    assert run("zones", "--split", "test", "--final") == 0
    assert not files[0].exists() and len(_log_rows(root)) == 4


def test_final_runs_the_later_stages_on_the_test_split(workspace):
    root, run = workspace["root"], workspace["run"]
    for stage in ("sample", "zones", "metrics", "tables"):
        assert run(stage, "--split", "test", "--final") == 0
    assert len(_log_rows(root)) == 4
    summary = json.loads((root / "results" / "destination" / "test" / "CYL-2.json").read_text())
    assert summary["final"] is True and summary["split"] == "test" and summary["check"]["ok"]
    assert (root / "results" / "tables" / "destination" / "test" / "tables.json").exists()
    # The figures read the pass table of the split again: one more row.
    assert run("figures", "--split", "test", "--final") == 0
    rows = _log_rows(root)
    assert len(rows) == 5 and rows[-1]["output"] == "results/figures/destination/test"
    with pytest.raises(LockedSplitError):
        run("metrics", "--split", "test")


# ----- the lock when the access log is a tracked file ----------------------------------


def _final(workspace, stage, *extra):
    return workspace["run"](stage, "--split", "test", "--final", *extra)


def test_tracked_log_clean_tree_passes(tracked):
    assert _git(tracked["root"], "status", "--porcelain", "--untracked-files=no") == ""
    assert _final(tracked, "sample") == 0
    assert len(_log_rows(tracked["root"])) == 2


def test_new_rows_in_the_access_log_do_not_close_the_lock(tracked):
    root = tracked["root"]
    assert _final(tracked, "sample") == 0
    # The row of the sample makes the tracked log differ from the commit.
    assert _git(root, "status", "--porcelain", "--untracked-files=no").split() == ["M", LOG]
    assert _final(tracked, "zones", "--models", "IND-2") == 0
    assert _final(tracked, "zones", "--models", "CYL-2") == 0
    assert len(_log_rows(root)) == 4
    assert (root / "data" / "zones" / "CYL-2__test.npz").exists()


def test_a_change_in_another_tracked_file_refuses(tracked):
    root = tracked["root"]
    assert _final(tracked, "sample") == 0
    with (root / "configs" / "budgets.yaml").open("a") as f:
        f.write("# a change\n")
    for stage in ("zones", "metrics", "tables", "figures"):
        assert _final(tracked, stage) == 1
    assert len(_log_rows(root)) == 2
    assert not list((root / "data" / "zones").glob("*.npz"))
    _git(root, "checkout", "configs/budgets.yaml")
    assert _final(tracked, "zones", "--models", "IND-2") == 0


def test_an_untracked_code_file_refuses(tracked):
    root = tracked["root"]
    assert _final(tracked, "sample") == 0
    (root / "configs" / "new.yaml").write_text("a: 1\n")
    assert _final(tracked, "zones") == 1
    assert len(_log_rows(root)) == 2
    assert not list((root / "data" / "zones").glob("*.npz"))


def test_a_log_that_lost_or_changed_a_committed_row_refuses(tracked):
    root = tracked["root"]
    assert _final(tracked, "sample") == 0
    log = root / LOG
    # Bytes, not text: the rows end with the line ends of the csv module.
    content = log.read_bytes()
    log.write_bytes(content.replace(b"IND-2__test.json", b"IND-9__test.json"))
    assert _final(tracked, "zones") == 1
    lines = content.splitlines(keepends=True)
    log.write_bytes(lines[0] + b"".join(lines[2:]))
    assert _final(tracked, "zones") == 1
    assert not list((root / "data" / "zones").glob("*.npz"))
    log.write_bytes(content)
    assert _final(tracked, "zones", "--models", "IND-2") == 0


def test_a_second_zones_run_of_a_logged_model_refuses(tracked, capsys):
    root = tracked["root"]
    assert _final(tracked, "sample") == 0
    assert _final(tracked, "zones", "--models", "IND-3") == 0
    file = root / "data" / "zones" / "IND-3__test.npz"
    before = file.stat().st_mtime_ns
    capsys.readouterr()
    assert _final(tracked, "zones", "--models", "IND-3") == 0
    assert "IND-3: refused" in capsys.readouterr().out
    assert file.stat().st_mtime_ns == before and len(_log_rows(root)) == 3
    file.unlink()
    assert _final(tracked, "zones", "--models", "IND-3") == 0
    assert not file.exists() and len(_log_rows(root)) == 3


def test_rehearsal_of_the_five_final_stages_with_a_tracked_log(tracked):
    """The planned final run: five commands in sequence, the log grows in between."""
    root = tracked["root"]
    commit = _git(root, "rev-parse", "HEAD")
    for stage in ("sample", "zones", "metrics", "tables", "figures"):
        assert _final(tracked, stage) == 0, stage
    rows = _log_rows(root)
    # One earlier row, the sample, three models, the pass table for the figures.
    assert len(rows) == 6
    assert [row["output"] for row in rows[1:]] == [
        "data/zones/sample__test.parquet",
        *(f"data/zones/{name}__test.npz" for name in MODELS),
        "results/figures/destination/test",
    ]
    assert all(row["git_commit"] == commit for row in rows[1:])
    # The committed rows are still the first rows of the file.
    committed = _git(root, "show", f"HEAD:{LOG}")
    assert (root / LOG).read_text().startswith(committed)

    folder = root / "results" / "destination" / "test"
    first = json.loads((folder / "sample.json").read_text())
    # The record of the sample is written after its row: the log has grown already.
    assert first["git_dirty"] is False
    for file in [
        folder / "sample.json",
        folder / "CYL-2.json",
        folder / "transition.json",
        root / "results" / "tables" / "destination" / "test" / "tables.json",
        root / "results" / "figures" / "destination" / "test" / "figures.json",
    ]:
        record = json.loads(file.read_text())
        assert record["final"] is True and record["git_commit"] == commit
        # Only the access log differs from the commit, and the record says so.
        assert record["git_dirty"] is False and record["git_untracked_code"] == []
        assert record["git_dirty_ignores"] == LOG
        assert record["access_log_state"] == "rows added since the commit"
    with np.load(root / "data" / "zones" / "IND-2__test.npz") as data:
        meta = json.loads(str(data["meta"]))
    assert meta["git_dirty"] is False and meta["git_dirty_ignores"] == LOG


def test_provenance_of_a_validation_run_reports_other_changes(tracked):
    root = tracked["root"]
    with (root / "configs" / "budgets.yaml").open("a") as f:
        f.write("# a change\n")
    assert tracked["run"]("sample") == 0
    record = json.loads((root / "results" / "destination" / "val" / "sample.json").read_text())
    assert record["git_dirty"] is True and record["access_log_state"] == "as in the commit"
