"""The team-forecast script: the stages on synthetic passes, and the lock of the test split."""

import csv
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from cylmix.decision import (
    destination,
    metrics,
    scouting_eval,
    scouting_figures,
    scouting_tables,
)
from cylmix.decision.baselines import fit_baselines, load_baselines
from cylmix.decision.zones import zone_probabilities
from cylmix.pitch import zone_index
from model_helpers import random_cyl, random_ind

ROOT = Path(__file__).resolve().parents[1]
PER_MATCH = 12
# Two teams per competition; every match of a competition is between its two teams.
TEAMS = {2: (21, 22), 11: (31, 32)}
MATCHES = {"train": 4, "val": 2, "test": 2}
N_VALUES = (1, 3)
TAU_PRIMARY = (5.0, 50.0)
TAU_LONG = (1.0, 5.0, 50.0, 500.0)
MODELS = ("IND-3", "CYL-2", "IND-4", "CYL-3")
LOG = "results/test_access_log.csv"


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _load_script("06c_scouting")


def _git(repo, *arguments):
    # No hooks, no signing and no identity from the machine: the commit is self-contained.
    options = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    options += ["-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null"]
    done = subprocess.run(
        ["git", "-C", str(repo), *options, *arguments], check=True, capture_output=True, text=True
    )
    return done.stdout.strip()


def _passes(rng, same_day=False):
    """Passes of 8 matches per competition, one per week, in the order train, val, test.

    With ``same_day`` the first validation match of competition 2 has the date of its
    last training match.
    """
    frames = []
    match_id = 100
    for competition, teams in TEAMS.items():
        day = pd.Timestamp("2016-01-02")
        for split, n_matches in MATCHES.items():
            for index in range(n_matches):
                date = day
                if same_day and competition == 2 and split == "val" and index == 0:
                    date = day - pd.Timedelta(days=7)
                for team in teams:
                    n = int(rng.integers(15, 26))
                    start = np.column_stack([rng.uniform(2, 103, n), rng.uniform(2, 66, n)])
                    # An end point at 3 to 30 m from the start, pulled back onto the pitch.
                    angle = rng.uniform(-np.pi, np.pi, n)
                    length = rng.uniform(3, 30, n)
                    step = np.column_stack([np.cos(angle), np.sin(angle)])
                    end = np.clip(start + length[:, None] * step, [0.5, 0.5], [104.5, 67.5])
                    move = end - start
                    frames.append(
                        pd.DataFrame(
                            {
                                "match_id": match_id,
                                "competition_id": competition,
                                "team_id": team,
                                "match_date": date.strftime("%Y-%m-%d"),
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
                day += pd.Timedelta(days=7)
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
    budgets = {
        "hier_children": 3,
        "gmm4_tolerance": 0.05,
        # IND-3 and CYL-2 have 35 free parameters, IND-4 has 47 and CYL-3 has 53.
        "budgets": {
            "B1": {"q": 35, "K": {"IND": 3, "CYL": 2}},
            "B2": {"q": 47, "K": {"IND": 4, "CYL": 3}},
        },
    }
    forecasts = read("destination.yaml")
    forecasts["forecasts"]["sample"]["passes_per_match"] = PER_MATCH
    config = read("scouting.yaml")
    block = config["scouting"]
    block["families"] = ["IND", "CYL"]
    block["primary_budget"], block["sensitivity_budget"] = "B1", "B2"
    block["n_matches"] = list(N_VALUES)
    block["tau"] = {"primary": list(TAU_PRIMARY), "long": list(TAU_LONG)}
    block["iterated"]["budget"] = "B1"
    block["mechanism"] = {"tau": 5, "n_matches": 1}
    for name, content in [
        ("experiment.yaml", experiment),
        ("numerics.yaml", read("numerics.yaml")),
        ("budgets.yaml", budgets),
        ("destination.yaml", forecasts),
        ("scouting.yaml", config),
    ]:
        (folder / name).write_text(yaml.safe_dump(content, sort_keys=False))
    return folder / "scouting.yaml"


def _phase6a(root, frame, models, split):
    """Sample of the zone forecasts and the stored log-loss of each forecaster on it.

    The log-loss comes from ``zone_probabilities`` and the zone metrics: the path of the
    zone forecasts, which the team forecast must meet at n = 0.
    """
    job = destination.Job(
        controls=destination.DestinationControls.from_yaml(root / "configs" / "destination.yaml"),
        root=root,
        repo=root,
        config_file=root / "configs" / "destination.yaml",
        final=split == "test",
        jobs=1,
    )
    assert destination.stage_sample(job, split) == destination.DONE
    sample = pd.read_parquet(root / "data" / "zones" / f"sample__{split}.parquet")
    starts, end = sample[["s_x", "s_y"]].to_numpy(), sample["end_zone"].to_numpy()
    out = root / "results" / "destination" / split
    forecasts = {name: zone_probabilities(model, starts).probabilities for name, model in models}
    baselines = load_baselines(root / "results" / "destination" / "baselines.json")
    forecasts["transition"] = baselines.transition.predict(sample["start_zone"].to_numpy())
    for name, p in forecasts.items():
        loss = metrics.log_loss_values(metrics.floor_probabilities(p), end)
        (out / f"{name}.json").write_text(json.dumps({"log_loss": float(loss.mean())}))
    return sample


def make_workspace(root, same_day=False):
    """Synthetic passes of four teams, models, second fits, baselines, configs, a git tree."""
    rng = np.random.default_rng(21)
    frame = _passes(rng, same_day)
    (root / "data" / "processed").mkdir(parents=True)
    frame.to_parquet(root / "data" / "processed" / "passes.parquet", index=False)
    config = _configs(root)

    def models(first_seed):
        return {
            "IND-3": random_ind(np.random.default_rng(first_seed), 3, spread=1.0),
            "CYL-2": random_cyl(np.random.default_rng(first_seed + 1), 2, spread=1.0),
            "IND-4": random_ind(np.random.default_rng(first_seed + 2), 4, spread=1.0),
            "CYL-3": random_cyl(np.random.default_rng(first_seed + 3), 3, spread=1.0),
        }

    main, second = models(1), models(50)
    for folder, fits in (("results/models", main), ("results/models/replicate", second)):
        (root / folder).mkdir(parents=True)
        for name, model in fits.items():
            (root / folder / f"{name}.json").write_text(model.to_json())

    zones = {
        split: (
            zone_index(rows[["s_x", "s_y"]].to_numpy()),
            zone_index(rows[["e_x", "e_y"]].to_numpy()),
        )
        for split, rows in frame.groupby("split")
    }
    baselines = fit_baselines(*zones["train"], *zones["val"], alphas=(0.1,))
    (root / "results" / "destination").mkdir(parents=True)
    (root / "results" / "destination" / "baselines.json").write_text(baselines.to_json())

    # The configs and the models are in the commit; data and results are not.
    (root / ".gitignore").write_text("data/\n")
    _git(root, "init", "-q")
    _git(root, "add", ".gitignore", "configs", "results/models")
    _git(root, "commit", "-q", "-m", "first")
    sample = _phase6a(root, frame, main.items(), "val")

    def run(stage, *extra):
        arguments = [stage, "--config", str(config), "--root", str(root), "--repo", str(root)]
        return script.main([*arguments, "--jobs", "1", *extra], code_repo=root)

    return {
        "root": root,
        "run": run,
        "frame": frame,
        "models": main,
        "second": second,
        "config": config,
        "sample": sample,
    }


VAL_STAGES = ("adapt", "forecast", "choose-tau", "metrics", "replicate", "mechanism", "figures")


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    """A workspace on which every validation stage ran one time."""
    made = make_workspace(tmp_path_factory.mktemp("chain"))
    made["codes"] = {stage: made["run"](stage) for stage in VAL_STAGES}
    return made


@pytest.fixture
def workspace(tmp_path):
    return make_workspace(tmp_path)


def _log_rows(root):
    log = root / LOG
    if not log.exists():
        return []
    with log.open(newline="") as f:
        return list(csv.DictReader(f))


def _scored(made, split="val"):
    """The sampled passes with their team, joined in the test from the pass table."""
    frame = made["frame"]
    sample = pd.read_parquet(made["root"] / "data" / "zones" / f"sample__{split}.parquet")
    return sample.merge(frame[["event_id", "team_id"]], on="event_id", validate="one_to_one")


def _adaptation_rows(frame, team, n):
    """Training passes of the n latest training matches of a team, found by hand."""
    train = frame[(frame["split"] == "train") & (frame["team_id"] == team)]
    latest = sorted(train["match_id"].unique())[-n:]  # the match ids go up with the date
    return train[train["match_id"].isin(latest)]


def _losses(root, label, split="val"):
    return pd.read_parquet(root / "data" / "scouting" / f"loss__{label}__{split}.parquet")


# ----- the stages on the validation split ----------------------------------------------


def test_every_stage_ends_well(chain):
    assert chain["codes"] == dict.fromkeys(VAL_STAGES, 0)
    assert _log_rows(chain["root"]) == []


def test_adaptation_sets_are_the_latest_training_matches(chain):
    record = json.loads((chain["root"] / "results" / "scouting" / "adaptation.json").read_text())
    frame = chain["frame"]
    assert record["n_teams"] == 4 and record["date_check"]["ok"]
    assert record["date_check"]["smallest_gap_days"] == 7
    for team in record["teams"]:
        own = frame[frame["team_id"] == team["team_id"]]
        assert team["n_training_matches"] == MATCHES["train"]
        assert team["first_validation_match_date"] == own[own["split"] == "val"]["match_date"].min()
        for n in N_VALUES:
            rows = _adaptation_rows(frame, team["team_id"], n)
            entry = team["adaptation"][str(n)]
            assert sorted(entry["match_ids"]) == sorted(rows["match_id"].unique())
            assert entry["match_ids"] == sorted(entry["match_ids"], reverse=True)
            assert entry["n_passes"] == len(rows)
            assert max(entry["match_dates"]) < team["first_validation_match_date"]


def test_n0_is_the_zone_forecast_of_the_model(chain):
    scored = _scored(chain)
    starts, end = scored[["s_x", "s_y"]].to_numpy(), scored["end_zone"].to_numpy()
    for name, model in chain["models"].items():
        losses = _losses(chain["root"], name)
        assert losses["event_id"].tolist() == scored["event_id"].tolist()
        assert losses["team_id"].tolist() == scored["team_id"].tolist()
        p = zone_probabilities(model, starts).probabilities
        expected = metrics.log_loss_values(metrics.floor_probabilities(p), end)
        assert np.abs(losses["own"].to_numpy() - expected).max() < 1e-10
        record = json.loads(
            (chain["root"] / "results" / "scouting" / "val" / f"forecast__{name}.json").read_text()
        )
        assert record["phase6a"]["ok"] and abs(record["phase6a"]["difference"]) < 1e-12
        assert record["final"] is False and record["master_seed"] == 20261115


def _team_weights(made, model, rows_of_team, tau):
    """Team weights by hand: one row of weights per scored pass."""
    scored = _scored(made)
    weights = np.empty((len(scored), model.K))
    for team in np.unique(scored["team_id"]):
        rows = rows_of_team(team)
        r = model.responsibilities(rows[["s_x", "s_y", "ell"]].to_numpy(), rows["theta"].to_numpy())
        weights[scored["team_id"] == team] = (r.sum(axis=0) + tau * model.weights) / (
            len(rows) + tau
        )
    return scored, weights


@pytest.mark.parametrize(("name", "n", "tau"), [("CYL-2", 1, 5.0), ("IND-4", 3, 500.0)])
def test_step_columns_are_the_forecasts_with_the_team_weights(chain, name, n, tau):
    model, frame = chain["models"][name], chain["frame"]
    scored, weights = _team_weights(
        chain, model, lambda team: _adaptation_rows(frame, team, n), tau
    )
    p = zone_probabilities(model, scored[["s_x", "s_y"]].to_numpy(), weights=weights).probabilities
    expected = metrics.log_loss_values(
        metrics.floor_probabilities(p), scored["end_zone"].to_numpy()
    )
    column = scouting_eval.column(scouting_eval.STEP, n, tau)
    assert np.abs(_losses(chain["root"], name)[column].to_numpy() - expected).max() < 1e-10


def test_self_column_uses_the_validation_passes_of_the_team(chain):
    model, frame = chain["models"]["CYL-2"], chain["frame"]
    val = frame[frame["split"] == "val"]
    scored, weights = _team_weights(chain, model, lambda team: val[val["team_id"] == team], 5.0)
    p = zone_probabilities(model, scored[["s_x", "s_y"]].to_numpy(), weights=weights).probabilities
    expected = metrics.log_loss_values(
        metrics.floor_probabilities(p), scored["end_zone"].to_numpy()
    )
    assert np.abs(_losses(chain["root"], "CYL-2")["self__tau5"].to_numpy() - expected).max() < 1e-10


def test_iterated_columns_exist_at_the_primary_budget_only(chain):
    root = chain["root"]
    assert "iter__n3__tau50" in _losses(root, "CYL-2") and "iter__n1__tau1" in _losses(
        root, "IND-3"
    )
    assert not [c for c in _losses(root, "CYL-3").columns if c.startswith("iter")]
    record = json.loads((root / "results" / "scouting" / "adapt.json").read_text())
    assert record["forecasters"]["IND-3"]["iterated"]["n_not_converged"] == 0
    assert "iterated" not in record["forecasters"]["IND-4"]


def test_team_matrix_columns(chain):
    root, frame = chain["root"], chain["frame"]
    scored = _scored(chain)
    losses = _losses(root, "team-matrix")
    matrix = load_baselines(root / "results" / "destination" / "baselines.json").transition.matrix
    start, end = scored["start_zone"].to_numpy(), scored["end_zone"].to_numpy()
    own = -np.log(matrix[start, end])
    assert np.abs(losses["own"].to_numpy() - own).max() < 1e-12
    tau, expected = 50.0, np.empty(len(scored))
    for i, row in scored.reset_index(drop=True).iterrows():
        rows = _adaptation_rows(frame, row["team_id"], 3)
        from_zone = rows[zone_index(rows[["s_x", "s_y"]].to_numpy()) == row["start_zone"]]
        to_zone = (zone_index(from_zone[["e_x", "e_y"]].to_numpy()) == row["end_zone"]).sum()
        p = (to_zone + tau * matrix[row["start_zone"], row["end_zone"]]) / (len(from_zone) + tau)
        expected[i] = -np.log(p)
    assert np.abs(losses["step__n3__tau50"].to_numpy() - expected).max() < 1e-12


def test_tau_record_and_team_weights(chain):
    root = chain["root"]
    record = json.loads((root / "results" / "scouting" / "tau.json").read_text())
    assert record["split"] == "val" and record["grids"]["primary"] == list(TAU_PRIMARY)
    assert set(record["chosen"]) == {*MODELS, "team-matrix"}
    for label, kinds in record["chosen"].items():
        losses = _losses(root, label)
        assert set(kinds) == ({"step", "iter"} if label in ("IND-3", "CYL-2") else {"step"})
        for kind, by_n in kinds.items():
            for n in N_VALUES:
                entry = by_n[str(n)]
                means = {tau: losses[f"{kind}__n{n}__tau{tau:g}"].mean() for tau in TAU_LONG}
                assert entry["log_loss"] == {
                    f"{tau:g}": pytest.approx(v) for tau, v in means.items()
                }
                for grid, taus in (("primary", TAU_PRIMARY), ("long", TAU_LONG)):
                    best = min(means[tau] for tau in taus)
                    assert entry[grid] == max(tau for tau in taus if means[tau] == best)
                    assert entry[f"{grid}_on_edge"] == (entry[grid] in (min(taus), max(taus)))

    model, frame = chain["models"]["CYL-2"], chain["frame"]
    for n in N_VALUES:
        table = pd.read_csv(root / "results" / "scouting" / "weights" / f"CYL-2__n{n}.csv")
        assert list(table.columns) == ["team_id", "n_passes", "tau", "w0", "w1"]
        assert table["team_id"].tolist() == [21, 22, 31, 32]
        assert (table["tau"] == record["chosen"]["CYL-2"]["step"][str(n)]["primary"]).all()
        assert np.allclose(table[["w0", "w1"]].sum(axis=1), 1.0, rtol=0, atol=1e-12)
        for _, row in table.iterrows():
            rows = _adaptation_rows(frame, row["team_id"], n)
            r = model.responsibilities(
                rows[["s_x", "s_y", "ell"]].to_numpy(), rows["theta"].to_numpy()
            )
            expected = (r.sum(axis=0) + row["tau"] * model.weights) / (len(rows) + row["tau"])
            assert row["n_passes"] == len(rows)
            assert np.allclose(
                row[["w0", "w1"]].to_numpy(dtype=float), expected, rtol=0, atol=1e-13
            )


def test_level_and_paired_tables(chain):
    root = chain["root"]
    out = root / "results" / "tables" / "scouting" / "val"
    tau = json.loads((root / "results" / "scouting" / "tau.json").read_text())["chosen"]
    for suffix, grid in (("", "primary"), ("_long_grid", "long")):
        levels = pd.read_csv(out / f"levels{suffix}.csv")
        assert list(levels.columns) == scouting_tables.LEVEL_COLUMNS
        assert set(levels["forecaster"]) == {*MODELS, "team-matrix", "global-matrix"}
        assert (levels["grid"] == grid).all() and (levels["n_matches"] == 4).all()
        for label in (*MODELS, "team-matrix"):
            rows = levels[levels["forecaster"] == label].set_index("n")
            assert rows.index.tolist() == [0, *N_VALUES]
            losses = _losses(root, label)
            assert rows.loc[0, "log_loss"] == pytest.approx(losses["own"].mean(), rel=1e-12)
            for n in N_VALUES:
                chosen = tau[label]["step"][str(n)][grid]
                assert rows.loc[n, "tau"] == chosen
                column = f"step__n{n}__tau{chosen:g}"
                assert rows.loc[n, "log_loss"] == pytest.approx(losses[column].mean(), rel=1e-12)
                assert rows.loc[n, "lower"] <= rows.loc[n, "log_loss"] <= rows.loc[n, "upper"]
        both = levels[levels["n"] == 0].set_index("forecaster")["log_loss"]
        assert both["team-matrix"] == both["global-matrix"]

        paired = pd.read_csv(out / f"paired{suffix}.csv")
        assert list(paired.columns) == scouting_tables.PAIRED_COLUMNS
        counts = paired.groupby("comparison").size().to_dict()
        assert counts == {
            scouting_tables.VS_FAMILY: 2 * 3,  # CYL minus IND at 2 budgets and n = 0, 1, 3
            scouting_tables.VS_TEAM_MATRIX: 4 * 2,
            scouting_tables.VS_OWN: 5 * 2,
            scouting_tables.VS_GLOBAL: 4 * 3 + 2,
        }
        row = paired[
            (paired["comparison"] == scouting_tables.VS_FAMILY)
            & (paired["budget"] == "B2")
            & (paired["n"] == 3)
        ].iloc[0]
        assert (row["model"], row["reference"]) == ("CYL-3", "IND-4")
        assert row["mean_difference"] == pytest.approx(row["mean_model"] - row["mean_reference"])
        assert row["lower"] <= row["mean_difference"] <= row["upper"]
        assert (out / f"levels{suffix}.tex").read_text().count("\\\\") == 1 + 6
    metadata = json.loads((root / "results" / "scouting" / "val" / "metrics.json").read_text())
    assert (
        metadata["bootstrap"]["seed_keys"] == [91] and metadata["bootstrap"]["n_resamples"] == 200
    )
    assert metadata["final"] is False and set(metadata["phase6a_n0_differences"]) == {
        *MODELS,
        "team-matrix",
    }


def test_iterated_table(chain):
    table = pd.read_csv(chain["root"] / "results" / "tables" / "scouting" / "val" / "iterated.csv")
    assert list(table.columns) == scouting_tables.ITERATED_COLUMNS
    assert set(table["model"]) == {"IND-3", "CYL-2"} and len(table) == 2 * 2 * len(N_VALUES)
    assert (table["n_teams_not_converged"] == 0).all() and (table["max_rounds"] >= 1).all()
    difference = table["log_loss_iterated"] - table["log_loss_step"]
    assert np.allclose(table["mean_difference"], difference, rtol=0, atol=1e-12)


def test_seed_sensitivity_table(chain):
    root = chain["root"]
    table = pd.read_csv(root / "results" / "tables" / "scouting" / "val" / "seed_sensitivity.csv")
    assert list(table.columns) == scouting_tables.SEED_COLUMNS
    # 2 budgets, n = 0, 1, 3 and the four pairings of fits.
    assert len(table) == 2 * 3 * 4
    for _, rows in table.groupby(["budget", "n"]):
        assert sorted(zip(rows["ind_fit"], rows["cyl_fit"], strict=True)) == [
            ("main", "main"),
            ("main", "second"),
            ("second", "main"),
            ("second", "second"),
        ]
        assert (rows["range_low"] == rows["mean_difference"].min()).all()
        assert (rows["range_high"] == rows["mean_difference"].max()).all()
    # The second fits of the toy project are other solutions than the main fits.
    assert table["same_as_main"].dtype == bool and not table["same_as_main"].any()
    record = json.loads((root / "results" / "scouting" / "val" / "replicate.json").read_text())
    assert set(record["same_as_main"].values()) == {False}
    assert min(record["max_gap_to_main_n0"].values()) > scouting_tables.SAME_FIT_TOLERANCE
    paired = pd.read_csv(root / "results" / "tables" / "scouting" / "val" / "paired.csv")
    main = table[(table["ind_fit"] == "main") & (table["cyl_fit"] == "main")]
    same = paired[paired["comparison"] == scouting_tables.VS_FAMILY]
    merged = main.merge(same, on=["budget", "n"], suffixes=("", "_paired"))
    assert len(merged) == 6
    assert np.array_equal(merged["mean_difference"], merged["mean_difference_paired"])
    assert np.array_equal(merged["lower"], merged["lower_paired"])
    second = _losses(root, "replicate__CYL-2")
    assert not [c for c in second.columns if c.startswith(("self", "iter"))]
    scored = _scored(chain)
    p = zone_probabilities(
        chain["second"]["CYL-2"], scored[["s_x", "s_y"]].to_numpy()
    ).probabilities
    expected = metrics.log_loss_values(
        metrics.floor_probabilities(p), scored["end_zone"].to_numpy()
    )
    assert np.abs(second["own"].to_numpy() - expected).max() < 1e-10


def test_a_second_fit_that_repeats_the_main_fit_is_marked(chain, monkeypatch):
    job = scouting_eval.Job(
        controls=scouting_eval.ScoutingControls.from_yaml(chain["config"]),
        root=chain["root"],
        repo=chain["root"],
        config_file=chain["config"],
        final=False,
        jobs=1,
    )
    replicates = job.replicates()
    mains = [m for m in job.models() if m.family in job.controls.replicate_families]
    scored = scouting_eval.load_scored(job, "val", [*mains, *replicates])
    gaps = scouting_tables.second_fit_gaps(job, scored)
    for fit in replicates:
        main = _losses(chain["root"], fit.name)["own"].to_numpy()
        second = _losses(chain["root"], fit.label)["own"].to_numpy()
        assert gaps[fit.label] == np.abs(second - main).max() > 0
    chosen = dict(scouting_eval.read_taus(job)["chosen"])
    for fit in replicates:
        chosen[fit.label] = scouting_eval.choose_taus(job, scored.values[fit.label])
    curves = scouting_tables.Curves(scored, chosen, scouting_eval.PRIMARY)
    bootstrap = scouting_tables.bootstrap_settings(job, "val")
    # As if the second CYL fits were the main CYL fits with other component labels.
    as_main = {f.label: 0.0 if f.family == "CYL" else gaps[f.label] for f in replicates}
    monkeypatch.setattr(scouting_tables, "second_fit_gaps", lambda *_: as_main)
    table = scouting_tables.seed_table(job, curves, bootstrap)
    expected = (table["ind_fit"] == "main") & (table["cyl_fit"] == "second")
    assert expected.sum() == 6 and table["same_as_main"].equals(expected)
    monkeypatch.setattr(scouting_tables, "second_fit_gaps", lambda *_: dict.fromkeys(as_main, 0.0))
    table = scouting_tables.seed_table(job, curves, bootstrap)
    with_second = (table["ind_fit"] == "second") | (table["cyl_fit"] == "second")
    assert table["same_as_main"].equals(with_second)
    saved = pd.read_csv(
        chain["root"] / "results" / "tables" / "scouting" / "val" / "seed_sensitivity.csv"
    )
    old = [c for c in scouting_tables.SEED_COLUMNS if c != "same_as_main"]
    pd.testing.assert_frame_equal(table[old], saved[old], check_exact=False, rtol=0, atol=1e-12)


def test_mechanism_table(chain):
    root = chain["root"]
    table = pd.read_csv(root / "results" / "tables" / "scouting" / "val" / "mechanism.csv")
    assert list(table.columns) == scouting_tables.MECHANISM_COLUMNS
    assert table["forecaster"].tolist() == [*MODELS, "team-matrix"]
    for _, row in table.iterrows():
        losses = _losses(root, row["forecaster"])
        assert row["log_loss_n0"] == pytest.approx(losses["own"].mean(), rel=1e-12)
        assert row["log_loss_honest"] == pytest.approx(losses["step__n1__tau5"].mean(), rel=1e-12)
        assert row["log_loss_self"] == pytest.approx(losses["self__tau5"].mean(), rel=1e-12)
        gap = row["log_loss_self"] - row["log_loss_honest"]
        assert row["self_minus_honest"] == pytest.approx(gap, abs=1e-12)
        assert row["self_minus_honest_lower"] <= gap <= row["self_minus_honest_upper"]


def test_figure_files(chain):
    out = chain["root"] / "results" / "figures" / "scouting" / "val"
    for suffix in ("pdf", "png", "csv"):
        assert (out / f"log_loss_by_n.{suffix}").stat().st_size > 0
    numbers = pd.read_csv(out / "log_loss_by_n.csv")
    assert set(numbers["panel"]) == {"B1", "B2"}
    panel = numbers[numbers["panel"] == "B1"]
    assert set(panel["forecaster"]) == {"IND-3", "CYL-2", "team-matrix", "global-matrix"}


def test_gain_figure_files(chain):
    root = chain["root"]
    out = root / "results" / "figures" / "scouting" / "val"
    for suffix in ("pdf", "png", "csv"):
        assert (out / f"gain_by_n.{suffix}").stat().st_size > 0
    numbers = pd.read_csv(out / "gain_by_n.csv")
    assert list(numbers.columns) == scouting_figures.GAIN_COLUMNS
    assert set(numbers["panel"]) == {"B1", "B2"} and set(numbers["n"]) == set(N_VALUES)
    panel = numbers[numbers["panel"] == "B1"]
    assert set(panel["forecaster"]) == {"IND-3", "CYL-2", "team-matrix"}
    # The plotted numbers are the saved rows "at n minus itself at n = 0", and the gain
    # is the difference of the two saved levels.
    paired = pd.read_csv(root / "results" / "tables" / "scouting" / "val" / "paired.csv")
    own = paired[paired["comparison"] == scouting_tables.VS_OWN]
    merged = numbers.merge(own, left_on=["forecaster", "n"], right_on=["model", "n"])
    assert len(merged) == len(numbers)
    for plotted, saved in (
        ("gain", "mean_difference"),
        ("lower_x", "lower_y"),
        ("upper_x", "upper_y"),
    ):
        assert np.array_equal(merged[plotted], merged[saved])
    assert numbers["gain"].between(numbers["lower"], numbers["upper"]).all()
    levels = pd.read_csv(root / "results" / "tables" / "scouting" / "val" / "levels.csv")
    level = levels.set_index(["forecaster", "n"])["log_loss"]
    for _, row in numbers.iterrows():
        gap = level[row["forecaster"], row["n"]] - level[row["forecaster"], 0]
        assert row["gain"] == pytest.approx(gap, abs=1e-12)
    record = json.loads((out / "figures.json").read_text())
    assert record["gain_table"].endswith("paired.csv")
    assert sum("gain_by_n" in file for file in record["figures"]) == 3


def test_finished_forecasts_are_kept(chain):
    root = chain["root"]
    file = root / "data" / "scouting" / "loss__CYL-2__val.parquet"
    before = file.stat().st_mtime_ns
    assert chain["run"]("adapt") == 0 and chain["run"]("forecast") == 0
    assert file.stat().st_mtime_ns == before


def test_a_forecast_of_other_settings_is_not_used(workspace):
    run = workspace["run"]
    assert run("adapt", "--only", "team-matrix") == 0
    assert run("forecast", "--only", "team-matrix") == 0
    config = yaml.safe_load(workspace["config"].read_text())
    config["scouting"]["tau"]["long"] = [*TAU_LONG, 5000.0]
    workspace["config"].write_text(yaml.safe_dump(config, sort_keys=False))
    assert run("forecast", "--only", "team-matrix") == 1


def test_adapt_refuses_a_scored_match_on_the_day_of_an_adaptation_match(tmp_path, caplog):
    made = make_workspace(tmp_path, same_day=True)
    assert made["run"]("adapt") == 1
    assert "not before its first scored match" in caplog.text
    assert not (tmp_path / "results" / "scouting" / "adaptation.json").exists()


def test_forecast_repeats_the_date_check_on_its_own_passes(workspace):
    run, root = workspace["run"], workspace["root"]
    assert run("adapt", "--only", "team-matrix") == 0
    # A scored match that is an adaptation match of the record: the forecast must stop.
    record_file = root / "results" / "scouting" / "adaptation.json"
    record = json.loads(record_file.read_text())
    scored_match = int(workspace["sample"]["match_id"].iloc[0])
    record["teams"][0]["adaptation"][str(max(N_VALUES))]["match_ids"][0] = scored_match
    record_file.write_text(json.dumps(record))
    assert run("forecast", "--only", "team-matrix") == 1
    assert not (root / "data" / "scouting" / "loss__team-matrix__val.parquet").exists()


# ----- the lock of the test split ------------------------------------------------------


@pytest.mark.parametrize("stage", ["forecast", "metrics", "figures"])
def test_the_test_split_is_refused_without_final(workspace, stage):
    assert workspace["run"]("adapt", "--only", "team-matrix") == 0
    assert workspace["run"](stage, "--split", "test") == 1
    assert _log_rows(workspace["root"]) == []
    assert not list((workspace["root"] / "data" / "scouting").glob("*test*"))


@pytest.fixture(scope="module")
def ready(tmp_path_factory):
    """A workspace after the validation stages, with the locked sample of the test split."""
    made = make_workspace(tmp_path_factory.mktemp("ready"))
    for stage in ("adapt", "forecast", "choose-tau"):
        assert made["run"](stage) == 0
    _phase6a(made["root"], made["frame"], made["models"].items(), "test")
    return made


def test_final_scores_the_test_split_one_time(ready):
    root, run = ready["root"], ready["run"]
    tau_before = (root / "results" / "scouting" / "tau.json").read_bytes()
    rows_before = len(_log_rows(root))

    # A change in a tracked file closes the lock.
    config_text = ready["config"].read_text()
    ready["config"].write_text(config_text + "\n# a note\n")
    assert run("final") == 1
    ready["config"].write_text(config_text)
    assert len(_log_rows(root)) == rows_before

    assert run("final") == 0
    rows = _log_rows(root)[rows_before:]
    # One row for the read of the pass table, then one per forecaster.
    assert [row["split"] for row in rows] == ["test"] * 6
    assert rows[0]["output"] == "data/scouting/teams__test.parquet" and rows[0]["model_file"] == ""
    assert [row["output"] for row in rows[1:]] == [
        f"data/scouting/loss__{label}__test.parquet" for label in (*MODELS, "team-matrix")
    ]
    assert rows[1]["model_file"] == "results/models/IND-3.json"

    test = ready["frame"][ready["frame"]["split"] == "test"]
    losses = _losses(root, "CYL-2", "test")
    assert set(losses["event_id"]) <= set(test["event_id"])
    # The mechanism test is a validation tool: no such column on the test split.
    assert not [c for c in losses.columns if c.startswith("self")]
    assert (root / "results" / "scouting" / "tau.json").read_bytes() == tau_before
    tau = json.loads(tau_before)["chosen"]
    levels = pd.read_csv(root / "results" / "tables" / "scouting" / "test" / "levels.csv")
    for n in N_VALUES:
        row = levels[(levels["forecaster"] == "CYL-2") & (levels["n"] == n)].iloc[0]
        chosen = tau["CYL-2"]["step"][str(n)]["primary"]
        assert row["tau"] == chosen
        assert row["log_loss"] == pytest.approx(losses[f"step__n{n}__tau{chosen:g}"].mean())
    out = root / "results" / "tables" / "scouting" / "test"
    assert (out / "paired_long_grid.tex").exists() and (out / "iterated.csv").exists()
    assert not (out / "mechanism.csv").exists() and not (out / "seed_sensitivity.csv").exists()
    assert (root / "results" / "figures" / "scouting" / "test" / "log_loss_by_n.pdf").exists()
    assert (root / "results" / "figures" / "scouting" / "test" / "gain_by_n.pdf").exists()
    record = json.loads((root / "results" / "scouting" / "test" / "final.json").read_text())
    assert record["final"] is True and record["split"] == "test"
    assert record["git_commit"] == _git(root, "rev-parse", "HEAD")
    metadata = json.loads((root / "results" / "scouting" / "test" / "metrics.json").read_text())
    assert metadata["bootstrap"]["seed_keys"] == [92] and metadata["tau_split"] == "val"

    # A second final scoring is refused, and nothing is read again.
    assert run("final") == 1
    assert len(_log_rows(root)) == rows_before + 6


def _job(made):
    return scouting_eval.Job(
        controls=scouting_eval.ScoutingControls.from_yaml(made["config"]),
        root=made["root"],
        repo=made["root"],
        config_file=made["config"],
        final=False,
        jobs=1,
    )


def test_counts_of_other_adaptation_sets_are_refused(workspace):
    root, run = workspace["root"], workspace["run"]
    assert run("adapt", "--only", "CYL-2", "team-matrix") == 0
    job = _job(workspace)
    model = next(f for f in job.forecasters() if f.label == "CYL-2")
    assert scouting_eval.read_adapt(job, model)["key"]["adaptation_sha256"]
    # The sets of adaptation.json change (as after other training matches), and the
    # count files stay: the date check would read sets that the counts do not come from.
    record_file = root / "results" / "scouting" / "adaptation.json"
    record = json.loads(record_file.read_text())
    record_file.write_text(json.dumps({**record, "adaptation_sha256": "0" * 64}))
    with pytest.raises(destination.StageError, match="other adaptation sets"):
        scouting_eval.read_adapt(job, model)
    assert run("forecast", "--only", "CYL-2", "team-matrix") == 1
    assert not list((root / "data" / "scouting").glob("loss__*"))
    # The other way: one stale count file next to the present sets.
    record_file.write_text(json.dumps(record))
    assert scouting_eval.read_adapt(job, model)["counts"].shape[0] == len(N_VALUES)
    for file in (job.adapt_file("CYL-2"), job.mechanism_file("CYL-2")):
        arrays = scouting_eval._load_npz(file)
        key = arrays.pop("key")
        scouting_eval._save_npz(file, arrays, {**key, "adaptation_sha256": "1" * 64})
    with pytest.raises(destination.StageError, match="other adaptation sets"):
        scouting_eval.read_adapt(job, model)
    with pytest.raises(destination.StageError, match="other adaptation sets"):
        scouting_eval._read_mechanism(job, model, {"key": key, "team_ids": arrays["team_ids"]})
    assert run("forecast", "--only", "CYL-2") == 1
    assert run("forecast", "--only", "team-matrix") == 0
    # The stage 'adapt' makes the stale files again.
    assert run("adapt", "--only", "CYL-2") == 0 and run("forecast", "--only", "CYL-2") == 0


def test_records_name_their_columns(chain):
    root = chain["root"]
    out = root / "results" / "scouting" / "val"
    record_file = out / "forecast__CYL-2.json"
    record = json.loads(record_file.read_text())
    assert set(record["column_notes"]) == {"own", "step", "iter", "self"}
    assert "mechanism test" in record["column_notes"]["self"]
    assert "never a result" in record["column_notes"]["self"]
    assert set(json.loads((out / "forecast__IND-4.json").read_text())["column_notes"]) == {
        "own",
        "step",
        "self",
    }
    second = json.loads((out / "forecast__replicate__CYL-2.json").read_text())
    assert set(second["column_notes"]) == {"own", "step"}
    # A record without the notes gets them at the next run; nothing else changes.
    losses = root / "data" / "scouting" / "loss__CYL-2__val.parquet"
    before = losses.stat().st_mtime_ns
    old = {k: v for k, v in record.items() if k != "column_notes"}
    record_file.write_text(json.dumps(old, indent=1) + "\n")
    assert chain["run"]("forecast", "--only", "CYL-2") == 0
    assert record_file.read_text() == json.dumps(record, indent=1) + "\n"
    assert losses.stat().st_mtime_ns == before


def test_validation_stages_refuse_the_final_flag(ready):
    job = scouting_eval.Job(
        controls=scouting_eval.ScoutingControls.from_yaml(ready["config"]),
        root=ready["root"],
        repo=ready["root"],
        config_file=ready["config"],
        final=True,
        jobs=1,
    )
    for stage in (scouting_eval.stage_adapt, scouting_eval.stage_choose_tau):
        with pytest.raises(destination.StageError):
            stage(job)
    with pytest.raises(destination.StageError):
        scouting_eval.stage_replicate(job)
    with pytest.raises(destination.StageError):
        scouting_tables.write_mechanism_table(job)


def test_final_needs_the_tau_of_the_validation_split(workspace):
    run, root = workspace["run"], workspace["root"]
    assert run("adapt") == 0
    _phase6a(root, workspace["frame"], workspace["models"].items(), "test")
    rows = len(_log_rows(root))
    assert run("final") == 1
    assert len(_log_rows(root)) == rows
    assert not list((root / "data" / "scouting").glob("*test*"))


def test_real_config_holds_the_rules_of_the_specification():
    controls = scouting_eval.ScoutingControls.from_yaml(ROOT / "configs" / "scouting.yaml")
    assert controls.n_values == (1, 2, 5, 10, 20)
    assert controls.tau_primary == (100.0, 300.0, 1000.0, 3000.0)
    assert controls.tau_long == (10.0, 30.0, 100.0, 300.0, 1000.0, 3000.0, 10000.0, 30000.0)
    assert controls.families == ("IND", "CYL", "HIERF", "GMM4")
    assert controls.budgets == ("B3", "B4") and controls.iterated_budget == "B3"
    assert (controls.iteration_tolerance, controls.iteration_max_rounds) == (1e-10, 500)
    assert (controls.mechanism_tau, controls.mechanism_n) == (100.0, 5)
    assert controls.transition_alpha == 0.1 and controls.floor == 1e-12
    assert controls.seed_keys == {"val": 91, "test": 92}
