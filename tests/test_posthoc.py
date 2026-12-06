"""Post hoc tables of SPEC 7.5: paired rows, the Phase 5 rule, the words of the 6A tables,
the predicted endpoint value, and the lock of the stage ``final`` (on a toy project)."""

import csv
import hashlib
import importlib.util
import json
import shutil
import subprocess
import zlib
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from cylmix.config import load_config
from cylmix.decision import destination
from cylmix.decision import destination_tables as dtables
from cylmix.decision.destination_figures import xt_numbers
from cylmix.decision.metrics import floor_probabilities
from cylmix.decision.xt import XTSurface
from cylmix.main_report import MainPaths, build
from cylmix.main_tables import MainControls
from cylmix.pitch import N_ZONES
from cylmix.posthoc import (
    LABEL,
    Pair,
    PassSet,
    PosthocControls,
    PosthocJob,
    compare_with_csv,
    competition_sets,
    destination_rows,
    equal_budget_pairs,
    outcome_levels,
    outcome_pairs,
    phase5_rows,
    power_rows,
    reproduce_phase5,
    start_zone_means,
    value_added_check,
    whole_split,
)
from cylmix.tables import score_set
from main_helpers import COMPETITIONS, write_results

ROOT = Path(__file__).resolve().parents[1]
MASTER_SEED = 20261115
N_RESAMPLES = 200
LOG = "results/test_access_log.csv"
# Matches per competition and passes per match of the toy splits.
SPLITS = {"val": (3, 6), "test": (3, 6), "external": (3, 5)}
# Columns of the earlier check of the test rows of Phase 5.
EARLIER_COLUMNS = [
    "budget",
    "model",
    "q",
    "reference",
    "q_reference",
    "metric",
    "mean_difference",
    "lower",
    "upper",
    "n_rows",
    "n_matches",
]


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "posthoc_script", ROOT / "scripts" / "06d_posthoc.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _load_script()


def _git(repo, *arguments):
    # No hooks, no signing and no identity from the machine: the commit is self-contained.
    options = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    options += ["-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null"]
    done = subprocess.run(
        ["git", "-C", str(repo), *options, *arguments], check=True, capture_output=True, text=True
    )
    return done.stdout.strip()


# ----- a direct computation of the match bootstrap -------------------------------------


def direct_interval(difference, match_ids, competition_ids, keys, n_resamples=N_RESAMPLES):
    """SPEC section 6 written out: per-match sums, matches drawn inside each competition
    (competitions in ascending order, matches in ascending order), percentile interval."""
    frame = pd.DataFrame({"d": difference, "m": match_ids, "c": competition_ids})
    per_match = frame.groupby(["c", "m"])["d"].agg(["sum", "count"]).reset_index()
    seed = np.random.SeedSequence(MASTER_SEED, spawn_key=(zlib.crc32(b"bootstrap"), *keys))
    rng = np.random.default_rng(seed)
    sums, counts = per_match["sum"].to_numpy(), per_match["count"].to_numpy()
    drawn = []
    start = 0
    for _, block in per_match.groupby("c", sort=True):
        size = len(block)
        drawn.append(start + rng.integers(0, size, size=(n_resamples, size)))
        start += size
    drawn = np.concatenate(drawn, axis=1)
    replicates = sums[drawn].sum(axis=1) / counts[drawn].sum(axis=1)
    lower, upper = np.quantile(replicates, [0.025, 0.975])
    return sums.sum() / counts.sum(), lower, upper


def _toy_scores(rng, n_matches=4, per_match=7, competitions=(9, 43)):
    rows = [
        (f"e{c}-{m}-{i}", 100 * c + m, c)
        for c in competitions
        for m in range(n_matches)
        for i in range(per_match)
    ]
    ids = pd.DataFrame(rows, columns=["event_id", "match_id", "competition_id"])
    ids["feasible"] = rng.random(len(ids)) > 0.1
    frames = {}
    for name in ("CYL-4", "GMM4-5"):
        frames[name] = ids.assign(F_B=rng.normal(size=len(ids)), J_B=rng.normal(size=len(ids)))
    return ids, frames


def test_phase5_rows_equal_a_direct_numpy_computation():
    rng = np.random.default_rng(5)
    ids, frames = _toy_scores(rng)
    scores = score_set(frames)
    pair = [Pair("B1", "CYL-4", 71, "GMM4-5", 74)]
    sets = [
        PassSet("external", None, "all", (53,)),
        PassSet("external", 9, "Bundesliga", (53, 9)),
        PassSet("external", 43, "FIFA World Cup 2018", (53, 43)),
    ]
    for pass_set in sets:
        table = phase5_rows(
            scores,
            pair,
            ["F_B", "J_B"],
            pass_set,
            master_seed=MASTER_SEED,
            n_resamples=N_RESAMPLES,
            level=0.95,
        )
        rows = ids["feasible"].to_numpy().copy()
        if pass_set.competition_id is not None:
            rows &= ids["competition_id"].to_numpy() == pass_set.competition_id
        for _, row in table.iterrows():
            metric = row["metric"]
            difference = frames["CYL-4"][metric].to_numpy() - frames["GMM4-5"][metric].to_numpy()
            mean, lower, upper = direct_interval(
                difference[rows],
                ids["match_id"].to_numpy()[rows],
                ids["competition_id"].to_numpy()[rows],
                pass_set.seed_keys,
            )
            assert row["mean_difference"] == pytest.approx(mean, rel=1e-13, abs=1e-15)
            assert row["lower"] == pytest.approx(lower, rel=1e-13, abs=1e-15)
            assert row["upper"] == pytest.approx(upper, rel=1e-13, abs=1e-15)
            assert row["n_rows"] == rows.sum() and row["label"] == LABEL
            assert row["seed_keys"] == json.dumps(list(pass_set.seed_keys))
            assert (row["q"], row["q_reference"]) == (71, 74)


def test_destination_and_outcome_rows_equal_a_direct_numpy_computation():
    rng = np.random.default_rng(6)
    ids, _ = _toy_scores(rng, competitions=(2, 11))
    n = len(ids)
    values = {
        name: ids.assign(
            log_loss=rng.normal(4, 1, n),
            top1=rng.random(n),
            xt_squared_error=rng.random(n) * 1e-3,
        )
        for name in ("CYL-4", "GMM4-5")
    }
    pair = [Pair("B1", "CYL-4", 71, "GMM4-5", 74)]
    table = destination_rows(
        values,
        pair,
        ["log_loss", "top1"],
        "val",
        master_seed=MASTER_SEED,
        seed_keys=(71,),
        n_resamples=N_RESAMPLES,
        level=0.95,
    )
    match_ids, competition_ids = ids["match_id"].to_numpy(), ids["competition_id"].to_numpy()
    for _, row in table.iterrows():
        difference = values["CYL-4"][row["metric"]] - values["GMM4-5"][row["metric"]]
        expected = direct_interval(difference.to_numpy(), match_ids, competition_ids, (71,))
        assert [row["mean_difference"], row["lower"], row["upper"]] == pytest.approx(
            list(expected), rel=1e-13
        )
    assert table["direction"].tolist() == ["lower is better", "higher is better"]

    completed = rng.random(n) > 0.3
    errors = {name: frame["xt_squared_error"].to_numpy() for name, frame in values.items()}
    paired = outcome_pairs(
        errors,
        completed,
        match_ids,
        competition_ids,
        pair,
        master_seed=MASTER_SEED,
        seed_keys=(71,),
        n_resamples=N_RESAMPLES,
        level=0.95,
    )
    masks = {"all": np.ones(n, dtype=bool), "completed": completed, "failed": ~completed}
    for _, row in paired.iterrows():
        rows = masks[row["subset"]]
        expected = direct_interval(
            (errors["CYL-4"] - errors["GMM4-5"])[rows],
            match_ids[rows],
            competition_ids[rows],
            (71,),
        )
        assert [row["delta_mse"], row["lower"], row["upper"]] == pytest.approx(
            list(expected), rel=1e-13
        )
        assert row["mse"] == pytest.approx(errors["CYL-4"][rows].mean(), rel=1e-14)


def test_shares_of_the_squared_error_add_up_to_one():
    rng = np.random.default_rng(7)
    n = 500
    errors = {"a": rng.random(n) ** 3, "b": rng.random(n)}
    completed = rng.random(n) > 0.25
    levels = outcome_levels(errors, completed, rng.integers(0, 20, n), {"a": 3, "b": None})
    for name, rows in levels.groupby("model"):
        by_subset = rows.set_index("subset")
        share = by_subset.loc[["completed", "failed"], "share_of_squared_error"].sum()
        assert share == pytest.approx(1.0, abs=1e-12)
        assert by_subset.loc["all", "share_of_squared_error"] == 1.0
        assert by_subset.loc["completed", "rmse"] == pytest.approx(
            np.sqrt(errors[name][completed].mean()), rel=1e-14
        )
        assert by_subset.loc["failed", "n_rows"] == (~completed).sum()


def test_value_added_error_equals_the_endpoint_error():
    rng = np.random.default_rng(8)
    xt = rng.uniform(0, 0.3, N_ZONES)
    n = 2000
    start, end = rng.integers(0, N_ZONES, n), rng.integers(0, N_ZONES, n)
    forecasts = {name: rng.uniform(0, 0.3, n) for name in ("a", "b", "c")}
    check = value_added_check(forecasts, xt[end], xt[start], 1e-12)
    assert check["ok"]
    assert check["max_abs_difference_error"] <= 1e-12
    assert check["max_abs_difference_squared_error"] <= 1e-12
    for name, forecast in forecasts.items():
        endpoint = (forecast - xt[end]) ** 2
        added = ((forecast - xt[start]) - (xt[end] - xt[start])) ** 2
        assert np.abs(endpoint - added).max() == pytest.approx(
            check["per_forecaster"][name]["squared_error"], abs=0.0
        )
    # A tolerance below the rounding of the two paths fails the check.
    assert not value_added_check(forecasts, xt[end], xt[start], -1.0)["ok"]


def test_power_columns_by_hand():
    rng = np.random.default_rng(9)
    n = 300
    realized = rng.uniform(0, 0.2, n)
    start_zones = rng.integers(0, 10, n)
    forecasts = {"m": rng.uniform(0, 0.2, n), "r": rng.uniform(0, 0.2, n)}
    errors = {name: (f - realized) ** 2 for name, f in forecasts.items()}
    match_ids = np.repeat(np.arange(10), 30)
    competition_ids = np.where(match_ids < 5, 2, 11)
    table = power_rows(
        forecasts,
        errors,
        realized,
        start_zones,
        match_ids,
        competition_ids,
        [Pair("B4", "m", 575, "r", None)],
        master_seed=MASTER_SEED,
        seed_keys=(71,),
        n_resamples=N_RESAMPLES,
        level=0.95,
    )
    row = table.iloc[0]
    reference = errors["r"].mean()
    assert row["delta_mse_percent"] == pytest.approx(
        100 * (errors["m"].mean() - reference) / reference
    )
    assert row["lower_percent"] == pytest.approx(100 * row["lower"] / reference)
    assert row["forecast_msd"] == pytest.approx(np.mean((forecasts["m"] - forecasts["r"]) ** 2))
    assert row["mse_constant_mean"] == pytest.approx(np.var(realized))
    zone_mean = pd.Series(realized).groupby(start_zones).transform("mean").to_numpy()
    assert start_zone_means(realized, start_zones) == pytest.approx(zone_mean)
    assert row["mse_start_zone_bound"] == pytest.approx(np.mean((realized - zone_mean) ** 2))
    # The in-sample start-zone means are never worse than the constant mean.
    assert row["mse_start_zone_bound"] <= row["mse_constant_mean"]


def test_compare_with_csv_finds_a_changed_number(tmp_path):
    frame = pd.DataFrame({"model": ["a", "b"], "x": [0.1, 1 / 3], "k": [1, pd.NA]})
    file = tmp_path / "t.csv"
    frame.to_csv(file, index=False)
    same = compare_with_csv(frame, file)
    assert same["identical_text"] and same["max_abs_difference"] == 0.0
    changed = frame.assign(x=[0.1, 1 / 3 + 1e-16])
    result = compare_with_csv(changed, file)
    assert not result["identical_text"] and result["max_abs_difference"] > 0.0


# ----- the toy project -----------------------------------------------------------------


def _configs(root):
    folder = root / "configs"
    folder.mkdir()
    for name in ("budgets.yaml", "main_experiment.yaml", "numerics.yaml", "destination.yaml"):
        shutil.copy(ROOT / "configs" / name, folder / name)
    experiment = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text())
    experiment["bootstrap"]["n_resamples"] = N_RESAMPLES
    (folder / "experiment.yaml").write_text(yaml.safe_dump(experiment, sort_keys=False))
    shutil.copy(ROOT / "configs" / "posthoc.yaml", folder / "posthoc.yaml")
    return folder / "posthoc.yaml"


def _surface(rng):
    whole = np.zeros(N_ZONES, dtype=np.int64)
    return XTSurface(
        values=rng.uniform(0.0, 0.3, N_ZONES),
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


def _forecasts(rng, n):
    """Zone forecasts with a few exact zeros, as a fitted model can give."""
    p = rng.gamma(0.3, size=(n, N_ZONES))
    p[rng.random(p.shape) < 0.01] = 0.0
    return p / p.sum(axis=1, keepdims=True)


def make_project(root):
    """Phase 5 scores of the 24 models, 6A outputs of 27 forecasters, published tables."""
    rng = np.random.default_rng(21)
    tables = write_results(root, SPLITS)
    config = _configs(root)
    (root / ".gitignore").write_text("data/\n")
    _git(root, "init", "-q")
    _git(root, "add", ".gitignore", "configs", "results/models")
    _git(root, "commit", "-q", "-m", "first")

    # Pass table with the outcome of each pass.
    ids = pd.concat(
        [next(iter(tables[split].values()))[["event_id"]].assign(split=split) for split in SPLITS],
        ignore_index=True,
    )
    ids["completed"] = rng.random(len(ids)) > 0.25
    (root / "data" / "processed").mkdir(parents=True)
    ids.to_parquet(root / "data" / "processed" / "passes.parquet", index=False)

    surface = _surface(rng)
    (root / "results" / "xt").mkdir(parents=True)
    (root / "results" / "xt" / "xt_surface.json").write_text(surface.to_json())
    job = PosthocJob(PosthocControls.from_yaml(config), root, root, config)
    final_job = PosthocJob(PosthocControls.from_yaml(config), root, root, config, final=True)
    for split in ("val", "test"):
        dest = (final_job if split == "test" else job).destination
        first = next(iter(tables[split].values()))
        sample = first[["event_id", "match_id", "competition_id"]].copy()
        sample["start_zone"] = rng.integers(0, N_ZONES, len(sample))
        sample["end_zone"] = rng.integers(0, N_ZONES, len(sample))
        dest.sample_file(split).parent.mkdir(parents=True, exist_ok=True)
        sample.to_parquet(dest.sample_file(split), index=False)
        destination.write_json(
            dest.sample_record_file(split),
            {"event_ids_sha256": destination.ids_sha256(sample["event_id"])},
        )
        floored = {}
        for name in [*destination.BASELINES, *(spec.name for spec in dest.models())]:
            p = _forecasts(rng, len(sample))
            extra = {} if name in destination.BASELINES else {"mean_leak_given_start": 0.1}
            destination._score(dest, name, split, sample, p, surface.values, extra, {})
            floored[name] = floor_probabilities(p)
        dtables.stage_tables(dest, split)
        figure = ["transition", "IND-24", "CYL-16"]
        numbers = xt_numbers(
            {name: floored[name] for name in figure},
            sample["start_zone"].to_numpy(),
            sample["end_zone"].to_numpy(),
            surface.values,
        )
        figure_dir = dest.path("figures") / split
        figure_dir.mkdir(parents=True, exist_ok=True)
        numbers.to_csv(figure_dir / "xt_by_start_zone.csv", index=False)

    # The published Phase 5 tables, made by the Phase 5 code.
    controls = MainControls.from_mappings(
        load_config(root / "configs" / "main_experiment.yaml"),
        load_config(root / "configs" / "budgets.yaml"),
    )
    paths = MainPaths.under(root, load_config(root / "configs" / "main_experiment.yaml"))
    for split in ("val", "test"):
        result = build(
            controls,
            paths,
            split,
            COMPETITIONS,
            master_seed=MASTER_SEED,
            n_resamples=N_RESAMPLES,
            level=0.95,
        )
        paths.tables_out(split).mkdir(parents=True, exist_ok=True)
        result.paired.to_csv(paths.tables_out(split) / "paired_differences.csv", index=False)
    assert _git(root, "status", "--porcelain", "--untracked-files=no") == ""
    return {"root": root, "config": config, "job": job}


def run(project, stage, *extra, code_repo=True):
    root = project["root"]
    arguments = [stage, "--config", str(project["config"]), "--root", str(root)]
    arguments += ["--repo", str(root), "--jobs", "1", *extra]
    return script.main(arguments, code_repo=root if code_repo else None)


@pytest.fixture(scope="module")
def template(tmp_path_factory):
    return make_project(tmp_path_factory.mktemp("posthoc"))


@pytest.fixture(scope="module")
def validated(template, tmp_path_factory):
    """A copy of the toy project on which the stage ``val`` ran one time."""
    root = tmp_path_factory.mktemp("validated") / "project"
    shutil.copytree(template["root"], root)
    project = {**template, "root": root, "config": root / "configs" / "posthoc.yaml"}
    tables = root / "results" / "tables" / "destination" / "val"
    project["before"] = {f.name: f.read_bytes() for f in sorted(tables.glob("*.csv"))}
    project["code"] = run(project, "val")
    return project


@pytest.fixture
def project(template, tmp_path):
    """A private copy of the toy project, for a test that runs ``final`` or changes it."""
    root = tmp_path / "project"
    shutil.copytree(template["root"], root)
    return {**template, "root": root, "config": root / "configs" / "posthoc.yaml"}


def _log_rows(root):
    log = root / LOG
    if not log.exists():
        return []
    with log.open(newline="") as f:
        return list(csv.DictReader(f))


def _sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ----- the stage val -------------------------------------------------------------------


def test_val_stage_writes_the_tables_and_reads_no_locked_file(validated):
    root = validated["root"]
    assert validated["code"] == 0
    assert _log_rows(root) == []
    posthoc = root / "results" / "tables" / "posthoc" / "val"
    for stem in ("phase5_cyl_minus_gmm4", "destination_cyl_minus_gmm4"):
        assert (posthoc / f"{stem}.csv").exists()
        assert (posthoc / f"{stem}.tex").read_text().startswith("% Post hoc, not part of H1")
    phase5 = pd.read_csv(posthoc / "phase5_cyl_minus_gmm4.csv")
    assert set(EARLIER_COLUMNS) | {"split", "seed_keys", "n_resamples"} <= set(phase5.columns)
    assert (phase5["label"] == LABEL).all() and (phase5["seed_keys"] == "[51]").all()
    assert phase5["model"].tolist() == [
        m for m in ("CYL-4", "CYL-8", "CYL-16", "CYL-32") for _ in "FJ"
    ]
    assert phase5["reference"].drop_duplicates().tolist() == [
        "GMM4-5",
        "GMM4-10",
        "GMM4-19",
        "GMM4-38",
    ]
    assert (phase5["n_resamples"] == N_RESAMPLES).all()
    six_a = pd.read_csv(posthoc / "destination_cyl_minus_gmm4.csv")
    assert six_a["metric"].tolist() == ["log_loss", "top1"] * 4
    assert (six_a["seed_keys"] == "[71]").all()


def test_phase5_rule_gives_the_published_validation_rows_again(validated):
    record = json.loads(
        (
            validated["root"] / "results" / "tables" / "posthoc" / "val" / "phase5_destination.json"
        ).read_text()
    )
    check = record["phase5"]["reproduction_of_phase5"]
    # 4 budgets x 2 metrics on the whole split and on each of the 4 core competitions.
    assert check["identical"] and check["n_rows_compared"] == 40
    assert check["max_abs_difference"] == 0.0


def test_a_rule_that_differs_from_phase5_is_refused(validated):
    job = PosthocJob(
        PosthocControls.from_yaml(validated["config"]),
        validated["root"],
        validated["root"],
        validated["config"],
    )
    main = job.main
    pairs = equal_budget_pairs(main, "CYL", "IND")
    names = [name for pair in pairs for name in (pair.model, pair.reference)]
    scores = {"val": job_scores(job, "val", names)}
    whole = whole_split(main, "val")
    assert reproduce_phase5(job, scores, "val", [whole])["identical"]
    # Other keys give other intervals: the check sees it.
    other = PassSet("val", None, "all", (52,))
    with pytest.raises(destination.StageError, match="does not give the published rows"):
        reproduce_phase5(job, scores, "val", [other])
    assert competition_sets(main, "val", {2: "Premier League"})[0].seed_keys == (51, 2)


def job_scores(job, split, names):
    from cylmix.tables import read_score_set

    files = {name: job.main_paths.scores_file(name, split) for name in names}
    return read_score_set(files, columns=list(job.controls.phase5_metrics))


def test_rerendered_numbers_equal_the_old_ones(validated):
    root = validated["root"]
    tables = root / "results" / "tables" / "destination" / "val"
    after = {
        f.name: f.read_bytes()
        for f in sorted(tables.glob("*.csv"))
        if f.name in validated["before"]
    }
    assert after == validated["before"]
    record = json.loads((tables / "relabel.json").read_text())
    assert record["max_abs_difference"] == 0.0
    assert all(check["identical_text"] for check in record["checks"].values())
    assert len(record["checks"]) == 5
    text = (tables / "metrics_all.tex").read_text()
    assert "endpoint value RMSE" in text and "xT RMSE" not in text
    assert "sq. endpoint value error" in (tables / "paired_vs_reference.tex").read_text()
    for suffix in (".pdf", ".png"):
        assert (
            root / "results" / "figures" / "destination" / "val" / f"xt_by_start_zone{suffix}"
        ).exists()


def test_a_changed_old_number_stops_the_rerender(project):
    root = project["root"]
    file = root / "results" / "tables" / "destination" / "val" / "metrics_all.csv"
    frame = pd.read_csv(file)
    frame.loc[3, "xt_rmse"] += 1e-9
    frame.to_csv(file, index=False)
    tex = root / "results" / "tables" / "destination" / "val" / "metrics_all.tex"
    before = tex.read_bytes()
    assert run(project, "val") == 1
    assert tex.read_bytes() == before
    assert not (
        root / "results" / "tables" / "destination" / "val" / "endpoint_value.json"
    ).exists()


def test_endpoint_tables_and_checks(validated):
    tables = validated["root"] / "results" / "tables" / "destination" / "val"
    by_outcome = pd.read_csv(tables / "endpoint_value_by_outcome.csv", keep_default_na=False)
    levels = by_outcome[by_outcome["part"] == "forecaster"]
    assert levels["model"].nunique() == 27
    for _, rows in levels.groupby("model"):
        shares = rows.set_index("subset")["share_of_squared_error"].astype(float)
        assert shares["completed"] + shares["failed"] == pytest.approx(1.0, abs=1e-12)
    paired = by_outcome[by_outcome["part"] == "paired difference"]
    pairs = paired[["model", "reference"]].drop_duplicates().apply(tuple, axis=1).tolist()
    assert pairs == [
        ("CYL-4", "IND-6"),
        ("CYL-8", "IND-12"),
        ("CYL-16", "IND-24"),
        ("CYL-32", "IND-48"),
        ("CYL-32", "transition"),
    ]
    power = pd.read_csv(tables / "endpoint_value_power.csv")
    assert len(power) == 5 and (power["label"] == LABEL).all()
    assert (power["mse_start_zone_bound"] <= power["mse_constant_mean"]).all()
    record = json.loads((tables / "endpoint_value.json").read_text())
    assert record["value_added"]["ok"]
    assert record["value_added"]["max_abs_difference_error"] <= 1e-12
    assert record["value_added"]["max_abs_difference_squared_error"] <= 1e-12
    assert record["saved_squared_error"]["max_abs_difference"] == 0.0
    # The ΔMSE on all passes is the published 6A row of the squared error.
    assert record["consistency_with_published_6a"]["max_abs_difference"] == 0.0
    assert record["n_completed"] + record["n_failed"] == record["n"]


# ----- the lock of the stage final -----------------------------------------------------


def test_final_logs_each_access_and_refuses_a_second_run(project):
    root = project["root"]
    commit = _git(root, "rev-parse", "HEAD")
    assert run(project, "final") == 0
    rows = _log_rows(root)
    phase5 = [
        r for r in rows if r["output"] == "results/tables/posthoc/test/phase5_cyl_minus_gmm4.csv"
    ]
    six_a = [
        r for r in rows if r["output"] == "results/tables/destination/test/endpoint_value.json"
    ]
    # Phase 5: CYL, GMM4 and IND at four budgets on the test split and the external split.
    assert len(phase5) == 24 and len(rows) == len(phase5) + len(six_a)
    assert sorted({r["split"] for r in phase5}) == ["external", "test"]
    assert all(r["model_file"].startswith("results/models/") for r in phase5)
    # 6A: the sample, 27 values files and the pass table, all on the test split.
    assert len(six_a) == 1 + 27 + 1 and {r["split"] for r in six_a} == {"test"}
    assert all(r["git_commit"] == commit for r in rows)

    posthoc = root / "results" / "tables" / "posthoc" / "test"
    table = pd.read_csv(posthoc / "phase5_cyl_minus_gmm4.csv")
    assert table["passes"].drop_duplicates().tolist() == [
        "test",
        "external/competition 9",
        "external/competition 43",
    ]
    assert table.loc[table["split"] == "test", "seed_keys"].eq("[52]").all()
    assert table.loc[table["competition_id"] == 9, "seed_keys"].eq("[53, 9]").all()
    final = json.loads((posthoc / "phase5_destination_final.json").read_text())
    assert final["final"] is True and final["git_commit"] == commit
    # The state of the code is the one before the first output: a clean tree.
    for record_file in (
        posthoc / "phase5_destination.json",
        root / "results" / "tables" / "destination" / "test" / "endpoint_value.json",
        root / "results" / "tables" / "destination" / "test" / "relabel.json",
    ):
        state = json.loads(record_file.read_text())
        assert state["git_dirty"] is False and state["git_commit"] == commit
    record = json.loads((posthoc / "phase5_destination.json").read_text())
    # 4 budgets x 2 metrics on the test split, its 4 core competitions and 2 external ones.
    assert record["phase5"]["reproduction_of_phase5"]["n_rows_compared"] == 56

    before = _sha(root / LOG)
    assert run(project, "final") == 1
    assert _sha(root / LOG) == before
    # Also without the final record, the rows of the access log close the stage.
    (posthoc / "phase5_destination_final.json").unlink()
    assert run(project, "final") == 1
    assert _sha(root / LOG) == before


def test_final_refuses_a_dirty_tree(project):
    root = project["root"]
    with (root / "configs" / "posthoc.yaml").open("a") as f:
        f.write("# changed\n")
    assert run(project, "final") == 1
    assert _log_rows(root) == []
    assert not (root / "results" / "tables" / "posthoc" / "test").exists()


def test_final_refuses_an_untracked_code_file(project):
    root = project["root"]
    (root / "configs" / "other.yaml").write_text("a: 1\n")
    assert run(project, "final") == 1
    assert _log_rows(root) == []


def test_final_refuses_a_repository_that_is_not_the_one_of_the_code(project):
    assert run(project, "final", code_repo=False) == 1
    assert _log_rows(project["root"]) == []


def test_a_locked_split_is_never_read_without_the_lock(project):
    from cylmix.data import LockedSplitError
    from cylmix.posthoc import read_6a, read_phase5

    root, config = project["root"], project["config"]
    job = PosthocJob(PosthocControls.from_yaml(config), root, root, config)
    final = PosthocJob(PosthocControls.from_yaml(config), root, root, config, final=True)
    for split in ("test", "external"):
        with pytest.raises(LockedSplitError):
            read_phase5(job, split, ["CYL-4"], ["F_B"], locked=False, output=root / "x")
        with pytest.raises(destination.StageError, match="not allowed"):
            read_phase5(final, split, ["CYL-4"], ["F_B"], locked=False, output=root / "x")
    with pytest.raises(LockedSplitError):
        read_6a(job, "test", locked=False, output=root / "x")
    with pytest.raises(destination.StageError, match="not allowed"):
        read_6a(final, "test", locked=False, output=root / "x")
    assert _log_rows(root) == []


# ----- the real files of the validation split ------------------------------------------

REAL = ROOT / "data" / "scores" / "CYL-4__val.parquet"


@pytest.mark.skipif(not REAL.exists(), reason="the per-pass files of the project are not here")
def test_real_validation_interval_of_phase5_is_reproduced():
    config = ROOT / "configs" / "posthoc.yaml"
    job = PosthocJob(PosthocControls.from_yaml(config), ROOT, ROOT, config)
    main = job.main
    names = ["CYL-4", "IND-6", "CYL-32", "IND-48"]
    scores = {"val": job_scores(job, "val", names)}
    sets = [whole_split(main, "val"), *competition_sets(main, "val", job.competitions("core"))]
    pairs = [Pair("B1", "CYL-4", 71, "IND-6", 71), Pair("B4", "CYL-32", 575, "IND-48", 575)]
    published = pd.read_csv(ROOT / "results" / "tables" / "main" / "val" / "paired_differences.csv")
    for pass_set in sets:
        ours = phase5_rows(scores["val"], pairs, ["F_B"], pass_set, **job.bootstrap())
        for _, row in ours.iterrows():
            theirs = published[
                (published["passes"] == pass_set.label)
                & (published["comparison"] == "budget")
                & (published["model"] == row["model"])
                & (published["metric"] == "F_B")
            ].iloc[0]
            assert (row["mean_difference"], row["lower"], row["upper"]) == (
                theirs["mean_difference"],
                theirs["lower"],
                theirs["upper"],
            )


@pytest.mark.skipif(not REAL.exists(), reason="the per-pass files of the project are not here")
def test_real_validation_tables_are_given_again_by_the_saved_values():
    config = ROOT / "configs" / "posthoc.yaml"
    job = PosthocJob(PosthocControls.from_yaml(config), ROOT, ROOT, config)
    dest = job.destination
    specs = dest.models()
    values = dtables.load_values(dest, "val", [*destination.BASELINES, *(s.name for s in specs)])
    built = dtables.build_tables(dest, "val", values, specs)
    for stem in ("metrics_all", "paired_vs_reference"):
        check = compare_with_csv(built.tables[stem], dest.path("tables") / "val" / f"{stem}.csv")
        assert check["identical_text"] and check["max_abs_difference"] == 0.0
