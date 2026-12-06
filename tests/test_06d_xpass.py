"""Phase 6D of the completion forecast (SPEC 7.5): the start-only input, the sizes, the seed
spread, the post hoc table, the player tables and the test lock of ``scripts/06d_xpass.py``.

The stages run on the synthetic project of ``test_06b_xpass`` with two more columns of the
pass table (``position`` and ``match_date``) and class fits of seed replicates. The tests of
the start-only density on fitted class models and real start points run when the data of
the project are there (training and validation passes only).
"""

import csv
import dataclasses
import importlib.util
import json
import shutil
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy import stats
from sklearn.ensemble import HistGradientBoostingClassifier

import test_06b_xpass as base
from cylmix.decision import xpass, xpass_eval, xpass_metrics, xpass_tables
from cylmix.decision.destination import write_json
from cylmix.decision.xpass_data import fit_stream_keys
from cylmix.decision.xpass_references import (
    PASS_COLUMNS,
    RAW_INPUTS,
    Reference,
    boosting_tree_counts,
    load_reference,
    raw_inputs,
    reference_size,
)
from cylmix.provenance import file_sha256
from cylmix.stats import paired_bootstrap
from model_helpers import random_cyl, random_gmm4, random_hier, random_ind

ROOT = Path(__file__).resolve().parents[1]
INPUTS = ("full", "prepass", "start")
LOG = base.LOG
POSITIONS = (
    "Goalkeeper",
    "Left Center Back",
    "Right Wing Back",
    "Center Defensive Midfield",
    "Left Midfield",
    "Center Forward",
    "Right Wing",
)
# Seed replicates of the toy project: IND and CYL at both of its budgets.
SEED_MODELS = ("IND-3", "CYL-2", "IND-6", "CYL-4")
REAL_PASSES = ROOT / "data" / "processed" / "passes.parquet"
REAL_MODELS = ROOT / "results" / "models" / "xpass"
real_data = pytest.mark.skipif(
    not (REAL_PASSES.exists() and REAL_MODELS.exists()),
    reason="the pass table and the class fits of the project are not here",
)


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _load_script("06d_xpass")
script_6b = base.script


# ----- the synthetic project -------------------------------------------------------------


def _with_positions(frame):
    """The passes of ``test_06b_xpass`` with a position per pass and a date per match."""
    rng = np.random.default_rng(8)
    player = frame["player_id"].fillna(0).astype(int).to_numpy()
    main = np.array(POSITIONS, dtype=object)[player % len(POSITIONS)]
    other = np.array(POSITIONS, dtype=object)[rng.integers(0, len(POSITIONS), len(frame))]
    frame["position"] = np.where(rng.uniform(size=len(frame)) < 0.85, main, other)
    frame["match_date"] = [
        f"2016-{1 + (m % 9):02d}-{1 + (m * 7) % 27:02d}" for m in frame["match_id"]
    ]
    return frame


def _toy_config(path):
    config = yaml.safe_load(path.read_text())
    block = config["evaluation"]["phase6d"]
    block["seeds"]["budgets"] = ["B1", "B2"]
    block["posthoc"]["budgets"] = ["B1", "B2"]
    block["players"].update(budget="B2", min_passes=5, n_listed=3, rank_resamples=60)
    path.write_text(yaml.safe_dump(config, sort_keys=False))
    return path


def write_seed_fit(root, job, name, class_name, replicate, model, status="converged"):
    """A class fit of a seed replicate, as the fit queue leaves it."""
    folder = xpass_eval.seed_models_dir(job, replicate)
    folder.mkdir(parents=True, exist_ok=True)
    file = folder / f"{name}__{class_name}.json"
    file.write_text(model.to_json())
    manifest = json.loads((root / "results" / "xpass" / "class_data.json").read_text())
    report = {
        "model": f"{name}__{class_name}",
        "status": status,
        "flagged": False,
        "master_seed": job.master_seed,
        "stream_keys": list(fit_stream_keys("xpass-seed", class_name, replicate)),
        "data": {"sha256": manifest["classes"][class_name]["sha256"]},
        "model_sha256": file_sha256(file),
    }
    file.with_suffix(".fit.json").write_text(json.dumps(report))


def write_seeds(made, replicates=(1, 2), names=SEED_MODELS, stand_in=False):
    """Seed fits: copies of the main fits (``stand_in``) or other random models."""
    root, job = made["root"], made["job"]
    for replicate in replicates:
        for number, name in enumerate(names):
            family, K = name.split("-")
            for class_name in ("completed", "failed"):
                if stand_in:
                    main = root / "results" / "models" / "xpass" / f"{name}__{class_name}.json"
                    model = xpass.model_from_json(main.read_text())
                else:
                    seed = 9000 + 100 * replicate + 10 * number + (class_name == "failed")
                    model = base.RANDOM[family](np.random.default_rng(seed), int(K))
                write_seed_fit(root, job, name, class_name, replicate, model)


def make_project(root, seeds=True, stand_in=False):
    """The project of ``test_06b_xpass`` with positions, dates and seed fits.

    The seed fits are written before the first commit, so the tree is clean.
    """
    original_passes, original_configs, original_git = base._passes, base._configs, base._git
    made: dict = {}

    def passes(rng):
        return _with_positions(original_passes(rng))

    def configs(folder):
        return _toy_config(original_configs(folder))

    def git(repo, *arguments):
        # Before the first commit: the seed fits go into the commit with the other models.
        if arguments[:1] == ("commit",) and "job" not in made and seeds:
            controls = xpass_eval.EvalControls.from_yaml(repo / "configs" / "xpass.yaml")
            job = xpass_eval.Job(
                controls=controls,
                root=repo,
                repo=repo,
                config_file=repo / "configs" / "xpass.yaml",
                jobs=1,
            )
            made.update(root=repo, job=job)
            write_seeds(made, stand_in=stand_in)
            original_git(repo, "add", "results/models")
        return original_git(repo, *arguments)

    base._passes, base._configs, base._git = passes, configs, git
    try:
        project = base.make_workspace(root)
    finally:
        base._passes, base._configs, base._git = original_passes, original_configs, original_git
    config = project["config"]

    def run(stage, *extra):
        arguments = [stage, "--config", str(config), "--root", str(root), "--repo", str(root)]
        return script.main([*arguments, "--jobs", "1", *extra], code_repo=root)

    return {**project, "run": run, "run_6b": project["run"]}


def _copy(made, folder):
    """A fresh copy of a project, for a test that changes it."""
    root = folder / "copy"
    subprocess.run(["cp", "-R", str(made["root"]), str(root)], check=True)
    config = root / "configs" / "xpass.yaml"
    job = xpass_eval.Job(
        controls=made["job"].controls, root=root, repo=root, config_file=config, jobs=1
    )

    def run(stage, *extra):
        arguments = [stage, "--config", str(config), "--root", str(root), "--repo", str(root)]
        return script.main([*arguments, "--jobs", "1", *extra], code_repo=root)

    def run_6b(stage, *extra):
        arguments = [stage, "--config", str(config), "--root", str(root), "--repo", str(root)]
        return script_6b.main([*arguments, "--jobs", "1", *extra], code_repo=root)

    return {**made, "root": root, "run": run, "run_6b": run_6b, "config": config, "job": job}


@pytest.fixture(scope="module")
def project(tmp_path_factory):
    """A project on which the stages of Phase 6B and then ``06d val`` ran."""
    made = make_project(tmp_path_factory.mktemp("project"))
    for stage in ("references", "predict", "metrics", "nc2"):
        assert made["run_6b"](stage) == 0, stage
    made["old_tables"] = {
        file.name: pd.read_csv(file)
        for file in (made["root"] / "results" / "tables" / "xpass" / "val").glob("*.csv")
    }
    made["code"] = made["run"]("val")
    return made


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    """A project with the references of the three inputs, ready for the final stages."""
    made = make_project(tmp_path_factory.mktemp("fitted"))
    assert made["run_6b"]("references") == 0
    assert made["run"]("val") == 0
    return made


@pytest.fixture
def ready(fitted, tmp_path):
    return _copy(fitted, tmp_path)


def _log_rows(root):
    log = root / LOG
    if not log.exists():
        return []
    with log.open(newline="") as f:
        return list(csv.DictReader(f))


def _prediction(root, group, name, input):
    folder = root / "data" / "xpass" / "predictions" / group
    with np.load(folder / f"{name}__{input}.npz") as data:
        return {key: data[key] for key in data.files}


def _table(root, split, stem):
    return pd.read_csv(root / "results" / "tables" / "xpass" / split / f"{stem}.csv")


# ----- the start-only density (gate G6D.3) -------------------------------------------------


def _theta_integral(model, s, n_nodes):
    """integral of p(s, theta) d theta by the periodic rule on ``n_nodes`` nodes."""
    nodes = -np.pi + (np.arange(n_nodes) + 0.5) * 2.0 * np.pi / n_nodes
    total = np.zeros(s.shape[0])
    for theta in nodes:
        total += np.exp(model.log_prob_s_theta(s, np.full(s.shape[0], theta)))
    return total * 2.0 * np.pi / n_nodes


@pytest.mark.parametrize(
    ("family", "maker"),
    [("IND", random_ind), ("HIERF", random_hier), ("GMM4", random_gmm4)],
)
def test_closed_forms_agree_with_a_numerical_integral(family, maker):
    """p(s) of IND, HIERF and GMM4 against the integral of p(s, theta) over theta.

    p(s, theta) of IND and HIERF is the start Gaussian times the direction density, and
    of GMM4 the integral of p4(s, s + r u) r dr along the ray (no closed form in s): the
    numerical integral over theta takes a different path from the closed form.
    """
    rng = np.random.default_rng(31)
    model = maker(rng, 4)
    s = np.column_stack([rng.uniform(0, 105, 40), rng.uniform(0, 68, 40)])
    closed = np.exp(xpass.log_prob_start(model, s))
    numeric = _theta_integral(model, s, 4096)
    assert np.all(closed > 0)
    np.testing.assert_allclose(numeric, closed, rtol=1e-8, atol=0)


def test_cyl_start_density_changes_little_with_four_times_the_nodes():
    rng = np.random.default_rng(12)
    model = random_cyl(rng, 6)
    s = np.column_stack([rng.uniform(0, 105, 300), rng.uniform(0, 68, 300)])
    a = xpass.log_prob_start(model, s)
    b = xpass.log_prob_start(model, s, n_nodes=2880)
    np.testing.assert_allclose(np.exp(a - b), 1.0, rtol=0, atol=1e-8)
    assert xpass.START_THETA_NODES == 720


def _real_starts(n=400):
    passes = pd.read_parquet(REAL_PASSES, columns=["s_x", "s_y", "split"])
    rows = passes[passes["split"] == "val"].reset_index(drop=True)
    pick = np.random.default_rng(4).choice(len(rows), n, replace=False)
    # The edges and corners of the pitch too.
    edges = np.array([[0.0, 0.0], [105.0, 68.0], [0.0, 34.0], [52.5, 0.0], [104.9, 67.9]])
    return np.vstack([rows[["s_x", "s_y"]].to_numpy()[pick], edges])


@real_data
def test_cyl_rule_on_fitted_class_models_and_real_starts():
    """720 against 2,880 angle nodes, every CYL class fit, relative change below 1e-8."""
    s = _real_starts()
    files = sorted(REAL_MODELS.glob("CYL-*__*.json"))
    files = [file for file in files if not file.name.endswith(".fit.json")]
    assert len(files) == 8
    for file in files:
        model = xpass.model_from_json(file.read_text())
        a = xpass.log_prob_start(model, s)
        b = xpass.log_prob_start(model, s, n_nodes=2880)
        assert np.all(np.isfinite(a)), file.name
        np.testing.assert_allclose(np.exp(a - b), 1.0, rtol=0, atol=1e-8, err_msg=file.name)


@real_data
def test_closed_forms_on_fitted_class_models_and_real_starts():
    """IND, HIERF and GMM4 class fits: p(s) against the integral over theta, to 1e-8."""
    s = _real_starts(60)
    for name in ("IND-6", "HIERF-4", "GMM4-5"):
        for class_name in ("completed", "failed"):
            model = xpass.model_from_json((REAL_MODELS / f"{name}__{class_name}.json").read_text())
            closed = np.exp(xpass.log_prob_start(model, s))
            numeric = _theta_integral(model, s, 8192)
            np.testing.assert_allclose(numeric, closed, rtol=1e-8, atol=0, err_msg=name)


@real_data
def test_start_probabilities_of_fitted_class_models_are_inside_zero_and_one():
    s = _real_starts(2000)
    prior = 0.7785455886484968
    for name in ("IND-48", "CYL-32", "HIERF-32", "GMM4-19"):
        models = xpass.load_class_models(name, REAL_MODELS)
        forecast = xpass.completion_probability(
            models.completed, models.failed, prior, s, input="start"
        )
        raw = 1.0 / (1.0 + np.exp(-forecast.log_odds))
        assert np.all((raw > 0.0) & (raw < 1.0)), name
        assert forecast.n_clipped == 0 and forecast.n_nonfinite == 0


@pytest.mark.skipif(
    not (ROOT / "data" / "xpass" / "predictions" / "val" / "CYL-32__start.npz").exists(),
    reason="the start-only forecasts of the validation split are not here",
)
def test_saved_start_forecasts_of_the_validation_split_are_inside_zero_and_one():
    folder = ROOT / "data" / "xpass" / "predictions" / "val"
    files = sorted(folder.glob("*__start.npz"))
    assert len(files) >= 18
    for file in files:
        with np.load(file) as data:
            raw = data["unclipped"]
        assert np.all((raw > 0.0) & (raw < 1.0)), file.name
        assert json.loads(file.with_suffix(".json").read_text())["n_clipped"] == 0


def test_start_input_takes_no_direction_and_refuses_more_columns():
    rng = np.random.default_rng(3)
    completed, failed = random_cyl(rng, 3), random_cyl(rng, 3)
    s = np.column_stack([rng.uniform(0, 105, 20), rng.uniform(0, 68, 20)])
    theta = rng.uniform(-np.pi, np.pi, 20)
    d = xpass.log_odds(completed, failed, 0.7, s, input="start")
    np.testing.assert_array_equal(d, xpass.log_odds_start(completed, failed, 0.7, s))
    expected = (
        np.log(0.7 / 0.3) + xpass.log_prob_start(completed, s) - xpass.log_prob_start(failed, s)
    )
    np.testing.assert_allclose(d, expected, rtol=0, atol=1e-12)
    with pytest.raises(ValueError, match="no direction"):
        xpass.log_odds(completed, failed, 0.7, s, theta, input="start")
    with pytest.raises(ValueError, match="expected s"):
        xpass.log_odds_start(completed, failed, 0.7, np.column_stack([s, theta]))
    with pytest.raises(ValueError, match="needs theta"):
        xpass.log_odds(completed, failed, 0.7, s, input="prepass")
    assert PASS_COLUMNS["start"] == ("s_x", "s_y")
    assert RAW_INPUTS["start"] == ("s_x", "s_y")
    frame = pd.DataFrame({"s_x": s[:, 0], "s_y": s[:, 1]})
    with pytest.raises(ValueError, match="may not see"):
        raw_inputs(frame.assign(theta=theta), "start")
    assert list(raw_inputs(frame, "start").columns) == ["s_x", "s_y"]


def test_start_forecast_does_not_change_with_direction_length_or_end_point(tmp_path):
    made = make_project(tmp_path / "p", seeds=False)
    root = made["root"]
    assert made["run_6b"]("references") == 0
    job = made["job"]
    assert all(
        state in ("done", "skipped")
        for state in xpass_eval.stage_references(job, inputs=("start",)).values()
    )
    names = ("prior", "logistic", "boosting", *base.MIXTURES)
    forecasters = job.forecasters(names)
    xpass_eval.predict_group(job, "val", "val", forecasters, False, inputs=("start",))
    before = {name: _prediction(root, "val", name, "start")["unclipped"] for name in names}
    table = root / "data" / "processed" / "passes.parquet"
    frame = pd.read_parquet(table)
    val = (frame["split"] == "val").to_numpy()
    rng = np.random.default_rng(2)
    order = rng.permutation(val.sum())
    for column in ("theta", "ell", "r", "e_x", "e_y"):
        frame.loc[val, column] = frame.loc[val, column].to_numpy()[order]
    frame.to_parquet(table, index=False)
    manifest_file = root / "results" / "xpass" / "class_data.json"
    manifest = json.loads(manifest_file.read_text())
    manifest["passes"]["sha256"] = file_sha256(table)
    manifest_file.write_text(json.dumps(manifest))
    for file in (root / "data" / "xpass" / "predictions" / "val").glob("*__start.npz"):
        file.unlink()
    xpass_eval.predict_group(job, "val", "val", forecasters, False, inputs=("start",))
    for name in names:
        after = _prediction(root, "val", name, "start")["unclipped"]
        assert np.array_equal(after, before[name]), name
        assert np.all((after > 0.0) & (after < 1.0)), name


def test_start_path_reads_only_the_start(tmp_path, monkeypatch):
    made = make_project(tmp_path / "p", seeds=False)
    reads = []
    real = xpass_eval.read_split

    def spy(job, split, columns, output, locked):
        reads.append((split, tuple(columns)))
        return real(job, split, columns, output, locked)

    monkeypatch.setattr(xpass_eval, "read_split", spy)
    job = made["job"]
    xpass_eval.stage_references(job, inputs=("start",))
    xpass_eval.predict_group(job, "val", "val", job.forecasters(), False, inputs=("start",))
    # The pass list reads the id columns only; every other read is one of the start.
    model_columns = [set(c) - set(xpass_eval.ID_COLUMNS) for _, c in reads]
    assert model_columns.count(set()) == 1
    assert all(columns == {"s_x", "s_y"} for columns in model_columns if columns)
    assert {split for split, _ in reads} == {"train", "val"}


# ----- sizes -----------------------------------------------------------------------------


def test_boosting_size_by_a_second_count():
    rng = np.random.default_rng(1)
    x = rng.normal(size=(600, 2))
    y = (x[:, 0] + 0.5 * rng.normal(size=600) > 0).astype(int)
    estimator = HistGradientBoostingClassifier(max_iter=25, max_leaf_nodes=7, random_state=0)
    estimator.fit(x, y)
    counts = boosting_tree_counts(estimator)
    trees = [tree for iteration in estimator._predictors for tree in iteration]
    leaves = sum(tree.get_n_leaf_nodes() for tree in trees)
    assert counts["trees"] == estimator.n_iter_ == len(trees)
    assert counts["leaves"] == leaves
    # A binary tree has one split fewer than leaves.
    assert counts["split_nodes"] == leaves - len(trees)
    assert counts["baseline_values"] == 1
    size = reference_size(Reference("boosting", "start", ("a", "b"), estimator, None))
    assert size["size"] == 2 * (leaves - len(trees)) + leaves + 1


def test_sizes_in_the_metric_tables(project):
    root, job = project["root"], project["job"]
    for input in INPUTS:
        table = _table(root, "val", f"metrics_{input}")
        sizes = dict(zip(table["forecaster"], table["size"], strict=True))
        assert sizes["prior"] == 1
        for m in job.mixtures():
            assert sizes[m.name] == 2 * m.q + 1
        record = json.loads(
            (root / "data" / "xpass" / "references" / f"logistic__{input}.json").read_text()
        )
        logistic = load_reference(
            root / "data" / "xpass" / "references" / f"logistic__{input}.joblib",
            record["estimator_sha256"],
        )
        assert sizes["logistic"] == logistic.estimator.coef_.size + 1
        assert sizes["logistic"] == {"full": 16, "prepass": 11, "start": 4}[input]
        boosting_file = root / "data" / "xpass" / "references" / f"boosting__{input}.joblib"
        estimator = load_reference(
            boosting_file,
            json.loads(boosting_file.with_suffix(".json").read_text())["estimator_sha256"],
        ).estimator
        trees = [tree for iteration in estimator._predictors for tree in iteration]
        leaves = sum(tree.get_n_leaf_nodes() for tree in trees)
        assert sizes["boosting"] == 3 * leaves - 2 * len(trees) + 1
    paired = _table(root, "val", "paired_vs_references")
    full = _table(root, "val", "metrics_full").set_index("forecaster")["size"]
    row = paired[(paired["input"] == "full") & (paired["model"] == "CYL-4")].iloc[0]
    assert row["model_size"] == full["CYL-4"] and row["reference_size"] == full[row["reference"]]


# ----- the stage val ---------------------------------------------------------------------


def test_val_stage_ends_well_and_keeps_every_earlier_number(project):
    assert project["code"] == 0
    root = project["root"]
    for name, old in project["old_tables"].items():
        new = pd.read_csv(root / "results" / "tables" / "xpass" / "val" / name)
        if name.startswith("metrics_"):
            key = ["input", "forecaster"]
        elif name.startswith("paired_"):
            key = ["comparison", "input", "budget", "model", "reference", "metric"]
        else:
            continue
        merged = old.merge(new, on=key, how="left", suffixes=("_old", "_new"), indicator=True)
        assert (merged["_merge"] == "both").all(), name
        for column in old.columns:
            if column in key:
                continue
            a, b = merged[f"{column}_old"], merged[f"{column}_new"]
            if pd.api.types.is_numeric_dtype(a):
                assert np.array_equal(a.to_numpy(float), b.to_numpy(float), equal_nan=True), column
            else:
                assert (a.fillna("") == b.fillna("")).all(), column
    metadata = json.loads(
        (root / "results" / "tables" / "xpass" / "val" / "metadata.json").read_text()
    )
    assert metadata["inputs"] == list(INPUTS)
    checks = metadata["unchanged_check"]
    assert checks["metrics_start"]["ok"] is None
    for stem in ("metrics_full", "metrics_prepass", "paired_within_budget", "paired_vs_references"):
        assert checks[stem]["ok"] is True and checks[stem]["largest_absolute_difference"] == 0
    start = _table(root, "val", "metrics_start")
    assert len(start) == 3 + len(base.MIXTURES)
    paired = _table(root, "val", "paired_within_budget")
    assert set(paired["input"]) == set(INPUTS)


def test_val_stage_refuses_a_changed_earlier_number(tmp_path, project):
    made = _copy(project, tmp_path)
    file = made["root"] / "results" / "tables" / "xpass" / "val" / "metrics_full.csv"
    table = pd.read_csv(file)
    table.loc[table["forecaster"] == "CYL-4", "log_loss"] += 1e-12
    table.to_csv(file, index=False)
    assert made["run"]("val") == 1
    assert pd.read_csv(file).equals(table)


def test_a_second_val_run_skips_the_forecasts(project, caplog):
    import logging

    caplog.set_level(logging.INFO)
    assert project["run"]("val") == 0
    assert "fitted again" not in caplog.text


def test_inputs_table(project):
    table = pd.read_csv(project["root"] / "results" / "tables" / "xpass" / "inputs.csv")
    rows = table.set_index("input")
    assert list(table["input"]) == ["start", "prepass", "full"]
    assert rows.loc["start", "known_before_the_pass"] == "yes"
    assert rows.loc["start", "derived_from_recorded_end_point"] == "no"
    for input in ("prepass", "full"):
        assert rows.loc[input, "known_before_the_pass"] == "no"
        assert rows.loc[input, "derived_from_recorded_end_point"].startswith("yes")
    assert rows.loc["prepass", "input_label"] == "start + direction"
    tex = (project["root"] / "results" / "tables" / "xpass" / "inputs.tex").read_text()
    assert "r >= 1 m" in tex and "post hoc, not part of H1" in tex


def test_posthoc_table_by_a_second_path(project):
    root, job = project["root"], project["job"]
    table = pd.read_csv(
        root / "results" / "tables" / "posthoc" / "val" / "xpass_cyl_minus_gmm4.csv"
    )
    assert set(table["label"]) == {"post hoc, not part of H1"}
    assert len(table) == 2 * 3
    ids = pd.read_parquet(root / "data" / "xpass" / "predictions" / "val" / "passes.parquet")
    y = ids["completed"].to_numpy()
    for _, row in table.iterrows():
        a, b = (
            xpass_metrics.log_loss_values(
                _prediction(root, "val", name, row["input"])["probability"], y
            )
            for name in (row["model"], row["reference"])
        )
        interval = paired_bootstrap(
            a,
            b,
            ids["match_id"].to_numpy(),
            ids["competition_id"].to_numpy(),
            master_seed=job.master_seed,
            seed_keys=(81,),
            n_resamples=200,
            level=0.95,
        )
        assert row["difference"] == pytest.approx(interval.mean_difference, abs=1e-15)
        assert (row["lower"], row["upper"]) == (interval.lower, interval.upper)
        assert row["difference"] == pytest.approx(row["model_value"] - row["reference_value"])


def test_figures_of_size_and_reliability(project):
    folder = project["root"] / "results" / "figures" / "xpass" / "val"
    for stem in ("logloss_by_size", "reliability"):
        for suffix in (".pdf", ".png", ".csv"):
            assert (folder / f"{stem}{suffix}").stat().st_size > 0
    numbers = pd.read_csv(folder / "logloss_by_size.csv")
    assert set(numbers["input"]) == set(INPUTS)
    assert not numbers["size"].isna().any()


def test_nc2_table_has_the_size(project):
    table = pd.read_csv(project["root"] / "results" / "tables" / "xpass" / "nc2.csv")
    # IND-2: q = 1 + 2 x 11 = 23, size 2 q + 1 = 47.
    assert set(table["size"]) == {47}
    assert (
        "start + direction"
        in (project["root"] / "results" / "tables" / "xpass" / "nc2.tex").read_text()
    )


# ----- seed spread -----------------------------------------------------------------------


def test_seed_spread_by_hand(project):
    root = project["root"]
    table = _table(root, "val", "seed_spread")
    assert len(table) == 2 * 3
    ids = pd.read_parquet(root / "data" / "xpass" / "predictions" / "val" / "passes.parquet")
    y = ids["completed"].to_numpy()
    within = _table(root, "val", "paired_within_budget")
    for _, row in table.iterrows():
        losses = {}
        for name in (row["model"], row["reference"]):
            family = name.split("-")[0]
            for r in (0, 1, 2):
                group = "val" if r == 0 else f"val/seeds/r{r}"
                p = _prediction(root, group, name, row["input"])["probability"]
                losses[(family, r)] = xpass_metrics.log_loss(p, y)
                assert row[f"log_loss_{family}_r{r}"] == losses[(family, r)]
        gaps = [losses[("CYL", a)] - losses[("IND", b)] for a in (0, 1, 2) for b in (0, 1, 2)]
        assert row["gap_min"] == min(gaps) and row["gap_max"] == max(gaps)
        assert row["stable_across_seeds"] == (all(g < 0 for g in gaps) or all(g > 0 for g in gaps))
        main = within[
            (within["input"] == row["input"])
            & (within["model"] == row["model"])
            & (within["metric"] == "log_loss")
        ].iloc[0]
        assert (row["main_gap"], row["main_lower"], row["main_upper"]) == pytest.approx(
            (main["difference"], main["lower"], main["upper"]), abs=1e-15
        )


def test_seed_spread_of_stand_ins_has_no_spread(tmp_path):
    """Seed fits that are copies of the main fits: every gap is the main gap."""
    made = make_project(tmp_path / "p", stand_in=True)
    assert made["run_6b"]("references") == 0
    assert made["run"]("val") == 0
    table = _table(made["root"], "val", "seed_spread")
    assert len(table) == 6
    gaps = table[[c for c in table.columns if c.startswith("gap_CYL_")]].to_numpy()
    # The main gap is the bootstrap statistic (mean of the per-pass differences).
    np.testing.assert_allclose(
        gaps, np.repeat(table[["main_gap"]].to_numpy(), 9, axis=1), rtol=0, atol=1e-13
    )
    assert (table["log_loss_CYL_r1"] == table["log_loss_CYL_r0"]).all()
    assert (table["gap_range"] == 0).all()
    assert (table["stable_across_seeds"] == (table["main_gap"] != 0)).all()


def test_a_missing_replicate_is_reported_on_val(tmp_path, project):
    made = _copy(project, tmp_path)
    folder = made["root"] / "results" / "models" / "xpass" / "seeds" / "r2"
    (folder / "CYL-4__failed.json").unlink()
    shutil.rmtree(made["root"] / "data" / "xpass" / "predictions" / "val" / "seeds" / "r2")
    assert made["run"]("val") == 0
    table = _table(made["root"], "val", "seed_spread")
    assert set(table["budget"]) == {"B1"}
    record = json.loads(
        (made["root"] / "results" / "tables" / "xpass" / "val" / "seed_spread.json").read_text()
    )
    assert list(record["missing"]) == ["B2"]


# ----- players ---------------------------------------------------------------------------


def test_position_groups_by_hand():
    position = pd.Series(
        [
            "Goalkeeper",
            "Left Wing Back",
            "Center Back",
            "Right Defensive Midfield",
            "Center Attacking Midfield",
            "Left Wing",
            "Center Forward",
            None,
        ]
    )
    groups = xpass_metrics.position_groups(position)
    assert list(groups) == ["GK", "DEF", "DEF", "MID", "MID", "FWD", "FWD", ""]
    player = np.array([1, 1, 2, 2, 3, 3, 3, 4])
    by_player = xpass_metrics.player_groups(player, groups)
    # Player 1: one GK and one DEF pass, a tie that the order GK, DEF, MID, FWD breaks.
    assert by_player.to_dict() == {1: "GK", 2: "DEF", 3: "FWD"}


def test_split_halves_by_hand():
    player = np.array([7, 7, 7, 7, 7, 9, 9])
    match = np.array([30, 10, 20, 10, 40, 10, 20])
    date = np.array(["2016-03", "2016-01", "2016-02", "2016-01", "2016-04", "2016-05", "2016-01"])
    half = xpass_metrics.split_halves(player, match, date)
    # Player 7: matches by date 10, 20, 30, 40 -> halves 0, 1, 0, 1. Player 9: 20, 10.
    assert list(half) == [0, 0, 1, 0, 1, 1, 0]
    assert xpass_metrics.spearman_brown(0.5) == pytest.approx(2 / 3)


def test_ranks_put_a_player_without_passes_last():
    scores = np.array([[1.0, 3.0, np.nan, 2.0], [0.5, 0.2, 0.9, 0.1]])
    ranks = xpass_metrics.descending_ranks(scores)
    assert ranks.tolist() == [[3, 1, 4, 2], [2, 3, 1, 4]]


def test_player_tables(project):
    root, job = project["root"], project["job"]
    record = json.loads(
        (root / "results" / "tables" / "xpass" / "val" / "players_top10.json").read_text()
    )
    frame = base._rows(project["frame"], "val")
    assert record["n_unmapped"] == 0
    assert record["pass_group_counts_sum"] == len(frame) == record["n_passes"]
    expected = pd.Series(xpass_metrics.position_groups(frame["position"])).value_counts()
    for group, count in expected.items():
        assert record["pass_group_counts"][group] == count
    prior = xpass_eval.training_prior(job)
    assert record["shift"] == pytest.approx(frame["completed"].mean() - prior, abs=1e-15)

    # Calibration of all passes: the statistic and the draws of paired_bootstrap.
    calibration = _table(root, "val", "players_calibration")
    ids = pd.read_parquet(root / "data" / "xpass" / "predictions" / "val" / "passes.parquet")
    y = ids["completed"].to_numpy(float)
    for name in ("CYL-4", "IND-6", "boosting"):
        p = _prediction(root, "val", name, "full")["probability"]
        interval = paired_bootstrap(
            100 * y,
            100 * p,
            ids["match_id"].to_numpy(),
            ids["competition_id"].to_numpy(),
            master_seed=job.master_seed,
            seed_keys=(81,),
            n_resamples=200,
            level=0.95,
        )
        row = calibration[(calibration["forecaster"] == name) & (calibration["grouping"] == "all")]
        row = row.iloc[0]
        assert row["gap_per_100"] == pytest.approx(interval.mean_difference, abs=1e-10)
        assert row["lower"] == pytest.approx(interval.lower, abs=1e-10)
        assert row["upper"] == pytest.approx(interval.upper, abs=1e-10)
        for grouping in ("position group", "competition"):
            assert calibration.loc[
                (calibration["forecaster"] == name) & (calibration["grouping"] == grouping), "n"
            ].sum() == len(ids)

    # Scores, position adjustment and the two lists by a second path.
    p = _prediction(root, "val", "CYL-4", "full")["probability"]
    frame = ids.assign(
        residual=100 * (y - p), group=xpass_metrics.position_groups(frame["position"])
    )
    counts = frame.groupby("player_id").size()
    eligible = counts[counts >= 5].index
    scores = frame[frame["player_id"].isin(eligible)].groupby("player_id")["residual"].mean()
    group_mean = frame.groupby("group")["residual"].mean()
    top = _table(root, "val", "players_top10")
    listed = top[top["list"] == "score"]
    expected_top = scores.sort_values(ascending=False, kind="stable").index[:3].tolist()
    assert listed["player_id"].tolist() == expected_top
    for _, row in top.iterrows():
        assert row["score_per_100"] == pytest.approx(scores[row["player_id"]], abs=1e-10)
        assert row["adjusted_per_100"] == pytest.approx(
            scores[row["player_id"]] - group_mean[row["group"]], abs=1e-10
        )
        if row["list"] == "score":
            assert 1 <= row["rank_lower"] <= row["rank_upper"] <= len(eligible)
    overlap = set(listed["player_id"]) & set(top.loc[top["list"] != "score", "player_id"])
    assert record["overlap"]["n"] == len(overlap)

    # Split-half of the score model by a second path.
    reliability = _table(root, "val", "players_reliability")
    halves = pd.read_csv(root / "results" / "tables" / "xpass" / "val" / "players_split_half.csv")
    mine = halves[halves["forecaster"] == "CYL-4"]
    row = reliability[(reliability["forecaster"] == "CYL-4")].iloc[0]
    assert row["pearson"] == pytest.approx(stats.pearsonr(mine["half_0"], mine["half_1"])[0])
    assert row["spearman_brown_pearson"] == pytest.approx(2 * row["pearson"] / (1 + row["pearson"]))
    agreement = reliability[reliability["check"] == "agreement of the player scores"].iloc[0]
    boosting = 100 * (y - _prediction(root, "val", "boosting", "full")["probability"])
    other = ids.assign(residual=boosting)
    other_scores = other[other["player_id"].isin(eligible)].groupby("player_id")["residual"].mean()
    assert agreement["spearman"] == pytest.approx(
        stats.spearmanr(scores.sort_index(), other_scores.sort_index())[0]
    )
    text = (root / "results" / "tables" / "xpass" / "val" / "players_top10.tex").read_text()
    assert "completion above model expectation" in text
    assert "skill" not in text


# ----- the test lock ---------------------------------------------------------------------


def test_final_needs_the_final_of_phase_6b_and_a_clean_tree(ready):
    root, run = ready["root"], ready["run"]
    # Before the final scoring of Phase 6B.
    assert run("final") == 1
    assert _log_rows(root) == []
    assert ready["run_6b"]("final") == 0
    rows = _log_rows(root)
    # A change of a tracked file, then a code file that git does not track.
    with (root / "configs" / "budgets.yaml").open("a") as f:
        f.write("# a change\n")
    assert run("final") == 1
    base._git(root, "checkout", "configs/budgets.yaml")
    (root / "configs" / "new.yaml").write_text("a: 1\n")
    assert run("final") == 1
    assert _log_rows(root) == rows
    assert not (root / "data" / "xpass" / "predictions" / "test" / "logistic__start.npz").exists()
    (root / "configs" / "new.yaml").unlink()
    assert run("final") == 0


def test_final_with_a_missing_replicate_is_refused_before_the_split_is_read(ready):
    root = ready["root"]
    assert ready["run_6b"]("final") == 0
    rows = _log_rows(root)
    (root / "results" / "models" / "xpass" / "seeds" / "r1" / "IND-3__completed.json").unlink()
    base._git(root, "commit", "-q", "-am", "without one seed fit")
    assert ready["run"]("final") == 1
    assert _log_rows(root) == rows
    assert not (root / "data" / "xpass" / "predictions" / "test" / "seeds").exists()


def test_final_scores_the_test_split_one_time(ready):
    root, run = ready["root"], ready["run"]
    assert ready["run_6b"]("final") == 0
    # The record of the players as Phase 6B wrote it before the words of SPEC 7.5.
    face_file = root / "results" / "tables" / "xpass" / "test" / "face_validity.json"
    face_old = json.loads(face_file.read_text())
    face_old["caption"] = OLD_FACE_CAPTION
    write_json(face_file, face_old)
    before = _log_rows(root)
    commit = base._git(root, "rev-parse", "HEAD")
    assert run("final") == 0
    rows = _log_rows(root)[len(before) :]
    assert rows and all(row["split"] == "test" and row["git_commit"] == commit for row in rows)
    folder = "data/xpass/predictions/test"
    outputs = [row["output"] for row in rows]
    names = ("prior", "logistic", "boosting", *base.MIXTURES)
    # The read of the start columns, then one row per start-only forecast.
    assert outputs[: 1 + len(names)] == [folder, *(f"{folder}/{n}__start.npz" for n in names)]
    for r in (1, 2):
        for name in SEED_MODELS:
            for input in INPUTS:
                assert f"{folder}/seeds/r{r}/{name}__{input}.npz" in outputs
    assert any(o.startswith("results/tables/xpass/test (saved forecasts") for o in outputs)
    assert "results/tables/xpass/test/players_calibration" in outputs
    record = json.loads((root / "results" / "xpass" / "test" / "final_6d.json").read_text())
    assert record["git_commit"] == commit
    for stem in ("metrics_start", "seed_spread", "players_top10", "players_calibration"):
        assert (root / "results" / "tables" / "xpass" / "test" / f"{stem}.csv").exists()
    assert (root / "results" / "tables" / "posthoc" / "test" / "xpass_cyl_minus_gmm4.csv").exists()
    top = json.loads(
        (root / "results" / "tables" / "xpass" / "test" / "players_top10.json").read_text()
    )
    assert top["old_top_10_agrees"] is True and top["n_unmapped"] == 0
    face = (root / "results" / "tables" / "xpass" / "test" / "face_validity.tex").read_text()
    assert "completion above model expectation" in face and "above expected" not in face
    # The caption of the saved record has the new words; every other field is the same.
    face_new = json.loads(face_file.read_text())
    assert face_new["caption"] == xpass_tables.FACE_CAPTION
    assert {k: v for k, v in face_new.items() if k != "caption"} == {
        k: v for k, v in face_old.items() if k != "caption"
    }
    assert record["reworded"] == [
        {
            "file": "results/tables/xpass/test/face_validity.json",
            "field": "caption",
            "old": OLD_FACE_CAPTION,
            "new": xpass_tables.FACE_CAPTION,
        }
    ]
    assert record["states"]["results/tables/xpass/test/face_validity.json"] == "written"
    # The full and start + direction forecasts of Phase 6B were not computed again.
    assert not any(o.endswith("__full.npz") and "/seeds/" not in o for o in outputs)

    # A second run is refused and reads nothing.
    n_rows = len(_log_rows(root))
    assert run("final") == 1
    assert len(_log_rows(root)) == n_rows


OLD_FACE_CAPTION = (
    "Sanity look, not a result: completions above expected per 100 passes = 100 x "
    "mean(completed - P(complete)) over the passes of a player."
)


def _toy_job(folder: Path) -> xpass_eval.Job:
    config = ROOT / "configs" / "xpass.yaml"
    controls = xpass_eval.EvalControls.from_yaml(config)
    return xpass_eval.Job(controls=controls, root=folder, repo=folder, config_file=config)


def _changed_lines(old: str, new: str) -> list[tuple[str, str]]:
    old_lines, new_lines = old.splitlines(keepends=True), new.splitlines(keepends=True)
    assert len(old_lines) == len(new_lines)
    return [(a, b) for a, b in zip(old_lines, new_lines, strict=True) if a != b]


def test_new_words_change_only_captions_and_labels(tmp_path):
    record = {
        "caption": OLD_FACE_CAPTION,
        "labels": ["pre-pass", "full", "Pre-pass input"],
        "panels": [{"label": "xT forecast of a pass", "note": "xT forecast stays"}],
        "notes": "pre-pass stays: not a caption or a label",
        "values": [0.1, 1e-17, 3.0000000000000004, -0.0, 12345678901234567890],
        "input_label": "start + direction",
        "nested": {"x": {"caption": "fine"}},
    }
    file = tmp_path / "record.json"
    write_json(file, record)
    old_text = file.read_text()
    plan = xpass_tables.plan_rewording(file)
    assert plan is not None and file.read_text() == old_text  # a plan writes nothing
    assert {("/".join(map(str, path)), new) for path, _, new in plan.changes} == {
        ("caption", xpass_tables.FACE_CAPTION),
        ("labels/0", "start + direction"),
        ("labels/2", "Start + direction input"),
        ("panels/0/label", "predicted endpoint value of a pass"),
    }
    # Second check, on the text: only the lines of the four strings differ.
    changed = _changed_lines(old_text, plan.new_text)
    assert len(changed) == 4
    for old_line, new_line in changed:
        assert "above expected" in old_line or "re-pass" in old_line or "xT" in old_line
        assert "above expected" not in new_line and "re-pass" not in new_line
        assert "xT" not in new_line
    rows = xpass_tables.rewrite_records(_toy_job(tmp_path), [plan])
    assert file.read_text() == plan.new_text and len(rows) == 4
    assert {row["file"] for row in rows} == {"record.json"}
    new = json.loads(file.read_text())
    assert new["notes"] == record["notes"] and new["panels"][0]["note"] == "xT forecast stays"
    assert new["values"] == record["values"] and new["nested"] == record["nested"]
    # A record with the new words only has nothing to change.
    assert xpass_tables.plan_rewording(file) is None
    assert xpass_tables.reworded_records([tmp_path]) == []


def test_new_words_refuse_a_record_not_written_by_write_json(tmp_path):
    file = tmp_path / "record.json"
    file.write_text(json.dumps({"caption": OLD_FACE_CAPTION, "n": 1}) + "\n")
    with pytest.raises(xpass_eval.StageError, match="form of write_json"):
        xpass_tables.plan_rewording(file)
    plan_file = tmp_path / "other.json"
    write_json(plan_file, {"caption": OLD_FACE_CAPTION})
    plan = xpass_tables.plan_rewording(plan_file)
    plan_file.write_text(plan_file.read_text().replace("Sanity", "A sanity"))
    with pytest.raises(xpass_eval.StageError, match="changed after"):
        xpass_tables.rewrite_records(_toy_job(tmp_path), [plan])


SAVED_FACE = ROOT / "results" / "tables" / "xpass" / "test" / "face_validity.json"


@pytest.mark.skipif(not SAVED_FACE.exists(), reason="no saved record of the players")
def test_new_words_on_a_copy_of_the_saved_record_of_the_players(tmp_path):
    original = SAVED_FACE.read_bytes()
    copy = tmp_path / "face_validity.json"
    copy.write_bytes(original)
    plan = xpass_tables.plan_rewording(copy)
    if plan is None:  # the saved record has the new words already
        assert json.loads(original)["caption"] == xpass_tables.FACE_CAPTION
        return
    assert [("/".join(map(str, p)), new) for p, _, new in plan.changes] == [
        ("caption", xpass_tables.FACE_CAPTION)
    ]
    copy.write_text(plan.new_text)
    old, new = json.loads(original), json.loads(copy.read_text())
    assert new["caption"] == xpass_tables.FACE_CAPTION
    assert {k: v for k, v in new.items() if k != "caption"} == {
        k: v for k, v in old.items() if k != "caption"
    }
    changed = _changed_lines(original.decode(), copy.read_text())
    assert len(changed) == 1 and changed[0][0].startswith(' "caption": ')
    assert SAVED_FACE.read_bytes() == original  # the saved record itself is not touched


def test_the_stage_val_does_not_run_as_a_final_job(ready):
    with pytest.raises(xpass_eval.StageError):
        xpass_eval.stage_6d_val(dataclasses.replace(ready["job"], final=True))
