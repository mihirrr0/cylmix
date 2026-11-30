"""The run of the main experiment: stages, resumability, controls and the final scoring.

The stages run the real scripts as processes on a small synthetic table of passes, with
small controls, inside a temporary project folder that is its own git repository.
"""

import csv
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from cylmix.fitting import controls_sha256, fit_controls
from cylmix.main_run import (
    DONE,
    REFUSED,
    SKIPPED,
    STALE,
    ModelSpec,
    Run,
    RunControls,
    StageError,
    fit_state,
    format_summary,
    main_models,
    nc1_passes_file,
    problems,
    replicate_models,
    score_state,
    shuffle_directions,
    stage_controls,
    stage_final,
    stage_fit,
    stage_score,
    summarize,
)
from cylmix.pitch import r_max
from cylmix.provenance import file_sha256
from cylmix.seeds import stream

ROOT = Path(__file__).resolve().parents[1]
SCRIPTS = ROOT / "scripts"
CONFIG = ROOT / "configs" / "main_experiment.yaml"
SPLIT_SIZES = {"train": 1500, "val": 400, "test": 300, "external": 300}
MAIN = ["IND-2", "IND-3", "CYL-2"]


def _git(repo, *arguments):
    identity = ["-c", "user.name=test", "-c", "user.email=test@example.org"]
    done = subprocess.run(
        ["git", "-C", str(repo), *identity, *arguments], check=True, capture_output=True, text=True
    )
    return done.stdout


def _passes(seed=0):
    rng = np.random.default_rng(seed)
    n = sum(SPLIT_SIZES.values())
    s = np.column_stack([rng.uniform(5, 100, n), rng.uniform(5, 63, n)])
    theta = rng.uniform(-np.pi, np.pi, n)
    ell = rng.uniform(0.2, 1.0, n) * np.log(r_max(s, theta))
    split = rng.permutation(
        np.concatenate([np.full(size, name) for name, size in SPLIT_SIZES.items()])
    )
    return pd.DataFrame(
        {
            "event_id": [f"event-{i}" for i in range(n)],
            "match_id": np.arange(n) // 50,
            "competition_id": np.where(split == "external", 9, 2),
            "s_x": s[:, 0],
            "s_y": s[:, 1],
            "ell": ell,
            "theta": theta,
            "split": split,
        }
    )


def _workspace(root: Path) -> Run:
    """A small project folder: passes, configs and a git repository with one commit."""
    (root / "data" / "processed").mkdir(parents=True)
    (root / "configs").mkdir()
    _passes().to_parquet(root / "data" / "processed" / "passes.parquet", index=False)

    numerics = yaml.safe_load((ROOT / "configs" / "numerics.yaml").read_text())
    numerics["em"].update(min_effective_size=20, max_iterations=200, stop_tolerance=1e-6)
    numerics["initialization"].update(
        subsample_size=600, n_short_runs=2, short_run_iterations=30, n_full_runs=2
    )
    numerics["scoring"].update(
        feasible_mc_samples=20_000, feasible_mc_block=10_000, quadrature_check_passes=20
    )
    (root / "configs" / "numerics.yaml").write_text(yaml.safe_dump(numerics))
    experiment = (ROOT / "configs" / "experiment.yaml").read_text()
    (root / "configs" / "experiment.yaml").write_text(experiment)
    budgets = {
        "hier_children": 3,
        "gmm4_tolerance": 0.05,
        "budgets": {"B1": {"q": 35, "K": {"IND": 3, "CYL": 2}}},
        "equal_k_ablation": {"CYL": [2], "IND": [2, 3]},
    }
    (root / "configs" / "budgets.yaml").write_text(yaml.safe_dump(budgets))
    config = yaml.safe_load(CONFIG.read_text())
    config["fits"]["family_order"] = ["IND", "CYL"]
    config["fits"]["fit_jobs"] = config["fits"]["score_jobs"] = 2
    config["fits"]["controls"]["nc1"].update(
        reference={"family": "IND", "K": 2}, model={"family": "CYL", "K": 2}
    )
    (root / "configs" / "main_experiment.yaml").write_text(yaml.safe_dump(config))
    (root / ".gitignore").write_text("/data/\n")
    _git(root, "init", "-q")
    _git(root, "add", ".gitignore", "configs")
    _git(root, "commit", "-q", "-m", "first")
    controls = RunControls.from_yaml(root / "configs" / "main_experiment.yaml")
    return Run(controls=controls, root=root, scripts_dir=SCRIPTS, repo=root)


def _never(task):
    raise AssertionError(f"{task.label} must not run")


@pytest.fixture(scope="module")
def ran(tmp_path_factory):
    """The workspace after the stages fit, score-val and controls."""
    run = _workspace(tmp_path_factory.mktemp("main_run"))
    fits = stage_fit(run)
    scores = stage_score(run, "val")
    controls = stage_controls(run)
    return {"run": run, "fits": fits, "scores": scores, "controls": controls}


# ----- settings and model list -------------------------------------------------------------


def test_the_real_config_gives_the_24_models_in_fitting_order():
    controls = RunControls.from_yaml(CONFIG)
    budgets = yaml.safe_load((ROOT / "configs" / "budgets.yaml").read_text())
    names = [model.name for model in main_models(budgets, controls.family_order)]
    assert len(names) == len(set(names)) == 24
    assert names[:8] == [f"IND-{k}" for k in (4, 6, 8, 12, 16, 24, 32, 48)]
    assert names[8:12] == [f"CYL-{k}" for k in (4, 8, 16, 32)]
    assert names[12:16] == [f"GMM4-{k}" for k in (5, 10, 19, 38)]
    assert names[16:20] == [f"HIERF-{k}" for k in (4, 8, 16, 32)]
    assert names[20:] == [f"HIERI-{k}" for k in (4, 8, 16, 32)]
    assert controls.fit_jobs == 4 and controls.score_jobs == 8
    assert controls.validation_split == "val" and controls.final_splits == ("test", "external")
    assert controls.floor == ModelSpec("IND", 1)
    assert controls.nc1_models == (ModelSpec("IND", 8), ModelSpec("CYL", 8))
    # The folders of the main models are those that the tables read.
    report = yaml.safe_load(CONFIG.read_text())["report"]["paths"]
    assert (controls.models_dir, controls.scores_dir, controls.summaries_dir) == (
        report["models"],
        report["scores"],
        report["summaries"],
    )
    # The bootstrap of NC1 has its own key, apart from those of the tables.
    assert (
        controls.nc1_bootstrap_key
        not in yaml.safe_load(CONFIG.read_text())["report"]["seed_keys"].values()
    )


def test_settings_are_checked():
    config = yaml.safe_load(CONFIG.read_text())
    config["fits"]["final_splits"] = ["val"]
    with pytest.raises(ValueError, match="locked splits"):
        RunControls.from_mapping(config)
    config = yaml.safe_load(CONFIG.read_text())
    config["fits"]["validation_split"] = "test"
    with pytest.raises(ValueError, match="not a validation split"):
        RunControls.from_mapping(config)
    config = yaml.safe_load(CONFIG.read_text())
    config["fits"]["controls"]["seed_replicate"]["stream_key"] = 101
    with pytest.raises(ValueError, match="two stream keys"):
        RunControls.from_mapping(config)


# ----- NC1 shuffle -------------------------------------------------------------------------


def test_shuffle_keeps_start_and_length_and_permutes_the_direction_inside_each_split():
    passes = _passes(seed=3)
    shuffled = shuffle_directions(passes, 20261115, "nc1-direction-shuffle", ("train", "val"))
    fixed = [column for column in passes.columns if column != "theta"]
    pd.testing.assert_frame_equal(shuffled[fixed], passes[fixed])
    for split in ("train", "val"):
        rows = (passes["split"] == split).to_numpy()
        before = passes.loc[rows, "theta"].to_numpy()
        after = shuffled.loc[rows, "theta"].to_numpy()
        # The same directions, in another order: nothing comes from another split.
        np.testing.assert_array_equal(np.sort(after), np.sort(before))
        assert (after != before).mean() > 0.95
    other = ~passes["split"].isin(["train", "val"]).to_numpy()
    np.testing.assert_array_equal(shuffled.loc[other, "theta"], passes.loc[other, "theta"])
    # The permutation of split i is the one of the stream (master seed, name, i).
    rows = np.flatnonzero((passes["split"] == "val").to_numpy())
    order = np.random.default_rng(stream(20261115, "nc1-direction-shuffle", 1)).permutation(
        rows.shape[0]
    )
    np.testing.assert_array_equal(
        shuffled["theta"].to_numpy()[rows], passes["theta"].to_numpy()[rows[order]]
    )
    again = shuffle_directions(passes, 20261115, "nc1-direction-shuffle", ("train", "val"))
    pd.testing.assert_frame_equal(again, shuffled)
    renamed = shuffle_directions(passes, 20261115, "another-stream", ("train", "val"))
    assert not np.array_equal(renamed["theta"], shuffled["theta"])
    assert passes["theta"].equals(_passes(seed=3)["theta"])  # the input is not changed


# ----- fit and score -----------------------------------------------------------------------


def test_fit_stage_writes_models_reports_and_logs(ran):
    run = ran["run"]
    assert [outcome.task.label for outcome in ran["fits"]] == [f"fit {name}" for name in MAIN]
    assert all(outcome.state == DONE and outcome.returncode == 0 for outcome in ran["fits"])
    for spec in run.models():
        report = json.loads(run.fit_report_file(spec.name).read_text())
        assert report["status"] == "converged" and report["n_jobs"] == 2
        assert report["controls_sha256"] == controls_sha256(fit_controls(spec.family, run.numerics))
        assert len(report["search_log_likelihoods"]) == 2 == len(report["final_log_likelihoods"])
        assert run.model_file(spec.name).exists()
        assert "status converged" in run.log_file("fit", spec.name).read_text()
    assert problems(ran["fits"]) == []


def test_score_stage_writes_tables_and_summaries(ran):
    run = ran["run"]
    assert all(outcome.state == DONE for outcome in ran["scores"])
    for name in MAIN:
        summary = json.loads(run.summary_file(name, "val").read_text())
        assert summary["split"] == "val" and summary["n_passes"] == SPLIT_SIZES["val"]
        assert summary["final"] is False
        assert run.scores_file(name, "val").exists()
    assert not run.path(run.controls.access_log).exists()
    with pytest.raises(StageError, match="locked"):
        stage_score(run, "test")


def test_summary_is_printed_and_written(ran):
    run = ran["run"]
    entry = summarize(run, "fit", ran["fits"])
    text = format_summary(entry)
    assert "tasks {'done': 3}" in text
    for name in MAIN:
        assert name in text
    lines = text.splitlines()
    header = next(line for line in lines if line.startswith("model"))
    assert "log_likelihood" in header and "final_log_likelihood_range" in header
    summarize(run, "score-val", ran["scores"])
    written = json.loads(run.path(run.controls.run_summary).read_text())
    assert {"fit", "score-val"} <= set(written)  # a later stage keeps the earlier ones
    row = written["score-val"]["scores"][0]
    assert row["model"] == "IND-2" and row["quadrature_ok"] is True
    assert row["n_non_finite"] == 0 and row["n_infeasible"] == 0
    assert np.isfinite(row["J_B"]) and np.isfinite(row["F_B"])
    fit_row = written["fit"]["fits"][-1]
    assert fit_row["model"] == "CYL-2" and fit_row["status"] == "converged"
    assert fit_row["wall_seconds"] > 0 and fit_row["iterations"] >= 1


def test_finished_tasks_are_skipped(ran):
    run = ran["run"]
    before = {name: file_sha256(run.model_file(name)) for name in MAIN}
    fits = stage_fit(run, execute=_never)
    scores = stage_score(run, "val", execute=_never)
    assert [outcome.state for outcome in (*fits, *scores)] == [SKIPPED] * 6
    assert before == {name: file_sha256(run.model_file(name)) for name in MAIN}
    assert problems([*fits, *scores]) == []
    assert [o.task.label for o in stage_fit(run, ["CYL-2"], execute=_never)] == ["fit CYL-2"]
    with pytest.raises(ValueError, match="not models of this stage"):
        stage_fit(run, ["CYL-99"])


def test_outputs_of_other_controls_are_stale_and_never_reused(ran):
    run = ran["run"]
    numerics_file = run.path(run.controls.numerics)
    original = numerics_file.read_text()
    before = file_sha256(run.model_file("CYL-2"))
    try:
        changed = yaml.safe_load(original)
        changed["em"]["stop_tolerance"] = 1e-5
        numerics_file.write_text(yaml.safe_dump(changed))
        assert fit_state(run, ModelSpec("CYL", 2)) == STALE
        fits = stage_fit(run, execute=_never)
        assert [outcome.state for outcome in fits] == [STALE] * 3
        assert len(problems(fits)) == 3
        # A model with a stale fit is not scored.
        assert [o.state for o in stage_score(run, "val", execute=_never)] == ["blocked"] * 3
        assert file_sha256(run.model_file("CYL-2")) == before

        changed = yaml.safe_load(original)
        changed["scoring"]["panel_nodes"] = 90
        numerics_file.write_text(yaml.safe_dump(changed))
        assert fit_state(run, ModelSpec("CYL", 2)) == DONE  # scoring controls are not fit controls
        assert score_state(run, "CYL-2", "val") == STALE
        assert [o.state for o in stage_score(run, "val", execute=_never)] == [STALE] * 3
    finally:
        numerics_file.write_text(original)
    assert fit_state(run, ModelSpec("CYL", 2)) == DONE
    assert score_state(run, "CYL-2", "val") == DONE


def test_overwrite_stale_runs_the_task_again(ran):
    run = ran["run"]
    report_file = run.fit_report_file("IND-2")
    original = report_file.read_text()
    report = json.loads(original)
    report["controls_sha256"] = "0" * 64
    report_file.write_text(json.dumps(report))
    assert fit_state(run, ModelSpec("IND", 2)) == STALE
    seen = []
    kept = stage_fit(run, ["IND-2"], execute=_never)
    assert kept[0].state == STALE
    again = stage_fit(
        run, ["IND-2"], overwrite_stale=True, execute=lambda task: seen.append(task) or 0
    )
    # The command was started. It wrote nothing here, so the stale report is still there
    # and the task does not count as done.
    assert len(seen) == 1 and again[0].state == "error"
    report_file.write_text(original)
    assert fit_state(run, ModelSpec("IND", 2)) == DONE


# ----- controls ----------------------------------------------------------------------------


def test_controls_stay_out_of_the_folders_of_the_main_models(ran):
    run = ran["run"]
    assert problems(ran["controls"]) == []
    main_files = sorted(p.name for p in run.models_dir().iterdir() if p.is_file())
    assert main_files == sorted([f"{n}.json" for n in MAIN] + [f"{n}.fit.json" for n in MAIN])
    assert sorted(p.name for p in run.summaries_dir().iterdir() if p.is_file()) == sorted(
        f"{name}__val.json" for name in MAIN
    )
    assert sorted(p.name for p in run.scores_dir().iterdir() if p.is_file()) == sorted(
        f"{name}__val.parquet" for name in MAIN
    )
    assert run.model_file("IND-1", "controls/floor").exists()
    assert run.model_file("CYL-2", "controls/nc1").exists()
    assert run.model_file("CYL-2", "replicate").exists()


def test_floor_control(ran):
    run = ran["run"]
    floor = json.loads((run.path(run.controls.controls_dir) / "floor.json").read_text())
    assert floor["floor_model"] == "IND-1" and floor["split"] == "val"
    assert floor["n_models_scored"] == 3 and floor["n_models_missing"] == 0
    assert set(floor["model_minus_floor"]) == set(MAIN)
    means = json.loads(run.summary_file("IND-1", "val", "controls/floor").read_text())["mean"]
    main = json.loads(run.summary_file("CYL-2", "val").read_text())["mean"]
    row = floor["model_minus_floor"]["CYL-2"]
    assert row["F_B"] == pytest.approx(main["F_B"] - means["F_B"])
    assert row["beats_floor"] == all(row[m] > 0 for m in ("J", "F", "J_B", "F_B"))
    assert floor["all_beat_floor"] == all(
        entry["beats_floor"] for entry in floor["model_minus_floor"].values()
    )


def test_nc1_control(ran):
    run = ran["run"]
    passes = pd.read_parquet(run.path(run.controls.passes))
    shuffled = pd.read_parquet(nc1_passes_file(run))
    assert set(shuffled["split"]) == {"train", "val"}  # no row of a locked split
    assert len(shuffled) == SPLIT_SIZES["train"] + SPLIT_SIZES["val"]
    merged = shuffled.merge(passes, on="event_id", suffixes=("", "_before"))
    for column in ("s_x", "s_y", "ell", "split", "match_id"):
        assert merged[column].equals(merged[f"{column}_before"])
    assert (merged["theta"] != merged["theta_before"]).mean() > 0.95
    for split in ("train", "val"):
        part = merged[merged["split"] == split]
        np.testing.assert_array_equal(np.sort(part["theta"]), np.sort(part["theta_before"]))

    result = json.loads((run.path(run.controls.controls_dir) / "nc1.json").read_text())
    assert result["difference"] == "CYL-2 minus IND-2" and result["metric"] == "J"
    assert result["n_passes"] == SPLIT_SIZES["val"] and result["n_matches"] > 1
    assert result["lower"] <= result["mean_difference"] <= result["upper"]
    assert result["interval_contains_zero"] == (result["lower"] <= 0.0 <= result["upper"])
    assert result["seeds"]["fit_stream_keys"] == [101]
    assert result["seeds"]["shuffle_keys"] == {"train": 0, "val": 1}
    assert result["passes_sha256"] == file_sha256(nc1_passes_file(run))
    for name in ("IND-2", "CYL-2"):
        report = json.loads(run.fit_report_file(name, "controls/nc1").read_text())
        assert report["stream_keys"] == [101]
        assert report["data"]["sha256"] == result["passes_sha256"]
        assert result["models"][name]["n_non_finite"] == 0
    means = [result["models"][name]["mean_J"] for name in ("CYL-2", "IND-2")]
    assert result["mean_difference"] == pytest.approx(means[0] - means[1])


def test_seed_replicate_uses_other_streams(ran):
    run = ran["run"]
    assert [model.name for model in replicate_models(run)] == ["IND-3", "CYL-2"]
    for name in ("IND-3", "CYL-2"):
        main = json.loads(run.fit_report_file(name).read_text())
        second = json.loads(run.fit_report_file(name, "replicate").read_text())
        assert main["stream_keys"] == [] and second["stream_keys"] == [201]
        assert second["controls_sha256"] == main["controls_sha256"]
        assert second["data"]["sha256"] == main["data"]["sha256"]
        # Other seeds of the search runs, so other subsample values.
        assert second["short_runs"][0]["seed"]["keys"][-1] == 201
        assert second["search_log_likelihoods"] != main["search_log_likelihoods"]
        assert second["model_sha256"] != main["model_sha256"]
    result = json.loads((run.path(run.controls.controls_dir) / "seed_replicate.json").read_text())
    assert result["replicate_stream_keys"] == [201] and result["metric"] == "F_B"
    assert set(result["models"]) == {"IND-3", "CYL-2"}
    entry = result["models"]["CYL-2"]
    report = json.loads(run.fit_report_file("CYL-2", "replicate").read_text())
    assert entry["replicate"]["training_log_likelihood"] == report["log_likelihood"]
    summary = json.loads(run.summary_file("CYL-2", "val", "replicate").read_text())
    assert entry["replicate"]["F_B"] == summary["mean"]["F_B"]
    budget = result["budgets"]["B1"]
    assert budget["difference"] == "CYL-2 minus IND-3"
    models = result["models"]
    assert budget["main_main"] == pytest.approx(
        models["CYL-2"]["main"]["F_B"] - models["IND-3"]["main"]["F_B"]
    )
    assert budget["replicate_main"] == pytest.approx(
        models["CYL-2"]["replicate"]["F_B"] - models["IND-3"]["main"]["F_B"]
    )
    assert budget["main_replicate"] == pytest.approx(
        models["CYL-2"]["main"]["F_B"] - models["IND-3"]["replicate"]["F_B"]
    )
    pairs = [
        budget[k] for k in ("main_main", "replicate_replicate", "main_replicate", "replicate_main")
    ]
    assert budget["range_of_the_pairs"] == pytest.approx(max(pairs) - min(pairs))
    # The controls are finished too: a second run starts no process.
    again = stage_controls(run, execute=_never)
    assert {outcome.state for outcome in again} == {SKIPPED}


# ----- final scoring -----------------------------------------------------------------------


def test_final_scoring_needs_a_commit_and_scores_each_pair_once(ran):
    run = ran["run"]
    log = run.path(run.controls.access_log)
    # The model files are not in the commit yet.
    with pytest.raises(StageError, match="IND-2.json is not in the commit"):
        stage_final(run, ["IND-2"])
    assert not log.exists()
    _git(run.root, "add", "results")
    _git(run.root, "commit", "-q", "-m", "freeze")

    # A change in a tracked file stops the stage before any locked row is read.
    config = run.root / "configs" / "budgets.yaml"
    original = config.read_text()
    config.write_text(original + "# a change\n")
    with pytest.raises(StageError, match="changes in tracked files"):
        stage_final(run, ["IND-2"])
    config.write_text(original)
    assert not log.exists()

    first = stage_final(run, ["IND-2"])
    assert [outcome.task.label for outcome in first] == [
        "score IND-2 on test",
        "score IND-2 on external",
    ]
    assert [outcome.state for outcome in first] == [DONE, DONE]
    with log.open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert [(Path(row["model_file"]).name, row["split"]) for row in rows] == [
        ("IND-2.json", "test"),
        ("IND-2.json", "external"),
    ]
    commit = _git(run.root, "rev-parse", "HEAD").strip()
    assert {row["git_commit"] for row in rows} == {commit}
    summary = json.loads(run.summary_file("IND-2", "test").read_text())
    assert summary["final"] is True and summary["n_passes"] == SPLIT_SIZES["test"]

    # The summary of this stage has its own file. The run summary of the earlier stages
    # is in the commit and stays as it is, so the tree still counts as clean.
    entry = summarize(run, "final", first)
    assert [row["split"] for row in entry["scores"]] == ["test", "external"]
    assert run.path(run.controls.final_summary).exists()
    assert "final" not in json.loads(run.path(run.controls.run_summary).read_text())
    assert _git(run.root, "status", "--porcelain", "--untracked-files=no") == ""

    # The new result files are not tracked, and the second call refuses both pairs: no
    # new row in the access log, no file replaced.
    before = file_sha256(run.summary_file("IND-2", "test"))
    second = stage_final(run, ["IND-2"])
    assert [outcome.state for outcome in second] == [REFUSED, REFUSED]
    assert len(problems(second)) == 2
    with log.open(newline="") as f:
        assert len(list(csv.DictReader(f))) == 2
    assert file_sha256(run.summary_file("IND-2", "test")) == before

    # An access without an output (a run that broke after the rows were read) is refused too.
    run.summary_file("IND-2", "external").unlink()
    run.scores_file("IND-2", "external").unlink()
    third = stage_final(run, ["IND-2"])
    assert [outcome.state for outcome in third] == [REFUSED, REFUSED]
    # And so is an output without a row in the log.
    log.unlink()
    assert [outcome.state for outcome in stage_final(run, ["IND-2"])] == [REFUSED, DONE]
