"""Driver of the simulation rehearsal: task list, skip logic, and the tables built from
its outputs. All files are small hand-made stand-ins; no model is fitted or scored."""

import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from cylmix.provenance import file_sha256
from cylmix.rehearsal import (
    BLOCKED,
    DONE,
    ERROR,
    FAILED_FIT,
    SKIPPED,
    RehearsalControls,
    RehearsalPaths,
    count_states,
    fit_finished,
    fit_overview,
    fit_tasks,
    run_fits,
    run_scores,
    score_finished,
    score_problems,
    score_tasks,
)
from cylmix.rehearsal_report import (
    BEST_FITTED,
    NOT_FITTED,
    ReportControls,
    build_tables,
    figure_texts,
    paired_difference_figure,
    write_tables,
)
from cylmix.simulate import SimulationControls

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "simulation.yaml"
SCRIPTS = ROOT / "scripts"
SEED = 11
METRICS = ["J", "A", "D", "L", "F", "J_B", "A_B", "D_B", "L_B", "F_B"]
N_MATCHES = 4
PER_MATCH = 5
N = N_MATCHES * PER_MATCH


def _mapping() -> dict:
    """A small simulation config: 2 generators, 2 seeds, 2 fitted models."""
    return {
        "generators": {
            "G-A": {"model": "IND-8", "key": 1, "feasible_only": False},
            "G-B": {"model": "IND-8", "key": 3, "feasible_only": True},
        },
        "n_seeds": 2,
        "n_train": 20,
        "n_held_out": 20,
        "passes_per_match": 5,
        "competition_id": 0,
        "seed_streams": {"train": "simulation-train", "held_out": "simulation-held-out"},
        "rejection_block": 10,
        "numerics": "configs/numerics_simulation.yaml",
        "fits": {
            "models": [{"family": "IND", "K": 8}, {"family": "CYL", "K": 8}],
            "jobs": 4,
            "workers": 2,
        },
        "scoring": {"split": "val", "true_model": "TRUE", "jobs": 4, "workers": 2},
        "tables": {
            "prefix": "sim",
            "metrics": METRICS,
            "standard_error_metrics": ["J", "J_B"],
            "references": ["IND-8", "TRUE"],
            "table1": {
                "reference": "IND-8",
                "extra_references": ["TRUE"],
                "difference_metrics": ["J", "F_B"],
            },
            "summary": {
                "comparisons": [{"model": "CYL-8", "reference": "IND-8"}],
                "metrics": ["J", "F_B"],
                "best_against_truth": {"G-A": "J", "G-B": "J_B"},
            },
            "figure": {
                "name": "paired_difference",
                "model": "CYL-8",
                "reference": "IND-8",
                "panels": ["J", "F_B"],
            },
        },
    }


@pytest.fixture
def setup(tmp_path):
    """Controls of the small config and a root folder with one passes file per set."""
    mapping = _mapping()
    simulation = SimulationControls.from_mapping(mapping)
    controls = RehearsalControls.from_mapping(mapping)
    paths = RehearsalPaths.under(tmp_path)
    for generator in ("G-A", "G-B"):
        for seed_index in range(2):
            file = paths.passes_file(generator, seed_index)
            file.parent.mkdir(parents=True)
            file.write_bytes(f"passes of {generator} {seed_index}".encode())
        true_file = paths.true_model_file(generator)
        true_file.parent.mkdir(parents=True, exist_ok=True)
        true_file.write_text(json.dumps({"true": generator}))
    return simulation, controls, paths


def _fake_fit(paths, task, status="converged", flagged=False):
    """Write the two files of a fit as the fit script does (content is a stand-in)."""
    model = paths.model_file(task.generator, task.seed_index, task.model)
    model.parent.mkdir(parents=True, exist_ok=True)
    report = {
        "model": task.model,
        "n_params": 143 if task.model == "CYL-8" else 95,
        "status": status,
        "flagged": flagged,
        "iterations": 12,
        "n_reinitializations": 0,
        "n_prior_reinitializations": 0,
        "safeguards": ["kappa_max"] if flagged else [],
        "safeguards_final": [],
        "prior_safeguards": [],
        "log_likelihood": -11.0,
        "final_log_likelihood_range": 0.01,
        "n_final_runs_failed": 0,
        "wall_seconds": 1.5,
        "error": None,
        "model_sha256": None,
        "data": {"sha256": file_sha256(paths.passes_file(task.generator, task.seed_index))},
    }
    if status != FAILED_FIT:
        model.write_text(json.dumps({"model": task.label}))
        report["model_sha256"] = file_sha256(model)
    paths.fit_report_file(task.generator, task.seed_index, task.model).write_text(
        json.dumps(report)
    )


def _fit_runner(paths, calls, status="converged"):
    def run(task):
        calls.append(task.label)
        _fake_fit(paths, task, status=status)
        return 1 if status == FAILED_FIT else 0

    return run


# ----- config and task list ------------------------------------------------------------


def test_config_lists_the_models_of_the_rehearsal():
    controls = RehearsalControls.from_yaml(CONFIG)
    assert controls.model_names == ["IND-8", "IND-12", "CYL-8", "HIERF-8", "HIERI-8"]
    assert controls.scored_names[-1] == "TRUE" and controls.score_split == "val"
    simulation = SimulationControls.from_yaml(CONFIG)
    paths = RehearsalPaths.under(ROOT)
    fits = fit_tasks(simulation, controls, paths, SCRIPTS)
    scores = score_tasks(simulation, controls, paths, SCRIPTS)
    assert len(fits) == 75 and len(scores) == 90
    report = ReportControls.from_yaml(CONFIG)
    assert report.references == ("IND-8", "IND-12", "TRUE")
    assert report.best_against_truth == {"G-IND": "J", "G-CYL": "J", "G-BND": "J_B"}


def test_fit_commands_use_the_keys_of_the_set(setup):
    simulation, controls, paths = setup
    tasks = fit_tasks(simulation, controls, paths, SCRIPTS, python="python")
    assert [task.label for task in tasks[:3]] == [
        "fit G-A/seed0/IND-8",
        "fit G-A/seed0/CYL-8",
        "fit G-A/seed1/IND-8",
    ]
    last = tasks[-1]
    assert last.label == "fit G-B/seed1/CYL-8"
    assert last.command == (
        "python",
        str(SCRIPTS / "03_fit.py"),
        "CYL",
        "8",
        str(paths.root / "data/sim/G-B/seed1/passes.parquet"),
        str(paths.root / "results/models/sim/G-B/seed1"),
        "--stream-keys",
        "3",
        "1",
        "--jobs",
        "4",
        "--numerics",
        str(paths.root / "configs/numerics_simulation.yaml"),
    )
    # All models of one set share the keys.
    assert tasks[-2].command[6:9] == last.command[6:9]


def test_score_commands_read_the_held_out_rows(setup):
    simulation, controls, paths = setup
    tasks = score_tasks(simulation, controls, paths, SCRIPTS, python="python")
    assert len(tasks) == 2 * 2 * 3
    true_task = tasks[2]
    assert true_task.label == "score G-A/seed0/TRUE"
    assert true_task.command[2] == str(paths.root / "results/models/sim/G-A/TRUE.json")
    command = tasks[1].command
    assert command[2] == str(paths.root / "results/models/sim/G-A/seed0/CYL-8.json")
    assert command[command.index("--split") + 1] == "val"
    assert command[command.index("--name") + 1] == "CYL-8"
    assert command[command.index("--scores-dir") + 1] == str(
        paths.root / "data/scores/sim/G-A/seed0"
    )
    assert command[command.index("--results-dir") + 1] == str(
        paths.root / "results/scores/sim/G-A/seed0"
    )
    # The rehearsal is scored with its own controls file, as it is fitted.
    assert command[command.index("--numerics") + 1] == str(
        paths.root / "configs/numerics_simulation.yaml"
    )
    assert "--final" not in " ".join(" ".join(task.command) for task in tasks)


def test_controls_reject_a_bad_model_list():
    mapping = _mapping()
    mapping["fits"]["models"].append({"family": "IND", "K": 8})
    with pytest.raises(ValueError, match="distinct"):
        RehearsalControls.from_mapping(mapping)
    mapping = _mapping()
    mapping["fits"]["models"][0]["family"] = "XYZ"
    with pytest.raises(ValueError):
        RehearsalControls.from_mapping(mapping)
    mapping = _mapping()
    mapping["tables"]["table1"]["reference"] = "IND-12"
    with pytest.raises(ValueError, match="IND-12"):
        ReportControls.from_mapping(mapping)


# ----- skip logic ----------------------------------------------------------------------


def test_fits_run_once_and_are_skipped_after(setup):
    simulation, controls, paths = setup
    calls: list[str] = []
    first = run_fits(simulation, controls, paths, SCRIPTS, run=_fit_runner(paths, calls))
    assert len(calls) == 8 and count_states(first) == {DONE: 8}
    assert [outcome.task.label for outcome in first][:2] == [
        "fit G-A/seed0/IND-8",
        "fit G-A/seed0/CYL-8",
    ]
    calls.clear()
    second = run_fits(simulation, controls, paths, SCRIPTS, run=_fit_runner(paths, calls))
    assert calls == [] and count_states(second) == {SKIPPED: 8}
    forced = run_fits(
        simulation, controls, paths, SCRIPTS, force=True, run=_fit_runner(paths, calls)
    )
    assert len(calls) == 8 and count_states(forced) == {DONE: 8}


def test_only_the_unfinished_fits_run(setup):
    simulation, controls, paths = setup
    tasks = fit_tasks(simulation, controls, paths, SCRIPTS)
    for task in tasks[:5]:
        _fake_fit(paths, task)
    calls: list[str] = []
    outcomes = run_fits(simulation, controls, paths, SCRIPTS, run=_fit_runner(paths, calls))
    assert sorted(calls) == sorted(task.label for task in tasks[5:])
    assert count_states(outcomes) == {SKIPPED: 5, DONE: 3}


def test_a_fit_is_not_finished_when_its_files_do_not_fit_the_inputs(setup):
    simulation, controls, paths = setup
    task = fit_tasks(simulation, controls, paths, SCRIPTS)[0]
    report_file = paths.fit_report_file(task.generator, task.seed_index, task.model)
    model_file = paths.model_file(task.generator, task.seed_index, task.model)
    assert not fit_finished(task, paths)
    _fake_fit(paths, task)
    assert fit_finished(task, paths)
    # A report that was cut short.
    whole = report_file.read_text()
    report_file.write_text(whole[: len(whole) // 2])
    assert not fit_finished(task, paths)
    report_file.write_text(whole)
    # A model file that is not the one of the report.
    model_file.write_text(json.dumps({"model": "another"}))
    assert not fit_finished(task, paths)
    model_file.unlink()
    assert not fit_finished(task, paths)
    _fake_fit(paths, task)
    # New passes: the old fit does not belong to them.
    paths.passes_file(task.generator, task.seed_index).write_bytes(b"new passes")
    assert not fit_finished(task, paths)


def test_a_numerical_failure_is_reported_and_not_run_again(setup):
    simulation, controls, paths = setup
    calls: list[str] = []
    failing = _fit_runner(paths, calls, status=FAILED_FIT)
    outcomes = run_fits(simulation, controls, paths, SCRIPTS, run=failing)
    assert count_states(outcomes) == {FAILED_FIT: 8}
    assert all(outcome.returncode == 1 for outcome in outcomes)
    calls.clear()
    again = run_fits(simulation, controls, paths, SCRIPTS, run=failing)
    assert calls == [] and count_states(again) == {SKIPPED: 8}
    overview = fit_overview(simulation, controls, paths)
    assert overview["by_status"] == {FAILED_FIT: 8} and overview["missing"] == []
    # No model file exists, so no fitted model can be scored; the true models can.
    scored: list[str] = []
    scores = run_scores(
        simulation, controls, paths, SCRIPTS, run=lambda task: scored.append(task.label) or 0
    )
    assert count_states(scores) == {BLOCKED: 8, ERROR: 4}
    assert all(label.endswith("/TRUE") for label in scored)


def test_a_command_that_writes_nothing_is_an_error(setup):
    simulation, controls, paths = setup
    outcomes = run_fits(simulation, controls, paths, SCRIPTS, run=lambda task: 0)
    assert count_states(outcomes) == {ERROR: 8}
    overview = fit_overview(simulation, controls, paths)
    assert len(overview["missing"]) == 8 and overview["by_status"] == {}


# ----- stand-ins of the score files ----------------------------------------------------


def _score_frame(generator, seed_index, feasible, joint, forecast_b):
    """A per-pass table whose raw parts are 1/3 of J each and whose F_B is given."""
    joint = np.asarray(joint, dtype=float)
    part = joint / 3.0
    conditioned = {
        "J_B": joint + 0.1,
        "A_B": part + 0.1,
        "D_B": np.asarray(forecast_b, dtype=float) / 2,
        "L_B": np.asarray(forecast_b, dtype=float) / 2,
        "F_B": np.asarray(forecast_b, dtype=float),
    }
    frame = pd.DataFrame(
        {
            "event_id": [f"{generator}-{seed_index}-{i}" for i in range(N)],
            "match_id": np.repeat(np.arange(N_MATCHES), PER_MATCH),
            "competition_id": 0,
            "J": joint,
            "A": part,
            "D": part,
            "L": part,
            "F": 2 * part,
            "log_G": -0.1,
        }
    )
    for name, values in conditioned.items():
        frame[name] = np.where(feasible, values, -np.inf)
    frame["feasible"] = feasible
    return frame


def _fake_score(paths, controls, task, frame, ok=True):
    scores_file = paths.scores_file(task.generator, task.seed_index, task.model)
    summary_file = paths.summary_file(task.generator, task.seed_index, task.model)
    scores_file.parent.mkdir(parents=True, exist_ok=True)
    summary_file.parent.mkdir(parents=True, exist_ok=True)
    frame.to_parquet(scores_file, index=False)
    model_file = (
        paths.true_model_file(task.generator)
        if task.model == controls.true_model
        else paths.model_file(task.generator, task.seed_index, task.model)
    )
    values = frame.drop(columns=["event_id", "match_id", "competition_id"])
    summary = {
        "model": task.model,
        "n_params": {"IND-8": 95, "CYL-8": 143, "TRUE": 95}[task.model],
        "model_sha256": file_sha256(model_file),
        "p_feasible": {"estimate": 0.9},
        "quadrature_check": {"ok": ok},
        "non_finite": {
            name: int((~np.isfinite(values[name].astype(float))).sum()) for name in values
        },
    }
    summary_file.write_text(json.dumps(summary))


# Per-pass J of the three models. The differences CYL-8 minus IND-8 are, per set:
# G-A seed 0: +0.2 on every pass (interval above zero)
# G-A seed 1: +1, -1, +1, -1 by match (mean 0, interval contains zero)
# G-B seed 0: -0.3 on every pass (interval below zero)
# G-B seed 1: +0.4 on every pass
J_SHIFT = {
    ("G-A", 0): np.full(N, 0.2),
    ("G-A", 1): np.repeat([1.0, -1.0, 1.0, -1.0], PER_MATCH),
    ("G-B", 0): np.full(N, -0.3),
    ("G-B", 1): np.full(N, 0.4),
}


def _feasible(generator):
    feasible = np.ones(N, dtype=bool)
    if generator == "G-A":
        # One pass of each match is outside the feasible set.
        feasible[::PER_MATCH] = False
    return feasible


def _score_runner(paths, controls, calls, bad_quadrature=()):
    def run(task):
        calls.append(task.label)
        base = np.linspace(-12.0, -10.0, N)
        shift = J_SHIFT[(task.generator, task.seed_index)]
        joint = {"IND-8": base, "CYL-8": base + shift, "TRUE": base + 0.5}[task.model]
        # F_B of CYL-8 is 0.05 above IND-8 on every feasible pass, in every set.
        forecast_b = {"IND-8": base, "CYL-8": base + 0.05, "TRUE": base + 0.2}[task.model]
        frame = _score_frame(
            task.generator, task.seed_index, _feasible(task.generator), joint, forecast_b
        )
        _fake_score(paths, controls, task, frame, ok=task.label not in bad_quadrature)
        return 0

    return run


@pytest.fixture
def scored(setup):
    """All fits and scores of the small config, as stand-in files."""
    simulation, controls, paths = setup
    run_fits(simulation, controls, paths, SCRIPTS, run=_fit_runner(paths, []))
    run_scores(simulation, controls, paths, SCRIPTS, run=_score_runner(paths, controls, []))
    return simulation, controls, paths


def test_scores_run_once_and_follow_the_model_file(setup):
    simulation, controls, paths = setup
    run_fits(simulation, controls, paths, SCRIPTS, run=_fit_runner(paths, []))
    calls: list[str] = []
    runner = _score_runner(paths, controls, calls)
    first = run_scores(simulation, controls, paths, SCRIPTS, run=runner)
    assert len(calls) == 12 and count_states(first) == {DONE: 12}
    calls.clear()
    assert count_states(run_scores(simulation, controls, paths, SCRIPTS, run=runner)) == {
        SKIPPED: 12
    }
    assert calls == []
    # A model that was fitted again makes its score stale, and only that one.
    task = score_tasks(simulation, controls, paths, SCRIPTS)[1]
    assert score_finished(task, controls, paths)
    paths.model_file(task.generator, task.seed_index, task.model).write_text('{"new": 1}')
    assert not score_finished(task, controls, paths)
    again = run_scores(simulation, controls, paths, SCRIPTS, run=runner)
    assert calls == [task.label] and count_states(again) == {SKIPPED: 11, DONE: 1}
    # A missing per-pass table too.
    paths.scores_file(task.generator, task.seed_index, task.model).unlink()
    assert not score_finished(task, controls, paths)


def test_score_problems_lists_bad_summaries(setup):
    simulation, controls, paths = setup
    run_fits(simulation, controls, paths, SCRIPTS, run=_fit_runner(paths, []))
    runner = _score_runner(paths, controls, [], bad_quadrature={"score G-B/seed1/CYL-8"})
    run_scores(simulation, controls, paths, SCRIPTS, run=runner)
    # The -inf of the conditioned scores outside the feasible set is not a problem.
    assert score_problems(simulation, controls, paths) == [
        "G-B/seed1/CYL-8: quadrature check not ok"
    ]
    paths.summary_file("G-A", 0, "TRUE").unlink()
    summary_file = paths.summary_file("G-A", 1, "IND-8")
    summary = json.loads(summary_file.read_text())
    summary["non_finite"]["J"] = 2
    summary_file.write_text(json.dumps(summary))
    assert score_problems(simulation, controls, paths) == [
        "G-A/seed0/TRUE: no score summary",
        "G-A/seed1/IND-8: values that are not finite: {'J': 2}",
        "G-B/seed1/CYL-8: quadrature check not ok",
    ]


# ----- tables --------------------------------------------------------------------------


def _build(simulation, controls, paths):
    report = ReportControls.from_mapping(_mapping())
    tables = build_tables(
        simulation, controls, report, paths, master_seed=SEED, n_resamples=400, level=0.95
    )
    return report, tables


def test_tables_of_the_rehearsal(scored):
    simulation, controls, paths = scored
    report, tables = _build(simulation, controls, paths)
    assert set(tables) == {
        "scores",
        "paired",
        "summary",
        "fits",
        "table1_G-A_seed0",
        "table1_G-A_seed1",
        "table1_G-B_seed0",
        "table1_G-B_seed1",
    }

    fits = tables["fits"]
    assert len(fits) == 8 and set(fits["status"]) == {"converged"}
    assert fits.loc[fits["model"] == "CYL-8", "q"].tolist() == [143] * 4

    scores = tables["scores"].set_index(["generator", "seed", "model"])
    assert len(scores) == 12
    row = scores.loc[("G-A", 0, "CYL-8")]
    assert row["n"] == N and row["n_feasible"] == N - N_MATCHES and row["q"] == 143
    assert row["J"] == pytest.approx(-11.0 + 0.2)
    assert row["fit_status"] == "converged" and row["train_log_likelihood"] == -11.0
    assert row["n_non_finite_used"] == 0 and bool(row["quadrature_ok"])
    assert scores.loc[("G-B", 1, "IND-8"), "n_feasible"] == N
    assert scores.loc[("G-A", 0, "TRUE"), "fit_status"] == NOT_FITTED
    assert scores.loc[("G-A", 0, "TRUE"), "J"] == pytest.approx(-10.5)
    # The conditioned mean uses the feasible passes only.
    feasible = _feasible("G-A")
    base = np.linspace(-12.0, -10.0, N)
    assert scores.loc[("G-A", 0, "IND-8"), "F_B"] == pytest.approx(base[feasible].mean())

    paired = tables["paired"]
    assert len(paired) == 4 * (2 + 2) * len(METRICS)
    rows = paired.set_index(["generator", "seed", "model", "reference", "metric"])
    up = rows.loc[("G-A", 0, "CYL-8", "IND-8", "J")]
    assert up[["mean_difference", "lower", "upper"]].tolist() == pytest.approx([0.2, 0.2, 0.2])
    assert up["n_rows"] == N and up["n_matches"] == N_MATCHES
    forecast = rows.loc[("G-A", 0, "CYL-8", "IND-8", "F_B")]
    assert forecast["mean_difference"] == pytest.approx(0.05)
    assert forecast["n_rows"] == N - N_MATCHES
    mixed = rows.loc[("G-A", 1, "CYL-8", "IND-8", "J")]
    assert mixed["mean_difference"] == pytest.approx(0.0)
    assert mixed["lower"] < 0 < mixed["upper"]
    assert rows.loc[("G-B", 0, "IND-8", "TRUE", "J"), "mean_difference"] == pytest.approx(-0.5)

    table1 = tables["table1_G-B_seed1"].set_index("model")
    assert list(table1.index) == ["IND-8", "CYL-8", "TRUE"]
    assert table1.loc["CYL-8", "J_minus_IND-8"] == pytest.approx(0.4)
    assert table1.loc["CYL-8", "F_B_minus_IND-8_lower"] == pytest.approx(0.05)
    assert table1.loc["CYL-8", "J_minus_TRUE"] == pytest.approx(-0.1)
    assert np.isnan(table1.loc["IND-8", "J_minus_IND-8"])

    files = write_tables(tables, paths.tables_dir, report.prefix)
    assert (paths.tables_dir / "sim_table1_G-A_seed0.csv") in files
    assert len(pd.read_csv(paths.tables_dir / "sim_paired.csv")) == len(paired)


def test_summary_over_the_seeds(scored):
    simulation, controls, paths = scored
    _, tables = _build(simulation, controls, paths)
    summary = tables["summary"].set_index(["generator", "model", "reference", "metric"])
    # G-A: +0.2 (above zero) and 0 with an interval around zero.
    row = summary.loc[("G-A", "CYL-8", "IND-8", "J")]
    assert row["n_seeds"] == 2
    assert row["mean_difference"] == pytest.approx(0.1)
    assert (row["min_difference"], row["max_difference"]) == pytest.approx((0.0, 0.2))
    assert (row["n_above_zero"], row["n_containing_zero"], row["n_below_zero"]) == (1, 1, 0)
    # G-B: -0.3 (below zero) and +0.4 (above zero).
    row = summary.loc[("G-B", "CYL-8", "IND-8", "J")]
    assert row["mean_difference"] == pytest.approx(0.05)
    assert (row["n_above_zero"], row["n_containing_zero"], row["n_below_zero"]) == (1, 0, 1)
    row = summary.loc[("G-A", "CYL-8", "IND-8", "F_B")]
    assert row["mean_difference"] == pytest.approx(0.05) and row["n_above_zero"] == 2
    # Best fitted model minus TRUE: on J for G-A, on J_B for G-B.
    best = summary.loc[("G-A", BEST_FITTED, "TRUE", "J")]
    # Seed 0: CYL-8 is 0.2 above IND-8, so it is the best, at -0.3. Seed 1: the means are
    # equal and the first model of the list is taken, at -0.5.
    assert best["models_by_seed"] == "CYL-8;IND-8"
    assert best["mean_difference"] == pytest.approx(-0.4)
    assert best["n_below_zero"] == 2
    best = summary.loc[("G-B", BEST_FITTED, "TRUE", "J_B")]
    assert best["models_by_seed"] == "IND-8;CYL-8"
    assert (best["min_difference"], best["max_difference"]) == pytest.approx((-0.5, -0.1))
    assert ("G-B", BEST_FITTED, "TRUE", "J") not in summary.index


def test_a_failed_fit_has_a_row_and_no_scores(scored):
    simulation, controls, paths = scored
    task = fit_tasks(simulation, controls, paths, SCRIPTS)[1]
    assert task.label == "fit G-A/seed0/CYL-8"
    _fake_fit(paths, task, status=FAILED_FIT, flagged=True)
    _, tables = _build(simulation, controls, paths)
    scores = tables["scores"].set_index(["generator", "seed", "model"])
    row = scores.loc[("G-A", 0, "CYL-8")]
    assert row["fit_status"] == FAILED_FIT and np.isnan(row["J"])
    paired = tables["paired"]
    of_set = paired[(paired["generator"] == "G-A") & (paired["seed"] == 0)]
    assert "CYL-8" not in set(of_set["model"])
    assert tables["table1_G-A_seed0"]["model"].tolist() == ["IND-8", "TRUE"]
    summary = tables["summary"].set_index(["generator", "model", "reference", "metric"])
    assert summary.loc[("G-A", "CYL-8", "IND-8", "J"), "n_seeds"] == 1


def test_missing_files_stop_the_tables(scored):
    simulation, controls, paths = scored
    paths.scores_file("G-B", 0, "CYL-8").unlink()
    with pytest.raises(FileNotFoundError, match="run the scoring first"):
        _build(simulation, controls, paths)
    paths.fit_report_file("G-A", 0, "IND-8").unlink()
    with pytest.raises(FileNotFoundError, match="run the fits first"):
        _build(simulation, controls, paths)


def test_a_missing_reference_stops_the_tables(scored):
    simulation, controls, paths = scored
    task = fit_tasks(simulation, controls, paths, SCRIPTS)[0]
    assert task.model == "IND-8"
    _fake_fit(paths, task, status=FAILED_FIT, flagged=True)
    with pytest.raises(ValueError, match="reference model.*IND-8.*not among"):
        _build(simulation, controls, paths)


def test_figure_and_caption(scored):
    simulation, controls, paths = scored
    report, tables = _build(simulation, controls, paths)
    note, caption = figure_texts(tables["scores"], report, 400, 0.95)
    assert note == "F_B: feasible held-out passes only for G-A."
    assert "CYL-8 minus IND-8" in caption and "16 to 16 of 20 passes" in caption
    assert "G-B" not in caption
    files = paired_difference_figure(
        tables["paired"],
        model="CYL-8",
        reference="IND-8",
        panels=report.figure_panels,
        generators=["G-A", "G-B"],
        stem=paths.figures_dir / "sim_paired_difference",
        note=note,
    )
    assert [file.suffix for file in files] == [".pdf", ".png"]
    assert all(file.stat().st_size > 1000 for file in files)
