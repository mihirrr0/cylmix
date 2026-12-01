"""Queue of the class fits: plan, selection, resume rules, log, and one run of the script."""

import importlib.util
import json
from pathlib import Path

import pytest
import yaml

from cylmix.config import load_config
from cylmix.decision import xpass_fits
from cylmix.decision.xpass_data import CLASS_LABELS, fit_stream_keys
from cylmix.decision.xpass_fits import (
    CONVERGED,
    ERROR,
    KEPT,
    RAN,
    REFUSED,
    SKIPPED,
    STALE,
    ClassFit,
    Job,
    StageError,
    XPassControls,
    estimated_minutes,
    fit_state,
    planned_fits,
    problems,
    run_fits,
    select_fits,
    stage_prepare,
)
from cylmix.fitting import controls_sha256, fit_controls
from cylmix.provenance import file_sha256
from test_xpass_data import make_passes

ROOT = Path(__file__).resolve().parents[1]
CONFIGS = ROOT / "configs"


def _load_script():
    path = ROOT / "scripts" / "06b_fit_classes.py"
    spec = importlib.util.spec_from_file_location("fit_classes_script", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _load_script()


@pytest.fixture(scope="module")
def real_controls():
    return XPassControls.from_yaml(CONFIGS / "xpass.yaml")


@pytest.fixture(scope="module")
def real_fits(real_controls):
    return planned_fits(real_controls, load_config(CONFIGS / "budgets.yaml"))


# ----- config and plan -----------------------------------------------------------------


def test_config_values(real_controls):
    config = load_config(CONFIGS / "xpass.yaml")
    assert config["families"] == ["IND", "CYL", "HIERF", "GMM4"]
    assert config["budgets"] == ["B1", "B2", "B3", "B4"]
    assert config["streams"] == {"fit": "xpass", "nc2": "xpass-nc2"}
    assert config["nc2"]["models"] == [{"family": "IND", "K": 8}, {"family": "CYL", "K": 8}]
    assert config["nc2"]["replicates"] == 11 and real_controls.nc2_replicates == 11
    assert config["paths"]["models"] == "results/models/xpass"
    assert config["paths"]["class_data"] == "data/xpass"
    assert config["paths"]["logs"] == "data/logs/xpass"
    assert config["paths"]["manifest"] == "results/xpass/class_data.json"
    assert real_controls.jobs == 4
    # The K of the budgets are read from the budget file, not repeated in this config.
    assert real_controls.budgets == "configs/budgets.yaml"
    assert all(isinstance(name, str) for name in config["budgets"])


def test_config_with_other_classes_is_refused():
    config = load_config(CONFIGS / "xpass.yaml")
    config["classes"] = {"completed": 0, "failed": 1}
    with pytest.raises(ValueError, match="classes"):
        XPassControls.from_mapping(config)


def test_config_needs_at_least_one_replicate():
    config = load_config(CONFIGS / "xpass.yaml")
    config["nc2"]["replicates"] = 0
    with pytest.raises(ValueError, match="replicate"):
        XPassControls.from_mapping(config)


def test_plan_has_32_class_fits_and_4_of_the_label_shuffle(real_fits):
    budgets = load_config(CONFIGS / "budgets.yaml")["budgets"]
    real = [fit for fit in real_fits if not fit.group]
    control = [fit for fit in real_fits if fit.group == "nc2"]
    later = [fit for fit in real_fits if fit.group not in ("", "nc2")]
    assert len(real) == 32 and len(control) == 4 and len(later) == 40
    assert len({fit.label for fit in real_fits}) == 76
    wanted = {
        (family, int(budget["K"][family]), name)
        for budget in budgets.values()
        for family in ("IND", "CYL", "HIERF", "GMM4")
        for name in CLASS_LABELS
    }
    assert {(fit.family, fit.K, fit.class_name) for fit in real} == wanted
    assert {(fit.family, fit.K, fit.class_name) for fit in control} == {
        (family, 8, name) for family in ("IND", "CYL") for name in CLASS_LABELS
    }
    assert all(fit.group == "nc2" and fit.budget is None for fit in control)
    assert all(fit.replicate == 0 for fit in real + control)
    assert not any(fit.family == "HIERI" for fit in real_fits)
    # The replicates 1 to 10 of the label shuffle: the same four fits, each in its folder.
    for r in range(1, 11):
        members = [fit for fit in later if fit.replicate == r]
        assert [(fit.family, fit.K, fit.class_name) for fit in members] == [
            (fit.family, fit.K, fit.class_name) for fit in control
        ]
        assert all(fit.group == f"nc2/r{r}" and fit.budget is None for fit in members)


def test_the_first_36_fits_do_not_change_with_the_number_of_replicates(real_fits):
    config = load_config(CONFIGS / "xpass.yaml")
    config["nc2"]["replicates"] = 1
    single = planned_fits(XPassControls.from_mapping(config), load_config(CONFIGS / "budgets.yaml"))
    assert len(single) == 36 and single == real_fits[:36]
    assert [fit.stream_keys for fit in single if fit.group] == [
        (2301738751, 989355118),
        (2301738751, 2659951479),
        (2301738751, 989355118),
        (2301738751, 2659951479),
    ]


def test_plan_order(real_fits):
    order = [fit.budget or fit.group for fit in real_fits]
    budgets = ["B1"] * 8 + ["B2"] * 8 + ["nc2"] * 4 + ["B3"] * 8 + ["B4"] * 8
    # The replicates of the label shuffle come after everything else, one after the other.
    assert order == budgets + [f"nc2/r{r}" for r in range(1, 11) for _ in range(4)]
    assert [fit.label for fit in real_fits[:4]] == [
        "IND-6__completed",
        "IND-6__failed",
        "CYL-4__completed",
        "CYL-4__failed",
    ]
    assert [fit.label for fit in real_fits[16:20]] == [
        "nc2/IND-8__completed",
        "nc2/IND-8__failed",
        "nc2/CYL-8__completed",
        "nc2/CYL-8__failed",
    ]
    assert [fit.label for fit in real_fits[34:36]] == ["GMM4-38__completed", "GMM4-38__failed"]
    assert [fit.label for fit in real_fits[36:40]] == [
        "nc2/r1/IND-8__completed",
        "nc2/r1/IND-8__failed",
        "nc2/r1/CYL-8__completed",
        "nc2/r1/CYL-8__failed",
    ]
    assert real_fits[-1].label == "nc2/r10/CYL-8__failed"
    # Inside a family the number of components never goes down.
    for family in ("IND", "CYL", "HIERF", "GMM4"):
        ks = [fit.K for fit in real_fits if fit.family == family and not fit.group]
        assert ks == sorted(ks)


def test_stream_keys_of_the_fits(real_fits):
    for fit in real_fits:
        stream = "xpass-nc2" if fit.group else "xpass"
        assert fit.stream_keys == fit_stream_keys(stream, fit.class_name, fit.replicate)
        assert len(fit.stream_keys) == (3 if fit.replicate else 2)
    # Two classes of the real data and two of each of the 11 permutations: the permuted
    # classes have equal sizes, so equal keys would give equal subsamples and starts.
    assert len({fit.stream_keys for fit in real_fits}) == 2 + 2 * 11
    assert len({fit.stream_keys for fit in real_fits if fit.replicate}) == 20


def test_label_shuffle_goes_last_without_an_early_budget(real_controls):
    budgets = load_config(CONFIGS / "budgets.yaml")
    config = load_config(CONFIGS / "xpass.yaml")
    config["fits"]["nc2_after"] = []
    fits = planned_fits(XPassControls.from_mapping(config), budgets)
    assert [fit.group for fit in fits[:36]] == [""] * 32 + ["nc2"] * 4
    assert all(fit.replicate for fit in fits[36:]) and len(fits) == 76


def test_select_fits(real_fits):
    assert select_fits(real_fits) == real_fits
    assert [fit.label for fit in select_fits(real_fits, ["CYL-4"])] == [
        "CYL-4__completed",
        "CYL-4__failed",
    ]
    assert [fit.label for fit in select_fits(real_fits, ["CYL-8__failed"])] == ["CYL-8__failed"]
    assert [fit.label for fit in select_fits(real_fits, ["nc2/CYL-8"])] == [
        "nc2/CYL-8__completed",
        "nc2/CYL-8__failed",
    ]
    # The name of the control selects its first permutation only, as before.
    assert select_fits(real_fits, ["nc2"]) == real_fits[16:20]
    assert select_fits(real_fits, ["nc2-replicates"]) == real_fits[36:]
    assert [fit.label for fit in select_fits(real_fits, ["nc2/r3"])] == [
        "nc2/r3/IND-8__completed",
        "nc2/r3/IND-8__failed",
        "nc2/r3/CYL-8__completed",
        "nc2/r3/CYL-8__failed",
    ]
    assert [fit.label for fit in select_fits(real_fits, ["nc2/r10/CYL-8"])] == [
        "nc2/r10/CYL-8__completed",
        "nc2/r10/CYL-8__failed",
    ]
    assert [fit.label for fit in select_fits(real_fits, ["nc2/r2/IND-8__failed"])] == [
        "nc2/r2/IND-8__failed"
    ]
    assert len(select_fits(real_fits, ["nc2-replicates", "nc2"])) == 44
    assert len(select_fits(real_fits, ["nc2-replicates"], ["CYL"])) == 20
    # Queue order, not the order of the names.
    assert [fit.model for fit in select_fits(real_fits, ["GMM4-38", "IND-6"])] == [
        "IND-6",
        "IND-6",
        "GMM4-38",
        "GMM4-38",
    ]
    without = select_fits(real_fits, skip_families=["GMM4"])
    assert len(without) == 68 and not any(fit.family == "GMM4" for fit in without)
    assert select_fits(real_fits, ["GMM4-5"], ["GMM4"]) == []
    with pytest.raises(ValueError, match="no fit"):
        select_fits(real_fits, ["CYL-5"])
    with pytest.raises(ValueError, match="no fit"):
        select_fits(real_fits, ["nc2/r11"])
    with pytest.raises(ValueError, match="unknown family"):
        select_fits(real_fits, skip_families=["GMM"])


def test_estimated_minutes_scales_the_rows_of_each_run():
    reference = {
        "wall_seconds": 600.0,
        "short_runs": [{"iterations": 100, "n_points": 1000}] * 2,
        "final_runs": [{"iterations": 50, "n_points": 8000}],
    }
    # Old work 2 * 100 * 1000 + 50 * 8000 = 600,000 row iterations in 10 minutes.
    assert estimated_minutes(reference, 8000) == pytest.approx(10.0)
    assert estimated_minutes(reference, 4000) == pytest.approx(10.0 * 400_000 / 600_000)
    # A class smaller than the subsample: the search runs use all its rows.
    assert estimated_minutes(reference, 500) == pytest.approx(10.0 * 125_000 / 600_000)
    assert estimated_minutes(None, 100) is None
    assert estimated_minutes({"wall_seconds": 1.0}, 100) is None


# ----- queue on a small project folder -------------------------------------------------


def make_job(tmp_path, replicates=1):
    """A project folder with synthetic passes, small budgets and quick numerics."""
    root = tmp_path / "project"
    (root / "data").mkdir(parents=True)
    make_passes().to_parquet(root / "data" / "passes.parquet", index=False)
    (root / "configs").mkdir()
    numerics = load_config(CONFIGS / "numerics.yaml")
    numerics["em"]["min_effective_size"] = 5
    numerics["initialization"].update(
        subsample_size=80, n_short_runs=2, short_run_iterations=5, n_full_runs=2
    )
    (root / "configs" / "numerics.yaml").write_text(yaml.safe_dump(numerics))
    (root / "configs" / "experiment.yaml").write_text("master_seed: 11\n")
    budgets = {
        "budgets": {
            "B1": {"q": 23, "K": {"IND": 2, "CYL": 1}},
            "B2": {"q": 35, "K": {"IND": 3, "CYL": 2}},
        }
    }
    (root / "configs" / "budgets.yaml").write_text(yaml.safe_dump(budgets))
    config = load_config(CONFIGS / "xpass.yaml")
    config["paths"]["passes"] = "data/passes.parquet"
    config["families"] = ["IND", "CYL"]
    config["budgets"] = ["B2", "B1"]
    config["nc2"]["models"] = [{"family": "IND", "K": 2}]
    config["nc2"]["replicates"] = replicates
    config["fits"].update(jobs=1, nc2_after=["B1"])
    (root / "configs" / "xpass.yaml").write_text(yaml.safe_dump(config))
    return Job(controls=XPassControls.from_mapping(config), root=root, repo=ROOT)


@pytest.fixture
def job(tmp_path):
    """The label shuffle with its first permutation only, as it was before the replicates."""
    return make_job(tmp_path)


def with_replicates(job, replicates):
    """The same project folder with another number of permutations in the config."""
    file = job.root / "configs" / "xpass.yaml"
    config = load_config(file)
    config["nc2"]["replicates"] = replicates
    file.write_text(yaml.safe_dump(config))
    return Job(controls=XPassControls.from_mapping(config), root=job.root, repo=job.repo)


def fake_fit(job, statuses=None, flagged=(), fail=()):
    """A stand-in for the fit process: writes the two files of a fit, no fitting."""
    statuses = statuses or {}
    calls = []

    def execute(fit: ClassFit) -> int:
        calls.append(fit.label)
        if fit.label in fail:
            return 3
        status = statuses.get(fit.label, CONVERGED)
        model = job.model_file(fit)
        model.parent.mkdir(parents=True, exist_ok=True)
        report = {
            "model": fit.model,
            "status": status,
            "flagged": fit.label in flagged,
            "iterations": 17,
            "log_likelihood": -7.25,
            "controls_sha256": controls_sha256(fit_controls(fit.family, job.numerics)),
            "data": {"sha256": file_sha256(job.data_file(fit))},
            "master_seed": job.master_seed,
            "stream_keys": list(fit.stream_keys),
            "model_sha256": None,
        }
        if status != "numerical-failure":
            model.write_text(json.dumps({"fit": fit.label}))
            report["model_sha256"] = file_sha256(model)
        job.report_file(fit).write_text(json.dumps(report))
        return 1 if status == "numerical-failure" else 0

    return execute, calls


def test_queue_needs_the_class_data(job):
    with pytest.raises(StageError, match="prepare"):
        run_fits(job, job.fits(), execute=fake_fit(job)[0])


def test_prepare_is_kept_when_nothing_changed(job):
    assert stage_prepare(job) == "written"
    manifest = job.data_paths.manifest.read_text()
    assert stage_prepare(job) == "kept"
    assert stage_prepare(job, force=True) == "written"
    assert (
        json.loads(job.data_paths.manifest.read_text())["classes"]
        == (json.loads(manifest)["classes"])
    )


def test_queue_runs_every_missing_fit_once_and_resumes(job):
    stage_prepare(job)
    fits = job.fits()
    # Budgets by growing q (the config names B2 first), the label shuffle after B1.
    assert [fit.label for fit in fits] == [
        "IND-2__completed",
        "IND-2__failed",
        "CYL-1__completed",
        "CYL-1__failed",
        "nc2/IND-2__completed",
        "nc2/IND-2__failed",
        "IND-3__completed",
        "IND-3__failed",
        "CYL-2__completed",
        "CYL-2__failed",
    ]
    execute, calls = fake_fit(job)
    first = run_fits(job, fits[:3], execute=execute)
    assert [o.action for o in first] == [RAN] * 3 and calls == [f.label for f in fits[:3]]

    outcomes = run_fits(job, fits, execute=execute)
    assert [o.action for o in outcomes] == [SKIPPED] * 3 + [RAN] * 7
    assert calls == [fit.label for fit in fits]
    assert all(o.state == CONVERGED and o.iterations == 17 for o in outcomes)
    assert problems(outcomes) == []
    assert (job.root / "results/models/xpass/CYL-2__failed.json").exists()
    assert (job.root / "results/models/xpass/CYL-2__failed.fit.json").exists()
    assert (job.root / "results/models/xpass/nc2/IND-2__failed.fit.json").exists()

    again = run_fits(job, fits, execute=execute)
    assert [o.action for o in again] == [SKIPPED] * 10 and len(calls) == 10

    # One line per fit that ran, in the order of the runs.
    lines = (job.root / "data/logs/xpass/fits.log").read_text().splitlines()
    assert [line.split()[1] for line in lines] == [fit.label for fit in fits]
    assert all(
        "status=converged flagged=False iterations=17 log_likelihood=-7.250000 minutes=" in line
        for line in lines
    )


def test_a_fit_without_report_runs_again(job):
    stage_prepare(job)
    fits = job.fits()[:2]
    execute, calls = fake_fit(job)
    run_fits(job, fits, execute=execute)
    # A fit that was cut off after the model file and before the report.
    job.report_file(fits[1]).unlink()
    outcomes = run_fits(job, fits, execute=execute)
    assert [o.action for o in outcomes] == [SKIPPED, RAN]
    assert calls == [fits[0].label, fits[1].label, fits[1].label]


def test_bad_fits_are_reported_and_do_not_stop_the_queue(job, caplog):
    stage_prepare(job)
    fits = job.fits()[:5]
    labels = [fit.label for fit in fits]
    execute, calls = fake_fit(
        job,
        statuses={labels[0]: "max-iterations", labels[1]: "numerical-failure"},
        flagged=[labels[2]],
        fail=[labels[3]],
    )
    with caplog.at_level("WARNING", logger=xpass_fits.logger.name):
        outcomes = run_fits(job, fits, execute=execute)
    assert calls == labels
    assert [o.state for o in outcomes] == [
        "max-iterations",
        "numerical-failure",
        CONVERGED,
        ERROR,
        CONVERGED,
    ]
    assert outcomes[2].flagged is True and outcomes[3].returncode == 3
    assert len(problems(outcomes)) == 4
    assert sum("CHECK THIS FIT" in record.message for record in caplog.records) == 4
    lines = (job.root / "data/logs/xpass/fits.log").read_text().splitlines()
    assert len(lines) == 5
    assert "status=max-iterations" in lines[0] and "status=numerical-failure" in lines[1]
    assert "flagged=True" in lines[2]
    assert "status=error" in lines[3] and "returncode=3" in lines[3]

    # Same inputs: the two fits that did not converge are kept and named again, the fit
    # without report runs again.
    execute, calls = fake_fit(job)
    second = run_fits(job, fits, execute=execute)
    assert [o.action for o in second] == [KEPT, KEPT, SKIPPED, RAN, SKIPPED]
    assert calls == [labels[3]]
    assert [o.state for o in second][:2] == ["max-iterations", "numerical-failure"]
    assert len(problems(second)) == 3

    third = run_fits(job, fits, execute=execute, rerun_not_converged=True)
    assert [o.action for o in third] == [RAN, RAN, SKIPPED, SKIPPED, SKIPPED]
    assert all(o.state == CONVERGED for o in third)


def test_fits_made_with_other_inputs_are_stale(job):
    stage_prepare(job)
    fits = job.fits()[:4]
    execute, calls = fake_fit(job)
    run_fits(job, fits, execute=execute)
    manifest = xpass_fits.checked_manifest(job)

    # Other stream keys, another model file, other controls.
    report_file = job.report_file(fits[0])
    report = json.loads(report_file.read_text())
    report_file.write_text(json.dumps({**report, "stream_keys": [1, 2]}))
    job.model_file(fits[1]).write_text("changed")
    assert fit_state(job, fits[0], manifest) == STALE
    assert fit_state(job, fits[1], manifest) == STALE
    assert fit_state(job, fits[2], manifest) == CONVERGED

    outcomes = run_fits(job, fits, execute=execute)
    assert [o.action for o in outcomes] == [REFUSED, REFUSED, SKIPPED, SKIPPED]
    assert len(calls) == 4 and len(problems(outcomes)) == 2
    assert job.model_file(fits[1]).read_text() == "changed"

    replaced = run_fits(job, fits, execute=execute, overwrite_stale=True)
    assert [o.action for o in replaced] == [RAN, RAN, SKIPPED, SKIPPED]

    numerics_file = job.root / "configs" / "numerics.yaml"
    numerics = load_config(numerics_file)
    numerics["em"]["stop_tolerance"] = 1.0e-5
    numerics_file.write_text(yaml.safe_dump(numerics))
    assert all(fit_state(job, fit, manifest) == STALE for fit in fits)


# ----- replicates of the label shuffle -------------------------------------------------


def _stamps(job, fits):
    files = {job.data_file(fit) for fit in fits}
    return {str(file): (file.stat().st_mtime_ns, file_sha256(file)) for file in files}


def test_replicates_are_prepared_and_fitted_after_a_finished_queue(job):
    # The state before the replicates: one permutation, all fits converged.
    assert stage_prepare(job) == "written"
    first = job.fits()
    execute, calls = fake_fit(job)
    run_fits(job, first, execute=execute)
    manifest = json.loads(job.data_paths.manifest.read_text())
    reports = {fit.label: job.report_file(fit).read_text() for fit in first}
    stamps = _stamps(job, first)

    more = with_replicates(job, 3)
    fits = more.fits()
    assert fits[: len(first)] == first
    assert [fit.label for fit in fits[len(first) :]] == [
        "nc2/r1/IND-2__completed",
        "nc2/r1/IND-2__failed",
        "nc2/r2/IND-2__completed",
        "nc2/r2/IND-2__failed",
    ]
    # The fits that exist need no file of a replicate; the new ones need the stage "prepare".
    assert all(row.state == CONVERGED for row in xpass_fits.plan(more, first))
    with pytest.raises(StageError, match="prepare"):
        xpass_fits.plan(more, fits)
    with pytest.raises(StageError, match="prepare"):
        run_fits(more, select_fits(fits, ["nc2-replicates"]), execute=execute)

    assert stage_prepare(more) == "replicates written"
    assert _stamps(more, first) == stamps
    after = json.loads(more.data_paths.manifest.read_text())
    assert after["classes"] == manifest["classes"]
    assert {key: after["nc2"][key] for key in manifest["nc2"]} == manifest["nc2"]
    assert list(after["nc2"]["replicates"]) == ["1", "2"]
    assert stage_prepare(more) == "kept" and _stamps(more, first) == stamps

    rows = xpass_fits.plan(more, fits)
    assert [row.state for row in rows] == [CONVERGED] * len(first) + [""] * 4
    assert {row.n_rows for row in rows[-4:]} == {row.n_rows for row in rows[4:6]}

    outcomes = run_fits(more, select_fits(fits, ["nc2-replicates"]), execute=execute)
    assert [o.action for o in outcomes] == [RAN] * 4
    assert calls[-4:] == [fit.label for fit in fits[-4:]]
    for fit in fits[-4:]:
        report = json.loads(more.report_file(fit).read_text())
        assert report["stream_keys"] == list(fit.stream_keys) and len(fit.stream_keys) == 3
        assert report["data"]["sha256"] == file_sha256(more.data_file(fit))
        assert more.report_file(fit).parent == more.root / "results/models/xpass" / fit.group
    assert (more.root / "results/models/xpass/nc2/r2/IND-2__failed.json").exists()
    assert (more.root / "data/xpass/nc2/r2/train_failed.parquet").exists()
    # No fit that was there ran again or changed.
    assert [o.action for o in run_fits(more, fits, execute=execute)] == [SKIPPED] * len(fits)
    assert {fit.label: more.report_file(fit).read_text() for fit in first} == reports
    assert len(calls) == len(fits)


def test_fits_of_two_replicates_do_not_share_files_or_seeds(job):
    more = with_replicates(job, 4)
    stage_prepare(more)
    later = [fit for fit in more.fits() if fit.group]
    assert len(later) == 8
    assert len({more.data_file(fit) for fit in later}) == 8
    assert len({file_sha256(more.data_file(fit)) for fit in later}) == 8
    assert len({more.model_file(fit) for fit in later}) == 8
    assert len({more.log_file(fit) for fit in later}) == 8
    assert len({fit.stream_keys for fit in later}) == 8
    commands = [xpass_fits.fit_command(more, fit) for fit in later]
    for fit, command in zip(later, commands, strict=True):
        keys = command[command.index("--stream-keys") + 1 : command.index("--jobs")]
        assert keys == tuple(str(key) for key in fit.stream_keys)
        assert str(more.models_dir(fit.group)) in command


def test_a_fit_of_one_replicate_is_stale_in_the_folder_of_another(job):
    more = with_replicates(job, 3)
    stage_prepare(more)
    fits = [fit for fit in more.fits() if fit.replicate]
    execute, _ = fake_fit(more)
    run_fits(more, fits, execute=execute)
    manifest = xpass_fits.checked_manifest(more)
    one, other = fits[0], fits[2]
    assert (one.replicate, other.replicate, one.name) == (1, 2, other.name)
    for file in (more.model_file, more.report_file):
        file(other).write_text(file(one).read_text())
    assert fit_state(more, one, manifest) == CONVERGED
    assert fit_state(more, other, manifest) == STALE


# ----- the script ----------------------------------------------------------------------


def test_script_prepares_plans_and_fits_one_model(job, capsys):
    arguments = ["--config", str(job.root / "configs" / "xpass.yaml"), "--root", str(job.root)]
    assert script.main(["plan", *arguments]) == 2
    assert script.main(["prepare", *arguments]) == 0
    printed = capsys.readouterr().out
    assert "class data: written" in printed and "pi_completed" in printed

    assert script.main(["plan", *arguments]) == 0
    printed = capsys.readouterr().out
    assert printed.count("to fit") == 10 and "nc2/IND-2__failed" in printed

    assert script.main(["fit", *arguments, "--only", "IND-2"]) == 0
    printed = capsys.readouterr().out
    assert "IND-2__completed: converged (ran)" in printed
    assert "IND-2__failed: converged (ran)" in printed
    assert "CYL" not in printed and "nc2" not in printed

    manifest = json.loads((job.root / "results/xpass/class_data.json").read_text())
    for name in CLASS_LABELS:
        report = json.loads((job.root / f"results/models/xpass/IND-2__{name}.fit.json").read_text())
        assert report["status"] == CONVERGED and report["n_components"] == 2
        assert report["stream_keys"] == list(fit_stream_keys("xpass", name))
        assert report["data"]["sha256"] == manifest["classes"][name]["sha256"]
        assert report["data"]["n_passes"] == manifest["classes"][name]["n_passes"]
        assert report["master_seed"] == 11 and report["n_jobs"] == 1
        assert (job.root / f"results/models/xpass/IND-2__{name}.json").exists()
        assert (job.root / f"data/logs/xpass/fit_IND-2__{name}.log").exists()
    assert len((job.root / "data/logs/xpass/fits.log").read_text().splitlines()) == 2

    assert script.main(["fit", *arguments, "--only", "IND-2"]) == 0
    assert "IND-2__failed: converged (skipped)" in capsys.readouterr().out
    assert len((job.root / "data/logs/xpass/fits.log").read_text().splitlines()) == 2
    assert script.main(["plan", *arguments, "--only", "IND-2"]) == 0
    assert capsys.readouterr().out.count("converged") >= 2
    assert script.main(["fit", *arguments, "--only", "CYL-9"]) == 2


def test_script_with_replicates(job, capsys):
    more = with_replicates(job, 3)
    arguments = ["--config", str(more.root / "configs" / "xpass.yaml"), "--root", str(more.root)]
    assert script.main(["prepare", *arguments]) == 0
    printed = capsys.readouterr().out
    assert "class data: written" in printed
    assert "(nc2, failed)" in printed and "(nc2/r2, failed)" in printed
    assert script.main(["prepare", *arguments]) == 0
    assert "class data: kept" in capsys.readouterr().out

    assert script.main(["plan", *arguments]) == 0
    lines = capsys.readouterr().out.splitlines()
    listed = [line.split()[1] for line in lines[1:15]]
    assert listed[-4:] == [
        "nc2/r1/IND-2__completed",
        "nc2/r1/IND-2__failed",
        "nc2/r2/IND-2__completed",
        "nc2/r2/IND-2__failed",
    ]
    assert script.main(["plan", *arguments, "--only", "nc2-replicates"]) == 0
    printed = capsys.readouterr().out
    assert printed.count("to fit") == 4 and "nc2/r2/IND-2__failed" in printed
    assert "nc2/IND-2" not in printed

    assert script.main(["fit", *arguments, "--only", "nc2/r2"]) == 0
    printed = capsys.readouterr().out
    assert "nc2/r2/IND-2__completed: converged (ran)" in printed and "r1" not in printed
    for name in CLASS_LABELS:
        report = json.loads(
            (more.root / f"results/models/xpass/nc2/r2/IND-2__{name}.fit.json").read_text()
        )
        assert report["status"] == CONVERGED
        assert report["stream_keys"] == list(fit_stream_keys("xpass-nc2", name, 2))
        assert (more.root / f"data/logs/xpass/nc2/r2/fit_IND-2__{name}.log").exists()
