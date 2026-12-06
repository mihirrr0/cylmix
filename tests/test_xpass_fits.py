"""Queue of the class fits: plan, selection, resume rules, log, and one run of the script.

Also the queue of the seed replicates of SPEC section 7.5 (configs/xpass_seeds.yaml).
"""

import importlib.util
import json
import zlib
from pathlib import Path

import numpy as np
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
    SeedControls,
    StageError,
    XPassControls,
    estimated_minutes,
    fit_state,
    main_fit,
    planned_fits,
    problems,
    run_fits,
    seed_fits,
    select_fits,
    stage_prepare,
)
from cylmix.fitting import controls_sha256, fit_controls
from cylmix.provenance import file_sha256
from cylmix.seeds import SUBSAMPLE_STREAM, stream, subsample_rows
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


# ----- seed replicates (SPEC 7.5) ------------------------------------------------------


@pytest.fixture(scope="module")
def real_seeds():
    return SeedControls.from_yaml(CONFIGS / "xpass_seeds.yaml")


@pytest.fixture(scope="module")
def real_seed_fits(real_controls, real_seeds):
    return seed_fits(real_controls, real_seeds, load_config(CONFIGS / "budgets.yaml"))


def test_seed_config_values(real_seeds):
    config = load_config(CONFIGS / "xpass_seeds.yaml")["seeds"]
    assert config["stream"] == "xpass-seed" and config["replicates"] == [1, 2]
    assert config["families"] == ["IND", "CYL"]
    assert config["budgets"] == ["B1", "B2", "B3", "B4"]
    assert config["group"] == "seeds"
    assert config["order"] == ["budget", "replicate", "family", "class"]
    assert real_seeds.replicates == (1, 2) and real_seeds.stream == "xpass-seed"


def test_seed_plan_has_the_32_fits_in_queue_order(real_seed_fits):
    budgets = load_config(CONFIGS / "budgets.yaml")["budgets"]
    assert len(real_seed_fits) == 32 and len({fit.label for fit in real_seed_fits}) == 32
    # By growing budget; inside a budget r = 1 then r = 2, IND then CYL, completed then
    # failed.
    wanted = [
        (budget, r, family, int(budgets[budget]["K"][family]), name)
        for budget in ("B1", "B2", "B3", "B4")
        for r in (1, 2)
        for family in ("IND", "CYL")
        for name in ("completed", "failed")
    ]
    assert [
        (fit.budget, fit.replicate, fit.family, fit.K, fit.class_name) for fit in real_seed_fits
    ] == wanted
    assert [fit.label for fit in real_seed_fits[:5]] == [
        "seeds/r1/IND-6__completed",
        "seeds/r1/IND-6__failed",
        "seeds/r1/CYL-4__completed",
        "seeds/r1/CYL-4__failed",
        "seeds/r2/IND-6__completed",
    ]
    assert real_seed_fits[-1].label == "seeds/r2/CYL-32__failed"
    models = ["IND-6", "IND-12", "IND-24", "IND-48", "CYL-4", "CYL-8", "CYL-16", "CYL-32"]
    assert {fit.model for fit in real_seed_fits} == set(models)


def test_seed_outputs_are_under_the_seed_folders(real_controls, real_seeds, real_seed_fits):
    job = Job(controls=real_controls, root=ROOT, repo=ROOT, seeds=real_seeds)
    assert job.fits() == real_seed_fits
    for fit in real_seed_fits:
        folder = ROOT / "results/models/xpass/seeds" / f"r{fit.replicate}"
        assert job.model_file(fit) == folder / f"{fit.name}.json"
        assert job.report_file(fit) == folder / f"{fit.name}.fit.json"
        assert job.log_file(fit).is_relative_to(ROOT / "data/logs/xpass/seeds")
        # The original labels: the class file of the main fit, not one of the label shuffle.
        assert job.data_file(fit) == ROOT / f"data/xpass/train_{fit.class_name}.parquet"
        assert job.data_file(fit) == job.data_file(job.main_fit(fit))
    assert job.fit_log == ROOT / "data/logs/xpass/seeds/fits.log"
    # The main queue keeps its folders.
    main = Job(controls=real_controls, root=ROOT, repo=ROOT)
    assert main.fit_log == ROOT / "data/logs/xpass/fits.log"
    assert main.fits() == planned_fits(real_controls, load_config(CONFIGS / "budgets.yaml"))


def test_seed_stream_keys_differ_from_the_main_fit_and_the_other_replicate(
    real_controls, real_seed_fits
):
    master_seed = int(load_config(CONFIGS / "experiment.yaml")["master_seed"])
    for fit in real_seed_fits:
        crc = zlib.crc32
        assert fit.stream_keys == (
            crc(b"xpass-seed"),
            crc(fit.class_name.encode()),
            fit.replicate,
        )
        assert fit.stream_keys == fit_stream_keys("xpass-seed", fit.class_name, fit.replicate)
        main = main_fit(real_controls, fit)
        assert main.stream_keys == fit_stream_keys("xpass", fit.class_name)
        assert (main.label, main.group, main.K) == (fit.name, "", fit.K)
    # One key set per class and replicate; none is a key set of a main fit or of NC2.
    keys = {fit.stream_keys for fit in real_seed_fits}
    assert len(keys) == 4
    others = {fit.stream_keys for fit in planned_fits(real_controls, _budgets())}
    assert not keys & others
    # Different keys give different subsample rows of the class (here the failed class).
    rows = [
        subsample_rows(201_768, 100_000, stream(master_seed, SUBSAMPLE_STREAM, *key))
        for key in (
            fit_stream_keys("xpass", "failed"),
            fit_stream_keys("xpass-seed", "failed", 1),
            fit_stream_keys("xpass-seed", "failed", 2),
        )
    ]
    for one in range(3):
        for other in range(one + 1, 3):
            assert not np.array_equal(rows[one], rows[other])


def _budgets():
    return load_config(CONFIGS / "budgets.yaml")


def test_select_seed_fits(real_seed_fits):
    assert select_fits(real_seed_fits, ["seeds"]) == real_seed_fits
    assert len(select_fits(real_seed_fits, ["seeds/r2"])) == 16
    assert [fit.label for fit in select_fits(real_seed_fits, ["seeds/r2/CYL-32"])] == [
        "seeds/r2/CYL-32__completed",
        "seeds/r2/CYL-32__failed",
    ]
    assert len(select_fits(real_seed_fits, ["seeds"], ["CYL"])) == 16
    with pytest.raises(ValueError, match="no fit"):
        select_fits(real_seed_fits, ["seeds-replicates"])
    with pytest.raises(ValueError, match="no fit"):
        select_fits(real_seed_fits, ["IND-6"])


@pytest.mark.parametrize(
    ("key", "value", "message"),
    [
        ("stream", "xpass", "in use"),
        ("stream", "xpass-nc2", "in use"),
        ("group", "nc2", "label shuffle"),
        ("replicates", [0, 1], "r = 1"),
        ("replicates", [1, 1], "twice"),
        ("order", ["budget", "family", "class"], "order"),
        ("families", ["HIERI"], "main fits"),
        ("budgets", ["B5"], "main fits"),
    ],
)
def test_seed_config_errors(real_controls, key, value, message):
    config = load_config(CONFIGS / "xpass_seeds.yaml")
    config["seeds"][key] = value
    with pytest.raises(ValueError, match=message):
        seed_fits(real_controls, SeedControls.from_mapping(config), _budgets())


def seed_job(job, replicates=(1, 2)):
    """The project folder of ``job`` with a seed config for its two budgets."""
    file = job.root / "configs" / "xpass_seeds.yaml"
    config = load_config(CONFIGS / "xpass_seeds.yaml")
    config["seeds"].update(budgets=["B1", "B2"], replicates=list(replicates))
    file.write_text(yaml.safe_dump(config))
    return Job(
        controls=job.controls, root=job.root, repo=job.repo, seeds=SeedControls.from_yaml(file)
    )


def test_seed_queue_needs_the_main_fits_and_records_its_seeds(job):
    stage_prepare(job)
    seeds = seed_job(job)
    fits = seeds.fits()
    assert [fit.label for fit in fits[:4]] == [
        "seeds/r1/IND-2__completed",
        "seeds/r1/IND-2__failed",
        "seeds/r1/CYL-1__completed",
        "seeds/r1/CYL-1__failed",
    ]
    assert len(fits) == 16 and fits[-1].label == "seeds/r2/CYL-2__failed"
    execute, calls = fake_fit(seeds)
    with pytest.raises(StageError, match="main fit"):
        run_fits(seeds, fits, execute=execute)
    with pytest.raises(StageError, match="main fit"):
        xpass_fits.plan(seeds, fits)
    assert calls == []

    main = [fit for fit in job.fits() if not fit.group]
    run_fits(job, main, execute=fake_fit(job)[0])
    reports = {fit.label: job.report_file(fit).read_text() for fit in main}
    main_log = job.fit_log.read_text()
    rows = xpass_fits.plan(seeds, fits)
    assert [row.state for row in rows] == [""] * 16

    first = run_fits(seeds, fits[:3], execute=execute)
    assert [o.action for o in first] == [RAN] * 3
    outcomes = run_fits(seeds, fits, execute=execute)
    assert [o.action for o in outcomes] == [SKIPPED] * 3 + [RAN] * 13
    assert calls == [fit.label for fit in fits]
    assert all(o.state == CONVERGED for o in outcomes)
    assert [o.action for o in run_fits(seeds, fits, execute=execute)] == [SKIPPED] * 16

    manifest = json.loads(job.data_paths.manifest.read_text())
    for fit in fits:
        report_file = job.root / f"results/models/xpass/seeds/r{fit.replicate}/{fit.name}.fit.json"
        report = json.loads(report_file.read_text())
        main_report = json.loads(job.report_file(main_fit(job.controls, fit)).read_text())
        sha256 = manifest["classes"][fit.class_name]["sha256"]
        assert report["data"]["sha256"] == main_report["data"]["sha256"] == sha256
        assert report["stream_keys"] == list(
            fit_stream_keys("xpass-seed", fit.class_name, fit.replicate)
        )
        record = report["seed_replicate"]
        assert record["stream"] == "xpass-seed" and record["class"] == fit.class_name
        assert record["replicate"] == fit.replicate
        assert record["stream_keys"] == report["stream_keys"]
        assert record["entropy"] == 11 == report["master_seed"]
        assert record["subsample_spawn_key"] == [zlib.crc32(b"init-subsample"), *fit.stream_keys]
        assert record["data_file"] == f"data/xpass/train_{fit.class_name}.parquet"
        assert record["data_sha256"] == sha256 and record["same_data_as_main_fit"] is True
        assert record["main_fit"] == {
            "report": f"results/models/xpass/{fit.name}.fit.json",
            "stream": "xpass",
            "stream_keys": list(fit_stream_keys("xpass", fit.class_name)),
            "data_sha256": sha256,
        }
        assert fit_state(seeds, fit, manifest) == CONVERGED
    # One line per seed fit in its own log; the main fits and their log did not change.
    lines = (job.root / "data/logs/xpass/seeds/fits.log").read_text().splitlines()
    assert [line.split()[1] for line in lines] == [fit.label for fit in fits]
    assert {fit.label: job.report_file(fit).read_text() for fit in main} == reports
    assert job.fit_log.read_text() == main_log


def test_a_seed_fit_without_its_record_gets_it_on_a_restart(job):
    stage_prepare(job)
    run_fits(job, [fit for fit in job.fits() if not fit.group], execute=fake_fit(job)[0])
    seeds = seed_job(job, replicates=(1,))
    fit = seeds.fits()[0]
    execute, calls = fake_fit(seeds)
    run_fits(seeds, [fit], execute=execute)
    file = seeds.report_file(fit)
    report = json.loads(file.read_text())
    # A stop between the end of the fit process and the record.
    del report["seed_replicate"]
    file.write_text(json.dumps(report))
    outcome = run_fits(seeds, [fit], execute=execute)[0]
    assert outcome.action == SKIPPED and len(calls) == 1
    assert json.loads(file.read_text())["seed_replicate"]["replicate"] == 1


def test_seed_fits_need_main_fits_of_the_present_class_file(job):
    stage_prepare(job)
    main = [fit for fit in job.fits() if not fit.group]
    run_fits(job, main, execute=fake_fit(job)[0])
    seeds = seed_job(job)
    report_file = job.report_file(main[1])
    report = json.loads(report_file.read_text())
    report_file.write_text(json.dumps({**report, "data": {"sha256": "0" * 64}}))
    with pytest.raises(StageError, match=f"main fit {main[1].label} was made from another"):
        run_fits(seeds, seeds.fits(), execute=fake_fit(seeds)[0])
    # A main fit in the folder of a seed replicate has other stream keys: stale.
    seeds_fit = seeds.fits()[0]
    report_file.write_text(json.dumps(report))
    seeds.report_file(seeds_fit).parent.mkdir(parents=True)
    for file in (seeds.model_file, seeds.report_file):
        file(seeds_fit).write_text(file(main_fit(job.controls, seeds_fit)).read_text())
    manifest = xpass_fits.checked_manifest(seeds)
    assert fit_state(seeds, seeds_fit, manifest) == STALE


def test_script_fits_a_seed_replicate(job, capsys):
    seeds = seed_job(job, replicates=(1,))
    arguments = ["--config", str(job.root / "configs" / "xpass.yaml"), "--root", str(job.root)]
    seed_config = ["--seeds", str(job.root / "configs" / "xpass_seeds.yaml")]
    assert script.main(["prepare", *arguments]) == 0
    with pytest.raises(SystemExit):
        script.main(["prepare", *arguments, *seed_config])
    capsys.readouterr()
    assert script.main(["fit", *arguments, *seed_config, "--only", "seeds/r1/IND-2"]) == 2
    assert script.main(["fit", *arguments, "--only", "IND-2"]) == 0
    capsys.readouterr()

    # The other seed replicates have no main fits yet.
    assert script.main(["plan", *arguments, *seed_config]) == 2
    assert script.main(["plan", *arguments, *seed_config, "--only", "seeds/r1/IND-2"]) == 0
    printed = capsys.readouterr().out
    assert printed.count("to fit") == 2 and "seeds/r1/IND-2__failed" in printed
    assert script.main(["fit", *arguments, *seed_config, "--only", "seeds/r1/IND-2"]) == 0
    printed = capsys.readouterr().out
    assert "seeds/r1/IND-2__completed: converged (ran)" in printed
    assert "seeds/r1/IND-2__failed: converged (ran)" in printed
    for name in CLASS_LABELS:
        report = json.loads(
            (job.root / f"results/models/xpass/seeds/r1/IND-2__{name}.fit.json").read_text()
        )
        main = json.loads((job.root / f"results/models/xpass/IND-2__{name}.fit.json").read_text())
        assert report["status"] == CONVERGED
        assert report["stream_keys"] == list(fit_stream_keys("xpass-seed", name, 1))
        assert report["data"] == main["data"]
        assert report["seed_replicate"]["same_data_as_main_fit"] is True
        # Other seeds, same data: another subsample and other starts.
        assert report["search_log_likelihoods"] != main["search_log_likelihoods"]
        assert (job.root / f"data/logs/xpass/seeds/r1/fit_IND-2__{name}.log").exists()
    assert len((job.root / "data/logs/xpass/seeds/fits.log").read_text().splitlines()) == 2
    assert len((job.root / "data/logs/xpass/fits.log").read_text().splitlines()) == 2
    assert seeds.fit_log == job.root / "data/logs/xpass/seeds/fits.log"
