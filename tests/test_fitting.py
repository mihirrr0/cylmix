"""The fitting script: both result files, the report, the seeds and the split rule."""

import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

import cylmix.fitting as fitting
from cylmix.em import CONVERGED, NUMERICAL_FAILURE, NumericalFailure
from cylmix.fitting import FAMILIES, MODEL_COLUMNS, check_family, load_training_arrays
from cylmix.init import SUBSAMPLE_STREAM, subsample_rows
from cylmix.models import model_from_json
from cylmix.provenance import file_sha256, git_state
from cylmix.seeds import stream
from model_helpers import random_cyl

ROOT = Path(__file__).resolve().parents[1]
MASTER_SEED = 20261115
N_TRAIN = 6000
N_OTHER = {"val": 400, "test": 300, "external": 200}
SUBSAMPLE = 2500
REPORT_FIELDS = {
    "model",
    "family",
    "n_components",
    "n_params",
    "status",
    "flagged",
    "iterations",
    "n_reinitializations",
    "n_prior_reinitializations",
    "safeguards",
    "safeguards_final",
    "log_likelihood",
    "final_log_likelihoods",
    "final_log_likelihood_range",
    "final_runs",
    "short_runs",
    "trace",
    "wall_seconds",
    "seconds_per_iteration",
    "model_file",
    "model_sha256",
    "data",
    "master_seed",
    "stream_keys",
    "n_jobs",
    "config",
    "git_commit",
    "git_dirty",
    "git_untracked_code",
}


def _load_script():
    spec = importlib.util.spec_from_file_location("fit_script", ROOT / "scripts" / "03_fit.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


fit_script = _load_script()


def _git(repo, *arguments):
    # No hooks, no signing and no identity from the machine: the commit is self-contained.
    options = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    options += ["-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null"]
    done = subprocess.run(
        ["git", "-C", str(repo), *options, *arguments], check=True, capture_output=True, text=True
    )
    return done.stdout.strip()


@pytest.fixture(scope="module")
def workspace(tmp_path_factory):
    """Synthetic passes of a 3-component model, a small numerics config and a git repository."""
    tmp_path = tmp_path_factory.mktemp("fitting")
    rng = np.random.default_rng(5)
    truth = random_cyl(rng, 3, spread=2.0)
    n = N_TRAIN + sum(N_OTHER.values())
    z, theta, _ = truth.sample(n, rng)
    split = np.concatenate(
        [np.full(N_TRAIN, "train"), *(np.full(size, name) for name, size in N_OTHER.items())]
    )
    # The rows of one split are not next to each other in the file.
    split = rng.permutation(split)
    # A fit that reads a row outside the training split stops: its values are not finite.
    theta = np.where(split == "train", theta, np.nan)
    frame = pd.DataFrame(
        {
            "match_id": np.arange(n) // 100,
            "competition_id": 2,
            "s_x": z[:, 0],
            "s_y": z[:, 1],
            "ell": z[:, 2],
            "theta": theta,
            "split": split,
        }
    )
    passes = tmp_path / "passes.parquet"
    frame.to_parquet(passes, index=False)

    with (ROOT / "configs" / "numerics.yaml").open() as f:
        numerics = yaml.safe_load(f)
    numerics["em"]["min_effective_size"] = 20
    numerics["initialization"].update(
        subsample_size=SUBSAMPLE, n_short_runs=4, short_run_iterations=5, n_full_runs=3
    )
    numerics_file = tmp_path / "numerics.yaml"
    numerics_file.write_text(yaml.safe_dump(numerics))

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "code.txt").write_text("version 1\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "code.txt")
    _git(repo, "commit", "-q", "-m", "first")

    def run(family, k, out, *extra, numerics_path=numerics_file):
        arguments = [family, str(k), str(passes), str(tmp_path / out)]
        arguments += ["--numerics", str(numerics_path), "--repo", str(repo), "--jobs", "1"]
        return fit_script.main([*arguments, *extra])

    def report(out, name):
        return json.loads((tmp_path / out / f"{name}.fit.json").read_text())

    return {
        "run": run,
        "report": report,
        "frame": frame,
        "passes": passes,
        "numerics": numerics,
        "repo": repo,
        "tmp": tmp_path,
    }


@pytest.fixture(scope="module")
def first_fits(workspace):
    """IND-3 and CYL-3 with the default seed and no stream keys."""
    codes = {family: workspace["run"](family, 3, "first") for family in ("IND", "CYL")}
    return codes, {family: workspace["report"]("first", f"{family}-3") for family in codes}


@pytest.mark.parametrize("family", ["IND", "CYL"])
def test_fit_writes_the_model_and_the_report(workspace, first_fits, family):
    codes, reports = first_fits
    report = reports[family]
    folder = workspace["tmp"] / "first"
    assert codes[family] == 0
    assert sorted(path.name for path in folder.glob(f"{family}-3*")) == [
        f"{family}-3.fit.json",
        f"{family}-3.json",
    ]
    assert set(report) >= REPORT_FIELDS
    assert report["model"] == f"{family}-3" and report["family"] == family
    assert report["status"] == CONVERGED and report["n_components"] == 3
    assert report["master_seed"] == MASTER_SEED and report["stream_keys"] == []
    assert report["data"] == {
        "file": str(workspace["passes"]),
        "sha256": file_sha256(workspace["passes"]),
        "split": "train",
        "n_passes": N_TRAIN,
        "columns": list(MODEL_COLUMNS),
    }
    assert report["git_commit"] == _git(workspace["repo"], "rev-parse", "HEAD")
    assert report["git_dirty"] is False and report["git_untracked_code"] == []
    assert report["config"]["em"] == workspace["numerics"]["em"]
    assert report["config"]["initialization"] == workspace["numerics"]["initialization"]

    model_file = folder / f"{family}-3.json"
    model = model_from_json(model_file.read_text())
    assert model.family == family and model.K == 3 and model.n_params == report["n_params"]
    assert report["model_sha256"] == file_sha256(model_file)
    # The reported value is the mean training log-likelihood of the stored model.
    train = workspace["frame"][workspace["frame"]["split"] == "train"]
    z = train[["s_x", "s_y", "ell"]].to_numpy()
    mean = float(model.log_prob(z, train["theta"].to_numpy()).mean())
    assert report["log_likelihood"] == pytest.approx(mean, abs=1e-9)


@pytest.mark.parametrize("family", ["IND", "CYL"])
def test_report_holds_all_final_runs_and_their_range(first_fits, family):
    report = first_fits[1][family]
    values = report["final_log_likelihoods"]
    assert len(values) == 3 and len(report["final_runs"]) == 3 and len(report["short_runs"]) == 4
    assert values == [run["log_likelihood"] for run in report["final_runs"]]
    assert report["log_likelihood"] == max(values)
    assert report["final_runs"][report["kept_final_run"]]["log_likelihood"] == max(values)
    assert report["final_log_likelihood_range"] == pytest.approx(max(values) - min(values))
    assert all(run["n_points"] == N_TRAIN for run in report["final_runs"])
    assert all(run["n_points"] == SUBSAMPLE for run in report["short_runs"])
    assert all(run["seed"]["stage"] == "short" for run in report["short_runs"])
    assert len(report["trace"]) == report["iterations"] + 1
    work = sum(run["iterations"] for run in report["final_runs"]) + sum(
        run["iterations"] for run in report["short_runs"]
    ) * (SUBSAMPLE / N_TRAIN)
    assert report["effective_iterations"] == pytest.approx(work)
    assert report["seconds_per_iteration"] == pytest.approx(report["wall_seconds"] / work)


@pytest.mark.parametrize("family", ["IND", "CYL"])
def test_same_seed_gives_the_same_model_file(workspace, first_fits, family):
    assert workspace["run"](family, 3, "again", "--seed", str(MASTER_SEED)) == 0
    first = (workspace["tmp"] / "first" / f"{family}-3.json").read_bytes()
    assert (workspace["tmp"] / "again" / f"{family}-3.json").read_bytes() == first
    assert workspace["run"](family, 3, "other_seed", "--seed", "7") == 0
    assert (workspace["tmp"] / "other_seed" / f"{family}-3.json").read_bytes() != first
    assert workspace["report"]("other_seed", f"{family}-3")["master_seed"] == 7


def test_stream_keys_change_the_subsample_and_are_recorded(workspace, first_fits):
    run, report = workspace["run"], workspace["report"]
    assert run("CYL", 3, "keys", "--stream-keys", "4", "1", "--name", "a") == 0
    assert run("CYL", 3, "keys", "--stream-keys", "4", "2", "--name", "b") == 0
    a, b, plain = report("keys", "a"), report("keys", "b"), first_fits[1]["CYL"]
    assert a["stream_keys"] == [4, 1] and b["stream_keys"] == [4, 2]
    assert a["final_runs"][0]["seed"]["stream_keys"] == [4, 1]
    assert a["model_file"].endswith("a.json") and (workspace["tmp"] / "keys" / "b.json").exists()
    # The short runs are scored on the subsample, so other rows give other values.
    short = [[r["log_likelihood"] for r in fit["short_runs"]] for fit in (plain, a, b)]
    assert short[0] != short[1] and short[1] != short[2] and short[0] != short[2]
    rows = [
        subsample_rows(N_TRAIN, SUBSAMPLE, stream(MASTER_SEED, SUBSAMPLE_STREAM, *keys))
        for keys in ((), (4, 1), (4, 2))
    ]
    assert not np.array_equal(rows[0], rows[1]) and not np.array_equal(rows[1], rows[2])


@pytest.mark.parametrize("split", ["val", "test", "external", "all"])
def test_fit_refuses_every_split_but_train(workspace, split):
    with pytest.raises(SystemExit) as stop:
        workspace["run"]("CYL", 3, "refused", "--split", split)
    assert stop.value.code != 0
    assert not (workspace["tmp"] / "refused").exists()
    with pytest.raises(ValueError, match="training|train"):
        load_training_arrays(workspace["passes"], split)


def test_only_training_rows_are_read(workspace):
    z, theta = load_training_arrays(workspace["passes"])
    train = workspace["frame"][workspace["frame"]["split"] == "train"]
    assert z.shape == (N_TRAIN, 3) and theta.shape == (N_TRAIN,)
    np.testing.assert_array_equal(z, train[["s_x", "s_y", "ell"]].to_numpy())
    np.testing.assert_array_equal(theta, train["theta"].to_numpy())
    assert np.all(np.isfinite(theta))


def test_numerical_failure_is_reported_and_sets_the_exit_code(workspace):
    numerics = json.loads(json.dumps(workspace["numerics"]))
    # No component can reach this size, so no run leaves a usable model.
    numerics["em"]["min_effective_size"] = 10 * N_TRAIN
    numerics_file = workspace["tmp"] / "numerics_failure.yaml"
    numerics_file.write_text(yaml.safe_dump(numerics))
    assert workspace["run"]("CYL", 3, "failed", numerics_path=numerics_file) == 1
    report = workspace["report"]("failed", "CYL-3")
    assert report["status"] == NUMERICAL_FAILURE and report["flagged"] is True
    assert report["error"]
    assert report["n_final_runs_failed"] == 3
    assert report["data"]["n_passes"] == N_TRAIN and report["git_commit"]
    # The best admissible iterate of the failed runs is stored, with the flag.
    model = model_from_json((workspace["tmp"] / "failed" / "CYL-3.json").read_text())
    assert model.K == 3 and report["model_sha256"]


def test_failure_without_a_model_still_writes_the_report(workspace, monkeypatch):
    def no_model(*arguments, **options):
        raise NumericalFailure("all 4 short runs of CYL-3 failed")

    monkeypatch.setattr(fitting, "fit_family", no_model)
    assert workspace["run"]("CYL", 3, "no_model") == 1
    report = workspace["report"]("no_model", "CYL-3")
    assert report["status"] == NUMERICAL_FAILURE and report["flagged"] is True
    assert report["error"] == "all 4 short runs of CYL-3 failed"
    assert report["model_file"] is None and report["model_sha256"] is None
    assert report["data"]["n_passes"] == N_TRAIN and report["master_seed"] == MASTER_SEED
    assert [path.name for path in (workspace["tmp"] / "no_model").iterdir()] == ["CYL-3.fit.json"]


def test_gmm4_goes_through_its_own_fit(workspace):
    assert workspace["run"]("GMM4", 2, "gmm4") == 0
    report = workspace["report"]("gmm4", "GMM4-2")
    assert report["family"] == "GMM4" and report["status"] == CONVERGED
    # The start rule of the other families: search runs on the subsample, then final runs.
    start = workspace["numerics"]["initialization"]
    assert len(report["short_runs"]) == start["n_short_runs"]
    assert len(report["final_runs"]) == start["n_full_runs"]
    assert {run["n_points"] for run in report["short_runs"]} == {start["subsample_size"]}
    assert {run["n_points"] for run in report["final_runs"]} == {N_TRAIN}
    assert report["search_log_likelihoods"] == [
        run["log_likelihood"] for run in report["short_runs"]
    ]
    assert report["config"]["gmm4"] == workspace["numerics"]["gmm4"]
    assert report["config"]["initialization"] == start
    model = model_from_json((workspace["tmp"] / "gmm4" / "GMM4-2.json").read_text())
    assert model.family == "GMM4" and model.K == 2


def test_time_only_prints_an_estimate_and_writes_nothing(workspace, capsys):
    assert workspace["run"]("CYL", 3, "timing", "--time-only", "3") == 0
    timing = json.loads(capsys.readouterr().out)
    assert timing["model"] == "CYL-3" and timing["n_passes"] == N_TRAIN
    assert 1 <= timing["iterations_measured"] <= 3
    assert timing["seconds_per_iteration"] > 0
    assert timing["worst_case_seconds"] > 3000 * timing["seconds_per_iteration"]
    assert not (workspace["tmp"] / "timing").exists()


def test_family_names():
    assert FAMILIES == ("IND", "CYL", "HIERF", "HIERI", "GMM4")
    with pytest.raises(ValueError, match="unknown family"):
        check_family("HIER")


def test_git_state_sees_changed_and_untracked_code(tmp_path):
    repo = tmp_path / "repo"
    (repo / "src").mkdir(parents=True)
    (repo / "src" / "a.py").write_text("a = 1\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "src/a.py")
    _git(repo, "commit", "-q", "-m", "first")
    clean = git_state(repo)
    assert clean == {
        "git_commit": _git(repo, "rev-parse", "HEAD"),
        "git_dirty": False,
        "git_untracked_code": [],
    }
    (repo / "src" / "b.py").write_text("b = 1\n")
    (repo / "notes.txt").write_text("not code\n")
    assert git_state(repo) == {**clean, "git_untracked_code": ["src/b.py"]}
    (repo / "src" / "a.py").write_text("a = 2\n")
    assert git_state(repo) == {**clean, "git_dirty": True, "git_untracked_code": ["src/b.py"]}
