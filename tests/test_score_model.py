"""The scoring script: outputs, the lock of the test splits and the access log."""

import csv
import hashlib
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from cylmix.data import LockedSplitError
from cylmix.models import GMM4
from cylmix.pitch import r_max
from cylmix.scoring import GMM4_SCORE_COLUMNS, SCORE_COLUMNS, p_feasible_mc, quadrature_check
from cylmix.seeds import stream
from model_helpers import random_cyl, random_gmm4

ROOT = Path(__file__).resolve().parents[1]
SPLIT_SIZES = {"train": 10, "val": 30, "test": 12, "external": 8}
MC_SAMPLES = 20_000
MC_BLOCK = 10_000
CHECK_PASSES = 20


def _load_script():
    spec = importlib.util.spec_from_file_location(
        "score_model", ROOT / "scripts" / "score_model.py"
    )
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


score_model = _load_script()


def _git(repo, *arguments):
    # No hooks, no signing and no identity from the machine: the commit is self-contained.
    options = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    options += ["-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null"]
    done = subprocess.run(
        ["git", "-C", str(repo), *options, *arguments], check=True, capture_output=True, text=True
    )
    return done.stdout.strip()


@pytest.fixture
def workspace(tmp_path):
    """Synthetic passes, a model file, a small config and a clean git repository."""
    rng = np.random.default_rng(0)
    n = sum(SPLIT_SIZES.values())
    s = np.column_stack([rng.uniform(5, 100, n), rng.uniform(5, 63, n)])
    theta = rng.uniform(-np.pi, np.pi, n)
    ell = rng.uniform(0.0, 1.0, n) * np.log(r_max(s, theta))
    split = np.concatenate([np.full(size, name) for name, size in SPLIT_SIZES.items()])
    # The rows of one split are not next to each other in the file.
    split = rng.permutation(split)
    frame = pd.DataFrame(
        {
            "event_id": [f"event-{i}" for i in range(n)],
            "match_id": np.arange(n) // 5,
            "competition_id": np.where(split == "external", 9, 2),
            "s_x": s[:, 0],
            "s_y": s[:, 1],
            "ell": ell,
            "theta": theta,
            "r": np.exp(ell),
            "split": split,
        }
    )
    passes = tmp_path / "passes.parquet"
    frame.to_parquet(passes, index=False)

    model = random_cyl(np.random.default_rng(1), 3, spread=1.5)
    model_file = tmp_path / "CYL-3.json"
    model_file.write_text(model.to_json())

    with (ROOT / "configs" / "numerics.yaml").open() as f:
        numerics = yaml.safe_load(f)
    numerics["scoring"]["feasible_mc_samples"] = MC_SAMPLES
    numerics["scoring"]["feasible_mc_block"] = MC_BLOCK
    numerics["scoring"]["quadrature_check_passes"] = CHECK_PASSES
    numerics_file = tmp_path / "numerics.yaml"
    numerics_file.write_text(yaml.safe_dump(numerics))

    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "code.txt").write_text("version 1\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "code.txt")
    _git(repo, "commit", "-q", "-m", "first")

    def run(*extra, model_path=model_file):
        arguments = [
            str(model_path),
            "--passes",
            str(passes),
            "--scores-dir",
            str(tmp_path / "scores"),
            "--results-dir",
            str(tmp_path / "results"),
            "--access-log",
            str(tmp_path / "access_log.csv"),
            "--numerics",
            str(numerics_file),
            "--repo",
            str(repo),
            "--jobs",
            "1",
            *extra,
        ]
        score_model.main(arguments)

    return {
        "run": run,
        "frame": frame,
        "model": model,
        "model_file": model_file,
        "repo": repo,
        "tmp": tmp_path,
    }


def _outputs(tmp_path):
    files = [*tmp_path.glob("scores/*"), *tmp_path.glob("results/*")]
    return sorted(path.name for path in files)


def test_validation_run_writes_scores_and_summary(workspace, capsys):
    workspace["run"]("--split", "val")
    assert "quadrature check FAILED" not in capsys.readouterr().err
    tmp = workspace["tmp"]
    assert _outputs(tmp) == ["CYL-3__val.json", "CYL-3__val.parquet"]
    assert not (tmp / "access_log.csv").exists()

    expected_rows = workspace["frame"].query("split == 'val'")
    scores = pd.read_parquet(tmp / "scores" / "CYL-3__val.parquet")
    assert list(scores.columns) == ["event_id", "match_id", "competition_id", *SCORE_COLUMNS]
    assert list(scores["event_id"]) == list(expected_rows["event_id"])
    assert list(scores["match_id"]) == list(expected_rows["match_id"])
    assert scores["feasible"].dtype == bool and scores["feasible"].all()
    assert np.all(np.isfinite(scores[list(SCORE_COLUMNS)].to_numpy(dtype=float)))
    np.testing.assert_allclose(
        scores["A"] + scores["D"] + scores["L"], scores["J"], rtol=0, atol=1e-9
    )

    summary = json.loads((tmp / "results" / "CYL-3__val.json").read_text())
    assert summary["model"] == "CYL-3" and summary["family"] == "CYL"
    assert summary["n_components"] == 3 and summary["n_params"] == workspace["model"].n_params
    assert summary["split"] == "val" and summary["final"] is False
    assert summary["n_passes"] == SPLIT_SIZES["val"] and summary["n_infeasible"] == 0
    assert summary["master_seed"] == 20261115
    assert summary["config"]["scoring"] == {
        "theta_nodes": 720,
        "panel_nodes": 180,
        "feasible_mc_samples": MC_SAMPLES,
        "feasible_mc_block": MC_BLOCK,
        "chunk_rows": 16,
        "feasible_tolerance_m": 1e-9,
        "quadrature_check_passes": CHECK_PASSES,
        "log_g_tolerance": 1e-9,
        "quadrature_check_tolerance": 1e-6,
    }
    # The quadrature check ran on a fixed sample of the passes of the split.
    check = summary["quadrature_check"]
    assert set(check) == {
        "seed_stream",
        "n_starts",
        "log_p_s_max_change",
        "log_p_s_mean_change",
        "log_G_max_change",
        "log_G_mean_change",
        "tolerance",
        "n_log_G_above_tolerance",
        "log_p_s_converged",
        "log_G_converged",
        "log_G_at_most_zero",
        "ok",
    }
    assert check["ok"] is True and check["tolerance"] == 1e-6
    assert check["log_p_s_converged"] is True and check["log_G_converged"] is True
    assert check["log_G_at_most_zero"] is True
    assert check["n_starts"] == CHECK_PASSES and check["n_log_G_above_tolerance"] == 0
    assert 0.0 <= check["log_p_s_mean_change"] <= check["log_p_s_max_change"] < 1e-9
    assert 0.0 <= check["log_G_mean_change"] <= check["log_G_max_change"] < 1e-9
    rows = np.sort(
        np.random.default_rng(stream(20261115, "quadrature-check")).choice(
            SPLIT_SIZES["val"], size=CHECK_PASSES, replace=False
        )
    )
    expected = quadrature_check(workspace["model"], expected_rows[["s_x", "s_y"]].to_numpy()[rows])
    assert check["log_G_max_change"] == pytest.approx(expected["log_G_max_change"], abs=1e-15)
    model_bytes = workspace["model_file"].read_bytes()
    assert summary["model_sha256"] == hashlib.sha256(model_bytes).hexdigest()
    assert summary["git_commit"] == _git(workspace["repo"], "rev-parse", "HEAD")
    assert summary["git_dirty"] is False
    estimate, error = p_feasible_mc(workspace["model"], MC_SAMPLES, 20261115, block=MC_BLOCK)
    assert summary["p_feasible"] == {
        "estimate": estimate,
        "standard_error": error,
        "n_samples": MC_SAMPLES,
    }
    assert set(summary["mean"]) == set(SCORE_COLUMNS) == set(summary["non_finite"])
    for name in SCORE_COLUMNS:
        assert summary["mean"][name] == pytest.approx(scores[name].mean(), rel=1e-12)
        assert summary["non_finite"][name] == 0
    np.testing.assert_allclose(scores["J_B"], scores["J"] - np.log(estimate), rtol=0, atol=1e-12)
    assert summary["leak"]["leak_total"] == pytest.approx(1.0 - estimate)
    assert summary["leak"]["leak_given_start"] == pytest.approx(
        np.mean(1.0 - np.exp(scores["log_G"]))
    )
    assert summary["scores_file"].endswith("CYL-3__val.parquet")


@pytest.mark.parametrize("split", ["test", "external"])
def test_locked_splits_are_refused_without_final(workspace, split):
    with pytest.raises(LockedSplitError, match="locked"):
        workspace["run"]("--split", split)
    assert _outputs(workspace["tmp"]) == []
    assert not (workspace["tmp"] / "access_log.csv").exists()


def test_unknown_split_is_refused(workspace):
    with pytest.raises(ValueError, match="unknown split"):
        workspace["run"]("--split", "all")
    assert _outputs(workspace["tmp"]) == []


def test_final_run_logs_each_access(workspace):
    tmp = workspace["tmp"]
    workspace["run"]("--split", "test", "--final")
    workspace["run"]("--split", "external", "--final", "--name", "external-run")
    assert _outputs(tmp) == [
        "CYL-3__test.json",
        "CYL-3__test.parquet",
        "external-run.json",
        "external-run.parquet",
    ]
    with (tmp / "access_log.csv").open(newline="") as f:
        rows = list(csv.DictReader(f))
    assert len(rows) == 2
    assert list(rows[0]) == [
        "utc_time",
        "split",
        "model_file",
        "model_sha256",
        "git_commit",
        "n_passes",
        "output",
    ]
    commit = _git(workspace["repo"], "rev-parse", "HEAD")
    sha256 = hashlib.sha256(workspace["model_file"].read_bytes()).hexdigest()
    for row, split, output in zip(
        rows, ["test", "external"], ["CYL-3__test.json", "external-run.json"], strict=True
    ):
        assert row["split"] == split
        assert row["n_passes"] == str(SPLIT_SIZES[split])
        assert row["model_sha256"] == sha256 and row["git_commit"] == commit
        assert row["model_file"].endswith("CYL-3.json") and row["output"].endswith(output)
        assert row["utc_time"].endswith("+00:00")
    summary = json.loads((tmp / "results" / "CYL-3__test.json").read_text())
    assert summary["final"] is True and summary["n_passes"] == SPLIT_SIZES["test"]
    scores = pd.read_parquet(tmp / "scores" / "external-run.parquet")
    assert set(scores["competition_id"]) == {9} and len(scores) == SPLIT_SIZES["external"]


def test_final_run_refuses_a_dirty_tree(workspace):
    repo, tmp = workspace["repo"], workspace["tmp"]
    # A file that git does not track is not a change of the code.
    (repo / "notes.txt").write_text("scratch\n")
    workspace["run"]("--split", "val", "--final")
    assert _outputs(tmp) == ["CYL-3__val.json", "CYL-3__val.parquet"]
    assert not (tmp / "access_log.csv").exists()

    (repo / "code.txt").write_text("version 2\n")
    with pytest.raises(SystemExit, match="clean git tree"):
        workspace["run"]("--split", "test", "--final")
    assert _outputs(tmp) == ["CYL-3__val.json", "CYL-3__val.parquet"]
    assert not (tmp / "access_log.csv").exists()
    # Without --final a dirty tree is allowed and recorded.
    workspace["run"]("--split", "train")
    summary = json.loads((tmp / "results" / "CYL-3__train.json").read_text())
    assert summary["git_dirty"] is True and summary["n_passes"] == SPLIT_SIZES["train"]


def test_gmm4_summary_has_its_own_columns(workspace):
    model_file = workspace["tmp"] / "GMM4-3.json"
    model_file.write_text(random_gmm4(np.random.default_rng(2), 3, spread=12.0).to_json())
    workspace["run"]("--split", "val", model_path=model_file)
    summary = json.loads((workspace["tmp"] / "results" / "GMM4-3__val.json").read_text())
    assert summary["model"] == "GMM4-3"
    assert set(summary["mean"]) == set(GMM4_SCORE_COLUMNS)
    # p(s) of GMM4 is a closed form: no node rule to check.
    assert summary["quadrature_check"]["log_p_s_max_change"] is None
    assert summary["quadrature_check"]["log_G_max_change"] < 1e-9
    scores = pd.read_parquet(workspace["tmp"] / "scores" / "GMM4-3__val.parquet")
    assert list(scores.columns) == ["event_id", "match_id", "competition_id", *GMM4_SCORE_COLUMNS]


def test_failed_quadrature_check_warns_and_still_writes(workspace, capsys):
    # A GMM4 component with the end point within 2 cm of start + (12, 5): the forecast
    # is far narrower in the direction than the nodes of G(s).
    cov = np.empty((1, 4, 4))
    cov[0, :2, :2] = cov[0, :2, 2:] = cov[0, 2:, :2] = np.diag([300.0, 200.0])
    cov[0, 2:, 2:] = cov[0, :2, :2] + 0.02**2 * np.eye(2)
    tight = GMM4(np.array([1.0]), np.array([[50.0, 34.0, 62.0, 39.0]]), cov)
    model_file = workspace["tmp"] / "GMM4-tight.json"
    model_file.write_text(tight.to_json())
    workspace["run"]("--split", "val", model_path=model_file)
    error = capsys.readouterr().err
    warning = [line for line in error.splitlines() if "quadrature check FAILED" in line]
    assert len(warning) == 1 and warning[0].startswith("WARNING: ")
    assert "GMM4-1 on val" in warning[0] and "not reliable" in warning[0]
    # The outputs are written, and the summary holds the verdict.
    assert _outputs(workspace["tmp"]) == ["GMM4-tight__val.json", "GMM4-tight__val.parquet"]
    summary = json.loads((workspace["tmp"] / "results" / "GMM4-tight__val.json").read_text())
    check = summary["quadrature_check"]
    assert check["ok"] is False and check["log_G_converged"] is False
    assert check["log_p_s_converged"] is True and check["log_G_max_change"] > 1e-6
    scores = pd.read_parquet(workspace["tmp"] / "scores" / "GMM4-tight__val.parquet")
    above = int((scores["log_G"] > 1e-9).sum())
    assert check["n_log_G_above_tolerance"] == above
    assert check["log_G_at_most_zero"] is (above == 0)
