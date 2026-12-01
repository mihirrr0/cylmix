"""The completion-forecast script: the stages on synthetic passes, and the test lock."""

import csv
import dataclasses
import gzip
import importlib.util
import itertools
import json
import subprocess
import zlib
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy import stats
from sklearn.metrics import brier_score_loss, log_loss, roc_auc_score

from cylmix.data import LockedSplitError
from cylmix.decision import destination, xpass_eval, xpass_fits, xpass_metrics, xpass_tables
from cylmix.decision.xpass import completion_probability, load_class_models
from cylmix.decision.xpass_references import load_reference, raw_inputs
from cylmix.fitting import controls_sha256, fit_controls
from cylmix.provenance import file_sha256
from cylmix.stats import paired_bootstrap
from model_helpers import random_cyl, random_gmm4, random_ind

ROOT = Path(__file__).resolve().parents[1]
# Matches per competition and split, and passes per match.
MATCHES = {"train": 5, "val": 3, "test": 2}
PASSES = {"train": 90, "val": 60, "test": 60}
COMPETITIONS = (2, 11)
MIXTURES = ("IND-3", "CYL-2", "GMM4-2", "IND-6", "CYL-4", "GMM4-5")
FORECASTERS = ("prior", "logistic", "boosting", *MIXTURES)
INPUTS = ("full", "prepass")
LOG = "results/test_access_log.csv"
FACE_TABLE = "results/tables/xpass/test/face_validity.csv"
ID_COLUMNS = ["event_id", "match_id", "competition_id", "player_id", "completed"]
FORBIDDEN_PREPASS = {"ell", "r", "e_x", "e_y", "sb_end_x", "sb_end_y", "sb_length"}
RANDOM = {"IND": random_ind, "CYL": random_cyl, "GMM4": random_gmm4}
# Permutations of the label shuffle in the toy project (the real config has 11).
REPLICATES = 3
NC2_LABELS = ("IND-2 (full)", "IND-2 (prepass)")


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _load_script("06b_xpass")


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
                n = PASSES[split] + int(rng.integers(0, 9))
                start = np.column_stack([rng.uniform(2, 103, n), rng.uniform(2, 66, n)])
                angle = rng.uniform(-np.pi, np.pi, n)
                length = rng.uniform(3, 30, n)
                end = start + length[:, None] * np.column_stack([np.cos(angle), np.sin(angle)])
                end = np.clip(end, [0.5, 0.5], [104.5, 67.5])
                move = end - start
                r = np.hypot(move[:, 0], move[:, 1])
                theta = np.arctan2(move[:, 1], move[:, 0])
                # Long passes and passes towards the goal fail more often.
                logit = 2.6 - 0.07 * r - 0.9 * np.cos(theta) + 0.01 * start[:, 0]
                frames.append(
                    pd.DataFrame(
                        {
                            "match_id": match_id,
                            "competition_id": competition,
                            "player_id": rng.integers(1, 13, n),
                            "s_x": start[:, 0],
                            "s_y": start[:, 1],
                            "e_x": end[:, 0],
                            "e_y": end[:, 1],
                            "r": r,
                            "ell": np.log(r),
                            "theta": theta,
                            "completed": (rng.uniform(size=n) < 1 / (1 + np.exp(-logit))).astype(
                                np.int8
                            ),
                            "outcome": "x",
                            "split": split,
                        }
                    )
                )
                match_id += 1
    frame = pd.concat(frames, ignore_index=True)
    # The rows of one match are not next to each other in the file.
    frame = frame.iloc[rng.permutation(len(frame))].reset_index(drop=True)
    frame.insert(0, "event_id", [f"event-{i}" for i in range(len(frame))])
    frame["player_id"] = frame["player_id"].astype("Int64")
    frame.loc[frame.index % 37 == 0, "player_id"] = pd.NA
    assert (frame["r"] >= 1.0).all()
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
        "gmm4_tolerance": 0.2,
        "budgets": {
            # IND-3: 2 + 3 * 11 = 35, CYL-2: 1 + 2 * 17 = 35, GMM4-2: 1 + 2 * 14 = 29.
            "B1": {"q": 35, "K": {"IND": 3, "CYL": 2, "GMM4": 2}, "gmm4_q": 29},
            "B2": {"q": 71, "K": {"IND": 6, "CYL": 4, "GMM4": 5}, "gmm4_q": 74},
        },
    }
    config = read("xpass.yaml")
    config["families"] = ["IND", "CYL", "GMM4"]
    config["budgets"] = ["B2", "B1"]
    config["nc2"]["models"] = [{"family": "IND", "K": 2}]
    config["nc2"]["replicates"] = REPLICATES
    config["fits"].update(jobs=1, nc2_after=["B1"])
    block = config["evaluation"]
    block["chunk_rows"] = 50
    # The small workspace has every forecaster of its own budgets.
    block["allow_missing"] = []
    block["references"]["logistic"]["C"] = [0.1, 1.0]
    block["references"]["boosting"].update(learning_rate=[0.1], max_leaf_nodes=[7, 15])
    block["figures"].update(budget="B2", families=["IND", "CYL"])
    block["figures"]["surface"]["step_m"] = 5.0
    block["face_validity"].update(family="CYL", budget="B2", min_passes=5, n_listed=3)
    block["smoke"].update(train_rows=300, rows=100)
    for name, content in [
        ("experiment.yaml", experiment),
        ("numerics.yaml", read("numerics.yaml")),
        ("budgets.yaml", budgets),
        ("xpass.yaml", config),
    ]:
        (folder / name).write_text(yaml.safe_dump(content, sort_keys=False))
    return folder / "xpass.yaml"


def write_fit(fit_job, fit, model, status="converged", flagged=False):
    """The two files of a class fit, as ``scripts/03_fit.py`` leaves them."""
    file = fit_job.model_file(fit)
    file.parent.mkdir(parents=True, exist_ok=True)
    file.write_text(model.to_json())
    report = {
        "model": fit.model,
        "status": status,
        "flagged": flagged,
        "controls_sha256": controls_sha256(fit_controls(fit.family, fit_job.numerics)),
        "data": {"sha256": file_sha256(fit_job.data_file(fit))},
        "master_seed": fit_job.master_seed,
        "stream_keys": list(fit.stream_keys),
        "model_sha256": file_sha256(file),
    }
    fit_job.report_file(fit).write_text(json.dumps(report))


def make_workspace(root, tracked_log=False):
    """Synthetic passes, class data, class fits (random models), configs and a git tree."""
    frame = _passes(np.random.default_rng(21))
    (root / "data" / "processed").mkdir(parents=True)
    frame.to_parquet(root / "data" / "processed" / "passes.parquet", index=False)
    config = _configs(root)
    controls = xpass_eval.EvalControls.from_yaml(config)
    # The class data are written before the toy repository has its first commit, so
    # their manifest takes the state of the code from the repository of the project.
    fit_job = xpass_fits.Job(controls=controls.fits, root=root, repo=ROOT)
    xpass_fits.stage_prepare(fit_job)
    for number, fit in enumerate(fit_job.fits()):
        # The two classes of the label shuffle get the same model: a forecast that is
        # the prior for every pass, and so an AUC of exactly 1/2.
        seed = 500 if fit.group else 100 + number
        model = RANDOM[fit.family](np.random.default_rng(seed), fit.K)
        write_fit(fit_job, fit, model)

    # Event files of the test matches with the names of the players with an even id.
    events = root / "data" / "raw" / "events"
    events.mkdir(parents=True)
    for match_id in frame.loc[frame["split"] == "test", "match_id"].unique():
        content = [{"type": {"name": "Starting XI"}}]
        content += [{"player": {"id": i, "name": f"Player {i}"}} for i in range(2, 13, 2)]
        with gzip.open(events / f"{match_id}.json.gz", "wt", encoding="utf-8") as f:
            json.dump(content, f)

    # The configs and the models are in the commit; data and other results are not.
    (root / ".gitignore").write_text("data/\n")
    _git(root, "init", "-q")
    _git(root, "add", ".gitignore", "configs", "results/models", "results/xpass")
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
        # The toy project stands for the repository of the code in the final stage.
        return script.main([*arguments, "--jobs", "1", *extra], code_repo=root)

    job = xpass_eval.Job(controls=controls, root=root, repo=root, config_file=config, jobs=1)
    return {"root": root, "run": run, "frame": frame, "config": config, "job": job}


@pytest.fixture
def workspace(tmp_path):
    return make_workspace(tmp_path)


@pytest.fixture(scope="module")
def chain(tmp_path_factory):
    """A workspace on which every stage ran one time on the validation split."""
    made = make_workspace(tmp_path_factory.mktemp("chain"))
    made["codes"] = {
        stage: made["run"](stage)
        for stage in ("references", "predict", "metrics", "nc2", "figures")
    }
    return made


@pytest.fixture(scope="module")
def fitted(tmp_path_factory):
    """A workspace with fitted references, ready for the final scoring."""
    made = make_workspace(tmp_path_factory.mktemp("fitted"))
    assert made["run"]("references") == 0
    return made


@pytest.fixture
def ready(fitted, tmp_path):
    """A fresh copy of ``fitted``: each test of the lock scores its own copy."""
    root = tmp_path / "copy"
    subprocess.run(["cp", "-R", str(fitted["root"]), str(root)], check=True)
    config = root / "configs" / "xpass.yaml"

    def run(stage, *extra):
        arguments = [stage, "--config", str(config), "--root", str(root), "--repo", str(root)]
        return script.main([*arguments, "--jobs", "1", *extra], code_repo=root)

    job = xpass_eval.Job(
        controls=fitted["job"].controls, root=root, repo=root, config_file=config, jobs=1
    )
    return {**fitted, "root": root, "run": run, "config": config, "job": job}


def _log_rows(root):
    log = root / LOG
    if not log.exists():
        return []
    with log.open(newline="") as f:
        return list(csv.DictReader(f))


def _name_rows(rows):
    """The rows of the access log for the reads of the names of the players."""
    return [row for row in rows if row["output"].startswith(f"{FACE_TABLE} (")]


def _rows(frame, split):
    return frame[frame["split"] == split].reset_index(drop=True)


def _prediction(root, group, name, input):
    folder = root / "data" / "xpass" / "predictions" / group
    with np.load(folder / f"{name}__{input}.npz") as data:
        arrays = {key: data[key] for key in data.files}
    return arrays, json.loads((folder / f"{name}__{input}.json").read_text())


def _x(rows, input):
    columns = ["s_x", "s_y", "ell"] if input == "full" else ["s_x", "s_y"]
    return rows[columns].to_numpy(), rows["theta"].to_numpy()


# ----- config --------------------------------------------------------------------------


def test_real_config_has_the_rules_of_the_spec():
    controls = xpass_eval.EvalControls.from_yaml(ROOT / "configs" / "xpass.yaml")
    assert controls.logistic["C"] == [0.01, 0.1, 1.0, 10.0, 100.0]
    assert controls.boosting["learning_rate"] == [0.05, 0.1]
    assert controls.boosting["max_leaf_nodes"] == [15, 31, 63]
    assert controls.boosting["max_iter"] == 2000 and controls.boosting["n_iter_no_change"] == 20
    assert controls.ece_bins == 15 and controls.nc2_auc_range == (0.49, 0.51)
    assert controls.nc2_interval_level == 0.95 and controls.fits.nc2_replicates == 11
    assert controls.validation_split == "val" and controls.final_split == "test"
    assert controls.allow_missing == ("GMM4-38",) and controls.reference_family == "IND"
    assert controls.surface == {"length_m": 15.0, "direction_rad": 0.0, "step_m": 1.0}
    assert controls.face_validity["min_passes"] == 300 and controls.face_validity["n_listed"] == 10
    assert controls.paths["predictions"].startswith("data/")
    assert controls.paths["references"].startswith("data/")
    # No other bootstrap of the project uses these keys.
    assert controls.seed_keys == {"val": 81, "test": 82}
    job = xpass_eval.Job(controls, ROOT, ROOT, ROOT / "configs" / "xpass.yaml")
    names = [forecaster.name for forecaster in job.forecasters()]
    assert names[:3] == ["prior", "logistic", "boosting"]
    assert names[3:] == [
        *("IND-6", "CYL-4", "HIERF-4", "GMM4-5"),
        *("IND-12", "CYL-8", "HIERF-8", "GMM4-10"),
        *("IND-24", "CYL-16", "HIERF-16", "GMM4-19"),
        *("IND-48", "CYL-32", "HIERF-32", "GMM4-38"),
    ]
    by_name = {forecaster.name: forecaster for forecaster in job.forecasters()}
    assert (by_name["CYL-16"].budget, by_name["CYL-16"].q) == ("B3", 287)
    assert by_name["GMM4-19"].q == 284 and by_name["GMM4-19"].q_budget == 287
    assert [m.name for m in job.nc2_forecasters()] == ["IND-8", "CYL-8"]


# ----- the stages on the validation split ----------------------------------------------


def test_every_stage_ends_well(chain):
    assert chain["codes"] == dict.fromkeys(chain["codes"], 0)
    assert _log_rows(chain["root"]) == []
    assert not (chain["root"] / "data" / "xpass" / "predictions" / "test").exists()


def test_references_record(chain):
    root, frame = chain["root"], chain["frame"]
    record = json.loads((root / "results" / "xpass" / "references.json").read_text())
    entries = {(entry["reference"], entry["input"]): entry for entry in record["references"]}
    assert set(entries) == {(name, input) for name in ("logistic", "boosting") for input in INPUTS}
    assert record["smoke"] is False and record["master_seed"] == 20261115
    for (name, input), entry in entries.items():
        assert entry["data"]["n_training"] == int((frame["split"] == "train").sum())
        assert entry["data"]["n_validation"] == int((frame["split"] == "val").sum())
        assert entry["data"]["training_split"] == "train"
        file = root / "data" / "xpass" / "references" / f"{name}__{input}.joblib"
        assert entry["estimator_sha256"] == file_sha256(file)
        losses = [cell["validation_log_loss"] for cell in entry["grid"]]
        assert entry["chosen"]["validation_log_loss"] == min(losses)
        assert entry["iterations"] == entry["chosen"]["iterations"] > 0
        assert entry["random_state"] == xpass_eval.reference_seed(chain["job"], name, input)
        expected = {("logistic", "full"): 15, ("logistic", "prepass"): 10}.get((name, input))
        assert entry["n_features"] == (expected or (5 if input == "full" else 4))
        assert ("ell" in entry["raw_inputs"]) == (input == "full")
    assert len(entries[("logistic", "full")]["grid"]) == 2
    assert len(entries[("boosting", "full")]["grid"]) == 2
    seeds = {entry["random_state"] for entry in entries.values()}
    assert len(seeds) == 4


def test_a_finished_reference_is_not_fitted_again(chain, capsys):
    folder = chain["root"] / "data" / "xpass" / "references"
    before = {file.name: file.stat().st_mtime_ns for file in folder.glob("*.joblib")}
    assert len(before) == 4
    capsys.readouterr()
    assert chain["run"]("references") == 0
    assert capsys.readouterr().out.count("skipped") == 4
    assert {file.name: file.stat().st_mtime_ns for file in folder.glob("*.joblib")} == before


def test_pass_list_has_the_passes_of_the_split_in_table_order(chain):
    root, val = chain["root"], _rows(chain["frame"], "val")
    folder = root / "data" / "xpass" / "predictions" / "val"
    ids = pd.read_parquet(folder / "passes.parquet")
    assert list(ids.columns) == ID_COLUMNS
    assert ids["event_id"].tolist() == val["event_id"].tolist()
    assert ids["completed"].tolist() == val["completed"].tolist()
    assert ids["player_id"].isna().sum() == val["player_id"].isna().sum() > 0
    record = json.loads((folder / "passes.json").read_text())
    assert record["n_passes"] == len(val) and record["split"] == "val"
    digest = xpass_eval.event_ids_sha256(val["event_id"])
    assert record["event_ids_sha256"] == digest
    # Every forecaster has its two files, and every record names the same passes.
    for name in FORECASTERS:
        for input in INPUTS:
            arrays, meta = _prediction(root, "val", name, input)
            assert set(arrays) == {"probability", "unclipped"}
            assert arrays["probability"].shape == (len(val),)
            assert arrays["probability"].dtype == np.float64
            assert meta["event_ids_sha256"] == digest and meta["n"] == len(val)
            assert meta["final"] is False and meta["smoke"] is False
    assert len(list(folder.glob("*.npz"))) == len(FORECASTERS) * 2


def test_mixture_forecasts_are_the_bayes_rule_of_the_class_fits(chain):
    root, job = chain["root"], chain["job"]
    val = _rows(chain["frame"], "val")
    train = _rows(chain["frame"], "train")
    prior = float(train["completed"].mean())
    for name in MIXTURES:
        models = load_class_models(name, root / "results" / "models" / "xpass")
        for input in INPUTS:
            x, theta = _x(val, input)
            direct = completion_probability(
                models.completed, models.failed, prior, x, theta, input=input
            )
            arrays, meta = _prediction(root, "val", name, input)
            # The stage works in chunks of 50 rows; the values are those of one call.
            assert arrays["probability"] == pytest.approx(direct.probability, rel=1e-12)
            assert meta["n_clipped"] == direct.n_clipped
            assert meta["n_nonfinite"] == direct.n_nonfinite == 0
            assert meta["prior_completed"] == prior
            assert meta["min_probability"] == arrays["probability"].min()
            assert meta["max_probability"] == arrays["probability"].max()
            clipped, n_clipped = xpass_metrics.clip_probability(arrays["unclipped"])
            assert np.array_equal(clipped, arrays["probability"]) and n_clipped == meta["n_clipped"]
            assert meta["input_files"] == [
                f"results/models/xpass/{name}__completed.json",
                f"results/models/xpass/{name}__failed.json",
            ]
            assert meta["input_sha256"] == [file_sha256(root / f) for f in meta["input_files"]]
            expected = (
                ["s_x", "s_y", "ell", "theta"] if input == "full" else ["s_x", "s_y", "theta"]
            )
            assert meta["columns_read"] == expected
    assert job.controls.chunk_rows == 50 < len(val)
    # The random class models are far from the passes: some forecasts are clipped.
    assert any(_prediction(root, "val", name, "full")[1]["n_clipped"] > 0 for name in MIXTURES)


def test_reference_and_floor_forecasts(chain):
    root = chain["root"]
    val = _rows(chain["frame"], "val")
    prior = float(_rows(chain["frame"], "train")["completed"].mean())
    record = json.loads((root / "results" / "xpass" / "references.json").read_text())
    for entry in record["references"]:
        name, input = entry["reference"], entry["input"]
        reference = load_reference(root / entry["estimator_file"], entry["estimator_sha256"])
        columns = ["s_x", "s_y", "ell", "theta"] if input == "full" else ["s_x", "s_y", "theta"]
        direct = reference.predict(raw_inputs(val[columns], input))
        arrays, meta = _prediction(root, "val", name, input)
        assert np.array_equal(arrays["unclipped"], direct)
        assert meta["input_sha256"] == [entry["estimator_sha256"]]
    for input in INPUTS:
        arrays, meta = _prediction(root, "val", "prior", input)
        assert np.array_equal(arrays["probability"], np.full(len(val), prior))
        assert meta["n_clipped"] == 0 and meta["columns_read"] == []


def test_a_finished_forecast_is_skipped_and_a_stale_one_is_made_again(workspace, capsys):
    root, run = workspace["root"], workspace["run"]
    only = ("--only", "IND-3", "prior")
    assert run("predict", *only) == 0
    folder = root / "data" / "xpass" / "predictions" / "val"
    before = {file.name: file.stat().st_mtime_ns for file in folder.glob("*.npz")}
    assert set(before) == {f"{n}__{i}.npz" for n in ("IND-3", "prior") for i in INPUTS}
    capsys.readouterr()
    assert run("predict", *only) == 0
    assert capsys.readouterr().out.count("skipped") == 4
    assert {file.name: file.stat().st_mtime_ns for file in folder.glob("*.npz")} == before
    # Another class model under the same name: the forecast is computed again.
    fit_job = workspace["job"].fit_job
    fit = next(fit for fit in fit_job.fits() if fit.label == "IND-3__failed")
    write_fit(fit_job, fit, random_ind(np.random.default_rng(999), 3))
    assert run("predict", *only) == 0
    after = {file.name: file.stat().st_mtime_ns for file in folder.glob("*.npz")}
    assert after["IND-3__full.npz"] != before["IND-3__full.npz"]
    assert after["prior__full.npz"] == before["prior__full.npz"]


def test_summaries_agree_with_scikit_learn(chain):
    root = chain["root"]
    y = _rows(chain["frame"], "val")["completed"].to_numpy()
    for name in FORECASTERS:
        for input in INPUTS:
            file = root / "results" / "xpass" / "val" / f"{name}__{input}.json"
            summary = json.loads(file.read_text())
            p = _prediction(root, "val", name, input)[0]["probability"]
            assert summary["log_loss"] == pytest.approx(log_loss(y, p), rel=1e-10)
            assert summary["brier"] == pytest.approx(brier_score_loss(y, p), rel=1e-10)
            if name == "prior":
                assert summary["auc"] == 0.5
            else:
                assert summary["auc"] == pytest.approx(roc_auc_score(y, p), rel=1e-10)
            assert summary["ece"] == pytest.approx(xpass_metrics.ece(p, y, 15), rel=1e-14)
            assert summary["n"] == y.size and summary["n_matches"] == 6
            assert summary["split"] == "val" and summary["final"] is False
            assert summary["master_seed"] == 20261115 and len(summary["git_commit"]) == 40
            assert summary["config"]["file"] == "configs/xpass.yaml"


def test_metric_tables(chain):
    folder = chain["root"] / "results" / "tables" / "xpass" / "val"
    for input in INPUTS:
        table = pd.read_csv(folder / f"metrics_{input}.csv")
        assert list(table.columns) == xpass_tables.METRIC_COLUMNS
        assert table["forecaster"].tolist() == [
            *("prior", "logistic", "boosting"),
            # Budgets by growing size, families in the order of the config.
            *("IND-3", "CYL-2", "GMM4-2", "IND-6", "CYL-4", "GMM4-5"),
        ]
        assert (table["input"] == input).all()
        mixtures = table[table["kind"] == "mixture"]
        assert mixtures["budget"].tolist() == ["B1"] * 3 + ["B2"] * 3
        assert mixtures["q"].tolist() == [35, 35, 29, 71, 71, 74]
        assert (mixtures["q_classifier"] == 2 * mixtures["q"] + 1).all()
        assert mixtures["K"].tolist() == [3, 2, 2, 6, 4, 5]
        assert table.loc[table["kind"] != "mixture", "K"].isna().all()
        for _, row in table.iterrows():
            file = (
                chain["root"] / "results" / "xpass" / "val" / f"{row['forecaster']}__{input}.json"
            )
            summary = json.loads(file.read_text())
            for column in ("log_loss", "brier", "auc", "ece", "n_clipped"):
                assert row[column] == pytest.approx(summary[column], rel=1e-12)
        text = (folder / f"metrics_{input}.tex").read_text()
        assert text.count("\\midrule") == 3 and "CYL-4" in text and "log-loss" in text
    record = json.loads((folder / "metadata.json").read_text())
    assert record["forecasters"] == sorted(FORECASTERS) and record["not_scored"] == {}
    assert record["bootstrap"]["seed_keys"] == [81] and record["bootstrap"]["n_resamples"] == 200
    assert record["difference"] == "model minus reference"


def test_paired_tables_have_the_comparisons_of_the_phase(chain):
    folder = chain["root"] / "results" / "tables" / "xpass" / "val"
    within = pd.read_csv(folder / "paired_within_budget.csv", keep_default_na=False)
    assert list(within.columns) == xpass_tables.PAIRED_COLUMNS
    pairs = within[["input", "budget", "model", "reference"]].drop_duplicates()
    assert pairs.values.tolist() == [
        [input, budget, model, reference]
        for input in INPUTS
        for budget, model, reference in [
            ("B1", "CYL-2", "IND-3"),
            ("B1", "GMM4-2", "IND-3"),
            ("B2", "CYL-4", "IND-6"),
            ("B2", "GMM4-5", "IND-6"),
        ]
    ]
    metrics_of_pair = within.groupby(["input", "model"])["metric"].apply(list)
    assert all(names == ["log_loss", "brier", "auc"] for names in metrics_of_pair)
    against = pd.read_csv(folder / "paired_vs_references.csv", keep_default_na=False)
    for input in INPUTS:
        rows = against[against["input"] == input]
        for reference in ("logistic", "boosting"):
            models = rows.loc[rows["reference"] == reference, "model"].drop_duplicates().tolist()
            expected = ["IND-3", "CYL-2", "GMM4-2", "IND-6", "CYL-4", "GMM4-5"]
            assert models == (expected + ["boosting"] if reference == "logistic" else expected)
    both = pd.concat([within, against])
    assert (both["lower"] <= both["difference"]).all() and (
        both["difference"] <= both["upper"]
    ).all()
    assert (both["n_matches"] == 6).all()
    assert set(both["favours"]) <= {"model", "reference", "neither"}
    losses = both[both["metric"] != "auc"]
    assert (losses["direction"] == "lower is better").all()
    wins = losses[losses["upper"] < 0]
    assert (wins["favours"] == "model").all()
    higher = both[(both["metric"] == "auc") & (both["lower"] > 0)]
    assert (higher["favours"] == "model").all()
    assert "$\\Delta$ AUC" in (folder / "paired_vs_references.tex").read_text()


def test_paired_differences_by_a_second_path(chain):
    root = chain["root"]
    ids = pd.read_parquet(root / "data" / "xpass" / "predictions" / "val" / "passes.parquet")
    y = ids["completed"].to_numpy()
    match, competition = ids["match_id"].to_numpy(), ids["competition_id"].to_numpy()
    table = pd.read_csv(
        root / "results" / "tables" / "xpass" / "val" / "paired_vs_references.csv",
        keep_default_na=False,
    )
    ours = _prediction(root, "val", "CYL-4", "prepass")[0]["probability"]
    theirs = _prediction(root, "val", "boosting", "prepass")[0]["probability"]
    rows = table[
        (table["model"] == "CYL-4")
        & (table["reference"] == "boosting")
        & (table["input"] == "prepass")
    ].set_index("metric")
    settings = {"master_seed": 20261115, "seed_keys": (81,), "n_resamples": 200}
    # Log-loss and Brier: the match bootstrap of the per-pass values.
    eps = 1e-12
    pairs = {
        "log_loss": (
            -np.where(y == 1, np.log(ours), np.log1p(-ours)),
            -np.where(y == 1, np.log(theirs), np.log1p(-theirs)),
        ),
        "brier": ((ours - y) ** 2, (theirs - y) ** 2),
    }
    assert ours.min() >= eps and theirs.max() <= 1 - eps
    for metric, (a, b) in pairs.items():
        interval = paired_bootstrap(a, b, match, competition, **settings)
        assert rows.loc[metric, "difference"] == pytest.approx(interval.mean_difference, rel=1e-10)
        assert rows.loc[metric, "lower"] == pytest.approx(interval.lower, rel=1e-10)
        assert rows.loc[metric, "upper"] == pytest.approx(interval.upper, rel=1e-10)
    # AUC: both AUC again on the rows of every resample, with scikit-learn.
    assert rows.loc["auc", "difference"] == pytest.approx(
        roc_auc_score(y, ours) - roc_auc_score(y, theirs), rel=1e-10
    )
    draws = xpass_metrics.draw_matches(match, competition, **settings)
    differences = []
    for counts in draws.counts:
        weights = counts[draws.match_of_row]
        differences.append(
            roc_auc_score(y, ours, sample_weight=weights)
            - roc_auc_score(y, theirs, sample_weight=weights)
        )
    lower, upper = np.quantile(differences, [0.025, 0.975])
    assert rows.loc["auc", "lower"] == pytest.approx(lower, abs=1e-12)
    assert rows.loc["auc", "upper"] == pytest.approx(upper, abs=1e-12)


def _nc2_record(root):
    return json.loads((root / "results" / "xpass" / "nc2.json").read_text())


def _replicate_folder(r):
    return "nc2" if r == 0 else f"nc2/r{r}"


def _permuted_validation_labels(y, master_seed):
    """One permutation of the validation labels, with the seed sequence written out."""
    key = (zlib.crc32(b"xpass-nc2"), zlib.crc32(b"val"))
    seed = np.random.SeedSequence(entropy=master_seed, spawn_key=key)
    return np.random.default_rng(seed).permutation(y)


def test_label_shuffle_record(chain):
    root = chain["root"]
    record = _nc2_record(root)
    val = _rows(chain["frame"], "val")
    assert record["split"] == "val" and record["n"] == len(val)
    assert record["auc_range"] == [0.49, 0.51] and record["interval_level"] == 0.95
    assert record["replicates"]["planned"] == REPLICATES
    assert record["replicates"]["stream"] == "xpass-nc2"
    assert record["validation_permutation"]["key"] == "val"
    assert record["validation_permutation"]["seed_spawn_key"] == [
        zlib.crc32(b"xpass-nc2"),
        zlib.crc32(b"val"),
    ]
    assert 0 < record["validation_permutation"]["n_labels_changed"] < len(val)
    assert [(row["model"], row["input"]) for row in record["models"]] == [
        ("IND-2", "full"),
        ("IND-2", "prepass"),
    ]
    # Both classes of every replicate have the same model, so each forecast is the
    # prior for every pass: all AUC are 1/2 and the log-loss is the one of the prior.
    for row in record["models"]:
        assert row["permuted_validation"] == {"replicate": 0, "auc": 0.5, "passed": True}
        assert row["first_form"]["auc"] == 0.5 and row["first_form"]["passed"] is True
        true = row["true_labels"]
        assert true["n_replicates"] == REPLICATES and true["missing_replicates"] == []
        assert [entry["replicate"] for entry in true["replicates"]] == list(range(REPLICATES))
        for r, entry in enumerate(true["replicates"]):
            assert entry["auc"] == 0.5
            assert entry["log_loss"] == pytest.approx(record["log_loss_of_the_prior"], rel=1e-9)
            assert entry["log_loss_minus_prior"] == pytest.approx(0.0, abs=1e-12)
            folder = f"results/models/xpass/{_replicate_folder(r)}/IND-2__"
            assert all(file.startswith(folder) for file in entry["input_files"])
            assert entry["prediction_file"] == (
                f"data/xpass/predictions/{_replicate_folder(r)}/IND-2__{row['input']}.npz"
            )
        assert true["auc"]["mean"] == 0.5 and true["auc"]["sd"] == 0.0
        assert (true["auc"]["lower"], true["auc"]["upper"]) == (0.5, 0.5)
        assert true["auc"]["n_above"] == 0 and true["passed"] is True
        assert true["auc"]["t_quantile"] == pytest.approx(stats.t.ppf(0.975, REPLICATES - 1))
    assert record["check_a"]["passed"] is True and record["gate_passed"] is True
    assert record["check_b"] == {**record["check_b"], "done": True, "missing": {}, "passed": True}
    assert record["first_form"]["passed"] is True
    folder = root / "data" / "xpass" / "predictions" / "nc2"
    ids = pd.read_parquet(folder / "passes.parquet")
    # The true labels of the validation passes, and one pass list for all replicates.
    assert ids["completed"].tolist() == val["completed"].tolist()
    assert sorted(str(file.relative_to(folder)) for file in folder.rglob("*.npz")) == [
        "IND-2__full.npz",
        "IND-2__prepass.npz",
        "r1/IND-2__full.npz",
        "r1/IND-2__prepass.npz",
        "r2/IND-2__full.npz",
        "r2/IND-2__prepass.npz",
    ]
    assert [str(file.relative_to(folder)) for file in folder.rglob("passes.parquet")] == [
        "passes.parquet"
    ]


def test_label_shuffle_table(chain):
    root = chain["root"]
    record = _nc2_record(root)
    table = pd.read_csv(root / "results" / "tables" / "xpass" / "nc2.csv")
    assert list(table.columns) == xpass_tables.NC2_COLUMNS
    assert table[["model", "input"]].values.tolist() == [["IND-2", "full"], ["IND-2", "prepass"]]
    for (_, line), row in zip(table.iterrows(), record["models"], strict=True):
        auc = row["true_labels"]["auc"]
        assert line["auc_permuted_validation_r0"] == row["permuted_validation"]["auc"]
        assert line["auc_true_r0"] == row["first_form"]["auc"]
        assert line["n_replicates"] == REPLICATES and line["n_auc_above_half"] == auc["n_above"]
        for column, key in [("mean", "mean"), ("sd", "sd"), ("min", "min"), ("max", "max")]:
            assert line[f"auc_{column}"] == auc[key]
        assert (line["auc_lower"], line["auc_upper"]) == (auc["lower"], auc["upper"])
        assert bool(line["interval_contains_half"]) is True
        loss = row["true_labels"]["log_loss_minus_prior"]
        assert line["log_loss_difference_mean"] == pytest.approx(loss["mean"], abs=1e-15)
    tex = (root / "results" / "tables" / "xpass" / "nc2.tex").read_text()
    assert "\\begin{tabular}" in tex and "IND-2" in tex and f"0/{REPLICATES}" in tex
    assert "SMOKE" not in tex


def _models_with_signal(workspace, seed=77):
    """Give every class of the label shuffle its own random model; return the fits."""
    fit_job = workspace["job"].fit_job
    fits = [fit for fit in fit_job.fits() if fit.group]
    for number, fit in enumerate(fits):
        write_fit(fit_job, fit, random_ind(np.random.default_rng(seed + number), 2))
    return fits


def test_label_shuffle_checks_by_a_second_path(workspace):
    root, job = workspace["root"], workspace["job"]
    assert len(_models_with_signal(workspace)) == 2 * REPLICATES
    code = workspace["run"]("nc2")
    record = _nc2_record(root)
    y = _rows(workspace["frame"], "val")["completed"].to_numpy()
    y_permuted = _permuted_validation_labels(y, job.master_seed)
    assert record["validation_permutation"]["n_labels_changed"] == int((y != y_permuted).sum())
    prior = record["prior_completed"]
    prior_loss = log_loss(y, np.full(len(y), prior))
    assert record["log_loss_of_the_prior"] == pytest.approx(prior_loss, rel=1e-12)
    # The 0.975 quantile of the t distribution with 2 degrees of freedom, from its closed
    # form t = u sqrt(2 / (1 - u^2)) with u = 2 * 0.975 - 1 (4.3027 in the tables).
    quantile = 0.95 * (2.0 / (1.0 - 0.95**2)) ** 0.5
    assert quantile == pytest.approx(4.3027, abs=5e-5)
    passed_a, passed_b = [], []
    for row in record["models"]:
        forecasts = [
            _prediction(root, _replicate_folder(r), row["model"], row["input"])[0]["probability"]
            for r in range(REPLICATES)
        ]
        # Check (a): the first permutation against permuted validation labels.
        first = roc_auc_score(y_permuted, forecasts[0])
        assert row["permuted_validation"]["auc"] == pytest.approx(first, rel=1e-10)
        assert row["permuted_validation"]["passed"] is bool(0.49 <= first <= 0.51)
        passed_a.append(row["permuted_validation"]["passed"])
        # Check (b): every permutation against the true labels.
        aucs = [roc_auc_score(y, p) for p in forecasts]
        losses = [log_loss(y, p) - prior_loss for p in forecasts]
        true = row["true_labels"]
        for entry, auc, loss in zip(true["replicates"], aucs, losses, strict=True):
            assert entry["auc"] == pytest.approx(auc, rel=1e-10)
            assert entry["log_loss_minus_prior"] == pytest.approx(loss, rel=1e-8)
        for summary, values, centre in [
            (true["auc"], aucs, 0.5),
            (true["log_loss_minus_prior"], losses, 0.0),
        ]:
            mean = sum(values) / REPLICATES
            sd = (sum((value - mean) ** 2 for value in values) / (REPLICATES - 1)) ** 0.5
            half = quantile * sd / REPLICATES**0.5
            assert summary["n"] == REPLICATES
            assert summary["mean"] == pytest.approx(mean, rel=1e-9)
            assert summary["sd"] == pytest.approx(sd, rel=1e-8)
            assert summary["min"] == pytest.approx(min(values), rel=1e-9)
            assert summary["max"] == pytest.approx(max(values), rel=1e-9)
            assert summary["n_above"] == sum(value > centre for value in values)
            assert summary["t_quantile"] == pytest.approx(quantile, rel=1e-10)
            assert summary["lower"] == pytest.approx(mean - half, rel=1e-8)
            assert summary["upper"] == pytest.approx(mean + half, rel=1e-8)
            assert summary["contains_centre"] is bool(mean - half <= centre <= mean + half)
        assert true["passed"] is true["auc"]["contains_centre"]
        passed_b.append(true["passed"])
        # The first form: the first permutation against the true labels, in the range.
        assert row["first_form"]["auc"] == pytest.approx(aucs[0], rel=1e-10)
        assert row["first_form"]["passed"] is bool(0.49 <= aucs[0] <= 0.51)
    # Random models are far from each other: the first form fails and stays in the record.
    assert record["first_form"]["passed"] is False
    assert record["check_a"]["passed"] is all(passed_a) and record["gate_passed"] is all(passed_a)
    assert record["check_b"]["done"] is True and record["check_b"]["passed"] is all(passed_b)
    # The exit code follows the two checks of the present form, not the first form.
    assert code == (0 if all(passed_a) and all(passed_b) else 1)


def test_label_shuffle_exit_code_follows_the_two_checks(workspace, monkeypatch, capsys):
    run = workspace["run"]
    # Forecasts equal to the prior pass both checks.
    assert run("nc2") == 0
    printed = capsys.readouterr().out
    for label in NC2_LABELS:
        assert f"check (a) of {label}: done" in printed
        assert f"check (b) of {label}: done" in printed
        assert f"r2/{label}: done" in printed
    # A range that does not hold 1/2 fails check (a) and leaves check (b) as it is.
    config = yaml.safe_load(workspace["config"].read_text())
    config["evaluation"]["nc2_auc_range"] = [0.6, 0.7]
    workspace["config"].write_text(yaml.safe_dump(config, sort_keys=False))
    assert run("nc2") == 1
    printed = capsys.readouterr().out
    assert "check (a) of IND-2 (full): check failed" in printed
    assert "check (b) of IND-2 (full): done" in printed
    record = _nc2_record(workspace["root"])
    assert record["check_a"]["passed"] is False and record["gate_passed"] is False
    assert record["check_b"]["passed"] is True and record["first_form"]["passed"] is False


def test_missing_replicates_of_the_label_shuffle_are_reported(workspace, capsys):
    root, run = workspace["root"], workspace["run"]
    _models_with_signal(workspace)
    _remove_fit(root, "nc2/r2/IND-2__failed")
    capsys.readouterr()
    assert run("nc2") == 1
    printed = "\n" + capsys.readouterr().out
    for label in NC2_LABELS:
        assert f"r2/{label}: missing input" in printed
        assert f"r1/{label}: done" in printed and f"\n{label}: done" in printed
        assert f"check (b) of {label}: not done" in printed
        assert f"check (a) of {label}: not done" not in printed
    record = _nc2_record(root)
    assert record["check_b"]["done"] is False and record["check_b"]["passed"] is None
    assert record["check_b"]["missing"] == {label: [2] for label in NC2_LABELS}
    # Check (a) and the first form need the first permutation only.
    assert record["check_a"]["passed"] is not None and record["first_form"]["passed"] is False
    y = _rows(workspace["frame"], "val")["completed"].to_numpy()
    for row in record["models"]:
        true = row["true_labels"]
        assert true["missing_replicates"] == [2] and true["passed"] is None
        assert [entry["replicate"] for entry in true["replicates"]] == [0, 1]
        # What can be computed is computed: the summary of the two replicates there.
        aucs = [
            roc_auc_score(
                y, _prediction(root, _replicate_folder(r), "IND-2", row["input"])[0]["probability"]
            )
            for r in (0, 1)
        ]
        assert true["auc"]["n"] == 2
        assert true["auc"]["mean"] == pytest.approx(np.mean(aucs), rel=1e-10)
        assert true["auc"]["sd"] == pytest.approx(np.std(aucs, ddof=1), rel=1e-8)
    assert not (root / "data" / "xpass" / "predictions" / "nc2" / "r2").exists()
    table = pd.read_csv(root / "results" / "tables" / "xpass" / "nc2.csv")
    assert table["missing_replicates"].tolist() == [2, 2]
    assert table["n_replicates"].tolist() == [2, 2]

    # A replicate that the class data do not have yet is reported in the same way.
    manifest_file = root / "results" / "xpass" / "class_data.json"
    manifest = json.loads(manifest_file.read_text())
    del manifest["nc2"]["replicates"]["1"]
    manifest_file.write_text(json.dumps(manifest))
    assert run("nc2") == 1
    assert "r1/IND-2 (full): missing input" in capsys.readouterr().out
    assert _nc2_record(root)["check_b"]["missing"] == {label: [1, 2] for label in NC2_LABELS}


def test_first_permutation_of_the_label_shuffle_does_not_depend_on_the_replicates(tmp_path):
    """The files of the replicate 0 are those of a project with one permutation."""
    one, three = tmp_path / "one", tmp_path / "three"
    one.mkdir()
    three.mkdir()
    made = make_workspace(three)
    hashes = {}
    for group in ("", "nc2"):
        for name in ("completed", "failed"):
            file = three / "data" / "xpass" / group / f"train_{name}.parquet"
            hashes[(group, name)] = file_sha256(file)
    frame = _passes(np.random.default_rng(21))
    (one / "data" / "processed").mkdir(parents=True)
    frame.to_parquet(one / "data" / "processed" / "passes.parquet", index=False)
    config_file = _configs(one)
    config = yaml.safe_load(config_file.read_text())
    config["nc2"]["replicates"] = 1
    config_file.write_text(yaml.safe_dump(config, sort_keys=False))
    controls = xpass_eval.EvalControls.from_yaml(config_file)
    fit_job = xpass_fits.Job(controls=controls.fits, root=one, repo=ROOT)
    xpass_fits.stage_prepare(fit_job)
    for (group, name), value in hashes.items():
        assert file_sha256(one / "data" / "xpass" / group / f"train_{name}.parquet") == value
    assert not (one / "data" / "xpass" / "nc2" / "r1").exists()
    first = [fit for fit in made["job"].fit_job.fits() if fit.group == "nc2"]
    assert first == [fit for fit in fit_job.fits() if fit.group]


def test_figures(chain):
    root = chain["root"]
    folder = root / "results" / "figures" / "xpass"
    for stem in ("val/reliability", "completion_surface"):
        for suffix in (".pdf", ".png", ".csv"):
            assert (folder / (stem + suffix)).stat().st_size > 0
    val = _rows(chain["frame"], "val")
    reliability = pd.read_csv(folder / "val" / "reliability.csv")
    # The models of the figure budget and the reference, 15 bins per input.
    assert set(reliability["forecaster"]) == {"IND-6", "CYL-4", "boosting"}
    assert (reliability.groupby(["forecaster", "input"]).size() == 15).all()
    assert (reliability.groupby(["forecaster", "input"])["n"].sum() == len(val)).all()
    y = val["completed"].to_numpy()
    for (name, input), rows in reliability.groupby(["forecaster", "input"]):
        p = _prediction(root, "val", name, input)[0]["probability"]
        bins = xpass_metrics.reliability_bins(p, y, 15)
        assert rows["mean_probability"].to_numpy() == pytest.approx(bins["mean_probability"])
        assert rows["mean_outcome"].to_numpy() == pytest.approx(bins["mean_outcome"])
        assert rows["ece"].to_numpy() == pytest.approx(xpass_metrics.ece(p, y, 15))

    surface = pd.read_csv(folder / "completion_surface.csv")
    record = json.loads((folder / "completion_surface.json").read_text())
    assert record["models"] == ["IND-6", "CYL-4"] and record["input"] == "full"
    assert record["length_m"] == 15.0 and record["direction_rad"] == 0.0
    assert record["ell"] == pytest.approx(np.log(15.0))
    # Cells of 5 m: 21 x 14 centres. A forward pass of 15 m: the end point is s + (15, 0).
    assert len(surface) == 21 * 14 == record["n_cells"]
    assert sorted(surface["s_x"].unique())[:2] == pytest.approx([2.5, 7.5])
    assert surface["e_x"].to_numpy() == pytest.approx(surface["s_x"] + 15.0)
    assert surface["e_y"].to_numpy() == pytest.approx(surface["s_y"])
    assert (surface["masked"] == (surface["s_x"] + 15.0 > 105.0)).all()
    assert surface["masked"].sum() == 3 * 14 == record["n_masked"]
    prior = float(_rows(chain["frame"], "train")["completed"].mean())
    z = np.column_stack([surface["s_x"], surface["s_y"], np.full(len(surface), np.log(15.0))])
    for name in ("IND-6", "CYL-4"):
        models = load_class_models(name, root / "results" / "models" / "xpass")
        direct = completion_probability(
            models.completed, models.failed, prior, z, np.zeros(len(surface)), input="full"
        )
        assert surface[name].to_numpy() == pytest.approx(direct.probability, rel=1e-12)
    assert surface["difference"].to_numpy() == pytest.approx(surface["CYL-4"] - surface["IND-6"])


# ----- leakage rules -------------------------------------------------------------------


def test_each_path_reads_only_its_columns_and_no_locked_split(workspace, monkeypatch):
    reads = []
    real = xpass_eval.read_split

    def spy(job, split, columns, output, locked):
        reads.append((split, tuple(columns), str(output)))
        return real(job, split, columns, output, locked)

    monkeypatch.setattr(xpass_eval, "read_split", spy)
    for stage in ("references", "predict", "nc2"):
        assert workspace["run"](stage) == 0
    assert {split for split, _, _ in reads} == {"train", "val"}
    allowed = {"event_id", "match_id", "competition_id", "player_id", "completed"}
    model_columns = {"s_x", "s_y", "ell", "theta"}
    for _, columns, _ in reads:
        assert set(columns) <= allowed | model_columns
    # A read without the length is a read of the pre-pass path, and there are some.
    prepass = [columns for _, columns, _ in reads if "theta" in columns and "ell" not in columns]
    # References (train, val), predict, and the label shuffle one time per replicate.
    assert len(prepass) == 2 + 1 + REPLICATES
    assert all(not (set(columns) & FORBIDDEN_PREPASS) for columns in prepass)
    # The training passes are read by the stage of the references only.
    assert all("references" in output for split, _, output in reads if split == "train")
    # The later stages read no pass table at all.
    reads.clear()
    for stage in ("metrics", "figures"):
        assert workspace["run"](stage) == 0
    assert reads == []


def test_prepass_forecast_does_not_change_with_the_length(workspace):
    """Other lengths and end points in the pass table leave every pre-pass forecast as it was."""
    root, run = workspace["root"], workspace["run"]
    assert run("references") == 0 and run("predict") == 0
    before = {
        name: _prediction(root, "val", name, "prepass")[0]["unclipped"] for name in FORECASTERS
    }
    full_before = _prediction(root, "val", "CYL-4", "full")[0]["unclipped"]
    table = root / "data" / "processed" / "passes.parquet"
    frame = pd.read_parquet(table)
    val = frame["split"] == "val"
    frame.loc[val, "ell"] = frame.loc[val, "ell"] + 0.7
    frame.loc[val, ["r", "e_x", "e_y"]] = 1.0
    frame.to_parquet(table, index=False)
    # The manifest names the pass table by its hash: tell it about the new file.
    manifest_file = root / "results" / "xpass" / "class_data.json"
    manifest = json.loads(manifest_file.read_text())
    manifest["passes"]["sha256"] = file_sha256(table)
    manifest_file.write_text(json.dumps(manifest))
    for file in (root / "data" / "xpass" / "predictions" / "val").glob("*__*.npz"):
        file.unlink()
    assert run("predict") == 0
    for name in FORECASTERS:
        after = _prediction(root, "val", name, "prepass")[0]["unclipped"]
        assert np.array_equal(after, before[name]), name
    assert not np.array_equal(
        _prediction(root, "val", "CYL-4", "full")[0]["unclipped"], full_before
    )


# ----- alignment -----------------------------------------------------------------------


def test_shuffled_rows_of_the_pass_list_are_detected(workspace):
    root, run = workspace["root"], workspace["run"]
    assert run("predict", "--only", "prior", "IND-3") == 0
    file = root / "data" / "xpass" / "predictions" / "val" / "passes.parquet"
    ids = pd.read_parquet(file)
    ids.iloc[::-1].to_parquet(file, index=False)
    job = workspace["job"]
    with pytest.raises(destination.StageError, match="does not hold the passes of its record"):
        xpass_eval.read_ids(job, "val")
    assert run("metrics", "--only", "prior", "IND-3") == 1
    assert run("predict", "--only", "prior", "IND-3") == 1
    assert not (root / "results" / "xpass" / "val").exists()


def test_a_forecast_of_other_passes_is_refused(workspace):
    root, run, job = workspace["root"], workspace["run"], workspace["job"]
    assert run("predict", "--only", "prior", "IND-3") == 0
    folder = root / "data" / "xpass" / "predictions" / "val"
    ids = xpass_eval.read_ids(job, "val")
    record_file = folder / "IND-3__full.json"
    record = json.loads(record_file.read_text())
    # The record of the forecast names the passes in another order.
    shuffled = xpass_eval.event_ids_sha256(ids["event_id"].iloc[::-1])
    record_file.write_text(json.dumps({**record, "event_ids_sha256": shuffled}))
    with pytest.raises(destination.StageError, match="does not belong"):
        xpass_eval.read_prediction(job, "val", "IND-3", "full", ids)
    assert run("metrics", "--only", "prior", "IND-3") == 1
    record_file.write_text(json.dumps(record))
    # An array with fewer rows than the pass list.
    with np.load(folder / "IND-3__full.npz") as data:
        short = {key: data[key][:-1] for key in data.files}
    np.savez(folder / "IND-3__full.npz", **short)
    with pytest.raises(destination.StageError, match="does not belong"):
        xpass_eval.read_prediction(job, "val", "IND-3", "full", ids)


def test_stored_probability_must_be_the_clip_of_the_stored_forecast(workspace):
    root, run = workspace["root"], workspace["run"]
    assert run("predict", "--only", "prior") == 0
    file = root / "data" / "xpass" / "predictions" / "val" / "prior__full.npz"
    with np.load(file) as data:
        arrays = {key: data[key].copy() for key in data.files}
    arrays["probability"][0] = 0.123
    np.savez(file, **arrays)
    assert run("metrics", "--only", "prior") == 1


# ----- class fits that are not there ---------------------------------------------------


def _remove_fit(root, label):
    for suffix in (".json", ".fit.json"):
        (root / "results" / "models" / "xpass" / f"{label}{suffix}").unlink()


def test_missing_class_fits_are_reported(workspace, capsys):
    root, run = workspace["root"], workspace["run"]
    assert run("references") == 0
    _remove_fit(root, "GMM4-5__failed")
    capsys.readouterr()
    assert run("predict") == 1
    out = capsys.readouterr().out
    assert "GMM4-5 (full): missing input" in out and "GMM4-5 (prepass): missing input" in out
    assert "CYL-4 (full): done" in out and "GMM4-2 (prepass): done" in out
    folder = root / "data" / "xpass" / "predictions" / "val"
    assert not list(folder.glob("GMM4-5__*")) and (folder / "CYL-4__full.npz").exists()
    assert run("metrics") == 1
    assert "GMM4-5 (full): missing input" in capsys.readouterr().out
    # The tables of the forecasters that are there were written.
    table = pd.read_csv(root / "results" / "tables" / "xpass" / "val" / "metrics_full.csv")
    assert "GMM4-5" not in set(table["forecaster"]) and "CYL-4" in set(table["forecaster"])


def test_a_forecaster_can_be_left_out_on_purpose(workspace, capsys):
    root, run = workspace["root"], workspace["run"]
    assert run("references") == 0
    _remove_fit(root, "GMM4-5__completed")
    capsys.readouterr()
    assert run("predict", "--allow-missing", "GMM4-5") == 0
    assert capsys.readouterr().out.count("GMM4-5 (full): left out on purpose") == 1
    assert run("metrics", "--allow-missing", "GMM4-5") == 0
    folder = root / "results" / "tables" / "xpass" / "val"
    record = json.loads((folder / "metadata.json").read_text())
    assert record["allowed_missing"] == ["GMM4-5"]
    assert record["not_scored"] == {
        "GMM4-5 (full)": "left out on purpose",
        "GMM4-5 (prepass)": "left out on purpose",
    }
    assert "GMM4-5" not in record["forecasters"]
    within = pd.read_csv(folder / "paired_within_budget.csv")
    assert "GMM4-5" not in set(within["model"]) and "CYL-4" in set(within["model"])
    # The list of the config does the same as the option.
    config = yaml.safe_load(workspace["config"].read_text())
    config["evaluation"]["allow_missing"] = ["GMM4-5"]
    workspace["config"].write_text(yaml.safe_dump(config, sort_keys=False))
    assert run("predict") == 0 and run("metrics") == 0
    # Another forecaster that is not there is still an error.
    _remove_fit(root, "IND-3__failed")
    assert run("predict") == 1


def test_a_fit_of_other_inputs_or_a_failed_fit_is_not_used(workspace):
    job = workspace["job"]
    fit_job = job.fit_job
    by_name = {forecaster.name: forecaster for forecaster in job.forecasters()}
    assert xpass_eval.fit_problems(job, by_name["CYL-4"]) == ([], [])
    fits = {fit.label: fit for fit in fit_job.fits()}
    # The model file is not the one of the report.
    fit_job.model_file(fits["CYL-4__failed"]).write_text(
        random_cyl(np.random.default_rng(5), 4).to_json()
    )
    blocking, _ = xpass_eval.fit_problems(job, by_name["CYL-4"])
    assert blocking == ["CYL-4__failed: stale"]
    write_fit(
        fit_job,
        fits["IND-6__completed"],
        random_ind(np.random.default_rng(6), 6),
        status="numerical-failure",
    )
    assert xpass_eval.fit_problems(job, by_name["IND-6"])[0] == [
        "IND-6__completed: numerical-failure"
    ]
    # A fit at the iteration limit, or a flagged one, is used and reported.
    write_fit(
        fit_job,
        fits["IND-3__failed"],
        random_ind(np.random.default_rng(7), 3),
        status="max-iterations",
    )
    write_fit(
        fit_job, fits["IND-3__completed"], random_ind(np.random.default_rng(8), 3), flagged=True
    )
    assert xpass_eval.fit_problems(job, by_name["IND-3"]) == (
        [],
        ["IND-3__completed: flagged", "IND-3__failed: max-iterations"],
    )
    assert workspace["run"]("predict", "--only", "IND-3") == 0
    _, meta = _prediction(workspace["root"], "val", "IND-3", "full")
    assert meta["fit_notes"] == ["IND-3__completed: flagged", "IND-3__failed: max-iterations"]


def test_forecasts_need_the_references_and_the_prior_of_the_present_passes(workspace):
    root, run = workspace["root"], workspace["run"]
    # No stage 'references' yet: the two references are missing, the rest is computed.
    assert run("predict") == 1
    folder = root / "data" / "xpass" / "predictions" / "val"
    assert not list(folder.glob("logistic__*")) and (folder / "prior__full.npz").exists()
    # A pass table that is not the one of the class data stops every stage.
    table = root / "data" / "processed" / "passes.parquet"
    pd.read_parquet(table).iloc[:-1].to_parquet(table, index=False)
    assert run("predict") == 1 and run("references") == 1 and run("nc2") == 1


# ----- the lock of the test split ------------------------------------------------------


@pytest.mark.parametrize("stage", ["predict", "metrics", "figures"])
def test_the_test_split_is_refused_outside_the_final_stage(workspace, stage, caplog):
    # A message of one line and the exit code 1, not an exception.
    assert workspace["run"](stage, "--split", "test") == 1
    errors = [record.getMessage() for record in caplog.records if record.levelname == "ERROR"]
    assert len(errors) == 1 and "locked" in errors[0] and "\n" not in errors[0]
    assert all(record.exc_info is None for record in caplog.records)
    # The library still raises the error of the lock.
    with pytest.raises(LockedSplitError):
        xpass_eval.stage_predict(workspace["job"], "test")
    root = workspace["root"]
    assert _log_rows(root) == []
    assert not (root / "data" / "xpass" / "predictions").exists()
    assert not (root / "results" / "xpass" / "test").exists()


def test_stages_without_a_split_refuse_the_option(workspace):
    for stage in ("references", "nc2", "final"):
        with pytest.raises(SystemExit):
            workspace["run"](stage, "--split", "test")
    assert _log_rows(workspace["root"]) == []


def test_final_refuses_a_repository_that_is_not_the_one_of_the_code(ready, caplog):
    root, config = ready["root"], ready["config"]
    # The command line has no way to name the toy project as the repository of the
    # code: the tree is clean, but the code that runs is not in it.
    arguments = ["final", "--config", str(config), "--root", str(root), "--repo", str(root)]
    assert script.main([*arguments, "--jobs", "1"]) == 1
    errors = [record.getMessage() for record in caplog.records if record.levelname == "ERROR"]
    assert len(errors) == 1 and "the repository of the running code" in errors[0]
    job = dataclasses.replace(ready["job"], final=True)
    with pytest.raises(destination.StageError, match="repository of the running code"):
        xpass_eval.stage_final(job)
    with pytest.raises(destination.StageError, match="repository of the running code"):
        xpass_eval.stage_final(job, script=Path(script.__file__))
    # The results and the access log belong to the repository of the code.
    elsewhere = dataclasses.replace(job, root=root / "data")
    with pytest.raises(destination.StageError, match="root .* is another folder"):
        xpass_eval.stage_final(elsewhere, code_repo=root)
    with pytest.raises(destination.StageError, match="is not the one of the code"):
        xpass_eval.stage_final(job, code_repo=root / "data")
    assert _log_rows(root) == []
    assert not (root / "data" / "xpass" / "predictions" / "test").exists()
    assert not (root / "results" / "xpass" / "test").exists()


def test_running_code_must_be_tracked_files_of_the_repository(ready, tmp_path, monkeypatch):
    root = ready["root"]
    job = dataclasses.replace(ready["job"], final=True)
    package, tool = root / "src" / "package.py", root / "scripts" / "tool.py"
    for file in (package, tool):
        file.parent.mkdir()
        file.write_text("x = 1\n")
    monkeypatch.setattr(xpass_eval, "__file__", str(package))
    # In the folder of the repository, but not in its commit.
    with pytest.raises(destination.StageError, match="package.py is not a tracked file"):
        xpass_eval.check_running_code(job, tool)
    _git(root, "add", "src/package.py")
    _git(root, "commit", "-q", "-m", "package")
    with pytest.raises(destination.StageError, match="tool.py is not a tracked file"):
        xpass_eval.check_running_code(job, tool)
    xpass_eval.check_running_code(job)
    _git(root, "add", "scripts/tool.py")
    _git(root, "commit", "-q", "-m", "tool")
    xpass_eval.check_running_code(job, tool)
    # A script of another repository, and one outside every repository.
    other = tmp_path / "other"
    (other / "scripts").mkdir(parents=True)
    (other / "scripts" / "tool.py").write_text("x = 2\n")
    with pytest.raises(destination.StageError, match="is not in the repository"):
        xpass_eval.check_running_code(job, other / "scripts" / "tool.py")
    _git(other, "init", "-q")
    _git(other, "add", "scripts")
    _git(other, "commit", "-q", "-m", "first")
    with pytest.raises(destination.StageError, match="is not in the repository"):
        xpass_eval.check_running_code(job, other / "scripts" / "tool.py")


def test_final_needs_a_clean_tree(ready):
    root = ready["root"]
    with (root / "configs" / "budgets.yaml").open("a") as f:
        f.write("# a change\n")
    assert ready["run"]("final") == 1
    _git(root, "checkout", "configs/budgets.yaml")
    # A code file that git does not track is not part of the commit either.
    (root / "configs" / "new.yaml").write_text("a: 1\n")
    assert ready["run"]("final") == 1
    assert _log_rows(root) == []
    assert not (root / "data" / "xpass" / "predictions" / "test").exists()
    (root / "configs" / "new.yaml").unlink()
    assert ready["run"]("final") == 0


def test_final_needs_every_input_before_the_split_is_read(workspace, ready):
    # No fitted references.
    assert workspace["run"]("final") == 1
    assert _log_rows(workspace["root"]) == []
    assert not (workspace["root"] / "data" / "xpass" / "predictions").exists()
    # A class fit is not there.
    root = ready["root"]
    _remove_fit(root, "GMM4-5__failed")
    _git(root, "commit", "-q", "-am", "without one fit")
    assert ready["run"]("final") == 1
    assert _log_rows(root) == []
    assert not (root / "data" / "xpass" / "predictions" / "test").exists()
    # The same run with the absence allowed goes through, without that forecaster.
    assert ready["run"]("final", "--allow-missing", "GMM4-5") == 0
    record = json.loads((root / "results" / "xpass" / "test" / "final.json").read_text())
    assert "GMM4-5" not in record["forecasters"]
    assert record["left_out"] == ["GMM4-5 (full)", "GMM4-5 (prepass)"]


def test_final_scores_the_test_split_one_time(ready, capsys):
    root, run = ready["root"], ready["run"]
    commit = _git(root, "rev-parse", "HEAD")
    test = _rows(ready["frame"], "test")
    references = root / "data" / "xpass" / "references"
    fitted_before = {file.name: file.stat().st_mtime_ns for file in references.iterdir()}

    assert run("final") == 0
    rows = _log_rows(root)
    names = _name_rows(rows)
    forecast_rows = rows[: len(rows) - len(names)]
    folder = "data/xpass/predictions/test"
    # The pass list, one read of the columns of each input, and one row per forecast.
    assert [row["output"] for row in forecast_rows] == [
        f"{folder}/passes.parquet",
        folder,
        *(f"{folder}/{name}__full.npz" for name in FORECASTERS),
        folder,
        *(f"{folder}/{name}__prepass.npz" for name in FORECASTERS),
    ]
    assert all(row["split"] == "test" and row["git_commit"] == commit for row in rows)
    assert all(row["n_passes"] == str(len(test)) for row in forecast_rows)
    # Then the reads of the event files for the names of the listed players.
    assert names and rows[-len(names) :] == names
    assert all(row["n_passes"] == "0" and row["model_file"] == "" for row in names)
    by_output = {row["output"]: row for row in rows}
    row = by_output[f"{folder}/CYL-4__full.npz"]
    assert row["model_file"] == (
        "results/models/xpass/CYL-4__completed.json;results/models/xpass/CYL-4__failed.json"
    )
    assert row["model_sha256"] == ";".join(
        file_sha256(root / f) for f in row["model_file"].split(";")
    )
    assert by_output[f"{folder}/boosting__prepass.npz"]["model_file"] == (
        "data/xpass/references/boosting__prepass.joblib"
    )
    assert by_output[f"{folder}/passes.parquet"]["model_file"] == ""

    # The outputs of the final scoring.
    ids = pd.read_parquet(root / folder / "passes.parquet")
    assert ids["event_id"].tolist() == test["event_id"].tolist()
    tables = root / "results" / "tables" / "xpass" / "test"
    for stem in ("metrics_full", "metrics_prepass", "paired_within_budget", "paired_vs_references"):
        assert (tables / f"{stem}.csv").exists() and (tables / f"{stem}.tex").exists()
    assert (tables / "face_validity.csv").exists()
    assert (root / "results" / "figures" / "xpass" / "test" / "reliability.pdf").exists()
    # The completion surface belongs to the validation run.
    assert not (root / "results" / "figures" / "xpass" / "completion_surface.pdf").exists()
    summary = json.loads((root / "results" / "xpass" / "test" / "CYL-4__full.json").read_text())
    assert summary["final"] is True and summary["split"] == "test" and summary["n"] == len(test)
    assert summary["git_dirty"] is False and summary["git_untracked_code"] == []
    metadata = json.loads((tables / "metadata.json").read_text())
    assert metadata["bootstrap"]["seed_keys"] == [82] and metadata["final"] is True
    final = json.loads((root / "results" / "xpass" / "test" / "final.json").read_text())
    assert final["forecasters"] == sorted(FORECASTERS) and final["left_out"] == []
    # The record has the commit and the time of the run, and it is a first run.
    assert final["git_commit"] == final["metrics_git_commit"] == commit
    started, finished = (
        datetime.fromisoformat(final[key]) for key in ("started_utc", "finished_utc")
    )
    assert started.utcoffset().total_seconds() == 0 and started <= finished
    assert datetime.fromisoformat(rows[0]["utc_time"]) >= started
    assert final["resumed"] is False and final["earlier_run"] is None

    # The references are the saved files: nothing was fitted, and the forecast of the
    # test passes is the one of the saved estimator.
    assert {file.name: file.stat().st_mtime_ns for file in references.iterdir()} == fitted_before
    record = json.loads((root / "results" / "xpass" / "references.json").read_text())
    entry = next(
        e for e in record["references"] if (e["reference"], e["input"]) == ("boosting", "full")
    )
    reference = load_reference(root / entry["estimator_file"], entry["estimator_sha256"])
    direct = reference.predict(raw_inputs(test[["s_x", "s_y", "ell", "theta"]], "full"))
    assert np.array_equal(_prediction(root, "test", "boosting", "full")[0]["unclipped"], direct)

    # A second final scoring is refused, and nothing changes.
    files = sorted((root / folder).iterdir()) + sorted(tables.iterdir())
    before = [file.stat().st_mtime_ns for file in files]
    capsys.readouterr()
    assert run("final") == 1
    assert [file.stat().st_mtime_ns for file in files] == before
    assert len(_log_rows(root)) == len(rows)
    # Without its record the stage builds the tables again from the saved forecasts,
    # but it computes no forecast of the test passes a second time. The code has a new
    # commit by then, and the record shows both.
    (root / "results" / "xpass" / "test" / "final.json").unlink()
    with (root / "configs" / "budgets.yaml").open("a") as f:
        f.write("# a change after the first run\n")
    _git(root, "commit", "-q", "-am", "a change")
    later = _git(root, "rev-parse", "HEAD")
    assert later != commit
    assert run("final") == 0
    assert "CYL-4 (full): refused" in capsys.readouterr().out
    arrays = sorted((root / folder).glob("*.npz"))
    assert [file.stat().st_mtime_ns for file in files[: len(arrays) + 0]] == before[: len(arrays)]
    again = _log_rows(root)
    # The only new rows are the reads of the names, made again for the table.
    assert again[: len(rows)] == rows and len(again) == len(rows) + len(names)
    assert _name_rows(again[len(rows) :]) == again[len(rows) :]
    assert all(row["git_commit"] == later for row in again[len(rows) :])
    final = json.loads((root / "results" / "xpass" / "test" / "final.json").read_text())
    assert final["resumed"] is True
    assert final["git_commit"] == final["metrics_git_commit"] == later
    assert final["earlier_run"]["n_log_rows"] == len(forecast_rows)
    assert final["earlier_run"]["forecast_git_commits"] == [commit]
    assert final["earlier_run"]["same_commit_as_this_run"] is False
    assert final["earlier_run"]["first_utc_time"] == rows[0]["utc_time"]
    summary = json.loads((root / "results" / "xpass" / "test" / "CYL-4__full.json").read_text())
    assert summary["git_commit"] == later
    # A logged forecast whose file is gone is not computed again either.
    (root / "results" / "xpass" / "test" / "final.json").unlink()
    (root / folder / "CYL-4__full.npz").unlink()
    assert run("final") == 1
    assert not (root / folder / "CYL-4__full.npz").exists() and len(_log_rows(root)) == len(again)


def test_final_with_a_tracked_access_log(tmp_path):
    made = make_workspace(tmp_path, tracked_log=True)
    root = made["root"]
    assert made["run"]("references") == 0
    assert _git(root, "status", "--porcelain", "--untracked-files=no") == ""
    assert made["run"]("final") == 0
    rows = _log_rows(root)
    assert len(rows) - len(_name_rows(rows)) == 1 + 1 + 2 + 2 * len(FORECASTERS)
    assert _name_rows(rows)
    # The committed row is still the first row, and only the log differs from the commit.
    committed = _git(root, "show", f"HEAD:{LOG}")
    assert (root / LOG).read_text().startswith(committed)
    assert _git(root, "status", "--porcelain", "--untracked-files=no").split() == ["M", LOG]
    for file in ("CYL-4__full.json", "final.json"):
        record = json.loads((root / "results" / "xpass" / "test" / file).read_text())
        assert record["git_dirty"] is False and record["git_dirty_ignores"] == LOG
        assert record["access_log_state"] == "rows added since the commit"
    # A change in a committed row closes the lock.
    (root / "results" / "xpass" / "test" / "final.json").unlink()
    log = root / LOG
    log.write_bytes(log.read_bytes().replace(b"IND-2__test.json", b"IND-9__test.json"))
    assert made["run"]("final") == 1


def test_face_validity_table_of_the_final_stage(ready, monkeypatch):
    root = ready["root"]
    reads = []
    read = xpass_tables.read_json_gz

    def read_logged(path):
        # The row of the access log is there before the event file is opened.
        reads.append((path, _log_rows(root)[-1]))
        return read(path)

    monkeypatch.setattr(xpass_tables, "read_json_gz", read_logged)
    assert ready["run"]("final") == 0
    test = _rows(ready["frame"], "test")
    folder = root / "results" / "tables" / "xpass" / "test"
    table = pd.read_csv(folder / "face_validity.csv")
    assert list(table.columns) == xpass_tables.FACE_COLUMNS
    assert table["group"].tolist() == ["highest"] * 3 + ["lowest"] * 3
    assert table["rank"].tolist() == [1, 2, 3, 1, 2, 3]
    p = _prediction(root, "test", "CYL-4", "full")[0]["probability"]
    q = _prediction(root, "test", "boosting", "full")[0]["probability"]
    known = test["player_id"].notna().to_numpy()
    y = test["completed"].to_numpy(dtype=float)
    players = test.loc[known, "player_id"].astype(int).to_numpy()
    expected = pd.DataFrame({"player": players, "above": (y - p)[known], "other": (y - q)[known]})
    expected = 100 * expected.groupby("player").mean()
    ranked = expected.sort_values("above", ascending=False)
    assert table["player_id"].tolist() == [*ranked.index[:3], *ranked.index[::-1][:3]]
    for _, row in table.iterrows():
        mine = test[test["player_id"] == row["player_id"]]
        assert row["n_passes"] == len(mine) >= 5
        assert row["completion_rate"] == pytest.approx(mine["completed"].mean())
        assert row["above_expected_per_100"] == pytest.approx(
            expected.loc[row["player_id"], "above"]
        )
        assert row["reference_above_expected_per_100"] == pytest.approx(
            expected.loc[row["player_id"], "other"]
        )
        # The event files of the toy project name the players with an even id only.
        if row["player_id"] % 2 == 0:
            assert row["player"] == f"Player {row['player_id']}"
        else:
            assert pd.isna(row["player"])
    text = (folder / "face_validity.tex").read_text()
    assert text.startswith("% Caption: Sanity look, not a result")
    record = json.loads((folder / "face_validity.json").read_text())
    assert record["caption"].startswith("Sanity look, not a result")
    assert record["model"] == "CYL-4" and record["reference"] == "boosting"
    assert record["n_passes_without_player"] == int((~known).sum()) > 0
    assert record["n_players_eligible"] == 12

    # The names: one logged read per event file, files of test matches only, and no
    # more files than the smallest set of matches in which every listed player passed.
    listed = set(table["player_id"])
    names = _name_rows(_log_rows(root))
    commit = _git(root, "rev-parse", "HEAD")
    assert len(reads) == len(names) == len(record["event_files_read"]) >= 1
    played = {
        int(match_id): set(rows["player_id"].dropna().astype(int)) & listed
        for match_id, rows in test.groupby("match_id")
    }
    fewest = next(
        size
        for size in range(1, len(played) + 1)
        if any(
            set().union(*(played[m] for m in some)) == listed
            for some in itertools.combinations(played, size)
        )
    )
    assert len(reads) == fewest
    looked_up = 0
    for (path, last_row), row, shown in zip(reads, names, record["event_files_read"], strict=True):
        assert last_row == row and path == root / shown
        match_id = int(path.name.removesuffix(".json.gz"))
        assert match_id in played and shown == f"data/raw/events/{match_id}.json.gz"
        assert row["split"] == "test" and row["git_commit"] == commit
        assert row["n_passes"] == "0" and row["model_file"] == row["model_sha256"] == ""
        n = int(row["output"].removeprefix(f"{FACE_TABLE} (names of ").split()[0])
        assert row["output"] == f"{FACE_TABLE} (names of {n} listed players only, from {shown})"
        looked_up += n
    assert looked_up == len(listed)
    # Only the names of the listed players are in the outputs.
    assert set(table["player"].dropna()) == {f"Player {i}" for i in listed if i % 2 == 0}
    assert record["n_players_named"] == sum(i % 2 == 0 for i in listed)


def test_names_are_not_read_from_a_locked_split_outside_the_final_stage(ready):
    job = ready["job"]
    scored = xpass_eval.Scored(pd.DataFrame(), {}, {}, {})
    with pytest.raises(LockedSplitError):
        xpass_tables.write_face_validity(job, "test", scored)
    assert _log_rows(ready["root"]) == []


# ----- the table of the players, by hand -----------------------------------------------


def test_face_validity_by_hand():
    ids = pd.DataFrame(
        {
            "player_id": pd.array([1, 1, 1, 1, 2, 2, 2, 2, 3, 3, 3, 3, 4, 4, pd.NA], dtype="Int64"),
            "completed": [1, 1, 1, 0, 1, 0, 0, 0, 1, 1, 0, 0, 1, 1, 1],
        }
    )
    p = np.full(len(ids), 0.5)
    q = np.full(len(ids), 0.25)
    table = xpass_tables.face_validity_table(ids, p, q, min_passes=4, n_listed=1)
    # Player 1: 3 of 4 completed, expected 2: +1 per 4 passes = +25 per 100. Player 2:
    # 1 of 4: -25. Player 4 has 2 passes only, and the pass without a player is dropped.
    assert table["player_id"].tolist() == [1, 2]
    assert table["group"].tolist() == ["highest", "lowest"]
    assert table["n_passes"].tolist() == [4, 4]
    assert table["completion_rate"].tolist() == [0.75, 0.25]
    assert table["above_expected_per_100"].tolist() == [25.0, -25.0]
    assert table["reference_above_expected_per_100"].tolist() == [50.0, 0.0]
    # Three players and two places on each side: no player is listed two times.
    table = xpass_tables.face_validity_table(ids, p, q, min_passes=4, n_listed=2)
    assert table["player_id"].tolist() == [1, 3, 2]
    assert table["group"].tolist() == ["highest", "highest", "lowest"]


def test_player_names_come_from_the_event_file_of_one_match(tmp_path, monkeypatch):
    events = tmp_path / "events"
    events.mkdir()
    content = [
        {"type": {"name": "Half Start"}},
        {"player": {"id": 7, "name": "A Seven"}},
        {"player": {"id": 9, "name": "B Nine"}},
        {"player": {"id": 21, "name": "Not Listed"}},
    ]
    for match_id in (501, 502):
        with gzip.open(events / f"{match_id}.json.gz", "wt", encoding="utf-8") as f:
            json.dump(content, f)
    opened, calls = [], []
    read = xpass_tables.read_json_gz
    monkeypatch.setattr(
        xpass_tables, "read_json_gz", lambda path: opened.append(path) or read(path)
    )
    names = xpass_tables.player_names(
        tmp_path,
        {7: 501, 9: 501, 11: 501, 13: 777},
        before_read=lambda path, wanted: calls.append((path, set(wanted), list(opened))),
    )
    # Player 11 is not in the file and match 777 has no file. The player 21 is in the
    # file but not asked for, and the file of match 502 is not opened.
    assert names == {7: "A Seven", 9: "B Nine"}
    assert opened == [events / "501.json.gz"]
    # The call comes before the file is opened, with the players looked up in it.
    assert calls == [(events / "501.json.gz", {7, 9, 11}, [])]


def test_name_matches_by_hand():
    ids = pd.DataFrame(
        {
            "match_id": [10, 10, 11, 11, 11, 12, 12, 13, 13],
            "player_id": pd.array([1, 2, 2, 3, 4, 1, 5, 5, pd.NA], dtype="Int64"),
        }
    )
    # Match 11 has three of the listed players, then 10 and 12 have one each that is
    # left (player 1): the smaller match id is taken. Player 5 is not listed, so the
    # matches 12 and 13 are not needed, and player 9 has no pass.
    assert xpass_tables.name_matches(ids, {1, 2, 3, 4, 9}) == {2: 11, 3: 11, 4: 11, 1: 10}
    assert xpass_tables.name_matches(ids, {5}) == {5: 12}
    assert xpass_tables.name_matches(ids, set()) == {}


# ----- smoke run -----------------------------------------------------------------------


def test_a_smoke_run_is_refused_inside_the_project_folder(workspace):
    with pytest.raises(SystemExit):
        workspace["run"]("references", "--smoke")
    assert not (workspace["root"] / "data" / "xpass" / "references").exists()


def test_a_smoke_run_marks_its_outputs(workspace):
    root, config = workspace["root"], workspace["config"]

    def run(stage, *extra):
        # The repository of the code is another folder than the root of the outputs.
        arguments = [stage, "--config", str(config), "--root", str(root), "--repo", str(ROOT)]
        return script.main([*arguments, "--jobs", "1", *extra])

    for stage in ("references", "predict", "metrics", "nc2", "figures"):
        assert run(stage, "--smoke") == 0, stage
    record = json.loads((root / "results" / "xpass" / "references.json").read_text())
    assert record["smoke"]["note"].startswith("SMOKE RUN")
    assert {entry["data"]["n_training"] for entry in record["references"]} == {300}
    assert {entry["data"]["n_validation"] for entry in record["references"]} == {100}
    ids = pd.read_parquet(root / "data" / "xpass" / "predictions" / "val" / "passes.parquet")
    assert len(ids) == 100
    # The subsample keeps the order of the pass table.
    val = _rows(workspace["frame"], "val")
    position = pd.Series(np.arange(len(val)), index=val["event_id"])
    assert (np.diff(position[ids["event_id"]].to_numpy()) > 0).all()
    summary = json.loads((root / "results" / "xpass" / "val" / "CYL-4__full.json").read_text())
    assert summary["smoke"]["rows"] == 100 and summary["n"] == 100
    tex = (root / "results" / "tables" / "xpass" / "val" / "metrics_full.tex").read_text()
    assert "SMOKE RUN" in tex
    assert json.loads((root / "results" / "xpass" / "nc2.json").read_text())["smoke"]["rows"] == 100
    # A run without the option does not mix with the smoke outputs.
    assert run("metrics") == 1 and run("predict") == 1
    # The final scoring is never a smoke run.
    assert run("final", "--smoke") == 1
    assert _log_rows(root) == []
