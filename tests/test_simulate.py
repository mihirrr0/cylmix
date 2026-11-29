"""Synthetic passes of the simulation: seeds, the feasible-only rule, matches and labels."""

import importlib.util
import json
import subprocess
from dataclasses import replace
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy.special import ive

from cylmix.data import load_passes
from cylmix.fitting import load_training_arrays
from cylmix.pitch import MIN_PASS_LENGTH, is_feasible, on_pitch
from cylmix.provenance import file_sha256
from cylmix.simulate import (
    COLUMNS,
    Generator,
    SimulationControls,
    build_sets,
    draw_passes,
    replicate_seeds,
    simulate_replicate,
)
from cylmix.stats import paired_bootstrap
from model_helpers import random_cyl, random_ind

ROOT = Path(__file__).resolve().parents[1]
MASTER_SEED = 20261115
G_IND = Generator("G-IND", "IND-3", 1, False)
G_CYL = Generator("G-CYL", "CYL-3", 2, False)
G_BND = Generator("G-BND", "IND-3", 3, True)
CONTROLS = SimulationControls(
    generators=(G_IND, G_CYL, G_BND),
    n_seeds=3,
    n_train=4000,
    n_held_out=1000,
    passes_per_match=250,
    competition_id=0,
    train_stream="simulation-train",
    held_out_stream="simulation-held-out",
    rejection_block=1500,
)
VALUE_COLUMNS = ["s_x", "s_y", "ell", "theta"]


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def _git(repo, *arguments):
    # No hooks, no signing and no identity from the machine: the commit is self-contained.
    options = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    options += ["-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null"]
    done = subprocess.run(
        ["git", "-C", str(repo), *options, *arguments], check=True, capture_output=True, text=True
    )
    return done.stdout.strip()


@pytest.fixture(scope="module")
def models():
    """An independent and a cylindrical model with a part of their mass off the pitch."""
    return {
        "IND-3": random_ind(np.random.default_rng(3), 3, spread=2.0),
        "CYL-3": random_cyl(np.random.default_rng(4), 3, spread=2.0),
    }


@pytest.fixture(scope="module")
def replicates(models):
    """Seed index 0 and 1 of the three generators."""
    return {
        (generator.name, index): simulate_replicate(
            models[generator.model], generator, index, CONTROLS, MASTER_SEED
        )
        for generator in CONTROLS.generators
        for index in (0, 1)
    }


def _feasible(frame):
    s = frame[["s_x", "s_y"]].to_numpy()
    return is_feasible(s, frame["ell"].to_numpy(), frame["theta"].to_numpy())


# ----- config ------------------------------------------------------------------------------


def test_config_holds_the_design_of_the_rehearsal():
    controls = SimulationControls.from_yaml(ROOT / "configs" / "simulation.yaml")
    assert [(g.name, g.model, g.feasible_only) for g in controls.generators] == [
        ("G-IND", "IND-8", False),
        ("G-CYL", "CYL-8", False),
        ("G-BND", "IND-8", True),
    ]
    assert len({g.key for g in controls.generators}) == 3
    assert (controls.n_seeds, controls.n_train, controls.n_held_out) == (5, 200_000, 50_000)
    assert controls.passes_per_match == 1000
    assert controls.train_stream != controls.held_out_stream
    assert controls.generator("G-BND").feasible_only
    with pytest.raises(ValueError, match="unknown generator"):
        controls.generator("G-XYZ")


@pytest.mark.parametrize(
    "changes",
    [
        {"n_train": 4100},
        {"n_held_out": 999},
        {"n_seeds": 0},
        {"held_out_stream": "simulation-train"},
        {"generators": (G_IND, replace(G_BND, key=1))},
        {"generators": (G_IND, replace(G_BND, name="G-IND"))},
    ],
)
def test_controls_reject_a_wrong_design(changes):
    with pytest.raises(ValueError):
        replace(CONTROLS, **changes)


# ----- seeds -------------------------------------------------------------------------------


@pytest.mark.parametrize("generator", CONTROLS.generators, ids=lambda g: g.name)
def test_replicate_is_fixed_by_the_seed(models, replicates, generator):
    frame, record = replicates[generator.name, 0]
    again, again_record = simulate_replicate(
        models[generator.model], generator, 0, CONTROLS, MASTER_SEED
    )
    pd.testing.assert_frame_equal(frame, again)
    assert record == again_record
    other_master, _ = simulate_replicate(models[generator.model], generator, 0, CONTROLS, 1)
    assert not np.array_equal(frame[VALUE_COLUMNS].to_numpy(), other_master[VALUE_COLUMNS])


def test_replicates_differ_across_seed_indices_generators_and_splits(replicates):
    values = {key: frame[VALUE_COLUMNS].to_numpy() for key, (frame, _) in replicates.items()}
    assert not np.array_equal(values["G-IND", 0], values["G-IND", 1])
    assert not np.array_equal(values["G-CYL", 0], values["G-CYL", 1])
    assert not np.array_equal(values["G-BND", 0], values["G-BND", 1])
    # The two generators on the same model have their own streams.
    assert not np.array_equal(values["G-IND", 0], values["G-BND", 0])
    n = CONTROLS.n_held_out
    for value in values.values():
        train, held_out = value[: CONTROLS.n_train], value[CONTROLS.n_train :]
        assert not np.array_equal(train[:n], held_out)
        # No held-out pass is a copy of a training pass.
        assert not np.isin(held_out[:, 0], train[:, 0]).any()


def test_seed_streams_are_named_children_of_the_master_seed(replicates):
    train, held_out = replicate_seeds(MASTER_SEED, G_BND, 1, CONTROLS)
    assert train.entropy == MASTER_SEED and held_out.entropy == MASTER_SEED
    assert train.spawn_key[1:] == (3, 1) and held_out.spawn_key[1:] == (3, 1)
    assert train.spawn_key[0] != held_out.spawn_key[0]
    record = replicates["G-BND", 1][1]["seed_streams"]
    assert record["train"] == {
        "name": "simulation-train",
        "keys": [3, 1],
        "entropy": MASTER_SEED,
        "spawn_key": list(train.spawn_key),
    }
    assert record["held_out"]["name"] == "simulation-held-out"
    assert record["held_out"]["spawn_key"] == list(held_out.spawn_key)
    spawn_keys = {
        tuple(seed.spawn_key)
        for generator in CONTROLS.generators
        for index in range(CONTROLS.n_seeds)
        for seed in replicate_seeds(MASTER_SEED, generator, index, CONTROLS)
    }
    assert len(spawn_keys) == 2 * 3 * CONTROLS.n_seeds


# ----- table layout ------------------------------------------------------------------------


@pytest.mark.parametrize("generator", CONTROLS.generators, ids=lambda g: g.name)
def test_table_has_matches_of_the_configured_size_and_open_split_labels(replicates, generator):
    frame, record = replicates[generator.name, 0]
    assert list(frame.columns) == list(COLUMNS)
    assert len(frame) == CONTROLS.n_train + CONTROLS.n_held_out
    assert set(frame["split"]) == {"train", "val"}
    assert (frame["split"] == "train").sum() == CONTROLS.n_train
    assert (frame["split"] == "val").sum() == CONTROLS.n_held_out
    assert record["split_labels"] == {"train": "train", "held_out": "val"}
    assert "test access" in record["split_label_note"]

    sizes = frame.groupby("match_id").size()
    assert (sizes == CONTROLS.passes_per_match).all()
    train_matches = set(frame.loc[frame["split"] == "train", "match_id"])
    held_out_matches = set(frame.loc[frame["split"] == "val", "match_id"])
    assert len(train_matches) == record["n_train_matches"] == 16
    assert len(held_out_matches) == record["n_held_out_matches"] == 4
    assert not train_matches & held_out_matches
    assert frame.groupby("match_id")["split"].nunique().eq(1).all()
    assert frame["competition_id"].unique().tolist() == [0]
    assert frame["event_id"].is_unique
    assert frame["event_id"].str.startswith(f"{generator.name}-seed0-").all()

    r = frame["r"].to_numpy()
    theta = frame["theta"].to_numpy()
    np.testing.assert_allclose(r, np.exp(frame["ell"]), rtol=0, atol=0)
    np.testing.assert_allclose(frame["e_x"], frame["s_x"] + r * np.cos(theta), rtol=1e-15)
    np.testing.assert_allclose(frame["e_y"], frame["s_y"] + r * np.sin(theta), rtol=1e-15)
    assert np.all(np.abs(theta) <= np.pi)
    assert set(frame["component"]) == {0, 1, 2}
    assert np.all(np.isfinite(frame[VALUE_COLUMNS].to_numpy()))


# ----- distributions -----------------------------------------------------------------------


def test_every_feasible_only_sample_is_feasible(replicates):
    for index in (0, 1):
        frame, record = replicates["G-BND", index]
        assert _feasible(frame).all()
        assert on_pitch(frame[["s_x", "s_y"]].to_numpy()).all()
        assert on_pitch(frame[["e_x", "e_y"]].to_numpy()).all()
        assert (frame["r"] >= MIN_PASS_LENGTH).all()
        for split, n in (("train", CONTROLS.n_train), ("held_out", CONTROLS.n_held_out)):
            draws = record["draws"][split]
            assert draws["n_kept"] == n and draws["n_draws"] % CONTROLS.rejection_block == 0
            assert n <= draws["n_feasible"] < draws["n_draws"]
            # The block before the last one did not reach n.
            assert draws["n_feasible"] - n < CONTROLS.rejection_block
            assert draws["acceptance_rate"] == draws["n_feasible"] / draws["n_draws"]


def test_plain_generators_keep_every_draw(replicates):
    for name in ("G-IND", "G-CYL"):
        frame, record = replicates[name, 0]
        feasible = _feasible(frame)
        # The test models have mass off the pitch, so the rule of G-BND does something.
        assert 0.3 < feasible.mean() < 0.99
        train = record["draws"]["train"]
        assert train["n_draws"] == train["n_kept"] == CONTROLS.n_train
        assert train["n_feasible"] == feasible[: CONTROLS.n_train].sum()
        assert record["draws"]["held_out"]["n_feasible"] == feasible[CONTROLS.n_train :].sum()
        assert train["acceptance_rate"] is None


def test_rejection_keeps_the_first_feasible_draws_of_the_stream(models):
    model = models["IND-3"]
    draw = draw_passes(model, 700, np.random.default_rng(8), feasible_only=True, block=400)
    rng = np.random.default_rng(8)
    blocks = [model.sample(400, rng) for _ in range(draw.n_draws // 400)]
    z = np.concatenate([block[0] for block in blocks])
    theta = np.concatenate([block[1] for block in blocks])
    feasible = is_feasible(z[:, :2], z[:, 2], theta)
    assert draw.n_feasible == feasible.sum() and feasible[: draw.n_draws - 400].sum() < 700
    np.testing.assert_array_equal(draw.z, z[feasible][:700])
    np.testing.assert_array_equal(draw.theta, theta[feasible][:700])
    assert draw.z.shape == (700, 3) and draw.labels.shape == (700,)


def test_rejection_stops_for_a_model_without_feasible_mass(models):
    parts = models["IND-3"]
    shift = np.array([1.0e4, 0.0, 0.0])
    far = type(parts)(parts.weights, parts.mean + shift, parts.cov, parts.mu, parts.kappa)
    with pytest.raises(ValueError, match="no feasible sample"):
        draw_passes(far, 10, np.random.default_rng(0), feasible_only=True, block=200)


def test_sample_means_of_the_independent_generator_agree_with_the_model(models):
    model = models["IND-3"]
    controls = replace(CONTROLS, n_train=60_000, n_held_out=250)
    frame, _ = simulate_replicate(model, G_IND, 2, controls, MASTER_SEED)
    train = frame[frame["split"] == "train"]
    n = len(train)
    z = train[["s_x", "s_y", "ell"]].to_numpy()
    # E z = sum_j pi_j m_j. The standard error comes from the sample itself.
    error = np.abs(z.mean(axis=0) - model.weights @ model.mean)
    assert np.all(error < 4.0 * z.std(axis=0, ddof=1) / np.sqrt(n))
    # E u(theta) = sum_j pi_j A(kappa_j) u(mu_j) with A = I_1 / I_0.
    ratio = ive(1, model.kappa) / ive(0, model.kappa)
    u = np.column_stack([np.cos(train["theta"]), np.sin(train["theta"])])
    expected = (model.weights * ratio) @ np.column_stack([np.cos(model.mu), np.sin(model.mu)])
    assert np.all(np.abs(u.mean(axis=0) - expected) < 4.0 * u.std(axis=0, ddof=1) / np.sqrt(n))
    shares = np.bincount(train["component"], minlength=3) / n
    assert np.all(np.abs(shares - model.weights) < 4.0 * np.sqrt(0.25 / n))


def test_feasible_only_samples_follow_the_conditioned_model(models):
    model = models["IND-3"]
    kept = draw_passes(model, 30_000, np.random.default_rng(1), feasible_only=True, block=20_000)
    z, theta, _ = model.sample(200_000, np.random.default_rng(2))
    feasible = is_feasible(z[:, :2], z[:, 2], theta)
    reference = z[feasible]
    # Two independent samples of the model conditioned on the feasible set.
    error = np.abs(kept.z.mean(axis=0) - reference.mean(axis=0))
    spread = np.sqrt(
        kept.z.var(axis=0, ddof=1) / len(kept.z) + reference.var(axis=0, ddof=1) / len(reference)
    )
    assert np.all(error < 4.0 * spread)
    rate, p = kept.n_feasible / kept.n_draws, feasible.mean()
    assert abs(rate - p) < 4.0 * np.sqrt(p * (1 - p) * (1 / kept.n_draws + 1 / len(z)))
    # The conditioning moves the mean: the plain model is not the truth of this generator.
    assert np.any(np.abs(kept.z.mean(axis=0) - z.mean(axis=0)) > 6.0 * spread)


# ----- files -------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def written(tmp_path_factory, models):
    """All sets of a small design on disk, written by the script."""
    tmp_path = tmp_path_factory.mktemp("simulate")
    models_dir = tmp_path / "models"
    models_dir.mkdir()
    for name, model in models.items():
        (models_dir / f"{name}.json").write_text(model.to_json())
    with (ROOT / "configs" / "simulation.yaml").open() as f:
        config = yaml.safe_load(f)
    for entry in config["generators"].values():
        entry["model"] = entry["model"].replace("-8", "-3")
    config.update(n_seeds=2, n_train=600, n_held_out=200, passes_per_match=50)
    config["rejection_block"] = 300
    config_file = tmp_path / "simulation.yaml"
    # The order of the generators in the file is the order of the sets.
    config_file.write_text(yaml.safe_dump(config, sort_keys=False))
    repo = tmp_path / "repo"
    repo.mkdir()
    (repo / "code.txt").write_text("version 1\n")
    _git(repo, "init", "-q")
    _git(repo, "add", "code.txt")
    _git(repo, "commit", "-q", "-m", "first")
    arguments = ["--config", str(config_file), "--models-dir", str(models_dir)]
    arguments += ["--data-dir", str(tmp_path / "sim"), "--true-dir", str(tmp_path / "true")]
    arguments += ["--repo", str(repo)]
    _load_script("04_simulate").main(arguments)
    return {"tmp": tmp_path, "models_dir": models_dir, "repo": repo, "config_file": config_file}


def test_script_writes_every_set_with_a_manifest(written, models):
    tmp_path = written["tmp"]
    controls = SimulationControls.from_yaml(written["config_file"])
    files = sorted(
        str(path.relative_to(tmp_path / "sim")) for path in (tmp_path / "sim").rglob("*.*")
    )
    assert files == sorted(
        f"{name}/seed{index}/{leaf}"
        for name in ("G-IND", "G-CYL", "G-BND")
        for index in (0, 1)
        for leaf in ("manifest.json", "passes.parquet")
    )
    for generator in controls.generators:
        source = written["models_dir"] / f"{generator.model}.json"
        true_file = tmp_path / "true" / generator.name / "TRUE.json"
        assert true_file.read_bytes() == source.read_bytes()
        for index in (0, 1):
            folder = tmp_path / "sim" / generator.name / f"seed{index}"
            manifest = json.loads((folder / "manifest.json").read_text())
            expected, record = simulate_replicate(
                models[generator.model], generator, index, controls, MASTER_SEED
            )
            # Read with plain pandas: this synthetic table has no locked rows.
            stored = pd.read_parquet(folder / "passes.parquet")
            np.testing.assert_array_equal(stored[VALUE_COLUMNS], expected[VALUE_COLUMNS])
            assert stored["split"].tolist() == expected["split"].tolist()
            assert stored["event_id"].tolist() == expected["event_id"].tolist()
            for key, value in record.items():
                assert manifest[key] == value
            assert manifest["source_model_sha256"] == file_sha256(source)
            assert manifest["passes_sha256"] == file_sha256(folder / "passes.parquet")
            assert manifest["true_model_file"] == str(true_file)
            assert ("conditioned on the feasible set" in manifest["true_density"]) == (
                generator.feasible_only
            )
            assert manifest["git_commit"] == _git(written["repo"], "rev-parse", "HEAD")
            assert manifest["config"]["n_train"] == 600 and manifest["master_seed"] == MASTER_SEED
    summary = json.loads((tmp_path / "true" / "sets.json").read_text())
    assert [(entry["generator"], entry["seed_index"]) for entry in summary["sets"]] == [
        (name, index) for name in ("G-IND", "G-CYL", "G-BND") for index in (0, 1)
    ]
    assert summary["sets"][-1]["draws"]["train"]["acceptance_rate"] < 1.0


def test_partial_run_leaves_the_summary_alone(written, models):
    tmp_path = written["tmp"]
    before = (tmp_path / "true" / "sets.json").read_bytes()
    stored = (tmp_path / "sim" / "G-CYL" / "seed1" / "passes.parquet").read_bytes()
    arguments = ["--config", str(written["config_file"]), "--repo", str(written["repo"])]
    arguments += ["--models-dir", str(written["models_dir"]), "--true-dir", str(tmp_path / "true")]
    arguments += ["--data-dir", str(tmp_path / "sim"), "--generators", "G-CYL", "--seeds", "1"]
    _load_script("04_simulate").main(arguments)
    assert (tmp_path / "true" / "sets.json").read_bytes() == before
    # The same replicate again: the same bytes.
    assert (tmp_path / "sim" / "G-CYL" / "seed1" / "passes.parquet").read_bytes() == stored
    controls = SimulationControls.from_yaml(written["config_file"])
    with pytest.raises(ValueError, match="seed index"):
        build_sets(
            controls,
            MASTER_SEED,
            models_dir=written["models_dir"],
            data_dir=tmp_path / "sim",
            true_dir=tmp_path / "true",
            config_file=written["config_file"],
            repo=written["repo"],
            seed_indices=[2],
        )


def test_guarded_readers_and_the_fit_read_a_synthetic_table(written):
    passes = written["tmp"] / "sim" / "G-BND" / "seed0" / "passes.parquet"
    train = load_passes(passes)
    held_out = load_passes(passes, splits="val")
    assert len(train) == 600 and set(train["split"]) == {"train"}
    assert len(held_out) == 200 and set(held_out["split"]) == {"val"}
    # No row needs the switch of the locked splits.
    assert len(load_passes(passes, splits=("test", "external"), allow_locked=True)) == 0
    z, theta = load_training_arrays(passes)
    np.testing.assert_array_equal(z, train[["s_x", "s_y", "ell"]].to_numpy())
    np.testing.assert_array_equal(theta, train["theta"].to_numpy())

    values = np.random.default_rng(0).normal(size=(2, 200))
    interval = paired_bootstrap(
        values[0],
        values[1],
        held_out["match_id"],
        held_out["competition_id"],
        master_seed=MASTER_SEED,
        n_resamples=200,
    )
    assert interval.lower < interval.mean_difference < interval.upper


def test_scoring_script_reads_a_synthetic_table_without_the_final_switch(written):
    score_model = _load_script("score_model")
    assert set(score_model.ID_COLUMNS + score_model.MODEL_COLUMNS) <= set(COLUMNS)
    tmp_path = written["tmp"]
    with (ROOT / "configs" / "numerics.yaml").open() as f:
        numerics = yaml.safe_load(f)
    numerics["scoring"].update(
        feasible_mc_samples=20_000, feasible_mc_block=10_000, quadrature_check_passes=20
    )
    numerics_file = tmp_path / "numerics.yaml"
    numerics_file.write_text(yaml.safe_dump(numerics))
    arguments = [str(tmp_path / "true" / "G-BND" / "TRUE.json"), "--split", "val"]
    arguments += ["--passes", str(tmp_path / "sim" / "G-BND" / "seed0" / "passes.parquet")]
    arguments += ["--scores-dir", str(tmp_path / "scores"), "--results-dir", str(tmp_path / "out")]
    arguments += ["--access-log", str(tmp_path / "access_log.csv"), "--jobs", "1"]
    arguments += ["--numerics", str(numerics_file), "--repo", str(written["repo"])]
    score_model.main(arguments)
    summary = json.loads((tmp_path / "out" / "TRUE__val.json").read_text())
    assert summary["n_passes"] == 200 and summary["n_infeasible"] == 0
    assert summary["final"] is False and not (tmp_path / "access_log.csv").exists()
    scores = pd.read_parquet(tmp_path / "scores" / "TRUE__val.parquet")
    assert len(scores) == 200 and np.all(np.isfinite(scores["F_B"]))
