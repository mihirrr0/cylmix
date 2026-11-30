"""The config files parse and hold the fixed values of the experimental design."""

import math
import re
from pathlib import Path

import pytest
import yaml

CONFIG_DIR = Path(__file__).resolve().parents[1] / "configs"


def load(name: str) -> dict:
    with (CONFIG_DIR / name).open() as f:
        return yaml.safe_load(f)


@pytest.mark.parametrize("name", ["budgets.yaml", "numerics.yaml", "experiment.yaml"])
def test_config_parses_to_mapping(name):
    config = load(name)
    assert isinstance(config, dict)
    assert config


def test_budgets_top_level_keys():
    config = load("budgets.yaml")
    assert set(config) == {"hier_children", "gmm4_tolerance", "budgets", "equal_k_ablation"}
    assert [entry["q"] for entry in config["budgets"].values()] == [71, 143, 287, 575]
    assert [entry["gmm4_q"] for entry in config["budgets"].values()] == [74, 149, 284, 569]


def test_numerics_em_controls():
    em = load("numerics.yaml")["em"]
    assert em == {
        "max_iterations": 5000,
        "stop_tolerance": 1e-8,
        "weight_floor": 1e-9,
        "covariance_eigenvalue_floor": 1e-6,
        "ridge": 1e-6,
        "kappa_min": 1e-6,
        "kappa_max": 1e3,
        "min_effective_size": 200,
        "max_reinitializations": 100,
    }
    # PyYAML reads "1e-6" (no dot) as a string. Guard against that spelling.
    for key, value in em.items():
        assert isinstance(value, int | float), key
        assert not isinstance(value, bool), key


def test_numerics_initialization():
    init = load("numerics.yaml")["initialization"]
    assert init == {
        "subsample_size": 100_000,
        "kmeanspp_lambda": 1,
        "resultant_floor": 1e-6,
        "max_lloyd_steps": 10,
        "n_short_runs": 30,
        "short_run_iterations": 5000,
        "n_full_runs": 3,
    }
    assert isinstance(init["resultant_floor"], float)


def test_numerics_gmm4_and_compute():
    config = load("numerics.yaml")
    assert config["gmm4"] == {"covariance_type": "full", "init": "k-means++"}
    assert config["compute"] == {"max_phase_hours": 8, "fallback_sample_size": 500_000}


def test_numerics_scoring():
    scoring = load("numerics.yaml")["scoring"]
    assert scoring == {
        "theta_nodes": 720,
        "panel_nodes": 180,
        "feasible_mc_samples": 5_000_000,
        "feasible_mc_block": 250_000,
        "chunk_rows": 16,
        "feasible_tolerance_m": 1e-9,
        "quadrature_check_passes": 2000,
        "log_g_tolerance": 1e-9,
        "quadrature_check_tolerance": 1e-6,
    }
    assert isinstance(scoring["feasible_tolerance_m"], float)
    assert isinstance(scoring["log_g_tolerance"], float)


def test_numerics_zones():
    zones = load("numerics.yaml")["zones"]
    assert zones == {
        "panel_nodes": 180,
        "convergence_tolerance": 1e-3,
        "convergence_starts": 500,
        "chunk_rows": 16,
    }
    assert isinstance(zones["convergence_tolerance"], float)


def test_experiment_seed_zones_bootstrap():
    config = load("experiment.yaml")
    assert config["master_seed"] == 20261115
    assert config["zone_grid"] == [16, 12]
    assert math.prod(config["zone_grid"]) == 192
    assert config["bootstrap"] == {"n_resamples": 5000, "interval_level": 0.95}


def test_experiment_data_source_is_pinned_to_one_commit():
    source = load("experiment.yaml")["data_source"]
    assert set(source) == {"repository", "commit"}
    assert source["repository"] == "hudl/open-data"
    # A full commit SHA, not a branch name: the data cannot change under the project.
    assert re.fullmatch(r"[0-9a-f]{40}", source["commit"])


def test_experiment_pitch_and_filter():
    config = load("experiment.yaml")
    assert config["pitch"] == {
        "length_m": 105,
        "width_m": 68,
        "statsbomb_x_max": 120,
        "statsbomb_y_max": 80,
    }
    assert config["min_pass_length_m"] == 1.0


def test_experiment_competitions():
    competitions = load("experiment.yaml")["competitions"]
    core = {
        (c["name"], c["competition_id"], c["season_id"], c["matches"]) for c in competitions["core"]
    }
    assert core == {
        ("Premier League", 2, 27, 380),
        ("La Liga", 11, 27, 380),
        ("Serie A", 12, 27, 380),
        ("Ligue 1", 7, 27, 377),
    }
    external = {
        (c["name"], c["competition_id"], c["season_id"], c["matches"])
        for c in competitions["external"]
    }
    assert external == {("Bundesliga", 9, 27, 34), ("FIFA World Cup 2018", 43, 3, 64)}
    assert sum(c["matches"] for c in competitions["core"]) == 1517


def test_experiment_split_reproduces_expected_counts():
    config = load("experiment.yaml")
    split = config["split"]
    assert split["train_fraction"] == 0.70
    assert split["val_fraction"] == 0.15
    assert split["expected_matches"] == {"train": 1061, "val": 227, "test": 229}

    # The split is made inside each competition, so the floors are taken per competition.
    totals = {"train": 0, "val": 0, "test": 0}
    for competition in config["competitions"]["core"]:
        n = competition["matches"]
        n_train = math.floor(split["train_fraction"] * n)
        n_val = math.floor(split["val_fraction"] * n)
        totals["train"] += n_train
        totals["val"] += n_val
        totals["test"] += n - n_train - n_val
    assert totals == split["expected_matches"]


def test_simulation_numerics_keep_the_first_estimation_rule():
    """The controls of the simulation study do not move with those of the main experiment."""
    old = load("numerics_simulation.yaml")
    new = load("numerics.yaml")
    assert set(old) == set(new)
    assert (old["em"]["max_iterations"], old["em"]["stop_tolerance"]) == (1000, 1e-6)
    start = old["initialization"]
    assert (start["n_short_runs"], start["short_run_iterations"], start["n_full_runs"]) == (
        10,
        20,
        3,
    )
    # Everything else is the same in both files.
    for block in ("scoring", "zones", "compute", "gmm4"):
        assert old[block] == new[block]
    for block, keys in (
        ("em", {"max_iterations", "stop_tolerance"}),
        ("initialization", {"n_short_runs", "short_run_iterations"}),
    ):
        assert {k: v for k, v in old[block].items() if k not in keys} == {
            k: v for k, v in new[block].items() if k not in keys
        }
    assert load("simulation.yaml")["numerics"] == "configs/numerics_simulation.yaml"
    assert load("simulation.yaml")["generator_models"] == "results/models/sim/generators"
