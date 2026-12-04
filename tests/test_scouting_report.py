"""The example team report: start ellipses, arrows, the choice of the team and the stage."""

import gzip
import importlib.util
import json
import subprocess
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml
from scipy import stats

from cylmix.decision import scouting_report as report
from cylmix.decision.destination import StageError
from cylmix.models import CYL, IND
from cylmix.provenance import file_sha256
from model_helpers import random_cyl, random_ind

ROOT = Path(__file__).resolve().parents[1]
MODEL = "CYL-3"
FIGURE = "results/figures/scouting/team_report_CYL-3"
WEIGHTS = "results/scouting/weights/CYL-3__n20.csv"


def _load_script(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


script = _load_script("06c_retrieval")


def _git(repo, *arguments):
    options = ["-c", "user.name=test", "-c", "user.email=test@example.com"]
    options += ["-c", "commit.gpgsign=false", "-c", "core.hooksPath=/dev/null"]
    subprocess.run(["git", "-C", str(repo), *options, *arguments], check=True, capture_output=True)


# ----- the components ------------------------------------------------------------------


def _direction_integrals(mu, kappa, n=20_000):
    """E[u] and Cov[u] of a von Mises direction by the rectangle rule on a fine grid."""
    theta = -np.pi + 2 * np.pi * (np.arange(n) + 0.5) / n
    weight = stats.vonmises.pdf(theta, kappa, loc=mu) * 2 * np.pi / n
    u = np.column_stack([np.cos(theta), np.sin(theta)])
    mean = weight @ u
    centred = u - mean
    return mean, (centred * weight[:, None]).T @ centred


@pytest.mark.parametrize("kappa", [0.0, 0.3, 2.0, 15.0, 400.0])
def test_direction_moments_against_numerical_integrals(kappa):
    mu = np.array([-2.5, 0.0, 0.7, 3.1])
    mean, cov = report.direction_moments(mu, np.full(4, kappa))
    for k in range(4):
        expected_mean, expected_cov = _direction_integrals(mu[k], kappa)
        np.testing.assert_allclose(mean[k], expected_mean, rtol=0, atol=1e-10)
        np.testing.assert_allclose(cov[k], expected_cov, rtol=0, atol=1e-10)
    if kappa == 0.0:
        # A uniform direction: mean 0 and covariance I / 2.
        np.testing.assert_allclose(mean, 0.0, atol=1e-15)
        np.testing.assert_allclose(cov, np.tile(np.eye(2) / 2, (4, 1, 1)), atol=1e-15)


def test_start_moments_by_the_law_of_total_covariance_and_by_sampling():
    rng = np.random.default_rng(11)
    model = random_cyl(rng, 3)
    mean, cov = report.start_moments(model)
    assert mean.shape == (3, 2) and cov.shape == (3, 2, 2)
    for k in range(3):
        mean_u, cov_u = _direction_integrals(model.mu[k], model.kappa[k])
        b = model.B[k, :2, :]
        np.testing.assert_allclose(mean[k], model.alpha[k, :2] + b @ mean_u, rtol=0, atol=1e-9)
        np.testing.assert_allclose(
            cov[k], model.cov[k, :2, :2] + b @ cov_u @ b.T, rtol=0, atol=1e-9
        )
    # Passes drawn from the model: the moments of the start points of each component.
    z, _, labels = model.sample(600_000, np.random.default_rng(12))
    for k in range(3):
        start = z[labels == k, :2]
        scale = np.sqrt(np.diag(cov[k]))
        np.testing.assert_allclose(start.mean(axis=0), mean[k], rtol=0, atol=0.02 * scale.max())
        np.testing.assert_allclose(np.cov(start.T), cov[k], rtol=0.03, atol=0.03 * scale.max() ** 2)
    # The link B widens the start region: the covariance is larger than S_ss.
    extra = cov - model.cov[:, :2, :2]
    assert (
        np.all(np.linalg.eigvalsh(extra) > -1e-12) and np.trace(extra, axis1=1, axis2=2).min() > 0
    )


def test_start_moments_of_a_model_without_link_are_its_gaussians():
    model = random_ind(np.random.default_rng(13), 4)
    assert isinstance(model, IND)
    mean, cov = report.start_moments(model)
    np.testing.assert_allclose(mean, model.alpha[:, :2], rtol=0, atol=1e-15)
    np.testing.assert_allclose(cov, model.cov[:, :2, :2], rtol=0, atol=1e-15)
    np.testing.assert_allclose(report.typical_length(model), np.exp(model.alpha[:, 2]), rtol=1e-15)


def test_typical_length_is_the_median_length_in_the_mean_direction():
    rng = np.random.default_rng(14)
    model = random_cyl(rng, 2)
    length = report.typical_length(model)
    direction = np.column_stack([np.cos(model.mu), np.sin(model.mu)])
    expected = np.exp(model.alpha[:, 2] + (model.B[:, 2, :] * direction).sum(axis=1))
    np.testing.assert_allclose(length, expected, rtol=1e-14)
    z, theta, labels = model.sample(1_500_000, np.random.default_rng(15))
    for k in range(2):
        gap = np.angle(np.exp(1j * (theta - model.mu[k])))
        near = (labels == k) & (np.abs(gap) < 0.03)
        assert near.sum() > 2_000
        assert np.median(np.exp(z[near, 2])) == pytest.approx(length[k], rel=0.05)


def test_ellipse_axes_by_hand():
    major, minor, angle = report.ellipse_axes(np.diag([9.0, 4.0]))
    assert (major, minor) == (3.0, 2.0) and abs(angle) % 180 == pytest.approx(0.0, abs=1e-9)
    turn = np.radians(30.0)
    rotation = np.array([[np.cos(turn), -np.sin(turn)], [np.sin(turn), np.cos(turn)]])
    cov = np.stack([rotation @ np.diag([25.0, 1.0]) @ rotation.T, np.diag([4.0, 16.0])])
    major, minor, angle = report.ellipse_axes(cov)
    np.testing.assert_allclose(major, [5.0, 4.0], atol=1e-12)
    np.testing.assert_allclose(minor, [1.0, 2.0], atol=1e-12)
    np.testing.assert_allclose(angle % 180, [30.0, 90.0], atol=1e-9)
    # The end of the major axis is on the contour x^T cov^-1 x = 1.
    for k in range(2):
        tip = major[k] * np.array([np.cos(np.radians(angle[k])), np.sin(np.radians(angle[k]))])
        assert tip @ np.linalg.solve(cov[k], tip) == pytest.approx(1.0, abs=1e-12)


# ----- the team ------------------------------------------------------------------------


def test_total_variation_and_the_largest_differences_by_hand():
    league = np.array([0.5, 0.3, 0.2])
    teams = np.array([[0.5, 0.3, 0.2], [0.4, 0.3, 0.3], [0.2, 0.3, 0.5], [0.0, 0.0, 1.0]])
    np.testing.assert_allclose(report.total_variation(teams, league), [0.0, 0.1, 0.3, 0.8])
    difference = np.array([0.02, -0.07, 0.07, -0.01, 0.05])
    # Components 1 and 2 have the same size: the smaller index is first.
    np.testing.assert_array_equal(report.largest_differences(difference, 3), [1, 2, 4])
    np.testing.assert_array_equal(report.largest_differences(difference, 9), [1, 2, 4, 0, 3])


def _weights(rows):
    table = pd.DataFrame(rows, columns=["team_id", "n_passes", "tau", "w0", "w1", "w2"])
    return table


def test_weights_file_is_checked(tmp_path):
    file = tmp_path / "weights.csv"
    good = _weights([[30, 900, 300.0, 0.2, 0.3, 0.5], [20, 800, 300.0, 0.6, 0.3, 0.1]])
    good.to_csv(file, index=False)
    table = report.read_team_weights(file, 3, 1e-8)
    # Sorted by team id.
    assert table["team_id"].tolist() == [20, 30] and table["w0"].tolist() == [0.6, 0.2]
    cases = [
        (good.drop(columns="w2"), 3, "one weight per component"),
        (good, 2, "not expected \\['w2'\\]"),
        (good.drop(columns="tau"), 3, "missing \\['tau'\\]"),
        (pd.concat([good, good]), 3, "one row per team"),
        (good.iloc[:0], 3, "one row per team"),
        (good.assign(w0=[0.2, 0.7]), 3, "do not sum to 1"),
        (good.assign(w0=[-0.1, 0.6], w1=[0.6, 0.3]), 3, "non-negative"),
        (good.assign(w1=[np.nan, 0.3]), 3, "finite"),
    ]
    for frame, n_components, message in cases:
        frame.to_csv(file, index=False)
        with pytest.raises(StageError, match=message):
            report.read_team_weights(file, n_components, 1e-8)


def _match(match_id, home, away):
    return {
        "match_id": match_id,
        "home_team": {"home_team_id": home[0], "home_team_name": home[1]},
        "away_team": {"away_team_id": away[0], "away_team_name": away[1]},
    }


def _raw(root, lists):
    for (competition, season), matches in lists.items():
        folder = root / "data" / "raw" / "matches" / str(competition)
        folder.mkdir(parents=True, exist_ok=True)
        with gzip.open(folder / f"{season}.json.gz", "wt", encoding="utf-8") as f:
            json.dump(matches, f)


def test_team_names_come_from_training_matches_only(tmp_path):
    experiment = yaml.safe_load((ROOT / "configs" / "experiment.yaml").read_text())
    _raw(
        tmp_path,
        {
            (2, 27): [
                _match(1, (20, "Reds"), (30, "Blues")),
                _match(2, (40, "Greens"), (20, "Reds")),
                _match(3, (50, "Greys"), (60, "Whites")),
            ],
            (11, 27): [_match(4, (70, "Blancos"), (80, "Rojos"))],
            # An external competition is never looked at.
            (9, 27): [_match(5, (90, "Schwarz"), (20, "Reds"))],
        },
    )
    splits = {"1": "train", "2": "test", "3": "val", "4": "train", "5": "external"}
    raw = tmp_path / "data" / "raw"
    names = report.team_names(raw, experiment, splits, "train", {20, 30, 40, 50, 80, 90})
    # 40 plays in a test match only, 50 in a validation match only, 90 is external.
    assert names == {20: "Reds", 30: "Blues", 80: "Rojos"}
    assert report.team_names(raw, experiment, splits, "train", {70}) == {70: "Blancos"}
    assert report.team_names(raw, experiment, {}, "train", {20}) == {}


# ----- the stage -----------------------------------------------------------------------


def make_workspace(root, rows):
    """A model, a weights file, match lists, the split manifest, configs and a git tree."""
    configs = root / "configs"
    configs.mkdir(parents=True)
    for name in ("experiment.yaml", "budgets.yaml", "main_experiment.yaml"):
        (configs / name).write_text((ROOT / "configs" / name).read_text())
    config = yaml.safe_load((ROOT / "configs" / "retrieval.yaml").read_text())
    config["report"].update(model=MODEL, n_components=2)
    (configs / "retrieval.yaml").write_text(yaml.safe_dump(config, sort_keys=False))
    model = random_cyl(np.random.default_rng(21), 3)
    model = CYL(np.array([0.5, 0.3, 0.2]), model.alpha, model.B, model.cov, model.mu, model.kappa)
    (root / "results" / "models").mkdir(parents=True)
    (root / "results" / "models" / f"{MODEL}.json").write_text(model.to_json())
    if rows is not None:
        (root / WEIGHTS).parent.mkdir(parents=True)
        _weights(rows).to_csv(root / WEIGHTS, index=False)
    _raw(
        root,
        {
            (2, 27): [
                _match(1, (20, "Reds"), (30, "Blues")),
                _match(2, (40, "Greens"), (20, "Reds")),
            ]
        },
    )
    (root / "data" / "processed").mkdir(parents=True)
    manifest = {"splits": {"1": "train", "2": "test"}}
    (root / "data" / "processed" / "splits.json").write_text(json.dumps(manifest))
    (root / ".gitignore").write_text("data/\n")
    _git(root, "init", "-q")
    _git(root, "add", ".gitignore", "configs", "results/models")
    _git(root, "commit", "-q", "-m", "first")

    def run():
        arguments = ["--config", str(configs / "retrieval.yaml"), "--root", str(root)]
        return script.main(["report", *arguments, "--repo", str(root)])

    return model, run


ROWS = [
    # The league weights are (0.5, 0.3, 0.2).
    [40, 700, 300.0, 0.20, 0.30, 0.50],
    [30, 900, 300.0, 0.45, 0.36, 0.19],
    [20, 800, 300.0, 0.10, 0.32, 0.58],
]


def test_report_of_the_team_that_differs_most(tmp_path, capsys):
    model, run = make_workspace(tmp_path, ROWS)
    assert run() == 0
    files = [tmp_path / f"{FIGURE}.{suffix}" for suffix in ("pdf", "png", "csv", "json")]
    assert capsys.readouterr().out.splitlines() == [f"{file}: written" for file in files]
    assert all(file.stat().st_size > 0 for file in files)
    assert files[1].read_bytes()[:8] == b"\x89PNG\r\n\x1a\n"

    # Total variation: team 40 0.3, team 30 0.06, team 20 0.4.
    record = json.loads(files[3].read_text())
    assert record["team_id"] == 20 and record["team"] == "Reds" and record["team_named"] is True
    assert record["total_variation"] == pytest.approx(0.4)
    assert record["tau"] == 300.0 and record["n_passes"] == 800 and record["n_teams"] == 3
    assert record["n_matches"] == 20 and record["model"] == MODEL
    assert record["components"] == [0, 2] and record["n_components"] == 2
    assert [row["team_id"] for row in record["total_variation_of_the_next_teams"]] == [20, 40, 30]
    assert record["weights_sha256"] == file_sha256(tmp_path / WEIGHTS)
    assert record["model_sha256"] == file_sha256(tmp_path / "results/models/CYL-3.json")
    assert record["master_seed"] == 20261115 and "git_commit" in record

    numbers = pd.read_csv(files[2])
    assert list(numbers.columns) == report.NUMBER_COLUMNS
    assert numbers["rank"].tolist() == [1, 2] and numbers["component"].tolist() == [0, 2]
    assert (numbers["team_id"] == 20).all() and (numbers["team"] == "Reds").all()
    np.testing.assert_allclose(numbers["weight_league"], [0.5, 0.2])
    np.testing.assert_allclose(numbers["weight_team"], [0.10, 0.58])
    np.testing.assert_allclose(numbers["difference"], [-0.40, 0.38])
    mean, cov = report.start_moments(model)
    length = report.typical_length(model)
    for row in numbers.itertuples():
        k = row.component
        np.testing.assert_allclose([row.start_x, row.start_y], mean[k], rtol=1e-12)
        np.testing.assert_allclose(
            [row.cov_xx, row.cov_xy, row.cov_yy], cov[k][[0, 0, 1], [0, 1, 1]], rtol=1e-12
        )
        values = np.linalg.eigvalsh(cov[k])
        assert row.semi_major_m == pytest.approx(np.sqrt(values[1]), rel=1e-12)
        assert row.semi_minor_m == pytest.approx(np.sqrt(values[0]), rel=1e-12)
        assert row.direction_rad == pytest.approx(model.mu[k], rel=1e-12)
        assert row.direction_deg == pytest.approx(np.degrees(model.mu[k]), rel=1e-12)
        assert row.typical_length_m == pytest.approx(length[k], rel=1e-12)
        # The arrow ends one typical length from the start mean, along mu.
        move = np.array([row.end_x - row.start_x, row.end_y - row.start_y])
        assert np.hypot(*move) == pytest.approx(length[k], rel=1e-10)
        assert np.arctan2(move[1], move[0]) == pytest.approx(model.mu[k], abs=1e-10)


def test_report_without_the_weights_file_is_a_missing_input(tmp_path, capsys):
    _, run = make_workspace(tmp_path, None)
    assert run() == 1
    assert capsys.readouterr().out.splitlines() == ["example report: missing input"]
    assert not (tmp_path / "results" / "figures").exists()


def test_a_team_without_a_training_match_is_shown_by_its_id(tmp_path):
    # Team 40 differs most; its only match is a test match.
    rows = [[40, 700, 300.0, 0.0, 0.0, 1.0], *ROWS[1:]]
    _, run = make_workspace(tmp_path, rows)
    assert run() == 0
    record = json.loads((tmp_path / f"{FIGURE}.json").read_text())
    assert record["team_id"] == 40 and record["team"] == "team 40"
    assert record["team_named"] is False


def test_report_refuses_a_weights_file_with_two_values_of_tau(tmp_path, caplog):
    rows = [ROWS[0], [30, 900, 1000.0, 0.45, 0.36, 0.19], ROWS[2]]
    _, run = make_workspace(tmp_path, rows)
    assert run() == 1
    errors = [record.getMessage() for record in caplog.records if record.levelname == "ERROR"]
    assert len(errors) == 1 and "more than one tau" in errors[0]


def test_ties_of_the_team_go_to_the_smaller_id(tmp_path):
    # Both teams have the same weights, so the same total variation 0.3.
    rows = [[40, 700, 300.0, 0.2, 0.3, 0.5], [20, 800, 300.0, 0.2, 0.3, 0.5]]
    _, run = make_workspace(tmp_path, rows)
    assert run() == 0
    record = json.loads((tmp_path / f"{FIGURE}.json").read_text())
    assert record["team_id"] == 20 and record["total_variation"] == pytest.approx(0.3)
    assert record["n_passes"] == 800
