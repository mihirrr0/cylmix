"""The rules of the team forecast with few matches (SPEC section 7.4 (a), amendment 10)."""

import numpy as np
import pandas as pd
import pytest

from cylmix.decision import metrics, scouting
from cylmix.decision.baselines import TransitionMatrix, transition_counts
from cylmix.decision.zones import component_zone_masses, zone_probabilities
from cylmix.pitch import N_ZONES
from model_helpers import random_cyl, random_gmm4, random_hier, random_ind

TOLERANCE = 1.0e-12
FAMILIES = {
    "IND": lambda rng: random_ind(rng, 5, spread=1.0),
    "CYL": lambda rng: random_cyl(rng, 4, spread=1.0),
    "HIER": lambda rng: random_hier(rng, 4, spread=1.0),
    "GMM4": lambda rng: random_gmm4(rng, 4),
}


def _starts(rng, n):
    """Starts over the pitch, with points on a border, in a corner and next to a zone line."""
    inside = np.column_stack([rng.uniform(0.5, 104.5, n - 4), rng.uniform(0.5, 67.5, n - 4)])
    special = np.array([[0.0, 20.0], [105.0, 68.0], [52.5, 34.0], [6.5625, 0.3]])
    return np.vstack([inside, special])


@pytest.fixture(scope="module", params=list(FAMILIES))
def family(request):
    rng = np.random.default_rng(len(request.param))
    model = FAMILIES[request.param](rng)
    s = _starts(rng, 40)
    return {"model": model, "s": s, "masses": component_zone_masses(model, s), "rng": rng}


# ----- zone masses of the components ---------------------------------------------------


def test_masses_have_one_table_per_component(family):
    model, masses = family["model"], family["masses"]
    assert masses.shape == (family["s"].shape[0], model.K, N_ZONES)
    assert np.isfinite(masses).all() and (masses >= 0.0).all()


def test_own_weights_give_the_zone_probabilities_of_the_model(family):
    model, s = family["model"], family["s"]
    weights = np.tile(model.weights, (s.shape[0], 1))
    forecast = scouting.mixture_zone_forecasts(family["masses"], weights)
    direct = zone_probabilities(model, s).probabilities
    assert np.abs(forecast - direct).max() < TOLERANCE


def test_random_weights_give_the_zone_probabilities_of_the_override(family):
    model, s = family["model"], family["s"]
    weights = np.random.default_rng(5).dirichlet(np.ones(model.K), size=s.shape[0])
    forecast = scouting.mixture_zone_forecasts(family["masses"], weights)
    direct = zone_probabilities(model, s, weights=weights).probabilities
    assert np.abs(forecast - direct).max() < TOLERANCE
    assert np.abs(forecast.sum(axis=1) - 1.0).max() < TOLERANCE


def test_a_weight_of_zero_removes_a_component(family):
    model, s = family["model"], family["s"]
    weights = np.zeros((s.shape[0], model.K))
    weights[:, 1] = 1.0
    forecast = scouting.mixture_zone_forecasts(family["masses"], weights)
    direct = zone_probabilities(model, s, weights=weights).probabilities
    assert np.abs(forecast - direct).max() < TOLERANCE


def test_many_settings_per_start_are_the_single_settings(family):
    model, s = family["model"], family["s"]
    weights = np.random.default_rng(6).dirichlet(np.ones(model.K), size=(s.shape[0], 3))
    many = scouting.mixture_zone_forecasts(family["masses"], weights)
    assert many.shape == (s.shape[0], 3, N_ZONES)
    for j in range(3):
        single = scouting.mixture_zone_forecasts(family["masses"], weights[:, j, :])
        # The matrix product may add the K terms in another order.
        assert np.abs(many[:, j, :] - single).max() < 1e-15


def test_masses_do_not_depend_on_chunks_and_threads(family):
    model, s = family["model"], family["s"]
    other = component_zone_masses(model, s, chunk_rows=7, n_jobs=2)
    scale = family["masses"].max()
    assert np.abs(other - family["masses"]).max() < TOLERANCE * scale


def test_masses_refuse_a_start_off_the_pitch():
    model = random_ind(np.random.default_rng(0), 2)
    with pytest.raises(ValueError, match="off the pitch"):
        component_zone_masses(model, np.array([[10.0, 10.0], [106.0, 10.0]]))


def test_a_setting_without_mass_is_refused():
    masses = np.ones((2, 3, N_ZONES))
    masses[1, 0] = 0.0
    weights = np.array([[0.2, 0.3, 0.5], [1.0, 0.0, 0.0]])
    with pytest.raises(ValueError, match="not defined"):
        scouting.mixture_zone_forecasts(masses, weights)


# ----- teams and matches ---------------------------------------------------------------


def _matches():
    rows = [
        # team, match, date
        (1, 10, "2016-01-01"),
        (1, 11, "2016-01-08"),
        (1, 12, "2016-01-15"),
        (1, 13, "2016-01-15"),  # same date as match 12: the larger id is the later one
        (2, 20, "2015-12-30"),
        (2, 11, "2016-01-08"),
        (2, 21, "2016-01-20"),
        (2, 22, "2016-01-27"),
    ]
    table = pd.DataFrame(rows, columns=scouting.MATCH_COLUMNS)
    return table.sample(frac=1.0, random_state=0).reset_index(drop=True)


def test_adaptation_matches_are_the_latest_by_date_and_id():
    table = scouting.adaptation_matches(_matches(), 3)
    by_team = {team: rows["match_id"].tolist() for team, rows in table.groupby("team_id")}
    assert by_team == {1: [13, 12, 11], 2: [22, 21, 11]}
    assert table.groupby("team_id")["rank"].apply(list).to_dict() == {1: [0, 1, 2], 2: [0, 1, 2]}
    # A(T, n) is the set of rows with rank < n.
    assert table[(table["team_id"] == 1) & (table["rank"] < 1)]["match_id"].tolist() == [13]


def test_a_team_with_too_few_matches_is_refused():
    with pytest.raises(scouting.ScoutingError, match="fewer than 5"):
        scouting.adaptation_matches(_matches(), 5)


def test_team_matches_counts_the_passes_of_each_team_and_match():
    passes = pd.DataFrame(
        {
            "team_id": [1, 1, 2, 1, 2],
            "match_id": [10, 10, 10, 11, 10],
            "match_date": ["2016-01-01"] * 3 + ["2016-01-08", "2016-01-01"],
        }
    )
    table = scouting.team_matches(passes)
    assert table.to_dict("list") == {
        "team_id": [1, 1, 2],
        "match_id": [10, 11, 10],
        "match_date": ["2016-01-01", "2016-01-08", "2016-01-01"],
        "n_passes": [2, 1, 2],
    }


def _scored(rows):
    return pd.DataFrame(rows, columns=scouting.MATCH_COLUMNS)


def test_date_check_passes_when_every_adaptation_match_is_earlier():
    adaptation = scouting.adaptation_matches(_matches(), 2)
    scored = _scored([(1, 30, "2016-01-16"), (1, 31, "2016-02-01"), (2, 30, "2016-01-28")])
    table = scouting.check_adaptation(adaptation, scored).set_index("team_id")
    assert table.loc[1].to_dict() == {
        "last_adaptation_date": "2016-01-15",
        "first_scored_date": "2016-01-16",
        "n_scored_matches": 2,
    }


def test_date_check_refuses_a_scored_match_on_the_day_of_an_adaptation_match():
    adaptation = scouting.adaptation_matches(_matches(), 2)
    scored = _scored([(1, 30, "2016-01-15"), (2, 31, "2016-03-01")])
    with pytest.raises(scouting.ScoutingError, match="team 1"):
        scouting.check_adaptation(adaptation, scored)


def test_date_check_refuses_an_earlier_scored_match_of_one_team_only():
    adaptation = scouting.adaptation_matches(_matches(), 2)
    scored = _scored([(1, 30, "2016-02-01"), (2, 31, "2016-01-22"), (2, 32, "2016-03-01")])
    with pytest.raises(scouting.ScoutingError, match="team 2"):
        scouting.check_adaptation(adaptation, scored)


def test_date_check_refuses_a_scored_match_inside_an_adaptation_set():
    adaptation = scouting.adaptation_matches(_matches(), 2)
    # Match 21 is an adaptation match of team 2 and a scored match of team 1.
    scored = _scored([(1, 21, "2016-03-01"), (2, 40, "2016-03-01")])
    with pytest.raises(scouting.ScoutingError, match="adaptation set"):
        scouting.check_adaptation(adaptation, scored)


def test_date_check_refuses_a_scored_team_without_adaptation_matches():
    adaptation = scouting.adaptation_matches(_matches(), 2)
    with pytest.raises(scouting.ScoutingError, match="team 3"):
        scouting.check_adaptation(adaptation, _scored([(3, 50, "2016-03-01")]))


# ----- soft counts and weights ---------------------------------------------------------


def test_soft_counts_are_the_sums_of_the_responsibilities_of_each_team():
    rng = np.random.default_rng(1)
    r = rng.dirichlet(np.ones(4), size=50)
    groups = rng.integers(0, 3, 50)
    counts = scouting.soft_counts(r, groups, 4)
    for g in range(3):
        assert np.allclose(counts[g], r[groups == g].sum(axis=0), rtol=0, atol=1e-13)
    assert np.array_equal(counts[3], np.zeros(4))
    assert np.allclose(counts.sum(axis=1), np.bincount(groups, minlength=4))


def test_shrunk_weights_known_answer():
    # (N + tau pi) / (n + tau) with N = (6, 2, 2), n = 10, tau = 10, pi = (0.5, 0.3, 0.2).
    weights = scouting.shrunk_weights(
        np.array([6.0, 2.0, 2.0]), 10, np.array([0.5, 0.3, 0.2]), 10.0
    )
    assert np.allclose(weights, [0.55, 0.25, 0.2], rtol=0, atol=1e-15)


def test_shrunk_weights_go_from_the_team_share_to_the_prior():
    counts, prior = np.array([[6.0, 2.0, 2.0], [0.0, 0.0, 0.0]]), np.array([0.5, 0.3, 0.2])
    sizes = np.array([10, 0])
    small = scouting.shrunk_weights(counts, sizes, prior, 1e-9)
    large = scouting.shrunk_weights(counts, sizes, prior, 1e12)
    assert np.allclose(small[0], [0.6, 0.2, 0.2]) and np.allclose(large[0], prior)
    # A team without passes keeps the weights of the model for every tau.
    assert np.allclose(small[1], prior) and np.allclose(large[1], prior)
    grid = scouting.shrunk_weights(counts[:, None, :], sizes[:, None], prior, np.array([1.0, 9.0]))
    assert grid.shape == (2, 2, 3) and np.allclose(grid.sum(axis=2), 1.0)
    assert np.allclose(grid[0, 1], scouting.shrunk_weights(counts[0], 10, prior, 9.0))
    with pytest.raises(ValueError):
        scouting.shrunk_weights(counts, sizes, prior, 0.0)


def _team_passes(rng, model, n):
    z, theta, _ = model.sample(n, rng)
    return z, theta


def test_one_round_of_the_iteration_is_the_one_step_rule():
    rng = np.random.default_rng(2)
    model = random_cyl(rng, 4, spread=1.0)
    z, theta = _team_passes(rng, model, 300)
    taus = np.array([10.0, 100.0, 1000.0])
    result = scouting.iterated_weights(
        model.component_log_prob(z, theta), model.weights, taus, max_rounds=1
    )
    counts = model.responsibilities(z, theta).sum(axis=0)
    one_step = scouting.shrunk_weights(counts[None, :], 300, model.weights, taus)
    assert np.allclose(result.weights, one_step, rtol=0, atol=1e-13)
    assert (result.rounds == 1).all() and not result.converged.any()


def test_iterated_weights_are_a_fixed_point_of_the_update():
    rng = np.random.default_rng(3)
    model = random_ind(rng, 5, spread=1.0)
    # Passes of a "team" that uses the components in other shares than the model.
    other = np.array([0.6, 0.1, 0.1, 0.1, 0.1])
    z, theta = _team_passes(
        rng, type(model)(other, model.alpha, model.cov, model.mu, model.kappa), 400
    )
    taus = np.array([30.0, 300.0])
    log_density = model.component_log_prob(z, theta)
    result = scouting.iterated_weights(log_density, model.weights, taus)
    assert result.converged.all() and (result.rounds > 1).all() and (result.rounds < 500).all()
    assert (result.last_change < 1e-10).all()
    for j, tau in enumerate(taus):
        counts = model.responsibilities(z, theta, weights=result.weights[j]).sum(axis=0)
        again = scouting.shrunk_weights(counts, 400, model.weights, tau)
        assert np.abs(again - result.weights[j]).max() < 1e-9
        assert abs(result.weights[j].sum() - 1.0) < 1e-12
    # Each tau has its own run: alone it gives the same weights.
    alone = scouting.iterated_weights(log_density, model.weights, taus[1:])
    assert np.abs(alone.weights[0] - result.weights[1]).max() < 1e-12
    assert alone.rounds[0] == result.rounds[1]


def test_iteration_stops_at_the_limit_and_says_so():
    rng = np.random.default_rng(4)
    model = random_cyl(rng, 3, spread=1.0)
    z, theta = _team_passes(rng, model, 200)
    log_density = model.component_log_prob(z, theta)
    result = scouting.iterated_weights(
        log_density, model.weights, [1.0], tolerance=0.0, max_rounds=7
    )
    assert result.rounds.tolist() == [7] and result.converged.tolist() == [False]
    empty = scouting.iterated_weights(log_density[:0], model.weights, [5.0])
    assert np.array_equal(empty.weights[0], model.weights) and empty.converged.all()


def test_choose_tau_takes_the_lowest_loss_and_the_larger_tau_on_a_tie():
    losses = {10.0: 4.0, 100.0: 3.5, 300.0: 3.2, 1000.0: 3.2, 3000.0: 3.3}
    assert scouting.choose_tau(losses, [100.0, 300.0, 1000.0, 3000.0]) == 1000.0
    assert scouting.choose_tau(losses, [10.0, 100.0]) == 100.0
    assert scouting.choose_tau({1.0: 2.0, 2.0: 2.0}, [2.0, 1.0]) == 2.0


# ----- team transition matrix ----------------------------------------------------------


def test_team_counts_are_the_transition_counts_of_each_team():
    rng = np.random.default_rng(5)
    start, end = rng.integers(0, N_ZONES, 400), rng.integers(0, N_ZONES, 400)
    team = rng.integers(0, 3, 400)
    counts = scouting.team_transition_counts(start, end, team, 3)
    assert counts.shape == (3, N_ZONES, N_ZONES) and counts.sum() == 400
    for t in range(3):
        assert np.array_equal(counts[t], transition_counts(start[team == t], end[team == t]))


def test_team_matrix_is_shrunk_by_row():
    rng = np.random.default_rng(6)
    global_counts = transition_counts(
        rng.integers(0, N_ZONES, 5000), rng.integers(0, N_ZONES, 5000)
    )
    matrix = TransitionMatrix(global_counts, 0.1).matrix
    counts = np.zeros((N_ZONES, N_ZONES), dtype=np.int64)
    counts[3, 7], counts[3, 8] = 30, 10
    tau = 40.0
    team = scouting.shrunk_team_matrix(counts, matrix, tau)
    # Row 3 has C_z = 40: (C_zz' + tau P) / (40 + 40).
    assert team[3, 7] == pytest.approx((30 + tau * matrix[3, 7]) / 80.0, rel=1e-14)
    assert team[3, 9] == pytest.approx(tau * matrix[3, 9] / 80.0, rel=1e-14)
    # A row without passes of the team is the global row.
    assert np.allclose(team[5], matrix[5], rtol=1e-15, atol=0)
    assert np.allclose(team.sum(axis=1), 1.0)
    rows = scouting.shrunk_transition_rows(counts[[3, 5]], matrix[[3, 5]], tau)
    assert np.array_equal(rows, team[[3, 5]])


# ----- forecast and score --------------------------------------------------------------


def test_floored_log_loss_is_the_zero_rule_of_the_zone_metrics():
    rng = np.random.default_rng(7)
    p = rng.dirichlet(np.full(N_ZONES, 0.05), size=30)
    zones = rng.integers(0, N_ZONES, 30)
    p[0, zones[0]] = 0.0
    p[0] /= p[0].sum()
    loss, below = scouting.floored_log_loss(p, zones)
    expected = metrics.log_loss_values(metrics.floor_probabilities(p), zones)
    assert np.array_equal(loss, expected)
    assert below[0] and below.sum() == metrics.n_below_floor(p, zones)
    stacked = np.stack([p, p[::-1]], axis=1)
    both, _ = scouting.floored_log_loss(stacked, zones)
    assert np.array_equal(both[:, 0], loss)
    assert np.array_equal(both[:, 1], scouting.floored_log_loss(p[::-1], zones)[0])


@pytest.mark.parametrize("name", ["CYL", "GMM4"])
def test_zone_log_loss_is_the_loss_of_the_weight_override(name):
    rng = np.random.default_rng(8)
    model = FAMILIES[name](rng)
    n, n_teams = 45, 3
    s = _starts(rng, n)
    team = rng.integers(0, n_teams, n)
    weights = np.stack(
        [np.tile(model.weights, (n_teams, 1)), rng.dirichlet(np.ones(model.K), n_teams)]
    )
    own = zone_probabilities(model, s).probabilities
    team_forecast = zone_probabilities(model, s, weights=weights[1][team]).probabilities
    # End zones that the model can reach: one of its 20 most likely zones. The last
    # pass ends in the least likely zone, which a random model puts below the floor.
    order = np.argsort(own, axis=1)
    end = order[np.arange(n), rng.integers(N_ZONES - 20, N_ZONES, n)]
    end[-1] = order[-1, 0]
    result = scouting.zone_log_loss(model, s, end, weights, team, chunk_rows=8)
    assert result.log_loss.shape == (n, 2)
    for j, p in enumerate((own, team_forecast)):
        expected = metrics.log_loss_values(metrics.floor_probabilities(p), end)
        assert np.abs(result.log_loss[:, j] - expected).max() < 1e-10
        below = p[np.arange(n), end] < 1e-12
        assert np.array_equal(result.below_floor[:, j], below)
    threads = scouting.zone_log_loss(model, s, end, weights, team, chunk_rows=5, n_jobs=2)
    assert np.abs(threads.log_loss - result.log_loss).max() < 1e-10


def test_zone_log_loss_checks_the_weights():
    model = random_ind(np.random.default_rng(9), 3)
    s, end, team = np.array([[50.0, 30.0]]), np.array([4]), np.array([0])
    with pytest.raises(ValueError, match="sum to 1"):
        scouting.zone_log_loss(model, s, end, np.full((1, 1, 3), 0.3), team)
    with pytest.raises(ValueError, match="between 0 and 0"):
        scouting.zone_log_loss(model, s, end, np.full((1, 1, 3), 1 / 3), np.array([1]))
