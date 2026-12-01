"""The zone baselines of SPEC section 7.1: uniform, marginal and the transition matrix."""

import json

import numpy as np
import pytest

from cylmix.decision.baselines import (
    PROBABILITY_FLOOR,
    Baselines,
    MarginalForecast,
    TransitionMatrix,
    alpha_key,
    choose_alpha,
    fit_baselines,
    floor_rows,
    load_baselines,
    table_log_loss,
    transition_counts,
    uniform_forecast,
)
from cylmix.pitch import N_ZONES


def forecast_log_loss(forecast: np.ndarray, end: np.ndarray) -> float:
    """Zone log-loss of N forecast rows, written out: floor, normalize, mean of −log."""
    rows = np.maximum(forecast, 1e-12)
    rows = rows / rows.sum(axis=1, keepdims=True)
    return float(np.mean(-np.log(rows[np.arange(len(end)), end])))


def markov_chain(rng, concentration=0.05):
    """A random chain on the zones: a skewed start law (192,) and its rows (192, 192)."""
    start_law = rng.dirichlet(np.full(N_ZONES, 0.5))
    rows = rng.dirichlet(np.full(N_ZONES, concentration), size=N_ZONES)
    return start_law, rows


def sample_zones(rng, chain, n):
    """Start and end zones of n passes of the chain."""
    start_law, rows = chain
    start = rng.choice(N_ZONES, size=n, p=start_law)
    cumulative = np.cumsum(rows[start], axis=1)
    end = (rng.random(n)[:, None] > cumulative).sum(axis=1)
    return start, np.minimum(end, N_ZONES - 1)


def markov_zones(rng, n, concentration=0.05):
    """Start and end zones of n passes from a new random chain."""
    return sample_zones(rng, markov_chain(rng, concentration), n)


def test_uniform_forecast():
    forecast = uniform_forecast(5)
    assert forecast.shape == (5, N_ZONES)
    assert np.all(forecast == 1.0 / N_ZONES)
    np.testing.assert_allclose(forecast.sum(axis=1), 1.0, atol=1e-14)
    assert uniform_forecast(0).shape == (0, N_ZONES)


def test_marginal_is_the_share_of_each_end_zone():
    end = np.array([3, 3, 3, 7, 191, 191, 0, 3])
    marginal = MarginalForecast.fit(end)
    assert marginal.probabilities.shape == (N_ZONES,)
    assert marginal.probabilities[3] == 0.5
    assert marginal.probabilities[191] == 0.25
    assert marginal.probabilities[7] == 0.125
    assert marginal.probabilities[0] == 0.125
    assert marginal.probabilities[5] == 0.0
    assert marginal.probabilities.sum() == pytest.approx(1.0, abs=1e-15)
    forecast = marginal.predict(4)
    assert forecast.shape == (4, N_ZONES)
    np.testing.assert_array_equal(forecast, np.tile(marginal.probabilities, (4, 1)))


def test_add_alpha_formula_on_a_small_example():
    start = np.array([0, 0, 0, 5])
    end = np.array([1, 1, 2, 5])
    matrix = TransitionMatrix.fit(start, end, alpha=0.5)
    assert matrix.alpha == 0.5
    assert matrix.counts.shape == (N_ZONES, N_ZONES)
    assert matrix.counts[0, 1] == 2
    assert matrix.counts[0, 2] == 1
    assert matrix.counts[5, 5] == 1
    assert matrix.counts.sum() == 4
    table = matrix.matrix
    # Row 0 has N_z = 3: (N_zz' + 0.5) / (3 + 192 · 0.5) = (N_zz' + 0.5) / 99.
    assert table[0, 1] == pytest.approx(2.5 / 99, abs=1e-16)
    assert table[0, 2] == pytest.approx(1.5 / 99, abs=1e-16)
    assert table[0, 3] == pytest.approx(0.5 / 99, abs=1e-16)
    assert table[5, 5] == pytest.approx(1.5 / 97, abs=1e-16)
    # A start zone with no training pass gives the uniform row.
    np.testing.assert_allclose(table[7], 1.0 / N_ZONES, rtol=0, atol=1e-16)


@pytest.mark.parametrize("alpha", [0.01, 0.1, 1.0, 25.0])
def test_matrix_rows_sum_to_one(alpha):
    rng = np.random.default_rng(3)
    start, end = markov_zones(rng, 3000)
    matrix = TransitionMatrix.fit(start, end, alpha)
    table = matrix.matrix
    assert table.shape == (N_ZONES, N_ZONES)
    np.testing.assert_allclose(table.sum(axis=1), 1.0, rtol=0, atol=1e-12)
    assert table.min() > 0.0
    np.testing.assert_array_equal(matrix.counts, transition_counts(start, end))
    assert matrix.counts.sum() == 3000


def test_predict_returns_the_row_of_each_start_zone():
    rng = np.random.default_rng(4)
    start, end = markov_zones(rng, 2000)
    matrix = TransitionMatrix.fit(start, end, 0.1)
    asked = np.array([0, 17, 17, 191])
    forecast = matrix.predict(asked)
    assert forecast.shape == (4, N_ZONES)
    np.testing.assert_array_equal(forecast, matrix.matrix[asked])
    np.testing.assert_allclose(forecast.sum(axis=1), 1.0, rtol=0, atol=1e-12)


def test_large_alpha_goes_to_uniform_and_small_alpha_to_the_frequencies():
    start = np.array([2, 2, 2, 2])
    end = np.array([9, 9, 9, 4])
    near_uniform = TransitionMatrix.fit(start, end, 1e9).matrix
    np.testing.assert_allclose(near_uniform[2], 1.0 / N_ZONES, rtol=1e-6)
    near_frequency = TransitionMatrix.fit(start, end, 1e-9).matrix
    assert near_frequency[2, 9] == pytest.approx(0.75, abs=1e-6)
    assert near_frequency[2, 4] == pytest.approx(0.25, abs=1e-6)


def test_choose_alpha_takes_the_smallest_when_validation_repeats_training():
    # Each start zone always goes to one end zone, in training and in validation: the
    # less mass the smoothing moves away from the seen pair, the lower the log-loss.
    start = np.repeat(np.arange(20), 50)
    end = (start * 7 + 3) % N_ZONES
    alpha, losses = choose_alpha(start, end, start, end)
    assert alpha == 0.01
    assert list(losses) == [0.01, 0.1, 1.0]
    assert losses[0.01] < losses[0.1] < losses[1.0]


def test_choose_alpha_takes_the_largest_when_validation_is_new():
    # Validation passes go to end zones that were never seen from their start zone: only
    # the smoothing gives them mass, so the largest α wins.
    start = np.repeat(np.arange(20), 50)
    end = (start * 7 + 3) % N_ZONES
    val_end = (end + 1) % N_ZONES
    alpha, losses = choose_alpha(start, end, start, val_end)
    assert alpha == 1.0
    assert losses[1.0] < losses[0.1] < losses[0.01]
    # N_z = 50 and N_zz' = 0: p = α / (50 + 192 α).
    for value, loss in losses.items():
        assert loss == pytest.approx(-np.log(value / (50 + N_ZONES * value)), abs=1e-12)


def test_choose_alpha_takes_an_inner_value_and_matches_the_forecast_rows():
    rng = np.random.default_rng(11)
    chain = markov_chain(rng, concentration=0.3)
    train_start, train_end = sample_zones(rng, chain, 4000)
    val_start, val_end = sample_zones(rng, chain, 3000)
    # Almost no smoothing fails on the unseen pairs, very strong smoothing is uniform.
    alphas = (1e-6, 0.1, 1000.0)
    alpha, losses = choose_alpha(train_start, train_end, val_start, val_end, alphas)
    assert alpha == 0.1
    for value in alphas:
        forecast = TransitionMatrix.fit(train_start, train_end, value).predict(val_start)
        assert losses[value] == pytest.approx(forecast_log_loss(forecast, val_end), abs=1e-12)
    assert alpha == min(losses, key=losses.get)


def test_choose_alpha_tie_goes_to_the_first_value():
    # No validation start zone was seen in training, so each α gives the uniform row.
    # Powers of two keep α / (192 α) exact, so the three log-losses are equal.
    train = np.array([1, 2, 3])
    val_start = np.array([100, 101])
    val_end = np.array([4, 5])
    for alphas in ((0.25, 0.5, 1.0), (1.0, 0.5, 0.25)):
        alpha, losses = choose_alpha(train, train, val_start, val_end, alphas)
        assert len(set(losses.values())) == 1
        assert alpha == alphas[0]
    with pytest.raises(ValueError, match="alphas"):
        choose_alpha(train, train, val_start, val_end, alphas=())


def test_log_loss_order_on_markov_data():
    rng = np.random.default_rng(20261115)
    chain = markov_chain(rng)
    train_start, train_end = sample_zones(rng, chain, 60_000)
    val_start, val_end = sample_zones(rng, chain, 20_000)

    baselines = fit_baselines(train_start, train_end, val_start, val_end)
    losses = baselines.validation_log_loss
    best = losses["transition"][alpha_key(baselines.alpha)]
    assert losses["uniform"] == pytest.approx(np.log(N_ZONES), abs=1e-12)
    assert losses["uniform"] > losses["marginal"] > best
    assert best == min(losses["transition"].values())

    # The same three numbers from the forecast rows.
    n = len(val_end)
    assert forecast_log_loss(uniform_forecast(n), val_end) == pytest.approx(
        losses["uniform"], abs=1e-12
    )
    assert forecast_log_loss(baselines.marginal.predict(n), val_end) == pytest.approx(
        losses["marginal"], abs=1e-12
    )
    assert forecast_log_loss(baselines.transition.predict(val_start), val_end) == pytest.approx(
        best, abs=1e-12
    )
    assert baselines.n_train == 60_000
    assert baselines.n_val == 20_000


def test_zero_rule_floors_and_normalizes():
    row = np.zeros(N_ZONES)
    row[0], row[1] = 0.75, 0.25
    floored = floor_rows(row)
    total = 1.0 + (N_ZONES - 2) * PROBABILITY_FLOOR
    assert floored.sum() == pytest.approx(1.0, abs=1e-15)
    assert floored[0] == pytest.approx(0.75 / total, abs=1e-15)
    assert floored[5] == pytest.approx(PROBABILITY_FLOOR / total, rel=1e-12)
    matrix = np.tile(row, (3, 1))
    np.testing.assert_array_equal(floor_rows(matrix), np.tile(floored, (3, 1)))

    # A marginal forecast with an empty zone: the pass that ends there is floored.
    marginal = MarginalForecast.fit(np.array([0, 0, 0, 1]))
    loss, n_floored = table_log_loss(marginal.probabilities, np.array([0, 5]))
    assert n_floored == 1
    assert np.isfinite(loss)
    expected = -0.5 * (np.log(0.75 / total) + np.log(PROBABILITY_FLOOR / total))
    assert loss == pytest.approx(expected, abs=1e-12)


def test_json_round_trips(tmp_path):
    rng = np.random.default_rng(8)
    train_start, train_end = markov_zones(rng, 3000)
    val_start, val_end = markov_zones(rng, 1000)

    marginal = MarginalForecast.fit(train_end)
    again = MarginalForecast.from_json(marginal.to_json())
    np.testing.assert_array_equal(again.counts, marginal.counts)
    np.testing.assert_array_equal(again.probabilities, marginal.probabilities)

    matrix = TransitionMatrix.fit(train_start, train_end, 0.1)
    again = TransitionMatrix.from_json(matrix.to_json())
    assert again.alpha == 0.1
    np.testing.assert_array_equal(again.counts, matrix.counts)
    np.testing.assert_array_equal(again.matrix, matrix.matrix)

    baselines = fit_baselines(train_start, train_end, val_start, val_end)
    text = baselines.to_json({"master_seed": 1})
    record = json.loads(text)
    assert record["provenance"] == {"master_seed": 1}
    assert record["alpha"] == baselines.alpha
    assert set(record["validation_log_loss"]) == {"uniform", "marginal", "transition"}
    assert set(record["validation_log_loss"]["transition"]) == {"0.01", "0.1", "1.0"}
    assert len(record["marginal"]["probabilities"]) == N_ZONES
    file = tmp_path / "baselines.json"
    file.write_text(text)
    for loaded in (Baselines.from_json(text), load_baselines(file)):
        assert loaded.alpha == baselines.alpha
        np.testing.assert_array_equal(loaded.marginal.probabilities, marginal.probabilities)
        np.testing.assert_array_equal(loaded.transition.matrix, baselines.transition.matrix)
        assert loaded.validation_log_loss == baselines.validation_log_loss
        assert loaded.n_floored == baselines.n_floored
        assert (loaded.n_train, loaded.n_val) == (3000, 1000)
    with pytest.raises(ValueError, match="zone baselines"):
        Baselines.from_json(json.dumps({"kind": "other"}))


def test_bad_input_raises():
    good = np.array([0, 1, 2])
    with pytest.raises(ValueError, match="between 0 and 191"):
        MarginalForecast.fit(np.array([0, -1]))
    with pytest.raises(ValueError, match="between 0 and 191"):
        TransitionMatrix.fit(good, np.array([0, 1, N_ZONES]), 0.1)
    with pytest.raises(ValueError, match="integers"):
        MarginalForecast.fit(np.array([0.0, 1.0]))
    with pytest.raises(ValueError, match="same length"):
        TransitionMatrix.fit(good, np.array([0, 1]), 0.1)
    with pytest.raises(ValueError, match="alpha must be positive"):
        TransitionMatrix.fit(good, good, 0.0)
    with pytest.raises(ValueError, match="one pass or more"):
        MarginalForecast.fit(np.array([], dtype=np.int64))
    with pytest.raises(ValueError, match="start zones"):
        table_log_loss(np.full((N_ZONES, N_ZONES), 1.0 / N_ZONES), good)
