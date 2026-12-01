"""Metrics of a zone forecast: hand-computed values, ties, the zero rule and the ECE."""

import numpy as np
import pytest

from cylmix.decision import metrics
from cylmix.pitch import N_ZONES, ZONES_X, ZONES_Y

P = np.array([[0.1, 0.2, 0.3, 0.4], [0.25, 0.25, 0.25, 0.25]])
ZONES = np.array([3, 0])


def test_floor_leaves_a_positive_table_almost_unchanged_and_lifts_a_zero():
    table = np.array([[0.0, 0.5, 0.5], [0.2, 0.3, 0.5]])
    floored = metrics.floor_probabilities(table)
    total = 1.0 + 1.0e-12
    assert floored[0] == pytest.approx([1.0e-12 / total, 0.5 / total, 0.5 / total], rel=1e-15)
    assert floored[1] == pytest.approx(table[1], rel=1e-15)
    assert floored.sum(axis=1) == pytest.approx([1.0, 1.0], abs=1e-15)
    assert (floored > 0.0).all()


def test_floor_rejects_a_negative_or_non_finite_cell():
    with pytest.raises(ValueError):
        metrics.floor_probabilities(np.array([[-0.1, 1.1]]))
    with pytest.raises(ValueError):
        metrics.floor_probabilities(np.array([[np.nan, 1.0]]))


def test_zero_rule_makes_the_log_loss_finite_and_counts_the_pass():
    table = np.array([[0.0, 0.5, 0.5], [0.2, 0.3, 0.5], [1.0e-13, 0.5, 0.5]])
    zones = np.array([0, 2, 0])
    assert metrics.n_below_floor(table, zones) == 2
    with np.errstate(divide="ignore"):
        assert np.isinf(metrics.log_loss_values(table, zones)[0])
    loss = metrics.log_loss_values(metrics.floor_probabilities(table), zones)
    assert loss[0] == pytest.approx(-np.log(1.0e-12 / (1.0 + 1.0e-12)), rel=1e-14)
    assert loss[1] == pytest.approx(-np.log(0.5), rel=1e-14)
    assert np.isfinite(loss).all()


def test_log_loss_and_brier_by_hand():
    assert metrics.log_loss_values(P, ZONES) == pytest.approx([-np.log(0.4), -np.log(0.25)])
    # Row 1: 0.1^2 + 0.2^2 + 0.3^2 + 0.6^2 = 0.5. Row 2: 3 * 0.25^2 + 0.75^2 = 0.75.
    assert metrics.brier_values(P, ZONES) == pytest.approx([0.5, 0.75], abs=1e-15)


def test_brier_is_between_0_and_2():
    sure = np.array([[1.0, 0.0, 0.0]])
    assert metrics.brier_values(sure, np.array([0]))[0] == 0.0
    assert metrics.brier_values(sure, np.array([1]))[0] == 2.0


def test_top_k_credit_with_ties_by_hand():
    table = np.array([[0.4, 0.3, 0.3, 0.0]])
    # Zone 1: one zone above, two zones equal (zones 1 and 2).
    for k, credit in [(1, 0.0), (2, 0.5), (3, 1.0), (4, 1.0)]:
        assert metrics.top_k_credit(table, np.array([1]), k)[0] == credit
    assert metrics.top_k_credit(table, np.array([0]), 1)[0] == 1.0
    assert metrics.top_k_credit(table, np.array([3]), 3)[0] == 0.0
    assert metrics.top_k_credit(table, np.array([3]), 4)[0] == 1.0


@pytest.mark.parametrize("k", [1, 5])
def test_top_k_credit_of_the_uniform_forecast_is_k_over_192(k):
    table = np.full((7, N_ZONES), 1.0 / N_ZONES)
    zones = np.array([0, 5, 17, 100, 191, 3, 3])
    assert metrics.top_k_credit(table, zones, k) == pytest.approx(k / N_ZONES, rel=1e-15)


def test_bins_have_the_sizes_of_array_split():
    rng = np.random.default_rng(0)
    probability, outcome = rng.uniform(size=17), rng.integers(0, 2, 17)
    bins = metrics.reliability_bins(probability, outcome, 5)
    order = np.argsort(probability, kind="stable")
    parts = np.array_split(order, 5)
    assert bins["n"].tolist() == [len(part) for part in parts] == [4, 4, 3, 3, 3]
    for b, part in enumerate(parts):
        assert bins["mean_probability"][b] == pytest.approx(probability[part].mean(), rel=1e-15)
        assert bins["mean_outcome"][b] == pytest.approx(outcome[part].mean(), rel=1e-15)
        assert bins["low"][b] == probability[part].min()
        assert bins["high"][b] == probability[part].max()


def test_bins_with_fewer_pairs_than_bins():
    bins = metrics.reliability_bins(np.array([0.2, 0.7]), np.array([0.0, 1.0]), 4)
    assert bins["n"].tolist() == [1, 1, 0, 0]
    assert metrics.bins_ece(bins) == pytest.approx(0.5 * 0.2 + 0.5 * 0.3)


def test_ece_by_hand():
    table = np.array([[0.2, 0.3, 0.5], [0.1, 0.6, 0.3]])
    zones = np.array([2, 1])
    # Sorted pairs: (0.1, 0) (0.2, 0) (0.3, 0) | (0.3, 0) (0.5, 1) (0.6, 1).
    # Bin 1: |0.2 - 0| = 0.2. Bin 2: |1.4 / 3 - 2 / 3| = 0.2.
    assert metrics.ece_pairs(table, zones, n_bins=2) == pytest.approx(0.2, abs=1e-15)


def test_ece_keeps_tied_pairs_in_row_major_order():
    table = np.full((2, 2), 0.5)
    zones = np.array([0, 0])
    # Pairs in row-major order: (0.5, 1) (0.5, 0) (0.5, 1) (0.5, 0); sizes 2, 1, 1.
    # Bin 1: |0.5 - 0.5| = 0. Bin 2: |0.5 - 1|. Bin 3: |0.5 - 0|.
    assert metrics.ece_pairs(table, zones, n_bins=3) == pytest.approx(0.25, abs=1e-15)


def test_top_label_ece_by_hand():
    table = np.array([[0.6, 0.4], [0.5, 0.5], [0.9, 0.1], [0.3, 0.7]])
    zones = np.array([0, 1, 1, 1])
    confidence, hit = metrics.top_label_pairs(table, zones)
    # The tie of row 2 goes to the lowest zone index, which is not the realized zone.
    assert confidence.tolist() == [0.6, 0.5, 0.9, 0.7]
    assert hit.tolist() == [1.0, 0.0, 0.0, 1.0]
    # Bins: {0.5, 0.6} with hits {0, 1} and {0.7, 0.9} with hits {1, 0}.
    assert metrics.top_label_ece(table, zones, n_bins=2) == pytest.approx(0.175, abs=1e-15)


def test_fixed_bins():
    probability = np.array([1.0e-4, 5.0e-3, 2.0e-3, 0.5, 1.0, 1.0e-9])
    outcome = np.array([0.0, 1.0, 0.0, 1.0, 1.0, 0.0])
    bins = metrics.fixed_bins(probability, outcome, np.array([1.0e-4, 1.0e-2, 1.0]))
    assert bins["n"].tolist() == [3, 2]
    assert bins["mean_probability"] == pytest.approx([(1.0e-4 + 5.0e-3 + 2.0e-3) / 3, 0.75])
    assert bins["mean_outcome"] == pytest.approx([1 / 3, 1.0])


def test_xt_forecast_and_squared_error_by_hand():
    xt = np.array([0.0, 1.0, 2.0, 3.0])
    assert metrics.xt_forecast(P, xt) == pytest.approx([0.2 + 0.6 + 1.2, 1.5])
    assert metrics.xt_realized(ZONES, xt).tolist() == [3.0, 0.0]
    assert metrics.xt_squared_error(P, ZONES, xt) == pytest.approx([1.0, 2.25])


def test_wrong_shapes_are_refused():
    with pytest.raises(ValueError):
        metrics.log_loss_values(P, np.array([0]))
    with pytest.raises(ValueError):
        metrics.log_loss_values(P, np.array([0, 4]))
    with pytest.raises(ValueError):
        metrics.log_loss_values(P, np.array([0.0, 1.0]))
    with pytest.raises(ValueError):
        metrics.xt_forecast(P, np.zeros(3))
    with pytest.raises(ValueError):
        metrics.summarize(P, ZONES, np.zeros(4))


def test_summary_of_the_uniform_forecast():
    n = 30
    table = np.full((n, N_ZONES), 1.0 / N_ZONES)
    zones = (np.arange(n) * 7) % N_ZONES
    xt = np.linspace(0.0, 0.2, N_ZONES)
    summary, values = metrics.summarize(table, zones, xt)
    assert summary["n"] == n
    assert summary["log_loss"] == pytest.approx(np.log(N_ZONES), rel=1e-13)
    assert summary["brier"] == pytest.approx(1.0 - 1.0 / N_ZONES, rel=1e-13)
    assert summary["top1"] == pytest.approx(1.0 / N_ZONES, rel=1e-13)
    assert summary["top5"] == pytest.approx(5.0 / N_ZONES, rel=1e-13)
    # 15 bins of 2 passes each: every bin holds 2 realized zones among 384 pairs.
    assert summary["ece"] == pytest.approx(0.0, abs=1e-15)
    assert summary["n_below_floor"] == 0
    error = xt.mean() - xt[zones]
    assert summary["xt_rmse"] == pytest.approx(np.sqrt(np.mean(error**2)), rel=1e-12)
    assert values["xt_forecast"] == pytest.approx(xt.mean(), rel=1e-12)
    assert set(metrics.VALUE_COLUMNS) <= set(values)


def test_summary_applies_the_zero_rule_first():
    table = np.zeros((2, N_ZONES))
    table[:, 0] = 1.0
    summary, values = metrics.summarize(table, np.array([0, 1]), np.zeros(N_ZONES))
    assert summary["n_below_floor"] == 1
    total = 1.0 + (N_ZONES - 1) * 1.0e-12
    assert values["log_loss"] == pytest.approx([np.log(total), np.log(total) + 12 * np.log(10)])


def _slow_ece(table: np.ndarray, zones: np.ndarray, n_bins: int) -> float:
    """The rule of SPEC 7.1 with plain loops over the sorted pairs."""
    pairs = []
    for row in range(table.shape[0]):
        for zone in range(table.shape[1]):
            pairs.append((table[row, zone], 1.0 if zones[row] == zone else 0.0))
    pairs.sort(key=lambda pair: pair[0])  # the sort of Python is stable
    total, base, extra = len(pairs), len(pairs) // n_bins, len(pairs) % n_bins
    ece, start = 0.0, 0
    for b in range(n_bins):
        size = base + (1 if b < extra else 0)
        group = pairs[start : start + size]
        start += size
        mean_p = sum(p for p, _ in group) / size
        mean_y = sum(y for _, y in group) / size
        ece += size / total * abs(mean_p - mean_y)
    return ece


def test_ece_agrees_with_a_slow_loop():
    rng = np.random.default_rng(3)
    table = rng.dirichlet(np.full(N_ZONES, 0.3), size=41)
    # Some exact ties, also across rows.
    table[5] = table[4]
    table[7, :4] = table[7, :4].mean()
    zones = rng.integers(0, N_ZONES, 41)
    assert metrics.ece_pairs(table, zones) == pytest.approx(_slow_ece(table, zones, 15), abs=1e-14)


def _pass_like_forecasts(rng: np.random.Generator, n: int) -> np.ndarray:
    """Forecasts with the look of a pass forecast on the 16 x 12 grid.

    A bump around a point of the pitch, with a width that changes from pass to pass, on
    top of a small level everywhere: most of the 192 zones are near 0, and the largest
    probability of a pass is 0.04 in the median and seldom above 0.1.
    """
    i_x, i_y = np.divmod(np.arange(N_ZONES), ZONES_Y)
    centre_x = rng.uniform(0, ZONES_X, n)[:, None]
    centre_y = rng.uniform(0, ZONES_Y, n)[:, None]
    width = rng.uniform(1.2, 3.5, n)[:, None]
    distance = (i_x - centre_x) ** 2 + (i_y - centre_y) ** 2
    table = np.exp(-0.5 * distance / width**2) + 1.0e-3
    return table / table.sum(axis=1, keepdims=True)


def _draw_zones(rng: np.random.Generator, table: np.ndarray) -> np.ndarray:
    """One zone per row, drawn from the row."""
    cumulative = np.cumsum(table, axis=1)
    u = rng.uniform(size=(table.shape[0], 1)) * cumulative[:, -1:]
    return np.minimum((cumulative < u).sum(axis=1), table.shape[1] - 1)


def test_ece_of_calibrated_and_of_distorted_forecasts_with_192_zones():
    """Outcomes drawn from the forecast give a small ECE; a sharpened forecast does not.

    The ECE over all pass-zone pairs cannot be above 2 / 192 = 0.0104 (the mean
    probability and the mean outcome of the pairs are both 1 / 192), so its limits here
    are on that scale. The top-label ECE has the usual scale of a probability.
    """
    rng = np.random.default_rng(20261115)
    n = 100_000
    truth = _pass_like_forecasts(rng, n)
    zones = _draw_zones(rng, truth)
    top = truth.max(axis=1)
    assert top.min() > 0.01 and np.quantile(top, 0.95) < 0.2 and top.max() < 0.5
    assert np.median(truth) < 1.0e-3

    calibrated = metrics.floor_probabilities(truth)
    ece = metrics.ece_pairs(calibrated, zones)
    top_ece = metrics.top_label_ece(calibrated, zones)
    assert ece < 1.0e-4
    assert top_ece < 0.005

    # Too sharp on purpose: the forecast claims more than the outcomes deliver.
    sharp = metrics.floor_probabilities(truth**3 / (truth**3).sum(axis=1, keepdims=True))
    sharp_ece = metrics.ece_pairs(sharp, zones)
    sharp_top_ece = metrics.top_label_ece(sharp, zones)
    assert sharp_top_ece > 0.05
    assert sharp_ece > 2.0e-3
    assert sharp_ece > 20 * ece
    assert max(ece, sharp_ece) <= 2.0 / N_ZONES

    # Too flat on purpose: half of the mass is spread over all zones.
    flat = metrics.floor_probabilities(0.5 * truth + 0.5 / N_ZONES)
    assert metrics.ece_pairs(flat, zones) > 20 * ece
    assert metrics.top_label_ece(flat, zones) > 5 * top_ece
