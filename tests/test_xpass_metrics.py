"""Metrics of the completion forecast: small cases by hand, brute force, and the bootstrap."""

import numpy as np
import pytest

from cylmix.decision import xpass_metrics as metrics
from cylmix.decision.xpass import P_CEILING, P_FLOOR
from cylmix.stats import paired_bootstrap


def brute_auc(p, y, w=None):
    """All pairs (completed, failed): 1 if the completed pass is higher, 1/2 for a tie."""
    w = np.ones(len(p)) if w is None else np.asarray(w, dtype=float)
    total = weight = 0.0
    for i in np.flatnonzero(np.asarray(y) == 1):
        for j in np.flatnonzero(np.asarray(y) == 0):
            value = 1.0 if p[i] > p[j] else 0.5 if p[i] == p[j] else 0.0
            total += w[i] * w[j] * value
            weight += w[i] * w[j]
    return total / weight


def passes(rng, n=400, n_matches=12, ties=True):
    """Forecasts (with ties), outcomes, match ids (not in order) and competition ids."""
    p = rng.uniform(0.05, 0.95, n)
    if ties:
        p = np.round(p, 1)
    y = (rng.uniform(size=n) < p).astype(int)
    match = rng.integers(0, n_matches, n) + 100
    competition = np.where(match % 2 == 0, 2, 11)
    return p, y, match, competition


# ----- clip, log-loss, Brier -----------------------------------------------------------


def test_clip_counts_the_entries_outside_the_range():
    p = np.array([0.0, 1e-13, 1e-12, 0.3, 1 - 1e-12, 1 - 1e-13, 1.0, np.nan])
    clipped, n_clipped = metrics.clip_probability(p)
    # 0 and 1e-13 are below the floor; 1 - 1e-13 and 1 are above the ceiling.
    assert n_clipped == 4
    assert clipped[:3].tolist() == [P_FLOOR, P_FLOOR, P_FLOOR]
    assert clipped[3] == 0.3
    assert clipped[4:7].tolist() == [P_CEILING, P_CEILING, P_CEILING]
    assert np.isnan(clipped[7])


def test_log_loss_and_brier_by_hand():
    p = np.array([0.9, 0.2, 0.6, 0.5])
    y = np.array([1, 0, 0, 1])
    values = [-np.log(0.9), -np.log(0.8), -np.log(0.4), -np.log(0.5)]
    assert metrics.log_loss_values(p, y) == pytest.approx(values, rel=1e-15)
    assert metrics.log_loss(p, y) == pytest.approx(np.mean(values), rel=1e-15)
    assert metrics.squared_error_values(p, y) == pytest.approx([0.01, 0.04, 0.36, 0.25])
    assert metrics.brier(p, y) == pytest.approx(0.165)


def test_log_loss_of_a_clipped_certain_forecast_is_finite():
    clipped, n_clipped = metrics.clip_probability(np.array([1.0, 0.0, 1.0, 0.0]))
    y = np.array([1, 0, 0, 1])
    assert n_clipped == 4
    values = metrics.log_loss_values(clipped, y)
    # A right certain forecast costs about 1e-12, a wrong one -log(1e-12) = 27.63.
    assert values[:2] == pytest.approx([1e-12, 1e-12], rel=1e-3)
    assert values[2:] == pytest.approx([-np.log(1e-12)] * 2, rel=1e-4)


def test_metrics_refuse_bad_inputs():
    with pytest.raises(ValueError, match="clipped"):
        metrics.log_loss_values(np.array([0.0, 0.5]), np.array([0, 1]))
    with pytest.raises(ValueError, match="finite"):
        metrics.brier(np.array([np.nan, 0.5]), np.array([0, 1]))
    with pytest.raises(ValueError, match="0 and 1"):
        metrics.brier(np.array([0.2, 0.5]), np.array([0, 2]))
    with pytest.raises(ValueError, match="both classes"):
        metrics.auc(np.array([0.2, 0.5]), np.array([1, 1]))


# ----- AUC -----------------------------------------------------------------------------


def test_auc_by_hand_with_ties():
    # Completed: 0.8, 0.5, 0.5. Failed: 0.5, 0.2. Pairs: 0.8 beats both (2); each 0.5
    # ties with 0.5 (1/2) and beats 0.2 (1): 2 * 1.5. Sum 5 of 6 pairs.
    p = np.array([0.8, 0.5, 0.5, 0.5, 0.2])
    y = np.array([1, 1, 1, 0, 0])
    assert metrics.auc(p, y) == pytest.approx(5 / 6, rel=1e-15)
    assert metrics.auc(np.full(5, 0.7), y) == 0.5
    assert metrics.auc(np.array([0.9, 0.8, 0.7, 0.2, 0.1]), y) == 1.0
    assert metrics.auc(np.array([0.1, 0.2, 0.3, 0.8, 0.9]), y) == 0.0


@pytest.mark.parametrize("ties", [True, False])
def test_auc_equals_the_count_over_all_pairs(ties):
    rng = np.random.default_rng(3)
    p, y, _, _ = passes(rng, n=150, ties=ties)
    assert metrics.auc(p, y) == pytest.approx(brute_auc(p, y), rel=1e-13)
    weights = rng.integers(0, 4, p.size)
    assert metrics.auc(p, y, weights) == pytest.approx(brute_auc(p, y, weights), rel=1e-13)


def test_an_integer_weight_is_a_repeated_row():
    rng = np.random.default_rng(4)
    p, y, _, _ = passes(rng, n=80)
    weights = rng.integers(0, 4, p.size)
    rows = np.repeat(np.arange(p.size), weights)
    assert metrics.auc(p, y, weights) == pytest.approx(metrics.auc(p[rows], y[rows]), rel=1e-14)


def test_auc_does_not_depend_on_the_row_order():
    rng = np.random.default_rng(5)
    p, y, _, _ = passes(rng)
    order = rng.permutation(p.size)
    assert metrics.auc(p[order], y[order]) == pytest.approx(metrics.auc(p, y), rel=1e-14)


# ----- ECE -----------------------------------------------------------------------------


def brute_ece(p, y, n_bins):
    order = np.argsort(p, kind="stable")
    total = 0.0
    for rows in np.array_split(order, n_bins):
        if rows.size:
            total += rows.size / p.size * abs(p[rows].mean() - y[rows].mean())
    return total


def test_ece_by_hand():
    # Sorted: 0.1, 0.2, 0.4, 0.6, 0.7, 0.9 with outcomes 0, 1, 0, 1, 1, 1; three bins of 2.
    p = np.array([0.6, 0.1, 0.9, 0.2, 0.7, 0.4])
    y = np.array([1, 0, 1, 1, 1, 0])
    gaps = [abs(0.15 - 0.5), abs(0.5 - 0.5), abs(0.8 - 1.0)]
    assert metrics.ece(p, y, 3) == pytest.approx(np.mean(gaps), rel=1e-14)
    bins = metrics.reliability_bins(p, y, 3)
    assert bins["n"].tolist() == [2, 2, 2]
    assert bins["mean_probability"] == pytest.approx([0.15, 0.5, 0.8])
    assert bins["mean_outcome"] == pytest.approx([0.5, 0.5, 1.0])


def test_ece_bins_follow_array_split_when_n_is_not_a_multiple():
    rng = np.random.default_rng(6)
    p, y, _, _ = passes(rng, n=1003)
    bins = metrics.reliability_bins(p, y, 15)
    # 1003 = 15 * 66 + 13: array_split gives the first 13 bins 67 rows and the last two 66.
    assert bins["n"].tolist() == [67] * 13 + [66] * 2
    assert metrics.ece(p, y, 15) == pytest.approx(brute_ece(p, y, 15), rel=1e-13)
    assert metrics.bins_ece(bins) == metrics.ece(p, y, 15)


def test_ece_sort_is_stable_for_tied_forecasts():
    # All forecasts are equal, so the bins are the rows in their order: the outcome
    # of each bin, and so the ECE, depends on that order.
    p = np.full(6, 0.5)
    y = np.array([1, 1, 1, 0, 0, 0])
    bins = metrics.reliability_bins(p, y, 2)
    assert bins["mean_outcome"].tolist() == [1.0, 0.0]
    assert metrics.ece(p, y, 2) == pytest.approx(0.5)
    assert metrics.ece(p, y[[0, 3, 1, 4, 2, 5]], 2) == pytest.approx(1 / 6)


def test_ece_with_fewer_passes_than_bins():
    p, y = np.array([0.2, 0.9]), np.array([0, 1])
    bins = metrics.reliability_bins(p, y, 15)
    assert bins["n"].sum() == 2 and (bins["n"] == 0).sum() == 13
    assert metrics.ece(p, y, 15) == pytest.approx((0.2 + 0.1) / 2)


def test_summarize_has_the_four_metrics():
    rng = np.random.default_rng(7)
    p, y, _, _ = passes(rng)
    summary = metrics.summarize(p, y, 15)
    assert summary["n"] == p.size and summary["n_completed"] == int(y.sum())
    assert summary["log_loss"] == metrics.log_loss(p, y)
    assert summary["brier"] == metrics.brier(p, y)
    assert summary["auc"] == metrics.auc(p, y)
    assert summary["ece"] == metrics.ece(p, y, 15)


# ----- bootstrap -----------------------------------------------------------------------


def test_draws_are_those_of_the_paired_bootstrap():
    rng = np.random.default_rng(8)
    p, y, match, competition = passes(rng)
    q = np.clip(p + rng.normal(0, 0.1, p.size), 0.02, 0.98)
    ours, theirs = metrics.log_loss_values(p, y), metrics.log_loss_values(q, y)
    settings = {"master_seed": 20261115, "seed_keys": (81,), "n_resamples": 300}
    interval = paired_bootstrap(ours, theirs, match, competition, **settings)
    draws = metrics.draw_matches(match, competition, **settings)
    assert draws.n_matches == interval.n_matches and draws.n_resamples == 300
    assert (draws.seed_entropy, draws.seed_spawn_key) == (
        interval.seed_entropy,
        interval.seed_spawn_key,
    )
    # The same statistic from the match weights of our draws gives the same interval.
    weights = draws.counts[:, draws.match_of_row]
    replicates = (weights @ (ours - theirs)) / weights.sum(axis=1)
    lower, upper = metrics.percentile_interval(replicates, 0.95)
    assert lower == pytest.approx(interval.lower, rel=1e-10)
    assert upper == pytest.approx(interval.upper, rel=1e-10)
    # Every resample keeps the number of matches of each competition.
    assert (draws.counts.sum(axis=1) == draws.n_matches).all()
    other = metrics.draw_matches(match, competition, **{**settings, "seed_keys": (82,)})
    assert not np.array_equal(other.counts, draws.counts)


def test_match_positions_follow_the_order_of_the_totals():
    match = np.array([105, 101, 103, 101, 104, 102, 105, 103])
    competition = np.array([11, 2, 2, 2, 11, 11, 11, 2])
    draws = metrics.draw_matches(match, competition, master_seed=1, n_resamples=4)
    # Order of the totals: competition 2 (101, 103), then competition 11 (102, 104, 105).
    assert draws.match_of_row.tolist() == [4, 0, 1, 0, 3, 2, 4, 1]
    # Positions 0 and 1 are drawn only among themselves, and so are 2, 3 and 4.
    assert (draws.drawn[:, :2] < 2).all() and (draws.drawn[:, 2:] >= 2).all()


@pytest.mark.parametrize("ties", [True, False])
def test_bootstrap_auc_equals_the_auc_of_the_resampled_rows(ties):
    rng = np.random.default_rng(9)
    p, y, match, competition = passes(rng, n=300, n_matches=8, ties=ties)
    q = np.round(np.clip(p + rng.normal(0, 0.2, p.size), 0.02, 0.98), 1)
    draws = metrics.draw_matches(match, competition, master_seed=5, seed_keys=(1,), n_resamples=40)
    auc_p, replicates_p = metrics.bootstrap_auc(p, y, draws)
    auc_q, replicates_q = metrics.bootstrap_auc(q, y, draws)
    assert auc_p == pytest.approx(metrics.auc(p, y), rel=1e-14)
    assert auc_q == pytest.approx(brute_auc(q, y), rel=1e-13)

    # The resampled rows, built by hand: every drawn match brings all its passes.
    match_order = np.unique(np.column_stack([competition, match]), axis=0)[:, 1]
    for b in range(draws.n_resamples):
        rows = np.concatenate(
            [np.flatnonzero(match == match_order[position]) for position in draws.drawn[b]]
        )
        assert replicates_p[b] == pytest.approx(metrics.auc(p[rows], y[rows]), rel=1e-13)
        naive = metrics.auc(p[rows], y[rows]) - metrics.auc(q[rows], y[rows])
        assert replicates_p[b] - replicates_q[b] == pytest.approx(naive, abs=1e-13)
    assert replicates_p[:3] == pytest.approx(
        [brute_auc(p, y, draws.counts[b][draws.match_of_row]) for b in range(3)], rel=1e-13
    )


def test_pair_sums_in_blocks_of_tie_groups(monkeypatch):
    rng = np.random.default_rng(10)
    p, y, match, competition = passes(rng, n=500, ties=False)
    draws = metrics.draw_matches(match, competition, master_seed=2, n_resamples=5)
    whole = metrics.match_pair_sums(p, y, draws.match_of_row, draws.n_matches)
    monkeypatch.setattr(metrics, "GROUP_BLOCK", 7)
    blocks = metrics.match_pair_sums(p, y, draws.match_of_row, draws.n_matches)
    assert np.array_equal(whole.sums, blocks.sums)
    assert whole.sums.sum() == pytest.approx(brute_auc(p, y) * y.sum() * (1 - y).sum(), rel=1e-13)
    assert whole.n_completed.sum() == y.sum() and whole.n_failed.sum() == (1 - y).sum()


def test_a_resample_with_one_class_is_an_error():
    # Each match has passes of one class, so a resample of two times the same match
    # has no pair.
    p = np.array([0.2, 0.4, 0.6, 0.8])
    y = np.array([0, 0, 1, 1])
    match = np.array([1, 1, 2, 2])
    draws = metrics.draw_matches(match, np.full(4, 9), master_seed=1, n_resamples=50)
    with pytest.raises(ValueError, match="one class"):
        metrics.bootstrap_auc(p, y, draws)


def test_percentile_interval():
    replicates = np.arange(101.0)
    assert metrics.percentile_interval(replicates, 0.9) == pytest.approx((5.0, 95.0))
    with pytest.raises(ValueError):
        metrics.percentile_interval(replicates, 1.0)


# ----- summary of the replicates of the label shuffle ----------------------------------


def test_t_summary_by_hand():
    # 0.45, 0.46, ..., 0.55: mean 0.5, sum of squares 2 (1 + 4 + 9 + 16 + 25) 1e-4 = 0.011,
    # s^2 = 0.011 / 10 = 0.0011 and s / sqrt(11) = sqrt(0.0001) = 0.01.
    values = [0.50 + 0.01 * k for k in range(-5, 6)]
    summary = metrics.t_summary(values, 0.95, 0.5)
    assert summary["n"] == 11 and summary["level"] == 0.95 and summary["centre"] == 0.5
    assert summary["mean"] == pytest.approx(0.5, abs=1e-15)
    assert summary["sd"] == pytest.approx(0.0011**0.5, rel=1e-12)
    assert summary["min"] == pytest.approx(0.45) and summary["max"] == pytest.approx(0.55)
    # The quantile of SPEC 7.3 for 11 replicates: 2.228.
    assert summary["t_quantile"] == pytest.approx(2.228, abs=5e-4)
    assert summary["half_width"] == pytest.approx(0.02228, abs=5e-6)
    assert summary["half_width"] == pytest.approx(summary["t_quantile"] * 0.01, rel=1e-12)
    assert summary["lower"] == pytest.approx(0.5 - 0.02228, abs=5e-6)
    assert summary["upper"] == pytest.approx(0.5 + 0.02228, abs=5e-6)
    assert summary["contains_centre"] is True
    # 0.51 to 0.55 are above 0.5; 0.50 itself is not exact in floating point, so it is
    # left out of the count on purpose.
    assert metrics.t_summary([0.45, 0.46, 0.51, 0.52, 0.53], 0.95, 0.5)["n_above"] == 3


def test_t_summary_of_values_away_from_the_centre():
    # The same spread around 0.535: 0.535 - 0.02228 = 0.5127 is above 0.5.
    values = [0.535 + 0.01 * k for k in range(-5, 6)]
    summary = metrics.t_summary(values, 0.95, 0.5)
    assert summary["lower"] == pytest.approx(0.51272, abs=5e-6)
    assert summary["upper"] == pytest.approx(0.55728, abs=5e-6)
    assert summary["contains_centre"] is False
    # 0.485 and 0.495 are below 0.5, the other nine values are above it.
    assert summary["n_above"] == 9
    # A wider level gives a wider interval; the one of 0.999 reaches 0.5.
    assert metrics.t_summary(values, 0.999, 0.5)["contains_centre"] is True


def test_t_summary_against_scipy_and_numpy():
    from scipy import stats

    values = np.random.default_rng(4).normal(0.51, 0.02, 7)
    summary = metrics.t_summary(values, 0.9, 0.5)
    lower, upper = stats.t.interval(0.9, 6, loc=values.mean(), scale=stats.sem(values))
    assert summary["lower"] == pytest.approx(lower, rel=1e-12)
    assert summary["upper"] == pytest.approx(upper, rel=1e-12)
    assert summary["sd"] == pytest.approx(np.std(values, ddof=1), rel=1e-12)
    assert summary["n_above"] == int((values > 0.5).sum())


def test_t_summary_of_equal_values_and_of_too_few():
    same = metrics.t_summary([0.5, 0.5, 0.5], 0.95, 0.5)
    assert (same["sd"], same["lower"], same["upper"]) == (0.0, 0.5, 0.5)
    assert same["contains_centre"] is True and same["n_above"] == 0
    one = metrics.t_summary([0.52], 0.95, 0.5)
    assert one["n"] == 1 and one["mean"] == 0.52 and one["n_above"] == 1
    assert one["sd"] is None and one["lower"] is None and one["contains_centre"] is None
    none = metrics.t_summary([], 0.95, 0.5)
    assert none["n"] == 0 and none["mean"] is None and none["contains_centre"] is None
    with pytest.raises(ValueError, match="level"):
        metrics.t_summary([0.5, 0.6], 1.0, 0.5)
    with pytest.raises(ValueError, match="finite"):
        metrics.t_summary([0.5, np.nan], 0.95, 0.5)
