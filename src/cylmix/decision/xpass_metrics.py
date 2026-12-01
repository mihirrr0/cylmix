"""Metrics of a completion forecast and the match bootstrap of the AUC (SPEC section 7.3).

For N passes with a forecast ``p`` (N,) of P(complete) and the outcome ``y`` (N,) in {0, 1}:

- clip, before any metric: ``p <- min(max(p, 1e-12), 1 - 1e-12)``;
- log-loss ``= -mean(y log p + (1 - y) log(1 - p))``;
- Brier ``= mean (p - y)^2``;
- AUC: the share of the pairs (completed pass, failed pass) in which the completed pass
  has the higher forecast, a tie counted as 1/2;
- ECE: the pairs (p, y) sorted by p with a stable sort (rows in the order given), cut
  into 15 consecutive groups as ``numpy.array_split`` does,
  ``ECE = sum_b (n_b / N) |mean p - mean y|``.

Bootstrap of the AUC (SPEC 7.3, "Intervals"): whole matches are drawn inside each
competition, with the stream and the draws of ``cylmix.stats`` (so the log-loss, the
Brier score and the AUC of one split use the same resampled matches), and the AUC is
computed again in each resample. A resample gives match m the weight c_m (the number of
times it was drawn), and its AUC is

    AUC_b = (sum_{m, m'} c_m c_m' S[m, m']) / ((sum_m c_m n1_m) (sum_m c_m n0_m)),

where ``S[m, m']`` is the sum of the pair values (1, 1/2 or 0) over the completed passes
of match m and the failed passes of match m', and n1_m, n0_m are the class counts of
match m. ``S`` is computed one time per forecaster from one sort, so a resample costs
O(M^2) and not O(N log N). The values of ``S`` are multiples of 1/2, exact in floating
point, so this is the AUC of the resampled rows and not an approximation.

Label shuffle (SPEC 7.3, "NC2"): a metric is computed for each of n permutations of the
training labels. ``t_summary`` gives the mean, the standard deviation
``s = sqrt(sum_r (v_r - mean)^2 / (n - 1))`` and the t interval of the mean,
``mean +- t_{(1 + level) / 2, n - 1} * s / sqrt(n)`` (2.228 for n = 11 and level 0.95).
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np
from scipy import sparse
from scipy import stats as scipy_stats

from cylmix.decision.xpass import P_CEILING, P_FLOOR
from cylmix.seeds import stream
from cylmix.stats import STREAM_NAME, draw_match_indices, match_totals

ECE_BINS = 15
# Tie groups per block of the pair sums; bounds the memory at block x matches numbers.
GROUP_BLOCK = 20_000


def _checked(p: np.ndarray, y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """``p`` as floats in [0, 1] and ``y`` as floats 0 and 1, both (N,) with N >= 1."""
    p = np.asarray(p, dtype=float)
    y = np.asarray(y)
    if p.ndim != 1 or y.shape != p.shape or p.size == 0:
        raise ValueError(f"expected p (N,) and y (N,) with N >= 1, got {p.shape}, {y.shape}")
    if not np.isfinite(p).all() or (p < 0.0).any() or (p > 1.0).any():
        raise ValueError("a probability is not finite or not in [0, 1]")
    if not np.isin(y, (0, 1)).all():
        raise ValueError("the outcome must hold 0 and 1 only")
    return p, y.astype(float)


def clip_probability(p: np.ndarray) -> tuple[np.ndarray, int]:
    """The clip of SPEC 7.3 and the number of clipped entries. A NaN stays a NaN."""
    p = np.asarray(p, dtype=float)
    with np.errstate(invalid="ignore"):
        outside = (p < P_FLOOR) | (p > P_CEILING)
    return np.clip(p, P_FLOOR, P_CEILING), int(outside.sum())


def log_loss_values(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-pass ``-(y log p + (1 - y) log(1 - p))``, shape (N,). ``p`` must be clipped."""
    p, y = _checked(p, y)
    if (p <= 0.0).any() or (p >= 1.0).any():
        raise ValueError("the log-loss needs clipped probabilities (0 < p < 1)")
    return -np.where(y == 1.0, np.log(p), np.log1p(-p))


def squared_error_values(p: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Per-pass ``(p - y)^2``, shape (N,)."""
    p, y = _checked(p, y)
    return (p - y) ** 2


def log_loss(p: np.ndarray, y: np.ndarray) -> float:
    """``-mean(y log p + (1 - y) log(1 - p))``."""
    return float(log_loss_values(p, y).mean())


def brier(p: np.ndarray, y: np.ndarray) -> float:
    """``mean (p - y)^2``."""
    return float(squared_error_values(p, y).mean())


def _tie_groups(sorted_p: np.ndarray) -> np.ndarray:
    """Index of the group of equal values of each entry of an ascending vector."""
    return np.cumsum(np.concatenate([[True], sorted_p[1:] != sorted_p[:-1]])) - 1


def auc(p: np.ndarray, y: np.ndarray, weights: np.ndarray | None = None) -> float:
    """Area under the ROC curve, a tie counted as 1/2 (SPEC 7.3).

    ``sum over pairs (i completed, j failed) of w_i w_j k(p_i, p_j)`` divided by
    ``(sum of w over completed) (sum of w over failed)``, with k = 1 if p_i > p_j, 1/2 if
    equal, else 0. ``weights`` (N,) defaults to 1; an integer weight is a row repeated.
    """
    p, y = _checked(p, y)
    w = np.ones_like(p) if weights is None else np.asarray(weights, dtype=float)
    if w.shape != p.shape or (w < 0.0).any():
        raise ValueError("weights must be (N,) and not negative")
    order = np.argsort(p, kind="stable")
    group = _tie_groups(p[order])
    completed = np.bincount(group, weights=(w * y)[order])
    failed = np.bincount(group, weights=(w * (1.0 - y))[order])
    n_completed, n_failed = completed.sum(), failed.sum()
    if n_completed == 0.0 or n_failed == 0.0:
        raise ValueError("the AUC needs passes of both classes")
    below = np.cumsum(failed) - failed
    return float((completed * (below + 0.5 * failed)).sum() / (n_completed * n_failed))


def reliability_bins(p: np.ndarray, y: np.ndarray, n_bins: int = ECE_BINS) -> dict[str, np.ndarray]:
    """The equal-mass bins of the ECE: ``n``, ``mean_probability``, ``mean_outcome`` per bin.

    Stable sort by p (rows in the order given), then ``numpy.array_split`` into
    ``n_bins`` consecutive groups. A bin without a pass (N < n_bins) has n = 0 and NaN
    means.
    """
    p, y = _checked(p, y)
    order = np.argsort(p, kind="stable")
    counts, mean_p, mean_y = [], [], []
    for rows in np.array_split(order, n_bins):
        counts.append(rows.size)
        mean_p.append(p[rows].mean() if rows.size else np.nan)
        mean_y.append(y[rows].mean() if rows.size else np.nan)
    return {
        "n": np.array(counts, dtype=np.int64),
        "mean_probability": np.array(mean_p),
        "mean_outcome": np.array(mean_y),
    }


def bins_ece(bins: dict[str, np.ndarray]) -> float:
    """``sum_b (n_b / N) |mean p - mean y|`` over the bins that hold a pass."""
    filled = bins["n"] > 0
    gap = np.abs(bins["mean_probability"][filled] - bins["mean_outcome"][filled])
    return float((bins["n"][filled] * gap).sum() / bins["n"].sum())


def ece(p: np.ndarray, y: np.ndarray, n_bins: int = ECE_BINS) -> float:
    """Expected calibration error with ``n_bins`` equal-mass bins (SPEC 7.3)."""
    return bins_ece(reliability_bins(p, y, n_bins))


def summarize(p: np.ndarray, y: np.ndarray, n_bins: int = ECE_BINS) -> dict[str, float | int]:
    """The four metrics of a clipped forecast, with the pass counts."""
    p, y = _checked(p, y)
    return {
        "n": int(p.size),
        "n_completed": int(y.sum()),
        "completion_rate": float(y.mean()),
        "mean_probability": float(p.mean()),
        "log_loss": log_loss(p, y),
        "brier": brier(p, y),
        "auc": auc(p, y),
        "ece": ece(p, y, n_bins),
    }


# ----- match bootstrap of the AUC ------------------------------------------------------


@dataclass(frozen=True)
class MatchDraws:
    """The resampled matches of one split, in the form the AUC needs.

    ``match_of_row`` (N,): position of the match of each pass in the match order of
    ``cylmix.stats.match_totals`` (competition, then match). ``counts`` (B, M): how many
    times each match was drawn in each resample. ``drawn`` (B, M): the drawn positions,
    exactly the array that ``cylmix.stats.resampled_statistics`` uses.
    """

    match_of_row: np.ndarray
    counts: np.ndarray
    drawn: np.ndarray
    seed_entropy: int
    seed_spawn_key: tuple[int, ...]

    @property
    def n_matches(self) -> int:
        return int(self.counts.shape[1])

    @property
    def n_resamples(self) -> int:
        return int(self.counts.shape[0])


def draw_matches(
    match_ids: np.ndarray,
    competition_ids: np.ndarray,
    *,
    master_seed: int,
    seed_keys: Sequence[int] = (),
    n_resamples: int,
) -> MatchDraws:
    """The draws of ``cylmix.stats.paired_bootstrap`` for the same passes, seed and keys.

    The generator, the match order and the call of ``draw_match_indices`` are those of
    ``cylmix.stats.bootstrap_mean_difference``, so resample b holds the same matches
    here and there.
    """
    match_ids = np.asarray(match_ids)
    totals = match_totals(np.zeros(match_ids.size), match_ids, competition_ids)
    seed = stream(master_seed, STREAM_NAME, *seed_keys)
    drawn = draw_match_indices(
        np.random.default_rng(seed), totals.block_starts, totals.block_sizes, int(n_resamples)
    )
    n_matches = totals.match_ids.size
    counts = np.zeros((drawn.shape[0], n_matches))
    np.add.at(counts, (np.arange(drawn.shape[0])[:, None], drawn), 1.0)
    # Position of each match in the order of the totals, then of each row.
    by_id = np.argsort(totals.match_ids, kind="stable")
    match_of_row = by_id[np.searchsorted(totals.match_ids[by_id], match_ids)]
    return MatchDraws(
        match_of_row=match_of_row,
        counts=counts,
        drawn=drawn,
        seed_entropy=int(seed.entropy),
        seed_spawn_key=tuple(int(k) for k in seed.spawn_key),
    )


@dataclass(frozen=True)
class PairSums:
    """``sums[m, m']``: pair values of the completed passes of m against the failed of m'."""

    sums: np.ndarray
    n_completed: np.ndarray
    n_failed: np.ndarray

    @property
    def auc(self) -> float:
        return float(self.sums.sum() / (self.n_completed.sum() * self.n_failed.sum()))


def match_pair_sums(
    p: np.ndarray, y: np.ndarray, match_of_row: np.ndarray, n_matches: int
) -> PairSums:
    """Pair values summed by (match of the completed pass, match of the failed pass).

    One stable sort by p. With the groups of equal p in ascending order, ``C[g, m]`` the
    completed and ``F[g, m]`` the failed passes of match m in group g:
    ``S = C^T (cumulative F of the groups below + F / 2)``.
    """
    p, y = _checked(p, y)
    match_of_row = np.asarray(match_of_row)
    order = np.argsort(p, kind="stable")
    group = _tie_groups(p[order])
    n_groups = int(group[-1]) + 1
    matches = match_of_row[order]
    is_completed = y[order] == 1.0

    def counts(rows: np.ndarray) -> sparse.csr_matrix:
        ones = np.ones(int(rows.sum()))
        return sparse.csr_matrix((ones, (group[rows], matches[rows])), shape=(n_groups, n_matches))

    completed, failed = counts(is_completed), counts(~is_completed)
    sums = np.zeros((n_matches, n_matches))
    seen = np.zeros(n_matches)
    for a in range(0, n_groups, GROUP_BLOCK):
        block = failed[a : a + GROUP_BLOCK].toarray()
        below = seen + np.cumsum(block, axis=0) - block
        sums += completed[a : a + GROUP_BLOCK].T @ (below + 0.5 * block)
        seen += block.sum(axis=0)
    return PairSums(
        sums=sums,
        n_completed=np.bincount(match_of_row[y == 1.0], minlength=n_matches).astype(float),
        n_failed=np.bincount(match_of_row[y == 0.0], minlength=n_matches).astype(float),
    )


def auc_replicates(pairs: PairSums, counts: np.ndarray) -> np.ndarray:
    """The AUC of each resample, shape (B,), from the match counts (B, M) of the draws."""
    numerator = ((counts @ pairs.sums) * counts).sum(axis=1)
    denominator = (counts @ pairs.n_completed) * (counts @ pairs.n_failed)
    if (denominator == 0.0).any():
        raise ValueError("a resample has passes of one class only: its AUC is not defined")
    return numerator / denominator


def bootstrap_auc(p: np.ndarray, y: np.ndarray, draws: MatchDraws) -> tuple[float, np.ndarray]:
    """The AUC of all passes and its replicates (B,) on the drawn matches."""
    pairs = match_pair_sums(p, y, draws.match_of_row, draws.n_matches)
    return pairs.auc, auc_replicates(pairs, draws.counts)


def percentile_interval(replicates: np.ndarray, level: float) -> tuple[float, float]:
    """Percentile interval of ``cylmix.stats``: the two tail quantiles of the replicates."""
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be inside (0, 1), got {level!r}")
    tail = 0.5 * (1.0 - level)
    lower, upper = np.quantile(replicates, [tail, 1.0 - tail])
    return float(lower), float(upper)


def t_summary(
    values: Sequence[float], level: float, centre: float
) -> dict[str, float | int | None]:
    """Mean, spread and t interval of the mean of ``values`` (SPEC 7.3, "NC2").

    ``sd`` has the divisor n - 1 and the interval is
    ``mean +- t_quantile * sd / sqrt(n)`` with the quantile ``(1 + level) / 2`` of the t
    distribution with n - 1 degrees of freedom. ``n_above`` counts the values above
    ``centre`` and ``contains_centre`` says if ``lower <= centre <= upper``. With fewer
    than two values there is no spread and no interval (``None``).
    """
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be inside (0, 1), got {level!r}")
    v = np.asarray(values, dtype=float)
    if v.ndim != 1 or not np.isfinite(v).all():
        raise ValueError("the values must be a list of finite numbers")
    n = int(v.size)
    out: dict[str, float | int | None] = {
        "n": n,
        "mean": float(v.mean()) if n else None,
        "sd": None,
        "min": float(v.min()) if n else None,
        "max": float(v.max()) if n else None,
        "centre": float(centre),
        "n_above": int((v > centre).sum()),
        "level": float(level),
        "t_quantile": None,
        "half_width": None,
        "lower": None,
        "upper": None,
        "contains_centre": None,
    }
    if n < 2:
        return out
    mean, sd = float(v.mean()), float(v.std(ddof=1))
    quantile = float(scipy_stats.t.ppf(0.5 * (1.0 + level), n - 1))
    half = quantile * sd / float(np.sqrt(n))
    lower, upper = mean - half, mean + half
    out.update(
        sd=sd,
        t_quantile=quantile,
        half_width=half,
        lower=lower,
        upper=upper,
        contains_centre=bool(lower <= centre <= upper),
    )
    return out
