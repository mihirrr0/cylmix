"""Paired match-cluster bootstrap for the score difference of two models (SPEC section 6).

Passes of one match share teams, tactics and game state, so they are not independent. The
resampling unit is therefore the whole match, and matches are drawn inside each
competition so that every resample has the competition mix of the data.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import numpy as np

from cylmix.seeds import stream

# Values of the ``bootstrap`` block of configs/experiment.yaml. A test keeps them equal.
DEFAULT_N_RESAMPLES = 5000
DEFAULT_LEVEL = 0.95

# Name of the child stream of the master seed that all bootstrap draws come from.
STREAM_NAME = "bootstrap"


@dataclass(frozen=True)
class BootstrapInterval:
    """Mean paired difference "model minus reference" with its percentile interval.

    ``seed_entropy`` and ``seed_spawn_key`` identify the random stream:
    ``numpy.random.SeedSequence(entropy=seed_entropy, spawn_key=seed_spawn_key)``.
    """

    mean_difference: float
    lower: float
    upper: float
    level: float
    n_passes: int
    n_matches: int
    n_resamples: int
    seed_entropy: int
    seed_spawn_key: tuple[int, ...]


@dataclass(frozen=True)
class MatchTotals:
    """Per-match sums and pass counts, ordered by competition and then by match.

    Arrays of length M (matches). The matches of one competition are one contiguous block:
    competition ``c`` holds the positions ``block_starts[c]`` to
    ``block_starts[c] + block_sizes[c] - 1``.
    """

    match_ids: np.ndarray
    competition_ids: np.ndarray
    sums: np.ndarray
    counts: np.ndarray
    block_starts: np.ndarray
    block_sizes: np.ndarray


def paired_difference(
    model_values: np.ndarray | Sequence[float], reference_values: np.ndarray | Sequence[float]
) -> np.ndarray:
    """Per-pass difference ``model - reference`` of two models scored on the same passes."""
    model = _finite_vector(model_values, "model_values")
    reference = _finite_vector(reference_values, "reference_values")
    if model.shape != reference.shape:
        raise ValueError(
            f"model_values has {model.size} entries and reference_values has {reference.size}"
        )
    return model - reference


def match_totals(
    difference: np.ndarray | Sequence[float],
    match_ids: np.ndarray | Sequence,
    competition_ids: np.ndarray | Sequence,
) -> MatchTotals:
    """Reduce per-pass differences to one sum and one pass count per match.

    The bootstrap statistic needs only these two numbers per match, so each resample costs
    O(M) and not O(N). Matches are sorted by (competition, match), which makes the result
    independent of the row order of the input.
    """
    difference = _finite_vector(difference, "difference")
    match_ids = np.asarray(match_ids)
    competition_ids = np.asarray(competition_ids)
    for name, ids in (("match_ids", match_ids), ("competition_ids", competition_ids)):
        if ids.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional, got shape {ids.shape}")
        if ids.size != difference.size:
            raise ValueError(
                f"{name} has {ids.size} entries and there are {difference.size} differences"
            )
    if difference.size == 0:
        raise ValueError("there are no passes")

    matches, first_row, match_of_row = np.unique(match_ids, return_index=True, return_inverse=True)
    competition_of_match = competition_ids[first_row]
    conflict = competition_ids != competition_of_match[match_of_row]
    if conflict.any():
        bad = match_ids[np.flatnonzero(conflict)[0]]
        raise ValueError(f"match {bad.item()!r} appears in more than one competition")

    sums = np.bincount(match_of_row, weights=difference, minlength=matches.size)
    counts = np.bincount(match_of_row, minlength=matches.size)

    # ``matches`` is ascending, so a stable sort by competition keeps that order in a block.
    order = np.argsort(competition_of_match, kind="stable")
    competitions, block_starts, block_sizes = np.unique(
        competition_of_match[order], return_index=True, return_counts=True
    )
    if (block_sizes < 2).any():
        bad = competitions[np.flatnonzero(block_sizes < 2)[0]]
        raise ValueError(
            f"competition {bad.item()!r} has one match; "
            "resampling matches inside it needs at least two"
        )
    return MatchTotals(
        match_ids=matches[order],
        competition_ids=competition_of_match[order],
        sums=sums[order],
        counts=counts[order],
        block_starts=block_starts,
        block_sizes=block_sizes,
    )


def draw_match_indices(
    rng: np.random.Generator,
    block_starts: np.ndarray,
    block_sizes: np.ndarray,
    n_resamples: int,
) -> np.ndarray:
    """Positions of the drawn matches, shape (n_resamples, M).

    For each competition block of ``m`` matches, in block order, one call
    ``rng.integers(0, m, size=(n_resamples, m))`` draws ``m`` matches with replacement for
    every resample. So each resample keeps the number of matches of each competition.
    """
    blocks = [
        start + rng.integers(0, size, size=(n_resamples, size))
        for start, size in zip(block_starts.tolist(), block_sizes.tolist(), strict=True)
    ]
    return np.concatenate(blocks, axis=1)


def resampled_statistics(
    totals: MatchTotals, n_resamples: int, rng: np.random.Generator
) -> np.ndarray:
    """Bootstrap replicates of the statistic, shape (n_resamples,).

    Replicate b = (sum of the sums of the drawn matches) / (sum of their pass counts).
    Matches have different sizes, so this is a ratio and not a mean of match means.
    """
    drawn = draw_match_indices(rng, totals.block_starts, totals.block_sizes, n_resamples)
    return totals.sums[drawn].sum(axis=1) / totals.counts[drawn].sum(axis=1)


def bootstrap_mean_difference(
    difference: np.ndarray | Sequence[float],
    match_ids: np.ndarray | Sequence,
    competition_ids: np.ndarray | Sequence,
    *,
    master_seed: int,
    seed_keys: Sequence[int] = (),
    n_resamples: int = DEFAULT_N_RESAMPLES,
    level: float = DEFAULT_LEVEL,
) -> BootstrapInterval:
    """Mean per-pass difference and its match-cluster bootstrap interval (SPEC section 6).

    Statistic = (sum of per-pass differences) / (number of passes). Whole matches are
    drawn with replacement inside each competition, ``n_resamples`` times. The interval is
    the percentile interval: the ``(1 - level) / 2`` and ``1 - (1 - level) / 2`` quantiles
    of the replicates (linear interpolation between order statistics).

    The draws come from ``cylmix.seeds.stream(master_seed, "bootstrap", *seed_keys)``. Two
    calls with the same seed and keys on the same passes use the same resampled matches.
    """
    if int(n_resamples) != n_resamples or n_resamples < 1:
        raise ValueError(f"n_resamples must be a positive integer, got {n_resamples!r}")
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be inside (0, 1), got {level!r}")
    totals = match_totals(difference, match_ids, competition_ids)
    seed = stream(master_seed, STREAM_NAME, *seed_keys)
    replicates = resampled_statistics(totals, int(n_resamples), np.random.default_rng(seed))
    tail = 0.5 * (1.0 - level)
    lower, upper = np.quantile(replicates, [tail, 1.0 - tail])
    n_passes = int(totals.counts.sum())
    return BootstrapInterval(
        mean_difference=float(totals.sums.sum() / n_passes),
        lower=float(lower),
        upper=float(upper),
        level=float(level),
        n_passes=n_passes,
        n_matches=int(totals.counts.size),
        n_resamples=int(n_resamples),
        seed_entropy=int(seed.entropy),
        seed_spawn_key=tuple(int(k) for k in seed.spawn_key),
    )


def paired_bootstrap(
    model_values: np.ndarray | Sequence[float],
    reference_values: np.ndarray | Sequence[float],
    match_ids: np.ndarray | Sequence,
    competition_ids: np.ndarray | Sequence,
    *,
    master_seed: int,
    seed_keys: Sequence[int] = (),
    n_resamples: int = DEFAULT_N_RESAMPLES,
    level: float = DEFAULT_LEVEL,
) -> BootstrapInterval:
    """Bootstrap interval of the mean of ``model_values - reference_values``.

    Both vectors hold one value per pass, in the same pass order. See
    ``bootstrap_mean_difference`` for the statistic, the resampling and the seed.
    """
    return bootstrap_mean_difference(
        paired_difference(model_values, reference_values),
        match_ids,
        competition_ids,
        master_seed=master_seed,
        seed_keys=seed_keys,
        n_resamples=n_resamples,
        level=level,
    )


def _finite_vector(values: np.ndarray | Sequence[float], name: str) -> np.ndarray:
    """``values`` as a one-dimensional float array; NaN and infinite entries are an error."""
    array = np.asarray(values, dtype=float)
    if array.ndim != 1:
        raise ValueError(f"{name} must be one-dimensional, got shape {array.shape}")
    bad = ~np.isfinite(array)
    if bad.any():
        raise ValueError(
            f"{name} has {int(bad.sum())} NaN or infinite entries, the first at row "
            f"{int(np.flatnonzero(bad)[0])}"
        )
    return array
