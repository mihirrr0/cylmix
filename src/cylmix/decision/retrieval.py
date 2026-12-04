"""Player retrieval from the style of the passes: the numbers (SPEC 7.4 (b), amendment 10).

"Can we recognise a player from the style of his passes?" The models stay frozen.

Style vector of a player in a split: the mean over his passes of the responsibilities
``r_ik`` under the frozen model with its weights pi, full pass ``(s, ell, theta)``. K
numbers for IND, CYL and GMM4; 3K numbers (the leaves, parent after parent) for HIER.
Two reference vectors: the share of the passes of the player in each of the 192 start
zones (the heat map of an analyst), and random vectors (control).

Retrieval: the gallery holds the training vectors of all eligible players. For the
query vector of a player (from a later split), ``d_g`` = L1 distance to the gallery
vector of player g, and

    rank = 1 + #{g != own : d_g <= d_own}.

A tie counts against the player (the pessimistic rule): with equal vectors for all
players every rank is N. Top-k = share of players with rank <= k; MRR = mean of 1 / rank.

Intervals: the eligible players (queries) are drawn with replacement, the gallery stays
whole, so the ranks do not change and a replicate is the mean of the per-player values
of the drawn players. Percentile interval. A paired difference of two rows uses the same
drawn players for both.

This module has no file access; the stages are in ``retrieval_run``.
"""

from collections.abc import Sequence
from typing import Any

import numpy as np
from scipy import sparse

from cylmix.models import HIER
from cylmix.pitch import N_ZONES, zone_index

MRR = "mrr"


# ----- style vectors -------------------------------------------------------------------


def style_dimension(model: Any) -> int:
    """Length of the style vector: K, or K L (the leaves) for a hierarchical model."""
    return model.K * model.L if isinstance(model, HIER) else model.K


def pass_vectors(model: Any, z: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Responsibilities of each pass under the model with its own weights, shape (N, D).

    IND, CYL, GMM4: ``r_nj`` (D = K). HIER: the joint responsibilities ``tau_njk`` of
    parent j and child k, in the order (j, k) -> j L + k (D = K L); their sum over the
    children of j is ``r_nj``. Each row sums to 1.
    """
    if isinstance(model, HIER):
        leaves = model.leaf_responsibilities(z, theta)
        return leaves.reshape(leaves.shape[0], -1)
    return model.responsibilities(z, theta)


def player_index(player_ids: np.ndarray | Sequence[int]) -> tuple[np.ndarray, np.ndarray]:
    """Sorted player ids (P,) and the position of the player of each pass in them (N,)."""
    players, codes = np.unique(np.asarray(player_ids, dtype=np.int64), return_inverse=True)
    return players, codes.reshape(-1)


def _membership(codes: np.ndarray, n_players: int) -> sparse.csr_matrix:
    """Sparse (P, N) matrix with a 1 where pass n belongs to player p."""
    n = codes.shape[0]
    return sparse.csr_matrix((np.ones(n), (codes, np.arange(n))), shape=(n_players, n))


def pass_counts(codes: np.ndarray, n_players: int) -> np.ndarray:
    """Number of passes of each player; every player must have at least one."""
    counts = np.bincount(codes, minlength=n_players)
    if counts.shape[0] != n_players or np.any(counts == 0):
        raise ValueError("every player of the index needs at least one pass")
    return counts


def style_vectors(
    model: Any,
    z: np.ndarray,
    theta: np.ndarray,
    codes: np.ndarray,
    n_players: int,
    chunk_rows: int,
) -> np.ndarray:
    """Mean responsibility of the passes of each player, shape (P, D) (SPEC 7.4 (b)).

    ``vector_p = (1 / n_p) sum_{n of p} pass_vectors(model)_n``. The passes are taken in
    blocks of ``chunk_rows`` rows, so the (N, D) matrix is never held as a whole.
    """
    counts = pass_counts(codes, n_players)
    sums = np.zeros((n_players, style_dimension(model)))
    for a in range(0, codes.shape[0], chunk_rows):
        b = a + chunk_rows
        sums += _membership(codes[a:b], n_players) @ pass_vectors(model, z[a:b], theta[a:b])
    return sums / counts[:, None]


def heatmap_vectors(start: np.ndarray, codes: np.ndarray, n_players: int) -> np.ndarray:
    """Share of the passes of each player in each start zone, shape (P, 192).

    The zones are those of ``cylmix.pitch.zone_index`` (16 x 12, SPEC 7.1).
    """
    zones = zone_index(start)
    if np.any(zones < 0):
        raise ValueError("a start point is off the pitch")
    counts = pass_counts(codes, n_players)
    cells = sparse.coo_matrix(
        (np.ones(codes.shape[0]), (codes, zones)), shape=(n_players, N_ZONES)
    ).toarray()
    return cells / counts[:, None]


def random_vectors(n: int, dimension: int, rng: np.random.Generator) -> np.ndarray:
    """``n`` independent vectors, uniform on the simplex (Dirichlet(1, ..., 1)), (n, D).

    They are non-negative and sum to 1 as a style vector does, and hold no information
    about a player.
    """
    return rng.dirichlet(np.ones(dimension), size=n)


# ----- retrieval -----------------------------------------------------------------------


def l1_distances(queries: np.ndarray, gallery: np.ndarray, chunk_rows: int = 64) -> np.ndarray:
    """``d[q, g] = sum_k |queries[q, k] - gallery[g, k]|``, shape (Q, G)."""
    queries, gallery = np.asarray(queries, dtype=float), np.asarray(gallery, dtype=float)
    if queries.ndim != 2 or gallery.ndim != 2 or queries.shape[1] != gallery.shape[1]:
        raise ValueError(
            f"queries {queries.shape} and gallery {gallery.shape} need the same dimension"
        )
    out = np.empty((queries.shape[0], gallery.shape[0]))
    for a in range(0, queries.shape[0], chunk_rows):
        b = a + chunk_rows
        out[a:b] = np.abs(queries[a:b, None, :] - gallery[None, :, :]).sum(axis=2)
    return out


def ranks_from_distances(distances: np.ndarray, own: np.ndarray | None = None) -> np.ndarray:
    """Rank of the own gallery entry of each query, shape (Q,), values 1 to G.

    ``rank_q = 1 + #{g != own_q : d[q, g] <= d[q, own_q]}``, which is the number of all
    g with ``d[q, g] <= d[q, own_q]``. ``own`` is the gallery column of each query
    (default: query q belongs to column q).
    """
    distances = np.asarray(distances, dtype=float)
    n_queries = distances.shape[0]
    own = np.arange(n_queries) if own is None else np.asarray(own, dtype=np.int64)
    if own.shape != (n_queries,) or np.any(own < 0) or np.any(own >= distances.shape[1]):
        raise ValueError("each query needs one gallery column of its own")
    own_distance = distances[np.arange(n_queries), own]
    return (distances <= own_distance[:, None]).sum(axis=1)


def retrieval_ranks(queries: np.ndarray, gallery: np.ndarray, chunk_rows: int = 64) -> np.ndarray:
    """Ranks of aligned vectors: row q of both arrays is the same player, shape (N,)."""
    if np.shape(queries) != np.shape(gallery):
        raise ValueError("queries and gallery must hold the same players in the same order")
    return ranks_from_distances(l1_distances(queries, gallery, chunk_rows))


def metric_names(top_k: Sequence[int]) -> list[str]:
    """Column names of the metrics: ``top<k>`` for each k, then ``mrr``."""
    return [f"top{int(k)}" for k in top_k] + [MRR]


def player_scores(ranks: np.ndarray, top_k: Sequence[int]) -> np.ndarray:
    """Per-player values whose means are the metrics, shape (N, len(top_k) + 1).

    Column of k: 1 if rank <= k, else 0. Last column: 1 / rank.
    """
    ranks = np.asarray(ranks)
    if ranks.ndim != 1 or ranks.size == 0 or np.any(ranks < 1):
        raise ValueError("ranks must be a non-empty vector of positive integers")
    hits = [(ranks <= int(k)).astype(float) for k in top_k]
    return np.column_stack([*hits, 1.0 / ranks])


def retrieval_metrics(ranks: np.ndarray, top_k: Sequence[int]) -> dict[str, float]:
    """Top-k for each k and the mean reciprocal rank."""
    means = player_scores(ranks, top_k).mean(axis=0)
    return dict(zip(metric_names(top_k), map(float, means), strict=True))


def chance_mrr(n: int) -> float:
    """MRR of vectors without information: ``H_n / n`` with ``H_n = sum_{r=1..n} 1 / r``.

    Without ties the rank is uniform on 1..n, so E[1 / rank] = (1 / n) sum_r 1 / r.
    The top-k of chance is k / n.
    """
    return float(np.sum(1.0 / np.arange(1, n + 1)) / n)


# ----- players -------------------------------------------------------------------------


def eligible_players(
    gallery_ids: np.ndarray,
    gallery_passes: np.ndarray,
    query_ids: np.ndarray,
    query_passes: np.ndarray,
    min_gallery: int,
    min_query: int,
) -> np.ndarray:
    """Sorted ids of the players with enough passes in both splits (SPEC 7.4 (b)).

    At least ``min_gallery`` passes in the gallery split and ``min_query`` in the query
    split.
    """
    gallery_ids, query_ids = np.asarray(gallery_ids), np.asarray(query_ids)
    in_gallery = gallery_ids[np.asarray(gallery_passes) >= min_gallery]
    in_query = query_ids[np.asarray(query_passes) >= min_query]
    return np.intersect1d(in_gallery, in_query).astype(np.int64)


def positions(ids: np.ndarray, wanted: np.ndarray) -> np.ndarray:
    """Position of each id of ``wanted`` in the sorted, unique vector ``ids``."""
    ids, wanted = np.asarray(ids), np.asarray(wanted)
    at = np.searchsorted(ids, wanted)
    if np.any(at >= ids.shape[0]) or np.any(ids[np.minimum(at, ids.shape[0] - 1)] != wanted):
        raise ValueError("a wanted player is not in the list of ids")
    return at


# ----- bootstrap over players ----------------------------------------------------------


def draw_player_counts(n: int, n_resamples: int, seed: np.random.SeedSequence) -> np.ndarray:
    """How many times each player is drawn in each resample, shape (n_resamples, n).

    One call ``rng.integers(0, n, size=(n_resamples, n))`` draws n players with
    replacement for every resample; row b counts the draws of each player.
    """
    if n < 1 or n_resamples < 1:
        raise ValueError("n and n_resamples must be at least 1")
    drawn = np.random.default_rng(seed).integers(0, n, size=(n_resamples, n))
    flat = (drawn + n * np.arange(n_resamples)[:, None]).ravel()
    return np.bincount(flat, minlength=n_resamples * n).reshape(n_resamples, n)


def resampled_means(values: np.ndarray, counts: np.ndarray) -> np.ndarray:
    """Mean of ``values`` over the drawn players of each resample.

    ``values`` is (n,) or (n, M) with one row per player; the result is (B,) or (B, M).
    """
    values = np.asarray(values, dtype=float)
    if values.shape[0] != counts.shape[1]:
        raise ValueError("values and counts are not for the same number of players")
    return counts @ values / counts.shape[1]


def percentile_interval(replicates: np.ndarray, level: float) -> tuple[np.ndarray, np.ndarray]:
    """The ``(1 - level) / 2`` and ``1 - (1 - level) / 2`` quantiles along the first axis."""
    if not 0.0 < level < 1.0:
        raise ValueError(f"level must be inside (0, 1), got {level!r}")
    tail = 0.5 * (1.0 - level)
    lower, upper = np.quantile(replicates, [tail, 1.0 - tail], axis=0)
    return lower, upper


def bootstrap_means(
    values: np.ndarray, counts: np.ndarray, level: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Mean over the players, and the percentile interval of the resampled means.

    For a paired difference of two rows, pass the difference of their per-player values
    with the same ``counts``.
    """
    values = np.asarray(values, dtype=float)
    lower, upper = percentile_interval(resampled_means(values, counts), level)
    return values.mean(axis=0), lower, upper
