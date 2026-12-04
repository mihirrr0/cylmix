"""Team forecast with few matches: the rules of SPEC section 7.4 (a), amendment 10.

"We have n matches of the next opponent. How well can we forecast where they play?"
The components of a fitted mixture stay frozen. Only the K mixing weights are learned
for a team T, from the passes of its n most recent training matches ``A(T, n)``:

    soft counts     N^T_k = sum_i r_ik          (r under the frozen model with weights pi)
    team weights    pi^T  = (N^T + tau pi) / (n^T + tau)        n^T = number of passes

and the zone forecast P(zone | s) of SPEC section 7.1 uses pi^T in place of pi. For HIER
the K weights are those of the parents; the child weights stay frozen. The supplement
repeats r_ik ∝ pi^T_k p_k(x_i) and the update from pi^T = pi until the weights stop
moving.

The baseline is the transition matrix of the team, shrunk by row to the global matrix P:

    P^T(z' | z) = (C^T_zz' + tau P(z' | z)) / (C^T_z + tau),

with C^T the counts (start zone, end zone) of the same passes and C^T_z the row sum.

A forecast under many weight settings costs one pass over the rays: the zone masses of
each component (``zones.component_zone_masses``) are mixed with every weight vector.

This module holds the rules as functions of arrays. The stages that read the files are
in ``scouting_eval``.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from scipy import sparse

from cylmix.decision.baselines import PROBABILITY_FLOOR
from cylmix.decision.zones import DEFAULT_ZONE_PANEL_NODES, component_zone_masses
from cylmix.pitch import N_ZONES
from cylmix.scoring import DEFAULT_CHUNK_ROWS, check_starts, map_chunks

MATCH_COLUMNS: list[str] = ["team_id", "match_id", "match_date"]
# A weight vector must sum to 1 within this value, as a weight override of the models.
WEIGHT_SUM_TOLERANCE = 1.0e-8
DEFAULT_ITERATION_TOLERANCE = 1.0e-10
DEFAULT_MAX_ROUNDS = 500
# Chunks of starts between two calls of ``progress`` in ``zone_log_loss``.
BLOCK_CHUNKS = 256


class ScoutingError(ValueError):
    """A rule of the scouting cannot be met (too few matches, a date out of order)."""


# ----- teams and matches ---------------------------------------------------------------


def team_matches(passes: pd.DataFrame) -> pd.DataFrame:
    """One row per (team, match) of a pass table: ``match_date`` and ``n_passes``.

    The passes of a team are the rows with its ``team_id``. Sorted by team and match.
    """
    grouped = passes.groupby(["team_id", "match_id"], sort=True)["match_date"]
    table = grouped.agg(["first", "nunique", "size"]).reset_index()
    if (table["nunique"] != 1).any():
        bad = int(table.loc[table["nunique"] != 1, "match_id"].iloc[0])
        raise ScoutingError(f"the match {bad} has more than one date")
    table = table.rename(columns={"first": "match_date", "size": "n_passes"})
    return table[[*MATCH_COLUMNS, "n_passes"]]


def adaptation_matches(matches: pd.DataFrame, n_max: int) -> pd.DataFrame:
    """The ``n_max`` latest matches of each team, with their rank (0 = the latest).

    ``matches`` has one row per (team, match) of the training split, as ``team_matches``
    makes it. The order is by ``(match_date, match_id)``, so ``A(T, n)`` is the set of
    rows of team T with ``rank < n``, for every n up to ``n_max``. A team with fewer
    matches raises ``ScoutingError``: its ``A(T, n_max)`` does not exist.
    """
    if n_max < 1:
        raise ValueError(f"n_max must be at least 1, got {n_max}")
    table = matches.assign(_date=pd.to_datetime(matches["match_date"]))
    if table.duplicated(["team_id", "match_id"]).any():
        raise ScoutingError("a (team, match) pair is listed two times")
    table = table.sort_values(["team_id", "_date", "match_id"], ascending=[True, False, False])
    table["rank"] = table.groupby("team_id").cumcount()
    available = table.groupby("team_id").size()
    if (available < n_max).any():
        team = int(available.index[available < n_max][0])
        raise ScoutingError(
            f"the team {team} has {int(available[team])} training matches, fewer than {n_max}"
        )
    kept = table[table["rank"] < n_max].drop(columns="_date")
    return kept.reset_index(drop=True)


def check_adaptation(adaptation: pd.DataFrame, scored: pd.DataFrame) -> pd.DataFrame:
    """Hard check that no adaptation match can see a scored match.

    ``adaptation``: rows (team, match, date) of the adaptation sets. ``scored``: one row
    per (team, match) of the scored passes. Raises ``ScoutingError`` if a scored match id
    is in an adaptation set of any team, or if an adaptation match of a team is not
    strictly earlier (by date) than every scored match of that team.

    Returns one row per team with scored matches: ``last_adaptation_date``,
    ``first_scored_date`` and ``n_scored_matches``.
    """
    shared = sorted(set(adaptation["match_id"]) & set(scored["match_id"]))
    if shared:
        raise ScoutingError(
            f"{len(shared)} scored matches are in an adaptation set, the first is {shared[0]}"
        )
    last = pd.to_datetime(adaptation["match_date"]).groupby(adaptation["team_id"]).max()
    dates = pd.to_datetime(scored["match_date"]).groupby(scored["team_id"])
    table = pd.DataFrame({"first_scored_date": dates.min(), "n_scored_matches": dates.size()}).join(
        last.rename("last_adaptation_date"), how="left"
    )
    unknown = table["last_adaptation_date"].isna()
    if unknown.any():
        raise ScoutingError(
            f"the team {int(table.index[unknown][0])} has scored passes and no adaptation match"
        )
    late = table["last_adaptation_date"] >= table["first_scored_date"]
    if late.any():
        team = int(table.index[late][0])
        raise ScoutingError(
            f"the team {team} has an adaptation match on "
            f"{table.loc[team, 'last_adaptation_date'].date()}, not before its first scored "
            f"match on {table.loc[team, 'first_scored_date'].date()}"
        )
    table = table.reset_index()
    for name in ("last_adaptation_date", "first_scored_date"):
        table[name] = table[name].dt.strftime("%Y-%m-%d")
    return table[["team_id", "last_adaptation_date", "first_scored_date", "n_scored_matches"]]


# ----- soft counts and weights ---------------------------------------------------------


def _groups(groups: np.ndarray, n_rows: int, n_groups: int) -> np.ndarray:
    index = np.asarray(groups)
    if index.shape != (n_rows,) or not np.issubdtype(index.dtype, np.integer):
        raise ValueError(f"expected one integer group per row ({n_rows},), got {index.shape}")
    if index.size and (index.min() < 0 or index.max() >= n_groups):
        raise ValueError(f"groups must be between 0 and {n_groups - 1}")
    return index


def soft_counts(responsibilities: np.ndarray, groups: np.ndarray, n_groups: int) -> np.ndarray:
    """``N_gk = sum_i r_ik`` over the rows i of each group g, shape (n_groups, K).

    ``responsibilities`` (N, K) under the frozen model with its own weights; ``groups``
    (N,) is the index of the team of each pass. A group without rows has counts 0.
    """
    r = np.asarray(responsibilities, dtype=float)
    if r.ndim != 2:
        raise ValueError(f"expected responsibilities (N, K), got {r.shape}")
    index = _groups(groups, r.shape[0], n_groups)
    rows = np.arange(r.shape[0])
    select = sparse.csr_array((np.ones(r.shape[0]), (index, rows)), shape=(n_groups, r.shape[0]))
    return np.asarray(select @ r)


def shrunk_weights(
    counts: np.ndarray, n_passes: np.ndarray | float, prior: np.ndarray, tau: np.ndarray | float
) -> np.ndarray:
    """``pi^T = (N^T + tau pi) / (n^T + tau)`` (SPEC section 7.4).

    ``counts`` (..., K) are the soft counts, ``n_passes`` (...) the number of passes
    behind them, ``prior`` (K,) the weights pi of the model and ``tau`` > 0 a number or
    an array that broadcasts against ``n_passes``.
    """
    tau = np.asarray(tau, dtype=float)
    if (tau <= 0.0).any():
        raise ValueError("tau must be positive")
    size = np.asarray(n_passes, dtype=float)
    return (np.asarray(counts, dtype=float) + tau[..., None] * prior) / (size + tau)[..., None]


@dataclass(frozen=True)
class IteratedWeights:
    """Result of ``iterated_weights`` for J values of tau.

    ``weights`` (J, K). ``rounds`` (J,): updates that were made. ``converged`` (J,): the
    largest change of a weight in the last update was below the tolerance.
    ``last_change`` (J,): that largest change.
    """

    weights: np.ndarray
    rounds: np.ndarray
    converged: np.ndarray
    last_change: np.ndarray


def iterated_weights(
    log_density: np.ndarray,
    prior: np.ndarray,
    taus: Sequence[float] | np.ndarray,
    tolerance: float = DEFAULT_ITERATION_TOLERANCE,
    max_rounds: int = DEFAULT_MAX_ROUNDS,
) -> IteratedWeights:
    """Team weights by repeated updates (supplement of SPEC section 7.4).

    From ``pi^T = pi``: ``r_ik ∝ pi^T_k p_k(x_i)``, then
    ``pi^T = (sum_i r_ik + tau pi) / (n^T + tau)``, until the largest change of a weight
    is below ``tolerance`` or ``max_rounds`` updates were made. The first update gives
    the one-step weights of ``shrunk_weights``. Each tau has its own run and stops on
    its own.

    ``log_density`` (n, K) is ``log p_k(x_i)`` of the adaptation passes without a
    mixture weight (``model.component_log_prob``).
    """
    log_density = np.asarray(log_density, dtype=float)
    prior = np.asarray(prior, dtype=float)
    tau = np.asarray(taus, dtype=float)
    n, k = log_density.shape
    if prior.shape != (k,) or tau.ndim != 1:
        raise ValueError("expected a prior (K,) and a vector of tau")
    if (tau <= 0.0).any() or max_rounds < 1:
        raise ValueError("tau must be positive and max_rounds at least 1")
    top = log_density.max(axis=1, keepdims=True) if n else np.empty((0, 1))
    if not np.isfinite(top).all():
        raise ValueError("a pass has no finite component density")
    # Each row is divided by its largest density: the responsibilities do not change.
    density = np.exp(log_density - top)
    weights = np.tile(prior, (tau.size, 1))
    rounds = np.zeros(tau.size, dtype=np.int64)
    change = np.full(tau.size, np.inf)
    active = np.ones(tau.size, dtype=bool)
    for _ in range(max_rounds):
        if not active.any():
            break
        current = weights[active]
        # sum_i r_ik = pi_k sum_i p_k(x_i) / sum_j pi_j p_j(x_i).
        counts = current * (density.T @ (1.0 / (density @ current.T))).T
        new = shrunk_weights(counts, n, prior, tau[active])
        change[active] = np.abs(new - current).max(axis=1)
        weights[active] = new
        rounds[active] += 1
        active[active] = change[active] >= tolerance
    return IteratedWeights(weights, rounds, ~active, change)


def choose_tau(losses: dict[float, float], grid: Sequence[float]) -> float:
    """The tau of ``grid`` with the lowest log-loss; equal log-losses go to the larger tau."""
    if len(grid) == 0:
        raise ValueError("the grid must hold one value or more")
    return float(min(grid, key=lambda tau: (losses[float(tau)], -float(tau))))


# ----- team transition matrix ----------------------------------------------------------


def team_transition_counts(
    start_zones: np.ndarray, end_zones: np.ndarray, groups: np.ndarray, n_groups: int
) -> np.ndarray:
    """``C^T``: passes of each team from each start zone to each end zone.

    Shape (n_groups, 192, 192), row = start zone, column = end zone.
    """
    start, end = np.asarray(start_zones), np.asarray(end_zones)
    index = _groups(groups, start.shape[0], n_groups)
    for name, zones in (("start_zones", start), ("end_zones", end)):
        if zones.shape != index.shape or not np.issubdtype(zones.dtype, np.integer):
            raise ValueError(f"{name} must be integers with one entry per pass")
        if zones.size and (zones.min() < 0 or zones.max() >= N_ZONES):
            raise ValueError(f"{name} must be between 0 and {N_ZONES - 1}")
    cell = (index.astype(np.int64) * N_ZONES + start) * N_ZONES + end
    counts = np.bincount(cell, minlength=n_groups * N_ZONES * N_ZONES)
    return counts.reshape(n_groups, N_ZONES, N_ZONES)


def shrunk_transition_rows(
    count_rows: np.ndarray, global_rows: np.ndarray, tau: float
) -> np.ndarray:
    """``(C_zz' + tau P(z' | z)) / (C_z + tau)`` for rows of counts, on the last axis.

    ``count_rows`` (..., 192) are rows of ``C^T`` and ``global_rows`` the same rows of
    the global matrix P. ``C_z`` is the sum of the count row: it takes the place of
    ``n^T``, because the forecast is conditional on the start zone.
    """
    if not tau > 0.0:
        raise ValueError("tau must be positive")
    counts = np.asarray(count_rows, dtype=float)
    total = counts.sum(axis=-1, keepdims=True)
    return (counts + tau * np.asarray(global_rows, dtype=float)) / (total + tau)


def shrunk_team_matrix(counts: np.ndarray, global_matrix: np.ndarray, tau: float) -> np.ndarray:
    """The (192, 192) team matrix ``P^T`` of one team, each row shrunk on its own."""
    shape = (N_ZONES, N_ZONES)
    if np.shape(counts) != shape or np.shape(global_matrix) != shape:
        raise ValueError(f"counts and the global matrix must have the shape {shape}")
    return shrunk_transition_rows(counts, global_matrix, tau)


# ----- forecast and score --------------------------------------------------------------


def mixture_zone_forecasts(masses: np.ndarray, weights: np.ndarray) -> np.ndarray:
    """P(zone | s) under weight settings, from the zone masses of the components.

    ``masses`` (n, K, 192) of ``zones.component_zone_masses``. ``weights`` (n, K): one
    setting per start, result (n, 192); or (n, J, K): J settings per start, result
    (n, J, 192).

        P(zone | s; w) = sum_k w_k M_k(s, zone) / sum_zone sum_k w_k M_k(s, zone).

    A start whose mass is 0 or not finite under a setting raises ``ValueError``, as in
    ``zones.zone_probabilities``: the forecast would be 0 / 0.
    """
    masses = np.asarray(masses, dtype=float)
    weights = np.asarray(weights, dtype=float)
    single = weights.ndim == 2
    w = weights[:, None, :] if single else weights
    if masses.ndim != 3 or w.ndim != 3 or w.shape[::2] != masses.shape[:2]:
        raise ValueError(f"masses {masses.shape} and weights {weights.shape} do not fit")
    raw = w @ masses
    total = raw.sum(axis=2, keepdims=True)
    bad = ~(np.isfinite(total) & (total > 0.0))
    if bad.any():
        raise ValueError(
            f"the feasible mass of {int(bad.any(axis=(1, 2)).sum())} start points is 0 or not "
            "finite under a weight setting, so P(zone | s) is not defined"
        )
    raw /= total
    return raw[:, 0, :] if single else raw


def floored_log_loss(
    forecasts: np.ndarray, end_zones: np.ndarray, floor: float = PROBABILITY_FLOOR
) -> tuple[np.ndarray, np.ndarray]:
    """Zone log-loss of each pass after the zero rule of SPEC section 7.1.

    ``forecasts`` (n, 192) or (n, J, 192), ``end_zones`` (n,). Each row is floored and
    normalized again, ``p_z <- max(p_z, floor)``, ``p <- p / sum_z p_z``; the value is
    ``-log p(realized zone)``. Returns the values, (n,) or (n, J), and with the same
    shape True where the realized zone sat below the floor before the rule.
    """
    p = np.asarray(forecasts, dtype=float)
    zones = np.asarray(end_zones)
    if zones.shape != (p.shape[0],) or not np.issubdtype(zones.dtype, np.integer):
        raise ValueError(f"expected one integer end zone per pass, got {zones.shape}")
    if zones.size and (zones.min() < 0 or zones.max() >= p.shape[-1]):
        raise ValueError(f"end zones must be between 0 and {p.shape[-1] - 1}")
    if not np.isfinite(p).all() or (p < 0.0).any():
        raise ValueError("a forecast must be finite and non-negative")
    index = zones.reshape(-1, *([1] * (p.ndim - 1)))
    realized = np.take_along_axis(p, index, axis=-1)[..., 0]
    floored = np.maximum(p, floor)
    kept = np.take_along_axis(floored, index, axis=-1)[..., 0]
    return -np.log(kept / floored.sum(axis=-1)), realized < floor


def check_weights(weights: np.ndarray, n_components: int) -> np.ndarray:
    """``weights`` (..., K) as floats: finite, not negative, each vector sums to 1."""
    w = np.asarray(weights, dtype=float)
    if w.shape[-1] != n_components:
        raise ValueError(f"expected weights (..., {n_components}), got {w.shape}")
    if not np.isfinite(w).all() or (w < 0.0).any():
        raise ValueError("weights must be finite and non-negative")
    if (np.abs(w.sum(axis=-1) - 1.0) > WEIGHT_SUM_TOLERANCE).any():
        raise ValueError(f"each weight vector must sum to 1 within {WEIGHT_SUM_TOLERANCE:g}")
    return w


@dataclass(frozen=True)
class ZoneLosses:
    """Per-pass zone log-loss of J weight settings.

    ``log_loss`` (N, J) after the zero rule; ``below_floor`` (N, J) is True where the
    realized zone had a probability below the floor before the rule.
    """

    log_loss: np.ndarray
    below_floor: np.ndarray


def zone_log_loss(
    model: Any,
    s: np.ndarray,
    end_zones: np.ndarray,
    weights: np.ndarray,
    groups: np.ndarray,
    *,
    floor: float = PROBABILITY_FLOOR,
    n_panel: int = DEFAULT_ZONE_PANEL_NODES,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    n_jobs: int = 1,
    progress: Callable[[int, int], None] | None = None,
) -> ZoneLosses:
    """Zone log-loss of each pass under J weight settings (SPEC section 7.4).

    ``s`` (N, 2) starts, ``end_zones`` (N,) realized end zones, ``groups`` (N,) the team
    index of each pass and ``weights`` (J, G, K): setting j forecasts pass i with the
    weights ``weights[j, groups[i]]``. The zone masses of the components are computed
    one time per start and mixed with every setting, then the zero rule and the
    log-loss of SPEC section 7.1.

    ``chunk_rows`` and ``n_jobs`` set the memory and the threads, not the values.
    ``progress(done, total)`` is called between blocks of starts.
    """
    s = check_starts(s)
    n = s.shape[0]
    weights = np.asarray(weights, dtype=float)
    if weights.ndim != 3:
        raise ValueError(f"expected weights (J, G, K), got {weights.shape}")
    weights = check_weights(weights, model.K)
    groups = _groups(groups, n, weights.shape[1])
    end_zones = np.asarray(end_zones)
    if end_zones.shape != (n,):
        raise ValueError(f"expected one end zone per start, got {end_zones.shape}")

    def run(a: int, b: int) -> tuple[np.ndarray, np.ndarray]:
        masses = component_zone_masses(model, s[a:b], n_panel, chunk_rows=b - a)
        rows = np.ascontiguousarray(weights[:, groups[a:b], :].transpose(1, 0, 2))
        return floored_log_loss(mixture_zone_forecasts(masses, rows), end_zones[a:b], floor)

    losses, below = [], []
    block = BLOCK_CHUNKS * chunk_rows
    for start in range(0, n, block):
        stop = min(start + block, n)
        parts = map_chunks(
            lambda a, b, start=start: run(start + a, start + b), stop - start, chunk_rows, n_jobs
        )
        losses += [part[0] for part in parts]
        below += [part[1] for part in parts]
        if progress is not None:
            progress(stop, n)
    shape = (0, weights.shape[0])
    return ZoneLosses(
        np.concatenate(losses) if losses else np.empty(shape),
        np.concatenate(below) if below else np.empty(shape, dtype=bool),
    )
