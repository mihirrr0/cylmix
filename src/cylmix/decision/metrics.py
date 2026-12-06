"""Metrics of a zone forecast (SPEC sections 7.1 and 7.2, rules of amendment 6).

A forecast is a table ``p`` (N, 192): row n is the probability of each end zone of pass
n. ``zones`` (N,) holds the realized end zone of each pass. The same rules hold for every
model and every baseline:

- zero rule: ``p_z <- max(p_z, 1e-12)``, then ``p <- p / sum_z p_z`` (``floor_probabilities``);
  every other function here expects the floored table;
- zone log-loss of a pass: ``-log p(realized zone)``;
- Brier value of a pass: ``sum_z (p_z - y_z)^2`` with the one-hot ``y`` (0 to 2);
- top-k credit of a pass: ``min(1, max(0, (k - g) / t))``, ``g`` zones above the realized
  zone and ``t`` zones equal to it (the realized zone counts);
- ECE: all N * 192 pairs (probability, 0/1 outcome) in row-major order, stable sort by
  probability, 15 consecutive groups as ``numpy.array_split`` makes them,
  ``sum_b (n_b / (192 N)) |mean probability - mean outcome|``;
- top-label ECE: the largest probability of each pass (lowest zone index on a tie)
  against "the realized zone is that zone", the same bins;
- predicted endpoint value of a pass: ``sum_z p_z xT(z)``, compared with
  ``xT(realized zone)`` (SPEC 7.2; the words of SPEC 7.5). The functions and the keys of
  the files keep the names ``xt_forecast`` and ``xt_squared_error``.

Limit of the endpoint value (SPEC 7.5). The realized value of a pass is xT of its end zone
also when the pass failed: a failed pass is valued at the zone where it ended (where the
ball was intercepted or left the pitch). The xT surface itself gives a failed move the
value 0 (``cylmix.decision.xt``). So the predicted endpoint value forecasts where the ball
goes, valued by the surface; it is not the threat that the pass creates.
"""

from typing import Any

import numpy as np

from cylmix.pitch import N_ZONES

PROBABILITY_FLOOR = 1.0e-12
ECE_BINS = 15
TOP_K = (1, 5)
# Per-pass values that get a paired bootstrap interval (SPEC 7.1, "Intervals").
VALUE_COLUMNS: tuple[str, ...] = ("log_loss", "brier", "top1", "top5", "xt_squared_error")
BIN_COLUMNS: tuple[str, ...] = ("bin", "n", "low", "high", "mean_probability", "mean_outcome")


def _forecast(p: np.ndarray) -> np.ndarray:
    table = np.asarray(p, dtype=float)
    if table.ndim != 2:
        raise ValueError(f"a forecast is a table (N, zones), got shape {table.shape}")
    return table


def _realized(p: np.ndarray, zones: np.ndarray) -> np.ndarray:
    index = np.asarray(zones)
    if index.shape != (p.shape[0],):
        raise ValueError(f"zones has shape {index.shape}, expected ({p.shape[0]},)")
    if not np.issubdtype(index.dtype, np.integer):
        raise ValueError("zones must be integers")
    if index.size and (index.min() < 0 or index.max() >= p.shape[1]):
        raise ValueError(f"zones must be between 0 and {p.shape[1] - 1}")
    return index


def floor_probabilities(p: np.ndarray, floor: float = PROBABILITY_FLOOR) -> np.ndarray:
    """Zero rule: ``max(p, floor)`` in each cell, then each row divided by its sum."""
    table = _forecast(p)
    if not np.isfinite(table).all() or (table < 0.0).any():
        raise ValueError("a forecast must be finite and non-negative")
    floored = np.maximum(table, floor)
    return floored / floored.sum(axis=1, keepdims=True)


def n_below_floor(p: np.ndarray, zones: np.ndarray, floor: float = PROBABILITY_FLOOR) -> int:
    """Number of passes whose realized zone has a probability below the floor in ``p``.

    ``p`` is the table before the zero rule.
    """
    table = _forecast(p)
    index = _realized(table, zones)
    return int((table[np.arange(table.shape[0]), index] < floor).sum())


def realized_probability(p: np.ndarray, zones: np.ndarray) -> np.ndarray:
    """Probability of the realized zone of each pass, shape (N,)."""
    table = _forecast(p)
    return table[np.arange(table.shape[0]), _realized(table, zones)]


def log_loss_values(p: np.ndarray, zones: np.ndarray) -> np.ndarray:
    """``-log p(realized zone)`` of each pass."""
    return -np.log(realized_probability(p, zones))


def brier_values(p: np.ndarray, zones: np.ndarray) -> np.ndarray:
    """``sum_z (p_z - y_z)^2`` of each pass, with the one-hot realized zone ``y``."""
    table = _forecast(p)
    index = _realized(table, zones)
    error = table.copy()
    error[np.arange(table.shape[0]), index] -= 1.0
    return np.square(error).sum(axis=1)


def top_k_credit(p: np.ndarray, zones: np.ndarray, k: int) -> np.ndarray:
    """Expected hit of each pass when the k most likely zones are named.

    ``min(1, max(0, (k - g) / t))`` with ``g`` zones above the realized zone and ``t``
    zones equal to it: tied zones are in a random order. Uniform rows give ``k / zones``.
    """
    if k < 1:
        raise ValueError(f"k must be at least 1, got {k}")
    table = _forecast(p)
    own = realized_probability(table, zones)[:, None]
    above = (table > own).sum(axis=1)
    equal = (table == own).sum(axis=1)
    return np.clip((k - above) / equal, 0.0, 1.0)


def reliability_bins(
    probability: np.ndarray, outcome: np.ndarray, n_bins: int = ECE_BINS
) -> dict[str, np.ndarray]:
    """Equal-mass bins of (probability, outcome) pairs, in the order given.

    Stable sort by probability, then ``n_bins`` consecutive groups with the sizes of
    ``numpy.array_split``. Returns per bin: ``n``, the smallest and largest probability
    (``low``, ``high``), ``mean_probability`` and ``mean_outcome``. An empty bin (fewer
    pairs than bins) has ``n = 0`` and NaN in the other columns.
    """
    probability = np.asarray(probability, dtype=float).ravel()
    outcome = np.asarray(outcome, dtype=float).ravel()
    if probability.shape != outcome.shape:
        raise ValueError("probability and outcome need the same number of entries")
    if n_bins < 1:
        raise ValueError(f"n_bins must be at least 1, got {n_bins}")
    order = np.argsort(probability, kind="stable")
    total = probability.size
    sizes = np.full(n_bins, total // n_bins)
    sizes[: total % n_bins] += 1
    stops = np.cumsum(sizes)
    columns = {name: np.full(n_bins, np.nan) for name in BIN_COLUMNS[2:]}
    for b, (start, stop) in enumerate(zip(stops - sizes, stops, strict=True)):
        if stop == start:
            continue
        rows = order[start:stop]
        columns["low"][b] = probability[rows[0]]
        columns["high"][b] = probability[rows[-1]]
        columns["mean_probability"][b] = probability[rows].mean()
        columns["mean_outcome"][b] = outcome[rows].mean()
    return {"bin": np.arange(n_bins), "n": sizes, **columns}


def fixed_bins(
    probability: np.ndarray, outcome: np.ndarray, edges: np.ndarray
) -> dict[str, np.ndarray]:
    """Bins with fixed edges, for a reliability diagram on a logarithmic axis.

    Bin b holds the pairs with ``edges[b] <= probability < edges[b + 1]`` (the last bin
    also takes ``edges[-1]``); pairs outside the edges are left out. Same columns as
    ``reliability_bins``, with ``low`` and ``high`` the edges of the bin.
    """
    probability = np.asarray(probability, dtype=float).ravel()
    outcome = np.asarray(outcome, dtype=float).ravel()
    edges = np.asarray(edges, dtype=float)
    n_bins = edges.size - 1
    inside = (probability >= edges[0]) & (probability <= edges[-1])
    index = np.minimum(np.searchsorted(edges, probability[inside], side="right") - 1, n_bins - 1)
    counts = np.bincount(index, minlength=n_bins)
    with np.errstate(invalid="ignore"):
        mean_probability = np.bincount(index, probability[inside], n_bins) / counts
        mean_outcome = np.bincount(index, outcome[inside], n_bins) / counts
    return {
        "bin": np.arange(n_bins),
        "n": counts,
        "low": edges[:-1],
        "high": edges[1:],
        "mean_probability": mean_probability,
        "mean_outcome": mean_outcome,
    }


def bins_ece(bins: dict[str, np.ndarray]) -> float:
    """``sum_b (n_b / n) |mean probability - mean outcome|`` of a bin table."""
    filled = bins["n"] > 0
    gap = np.abs(bins["mean_probability"][filled] - bins["mean_outcome"][filled])
    return float((bins["n"][filled] / bins["n"].sum() * gap).sum())


def pair_outcomes(p: np.ndarray, zones: np.ndarray) -> np.ndarray:
    """The 0/1 outcome of every (pass, zone) pair in row-major order, shape (N * zones,)."""
    table = _forecast(p)
    index = _realized(table, zones)
    outcome = np.zeros(table.shape, dtype=float)
    outcome[np.arange(table.shape[0]), index] = 1.0
    return outcome.ravel()


def pair_bins(p: np.ndarray, zones: np.ndarray, n_bins: int = ECE_BINS) -> dict[str, np.ndarray]:
    """The bins of the ECE over all (pass, zone) pairs."""
    table = _forecast(p)
    return reliability_bins(table.ravel(), pair_outcomes(table, zones), n_bins)


def ece_pairs(p: np.ndarray, zones: np.ndarray, n_bins: int = ECE_BINS) -> float:
    """ECE over all N * zones pairs, equal-mass bins (SPEC 7.1)."""
    return bins_ece(pair_bins(p, zones, n_bins))


def top_label_pairs(p: np.ndarray, zones: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Per pass: the largest probability, and 1 if the realized zone is that zone.

    ``numpy.argmax`` takes the first of tied zones, which is the lowest zone index.
    """
    table = _forecast(p)
    index = _realized(table, zones)
    top = table.argmax(axis=1)
    return table[np.arange(table.shape[0]), top], (top == index).astype(float)


def top_label_bins(
    p: np.ndarray, zones: np.ndarray, n_bins: int = ECE_BINS
) -> dict[str, np.ndarray]:
    """The bins of the top-label ECE."""
    return reliability_bins(*top_label_pairs(p, zones), n_bins)


def top_label_ece(p: np.ndarray, zones: np.ndarray, n_bins: int = ECE_BINS) -> float:
    """ECE of the most likely zone of each pass, equal-mass bins (SPEC 7.1, supplement)."""
    return bins_ece(top_label_bins(p, zones, n_bins))


def _surface(p: np.ndarray, xt: np.ndarray) -> np.ndarray:
    surface = np.asarray(xt, dtype=float)
    if surface.shape != (p.shape[1],):
        raise ValueError(f"the xT surface has shape {surface.shape}, expected ({p.shape[1]},)")
    return surface


def xt_forecast(p: np.ndarray, xt: np.ndarray) -> np.ndarray:
    """Predicted endpoint value ``E[xT(end) | s] = sum_z p_z xT(z)`` of each pass (SPEC 7.2)."""
    table = _forecast(p)
    return table @ _surface(table, xt)


def xt_realized(zones: np.ndarray, xt: np.ndarray) -> np.ndarray:
    """``xT(realized end zone)`` of each pass: the realized endpoint value.

    Limit (SPEC 7.5): a failed pass gets the xT of the zone where it ended, while the xT
    surface gives a failed move the value 0 (``cylmix.decision.xt``). The value is kept as
    it is; the tables of the predicted endpoint value report completed and failed passes
    apart.
    """
    return np.asarray(xt, dtype=float)[np.asarray(zones)]


def xt_squared_error(p: np.ndarray, zones: np.ndarray, xt: np.ndarray) -> np.ndarray:
    """Squared error of the predicted endpoint value of each pass,
    ``(E[xT(end) | s] - xT(realized end zone))^2``."""
    table = _forecast(p)
    index = _realized(table, zones)
    return np.square(xt_forecast(table, xt) - xt_realized(index, xt))


def pass_values(p: np.ndarray, zones: np.ndarray, xt: np.ndarray) -> dict[str, np.ndarray]:
    """All per-pass values of a floored forecast: the columns of ``VALUE_COLUMNS`` and
    ``xt_forecast`` (the predicted endpoint value)."""
    values = {
        "log_loss": log_loss_values(p, zones),
        "brier": brier_values(p, zones),
        **{f"top{k}": top_k_credit(p, zones, k) for k in TOP_K},
        "xt_forecast": xt_forecast(p, xt),
        "xt_squared_error": xt_squared_error(p, zones, xt),
    }
    return values


def summarize(
    p: np.ndarray,
    zones: np.ndarray,
    xt: np.ndarray,
    floor: float = PROBABILITY_FLOOR,
    n_bins: int = ECE_BINS,
) -> tuple[dict[str, Any], dict[str, np.ndarray]]:
    """Metric levels and per-pass values of one forecast.

    ``p`` is the forecast before the zero rule; the rule is applied here. Returns the
    summary (means over the passes, the two ECE values, the RMSE of the predicted endpoint
    value, the number of realized zones below the floor) and the per-pass values of
    ``pass_values``.
    """
    table = _forecast(p)
    if table.shape[1] != N_ZONES:
        raise ValueError(f"a zone forecast has {N_ZONES} columns, got {table.shape[1]}")
    below = n_below_floor(table, zones, floor)
    floored = floor_probabilities(table, floor)
    values = pass_values(floored, zones, xt)
    summary = {
        "n": int(table.shape[0]),
        "log_loss": float(values["log_loss"].mean()),
        "brier": float(values["brier"].mean()),
        "ece": ece_pairs(floored, zones, n_bins),
        "top_label_ece": top_label_ece(floored, zones, n_bins),
        **{f"top{k}": float(values[f"top{k}"].mean()) for k in TOP_K},
        "xt_rmse": float(np.sqrt(values["xt_squared_error"].mean())),
        "xt_mean_forecast": float(values["xt_forecast"].mean()),
        "xt_mean_realized": float(xt_realized(zones, xt).mean()),
        "n_below_floor": below,
        "floor": float(floor),
        "ece_bins": int(n_bins),
    }
    return summary, values
