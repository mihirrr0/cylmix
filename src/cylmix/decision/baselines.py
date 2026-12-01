"""Baselines of the zone forecast "where will the ball go?" (SPEC section 7.1).

Three forecasts of the end zone of a pass that use no model of the pass:

    uniform      p(z') = 1 / 192
    marginal     p(z') = share of the end zone z' in the training passes
    transition   P(z' | z) = (N_zz' + α) / (N_z + 192 α)

with N_zz' = training passes from the start zone z to the end zone z', N_z = Σ_z' N_zz',
and α chosen on validation as the value with the lowest zone log-loss. The transition
matrix is the tool a practitioner would build.

A zone is an index of ``cylmix.pitch.zone_index`` (0 to 191): the start zone is the zone
of ``(s_x, s_y)`` and the end zone the zone of ``(e_x, e_y)`` of the pass table.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from cylmix.pitch import N_ZONES

# Zero rule of SPEC section 7.1: a zone probability is at least this value before a metric.
PROBABILITY_FLOOR = 1.0e-12
DEFAULT_ALPHAS: tuple[float, ...] = (0.01, 0.1, 1.0)


def _zones(zones: np.ndarray, name: str) -> np.ndarray:
    """``zones`` as an int64 vector, after a check that each entry is a zone index."""
    zones = np.asarray(zones)
    if zones.ndim != 1 or not np.issubdtype(zones.dtype, np.integer):
        raise ValueError(f"{name} must be a vector of integers, got {zones.dtype} {zones.shape}")
    if ((zones < 0) | (zones >= N_ZONES)).any():
        raise ValueError(f"{name} must be between 0 and {N_ZONES - 1}")
    return zones.astype(np.int64)


def floor_rows(probabilities: np.ndarray) -> np.ndarray:
    """Zero rule: ``p_z ← max(p_z, 1e-12)``, then ``p ← p / Σ_z p_z`` on the last axis."""
    floored = np.maximum(np.asarray(probabilities, dtype=float), PROBABILITY_FLOOR)
    return floored / floored.sum(axis=-1, keepdims=True)


def uniform_forecast(n: int) -> np.ndarray:
    """(n, 192) forecast with 1 / 192 for each zone."""
    return np.full((int(n), N_ZONES), 1.0 / N_ZONES)


@dataclass(frozen=True)
class MarginalForecast:
    """The same forecast for each pass: the share of each end zone in the training passes.

    ``counts`` (192,): training passes that end in each zone.
    """

    counts: np.ndarray

    def __post_init__(self) -> None:
        if self.counts.shape != (N_ZONES,) or not np.issubdtype(self.counts.dtype, np.integer):
            raise ValueError(f"counts must be integers with the shape ({N_ZONES},)")
        if (self.counts < 0).any() or self.counts.sum() == 0:
            raise ValueError("counts must not be negative and must hold one pass or more")

    @classmethod
    def fit(cls, end_zones: np.ndarray) -> "MarginalForecast":
        """Count the end zones (N,) of the training passes."""
        return cls(np.bincount(_zones(end_zones, "end_zones"), minlength=N_ZONES))

    @property
    def probabilities(self) -> np.ndarray:
        """(192,) share of each end zone; sums to 1. A zone with no pass has 0."""
        return self.counts / self.counts.sum()

    def predict(self, n: int) -> np.ndarray:
        """(n, 192) forecast: ``probabilities`` in each row."""
        return np.tile(self.probabilities, (int(n), 1))

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "marginal", "counts": self.counts.tolist()}

    @classmethod
    def from_dict(cls, record: Mapping[str, Any]) -> "MarginalForecast":
        if record.get("kind") != "marginal":
            raise ValueError("not the record of a marginal forecast")
        return cls(np.asarray(record["counts"], dtype=np.int64))

    def to_json(self) -> str:
        return json.dumps(self.to_dict()) + "\n"

    @classmethod
    def from_json(cls, text: str) -> "MarginalForecast":
        return cls.from_dict(json.loads(text))


@dataclass(frozen=True)
class TransitionMatrix:
    """Empirical transition matrix between zones with add-α smoothing.

    ``counts`` (192, 192): N_zz', row = start zone, column = end zone. ``alpha`` > 0.
    """

    counts: np.ndarray
    alpha: float

    def __post_init__(self) -> None:
        shape = (N_ZONES, N_ZONES)
        if self.counts.shape != shape or not np.issubdtype(self.counts.dtype, np.integer):
            raise ValueError(f"counts must be integers with the shape {shape}")
        if (self.counts < 0).any():
            raise ValueError("counts must not be negative")
        # α = 0 would leave a start zone without training passes with no forecast.
        if not (np.isfinite(self.alpha) and self.alpha > 0.0):
            raise ValueError("alpha must be positive")

    @classmethod
    def fit(
        cls, start_zones: np.ndarray, end_zones: np.ndarray, alpha: float
    ) -> "TransitionMatrix":
        """Count the pairs (start zone, end zone) of the training passes, both (N,)."""
        return cls(transition_counts(start_zones, end_zones), float(alpha))

    def with_alpha(self, alpha: float) -> "TransitionMatrix":
        """The same counts with another α."""
        return TransitionMatrix(self.counts, float(alpha))

    @property
    def matrix(self) -> np.ndarray:
        """(192, 192) with ``P(z' | z) = (N_zz' + α) / (N_z + 192 α)``; rows sum to 1.

        The row of a start zone with no training pass is uniform.
        """
        row_total = self.counts.sum(axis=1, keepdims=True)
        return (self.counts + self.alpha) / (row_total + N_ZONES * self.alpha)

    def predict(self, start_zones: np.ndarray) -> np.ndarray:
        """(N, 192) forecast: the matrix row of each start zone (N,)."""
        return self.matrix[_zones(start_zones, "start_zones")]

    def to_dict(self) -> dict[str, Any]:
        return {"kind": "transition", "alpha": float(self.alpha), "counts": self.counts.tolist()}

    @classmethod
    def from_dict(cls, record: Mapping[str, Any]) -> "TransitionMatrix":
        if record.get("kind") != "transition":
            raise ValueError("not the record of a transition matrix")
        return cls(np.asarray(record["counts"], dtype=np.int64), float(record["alpha"]))

    def to_json(self) -> str:
        return json.dumps(self.to_dict()) + "\n"

    @classmethod
    def from_json(cls, text: str) -> "TransitionMatrix":
        return cls.from_dict(json.loads(text))


def transition_counts(start_zones: np.ndarray, end_zones: np.ndarray) -> np.ndarray:
    """(192, 192) number of passes from each start zone (row) to each end zone (column)."""
    start = _zones(start_zones, "start_zones")
    end = _zones(end_zones, "end_zones")
    if start.shape != end.shape:
        raise ValueError("start_zones and end_zones must have the same length")
    pairs = np.bincount(N_ZONES * start + end, minlength=N_ZONES**2)
    return pairs.reshape(N_ZONES, N_ZONES)


def table_log_loss(
    table: np.ndarray, end_zones: np.ndarray, start_zones: np.ndarray | None = None
) -> tuple[float, int]:
    """Zone log-loss of a forecast that is a fixed table, and the number of floored passes.

    ``table`` is one row (192,) that is the forecast of each pass, or a matrix (192, 192)
    whose row ``start_zones[i]`` is the forecast of pass i. The log-loss is the mean of
    ``−log p(realized end zone)`` after the zero rule. The zero rule works on one row at
    a time, so it is applied to the table and not to the N forecast rows. The second
    value is the number of passes whose realized zone sat below the floor.
    """
    table = np.asarray(table, dtype=float)
    end = _zones(end_zones, "end_zones")
    if end.size == 0:
        raise ValueError("the log-loss needs one pass or more")
    if table.ndim == 1:
        index: tuple[np.ndarray, ...] = (end,)
    else:
        if start_zones is None:
            raise ValueError("a matrix forecast needs the start zones")
        start = _zones(start_zones, "start_zones")
        if start.shape != end.shape:
            raise ValueError("start_zones and end_zones must have the same length")
        index = (start, end)
    n_floored = int((table[index] < PROBABILITY_FLOOR).sum())
    return float(-np.log(floor_rows(table)[index]).mean()), n_floored


def choose_alpha(
    train_start: np.ndarray,
    train_end: np.ndarray,
    val_start: np.ndarray,
    val_end: np.ndarray,
    alphas: Sequence[float] = DEFAULT_ALPHAS,
) -> tuple[float, dict[float, float]]:
    """The α with the lowest validation log-loss, and the log-loss of each α.

    The matrix is built from the training zones and scored on the validation zones with
    the zero rule. Equal log-losses go to the α that comes first in ``alphas``.
    """
    if len(alphas) == 0:
        raise ValueError("alphas must hold one value or more")
    counts = transition_counts(train_start, train_end)
    losses = {
        float(alpha): table_log_loss(
            TransitionMatrix(counts, float(alpha)).matrix, val_end, val_start
        )[0]
        for alpha in alphas
    }
    return min(losses, key=losses.__getitem__), losses


@dataclass(frozen=True)
class Baselines:
    """The fitted baselines of one training set and how α was chosen.

    ``marginal`` and ``transition`` (with the chosen α) are the forecasts.
    ``validation_log_loss``: zone log-loss on the validation passes of ``uniform``,
    ``marginal`` and, under ``transition``, of the matrix for each α (key = α).
    ``n_floored``: validation passes whose realized zone sat below the floor of the zero
    rule, with the same keys. ``n_train`` and ``n_val``: number of passes.
    """

    marginal: MarginalForecast
    transition: TransitionMatrix
    validation_log_loss: dict[str, Any]
    n_floored: dict[str, Any]
    n_train: int
    n_val: int

    @property
    def alpha(self) -> float:
        """The chosen α."""
        return self.transition.alpha

    def to_json(self, provenance: Mapping[str, Any] | None = None) -> str:
        """The baselines as JSON text. ``provenance`` is stored under its own key."""
        record: dict[str, Any] = {
            "kind": "zone_baselines",
            "n_zones": N_ZONES,
            "probability_floor": PROBABILITY_FLOOR,
            "n_train": int(self.n_train),
            "n_val": int(self.n_val),
            "alpha": float(self.alpha),
            "validation_log_loss": self.validation_log_loss,
            "n_floored": self.n_floored,
            "marginal": {
                **self.marginal.to_dict(),
                "probabilities": self.marginal.probabilities.tolist(),
            },
            "transition": self.transition.to_dict(),
        }
        if provenance is not None:
            record["provenance"] = dict(provenance)
        return json.dumps(record, allow_nan=False) + "\n"

    @classmethod
    def from_json(cls, text: str) -> "Baselines":
        """Read the text of ``to_json``. The forecasts are rebuilt from the counts."""
        record = json.loads(text)
        if record.get("kind") != "zone_baselines" or record.get("n_zones") != N_ZONES:
            raise ValueError("not the JSON text of the zone baselines")
        return cls(
            marginal=MarginalForecast.from_dict(record["marginal"]),
            transition=TransitionMatrix.from_dict(record["transition"]),
            validation_log_loss=record["validation_log_loss"],
            n_floored=record["n_floored"],
            n_train=int(record["n_train"]),
            n_val=int(record["n_val"]),
        )


def alpha_key(alpha: float) -> str:
    """Key of an α in the records of ``Baselines`` (JSON keys are text)."""
    return repr(float(alpha))


def fit_baselines(
    train_start: np.ndarray,
    train_end: np.ndarray,
    val_start: np.ndarray,
    val_end: np.ndarray,
    alphas: Sequence[float] = DEFAULT_ALPHAS,
) -> Baselines:
    """Fit the marginal and the matrix on the training zones, choose α on validation."""
    alpha, by_alpha = choose_alpha(train_start, train_end, val_start, val_end, alphas)
    marginal = MarginalForecast.fit(train_end)
    transition = TransitionMatrix.fit(train_start, train_end, alpha)
    uniform_loss, uniform_floored = table_log_loss(np.full(N_ZONES, 1.0 / N_ZONES), val_end)
    marginal_loss, marginal_floored = table_log_loss(marginal.probabilities, val_end)
    floored_by_alpha = {
        alpha_key(a): table_log_loss(transition.with_alpha(a).matrix, val_end, val_start)[1]
        for a in by_alpha
    }
    return Baselines(
        marginal=marginal,
        transition=transition,
        validation_log_loss={
            "uniform": uniform_loss,
            "marginal": marginal_loss,
            "transition": {alpha_key(a): loss for a, loss in by_alpha.items()},
        },
        n_floored={
            "uniform": uniform_floored,
            "marginal": marginal_floored,
            "transition": floored_by_alpha,
        },
        n_train=int(np.asarray(train_end).shape[0]),
        n_val=int(np.asarray(val_end).shape[0]),
    )


def load_baselines(path: str | Path) -> Baselines:
    """Read the baselines from a file written with ``Baselines.to_json``."""
    return Baselines.from_json(Path(path).read_text())
