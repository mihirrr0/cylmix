"""The two reference classifiers of the completion forecast (SPEC sections 7.3 and 7.5).

Raw inputs of a pass, from the model columns of the pass table:

- full input: ``s_x, s_y, ell, cos_theta, sin_theta`` (5);
- start + direction input (key ``prepass``): ``s_x, s_y, cos_theta, sin_theta`` (4, no
  length);
- start-only input (key ``start``, SPEC 7.5): ``s_x, s_y`` (2, no direction, no length).

``logistic``: logistic regression on the raw inputs and all pairwise products of two
different raw inputs (5 + 10 = 15 columns, 4 + 6 = 10, or 2 + 1 = 3:
``s_x, s_y, s_x*s_y``), each column standardized with its mean and standard deviation
over the training passes. L2 penalty; the ``C`` of the grid with the lowest log-loss on
the validation passes is kept.

``boosting``: ``HistGradientBoostingClassifier`` on the raw inputs (no products),
log-loss, early stopping on the log-loss of the validation passes (given to ``fit`` as
``X_val`` and ``y_val``); the cell of the grid (learning rate, leaves) with the lowest
validation log-loss is kept. All other settings are the scikit-learn defaults. After an
early stop scikit-learn keeps every tree that was built, also those of the last
iterations without a gain; the validation log-loss of a cell is the one of that model.

Both are fitted on the training passes only. The validation passes choose the grid cell
and stop the boosting, so the validation metrics of the references are optimistic.

Leakage rules in the code: ``raw_inputs`` refuses a table with a column that the input
may not use (for the start + direction input: ``ell`` and every other column of the
length or of the end point; for the start-only input also ``theta``), and a fitted
reference predicts only from a table whose columns are exactly its raw inputs, by name.

Size of a fitted reference (SPEC 7.5, "Size of a classifier"): the logistic regression
stores its coefficients and its intercept; the boosting stores, for each tree, a feature
and a threshold for each split node and a value for each leaf, plus one baseline value,
so its size is 2 x (split nodes) + leaves + 1.
"""

import hashlib
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.linear_model import LogisticRegression

from cylmix.decision import xpass_metrics
from cylmix.decision.xpass import ALL_INPUTS

LOGISTIC, BOOSTING = "logistic", "boosting"
REFERENCES: tuple[str, ...] = (LOGISTIC, BOOSTING)
# Columns of the pass table that each input may read (SPEC 7.3: the start + direction
# path reads no length and no end point; SPEC 7.5: the start-only path reads the start).
PASS_COLUMNS: dict[str, tuple[str, ...]] = {
    "full": ("s_x", "s_y", "ell", "theta"),
    "prepass": ("s_x", "s_y", "theta"),
    "start": ("s_x", "s_y"),
}
RAW_INPUTS: dict[str, tuple[str, ...]] = {
    "full": ("s_x", "s_y", "ell", "cos_theta", "sin_theta"),
    "prepass": ("s_x", "s_y", "cos_theta", "sin_theta"),
    "start": ("s_x", "s_y"),
}
# Columns that are no input of any forecaster and may travel with the passes.
ID_COLUMNS: tuple[str, ...] = ("event_id", "match_id", "competition_id", "player_id", "completed")


def check_input(input: str) -> str:
    if input not in ALL_INPUTS:
        raise ValueError(f"unknown input {input!r}, expected one of {ALL_INPUTS}")
    return input


def raw_inputs(passes: pd.DataFrame, input: str) -> pd.DataFrame:
    """The raw inputs of ``input`` as a table with the columns ``RAW_INPUTS[input]``.

    ``passes`` must hold the columns ``PASS_COLUMNS[input]``; besides them only the id
    columns are allowed. Any other column raises ``ValueError``: a table that was read
    with the length cannot reach the start + direction input by accident, and a table
    with the direction cannot reach the start-only input.
    """
    allowed = PASS_COLUMNS[check_input(input)]
    extra = sorted(set(passes.columns) - set(allowed) - set(ID_COLUMNS))
    if extra:
        raise ValueError(f"the {input} input may not see the columns {extra}")
    missing = sorted(set(allowed) - set(passes.columns))
    if missing:
        raise ValueError(f"the {input} input needs the columns {missing}")
    columns = {name: passes[name].to_numpy(dtype=float) for name in allowed if name != "theta"}
    if "theta" in allowed:
        theta = passes["theta"].to_numpy(dtype=float)
        columns["cos_theta"] = np.cos(theta)
        columns["sin_theta"] = np.sin(theta)
    return pd.DataFrame({name: columns[name] for name in RAW_INPUTS[input]})


def product_name(a: str, b: str) -> str:
    return f"{a}*{b}"


def design_columns(raw_names: Sequence[str]) -> list[str]:
    """Columns of the logistic regression: the raw inputs, then the products of each pair."""
    return [*raw_names, *(product_name(a, b) for a, b in combinations(raw_names, 2))]


def design_matrix(raw: pd.DataFrame) -> pd.DataFrame:
    """The raw inputs and the product of every pair of two different raw inputs."""
    columns = {name: raw[name].to_numpy(dtype=float) for name in raw.columns}
    for a, b in combinations(raw.columns, 2):
        columns[product_name(a, b)] = columns[a] * columns[b]
    return pd.DataFrame(columns)


@dataclass(frozen=True)
class Standardizer:
    """Mean and standard deviation (divisor N) of each column over the training passes."""

    columns: tuple[str, ...]
    mean: np.ndarray
    sd: np.ndarray

    @classmethod
    def fit(cls, training: pd.DataFrame) -> "Standardizer":
        values = training.to_numpy(dtype=float)
        sd = values.std(axis=0)
        if (sd <= 0.0).any():
            raise ValueError("a column is constant over the training passes")
        return cls(tuple(training.columns), values.mean(axis=0), sd)

    def transform(self, table: pd.DataFrame) -> pd.DataFrame:
        if tuple(table.columns) != self.columns:
            raise ValueError("the columns are not those of the training passes")
        return pd.DataFrame(
            (table.to_numpy(dtype=float) - self.mean) / self.sd, columns=table.columns
        )


@dataclass(frozen=True)
class Reference:
    """A fitted reference of one input.

    ``raw_columns`` are the raw inputs it was fitted on. ``standardizer`` is None for
    the boosting, which uses the raw inputs as they are.
    """

    name: str
    input: str
    raw_columns: tuple[str, ...]
    estimator: Any
    standardizer: Standardizer | None

    def features(self, raw: pd.DataFrame) -> pd.DataFrame:
        """The table the estimator sees; the columns of ``raw`` must be ``raw_columns``."""
        if tuple(raw.columns) != self.raw_columns:
            raise ValueError(
                f"{self.name} ({self.input}) takes the columns {list(self.raw_columns)}, "
                f"got {list(raw.columns)}"
            )
        if self.standardizer is None:
            return raw
        return self.standardizer.transform(design_matrix(raw))

    def predict(self, raw: pd.DataFrame) -> np.ndarray:
        """P(complete) of each pass, shape (N,), not clipped."""
        estimator = self.estimator
        completed = int(np.flatnonzero(estimator.classes_ == 1)[0])
        return estimator.predict_proba(self.features(raw))[:, completed]


def validation_log_loss(probability: np.ndarray, y: np.ndarray) -> float:
    """Log-loss of SPEC 7.3 (with its clip) of a forecast of the validation passes."""
    clipped, _ = xpass_metrics.clip_probability(probability)
    return xpass_metrics.log_loss(clipped, y)


def _labels(y: np.ndarray) -> np.ndarray:
    y = np.asarray(y)
    if not np.isin(y, (0, 1)).all() or np.unique(y).size != 2:
        raise ValueError("the labels must hold 0 and 1, both")
    return y.astype(np.int8)


def best_cell(cells: Sequence[Mapping[str, Any]]) -> int:
    """Index of the cell with the lowest validation log-loss; the first one wins a tie."""
    return int(np.argmin([cell["validation_log_loss"] for cell in cells]))


def fit_logistic(
    raw_train: pd.DataFrame,
    y_train: np.ndarray,
    raw_val: pd.DataFrame,
    y_val: np.ndarray,
    *,
    input: str,
    grid: Sequence[float],
    max_iter: int,
    tol: float,
) -> tuple[Reference, dict[str, Any]]:
    """The logistic regression with the best ``C`` of ``grid``, and the record of the grid."""
    y_train, y_val = _labels(y_train), _labels(y_val)
    standardizer = Standardizer.fit(design_matrix(raw_train))
    train = standardizer.transform(design_matrix(raw_train))
    cells, fitted = [], []
    for value in grid:
        begin = time.perf_counter()
        # The default penalty of scikit-learn is L2 with strength 1 / C.
        estimator = LogisticRegression(C=float(value), max_iter=int(max_iter), tol=float(tol))
        estimator.fit(train, y_train)
        reference = Reference(LOGISTIC, input, tuple(raw_train.columns), estimator, standardizer)
        iterations = int(estimator.n_iter_[0])
        cells.append(
            {
                "C": float(value),
                "validation_log_loss": validation_log_loss(reference.predict(raw_val), y_val),
                "iterations": iterations,
                "converged": iterations < int(max_iter),
                "seconds": time.perf_counter() - begin,
            }
        )
        fitted.append(reference)
    chosen = best_cell(cells)
    record = {
        "reference": LOGISTIC,
        "input": input,
        "raw_inputs": list(raw_train.columns),
        "features": list(standardizer.columns),
        "n_features": len(standardizer.columns),
        "standardization": {
            "rule": "(column - mean) / sd, mean and sd (divisor N) of the training passes",
            "mean": standardizer.mean.tolist(),
            "sd": standardizer.sd.tolist(),
        },
        "settings": {
            "penalty": "L2",
            "solver": "lbfgs",
            "max_iter": int(max_iter),
            "tol": float(tol),
        },
        "grid": cells,
        "chosen": cells[chosen],
        "iterations": cells[chosen]["iterations"],
    }
    return fitted[chosen], record


def fit_boosting(
    raw_train: pd.DataFrame,
    y_train: np.ndarray,
    raw_val: pd.DataFrame,
    y_val: np.ndarray,
    *,
    input: str,
    learning_rates: Sequence[float],
    max_leaf_nodes: Sequence[int],
    max_iter: int,
    n_iter_no_change: int,
    random_state: int,
) -> tuple[Reference, dict[str, Any]]:
    """The boosting of the best grid cell, and the record of the grid.

    ``random_state`` is used by scikit-learn only for the rows from which the bin
    borders are computed when there are more than 200,000 training rows.
    """
    y_train, y_val = _labels(y_train), _labels(y_val)
    cells, fitted = [], []
    for rate in learning_rates:
        for leaves in max_leaf_nodes:
            begin = time.perf_counter()
            estimator = HistGradientBoostingClassifier(
                loss="log_loss",
                learning_rate=float(rate),
                max_leaf_nodes=int(leaves),
                max_iter=int(max_iter),
                early_stopping=True,
                scoring="loss",
                n_iter_no_change=int(n_iter_no_change),
                random_state=int(random_state),
            )
            estimator.fit(raw_train, y_train, X_val=raw_val, y_val=y_val)
            reference = Reference(BOOSTING, input, tuple(raw_train.columns), estimator, None)
            cells.append(
                {
                    "learning_rate": float(rate),
                    "max_leaf_nodes": int(leaves),
                    "validation_log_loss": validation_log_loss(reference.predict(raw_val), y_val),
                    "iterations": int(estimator.n_iter_),
                    "stopped_early": int(estimator.n_iter_) < int(max_iter),
                    # The lowest validation loss on the way, as scikit-learn records it.
                    "lowest_validation_loss_on_the_way": float(
                        -np.max(estimator.validation_score_)
                    ),
                    "seconds": time.perf_counter() - begin,
                }
            )
            fitted.append(reference)
    chosen = best_cell(cells)
    record = {
        "reference": BOOSTING,
        "input": input,
        "raw_inputs": list(raw_train.columns),
        "features": list(raw_train.columns),
        "n_features": int(raw_train.shape[1]),
        "settings": {
            "loss": "log_loss",
            "max_iter": int(max_iter),
            "early_stopping": "log-loss of the validation passes, given as X_val and y_val",
            "n_iter_no_change": int(n_iter_no_change),
            "random_state": int(random_state),
            "other": "scikit-learn defaults",
        },
        "grid": cells,
        "chosen": cells[chosen],
        "iterations": cells[chosen]["iterations"],
    }
    return fitted[chosen], record


def save_reference(reference: Reference, path: str | Path) -> str:
    """Write the fitted reference with joblib and return the SHA-256 of the file."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.name + ".partial")
    joblib.dump(reference, partial)
    partial.replace(path)
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_reference(path: str | Path, sha256: str) -> Reference:
    """Read a saved reference; the file must have the recorded SHA-256."""
    content = Path(path).read_bytes()
    if hashlib.sha256(content).hexdigest() != sha256:
        raise ValueError(f"{path} is not the file of its record")
    reference = joblib.load(path)
    if not isinstance(reference, Reference):
        raise ValueError(f"{path} does not hold a fitted reference")
    return reference


# ----- size ----------------------------------------------------------------------------


def boosting_tree_counts(estimator: Any) -> dict[str, int]:
    """Trees, split nodes and leaves of a fitted ``HistGradientBoostingClassifier``.

    scikit-learn keeps the trees in ``_predictors`` (one list per iteration, one tree per
    class score; one tree for two classes); each tree is a ``TreePredictor`` whose
    ``nodes`` array marks a leaf with ``is_leaf``. There is no public accessor.
    """
    trees = splits = leaves = 0
    for iteration in estimator._predictors:
        for tree in iteration:
            is_leaf = np.asarray(tree.nodes["is_leaf"], dtype=bool)
            trees += 1
            leaves += int(is_leaf.sum())
            splits += int((~is_leaf).sum())
    return {
        "trees": trees,
        "split_nodes": splits,
        "leaves": leaves,
        "baseline_values": int(np.size(estimator._baseline_prediction)),
    }


def reference_size(reference: Reference) -> dict[str, Any]:
    """Size of a fitted reference by the rule of SPEC 7.5, with the counts it is made of.

    Logistic regression: coefficients + intercept (the standardization is not counted).
    Boosting: 2 x (split nodes) + leaves + baseline values (one for two classes).
    """
    estimator = reference.estimator
    if reference.name == LOGISTIC:
        coefficients, intercept = int(estimator.coef_.size), int(estimator.intercept_.size)
        return {
            "size": coefficients + intercept,
            "rule": "coefficients + intercept",
            "coefficients": coefficients,
            "intercept": intercept,
        }
    if reference.name == BOOSTING:
        counts = boosting_tree_counts(estimator)
        return {
            "size": 2 * counts["split_nodes"] + counts["leaves"] + counts["baseline_values"],
            "rule": "2 x split nodes + leaves + 1 (a split stores a feature and a threshold, "
            "a leaf a value, plus the baseline)",
            **counts,
        }
    raise ValueError(f"unknown reference {reference.name!r}")
