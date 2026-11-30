"""Score tables of several models on the same passes (SPEC sections 6 and 11).

The input is one per-pass score table per model, as written by the scoring script: the
identity columns of the passes, the score columns and the boolean column ``feasible``.
The output is the layout of the main table: one row per model with the number of free
parameters, the mean of each score and the paired difference "model minus reference" with
its match-bootstrap interval.

Rows that a score uses. A raw score (``J``, ``A``, ``D``, ``L``, ``F``) uses all passes.
A score of the model conditioned on the feasible set (name ending in ``_B``) is defined
for a feasible pass only (SPEC section 6), so its mean and its paired differences use the
feasible passes only. Every table states both row counts, ``n`` and ``n_feasible``.
"""

import json
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from cylmix.stats import DEFAULT_LEVEL, DEFAULT_N_RESAMPLES, paired_bootstrap

RAW_METRICS: tuple[str, ...] = ("J", "A", "D", "L", "F")
CONDITIONED_SUFFIX = "_B"
CONDITIONED_METRICS: tuple[str, ...] = tuple(m + CONDITIONED_SUFFIX for m in RAW_METRICS)
METRICS: tuple[str, ...] = RAW_METRICS + CONDITIONED_METRICS
ID_COLUMNS: tuple[str, ...] = ("event_id", "match_id", "competition_id")
FEASIBLE = "feasible"
PAIRED_COLUMNS: tuple[str, ...] = (
    "model",
    "reference",
    "metric",
    "mean_difference",
    "lower",
    "upper",
    "n_rows",
    "n_matches",
)


def is_conditioned(metric: str) -> bool:
    """True for a score of the model conditioned on the feasible set."""
    return metric.endswith(CONDITIONED_SUFFIX)


@dataclass(frozen=True)
class ScoreSet:
    """Per-pass scores of several models on the same passes, in the same pass order.

    ``passes`` holds the identity columns, ``feasible`` the feasible set (a property of
    the passes, equal for all models), ``scores[model]`` the score columns of one model
    and ``n_params[model]`` its number of free parameters (``None`` if not known).
    """

    passes: pd.DataFrame
    feasible: np.ndarray
    scores: dict[str, pd.DataFrame]
    n_params: dict[str, int | None]

    @property
    def models(self) -> list[str]:
        """Names of the models, in the order they were given."""
        return list(self.scores)

    @property
    def n(self) -> int:
        """Number of passes."""
        return int(self.feasible.shape[0])

    @property
    def n_feasible(self) -> int:
        """Number of feasible passes."""
        return int(self.feasible.sum())

    def has(self, model: str, metric: str) -> bool:
        """True if the score table of ``model`` holds the column ``metric``."""
        return metric in self.scores[model].columns

    def rows(self, metric: str) -> np.ndarray:
        """Boolean mask of the passes that ``metric`` uses: all, or the feasible ones."""
        if is_conditioned(metric):
            return self.feasible
        return np.ones(self.n, dtype=bool)

    def values(self, model: str, metric: str) -> np.ndarray:
        """Values of ``metric`` of ``model`` on the passes that the metric uses."""
        return self.scores[model][metric].to_numpy(dtype=float)[self.rows(metric)]

    def select(self, models: Sequence[str]) -> "ScoreSet":
        """The same passes with the named models only, in the order given (no copy)."""
        missing = [model for model in models if model not in self.scores]
        if missing:
            raise ValueError(f"models {missing} are not among the scored models {self.models}")
        return ScoreSet(
            passes=self.passes,
            feasible=self.feasible,
            scores={model: self.scores[model] for model in models},
            n_params={model: self.n_params[model] for model in models},
        )

    def subset(self, rows: np.ndarray) -> "ScoreSet":
        """All models on the passes of the boolean mask ``rows``, in the same pass order."""
        rows = np.asarray(rows)
        if rows.dtype != bool or rows.shape != (self.n,):
            raise ValueError(f"rows must be a boolean mask of length {self.n}")
        return ScoreSet(
            passes=self.passes.loc[rows].reset_index(drop=True),
            feasible=self.feasible[rows],
            scores={
                model: frame.loc[rows].reset_index(drop=True)
                for model, frame in self.scores.items()
            },
            n_params=dict(self.n_params),
        )


def _joined(
    tables: Iterable[tuple[str, pd.DataFrame]], n_params: Mapping[str, int | None]
) -> ScoreSet:
    """One ``ScoreSet`` from (model, table) pairs, read and checked one at a time.

    Only the first table keeps its identity columns, so a lazy iterable of many large
    tables needs the memory of the score columns alone.
    """
    needed = [*ID_COLUMNS, FEASIBLE]
    first_name, first = "", None
    scores: dict[str, pd.DataFrame] = {}
    for name, frame in tables:
        missing = [column for column in needed if column not in frame.columns]
        if missing:
            raise ValueError(f"the score table of {name} has no column {missing}")
        frame = frame.reset_index(drop=True)
        if first is None:
            first_name, first = name, frame[needed]
        if len(frame) != len(first):
            raise ValueError(
                f"{name} has {len(frame)} passes and {first_name} has {len(first)}: "
                "the models were not scored on the same passes"
            )
        for column in needed:
            if not np.array_equal(frame[column].to_numpy(), first[column].to_numpy()):
                raise ValueError(
                    f"the column {column!r} of {name} differs from {first_name}: "
                    "the models were not scored on the same passes"
                )
        scores[name] = frame.drop(columns=needed)
    if first is None:
        raise ValueError("no score tables were given")
    return ScoreSet(
        passes=first[list(ID_COLUMNS)],
        feasible=first[FEASIBLE].to_numpy(dtype=bool),
        scores=scores,
        n_params={name: n_params.get(name) for name in scores},
    )


def score_set(
    frames: Mapping[str, pd.DataFrame], n_params: Mapping[str, int | None] | None = None
) -> ScoreSet:
    """Join the per-pass tables of several models and check that they describe the same passes.

    Each table needs the identity columns and ``feasible``. The identity columns and
    ``feasible`` must be equal in all tables, row by row.
    """
    return _joined(frames.items(), dict(n_params or {}))


def _read_table(path: str | Path, columns: Sequence[str] | None) -> pd.DataFrame:
    """One per-pass table; with ``columns``, only those of them that the file holds."""
    if columns is None:
        return pd.read_parquet(path)
    held = set(pq.read_schema(path).names)
    wanted = [*ID_COLUMNS, FEASIBLE, *columns]
    return pd.read_parquet(path, columns=[column for column in wanted if column in held])


def read_score_set(
    score_files: Mapping[str, str | Path],
    summary_files: Mapping[str, str | Path] | None = None,
    columns: Sequence[str] | None = None,
) -> ScoreSet:
    """Read the per-pass tables (parquet) of several models into one ``ScoreSet``.

    ``summary_files`` maps a model to the JSON summary of the scoring script. Its entry
    ``n_params`` gives the number of free parameters of the model. ``columns`` names the
    score columns to read (default: all); a column that a file does not hold is skipped,
    because not every family has every score. The identity columns and ``feasible`` are
    always read.
    """
    n_params = {
        name: int(json.loads(Path(path).read_text())["n_params"])
        for name, path in (summary_files or {}).items()
    }
    tables = ((name, _read_table(path, columns)) for name, path in score_files.items())
    return _joined(tables, n_params)


def mean_table(
    scores: ScoreSet, metrics: Sequence[str], standard_error_metrics: Sequence[str] = ()
) -> pd.DataFrame:
    """One row per model: ``model, q, n, n_feasible``, the mean of each metric, and
    ``se_<metric>`` for each metric of ``standard_error_metrics``.

    The mean is over the passes that the metric uses (see the module text). The standard
    error is the plain per-pass one, ``std(ddof=1) / sqrt(rows)``: it ignores that passes
    of one match are dependent. A metric that a model does not have is NaN. A value that
    is not finite on a used row makes the mean not finite: it is not dropped.
    """
    rows = []
    for model in scores.models:
        row: dict[str, object] = {
            "model": model,
            "q": scores.n_params[model],
            "n": scores.n,
            "n_feasible": scores.n_feasible,
        }
        with np.errstate(invalid="ignore"):
            for metric in metrics:
                row[metric] = (
                    float(np.mean(scores.values(model, metric)))
                    if scores.has(model, metric)
                    else np.nan
                )
            for metric in standard_error_metrics:
                if scores.has(model, metric):
                    values = scores.values(model, metric)
                    row[f"se_{metric}"] = float(np.std(values, ddof=1) / np.sqrt(values.size))
                else:
                    row[f"se_{metric}"] = np.nan
        rows.append(row)
    frame = pd.DataFrame(rows)
    frame["q"] = frame["q"].astype("Int64")
    return frame


def check_references(scores: ScoreSet, references: Sequence[str]) -> None:
    """Raise ``ValueError`` if a reference model is not among the scored models."""
    missing = [reference for reference in references if reference not in scores.scores]
    if missing:
        raise ValueError(
            f"reference model {missing} is not among the scored models {scores.models}"
        )


def paired_table(
    scores: ScoreSet,
    references: Sequence[str],
    metrics: Sequence[str],
    *,
    master_seed: int,
    seed_keys: Sequence[int] = (),
    n_resamples: int = DEFAULT_N_RESAMPLES,
    level: float = DEFAULT_LEVEL,
) -> pd.DataFrame:
    """Paired differences "model minus reference", one row per model, reference and metric.

    Columns: ``PAIRED_COLUMNS``. The interval is the match bootstrap of
    ``cylmix.stats.paired_bootstrap``. All rows use the same ``seed_keys``, so all
    comparisons on these passes share the resampled matches. ``n_rows`` is the number of
    passes that the metric uses. A pair is left out when one of the two models does not
    have the metric. A value that is not finite on a used row is an error.
    """
    check_references(scores, references)
    match_ids = scores.passes["match_id"].to_numpy()
    competition_ids = scores.passes["competition_id"].to_numpy()
    rows = []
    for reference in references:
        for model in scores.models:
            if model == reference:
                continue
            for metric in metrics:
                if not (scores.has(model, metric) and scores.has(reference, metric)):
                    continue
                used = scores.rows(metric)
                try:
                    interval = paired_bootstrap(
                        scores.values(model, metric),
                        scores.values(reference, metric),
                        match_ids[used],
                        competition_ids[used],
                        master_seed=master_seed,
                        seed_keys=seed_keys,
                        n_resamples=n_resamples,
                        level=level,
                    )
                except ValueError as error:
                    raise ValueError(f"{metric} of {model} minus {reference}: {error}") from error
                rows.append(
                    {
                        "model": model,
                        "reference": reference,
                        "metric": metric,
                        "mean_difference": interval.mean_difference,
                        "lower": interval.lower,
                        "upper": interval.upper,
                        "n_rows": interval.n_passes,
                        "n_matches": interval.n_matches,
                    }
                )
    return pd.DataFrame(rows, columns=list(PAIRED_COLUMNS))


def difference_columns(metric: str, reference: str) -> tuple[str, str, str]:
    """Names of the three columns of one paired difference in the main-table layout."""
    stem = f"{metric}_minus_{reference}"
    return stem, f"{stem}_lower", f"{stem}_upper"


def table1_layout(
    means: pd.DataFrame,
    paired: pd.DataFrame,
    references: Sequence[str],
    difference_metrics: Sequence[str],
) -> pd.DataFrame:
    """The main-table layout: the rows of ``means`` plus the paired differences.

    For each reference and each metric of ``difference_metrics`` three columns are added:
    ``<metric>_minus_<reference>`` (mean difference) and the same name with ``_lower`` and
    ``_upper`` (interval). The first reference is the reference of the table; the others
    are extra columns. The row of a reference is empty in its own columns.
    """
    table = means.copy()
    for reference in references:
        if reference not in set(means["model"]):
            raise ValueError(
                f"reference model {reference!r} is not among the models {list(means['model'])}"
            )
        for metric in difference_metrics:
            part = paired[(paired["reference"] == reference) & (paired["metric"] == metric)]
            part = part.set_index("model")
            names = difference_columns(metric, reference)
            for name, source in zip(names, ("mean_difference", "lower", "upper"), strict=True):
                table[name] = table["model"].map(part[source]).astype(float)
    return table


def table1(
    scores: ScoreSet,
    reference: str,
    metrics: Sequence[str] = METRICS,
    *,
    difference_metrics: Sequence[str],
    extra_references: Sequence[str] = (),
    master_seed: int,
    seed_keys: Sequence[int] = (),
    n_resamples: int = DEFAULT_N_RESAMPLES,
    level: float = DEFAULT_LEVEL,
) -> pd.DataFrame:
    """Main table of one set of passes: means of ``metrics`` and differences to ``reference``."""
    references = [reference, *extra_references]
    paired = paired_table(
        scores,
        references,
        difference_metrics,
        master_seed=master_seed,
        seed_keys=seed_keys,
        n_resamples=n_resamples,
        level=level,
    )
    return table1_layout(mean_table(scores, metrics), paired, references, difference_metrics)
