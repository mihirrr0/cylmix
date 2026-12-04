"""Tables of the player retrieval (SPEC 7.4 (b), amendment 10).

- ``retrieval``: one row per style vector (the models by budget, the IND models of the
  equal-K comparison, the zone heat map, random vectors) with top-1, top-3, top-5,
  top-10 and MRR as in Table 1 of SoccerMix, the number of players N, the dimension of
  the vector and the bootstrap intervals. The row of the random vectors is the mean
  over independent draws; it has the standard error of that mean (columns ``*_se``) and
  no bootstrap interval, because one draw alone is too noisy to read (amendment 11).
- ``paired``: differences "model minus reference" on the same players, with intervals
  from the same drawn players: each family minus the reference family of its budget,
  the extra pairs of the config, each model minus the zone heat map, and as a
  supplement block the comparison family minus the reference family at equal K
  (amendment 11).
- ``by_league``: the level table with one pool of players per league (supplement).
- ``seed_sensitivity``: the second fit of some models (other subsample, other starts)
  next to the main fit, and "second minus main" (supplement, validation only).

The functions here take per-player values and return tables; they read no file.
"""

from collections.abc import Mapping, Sequence
from typing import Any

import numpy as np
import pandas as pd

from cylmix.decision.retrieval import MRR, bootstrap_means
from cylmix.main_report import tex_count, tex_number, tex_tabular, tex_text
from cylmix.main_tables import interval_position

ROW_COLUMNS: list[str] = ["pool", "block", "row", "kind", "family", "K", "q", "dimension"]
PAIRED_COLUMNS: list[str] = [
    "pool",
    "comparison",
    "budget",
    "model",
    "reference",
    "metric",
    "model_value",
    "reference_value",
    "difference",
    "lower",
    "upper",
    "interval",
    "n_players",
]
SEED_ID_COLUMNS: list[str] = ["model", "family", "K", "dimension", "n_players"]
INTEGER_COLUMNS: tuple[str, ...] = ("K", "q", "dimension", "n_players")
MAIN_FIT, SECOND_FIT = "main", "second"


def level_columns(metrics: Sequence[str]) -> list[str]:
    """Columns of a level table: each metric with the bounds of its interval.

    The last columns ``<metric>_se`` are filled for a row that is a mean over draws.
    """
    cells = [name for metric in metrics for name in (metric, f"{metric}_lower", f"{metric}_upper")]
    return [*ROW_COLUMNS, "n_players", *cells, *(f"{metric}_se" for metric in metrics)]


def level_record(
    row: Mapping[str, Any],
    scores: np.ndarray,
    counts: np.ndarray,
    level: float,
    metrics: Sequence[str],
) -> dict[str, Any]:
    """One row of a level table from the per-player values (N, M) of the metrics."""
    mean, lower, upper = bootstrap_means(scores, counts, level)
    record: dict[str, Any] = {**row, "n_players": int(scores.shape[0])}
    for i, metric in enumerate(metrics):
        record[metric] = float(mean[i])
        record[f"{metric}_lower"] = float(lower[i])
        record[f"{metric}_upper"] = float(upper[i])
    return record


def draws_record(
    row: Mapping[str, Any], draws: np.ndarray, n_players: int, metrics: Sequence[str]
) -> dict[str, Any]:
    """One row of a level table that is a mean over independent draws.

    ``draws`` is (R, M): the metrics of each draw. The row holds their mean and the
    standard error of that mean, ``sd / sqrt(R)`` with the sample standard deviation. It
    has no bootstrap interval.
    """
    draws = np.asarray(draws, dtype=float)
    if draws.ndim != 2 or draws.shape[0] < 2 or draws.shape[1] != len(metrics):
        raise ValueError("draws must hold at least 2 rows with one column per metric")
    mean = draws.mean(axis=0)
    error = draws.std(axis=0, ddof=1) / np.sqrt(draws.shape[0])
    record: dict[str, Any] = {**row, "n_players": int(n_players)}
    for i, metric in enumerate(metrics):
        record[metric] = float(mean[i])
        record[f"{metric}_se"] = float(error[i])
    return record


def level_table(records: Sequence[Mapping[str, Any]], metrics: Sequence[str]) -> pd.DataFrame:
    table = pd.DataFrame(list(records), columns=level_columns(metrics))
    return table.astype({column: "Int64" for column in INTEGER_COLUMNS})


def paired_records(
    pair: Mapping[str, Any],
    model_scores: np.ndarray,
    reference_scores: np.ndarray,
    counts: np.ndarray,
    level: float,
    metrics: Sequence[str],
) -> list[dict[str, Any]]:
    """Rows "model minus reference" of one pair, one per metric, on the same drawn players."""
    mean, lower, upper = bootstrap_means(model_scores - reference_scores, counts, level)
    return [
        {
            **pair,
            "metric": metric,
            "model_value": float(model_scores[:, i].mean()),
            "reference_value": float(reference_scores[:, i].mean()),
            "difference": float(mean[i]),
            "lower": float(lower[i]),
            "upper": float(upper[i]),
            "interval": interval_position(float(lower[i]), float(upper[i])),
            "n_players": int(model_scores.shape[0]),
        }
        for i, metric in enumerate(metrics)
    ]


def paired_table(records: Sequence[Mapping[str, Any]]) -> pd.DataFrame:
    return pd.DataFrame(list(records), columns=PAIRED_COLUMNS)


def seed_columns(metrics: Sequence[str]) -> list[str]:
    cells = [
        f"{metric}_{part}"
        for metric in metrics
        for part in (MAIN_FIT, SECOND_FIT, "difference", "lower", "upper")
    ]
    return [*SEED_ID_COLUMNS, *cells]


def seed_record(
    row: Mapping[str, Any],
    main_scores: np.ndarray,
    second_scores: np.ndarray,
    counts: np.ndarray,
    level: float,
    metrics: Sequence[str],
) -> dict[str, Any]:
    """Main fit, second fit and "second minus main" of one model, for each metric."""
    mean, lower, upper = bootstrap_means(second_scores - main_scores, counts, level)
    record: dict[str, Any] = {**row, "n_players": int(main_scores.shape[0])}
    for i, metric in enumerate(metrics):
        record[f"{metric}_{MAIN_FIT}"] = float(main_scores[:, i].mean())
        record[f"{metric}_{SECOND_FIT}"] = float(second_scores[:, i].mean())
        record[f"{metric}_difference"] = float(mean[i])
        record[f"{metric}_lower"] = float(lower[i])
        record[f"{metric}_upper"] = float(upper[i])
    return record


def seed_table(records: Sequence[Mapping[str, Any]], metrics: Sequence[str]) -> pd.DataFrame:
    table = pd.DataFrame(list(records), columns=seed_columns(metrics))
    return table.astype({column: "Int64" for column in ("K", "dimension", "n_players")})


def seed_spread(table: pd.DataFrame, metrics: Sequence[str]) -> dict[str, dict[str, float]]:
    """Per metric: the smallest, the largest and the largest absolute "second minus main"."""
    out = {}
    for metric in metrics:
        difference = table[f"{metric}_difference"].to_numpy(dtype=float)
        if difference.size:
            out[metric] = {
                "min_difference": float(difference.min()),
                "max_difference": float(difference.max()),
                "max_abs_difference": float(np.abs(difference).max()),
            }
    return out


# ----- LaTeX ---------------------------------------------------------------------------


def metric_header(metric: str) -> str:
    """``top10`` becomes ``Top-10``; ``mrr`` becomes ``MRR``."""
    return "MRR" if metric == MRR else f"Top-{metric.removeprefix('top')}"


def _value(metric: str, value: Any, percent_decimals: int, mrr_decimals: int) -> str:
    # The top-k are shares and are printed in percent, as in Table 1 of SoccerMix.
    if metric == MRR:
        return tex_number(value, mrr_decimals)
    return tex_number(None if pd.isna(value) else 100.0 * float(value), percent_decimals)


def _cell(
    values: Sequence[Any], metric: str, percent_decimals: int, mrr_decimals: int, interval: bool
) -> str:
    cells = [_value(metric, value, percent_decimals, mrr_decimals) for value in values]
    return f"{cells[0]} [{cells[1]}, {cells[2]}]" if interval else cells[0]


def _label(row: Mapping[str, Any], labels: Mapping[str, str]) -> str:
    return tex_text(labels.get(str(row["row"]), row["row"]))


def _draws_cell(
    mean: Any, error: Any, metric: str, decimals: tuple[int, int], with_error: bool
) -> str:
    """``mean +- standard error`` of a row that is a mean over draws."""
    cells = [_value(metric, value, *decimals).strip("$") for value in (mean, error)]
    return f"${cells[0]} \\pm {cells[1]}$" if with_error else f"${cells[0]}$"


def level_latex(
    table: pd.DataFrame,
    metrics: Sequence[str],
    interval_metrics: Sequence[str],
    labels: Mapping[str, str],
    percent_decimals: int,
    mrr_decimals: int,
    notes: Sequence[str],
    by_pool: bool = False,
    draws_decimals: tuple[int, int] | None = None,
) -> str:
    """Levels as a ``booktabs`` tabular; the metrics of ``interval_metrics`` with intervals.

    The row groups are the blocks of the table (the budgets, the equal-K models, the
    references), or the pools with ``by_pool``. A row that is a mean over draws (its
    ``*_se`` cells are filled) is printed as ``mean +- standard error`` with
    ``draws_decimals`` (percent, MRR): its numbers are near chance and need more digits.
    """
    draws_decimals = draws_decimals or (percent_decimals, mrr_decimals)
    first = "Pool" if by_pool else "Block"
    header = [first, "Vector", "dim", "$N$", *(metric_header(metric) for metric in metrics)]
    groups = []
    for _, rows in table.groupby("pool" if by_pool else "block", sort=False):
        group = []
        for _, row in rows.iterrows():
            cells = [tex_text(row["pool"] if by_pool else row["block"]), _label(row, labels)]
            cells += [tex_count(row["dimension"]), tex_count(row["n_players"])]
            for metric in metrics:
                shown = metric in interval_metrics
                if pd.notna(row[f"{metric}_se"]):
                    cell = _draws_cell(
                        row[metric], row[f"{metric}_se"], metric, draws_decimals, shown
                    )
                else:
                    bounds = [row[metric], row[f"{metric}_lower"], row[f"{metric}_upper"]]
                    cell = _cell(bounds, metric, percent_decimals, mrr_decimals, shown)
                cells.append(cell)
            group.append(cells)
        groups.append(group)
    return tex_tabular("llrr" + "r" * len(metrics), header, groups, notes)


def paired_latex(
    table: pd.DataFrame,
    metrics: Sequence[str],
    labels: Mapping[str, str],
    percent_decimals: int,
    mrr_decimals: int,
    notes: Sequence[str],
) -> str:
    """Paired differences as ``difference [lower, upper]`` cells, one column per metric."""
    header = ["Budget", "Model", "Reference"]
    header += [f"$\\Delta$ {metric_header(metric)}" for metric in metrics]
    groups = []
    for _, rows in table.groupby("comparison", sort=False):
        group = []
        for (budget, model, reference), cells in rows.groupby(
            ["budget", "model", "reference"], sort=False, dropna=False
        ):
            by_metric = cells.set_index("metric")
            line = ["" if pd.isna(budget) else tex_text(budget)]
            line += [tex_text(labels.get(name, name)) for name in (model, reference)]
            line += [
                _cell(
                    [by_metric.loc[metric, column] for column in ("difference", "lower", "upper")],
                    metric,
                    percent_decimals,
                    mrr_decimals,
                    True,
                )
                for metric in metrics
            ]
            group.append(line)
        groups.append(group)
    return tex_tabular("lll" + "r" * len(metrics), header, groups, notes)


def seed_latex(
    table: pd.DataFrame,
    metrics: Sequence[str],
    percent_decimals: int,
    mrr_decimals: int,
    notes: Sequence[str],
) -> str:
    """Main fit, second fit and their difference with its interval, per metric."""
    header = ["Model", "dim", "$N$"]
    for metric in metrics:
        name = metric_header(metric)
        header += [f"{name}, main", f"{name}, second", f"$\\Delta$ {name}"]
    groups = []
    for _, rows in table.groupby("family", sort=False):
        group = []
        for _, row in rows.iterrows():
            cells = [tex_text(row["model"]), tex_count(row["dimension"])]
            cells += [tex_count(row["n_players"])]
            for metric in metrics:
                levels = [row[f"{metric}_{MAIN_FIT}"], row[f"{metric}_{SECOND_FIT}"]]
                cells += [_value(metric, value, percent_decimals, mrr_decimals) for value in levels]
                parts = [row[f"{metric}_{part}"] for part in ("difference", "lower", "upper")]
                cells.append(_cell(parts, metric, percent_decimals, mrr_decimals, True))
            group.append(cells)
        groups.append(group)
    return tex_tabular("lrr" + "rrr" * len(metrics), header, groups, notes)
