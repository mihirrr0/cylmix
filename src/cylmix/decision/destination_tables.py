"""Tables of the zone forecasts (SPEC sections 7.1 and 7.2).

Built from the per-pass values and the summaries of the stage ``metrics``:

- ``metrics_by_budget``: the baselines, then one row per budget and family;
- ``metrics_all``: the baselines and every model;
- ``paired_vs_reference``: model minus the reference family of the same budget;
- ``paired_vs_transition``: every other forecaster minus the transition matrix.

A paired difference is the mean over the sampled passes of "model minus reference" of a
per-pass value, with the match bootstrap of SPEC section 6 (``cylmix.stats``). All
comparisons of one split use the same seed keys, so they share the resampled matches.
Log-loss, Brier and squared xT error are losses (lower is better, a negative difference
favours the model); top-1 and top-5 are hit rates (higher is better). Each row of a
paired table names its reference and the direction of its metric.
"""

import logging
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cylmix.decision.destination import (
    BASELINES,
    ID_COLUMNS,
    TRANSITION,
    Job,
    StageError,
    open_split,
    read_json,
    write_json,
)
from cylmix.decision.metrics import VALUE_COLUMNS
from cylmix.main_report import tex_count, tex_number, tex_small, tex_tabular, tex_text
from cylmix.main_tables import ABOVE, BELOW, ModelSpec, interval_position
from cylmix.stats import paired_bootstrap

logger = logging.getLogger(__name__)

LOWER = "lower is better"
HIGHER = "higher is better"
DIRECTION: dict[str, str] = {
    "log_loss": LOWER,
    "brier": LOWER,
    "top1": HIGHER,
    "top5": HIGHER,
    "xt_squared_error": LOWER,
}
LEVEL_COLUMNS: list[str] = [
    "log_loss",
    "brier",
    "ece",
    "top_label_ece",
    "top1",
    "top5",
    "xt_rmse",
]
LEAK_COLUMNS: list[str] = ["leak_total", "leak_given_start", "leak_given_start_sample"]
METRIC_COLUMNS: list[str] = [
    "budget",
    "q_budget",
    "family",
    "model",
    "K",
    "q",
    "n",
    "n_matches",
    *LEVEL_COLUMNS,
    "n_below_floor",
    *LEAK_COLUMNS,
]
PAIRED_COLUMNS: list[str] = [
    "comparison",
    "budget",
    "model",
    "reference",
    "metric",
    "direction",
    "mean_model",
    "mean_reference",
    "mean_difference",
    "lower",
    "upper",
    "interval",
    "favours",
    "n",
    "n_matches",
]
VS_REFERENCE = "model minus the reference family of the same budget"
VS_TRANSITION = "forecaster minus the transition matrix"
MODEL = "model"
REFERENCE = "reference"
NEITHER = "neither"
TEX_NAMES: dict[str, str] = {
    "log_loss": "log-loss",
    "brier": "Brier",
    "ece": "ECE",
    "top_label_ece": "top-label ECE",
    "top1": "top-1",
    "top5": "top-5",
    "xt_rmse": "xT RMSE",
    "xt_squared_error": "sq. xT error",
    "leak_total": "$1 - P(\\mathbb{F})$",
    "leak_given_start": "mean $1 - G(s)$",
}
# Columns whose values are too small for a fixed number of decimals.
SMALL: frozenset[str] = frozenset({"ece", "top_label_ece", "xt_squared_error"})


def favours(metric: str, lower: float, upper: float) -> str:
    """Who the interval of "model minus reference" favours, by the direction of the metric."""
    position = interval_position(lower, upper)
    if position not in (ABOVE, BELOW):
        return NEITHER
    model_is_lower = position == BELOW
    return MODEL if model_is_lower == (DIRECTION[metric] == LOWER) else REFERENCE


def load_values(job: Job, split: str, names: Sequence[str]) -> dict[str, pd.DataFrame]:
    """Per-pass values of the forecasters ``names``, all on the same passes in one order."""
    values = {}
    first = None
    for name in names:
        file = job.values_file(name, split)
        if not file.exists():
            raise StageError(f"no per-pass values of {name} on {split}: run the stage 'metrics'")
        values[name] = pd.read_parquet(file)
        if first is None:
            first = values[name][ID_COLUMNS]
        elif not values[name][ID_COLUMNS].equals(first):
            raise StageError(f"the values of {name} on {split} are not on the passes of {names[0]}")
    return values


def _leak(job: Job, name: str, split: str) -> dict[str, float]:
    """Leak metrics of the score summary of a model (all passes of the split)."""
    file = job.path("score_summaries") / f"{name}__{split}.json"
    if not file.exists():
        logger.warning("no score summary %s: the leak columns of %s are empty", file, name)
        return {"leak_total": np.nan, "leak_given_start": np.nan}
    leak = read_json(file)["leak"]
    return {"leak_total": leak["leak_total"], "leak_given_start": leak["leak_given_start"]}


def metrics_table(job: Job, split: str, specs: Sequence[ModelSpec]) -> pd.DataFrame:
    """One row per forecaster: the baselines, then the models in the order of ``specs``.

    ``leak_total`` = 1 - P(F) and ``leak_given_start`` = mean of 1 - G(s) come from the
    score summary of the model (all passes of the split); ``leak_given_start_sample`` is
    the mean of 1 - G(s) over the sampled passes, from the zone files.
    """
    rows = []
    for name in BASELINES:
        summary = read_json(job.summary_file(name, split))
        rows.append({"family": "baseline", "model": name, **summary})
    for spec in specs:
        summary = read_json(job.summary_file(spec.name, split))
        rows.append(
            {
                "family": spec.family,
                "model": spec.name,
                "K": spec.K,
                "q": spec.q,
                **summary,
                **_leak(job, spec.name, split),
                "leak_given_start_sample": summary["mean_leak_given_start"],
            }
        )
    table = pd.DataFrame(rows)
    for column in METRIC_COLUMNS:
        if column not in table:
            table[column] = np.nan
    return _whole_numbers(table[METRIC_COLUMNS])


def _whole_numbers(table: pd.DataFrame) -> pd.DataFrame:
    """Counts as integers, also in a column with empty cells (the baselines have no K)."""
    return table.astype({column: "Int64" for column in ("q_budget", "K", "q")})


def by_budget(table: pd.DataFrame, job: Job, specs: Sequence[ModelSpec]) -> pd.DataFrame:
    """The baselines, then the rows of the models of each budget, reference family first."""
    available = {spec.name for spec in specs}
    parts = [table[table["family"] == "baseline"]]
    for budget in job.main.budgets:
        names = [m.name for m in budget.models.values() if m.name in available]
        rows = table.set_index("model").loc[names].reset_index()
        parts.append(rows.assign(budget=budget.name, q_budget=budget.q))
    return _whole_numbers(pd.concat(parts, ignore_index=True)[METRIC_COLUMNS])


def paired_table(
    values: Mapping[str, pd.DataFrame],
    pairs: Sequence[tuple[str, str, str]],
    comparison: str,
    *,
    master_seed: int,
    seed_keys: Sequence[int],
    n_resamples: int,
    level: float,
) -> pd.DataFrame:
    """Paired differences with match-bootstrap intervals, one row per pair and metric.

    ``pairs``: (budget or "", model, reference). The difference is "model minus
    reference" of each column of ``VALUE_COLUMNS``.
    """
    rows = []
    for budget, model, reference in pairs:
        ours, theirs = values[model], values[reference]
        for metric in VALUE_COLUMNS:
            interval = paired_bootstrap(
                ours[metric].to_numpy(),
                theirs[metric].to_numpy(),
                ours["match_id"].to_numpy(),
                ours["competition_id"].to_numpy(),
                master_seed=master_seed,
                seed_keys=seed_keys,
                n_resamples=n_resamples,
                level=level,
            )
            rows.append(
                {
                    "comparison": comparison,
                    "budget": budget,
                    "model": model,
                    "reference": reference,
                    "metric": metric,
                    "direction": DIRECTION[metric],
                    "mean_model": float(ours[metric].mean()),
                    "mean_reference": float(theirs[metric].mean()),
                    "mean_difference": interval.mean_difference,
                    "lower": interval.lower,
                    "upper": interval.upper,
                    "interval": interval_position(interval.lower, interval.upper),
                    "favours": favours(metric, interval.lower, interval.upper),
                    "n": interval.n_passes,
                    "n_matches": interval.n_matches,
                }
            )
    return pd.DataFrame(rows, columns=PAIRED_COLUMNS)


# ----- LaTeX ---------------------------------------------------------------------------


def _cell(column: str, value: Any, decimals: int) -> str:
    return tex_small(value) if column in SMALL else tex_number(value, decimals)


def metrics_latex(table: pd.DataFrame, decimals: int, notes: Sequence[str]) -> str:
    """The metric levels as a ``booktabs`` tabular, one group per budget."""
    leak = LEAK_COLUMNS[:2]
    header = ["Budget", "Model", "$q$"]
    header += [TEX_NAMES[c] for c in LEVEL_COLUMNS] + ["below floor"] + [TEX_NAMES[c] for c in leak]
    groups = []
    keys = table["budget"].map(lambda budget: "" if pd.isna(budget) else str(budget))
    for _, rows in table.groupby(keys, sort=False):
        group = []
        for _, row in rows.iterrows():
            cells = ["" if pd.isna(row["budget"]) else tex_text(row["budget"])]
            cells += [tex_text(row["model"]), tex_count(row["q"])]
            cells += [_cell(c, row[c], decimals) for c in LEVEL_COLUMNS]
            cells += [tex_count(row["n_below_floor"])]
            cells += [tex_number(row[c], decimals) for c in leak]
            group.append(cells)
        groups.append(group)
    return tex_tabular("ll" + "r" * (len(header) - 2), header, groups, notes)


def paired_latex(table: pd.DataFrame, decimals: int, notes: Sequence[str]) -> str:
    """Paired differences as ``mean [lower, upper]`` cells, one column per metric."""
    header = ["Budget", "Model", "Reference"]
    header += [f"$\\Delta$ {TEX_NAMES[metric]}" for metric in VALUE_COLUMNS]
    groups = []
    keys = table["budget"].where(table["budget"] != "", table["model"].str.split("-").str[0])
    for _, rows in table.groupby(keys, sort=False):
        group = []
        for (budget, model, reference), cells in rows.groupby(
            ["budget", "model", "reference"], sort=False
        ):
            by_metric = cells.set_index("metric")
            line = [tex_text(budget), tex_text(model), tex_text(reference)]
            for metric in VALUE_COLUMNS:
                numbers = [
                    _cell(metric, by_metric.loc[metric, column], decimals)
                    for column in ("mean_difference", "lower", "upper")
                ]
                line.append(f"{numbers[0]} [{numbers[1]}, {numbers[2]}]")
            group.append(line)
        groups.append(group)
    return tex_tabular("lll" + "r" * len(VALUE_COLUMNS), header, groups, notes)


# ----- the stage -----------------------------------------------------------------------


def stage_tables(job: Job, split: str, names: Sequence[str] | None = None) -> list[Path]:
    """Write the tables of ``split`` (CSV and LaTeX) and a record of the run."""
    open_split(job, split)
    if split not in job.controls.seed_keys:
        raise StageError(f"the split {split} has no bootstrap seed key in the config")
    specs = job.models(names)
    available = {spec.name for spec in specs}
    values = load_values(job, split, [*BASELINES, *(spec.name for spec in specs)])
    first = next(iter(values.values()))
    n, n_matches = len(first), int(first["match_id"].nunique())

    reference_family = job.main.reference_family
    vs_reference = [
        (budget.name, model.name, budget.models[reference_family].name)
        for budget in job.main.budgets
        for family, model in budget.models.items()
        if family != reference_family
        and model.name in available
        and budget.models[reference_family].name in available
    ]
    vs_transition = [("", name, TRANSITION) for name in BASELINES if name != TRANSITION]
    vs_transition += [("", spec.name, TRANSITION) for spec in specs]
    seed_keys = (job.controls.seed_keys[split],)
    bootstrap = {
        "master_seed": job.master_seed,
        "seed_keys": seed_keys,
        "n_resamples": int(job.bootstrap["n_resamples"]),
        "level": float(job.bootstrap["interval_level"]),
    }
    levels = metrics_table(job, split, specs)
    tables = {
        "metrics_by_budget": by_budget(levels, job, specs),
        "metrics_all": levels,
        "paired_vs_reference": paired_table(values, vs_reference, VS_REFERENCE, **bootstrap),
        "paired_vs_transition": paired_table(values, vs_transition, VS_TRANSITION, **bootstrap),
    }

    passes_note = (
        f"Split {split}: {n} sampled passes of {n_matches} matches "
        f"({job.controls.passes_per_match} per match, all if fewer)."
    )
    level_notes = [
        "Zone forecasts, 192 zones (SPEC 7.1, 7.2). " + passes_note,
        "Lower is better: log-loss, Brier, ECE, top-label ECE, xT RMSE. "
        "Higher is better: top-1, top-5.",
        f"below floor: realized zones with a probability below {job.controls.floor:g} "
        "before the zero rule.",
        "1 - P(F) and mean 1 - G(s): leak metrics of the score summary, all passes of the split.",
    ]
    level_text = f"{100 * bootstrap['level']:g}%"
    paired_notes = [
        passes_note,
        "Cells: mean difference [lower, upper], "
        f"{level_text} match-bootstrap interval, B = {bootstrap['n_resamples']}, "
        f"seed keys {list(seed_keys)}.",
        "Lower is better for log-loss, Brier and squared xT error: a negative difference "
        "favours the model. Higher is better for top-1 and top-5: a positive difference "
        "favours the model.",
    ]
    decimals, small = job.controls.mean_decimals, job.controls.difference_decimals
    latex = {
        "metrics_by_budget": metrics_latex(tables["metrics_by_budget"], decimals, level_notes),
        "metrics_all": metrics_latex(tables["metrics_all"], decimals, level_notes),
        "paired_vs_reference": paired_latex(
            tables["paired_vs_reference"],
            small,
            [f"Differences: {VS_REFERENCE} ({reference_family}).", *paired_notes],
        ),
        "paired_vs_transition": paired_latex(
            tables["paired_vs_transition"],
            small,
            [f"Differences: {VS_TRANSITION}.", *paired_notes],
        ),
    }

    out = job.path("tables") / split
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for stem, table in tables.items():
        table.to_csv(out / f"{stem}.csv", index=False)
        (out / f"{stem}.tex").write_text(latex[stem])
        files += [out / f"{stem}.csv", out / f"{stem}.tex"]
    record = {
        "split": split,
        "n": n,
        "n_matches": n_matches,
        "forecasters": list(values),
        "reference_family": reference_family,
        "bootstrap": {**bootstrap, "seed_keys": list(seed_keys), "stream": "bootstrap"},
        "direction": DIRECTION,
        "difference": "model minus reference",
        "tables": [job.shown(file) for file in files],
        **job.provenance(),
    }
    write_json(out / "tables.json", record)
    return [*files, out / "tables.json"]
