"""Tables of the completion forecasts (SPEC sections 7.3 and 7.5).

From the saved forecasts of one split:

- ``metrics_full``, ``metrics_prepass`` and (Phase 6D) ``metrics_start``: one row per
  forecaster for each input (full; start + direction; start only): the floor, the
  references, then the mixtures of each budget, with log-loss, Brier, AUC, ECE, the
  number of clipped passes and the size of the classifier (SPEC 7.5: mixtures 2 q + 1;
  logistic regression coefficients + intercept; boosting 2 x split nodes + leaves + 1;
  the constant forecast 1);
- ``paired_within_budget``: each other family minus the reference family of the same
  budget, every input;
- ``paired_vs_references``: every mixture minus each reference, and the boosting minus
  the logistic regression, every input;
- ``face_validity`` (stage ``final`` of Phase 6B only): the players with the most and the
  fewest completions above model expectation. A sanity look, not a result. The names
  come from the raw event files of a few matches of the split; on a locked split each of
  these reads is a row of the access log, and only the names of the listed players are
  kept.

Phase 6D (SPEC 7.5, every table labelled "post hoc, not part of H1"): the table of the
inputs, the post hoc table CYL - GMM4 of the log-loss, the seed spread of the CYL - IND
gaps, and the player tables of the completion above model expectation (position groups,
calibration by group and competition, split-half reliability, rank intervals, the
position-adjusted top 10). The tables of Phase 6B are written again with the size
column; ``check_unchanged`` refuses to write them when a number of the earlier file
changed.

From the record of the label shuffle (stage ``nc2``): the table ``nc2``, one row per
model and input, with the AUC of the first permutation against permuted and against
true validation labels and the summary over the replicates.

A paired difference is "model minus reference". Log-loss and Brier: the mean over the
passes of the difference of the per-pass values, with the match bootstrap of SPEC
section 6 (``cylmix.stats.paired_bootstrap``). AUC: the difference of the two AUC, both
computed again on the same drawn matches in each resample, percentile interval
(``cylmix.decision.xpass_metrics``). All comparisons of one split share the resampled
matches. Log-loss and Brier are losses (a negative difference favours the model); the
AUC is higher for the better forecaster. The ECE is reported as a level only.
"""

import json
import logging
from collections.abc import Callable, Collection, Iterator, Mapping, Sequence
from dataclasses import dataclass
from io import StringIO
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cylmix.data.download import events_source, local_path
from cylmix.data.load import LOCKED_SPLITS, check_splits
from cylmix.data.parse import read_json_gz
from cylmix.decision import xpass_metrics
from cylmix.decision.destination import DONE, StageError, read_json, write_json
from cylmix.decision.xpass import INPUT_KINDS, INPUT_LABELS
from cylmix.decision.xpass_eval import (
    FLOOR,
    MIXTURE,
    REFERENCE,
    Job,
    Scored,
    log_access,
    reference_entry,
)
from cylmix.decision.xpass_references import (
    BOOSTING,
    LOGISTIC,
    REFERENCES,
    load_reference,
    reference_size,
)
from cylmix.main_report import tex_count, tex_number, tex_small, tex_tabular, tex_text
from cylmix.main_tables import ABOVE, BELOW, interval_position
from cylmix.params import n_params
from cylmix.stats import paired_bootstrap

logger = logging.getLogger(__name__)

LOWER = "lower is better"
HIGHER = "higher is better"
DIRECTION: dict[str, str] = {"log_loss": LOWER, "brier": LOWER, "auc": HIGHER}
PAIRED_METRICS: tuple[str, ...] = tuple(DIRECTION)
LEVEL_COLUMNS: list[str] = ["log_loss", "brier", "auc", "ece"]
METRIC_COLUMNS: list[str] = [
    "input",
    "budget",
    "q_budget",
    "kind",
    "family",
    "forecaster",
    "K",
    "q",
    "q_classifier",
    "size",
    "n",
    "n_matches",
    *LEVEL_COLUMNS,
    "n_clipped",
    "n_nonfinite",
    "min_probability",
    "max_probability",
    "fit_notes",
]
PAIRED_COLUMNS: list[str] = [
    "comparison",
    "input",
    "budget",
    "model",
    "reference",
    "metric",
    "direction",
    "model_value",
    "reference_value",
    "difference",
    "lower",
    "upper",
    "interval",
    "favours",
    "n",
    "n_matches",
    "model_size",
    "reference_size",
]
FACE_COLUMNS: list[str] = [
    "group",
    "rank",
    "player_id",
    "player",
    "n_passes",
    "completion_rate",
    "above_expected_per_100",
    "reference_above_expected_per_100",
]
WITHIN_BUDGET = "family minus the reference family of the same budget"
VS_REFERENCES = "forecaster minus a reference classifier"
MODEL_WINS, REFERENCE_WINS, NEITHER = "model", "reference", "neither"
NC2_COLUMNS: list[str] = [
    "model",
    "input",
    "size",
    "auc_permuted_validation_r0",
    "auc_true_r0",
    "n_replicates",
    "auc_mean",
    "auc_sd",
    "auc_min",
    "auc_max",
    "n_auc_above_half",
    "t_quantile",
    "auc_lower",
    "auc_upper",
    "interval_contains_half",
    "log_loss_difference_mean",
    "log_loss_difference_sd",
    "log_loss_difference_lower",
    "log_loss_difference_upper",
    "missing_replicates",
]
HIGHEST, LOWEST = "highest", "lowest"
TEX_NAMES: dict[str, str] = {"log_loss": "log-loss", "brier": "Brier", "auc": "AUC", "ece": "ECE"}
FACE_CAPTION = (
    "Sanity look, not a result: completion above model expectation per 100 passes "
    "= 100 x mean(completed - P(complete)) over the passes of a player."
)
POST_HOC = "post hoc, not part of H1"
# The size of the constant forecast P = pi_1: one number.
FLOOR_SIZE = 1
SIZE_NOTE = (
    "Size (SPEC 7.5): mixtures 2 q + 1 (two class densities and the prior); logistic "
    "regression: coefficients + intercept; boosting: 2 x split nodes + leaves + 1, "
    "counted from the saved model; constant forecast: 1."
)
INPUT_TEXT: dict[str, str] = {
    "full": "full input (s, ell, theta)",
    "prepass": "start + direction input (s, theta)",
    "start": "start-only input (s)",
}


def favours(metric: str, lower: float, upper: float) -> str:
    """Who the interval of "model minus reference" favours, by the direction of the metric."""
    position = interval_position(lower, upper)
    if position not in (ABOVE, BELOW):
        return NEITHER
    model_is_lower = position == BELOW
    return MODEL_WINS if model_is_lower == (DIRECTION[metric] == LOWER) else REFERENCE_WINS


# ----- levels --------------------------------------------------------------------------


def reference_sizes(job: Job, inputs: Sequence[str]) -> dict[tuple[str, str], dict[str, Any]]:
    """Size records of the saved references of ``inputs`` (SPEC 7.5), key (name, input)."""
    out = {}
    for input in inputs:
        for name in REFERENCES:
            file = job.reference_file(name, input)
            if not file.exists():
                continue
            entry = reference_entry(job, name, input)
            out[(name, input)] = {
                **reference_size(load_reference(file, entry["estimator_sha256"])),
                "file": job.shown(file),
                "sha256": entry["estimator_sha256"],
            }
    return out


def forecaster_sizes(job: Job, inputs: Sequence[str]) -> dict[tuple[str, str], int]:
    """Size of each forecaster and input (SPEC 7.5): mixtures 2 q + 1, references counted
    from the saved models, the constant forecast 1."""
    references = reference_sizes(job, inputs)
    out: dict[tuple[str, str], int] = {}
    for forecaster in job.forecasters():
        for input in inputs:
            if forecaster.kind == MIXTURE and forecaster.q is not None:
                out[(forecaster.name, input)] = 2 * forecaster.q + 1
            elif forecaster.kind == FLOOR:
                out[(forecaster.name, input)] = FLOOR_SIZE
            elif forecaster.kind == REFERENCE and (forecaster.name, input) in references:
                out[(forecaster.name, input)] = int(references[(forecaster.name, input)]["size"])
    return out


def metrics_table(
    job: Job, scored: Scored, input: str, sizes: Mapping[tuple[str, str], int] | None = None
) -> pd.DataFrame:
    """One row per forecaster that has a forecast of ``input``, in the order of the job.

    ``q`` is the number of free parameters of one class density and ``q_classifier`` =
    2 q + 1 the number of the classifier (two densities and the prior). ``size`` is the
    size of SPEC 7.5 for every forecaster (``forecaster_sizes``).
    """
    sizes = forecaster_sizes(job, [input]) if sizes is None else sizes
    rows = []
    for forecaster in job.forecasters():
        summary = scored.summaries.get((forecaster.name, input))
        if summary is None:
            continue
        rows.append(
            {
                **summary,
                "K": forecaster.K,
                "q_classifier": None if forecaster.q is None else 2 * forecaster.q + 1,
                "size": sizes.get((forecaster.name, input)),
                "fit_notes": "; ".join(summary["fit_notes"]),
            }
        )
    table = pd.DataFrame(rows, columns=METRIC_COLUMNS)
    return table.astype(
        {column: "Int64" for column in ("q_budget", "K", "q", "q_classifier", "size")}
    )


def metrics_latex(table: pd.DataFrame, decimals: int, notes: Sequence[str]) -> str:
    """The metric levels as a ``booktabs`` tabular: floor and references, then the budgets."""
    header = ["Budget", "Forecaster", "$K$", "$q$", "Size"]
    header += [TEX_NAMES[column] for column in LEVEL_COLUMNS] + ["clipped"]
    groups = []
    keys = table["budget"].map(lambda budget: "" if pd.isna(budget) else str(budget))
    for _, rows in table.groupby(keys, sort=False):
        group = []
        for _, row in rows.iterrows():
            cells = ["" if pd.isna(row["budget"]) else tex_text(row["budget"])]
            cells += [tex_text(row["forecaster"]), tex_count(row["K"]), tex_count(row["q"])]
            cells += [tex_count(row["size"])]
            cells += [
                tex_small(row[c]) if c == "ece" else tex_number(row[c], decimals)
                for c in LEVEL_COLUMNS
            ]
            cells += [tex_count(row["n_clipped"])]
            group.append(cells)
        groups.append(group)
    return tex_tabular("ll" + "r" * (len(header) - 2), header, groups, notes)


# ----- paired differences --------------------------------------------------------------


def within_budget_pairs(
    job: Job, scored: Scored, inputs: Sequence[str] = INPUT_KINDS
) -> list[tuple[str, str, str, str]]:
    """(input, budget, model, reference): the other families against the reference family."""
    reference_family = job.controls.reference_family
    mixtures = job.mixtures()
    pairs = []
    for input in inputs:
        for budget in job.budget_names():
            members = [m for m in mixtures if m.budget == budget]
            reference = next((m for m in members if m.family == reference_family), None)
            if reference is None or (reference.name, input) not in scored.probability:
                continue
            pairs += [
                (input, budget, m.name, reference.name)
                for m in members
                if m.family != reference_family and (m.name, input) in scored.probability
            ]
    return pairs


def reference_pairs(
    job: Job, scored: Scored, inputs: Sequence[str] = INPUT_KINDS
) -> list[tuple[str, str, str, str]]:
    """(input, budget, model, reference): mixtures against both references, and the two."""
    pairs = []
    for input in inputs:
        for reference in REFERENCES:
            if (reference, input) not in scored.probability:
                continue
            pairs += [
                (input, m.budget or "", m.name, reference)
                for m in job.mixtures()
                if (m.name, input) in scored.probability
            ]
        if all((name, input) in scored.probability for name in REFERENCES):
            pairs.append((input, "", BOOSTING, LOGISTIC))
    return pairs


class PairedValues:
    """Per-pass values and AUC replicates of the forecasts, computed when first asked."""

    def __init__(self, scored: Scored, draws: xpass_metrics.MatchDraws) -> None:
        self.scored = scored
        self.draws = draws
        self.y = scored.y
        self._auc: dict[tuple[str, str], tuple[float, np.ndarray]] = {}

    def values(self, key: tuple[str, str], metric: str) -> np.ndarray:
        p = self.scored.probability[key]
        if metric == "log_loss":
            return xpass_metrics.log_loss_values(p, self.y)
        return xpass_metrics.squared_error_values(p, self.y)

    def auc(self, key: tuple[str, str]) -> tuple[float, np.ndarray]:
        if key not in self._auc:
            self._auc[key] = xpass_metrics.bootstrap_auc(
                self.scored.probability[key], self.y, self.draws
            )
        return self._auc[key]


def paired_table(
    scored: Scored,
    pairs: Sequence[tuple[str, str, str, str]],
    comparison: str,
    values: PairedValues,
    *,
    master_seed: int,
    seed_keys: Sequence[int],
    n_resamples: int,
    level: float,
    sizes: Mapping[tuple[str, str], int] | None = None,
) -> pd.DataFrame:
    """Paired differences with match-bootstrap intervals, one row per pair and metric.

    ``sizes`` (``forecaster_sizes``) fills the columns ``model_size`` and
    ``reference_size``.
    """
    sizes = sizes or {}
    ids = scored.ids
    match_ids, competition_ids = ids["match_id"].to_numpy(), ids["competition_id"].to_numpy()
    rows = []
    for input, budget, model, reference in pairs:
        ours, theirs = (model, input), (reference, input)
        for metric in PAIRED_METRICS:
            if metric == "auc":
                (auc_ours, replicates_ours), (auc_theirs, replicates_theirs) = (
                    values.auc(ours),
                    values.auc(theirs),
                )
                model_value, reference_value = auc_ours, auc_theirs
                difference = auc_ours - auc_theirs
                lower, upper = xpass_metrics.percentile_interval(
                    replicates_ours - replicates_theirs, level
                )
            else:
                a, b = values.values(ours, metric), values.values(theirs, metric)
                interval = paired_bootstrap(
                    a,
                    b,
                    match_ids,
                    competition_ids,
                    master_seed=master_seed,
                    seed_keys=seed_keys,
                    n_resamples=n_resamples,
                    level=level,
                )
                model_value, reference_value = float(a.mean()), float(b.mean())
                difference, lower, upper = interval.mean_difference, interval.lower, interval.upper
            rows.append(
                {
                    "comparison": comparison,
                    "input": input,
                    "budget": budget,
                    "model": model,
                    "reference": reference,
                    "metric": metric,
                    "direction": DIRECTION[metric],
                    "model_value": model_value,
                    "reference_value": reference_value,
                    "difference": difference,
                    "lower": lower,
                    "upper": upper,
                    "interval": interval_position(lower, upper),
                    "favours": favours(metric, lower, upper),
                    "n": int(len(ids)),
                    "n_matches": values.draws.n_matches,
                    "model_size": sizes.get(ours),
                    "reference_size": sizes.get(theirs),
                }
            )
    table = pd.DataFrame(rows, columns=PAIRED_COLUMNS)
    return table.astype({"model_size": "Int64", "reference_size": "Int64"})


def paired_latex(table: pd.DataFrame, decimals: int, notes: Sequence[str]) -> str:
    """Paired differences as ``difference [lower, upper]`` cells, one column per metric."""
    header = ["Input", "Budget", "Model", "Reference", "Sizes"]
    header += [f"$\\Delta$ {TEX_NAMES[metric]}" for metric in PAIRED_METRICS]
    groups = []
    for _, rows in table.groupby(["input", "reference"], sort=False):
        group = []
        for (input, budget, model, reference), cells in rows.groupby(
            ["input", "budget", "model", "reference"], sort=False
        ):
            by_metric = cells.set_index("metric")
            line = [
                tex_text(INPUT_LABELS.get(input, input)),
                tex_text(budget),
                tex_text(model),
                tex_text(reference),
            ]
            first = cells.iloc[0]
            line.append(f"{tex_count(first['model_size'])} / {tex_count(first['reference_size'])}")
            for metric in PAIRED_METRICS:
                numbers = [
                    tex_number(by_metric.loc[metric, column], decimals)
                    for column in ("difference", "lower", "upper")
                ]
                line.append(f"{numbers[0]} [{numbers[1]}, {numbers[2]}]")
            group.append(line)
        groups.append(group)
    return tex_tabular("lllll" + "r" * len(PAIRED_METRICS), header, groups, notes)


# ----- the tables of a split -----------------------------------------------------------


# Columns that name a row of a table of Phase 6B: the check of the unchanged numbers
# compares the rows with the same key.
TABLE_KEYS: dict[str, list[str]] = {
    "metrics": ["input", "forecaster"],
    "paired": ["comparison", "input", "budget", "model", "reference", "metric"],
}


def _row_keys(table: pd.DataFrame, key: Sequence[str]) -> pd.Series:
    """One text per row from the columns ``key``; a missing value is an empty text."""
    cells = [table[column].map(lambda v: "" if pd.isna(v) else str(v)) for column in key]
    return pd.Series(["|".join(parts) for parts in zip(*cells, strict=True)], index=table.index)


def unchanged_check(old_file: Path, new_table: pd.DataFrame, key: Sequence[str]) -> dict[str, Any]:
    """Compare a table with the earlier file of the same name, row by row on ``key``.

    Every row and column of the earlier file must be in the new table with the same
    value (a number read back from both CSV texts, so the check is exact; NaN equals
    NaN). New rows and new columns are allowed. ``ok`` is None without an earlier file.
    """
    if not old_file.exists():
        return {"file": str(old_file), "ok": None, "note": "no earlier file"}
    old = pd.read_csv(old_file, keep_default_na=True)
    new = pd.read_csv(StringIO(new_table.to_csv(index=False)), keep_default_na=True)
    missing_columns = sorted(set(old.columns) - set(new.columns))
    old_keys, new_keys = _row_keys(old, key), _row_keys(new, key)
    if old_keys.duplicated().any() or new_keys.duplicated().any():
        raise StageError(f"the key {list(key)} does not name one row of {old_file}")
    position = pd.Series(np.arange(len(new)), index=new_keys.to_numpy())
    missing_rows = sorted(set(old_keys) - set(new_keys))
    common = [k for k in old_keys if k in position.index]
    rows_new = new.iloc[position.loc[common].to_numpy()].reset_index(drop=True)
    rows_old = old.set_index(old_keys.to_numpy()).loc[common].reset_index(drop=True)
    changed: list[str] = []
    largest = 0.0
    for column in [c for c in old.columns if c in new.columns]:
        a, b = rows_old[column], rows_new[column]
        if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
            x, y = a.to_numpy(dtype=float), b.to_numpy(dtype=float)
            same = (x == y) | (np.isnan(x) & np.isnan(y))
            if (~same).any():
                changed.append(column)
            both = np.isfinite(x) & np.isfinite(y)
            if both.any():
                largest = max(largest, float(np.abs(x[both] - y[both]).max()))
        elif not (_row_keys(rows_old, [column]) == _row_keys(rows_new, [column])).all():
            changed.append(column)
    return {
        "file": str(old_file),
        "ok": not (missing_columns or missing_rows or changed),
        "rows_compared": len(common),
        "columns_compared": len([c for c in old.columns if c in new.columns]),
        "largest_absolute_difference": largest,
        "changed_columns": changed,
        "missing_rows": missing_rows,
        "missing_columns": missing_columns,
    }


def write_tables(
    job: Job,
    split: str,
    scored: Scored,
    inputs: Sequence[str] = INPUT_KINDS,
    check_unchanged: bool = False,
) -> list[Path]:
    """Write the level tables and the paired tables of ``split`` (CSV and LaTeX).

    ``inputs``: the inputs of the tables (Phase 6B: full and start + direction; Phase 6D
    adds start only). With ``check_unchanged`` a table is compared with its earlier file
    before anything is written (``unchanged_check``), and a changed number of an earlier
    row raises ``StageError``.
    """
    if not scored.probability:
        raise StageError(f"no forecast of the split {split}: run the stage 'predict' first")
    ids = scored.ids
    seed_keys = (job.controls.seed_keys[split],)
    bootstrap = {
        "master_seed": job.master_seed,
        "seed_keys": seed_keys,
        "n_resamples": int(job.bootstrap["n_resamples"]),
        "level": float(job.bootstrap["interval_level"]),
    }
    draws = xpass_metrics.draw_matches(
        ids["match_id"].to_numpy(),
        ids["competition_id"].to_numpy(),
        master_seed=bootstrap["master_seed"],
        seed_keys=seed_keys,
        n_resamples=bootstrap["n_resamples"],
    )
    sizes = forecaster_sizes(job, inputs)
    values = PairedValues(scored, draws)
    within = within_budget_pairs(job, scored, inputs)
    against = reference_pairs(job, scored, inputs)
    tables = {
        **{f"metrics_{input}": metrics_table(job, scored, input, sizes) for input in inputs},
        "paired_within_budget": paired_table(
            scored, within, WITHIN_BUDGET, values, **bootstrap, sizes=sizes
        ),
        "paired_vs_references": paired_table(
            scored, against, VS_REFERENCES, values, **bootstrap, sizes=sizes
        ),
    }

    n, n_matches = int(len(ids)), int(ids["match_id"].nunique())
    smoke = "SMOKE RUN on a subsample of the rows: a test of the code, not a result. "
    passes_note = (
        smoke if job.smoke else ""
    ) + f"Split {split}: {n} passes of {n_matches} matches."
    post_hoc_note = (
        f"The size column and the start-only input are {POST_HOC} (SPEC 7.5)."
        if any(input not in INPUT_KINDS for input in inputs) or check_unchanged
        else None
    )
    level_notes = [
        "Completion forecasts P(complete | x) (SPEC 7.3). " + passes_note,
        "Lower is better: log-loss, Brier, ECE (15 equal-mass bins). Higher is better: AUC.",
        "prior: the constant forecast P = training completion rate (the floor). "
        "logistic, boosting: reference classifiers; they are tuned on the validation "
        "passes, so their validation metrics are optimistic.",
        "q: free parameters of one class density; the classifier has 2 q + 1. "
        "clipped: passes whose probability was outside [1e-12, 1 - 1e-12].",
        SIZE_NOTE,
        *([post_hoc_note] if post_hoc_note else []),
    ]
    level_text = f"{100 * bootstrap['level']:g}%"
    paired_notes = [
        passes_note,
        "Cells: difference [lower, upper], "
        f"{level_text} match-bootstrap interval, B = {bootstrap['n_resamples']}, "
        f"seed keys {list(seed_keys)}. AUC: both AUC computed again in each resample.",
        "Lower is better for log-loss and Brier: a negative difference favours the model. "
        "Higher is better for AUC: a positive difference favours the model.",
        "Sizes: model / reference. " + SIZE_NOTE,
        *([post_hoc_note] if post_hoc_note else []),
    ]
    decimals, small = job.controls.mean_decimals, job.controls.difference_decimals
    latex = {
        **{
            f"metrics_{input}": metrics_latex(
                tables[f"metrics_{input}"],
                decimals,
                [
                    f"Input: {INPUT_TEXT[input]}."
                    + (f" {POST_HOC}." if input not in INPUT_KINDS else ""),
                    *level_notes,
                ],
            )
            for input in inputs
        },
        "paired_within_budget": paired_latex(
            tables["paired_within_budget"],
            small,
            [f"Differences: {WITHIN_BUDGET} ({job.controls.reference_family}).", *paired_notes],
        ),
        "paired_vs_references": paired_latex(
            tables["paired_vs_references"],
            small,
            [f"Differences: {VS_REFERENCES}.", *paired_notes],
        ),
    }

    out = job.path("tables") / split
    checks = {}
    if check_unchanged:
        for stem, table in tables.items():
            kind = "metrics" if stem.startswith("metrics_") else "paired"
            checks[stem] = unchanged_check(out / f"{stem}.csv", table, TABLE_KEYS[kind])
            checks[stem]["file"] = job.shown(out / f"{stem}.csv")
        changed = {stem: check for stem, check in checks.items() if check["ok"] is False}
        if changed:
            raise StageError(
                "refused: a number of an earlier table would change: "
                + "; ".join(
                    f"{stem}: columns {c['changed_columns']}, rows lost {c['missing_rows'][:3]}, "
                    f"columns lost {c['missing_columns']}"
                    for stem, c in changed.items()
                )
            )
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for stem, table in tables.items():
        table.to_csv(out / f"{stem}.csv", index=False)
        (out / f"{stem}.tex").write_text(latex[stem])
        files += [out / f"{stem}.csv", out / f"{stem}.tex"]
    scored_names = sorted({name for name, _ in scored.probability})
    record = {
        "split": split,
        "n": n,
        "n_matches": n_matches,
        "inputs": list(inputs),
        "input_labels": {input: INPUT_LABELS[input] for input in inputs},
        "forecasters": scored_names,
        "states": scored.states,
        "not_scored": {label: state for label, state in scored.states.items() if state != DONE},
        "allowed_missing": sorted(job.allowed_missing),
        "reference_family": job.controls.reference_family,
        "bootstrap": {
            **bootstrap,
            "seed_keys": list(seed_keys),
            "stream": "bootstrap",
            "seed_entropy": draws.seed_entropy,
            "seed_spawn_key": list(draws.seed_spawn_key),
        },
        "direction": DIRECTION,
        "difference": "model minus reference",
        "ece_bins": job.controls.ece_bins,
        "size_rule": SIZE_NOTE,
        "reference_sizes": [
            {"reference": name, "input": input, **record}
            for (name, input), record in reference_sizes(job, inputs).items()
        ],
        "unchanged_check": checks
        or "not done: the tables of Phase 6B are written without the comparison",
        "tables": [job.shown(file) for file in files],
        **job.provenance(),
    }
    write_json(out / "metadata.json", record)
    return [*files, out / "metadata.json"]


# ----- players -------------------------------------------------------------------------


def face_validity_table(
    ids: pd.DataFrame,
    probability: np.ndarray,
    reference_probability: np.ndarray,
    min_passes: int,
    n_listed: int,
) -> pd.DataFrame:
    """Completion above model expectation per 100 passes: the highest and lowest players.

    For a player with n passes: ``100 * mean(completed - P)``, with the forecast of the
    model and with the one of the reference. Players with at least ``min_passes``
    passes, sorted by the value of the model; the ``n_listed`` highest and the
    ``n_listed`` lowest (fewer if there are not enough players; no player is in both).
    """
    frame = pd.DataFrame(
        {
            "player_id": ids["player_id"].to_numpy(),
            "completed": ids["completed"].to_numpy(dtype=float),
            "above": ids["completed"].to_numpy(dtype=float) - probability,
            "reference_above": ids["completed"].to_numpy(dtype=float) - reference_probability,
        }
    ).dropna(subset=["player_id"])
    players = frame.groupby("player_id").agg(
        n_passes=("completed", "size"),
        completion_rate=("completed", "mean"),
        above_expected_per_100=("above", "mean"),
        reference_above_expected_per_100=("reference_above", "mean"),
    )
    players = players[players["n_passes"] >= min_passes].reset_index()
    for column in ("above_expected_per_100", "reference_above_expected_per_100"):
        players[column] = 100.0 * players[column]
    # The player id breaks a tie, so the order does not depend on the row order.
    players = players.sort_values(
        ["above_expected_per_100", "player_id"], ascending=[False, True], kind="stable"
    ).reset_index(drop=True)
    n_high = min(n_listed, -(-len(players) // 2))
    n_low = min(n_listed, len(players) - n_high)
    high = players.iloc[:n_high].assign(group=HIGHEST, rank=np.arange(1, n_high + 1))
    low = players.iloc[len(players) - n_low :].iloc[::-1]
    low = low.assign(group=LOWEST, rank=np.arange(1, n_low + 1))
    table = pd.concat([high, low], ignore_index=True)
    table["player"] = None
    table["player_id"] = table["player_id"].astype("int64")
    return table[FACE_COLUMNS]


def name_matches(ids: pd.DataFrame, listed: Collection[int]) -> dict[int, int]:
    """One match of the split for each listed player, in as few matches as a greedy choice gives.

    Each step takes the match in which the most players that have no match yet made a
    pass (the smaller match id on a tie). So the event files of these matches, and of
    no other match, are read for the names.
    """
    wanted = {int(player_id) for player_id in listed}
    rows = ids[ids["player_id"].isin(wanted)]
    played: dict[int, set[int]] = {}
    for match_id, player_id in zip(rows["match_id"], rows["player_id"], strict=True):
        played.setdefault(int(match_id), set()).add(int(player_id))
    left = wanted & set().union(*played.values())
    chosen: dict[int, int] = {}
    while left:
        match_id = min(played, key=lambda match: (-len(played[match] & left), match))
        for player_id in played[match_id] & left:
            chosen[player_id] = match_id
        left -= played[match_id]
    return chosen


def player_names(
    raw_dir: Path,
    matches: Mapping[int, int],
    before_read: Callable[[Path, set[int]], None] | None = None,
) -> dict[int, str]:
    """Names of the players of ``matches`` (player id -> one match id of the player).

    Read from the stored event file of that match; no other file is opened, and only
    the names of these players are kept. A player whose file or name is not found is
    left out. ``before_read`` is called with the file and the players that are looked
    up in it before each file is opened.
    """
    by_match: dict[int, set[int]] = {}
    for player_id, match_id in matches.items():
        by_match.setdefault(int(match_id), set()).add(int(player_id))
    names: dict[int, str] = {}
    for match_id, wanted in sorted(by_match.items()):
        path = raw_dir / local_path(events_source(match_id))
        if not path.exists():
            continue
        if before_read is not None:
            before_read(path, wanted)
        for event in read_json_gz(path):
            player = event.get("player")
            if player is not None and player["id"] in wanted:
                names[int(player["id"])] = str(player["name"])
                if wanted <= names.keys():
                    break
    return names


def face_validity_latex(
    table: pd.DataFrame, notes: Sequence[str], model: str, reference: str
) -> str:
    header = ["", "Player", "Passes", "Completion rate", tex_text(model), tex_text(reference)]
    # The columns of the two forecasters: completion above model expectation per 100.
    groups = []
    for _, rows in table.groupby("group", sort=False):
        group = []
        for _, row in rows.iterrows():
            name = row["player"] if isinstance(row["player"], str) else f"player {row['player_id']}"
            group.append(
                [
                    f"{tex_text(row['group'])} {int(row['rank'])}",
                    tex_text(name),
                    tex_count(row["n_passes"]),
                    tex_number(row["completion_rate"], 3),
                    tex_number(row["above_expected_per_100"], 2),
                    tex_number(row["reference_above_expected_per_100"], 2),
                ]
            )
        groups.append(group)
    return tex_tabular("llrrrr", header, groups, notes)


def write_face_validity(job: Job, split: str, scored: Scored) -> list[Path]:
    """Write the table of the players of ``split`` (CSV, LaTeX and a record).

    The names of the listed players are read from the raw event files of the matches of
    ``name_matches``. A locked split needs the final stage, and each read gets a row in
    the access log before the file is opened (SPEC section 2).
    """
    check_splits([split], allow_locked=job.final)
    locked = split in LOCKED_SPLITS
    settings = job.controls.face_validity
    input = str(settings["input"])
    model = next(
        (
            m.name
            for m in job.mixtures()
            if m.family == settings["family"] and m.budget == settings["budget"]
        ),
        None,
    )
    reference = str(settings["reference"])
    for name in (model, reference):
        if name is None or (name, input) not in scored.probability:
            raise StageError(f"the table of the players needs the forecast of {name} ({input})")
    ids = scored.ids
    table = face_validity_table(
        ids,
        scored.probability[(model, input)],
        scored.probability[(reference, input)],
        int(settings["min_passes"]),
        int(settings["n_listed"]),
    )
    out = job.path("tables") / split
    files = [out / "face_validity.csv", out / "face_validity.tex", out / "face_validity.json"]
    event_files: list[str] = []

    def before_read(path: Path, wanted: set[int]) -> None:
        event_files.append(job.shown(path))
        if locked:
            # No pass of the event file is kept, so the row counts no passes.
            note = f"names of {len(wanted)} listed players only, from {job.shown(path)}"
            log_access(job, split, 0, files[0], [], note)

    names = player_names(job.path("raw"), name_matches(ids, set(table["player_id"])), before_read)
    table["player"] = table["player_id"].map(names).astype(object)
    table["player"] = table["player"].where(table["player"].notna(), None)
    n_named = int(table["player"].notna().sum())
    n_eligible = int((ids.groupby("player_id").size() >= int(settings["min_passes"])).sum())
    notes = [
        f"Caption: {FACE_CAPTION}",
        f"Split {split}, {input} input. Players with at least {settings['min_passes']} passes "
        f"of the split ({n_eligible} players); the {settings['n_listed']} highest and lowest "
        f"by {model}. Columns {model} and {reference}: completion above model expectation per 100 "
        "passes with the forecast of each.",
        "Names from the event files of the source."
        if n_named == len(table)
        else f"Names from the event files of the source; {len(table) - n_named} players "
        "without a name are shown by their id.",
    ]
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(files[0], index=False)
    files[1].write_text(face_validity_latex(table, notes, model, reference))
    write_json(
        files[2],
        {
            "caption": FACE_CAPTION,
            "split": split,
            "input": input,
            "model": model,
            "reference": reference,
            "min_passes": int(settings["min_passes"]),
            "n_listed": int(settings["n_listed"]),
            "n_players_eligible": n_eligible,
            "n_passes_without_player": int(ids["player_id"].isna().sum()),
            "n_players_named": n_named,
            "names_from": job.shown(job.path("raw")),
            "names_rule": "one event file per match of name_matches; only the names of the "
            "listed players are kept; on a locked split each read is a row of the access log",
            "event_files_read": event_files,
            "tables": [job.shown(file) for file in files[:2]],
            **job.provenance(),
        },
    )
    return files


# ----- label shuffle -------------------------------------------------------------------


def nc2_table(record: Mapping[str, Any]) -> pd.DataFrame:
    """One row per model and input of the record of the label shuffle (``nc2.json``).

    ``auc_permuted_validation_r0``: check (a). ``auc_true_r0``: the first permutation
    against the true labels. The other columns summarize the replicates against the
    true labels: mean, standard deviation (divisor n - 1), range, the number of
    replicates with an AUC above 0.5 and the t interval of the mean; the same for
    "log-loss minus the log-loss of the constant forecast". ``size``: 2 q + 1 of the
    classifier (SPEC 7.5).
    """
    rows = []
    for entry in record["models"]:
        true = entry["true_labels"]
        auc, loss = true["auc"], true["log_loss_minus_prior"]
        family, K = str(entry["model"]).rsplit("-", 1)
        rows.append(
            {
                "model": entry["model"],
                "input": entry["input"],
                "size": 2 * n_params(family, int(K)) + 1,
                "auc_permuted_validation_r0": entry["permuted_validation"]["auc"],
                "auc_true_r0": entry["first_form"]["auc"],
                "n_replicates": true["n_replicates"],
                "auc_mean": auc["mean"],
                "auc_sd": auc["sd"],
                "auc_min": auc["min"],
                "auc_max": auc["max"],
                "n_auc_above_half": auc["n_above"],
                "t_quantile": auc["t_quantile"],
                "auc_lower": auc["lower"],
                "auc_upper": auc["upper"],
                "interval_contains_half": auc["contains_centre"],
                "log_loss_difference_mean": loss["mean"],
                "log_loss_difference_sd": loss["sd"],
                "log_loss_difference_lower": loss["lower"],
                "log_loss_difference_upper": loss["upper"],
                "missing_replicates": " ".join(str(r) for r in true["missing_replicates"]),
            }
        )
    return pd.DataFrame(rows, columns=NC2_COLUMNS)


def nc2_latex(table: pd.DataFrame, decimals: int, notes: Sequence[str]) -> str:
    """The table of the label shuffle as a ``booktabs`` tabular, one group per model."""
    header = ["Model", "Input", "Size", "AUC perm.", "AUC true", "mean", "$s$", "min", "max"]
    header += ["$>0.5$", "$t$ interval", "$\\Delta$ log-loss"]
    groups = []
    for _, rows in table.groupby("model", sort=False):
        group = []
        for _, row in rows.iterrows():
            cells = [tex_text(row["model"]), tex_text(INPUT_LABELS.get(row["input"], row["input"]))]
            cells += [tex_count(row["size"])]
            cells += [
                tex_number(row[column], decimals)
                for column in (
                    "auc_permuted_validation_r0",
                    "auc_true_r0",
                    "auc_mean",
                    "auc_sd",
                    "auc_min",
                    "auc_max",
                )
            ]
            cells += [f"{tex_count(row['n_auc_above_half'])}/{tex_count(row['n_replicates'])}"]
            lower, upper = (tex_number(row[c], decimals) for c in ("auc_lower", "auc_upper"))
            cells += [f"[{lower}, {upper}]", tex_small(row["log_loss_difference_mean"])]
            group.append(cells)
        groups.append(group)
    return tex_tabular("ll" + "r" * (len(header) - 2), header, groups, notes)


def write_nc2_table(job: Job, record: Mapping[str, Any]) -> list[Path]:
    """Write the table of the label shuffle (CSV and LaTeX) from its record."""
    table = nc2_table(record)
    low, high = record["auc_range"]
    planned = int(record["replicates"]["planned"])
    smoke = "SMOKE RUN on a subsample of the rows: a test of the code, not a result. "
    notes = [
        (smoke if job.smoke else "")
        + "Label shuffle NC2 (SPEC 7.3 and 8): class fits on permuted training labels, "
        f"scored on the {record['n']} passes of the split {record['split']}.",
        "AUC perm.: first permutation, AUC against one permutation of the validation "
        f"labels; the gate is the range [{low:g}, {high:g}]. AUC true: the same forecast "
        "against the true labels.",
        f"mean, s, min, max: AUC against the true labels over {planned} permutations of "
        "the training labels (s with the divisor n - 1). >0.5: permutations with an AUC "
        f"above 0.5. t interval: mean +- t s / sqrt(n), level {record['interval_level']:g}; "
        "it must contain 0.5.",
        "Delta log-loss: mean over the permutations of the log-loss minus the log-loss of "
        "the constant forecast (training completion rate).",
        "Inputs: full (s, ell, theta) and start + direction (s, theta). Size: 2 q + 1 of "
        f"the classifier (SPEC 7.5; the size column is {POST_HOC}).",
    ]
    if record["check_b"]["missing"]:
        notes.append(f"Replicates without a forecast: {record['check_b']['missing']}.")
    out = job.path("tables")
    out.mkdir(parents=True, exist_ok=True)
    files = [out / "nc2.csv", out / "nc2.tex"]
    table.to_csv(files[0], index=False)
    files[1].write_text(nc2_latex(table, job.controls.mean_decimals, notes))
    return files


# ----- Phase 6D: inputs, post hoc CYL - GMM4, seed spread (SPEC 7.5) -------------------

INPUT_ROWS: dict[str, dict[str, Any]] = {
    "start": {
        "quantities": "s_x, s_y",
        "known_before_the_pass": "yes",
        "derived_from_recorded_end_point": "no",
    },
    "prepass": {
        "quantities": "s_x, s_y, theta",
        "known_before_the_pass": "no",
        "derived_from_recorded_end_point": "yes (theta = direction from the start to the end)",
    },
    "full": {
        "quantities": "s_x, s_y, ell, theta",
        "known_before_the_pass": "no",
        "derived_from_recorded_end_point": "yes (ell = log length and theta = direction from "
        "the start to the end)",
    },
}
POPULATION_NOTE = (
    "The population filter r >= 1 m (SPEC section 2) uses the recorded end point for "
    "every input: the passes that are scored are the same for the three inputs."
)
SEED_COLUMNS_FIXED: list[str] = [
    "budget",
    "q_budget",
    "input",
    "input_label",
    "model",
    "reference",
]


def _bootstrap_settings(job: Job, split: str) -> dict[str, Any]:
    return {
        "master_seed": job.master_seed,
        "seed_keys": (job.controls.seed_keys[split],),
        "n_resamples": int(job.bootstrap["n_resamples"]),
        "level": float(job.bootstrap["interval_level"]),
    }


def _write_frame(
    table: pd.DataFrame, latex: str, record: Mapping[str, Any], stem: Path, job: Job
) -> list[Path]:
    """CSV, LaTeX and a JSON record (seed, config and commit) of one table."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    files = [stem.with_suffix(".csv"), stem.with_suffix(".tex"), stem.with_suffix(".json")]
    table.to_csv(files[0], index=False)
    files[1].write_text(latex)
    write_json(
        files[2],
        {**record, "tables": [job.shown(file) for file in files[:2]], **job.provenance()},
    )
    return files


def write_inputs_table(job: Job) -> list[Path]:
    """The three inputs of the completion forecast (SPEC 7.5, "Table of inputs")."""
    from cylmix.decision.xpass_references import PASS_COLUMNS

    rows = [
        {
            "input": input,
            "input_label": INPUT_LABELS[input],
            **INPUT_ROWS[input],
            "columns_read": ", ".join(PASS_COLUMNS[input]),
            "population_filter": "r >= 1 m, from the recorded end point",
        }
        for input in ("start", "prepass", "full")
    ]
    table = pd.DataFrame(rows)
    header = ["Input", "Quantities", "Known before the pass", "From the recorded end point"]
    groups = [
        [
            [
                tex_text(row["input_label"]),
                tex_text(row["quantities"]),
                tex_text(row["known_before_the_pass"]),
                tex_text(row["derived_from_recorded_end_point"].split(" (")[0]),
            ]
            for row in rows
        ]
    ]
    notes = [
        f"Inputs of the completion forecast ({POST_HOC}, SPEC 7.5).",
        "theta: direction of the pass, ell: log length; both come from the recorded end "
        "point of the pass.",
        POPULATION_NOTE,
    ]
    latex = tex_tabular("llll", header, groups, notes)
    record = {"label": POST_HOC, "note": POPULATION_NOTE, "rows": rows}
    return _write_frame(table, latex, record, job.path("tables") / "inputs", job)


def _mixture_at(job: Job, family: str, budget: str) -> Any:
    return next((m for m in job.mixtures() if m.family == family and m.budget == budget), None)


def posthoc_table(job: Job, split: str, scored: Scored) -> pd.DataFrame:
    """CYL minus GMM4 at equal budget on the per-pass log-loss, every input (SPEC 7.5).

    Paired match bootstrap of SPEC section 6 with the seed key of the split of Phase 6B;
    budgets without both forecasts (GMM4-38 has no class fit) are left out.
    """
    settings = job.controls.phase6d["posthoc"]
    bootstrap = _bootstrap_settings(job, split)
    sizes = forecaster_sizes(job, [input for input in INPUT_LABELS])
    ids, y = scored.ids, scored.y
    rows = []
    for input in INPUT_LABELS:
        for budget in settings["budgets"]:
            model = _mixture_at(job, settings["model_family"], budget)
            reference = _mixture_at(job, settings["reference_family"], budget)
            if model is None or reference is None:
                continue
            keys = (model.name, input), (reference.name, input)
            if not all(key in scored.probability for key in keys):
                continue
            a, b = (xpass_metrics.log_loss_values(scored.probability[key], y) for key in keys)
            interval = paired_bootstrap(
                a, b, ids["match_id"].to_numpy(), ids["competition_id"].to_numpy(), **bootstrap
            )
            rows.append(
                {
                    "label": POST_HOC,
                    "split": split,
                    "input": input,
                    "input_label": INPUT_LABELS[input],
                    "budget": budget,
                    "model": model.name,
                    "reference": reference.name,
                    "q_model": model.q,
                    "q_reference": reference.q,
                    "model_size": sizes.get(keys[0]),
                    "reference_size": sizes.get(keys[1]),
                    "metric": "log_loss",
                    "model_value": float(a.mean()),
                    "reference_value": float(b.mean()),
                    "difference": interval.mean_difference,
                    "lower": interval.lower,
                    "upper": interval.upper,
                    "interval": interval_position(interval.lower, interval.upper),
                    "favours": favours("log_loss", interval.lower, interval.upper),
                    "n": int(len(ids)),
                    "n_matches": int(ids["match_id"].nunique()),
                }
            )
    return pd.DataFrame(rows)


def write_posthoc_table(job: Job, split: str, scored: Scored) -> list[Path]:
    """``results/tables/posthoc/<split>/xpass_cyl_minus_gmm4`` (CSV, LaTeX, record)."""
    settings = job.controls.phase6d["posthoc"]
    table = posthoc_table(job, split, scored)
    bootstrap = _bootstrap_settings(job, split)
    groups = []
    for _, rows in table.groupby("input", sort=False):
        groups.append(
            [
                [
                    tex_text(row["input_label"]),
                    tex_text(row["budget"]),
                    tex_text(row["model"]),
                    tex_text(row["reference"]),
                    f"{tex_count(row['q_model'])} / {tex_count(row['q_reference'])}",
                    tex_number(row["model_value"], job.controls.mean_decimals),
                    tex_number(row["reference_value"], job.controls.mean_decimals),
                    f"{tex_number(row['difference'], job.controls.difference_decimals)} "
                    f"[{tex_number(row['lower'], job.controls.difference_decimals)}, "
                    f"{tex_number(row['upper'], job.controls.difference_decimals)}]",
                ]
                for _, row in rows.iterrows()
            ]
        )
    header = ["Input", "Budget", "Model", "Reference", "$q$", "log-loss", "log-loss ref."]
    header += ["$\\Delta$ log-loss"]
    level = f"{100 * bootstrap['level']:g}%"
    notes = [
        f"Completion forecast, CYL minus GMM4 at equal budget ({POST_HOC}, SPEC 7.5). "
        f"Split {split}: {int(scored.ids.shape[0])} passes.",
        "Log-loss, lower is better: a negative difference favours CYL. Cells: difference "
        f"[lower, upper], {level} match-bootstrap interval, B = {bootstrap['n_resamples']}, "
        f"seed keys {list(bootstrap['seed_keys'])} (the keys of Phase 6B).",
        "GMM4 at B4 (K = 38) has no class fit (amendment 9). q: free parameters of one "
        "class density; GMM4 matches the budget within 5%.",
    ]
    latex = tex_tabular("llll" + "r" * 4, header, groups, notes)
    record = {
        "label": POST_HOC,
        "split": split,
        "difference": "CYL minus GMM4, per-pass log-loss",
        "budgets": list(settings["budgets"]),
        "bootstrap": {
            **bootstrap,
            "seed_keys": list(bootstrap["seed_keys"]),
            "stream": "bootstrap",
        },
        "source": "saved forecasts of the split; no model is scored again",
    }
    stem = job.root / str(settings["folder"]) / split / "xpass_cyl_minus_gmm4"
    return _write_frame(table, latex, record, stem, job)


def seed_spread_rows(
    job: Job,
    split: str,
    scored: Scored,
    seed_probability: Mapping[tuple[str, str, int], np.ndarray],
) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    """Rows of the seed spread (SPEC 7.5) for the budgets with every fit; the others.

    For each budget and input: the log-loss of the main fit (r = 0) and of each seed
    replicate of the two families, the 9 gaps model fit a minus reference fit b, their
    min, max and range, and "stable across seeds" (all gaps of one sign; a gap of 0 has
    no sign). Beside it, not combined with it: the match-bootstrap interval of the gap
    of the two main fits.
    """
    settings = job.controls.phase6d["seeds"]
    replicates = [0, *(int(r) for r in settings["replicates"])]
    model_family, reference_family = settings["model_family"], settings["reference_family"]
    bootstrap = _bootstrap_settings(job, split)
    ids, y = scored.ids, scored.y
    rows, incomplete = [], {}
    for budget in [b for b in job.budget_names() if b in settings["budgets"]]:
        model = _mixture_at(job, model_family, budget)
        reference = _mixture_at(job, reference_family, budget)
        if model is None or reference is None:
            continue
        for input in INPUT_LABELS:

            def forecast(name: str, r: int, input: str = input) -> np.ndarray | None:
                if r == 0:
                    return scored.probability.get((name, input))
                return seed_probability.get((name, input, r))

            fits = {
                (m.name, r): forecast(m.name, r) for m in (model, reference) for r in replicates
            }
            absent = [f"{name} r{r}" for (name, r), p in fits.items() if p is None]
            if absent:
                incomplete.setdefault(budget, [])
                incomplete[budget] += [f"{label} ({input})" for label in absent]
                continue
            loss = {key: xpass_metrics.log_loss(p, y) for key, p in fits.items()}
            row: dict[str, Any] = {
                "budget": budget,
                "q_budget": model.q_budget,
                "input": input,
                "input_label": INPUT_LABELS[input],
                "model": model.name,
                "reference": reference.name,
            }
            for family, member in ((reference_family, reference), (model_family, model)):
                for r in replicates:
                    row[f"log_loss_{family}_r{r}"] = loss[(member.name, r)]
            gaps = []
            for a in replicates:
                for b in replicates:
                    gap = loss[(model.name, a)] - loss[(reference.name, b)]
                    row[f"gap_{model_family}_r{a}_{reference_family}_r{b}"] = gap
                    gaps.append(gap)
            gaps_array = np.asarray(gaps)
            main = paired_bootstrap(
                xpass_metrics.log_loss_values(fits[(model.name, 0)], y),
                xpass_metrics.log_loss_values(fits[(reference.name, 0)], y),
                ids["match_id"].to_numpy(),
                ids["competition_id"].to_numpy(),
                **bootstrap,
            )
            row.update(
                {
                    "n_gaps": int(gaps_array.size),
                    "n_gaps_negative": int((gaps_array < 0).sum()),
                    "n_gaps_positive": int((gaps_array > 0).sum()),
                    "gap_min": float(gaps_array.min()),
                    "gap_max": float(gaps_array.max()),
                    "gap_range": float(gaps_array.max() - gaps_array.min()),
                    "stable_across_seeds": bool((gaps_array < 0).all() or (gaps_array > 0).all()),
                    "main_gap": main.mean_difference,
                    "main_lower": main.lower,
                    "main_upper": main.upper,
                    "main_interval": interval_position(main.lower, main.upper),
                    "n": int(len(ids)),
                    "n_matches": int(ids["match_id"].nunique()),
                }
            )
            rows.append(row)
    if not rows:
        return pd.DataFrame(columns=SEED_COLUMNS_FIXED), incomplete
    return pd.DataFrame(rows), incomplete


def write_seed_spread(
    job: Job,
    split: str,
    scored: Scored,
    seed_probability: Mapping[tuple[str, str, int], np.ndarray],
    required: bool,
) -> list[Path]:
    """``results/tables/xpass/<split>/seed_spread`` (CSV, LaTeX, record).

    ``required`` (the final stage): a missing replicate raises ``StageError``. Else the
    budgets with a missing fit are reported in the record and left out of the table.
    """
    settings = job.controls.phase6d["seeds"]
    table, incomplete = seed_spread_rows(job, split, scored, seed_probability)
    if required and incomplete:
        raise StageError(f"seed replicates are missing on {split}: {incomplete}")
    for budget, labels in incomplete.items():
        logger.warning("seed spread on %s: budget %s left out, missing %s", split, budget, labels)
    bootstrap = _bootstrap_settings(job, split)
    model_family, reference_family = settings["model_family"], settings["reference_family"]
    groups = []
    for _, rows in table.groupby("budget", sort=False) if len(table) else []:
        groups.append(
            [
                [
                    tex_text(row["budget"]),
                    tex_text(row["input_label"]),
                    f"{tex_number(row['gap_min'], 4)} to {tex_number(row['gap_max'], 4)}",
                    tex_number(row["gap_range"], 4),
                    f"{int(row['n_gaps_negative'])}/{int(row['n_gaps'])}",
                    "yes" if row["stable_across_seeds"] else "no",
                    f"{tex_number(row['main_gap'], 4)} [{tex_number(row['main_lower'], 4)}, "
                    f"{tex_number(row['main_upper'], 4)}]",
                ]
                for _, row in rows.iterrows()
            ]
        )
    header = ["Budget", "Input", "9 gaps (min to max)", "Range", "$<0$", "Stable"]
    header += ["Main pair, match interval"]
    level = f"{100 * bootstrap['level']:g}%"
    notes = [
        f"Seed spread of the completion forecast, {model_family} minus {reference_family} "
        f"log-loss ({POST_HOC}, SPEC 7.5). Split {split}.",
        f"Fit uncertainty: 3 {model_family} fits x 3 {reference_family} fits (the main fit "
        f"r = 0 and the seed replicates r = {settings['replicates']}), 9 gaps; stable across "
        "seeds when all 9 have the same sign (rule fixed before any result).",
        f"Match uncertainty, beside it and never combined with it: {level} match-bootstrap "
        f"interval of the main pair, B = {bootstrap['n_resamples']}, seed keys "
        f"{list(bootstrap['seed_keys'])}.",
        *([f"Budgets left out, replicates not there: {sorted(incomplete)}."] if incomplete else []),
    ]
    latex = tex_tabular("ll" + "r" * 5, header, groups, notes)
    record = {
        "label": POST_HOC,
        "split": split,
        "replicates": [0, *settings["replicates"]],
        "replicate_rule": "r = 0: the main class fits; r >= 1: stream keys "
        f"({settings['stream']}, class name, r)",
        "stable_rule": "all 9 gaps (3 model fits x 3 reference fits) have the same sign",
        "budgets_complete": sorted(set(table["budget"])) if len(table) else [],
        "missing": incomplete,
        "bootstrap": {
            **bootstrap,
            "seed_keys": list(bootstrap["seed_keys"]),
            "stream": "bootstrap",
        },
        "uncertainties": "match (bootstrap interval of the main pair) and fit (range of the 9 "
        "gaps) are reported side by side and never combined",
    }
    return _write_frame(table, latex, record, job.path("tables") / split / "seed_spread", job)


# ----- Phase 6D: completion above model expectation of players (SPEC 7.5) --------------

PLAYER_WORDS = (
    "completion above model expectation per 100 passes = 100 x mean(completed - "
    "P(complete)) over the passes of a player"
)
CALIBRATION_GROUPINGS = ("all", "position group", "competition")
SCORE_LIST, ADJUSTED_LIST = "score", "position-adjusted"


def player_settings(job: Job) -> dict[str, Any]:
    return dict(job.controls.phase6d["players"])


def player_forecasters(job: Job) -> tuple[str, list[str]]:
    """The model of the player score and the forecasters of the calibration table."""
    settings = player_settings(job)
    names = []
    for family in settings["calibration_families"]:
        model = _mixture_at(job, family, settings["budget"])
        if model is None:
            raise StageError(f"no model {family} at the budget {settings['budget']}")
        names.append(model.name)
    score = _mixture_at(job, settings["score_family"], settings["budget"])
    if score is None or score.name not in names:
        raise StageError("the model of the player score must be one of the calibration models")
    return score.name, [*names, str(settings["reference"])]


def calibration_table(
    group: np.ndarray,
    competition: np.ndarray,
    y: np.ndarray,
    forecasts: Mapping[str, np.ndarray],
    draws: xpass_metrics.MatchDraws,
    level: float,
) -> pd.DataFrame:
    """n, mean P, mean y and gap x 100 = 100 (mean y - mean P) with its match interval.

    One row per forecaster and group: all passes, each position group of the passes and
    each competition. The interval is the percentile interval of the replicates
    ``100 R_b`` of ``xpass_metrics.ratio_replicates`` on the draws of the whole split.
    """
    y = np.asarray(y, dtype=float)
    subsets: list[tuple[str, str, np.ndarray]] = [("all", "all", np.ones(y.size, dtype=bool))]
    for name in [*xpass_metrics.POSITION_GROUPS, xpass_metrics.UNMAPPED]:
        rows = group == name
        if rows.any():
            subsets.append(("position group", name or "unmapped", rows))
    for value in sorted(np.unique(competition)):
        subsets.append(("competition", str(value), competition == value))
    out = []
    for forecaster, p in forecasts.items():
        residual = y - p
        for grouping, name, rows in subsets:
            sums, counts = xpass_metrics.match_sums(
                residual, rows, draws.match_of_row, draws.n_matches
            )
            replicates = 100.0 * xpass_metrics.ratio_replicates(sums, counts, draws.counts)
            if np.isnan(replicates).any():
                raise StageError(f"a resample has no pass of the group {name}")
            lower, upper = xpass_metrics.percentile_interval(replicates, level)
            out.append(
                {
                    "forecaster": forecaster,
                    "grouping": grouping,
                    "group": name,
                    "n": int(rows.sum()),
                    "n_matches": int((counts > 0).sum()),
                    "mean_probability": float(p[rows].mean()),
                    "mean_outcome": float(y[rows].mean()),
                    "gap_per_100": float(100.0 * residual[rows].mean()),
                    "lower": lower,
                    "upper": upper,
                    "interval": interval_position(lower, upper),
                }
            )
    return pd.DataFrame(out)


def player_scores(ids: pd.DataFrame, residual: np.ndarray, eligible: Sequence[int]) -> pd.Series:
    """Score of each eligible player: 100 x mean(y - P) over the passes of the player."""
    frame = pd.DataFrame({"player_id": ids["player_id"].to_numpy(), "residual": residual})
    frame = frame[frame["player_id"].isin(eligible)]
    return 100.0 * frame.groupby("player_id")["residual"].mean().reindex(eligible)


def split_half_table(
    ids: pd.DataFrame,
    match_date: np.ndarray,
    residuals: Mapping[str, np.ndarray],
    eligible: Sequence[int],
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Split-half reliability of the score of each forecaster, and the half scores.

    The matches of each eligible player are sorted by (date, match id) and alternated
    into two halves (``xpass_metrics.split_halves``). A player with one match has no
    second half and is left out (counted in ``n_players_one_match``).
    """
    rows = ids["player_id"].isin(eligible).to_numpy()
    half = xpass_metrics.split_halves(
        ids.loc[rows, "player_id"].to_numpy(),
        ids.loc[rows, "match_id"].to_numpy(),
        np.asarray(match_date)[rows],
    )
    out, halves = [], []
    for forecaster, residual in residuals.items():
        frame = pd.DataFrame(
            {
                "player_id": ids.loc[rows, "player_id"].to_numpy(),
                "half": half,
                "residual": residual[rows],
            }
        )
        scores = 100.0 * frame.groupby(["player_id", "half"])["residual"].mean().unstack()
        scores = scores.reindex(index=list(eligible), columns=[0, 1])
        both = scores.dropna()
        out.append(
            {
                "forecaster": forecaster,
                **xpass_metrics.half_correlations(both[0].to_numpy(), both[1].to_numpy()),
                "n_players_one_match": int(len(scores) - len(both)),
                "n_passes_half_0": int((half == 0).sum()),
                "n_passes_half_1": int((half == 1).sum()),
            }
        )
        halves.append(both.rename(columns={0: "half_0", 1: "half_1"}).assign(forecaster=forecaster))
    return pd.DataFrame(out), pd.concat(halves).reset_index()


def rank_intervals(
    ids: pd.DataFrame,
    residual: np.ndarray,
    eligible: Sequence[int],
    draws: xpass_metrics.MatchDraws,
    level: float,
) -> pd.DataFrame:
    """Rank of each eligible player in each resample of the matches; its interval.

    The score of player i in resample b is ``100 R_b`` on the passes of the player
    (``xpass_metrics.ratio_replicates``); rank 1 is the highest score among the eligible
    players, and a player without a pass in a resample is ranked last.
    """
    position = {int(player): i for i, player in enumerate(eligible)}
    rows = ids["player_id"].isin(eligible).to_numpy()
    player_index = np.array([position[int(p)] for p in ids.loc[rows, "player_id"]], dtype=int)
    matches = draws.match_of_row[rows]
    shape = (len(eligible), draws.n_matches)
    sums = np.zeros(shape)
    counts = np.zeros(shape)
    np.add.at(sums, (player_index, matches), residual[rows])
    np.add.at(counts, (player_index, matches), 1.0)
    scores = 100.0 * xpass_metrics.ratio_replicates(sums, counts, draws.counts)
    ranks = xpass_metrics.descending_ranks(scores)
    tail = 0.5 * (1.0 - level)
    lower, upper = np.quantile(ranks, [tail, 1.0 - tail], axis=0)
    return pd.DataFrame(
        {
            "player_id": list(eligible),
            "rank_lower": lower,
            "rank_upper": upper,
            "rank_median": np.median(ranks, axis=0),
            "n_resamples_without_pass": np.isnan(scores).sum(axis=0),
        }
    )


def _top(frame: pd.DataFrame, column: str, n: int) -> pd.DataFrame:
    # The player id breaks a tie, so the order does not depend on the row order.
    ordered = frame.sort_values([column, "player_id"], ascending=[False, True], kind="stable")
    return ordered.head(n).reset_index(drop=True)


def players_latex_top(table: pd.DataFrame, notes: Sequence[str], level: float) -> str:
    header = ["", "Player", "Group", "Passes", "Score", "Group mean", "Adjusted"]
    header += [f"{100 * level:g}\\% rank interval"]
    groups = []
    for _, rows in table.groupby("list", sort=False):
        group = []
        for _, row in rows.iterrows():
            name = row["player"] if isinstance(row["player"], str) else f"player {row['player_id']}"
            interval = (
                f"[{row['rank_lower']:g}, {row['rank_upper']:g}]"
                if pd.notna(row["rank_lower"])
                else "--"
            )
            group.append(
                [
                    f"{tex_text(row['list'])} {int(row['rank'])}",
                    tex_text(name),
                    tex_text(row["group"]),
                    tex_count(row["n_passes"]),
                    tex_number(row["score_per_100"], 2),
                    tex_number(row["group_mean_per_100"], 2),
                    tex_number(row["adjusted_per_100"], 2),
                    interval,
                ]
            )
        groups.append(group)
    return tex_tabular("lll" + "r" * 5, header, groups, notes)


def write_players(job: Job, split: str, scored: Scored) -> list[Path]:
    """The player tables of ``split`` (SPEC 7.5, "Player table"), with a record.

    Reads the columns ``position`` and ``match_date`` of the passes of the split (on a
    locked split a row of the access log) and, for the names of the listed players, the
    event files of a few matches (on a locked split one row of the access log per file).
    """
    from cylmix.decision.xpass_eval import EVENT_ID, read_passes, training_prior

    check_splits([split], allow_locked=job.final)
    locked = split in LOCKED_SPLITS
    settings = player_settings(job)
    input = str(settings["input"])
    score_model, calibration = player_forecasters(job)
    for name in calibration:
        if (name, input) not in scored.probability:
            raise StageError(f"the player tables need the forecast of {name} ({input})")
    out = job.path("tables") / split
    stems = {
        "calibration": out / "players_calibration",
        "reliability": out / "players_reliability",
        "top": out / "players_top10",
    }
    ids = scored.ids
    extra = read_passes(
        job, split, [EVENT_ID, "position", "match_date"], stems["calibration"], locked
    )
    if not extra[EVENT_ID].equals(ids[EVENT_ID]):
        raise StageError(f"the passes of {split} are not in the order of the saved id table")
    y = scored.y.astype(float)
    pass_group = xpass_metrics.position_groups(extra["position"])
    group_counts = {
        (g or "unmapped"): int((pass_group == g).sum())
        for g in [*xpass_metrics.POSITION_GROUPS, xpass_metrics.UNMAPPED]
    }
    forecasts = {name: scored.probability[(name, input)] for name in calibration}
    residuals = {name: y - p for name, p in forecasts.items()}
    bootstrap = _bootstrap_settings(job, split)
    match_ids, competitions = ids["match_id"].to_numpy(), ids["competition_id"].to_numpy()
    draws = xpass_metrics.draw_matches(
        match_ids,
        competitions,
        master_seed=bootstrap["master_seed"],
        seed_keys=bootstrap["seed_keys"],
        n_resamples=bootstrap["n_resamples"],
    )
    calibration_frame = calibration_table(
        pass_group, competitions, y, forecasts, draws, bootstrap["level"]
    )

    # Eligible players: at least min_passes passes of the split.
    min_passes = int(settings["min_passes"])
    known = ids["player_id"].notna().to_numpy()
    passes_per_player = ids.loc[known].groupby("player_id").size()
    eligible = sorted(int(p) for p in passes_per_player[passes_per_player >= min_passes].index)
    if len(eligible) < 2 * int(settings["n_listed"]):
        raise StageError(f"only {len(eligible)} players have {min_passes} passes of {split}")
    reliability, halves = split_half_table(ids, extra["match_date"].to_numpy(), residuals, eligible)
    scores = {name: player_scores(ids, residuals[name], eligible) for name in calibration}
    reference = str(settings["reference"])
    agreement = float(
        pd.Series(scores[score_model]).corr(pd.Series(scores[reference]), method="spearman")
    )
    reliability = pd.concat(
        [
            reliability.assign(check="split-half"),
            pd.DataFrame(
                [
                    {
                        "forecaster": f"{score_model} vs {reference}",
                        "n_players": len(eligible),
                        "spearman": agreement,
                        "check": "agreement of the player scores",
                    }
                ]
            ),
        ],
        ignore_index=True,
    )

    # Position-adjusted score: minus the mean of the player's group over all its passes.
    groups_of_players = xpass_metrics.player_groups(
        ids.loc[known, "player_id"].to_numpy(), pass_group[known]
    ).reindex(eligible)
    group_mean = {
        g: float(100.0 * residuals[score_model][pass_group == g].mean())
        for g in xpass_metrics.POSITION_GROUPS
        if (pass_group == g).any()
    }
    players = pd.DataFrame(
        {
            "player_id": eligible,
            "group": groups_of_players.to_numpy(),
            "n_passes": passes_per_player.reindex(eligible).to_numpy(),
            "n_matches": ids.loc[known]
            .groupby("player_id")["match_id"]
            .nunique()
            .reindex(eligible)
            .to_numpy(),
            "completion_rate": pd.Series(y[known], index=ids.loc[known, "player_id"])
            .groupby(level=0)
            .mean()
            .reindex(eligible)
            .to_numpy(),
            "score_per_100": scores[score_model].to_numpy(),
            "reference_score_per_100": scores[reference].to_numpy(),
        }
    )
    players["group_mean_per_100"] = players["group"].map(group_mean)
    players["adjusted_per_100"] = players["score_per_100"] - players["group_mean_per_100"]
    players["score_rank"] = (
        players["score_per_100"].rank(ascending=False, method="first").astype(int)
    )
    n_listed = int(settings["n_listed"])
    rank_draws = xpass_metrics.draw_matches(
        match_ids,
        competitions,
        master_seed=bootstrap["master_seed"],
        seed_keys=bootstrap["seed_keys"],
        n_resamples=int(settings["rank_resamples"]),
    )
    ranks = rank_intervals(
        ids, residuals[score_model], eligible, rank_draws, float(settings["rank_level"])
    )
    top = _top(players, "score_per_100", n_listed).merge(ranks, on="player_id", how="left")
    adjusted = _top(players, "adjusted_per_100", n_listed)
    overlap = sorted(set(top["player_id"]) & set(adjusted["player_id"]))
    top_table = pd.concat(
        [
            top.assign(list=SCORE_LIST, rank=np.arange(1, len(top) + 1)),
            adjusted.assign(list=ADJUSTED_LIST, rank=np.arange(1, len(adjusted) + 1)),
        ],
        ignore_index=True,
    )
    top_table["in_both_lists"] = top_table["player_id"].isin(overlap)

    # The top 10 of the table of Phase 6B (stage final): the same rule and model.
    old_file = out / "face_validity.csv"
    old_agrees = None
    if old_file.exists():
        old = pd.read_csv(old_file)
        old_top = old.loc[old["group"] == HIGHEST, "player_id"].astype(int).tolist()
        old_agrees = old_top == top["player_id"].astype(int).tolist()

    event_files: list[str] = []

    def before_read(path: Path, wanted: set[int]) -> None:
        event_files.append(job.shown(path))
        if locked:
            note = f"names of {len(wanted)} listed players only, from {job.shown(path)}"
            log_access(job, split, 0, stems["top"].with_suffix(".csv"), [], note)

    listed = set(top_table["player_id"].astype(int))
    names = player_names(job.path("raw"), name_matches(ids, listed), before_read)
    top_table["player"] = top_table["player_id"].map(names).astype(object)
    top_table["player"] = top_table["player"].where(top_table["player"].notna(), None)
    top_columns = [
        "list",
        "rank",
        "player_id",
        "player",
        "group",
        "n_passes",
        "n_matches",
        "completion_rate",
        "score_per_100",
        "group_mean_per_100",
        "adjusted_per_100",
        "score_rank",
        "reference_score_per_100",
        "rank_lower",
        "rank_median",
        "rank_upper",
        "n_resamples_without_pass",
        "in_both_lists",
    ]
    top_table = top_table[top_columns]

    prior = training_prior(job)
    completion_rate = float(y.mean())
    shift = completion_rate - prior
    level = f"{100 * bootstrap['level']:g}%"
    common = [
        f"Completion above model expectation ({POST_HOC}, SPEC 7.5): {PLAYER_WORDS}. "
        f"Split {split}, {input} input, {len(ids)} passes.",
        f"Shift: completion rate of the split {completion_rate:.4f} minus the training rate "
        f"pi_1 = {prior:.4f} is {shift:+.4f}.",
    ]
    calibration_notes = [
        *common,
        "Gap x 100 = 100 (mean y - mean P) on the passes of the group; "
        f"{level} match-bootstrap interval, B = {bootstrap['n_resamples']}, seed keys "
        f"{list(bootstrap['seed_keys'])}. Position group of a pass from its position: "
        "Goalkeeper GK; a name with Back DEF; a name with Midfield MID; others FWD.",
        f"Passes per group: {group_counts} (sum {sum(group_counts.values())}, split {len(ids)}).",
    ]
    calibration_groups = []
    for _, rows in calibration_frame.groupby("forecaster", sort=False):
        calibration_groups.append(
            [
                [
                    tex_text(row["forecaster"]),
                    tex_text(row["grouping"]),
                    tex_text(row["group"]),
                    tex_count(row["n"]),
                    tex_number(row["mean_probability"], 4),
                    tex_number(row["mean_outcome"], 4),
                    f"{tex_number(row['gap_per_100'], 2)} [{tex_number(row['lower'], 2)}, "
                    f"{tex_number(row['upper'], 2)}]",
                ]
                for _, row in rows.iterrows()
            ]
        )
    calibration_latex = tex_tabular(
        "lll" + "r" * 4,
        ["Forecaster", "Grouping", "Group", "$n$", "mean $P$", "mean $y$", "Gap $\\times$ 100"],
        calibration_groups,
        calibration_notes,
    )
    reliability_notes = [
        *common,
        f"Players with at least {min_passes} passes of the split ({len(eligible)}). Split-half: "
        "the matches of a player sorted by date and alternated into two halves; Pearson and "
        "Spearman correlation of the two half scores over the players; Spearman-Brown "
        "2 r / (1 + r).",
        f"Agreement: Spearman correlation of the scores of {score_model} and {reference}.",
    ]
    reliability_latex = tex_tabular(
        "lrrrr",
        ["Forecaster", "Players", "Pearson", "Spearman", "Spearman-Brown"],
        [
            [
                [
                    tex_text(row["forecaster"]),
                    tex_count(row["n_players"]),
                    tex_number(row.get("pearson"), 3),
                    tex_number(row["spearman"], 3),
                    tex_number(row.get("spearman_brown_pearson"), 3),
                ]
                for _, row in reliability.iterrows()
            ]
        ],
        reliability_notes,
    )
    top_notes = [
        *common,
        f"Players with at least {min_passes} passes of the split ({len(eligible)}). Score: "
        f"{score_model}. Adjusted: score minus the mean of the passes of the player's group "
        "(the most frequent group of the player's passes).",
        f"Rank interval: {100 * float(settings['rank_level']):g}% interval of the rank over "
        f"{int(settings['rank_resamples'])} match-bootstrap resamples (seed keys "
        f"{list(bootstrap['seed_keys'])}), for the top {n_listed} by score.",
        f"Overlap of the two top {n_listed} lists: {len(overlap)} players.",
    ]
    record = {
        "label": POST_HOC,
        "split": split,
        "input": input,
        "score_model": score_model,
        "calibration_forecasters": calibration,
        "reference": reference,
        "min_passes": min_passes,
        "n_listed": n_listed,
        "n_passes": int(len(ids)),
        "n_passes_without_player": int((~known).sum()),
        "pass_group_counts": group_counts,
        "pass_group_counts_sum": int(sum(group_counts.values())),
        "n_unmapped": group_counts["unmapped"],
        "player_group_counts": {
            g: int((groups_of_players == g).sum()) for g in xpass_metrics.POSITION_GROUPS
        },
        "n_players_eligible": len(eligible),
        "group_mean_per_100": group_mean,
        "completion_rate": completion_rate,
        "prior_completed": prior,
        "shift": shift,
        "shift_rule": "completion rate of the split minus pi_1 of the training passes",
        "spearman_score_model_vs_reference": agreement,
        "overlap": {
            "n": len(overlap),
            "player_ids": overlap,
            "rule": f"top {n_listed} by score and top {n_listed} by position-adjusted score",
        },
        "old_top_10_table": job.shown(old_file) if old_file.exists() else None,
        "old_top_10_agrees": old_agrees,
        "bootstrap": {
            **bootstrap,
            "seed_keys": list(bootstrap["seed_keys"]),
            "stream": "bootstrap",
        },
        "rank_resamples": int(settings["rank_resamples"]),
        "rank_level": float(settings["rank_level"]),
        "event_files_read": event_files,
        "words": PLAYER_WORDS,
    }
    files = _write_frame(calibration_frame, calibration_latex, record, stems["calibration"], job)
    files += _write_frame(reliability, reliability_latex, record, stems["reliability"], job)
    files += _write_frame(
        top_table,
        players_latex_top(top_table, top_notes, float(settings["rank_level"])),
        record,
        stems["top"],
        job,
    )
    halves_file = out / "players_split_half.csv"
    halves.to_csv(halves_file, index=False)
    return [*files, halves_file]


def rewrite_face_validity_latex(job: Job, split: str) -> list[Path]:
    """The LaTeX table of the players of Phase 6B again, from its CSV, with the words of
    SPEC 7.5 ("completion above model expectation"). No number and no file is read
    besides the saved table and its record."""
    out = job.path("tables") / split
    table_file, record_file = out / "face_validity.csv", out / "face_validity.json"
    if not (table_file.exists() and record_file.exists()):
        return []
    table = pd.read_csv(table_file)
    table["player"] = table["player"].where(table["player"].notna(), None)
    record = read_json(record_file)
    model, reference = record["model"], record["reference"]
    n_named = int(table["player"].notna().sum())
    notes = [
        f"Caption: {FACE_CAPTION}",
        f"Split {split}, {record['input']} input. Players with at least {record['min_passes']} "
        f"passes of the split ({record['n_players_eligible']} players); the "
        f"{record['n_listed']} highest and lowest by {model}. Columns {model} and "
        f"{reference}: completion above model expectation per 100 passes with the forecast "
        "of each.",
        "Names from the event files of the source."
        if n_named == len(table)
        else f"Names from the event files of the source; {len(table) - n_named} players "
        "without a name are shown by their id.",
    ]
    file = out / "face_validity.tex"
    file.write_text(face_validity_latex(table, notes, model, reference))
    return [file]


# ----- the reader words of SPEC 7.5 in the saved records ---------------------------------

# Old reader words and their replacements (SPEC 7.5, words). The longer phrase comes first
# so that the plural of the old caption becomes the singular of the new one.
OLD_WORDS: tuple[tuple[str, str], ...] = (
    ("completions above expected", "completion above model expectation"),
    ("above expected", "above model expectation"),
    ("Pre-pass", "Start + direction"),
    ("pre-pass", "start + direction"),
    ("xT forecast", "predicted endpoint value"),
)
# A string is reader-facing when the nearest key above it names a caption or a label.
READER_KEYS = ("caption", "label")


def new_words(text: str) -> str:
    """``text`` with the reader words of SPEC 7.5 in place of the old ones."""
    for old, new in OLD_WORDS:
        text = text.replace(old, new)
    return text


def render_json(content: Any) -> str:
    """The text that ``write_json`` writes for ``content``."""
    return json.dumps(content, indent=1, allow_nan=False) + "\n"


def _reader_strings(
    content: Any, path: tuple[Any, ...] = (), reader: bool = False
) -> Iterator[tuple[tuple[Any, ...], str]]:
    if isinstance(content, str):
        if reader:
            yield path, content
    elif isinstance(content, dict):
        for key, value in content.items():
            named = isinstance(key, str) and any(word in key.lower() for word in READER_KEYS)
            yield from _reader_strings(value, (*path, key), reader or named)
    elif isinstance(content, list):
        for index, value in enumerate(content):
            yield from _reader_strings(value, (*path, index), reader)


def _put(content: Any, path: tuple[Any, ...], value: str) -> None:
    for key in path[:-1]:
        content = content[key]
    content[path[-1]] = value


@dataclass(frozen=True)
class Rewording:
    """The new text of one saved JSON record whose captions or labels have old words."""

    file: Path
    old_text: str
    new_text: str
    changes: tuple[tuple[tuple[Any, ...], str, str], ...]


def plan_rewording(file: Path) -> Rewording | None:
    """The record ``file`` with new reader words, or ``None`` when it has no old word.

    Only strings under a caption or label key change. Words only: the new text with the
    old strings put back must be the old file byte for byte, so every other field keeps
    its bytes. A record not in the form of ``write_json`` is refused (``StageError``),
    because then that could not hold.
    """
    old_text = file.read_text()
    content = json.loads(old_text)
    changes = tuple(
        (path, text, new_words(text))
        for path, text in list(_reader_strings(content))
        if new_words(text) != text
    )
    if not changes:
        return None
    if render_json(content) != old_text:
        raise StageError(f"{file}: not in the form of write_json; its words are not changed")
    for path, _, new in changes:
        _put(content, path, new)
    new_text = render_json(content)
    check = json.loads(new_text)
    for path, old, _ in changes:
        _put(check, path, old)
    if render_json(check) != old_text:
        raise StageError(f"{file}: a field besides the captions and labels would change")
    return Rewording(file=file, old_text=old_text, new_text=new_text, changes=changes)


def reworded_records(folders: Sequence[Path]) -> list[Rewording]:
    """The new texts of every saved JSON record under ``folders`` with old reader words."""
    files = sorted(
        {file for folder in folders if folder.exists() for file in folder.rglob("*.json")}
    )
    return [plan for file in files if (plan := plan_rewording(file)) is not None]


def rewrite_records(job: Job, plans: Sequence[Rewording]) -> list[dict[str, str]]:
    """Write the new texts; one row per changed string (file, field, old, new) for the
    record of the stage. A file changed since its plan is refused before any write."""
    for plan in plans:
        if plan.file.read_text() != plan.old_text:
            raise StageError(f"{plan.file}: changed after its new words were planned")
    rows = []
    for plan in plans:
        plan.file.write_text(plan.new_text)
        rows += [
            {
                "file": job.shown(plan.file),
                "field": "/".join(map(str, path)),
                "old": old,
                "new": new,
            }
            for path, old, new in plan.changes
        ]
    return rows
