"""Read the results of the main experiment and write its tables, figures and H1 files.

Inputs, for each model of ``configs/budgets.yaml``: the model file and its fit report
(``<models>/<name>.json``, ``<name>.fit.json``), the per-pass score table of the split
(``<scores>/<name>__<split>.parquet``) and its summary (``<summaries>/<name>__<split>.json``).
The table of passes is never read here: every number comes from these files.

Outputs of one split, all in ``<tables>/<split>/`` and ``<figures>/<split>/``:

- ``table1_budgets``: per budget and family, the conditioned scores and the differences
  to IND of the same budget with match-bootstrap intervals.
- ``tableS1_budgets_raw``: the same layout for the raw scores.
- ``table2_equal_k``: CYL-K minus IND-K.
- ``table3_external`` (only with the split of the verdict): short form of Table 1 for
  each external competition.
- ``table4_leak``: leak metrics per model. ``table5_fits``: fit report per model.
- ``tableS2_competitions``: Table 1 for each competition of the split.
- ``paired_differences.csv``: every paired difference of the tables above, long form.
- ``h1_verdict.json`` and ``.txt`` on the split of the verdict (test);
  ``h1_validation_preview.json`` and ``.txt`` on the validation split.
- ``figure1_forecast_vs_parameters`` and ``figure2_difference_by_budget`` (PDF, PNG, CSV).
- ``metadata.json``: seeds, config, code state, inputs with SHA-256, checks.

Every table is a CSV file with unrounded numbers and a LaTeX file (``booktabs``) with
rounded ones. A table with one block per competition has one LaTeX file per competition.

The bootstrap seed keys are described in ``cylmix.main_tables``.
"""

import json
import logging
import platform
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

import matplotlib
import numpy as np
import pandas as pd

from cylmix import main_figures
from cylmix.em import NUMERICAL_FAILURE
from cylmix.main_tables import (
    CONFIG_BLOCK,
    H1_RULE,
    LOG_G,
    MainControls,
    budget_table,
    check_competitions,
    check_identities,
    check_table_identities,
    competition_tables,
    equal_k_table,
    fits_table,
    h1_outcome,
    leak_table,
)
from cylmix.provenance import file_sha256, git_state, shown
from cylmix.stats import STREAM_NAME
from cylmix.tables import METRICS, ScoreSet, difference_columns, read_score_set

logger = logging.getLogger(__name__)

TABLE1 = "table1_budgets"
TABLE_RAW = "tableS1_budgets_raw"
TABLE2 = "table2_equal_k"
TABLE3 = "table3_external"
TABLE4 = "table4_leak"
TABLE5 = "table5_fits"
TABLE_COMPETITIONS = "tableS2_competitions"
PAIRED = "paired_differences"
FIGURE1 = "figure1_forecast_vs_parameters"
FIGURE2 = "figure2_difference_by_budget"
METADATA = "metadata"
VERDICT_STEM = "h1_verdict"
SPLIT_WORDS: dict[str, str] = {"val": "validation", "test": "test", "external": "external"}
SCORE_COLUMNS: tuple[str, ...] = (*METRICS, LOG_G)
PAIRED_COLUMNS: list[str] = [
    "passes",
    "split",
    "competition_id",
    "comparison",
    "budget",
    "K",
    "model",
    "reference",
    "metric",
    "mean_difference",
    "lower",
    "upper",
    "n_rows",
    "n_matches",
]
ROWS_NOTE = (
    "raw scores use all scored passes; scores ending in _B use the feasible scored passes "
    "only (columns n and n_feasible)"
)
LEAK_NOTE = (
    "leak_total = 1 - P(F) and its standard error are the Monte Carlo estimate of the "
    "score summary; leak_given_start = mean of 1 - G(s) is computed from the per-pass "
    "column log_G and agrees with the score summary within leak_tolerance"
)
SEED_NOTE = (
    "numpy.random.SeedSequence(entropy=master_seed, spawn_key=(zlib.crc32(b'bootstrap'), "
    "*seed_keys)); seed_keys = (key of the split,) for all passes of a split and "
    "(key of the split, competition_id) for the passes of one competition"
)


@dataclass(frozen=True)
class MainPaths:
    """Folders of the inputs and outputs of the main experiment."""

    models_dir: Path
    scores_dir: Path
    summaries_dir: Path
    tables_dir: Path
    figures_dir: Path

    @classmethod
    def under(cls, root: str | Path, config: Mapping[str, Any]) -> "MainPaths":
        """The folders of the ``report.paths`` block of the config, under ``root``."""
        paths = config[CONFIG_BLOCK]["paths"]
        root = Path(root)
        return cls(
            models_dir=root / paths["models"],
            scores_dir=root / paths["scores"],
            summaries_dir=root / paths["summaries"],
            tables_dir=root / paths["tables"],
            figures_dir=root / paths["figures"],
        )

    def model_file(self, name: str) -> Path:
        return self.models_dir / f"{name}.json"

    def fit_report_file(self, name: str) -> Path:
        return self.models_dir / f"{name}.fit.json"

    def scores_file(self, name: str, split: str) -> Path:
        return self.scores_dir / f"{name}__{split}.parquet"

    def summary_file(self, name: str, split: str) -> Path:
        return self.summaries_dir / f"{name}__{split}.json"

    def tables_out(self, split: str) -> Path:
        return self.tables_dir / split

    def figures_out(self, split: str) -> Path:
        return self.figures_dir / split


@dataclass
class MainBuild:
    """Everything one run computes, before any file is written."""

    split: str
    tables: dict[str, pd.DataFrame]
    paired: pd.DataFrame
    h1: dict[str, Any]
    figure_numbers: dict[str, pd.DataFrame]
    pass_sets: dict[str, dict[str, Any]]
    identities: dict[str, Any]
    checks: dict[str, Any]
    inputs: list[Path] = field(default_factory=list)


# ----- reading and input checks --------------------------------------------------------


def _require(files: Sequence[Path], what: str) -> None:
    missing = [str(file) for file in files if not file.exists()]
    if missing:
        raise FileNotFoundError(
            f"{len(missing)} {what} are missing; the main tables need all models "
            f"(SPEC section 1: no budget is dropped). Missing: {', '.join(missing)}"
        )


def load_fit_reports(controls: MainControls, paths: MainPaths) -> dict[str, dict[str, Any]]:
    """The fit reports of all models, checked against the model files.

    Errors: a missing report or model file, a fit that ended as a numerical failure (it
    has no model), a number of free parameters that differs from the budgets config, and
    a model file whose SHA-256 is not the one in the report.
    """
    names = controls.model_names
    _require([paths.fit_report_file(name) for name in names], "fit reports")
    reports = {name: json.loads(paths.fit_report_file(name).read_text()) for name in names}
    failed = [name for name in names if reports[name]["status"] == NUMERICAL_FAILURE]
    if failed:
        raise ValueError(
            f"the fits of {failed} ended as a numerical failure and have no model; the "
            "main tables need all models (SPEC section 1: no budget is dropped)"
        )
    _require([paths.model_file(name) for name in names], "model files")
    for spec in controls.models:
        report = reports[spec.name]
        if int(report["n_params"]) != spec.q:
            raise ValueError(
                f"the fit report of {spec.name} has {report['n_params']} free parameters, "
                f"the budgets config gives {spec.q}"
            )
        if report["model_sha256"] != file_sha256(paths.model_file(spec.name)):
            raise ValueError(
                f"the model file of {spec.name} is not the one of its fit report (SHA-256)"
            )
    return reports


def load_split(
    controls: MainControls, paths: MainPaths, split: str
) -> tuple[ScoreSet, dict[str, dict[str, Any]]]:
    """Per-pass scores and score summaries of all models on one split.

    Only the score columns of the tables and ``log_G`` are read. All models must be
    scored on the same passes in the same order with the same feasible set
    (``cylmix.tables``). Each summary must name this split, this number of passes, the
    number of free parameters of the budgets config and the SHA-256 of the model file.
    """
    names = controls.model_names
    score_files = {name: paths.scores_file(name, split) for name in names}
    summary_files = {name: paths.summary_file(name, split) for name in names}
    _require(list(score_files.values()), f"per-pass score files of the split {split}")
    _require(list(summary_files.values()), f"score summaries of the split {split}")
    scores = read_score_set(score_files, columns=SCORE_COLUMNS)
    scores = replace(scores, n_params={spec.name: spec.q for spec in controls.models})
    summaries = {name: json.loads(file.read_text()) for name, file in summary_files.items()}
    for spec in controls.models:
        summary = summaries[spec.name]
        expected = {
            "model": spec.name,
            "split": split,
            "n_passes": scores.n,
            "n_params": spec.q,
            "model_sha256": file_sha256(paths.model_file(spec.name)),
        }
        for key, value in expected.items():
            if summary[key] != value:
                raise ValueError(
                    f"the score summary of {spec.name} on {split} has {key} = "
                    f"{summary[key]!r}, expected {value!r}"
                )
    return scores, summaries


def require_clean_code(repo: str | Path, split: str) -> None:
    """Stop unless the code of the repository is exactly its last commit.

    The tables of the test split are built by frozen code: no change in a tracked file
    and no code file that git does not track.
    """
    state = git_state(repo)
    if state["git_dirty"] or state["git_untracked_code"]:
        raise SystemExit(
            f"the tables of the split {split} need a clean git tree: commit the changes in "
            f"tracked files and the new code files first ({state['git_untracked_code']})"
        )


# ----- build ---------------------------------------------------------------------------


def _pass_set(scores: ScoreSet, rows: np.ndarray, seed_keys: Sequence[int]) -> dict[str, Any]:
    """Row counts and bootstrap seed keys of the passes of the mask ``rows``."""
    return {
        "n": int(rows.sum()),
        "n_feasible": int(scores.feasible[rows].sum()),
        "n_matches": int(scores.passes.loc[rows, "match_id"].nunique()),
        "seed_keys": [int(key) for key in seed_keys],
        "seed_spawn_key": [zlib.crc32(STREAM_NAME.encode("utf-8")), *map(int, seed_keys)],
    }


def _long(paired: pd.DataFrame, split: str, comparison: str) -> pd.DataFrame:
    """Paired rows of one table in the column layout of ``paired_differences.csv``."""
    frame = paired.copy()
    frame["split"] = split
    frame["comparison"] = comparison
    for column in ("competition_id", "budget", "K"):
        if column not in frame.columns:
            frame[column] = pd.NA
    labels = [
        split if pd.isna(value) else f"{split}/competition {int(value)}"
        for value in frame["competition_id"]
    ]
    frame["passes"] = labels
    return frame[PAIRED_COLUMNS]


def _competition_sets(
    scores: ScoreSet, controls: MainControls, competitions: Mapping[int, str], split: str
) -> dict[str, dict[str, Any]]:
    ids = scores.passes["competition_id"].to_numpy()
    return {
        f"{split}/competition {competition_id}": {
            "competition": name,
            **_pass_set(
                scores, ids == competition_id, controls.seed_keys_of(split, competition_id)
            ),
        }
        for competition_id, name in competitions.items()
    }


def build(
    controls: MainControls,
    paths: MainPaths,
    split: str,
    competitions: Mapping[str, Mapping[int, str]],
    *,
    master_seed: int,
    n_resamples: int,
    level: float,
) -> MainBuild:
    """Compute all tables, the figure numbers and the H1 outcome of one split.

    ``competitions`` maps ``"core"`` and ``"external"`` to ``{competition_id: name}``.
    The split must hold exactly the core competitions. With the split of the verdict the
    score files of the external split are read too, for the external table. Any failed
    check raises before a file is written.
    """
    if split == controls.external_split:
        raise ValueError("the external split is built together with the split of the verdict")
    bootstrap = {"master_seed": master_seed, "n_resamples": n_resamples, "level": level}
    core, external = competitions["core"], competitions["external"]
    names = controls.model_names
    inputs = [paths.fit_report_file(name) for name in names]
    inputs += [paths.model_file(name) for name in names]
    inputs += [paths.scores_file(name, split) for name in names]
    inputs += [paths.summary_file(name, split) for name in names]

    reports = load_fit_reports(controls, paths)
    scores, summaries = load_split(controls, paths, split)
    check_competitions(scores, core, split)
    identities: dict[str, Any] = {
        "tolerance": controls.identity_tolerance,
        "per_pass": {split: check_identities(scores, controls.identity_tolerance)},
    }
    keys = controls.seed_keys_of(split)
    pass_sets = {split: _pass_set(scores, np.ones(scores.n, dtype=bool), keys)}
    pass_sets.update(_competition_sets(scores, controls, core, split))

    tables: dict[str, pd.DataFrame] = {}
    tables[TABLE1], paired1 = budget_table(
        scores, controls, controls.conditioned_metrics, seed_keys=keys, **bootstrap
    )
    tables[TABLE_RAW], paired_raw = budget_table(
        scores, controls, controls.raw_metrics, seed_keys=keys, **bootstrap
    )
    tables[TABLE2], paired2 = equal_k_table(
        scores, controls, controls.conditioned_metrics, seed_keys=keys, **bootstrap
    )
    tables[TABLE_COMPETITIONS], paired_competitions = competition_tables(
        scores, controls, controls.conditioned_metrics, core, split, **bootstrap
    )
    long = [
        _long(paired1, split, "budget"),
        _long(paired_raw, split, "budget"),
        _long(paired2, split, "equal K"),
        _long(paired_competitions, split, "budget"),
    ]
    summaries_checked = {split: summaries}
    if split == controls.verdict_split:
        other = controls.external_split
        inputs += [paths.scores_file(name, other) for name in names]
        inputs += [paths.summary_file(name, other) for name in names]
        external_scores, external_summaries = load_split(controls, paths, other)
        identities["per_pass"][other] = check_identities(
            external_scores, controls.identity_tolerance
        )
        tables[TABLE3], paired3 = competition_tables(
            external_scores, controls, controls.external_metrics, external, other, **bootstrap
        )
        pass_sets.update(_competition_sets(external_scores, controls, external, other))
        long.append(_long(paired3, other, "budget"))
        summaries_checked[other] = external_summaries
    tables[TABLE4] = leak_table(scores, summaries, controls)
    tables[TABLE5] = fits_table(reports, controls)

    identities["table_rows"] = {
        stem: check_table_identities(tables[stem], controls.identity_tolerance, stem)
        for stem in (TABLE1, TABLE_RAW, TABLE2, TABLE_COMPETITIONS)
    }
    identities["largest_deviation"] = max(
        [
            entry["largest_deviation"]
            for part in identities["per_pass"].values()
            for entry in part.values()
        ]
        + list(identities["table_rows"].values())
    )

    all_means = _all_model_means(scores, controls)
    plot_budgets = [
        (
            budget.name,
            budget.q,
            budget.models[controls.comparison_family].name,
            budget.models[controls.reference_family].name,
        )
        for budget in controls.budgets
    ]
    figure_numbers = {
        FIGURE1: main_figures.forecast_numbers(all_means, controls.figure_metric),
        FIGURE2: main_figures.difference_numbers(paired1, plot_budgets, controls.figure_panels),
    }
    checks = _checks(tables[TABLE5], summaries_checked, pass_sets)
    return MainBuild(
        split=split,
        tables=tables,
        paired=pd.concat(long, ignore_index=True),
        h1=h1_outcome(paired1, controls),
        figure_numbers=figure_numbers,
        pass_sets=pass_sets,
        identities=identities,
        checks=checks,
        inputs=inputs,
    )


def _all_model_means(scores: ScoreSet, controls: MainControls) -> pd.DataFrame:
    """Mean of the figure metric of every model: ``family, model, K, q`` and the metric."""
    metric = controls.figure_metric
    rows = [
        {
            "family": spec.family,
            "model": spec.name,
            "K": spec.K,
            "q": spec.q,
            metric: float(np.mean(scores.values(spec.name, metric))),
        }
        for spec in controls.models
    ]
    return pd.DataFrame(rows)


def _checks(
    fits: pd.DataFrame,
    summaries: Mapping[str, Mapping[str, Mapping[str, Any]]],
    pass_sets: Mapping[str, Mapping[str, Any]],
) -> dict[str, Any]:
    """Things a reader must know before trusting the tables; each one is also logged."""
    quadrature = sorted(
        f"{name} on {split}"
        for split, part in summaries.items()
        for name, summary in part.items()
        if not summary["quadrature_check"]["ok"]
    )
    non_finite = sorted(
        f"{name} on {split}"
        for split, part in summaries.items()
        for name, summary in part.items()
        if sum(summary["non_finite"].values())
    )
    infeasible = {
        label: entry["n"] - entry["n_feasible"]
        for label, entry in pass_sets.items()
        if entry["n"] != entry["n_feasible"]
    }
    checks = {
        "quadrature_check_failed": quadrature,
        "summaries_with_non_finite_scores": non_finite,
        "n_infeasible_passes": infeasible,
        "fits_flagged": fits.loc[fits["flagged"], "model"].tolist(),
        "fit_status": fits.groupby("status")["model"].apply(list).to_dict(),
        "n_final_runs": fits.groupby("n_final_runs")["model"].apply(list).to_dict(),
        "score_commits": sorted(
            {summary["git_commit"] for part in summaries.values() for summary in part.values()}
        ),
    }
    checks["n_final_runs"] = {str(key): value for key, value in checks["n_final_runs"].items()}
    for key in ("quadrature_check_failed", "summaries_with_non_finite_scores", "fits_flagged"):
        if checks[key]:
            logger.warning("%s: %s", key.replace("_", " "), checks[key])
    if infeasible:
        logger.warning(
            "passes outside the feasible set (not used by the _B scores): %s", infeasible
        )
    return checks


# ----- LaTeX ---------------------------------------------------------------------------

EMPTY_CELL = "--"


def tex_number(value: Any, decimals: int) -> str:
    """A rounded number in math mode, or ``--`` for a missing value."""
    if value is None or pd.isna(value):
        return EMPTY_CELL
    text = f"{float(value):.{decimals}f}"
    if float(text) == 0.0:
        text = text.lstrip("-")
    return f"${text}$"


def tex_small(value: Any) -> str:
    """A number with two significant digits, in the form ``$2.8\\times10^{-2}$``."""
    if value is None or pd.isna(value):
        return EMPTY_CELL
    if float(value) == 0.0:
        return "$0$"
    mantissa, exponent = f"{float(value):.1e}".split("e")
    return f"${mantissa}\\times10^{{{int(exponent)}}}$"


def tex_count(value: Any) -> str:
    """An integer with thin thousands separators, or ``--`` for a missing value."""
    if value is None or pd.isna(value):
        return EMPTY_CELL
    return f"{int(value):,}".replace(",", "{,}")


def tex_text(text: Any) -> str:
    """Plain text with the LaTeX special characters ``& % # _ $ { }`` escaped."""
    return "".join(
        "\\" + character if character in "&%#_${}" else character for character in str(text)
    )


def tex_metric(metric: str, prefix: str = "") -> str:
    """A score name in math mode: ``F_B`` becomes ``$F_{B}$``; ``prefix`` goes before it."""
    base, _, suffix = metric.partition("_")
    return f"${prefix}{base}_{{{suffix}}}$" if suffix else f"${prefix}{base}$"


def tex_difference(row: Mapping[str, Any], metric: str, family: str, decimals: int) -> str:
    """One difference cell: ``mean [lower, upper]``, or ``--`` when there is no pair."""
    mean, lower, upper = (row[name] for name in difference_columns(metric, family))
    if pd.isna(mean):
        return EMPTY_CELL
    cells = [tex_number(value, decimals) for value in (mean, lower, upper)]
    return f"{cells[0]} [{cells[1]}, {cells[2]}]"


def tex_tabular(
    columns: str,
    header: Sequence[str],
    groups: Sequence[Sequence[Sequence[str]]],
    notes: Sequence[str],
) -> str:
    """A ``booktabs`` tabular: comment lines, header, and row groups split by rules."""
    lines = [f"% {note}" for note in notes]
    lines += [f"\\begin{{tabular}}{{{columns}}}", "\\toprule", " & ".join(header) + " \\\\"]
    for group in groups:
        lines.append("\\midrule")
        lines += [" & ".join(row) + " \\\\" for row in group]
    lines += ["\\bottomrule", "\\end{tabular}"]
    return "\n".join(lines) + "\n"


def _counts_note(table: pd.DataFrame) -> str:
    first = table.iloc[0]
    return (
        f"n = {int(first['n'])} passes, n_feasible = {int(first['n_feasible'])}, "
        f"{int(first['n_matches'])} matches. {ROWS_NOTE}."
    )


def budget_latex(
    table: pd.DataFrame, metrics: Sequence[str], controls: MainControls, notes: Sequence[str]
) -> str:
    """LaTeX of a table in the layout of ``budget_table`` (one set of passes)."""
    family = controls.reference_family
    header = ["Budget", "Model", "$q$"]
    for metric in metrics:
        header += [tex_metric(metric), tex_metric(metric, "\\Delta ")]
    groups = []
    for _, rows in table.groupby("budget", sort=False):
        group = []
        for _, row in rows.iterrows():
            cells = [tex_text(row["budget"]), tex_text(row["model"]), tex_count(row["q"])]
            for metric in metrics:
                cells.append(tex_number(row[metric], controls.mean_decimals))
                cells.append(tex_difference(row, metric, family, controls.difference_decimals))
            group.append(cells)
        groups.append(group)
    notes = [
        *notes,
        _counts_note(table),
        f"Delta = model minus the {family} model of the same budget, with the interval "
        "of the match bootstrap in brackets. Nats per pass.",
    ]
    return tex_tabular("llr" + "rl" * len(metrics), header, groups, notes)


def equal_k_latex(
    table: pd.DataFrame, metrics: Sequence[str], controls: MainControls, notes: Sequence[str]
) -> str:
    """LaTeX of the equal-K table: the differences only (the means are in the CSV file)."""
    model, reference = controls.comparison_family, controls.reference_family
    header = ["$K$", f"$q$ ({model})", f"$q$ ({reference})"]
    header += [tex_metric(metric, "\\Delta ") for metric in metrics]
    group = [
        [
            tex_count(row["K"]),
            tex_count(row["q"]),
            tex_count(row["q_reference"]),
            *(
                tex_difference(row, metric, reference, controls.difference_decimals)
                for metric in metrics
            ),
        ]
        for _, row in table.iterrows()
    ]
    notes = [
        *notes,
        _counts_note(table),
        f"Delta = {model}-K minus {reference}-K, with the interval of the match bootstrap "
        "in brackets. Nats per pass.",
    ]
    return tex_tabular("rrr" + "l" * len(metrics), header, [group], notes)


def leak_latex(table: pd.DataFrame, controls: MainControls, notes: Sequence[str]) -> str:
    """LaTeX of the leak table, one group of rows per family."""
    decimals = controls.difference_decimals
    header = ["Model", "$q$", "$1 - P(\\mathcal{F})$", "s.e.", "mean $1 - G(s)$"]
    groups = [
        [
            [
                tex_text(row["model"]),
                tex_count(row["q"]),
                tex_number(row["leak_total"], decimals),
                tex_small(row["leak_total_se"]),
                tex_number(row["leak_given_start"], decimals),
            ]
            for _, row in rows.iterrows()
        ]
        for _, rows in table.groupby("family", sort=False)
    ]
    notes = [*notes, f"n = {int(table['n'].iloc[0])} scored passes. {LEAK_NOTE}."]
    return tex_tabular("lrrrr", header, groups, notes)


def fits_latex(table: pd.DataFrame, controls: MainControls, notes: Sequence[str]) -> str:
    """LaTeX of the fit table, one group of rows per family."""
    header = [
        "Model",
        "Status",
        "Flagged",
        "Iterations",
        "Re-init.",
        "Safeguards (final)",
        "Train log-lik.",
        "Final runs",
        "Range (all)",
        "Range (best 3)",
        "Time (s)",
    ]
    groups = [
        [
            [
                tex_text(row["model"]),
                tex_text(row["status"]),
                "yes" if row["flagged"] else "no",
                tex_count(row["iterations"]),
                tex_count(row["n_reinitializations"]),
                tex_text(row["safeguards_final"].replace(";", ", ")) or "none",
                tex_number(row["train_log_likelihood"], controls.difference_decimals),
                tex_count(row["n_final_runs"]),
                tex_small(row["final_range_all"]),
                tex_small(row["final_range_best3"]),
                tex_number(row["wall_seconds"], 0),
            ]
            for _, row in rows.iterrows()
        ]
        for _, rows in table.groupby("family", sort=False)
    ]
    notes = [
        *notes,
        "Train log-lik. = mean log-likelihood per training pass of the kept run. Range = "
        "largest minus smallest training log-likelihood of the final runs.",
    ]
    return tex_tabular("lllrrlrrrrr", header, groups, notes)


# ----- H1 files ------------------------------------------------------------------------


def h1_stem(split: str, controls: MainControls) -> str:
    """File stem of the H1 output: ``h1_verdict`` on the split of the verdict only."""
    if split == controls.verdict_split:
        return VERDICT_STEM
    return f"h1_{SPLIT_WORDS.get(split, split)}_preview"


def h1_record(
    h1: Mapping[str, Any],
    split: str,
    controls: MainControls,
    bootstrap: Mapping[str, Any],
) -> dict[str, Any]:
    """The content of the H1 JSON file.

    On the split of the verdict the outcome of the rule is stored under ``verdict``. On
    any other split the record is a preview: its ``kind`` says so and the outcome is
    stored under ``preview_outcome``, so the file has no key named ``verdict``.
    """
    words = SPLIT_WORDS.get(split, split)
    details = {key: value for key, value in h1.items() if key != "outcome"}
    common = {"split": split, "rule": H1_RULE, **details, "bootstrap": dict(bootstrap)}
    if split == controls.verdict_split:
        return {"kind": "H1 verdict", "verdict": h1["outcome"], **common}
    return {
        "kind": f"{words} preview, not the H1 verdict",
        "note": (
            f"The decision rule of H1 is defined on the {controls.verdict_split} split. "
            f"This file applies the same rule to the {words} split as a preview."
        ),
        "preview_outcome": h1["outcome"],
        **common,
    }


def h1_text(record: Mapping[str, Any]) -> str:
    """The H1 record as plain text."""
    if "verdict" in record:
        lines = [f"H1 verdict (SPEC section 1): {record['verdict']}"]
    else:
        lines = [
            f"{record['kind'].upper()}.",
            record["note"],
            f"Outcome of the rule on this split: {record['preview_outcome']}",
        ]
    bootstrap = record["bootstrap"]
    lines += [
        f"Split: {record['split']}. Score: {record['metric']}. Difference: "
        f"{record['difference']} at equal parameter budget, in nats per pass.",
        f"Interval: {100 * bootstrap['interval_level']:g}% percentile interval of the match "
        f"bootstrap, {bootstrap['n_resamples']} resamples.",
        "",
        f"{'budget':<7}{'q':>5}  {'model':<8}{'reference':<10}"
        f"{'difference':>12}{'lower':>12}{'upper':>12}  {'interval':<11}better",
    ]
    for entry in record["budgets"]:
        lines.append(
            f"{entry['budget']:<7}{entry['q']:>5}  {entry['model']:<8}{entry['reference']:<10}"
            f"{entry['mean_difference']:>12.6f}{entry['lower']:>12.6f}{entry['upper']:>12.6f}"
            f"  {entry['interval']:<11}{entry['better']}"
        )
    lines += [
        "",
        f"Intervals above 0: {record['n_above']}. Containing 0: {record['n_contains']}. "
        f"Below 0: {record['n_below']}.",
        f"Rule: {record['rule']}",
    ]
    return "\n".join(lines) + "\n"


# ----- writing -------------------------------------------------------------------------


def _competition_latex(
    table: pd.DataFrame,
    metrics: Sequence[str],
    controls: MainControls,
    folder: Path,
    stem: str,
    what: str,
) -> list[Path]:
    """One LaTeX file per competition of a table with one block per competition."""
    files = []
    for (competition_id, name), rows in table.groupby(
        ["competition_id", "competition"], sort=False
    ):
        file = folder / f"{stem}_competition{int(competition_id)}.tex"
        file.write_text(budget_latex(rows, metrics, controls, [f"{what} Competition: {name}."]))
        files.append(file)
    return files


def write(
    result: MainBuild,
    controls: MainControls,
    paths: MainPaths,
    *,
    master_seed: int,
    n_resamples: int,
    level: float,
    config_files: Mapping[str, Path],
    report_block: Mapping[str, Any],
    repo: str | Path,
) -> list[Path]:
    """Write all files of one run; the metadata file is the last one.

    ``config_files`` maps a short name (``main``, ``budgets``, ``experiment``) to the
    config file. Returns the files written.
    """
    split = result.split
    words = SPLIT_WORDS.get(split, split)
    tables_dir, figures_dir = paths.tables_out(split), paths.figures_out(split)
    tables_dir.mkdir(parents=True, exist_ok=True)
    outputs: list[Path] = []
    for stem, table in result.tables.items():
        table.to_csv(tables_dir / f"{stem}.csv", index=False)
        outputs.append(tables_dir / f"{stem}.csv")
    result.paired.to_csv(tables_dir / f"{PAIRED}.csv", index=False)
    outputs.append(tables_dir / f"{PAIRED}.csv")

    head = f"Split: {words}."
    latex = {
        TABLE1: budget_latex(
            result.tables[TABLE1],
            controls.conditioned_metrics,
            controls,
            [f"Table 1: scores of the conditioned model by budget and family. {head}"],
        ),
        TABLE_RAW: budget_latex(
            result.tables[TABLE_RAW],
            controls.raw_metrics,
            controls,
            [f"Supplement: raw scores by budget and family. {head}"],
        ),
        TABLE2: equal_k_latex(
            result.tables[TABLE2],
            controls.conditioned_metrics,
            controls,
            [f"Table 2: equal number of components. {head}"],
        ),
        TABLE4: leak_latex(
            result.tables[TABLE4], controls, [f"Table 4: leak metrics per model. {head}"]
        ),
        TABLE5: fits_latex(
            result.tables[TABLE5], controls, ["Table 5: fit report per model (training split)."]
        ),
    }
    for stem, text in latex.items():
        (tables_dir / f"{stem}.tex").write_text(text)
        outputs.append(tables_dir / f"{stem}.tex")
    outputs += _competition_latex(
        result.tables[TABLE_COMPETITIONS],
        controls.conditioned_metrics,
        controls,
        tables_dir,
        TABLE_COMPETITIONS,
        f"Supplement: Table 1 for one competition. {head}",
    )
    if TABLE3 in result.tables:
        outputs += _competition_latex(
            result.tables[TABLE3],
            controls.external_metrics,
            controls,
            tables_dir,
            TABLE3,
            f"Table 3: external competition. Split: {controls.external_split}.",
        )

    bootstrap = {
        "n_resamples": int(n_resamples),
        "interval_level": float(level),
        "master_seed": int(master_seed),
        "seed_stream": STREAM_NAME,
        "seed_keys": result.pass_sets[split]["seed_keys"],
    }
    record = h1_record(result.h1, split, controls, bootstrap)
    stem = h1_stem(split, controls)
    (tables_dir / f"{stem}.json").write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")
    (tables_dir / f"{stem}.txt").write_text(h1_text(record))
    outputs += [tables_dir / f"{stem}.json", tables_dir / f"{stem}.txt"]

    outputs += main_figures.forecast_figure(
        result.figure_numbers[FIGURE1],
        controls.families,
        [budget.q for budget in controls.budgets],
        figures_dir / FIGURE1,
        words,
    )
    outputs += main_figures.difference_figure(
        result.figure_numbers[FIGURE2],
        controls.comparison_family,
        controls.reference_family,
        figures_dir / FIGURE2,
        level,
    )

    metadata = {
        "split": split,
        "kind": (
            "tables of the split of the H1 verdict"
            if split == controls.verdict_split
            else f"{words} tables: development, not the H1 verdict"
        ),
        "master_seed": int(master_seed),
        "bootstrap": {
            "n_resamples": int(n_resamples),
            "interval_level": float(level),
            "seed_stream": STREAM_NAME,
            "seed_derivation": SEED_NOTE,
            "split_keys": dict(controls.seed_keys),
            "seed_keys": {label: entry["seed_keys"] for label, entry in result.pass_sets.items()},
            "seed_spawn_keys": {
                label: entry["seed_spawn_key"] for label, entry in result.pass_sets.items()
            },
        },
        "pass_sets": {
            label: {key: entry[key] for key in entry if not key.startswith("seed_")}
            for label, entry in result.pass_sets.items()
        },
        "rows": ROWS_NOTE,
        "leak": LEAK_NOTE,
        "models": controls.model_names,
        "h1_file": shown(tables_dir / f"{stem}.json", repo),
        "identity_checks": result.identities,
        "checks": result.checks,
        "config": {
            **{name: shown(file, repo) for name, file in config_files.items()},
            **{f"{name}_sha256": file_sha256(file) for name, file in config_files.items()},
            CONFIG_BLOCK: dict(report_block),
        },
        "inputs_sha256": {shown(file, repo): file_sha256(file) for file in result.inputs},
        "outputs": [shown(file, repo) for file in outputs],
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "matplotlib": matplotlib.__version__,
        },
        **git_state(repo),
    }
    metadata_file = tables_dir / f"{METADATA}.json"
    metadata_file.write_text(json.dumps(metadata, indent=1, allow_nan=False) + "\n")
    outputs.append(metadata_file)
    return outputs
