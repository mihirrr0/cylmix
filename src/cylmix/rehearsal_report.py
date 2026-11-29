"""Tables and the figure of the simulation rehearsal (SPEC section 9).

Built from the fit reports, the score summaries and the per-pass score tables that
``scripts/04_fit_and_score_sim.py`` writes. The score tables of one synthetic set go
through ``cylmix.tables``, which is the same code as for the main table of the real data.

Tables, with the prefix of the config (``sim``):

- ``sim_scores.csv``: one row per set and scored model: means of all scores, fit status.
- ``sim_paired.csv``: paired differences "model minus reference", one row per set, model,
  reference and metric, with the match-bootstrap interval.
- ``sim_table1_<generator>_seed<k>.csv``: the main-table layout of one set.
- ``sim_summary.csv``: per generator, the differences of the named comparisons over the seeds.
- ``sim_fits.csv``: one row per fit: status, iterations, safeguards, time.
- ``sim_tables.json``: seed, config, code state and inputs of the tables.
"""

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cylmix.config import load_config  # noqa: E402
from cylmix.em import NUMERICAL_FAILURE  # noqa: E402
from cylmix.provenance import file_sha256, git_state, shown  # noqa: E402
from cylmix.rehearsal import RehearsalControls, RehearsalPaths, read_json, sets  # noqa: E402
from cylmix.simulate import SimulationControls  # noqa: E402
from cylmix.stats import STREAM_NAME  # noqa: E402
from cylmix.tables import (  # noqa: E402
    ScoreSet,
    is_conditioned,
    mean_table,
    paired_table,
    read_score_set,
    table1_layout,
)

INK = "#222222"
MUTED = "#8a8a8a"
GRID = "#e3e3e3"
BLUE = "#2f6db3"
NOT_FITTED = "not-fitted"
BEST_FITTED = "best fitted"
FIT_COLUMNS: list[str] = [
    "generator",
    "seed",
    "model",
    "q",
    "status",
    "flagged",
    "iterations",
    "n_reinitializations",
    "n_prior_reinitializations",
    "safeguards_final",
    "safeguards",
    "prior_safeguards",
    "log_likelihood",
    "final_log_likelihood_range",
    "n_final_runs_failed",
    "wall_seconds",
    "error",
]
SUMMARY_COLUMNS: list[str] = [
    "generator",
    "model",
    "reference",
    "metric",
    "n_seeds",
    "mean_difference",
    "min_difference",
    "max_difference",
    "n_above_zero",
    "n_containing_zero",
    "n_below_zero",
    "models_by_seed",
]
# Words for the scores in the figure.
METRIC_WORDS: dict[str, str] = {
    "J": "Joint score",
    "A": "Location score",
    "D": "Direction score",
    "L": "Length score",
    "F": "Forecast score",
}


@dataclass(frozen=True)
class ReportControls:
    """Content of the ``tables`` block of the simulation config."""

    prefix: str
    metrics: tuple[str, ...]
    standard_error_metrics: tuple[str, ...]
    references: tuple[str, ...]
    table1_reference: str
    table1_extra_references: tuple[str, ...]
    table1_difference_metrics: tuple[str, ...]
    summary_comparisons: tuple[tuple[str, str], ...]
    summary_metrics: tuple[str, ...]
    best_against_truth: dict[str, str]
    figure_name: str
    figure_model: str
    figure_reference: str
    figure_panels: tuple[str, ...]

    def __post_init__(self) -> None:
        needed = {
            *self.table1_difference_metrics,
            *self.summary_metrics,
            *self.best_against_truth.values(),
            *self.figure_panels,
        }
        missing = sorted(needed - set(self.metrics))
        if missing:
            raise ValueError(f"metrics {missing} are used but are not in the list of metrics")
        used = {
            self.table1_reference,
            *self.table1_extra_references,
            *(reference for _, reference in self.summary_comparisons),
            self.figure_reference,
        }
        missing = sorted(used - set(self.references))
        if missing:
            raise ValueError(f"references {missing} are used but are not in the references")

    @classmethod
    def from_mapping(cls, simulation: Mapping[str, Any]) -> "ReportControls":
        """Build the controls from the content of the simulation config."""
        tables = simulation["tables"]
        table1, summary, figure = tables["table1"], tables["summary"], tables["figure"]
        return cls(
            prefix=str(tables["prefix"]),
            metrics=tuple(map(str, tables["metrics"])),
            standard_error_metrics=tuple(map(str, tables["standard_error_metrics"])),
            references=tuple(map(str, tables["references"])),
            table1_reference=str(table1["reference"]),
            table1_extra_references=tuple(map(str, table1["extra_references"])),
            table1_difference_metrics=tuple(map(str, table1["difference_metrics"])),
            summary_comparisons=tuple(
                (str(entry["model"]), str(entry["reference"])) for entry in summary["comparisons"]
            ),
            summary_metrics=tuple(map(str, summary["metrics"])),
            best_against_truth={
                str(generator): str(metric)
                for generator, metric in summary["best_against_truth"].items()
            },
            figure_name=str(figure["name"]),
            figure_model=str(figure["model"]),
            figure_reference=str(figure["reference"]),
            figure_panels=tuple(map(str, figure["panels"])),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ReportControls":
        """Read the simulation config file."""
        return cls.from_mapping(load_config(path))


# ----- fits ----------------------------------------------------------------------------


def _joined(values: Sequence[str] | None) -> str:
    return ";".join(values or [])


def fits_table(
    simulation: SimulationControls, controls: RehearsalControls, paths: RehearsalPaths
) -> pd.DataFrame:
    """One row per fit, from the fit reports. A missing report is an error.

    ``safeguards_final`` lists the safeguards active in the last update of the kept run,
    ``safeguards`` those active in any update of it, ``prior_safeguards`` those of the
    stage before it (isolated fit). Several names are joined with ``;``.
    """
    rows = []
    for generator, _, seed_index in sets(simulation):
        for model in controls.model_names:
            file = paths.fit_report_file(generator, seed_index, model)
            report = read_json(file)
            if report is None:
                raise FileNotFoundError(f"no fit report {file}: run the fits first")
            rows.append(
                {
                    "generator": generator,
                    "seed": seed_index,
                    "model": model,
                    "q": report.get("n_params"),
                    "status": report["status"],
                    "flagged": report["flagged"],
                    "iterations": report.get("iterations"),
                    "n_reinitializations": report.get("n_reinitializations"),
                    "n_prior_reinitializations": report.get("n_prior_reinitializations"),
                    "safeguards_final": _joined(report.get("safeguards_final")),
                    "safeguards": _joined(report.get("safeguards")),
                    "prior_safeguards": _joined(report.get("prior_safeguards")),
                    "log_likelihood": report.get("log_likelihood"),
                    "final_log_likelihood_range": report.get("final_log_likelihood_range"),
                    "n_final_runs_failed": report.get("n_final_runs_failed"),
                    "wall_seconds": report.get("wall_seconds"),
                    "error": report.get("error"),
                }
            )
    frame = pd.DataFrame(rows, columns=FIT_COLUMNS)
    for column in ("q", "iterations", "n_reinitializations", "n_prior_reinitializations"):
        frame[column] = frame[column].astype("Int64")
    frame["n_final_runs_failed"] = frame["n_final_runs_failed"].astype("Int64")
    return frame


# ----- scores of one set ---------------------------------------------------------------


def read_set(
    generator: str,
    seed_index: int,
    controls: RehearsalControls,
    paths: RehearsalPaths,
    fits: pd.DataFrame,
) -> tuple[ScoreSet, dict[str, dict[str, Any]]]:
    """Score tables and score summaries of all scored models of one synthetic set.

    A fit that ended as a numerical failure has no model and no scores: it is left out.
    Any other missing file is an error.
    """
    failed = set(
        fits.loc[
            (fits["generator"] == generator)
            & (fits["seed"] == seed_index)
            & (fits["status"] == NUMERICAL_FAILURE),
            "model",
        ]
    )
    names = [name for name in controls.scored_names if name not in failed]
    score_files = {name: paths.scores_file(generator, seed_index, name) for name in names}
    summary_files = {name: paths.summary_file(generator, seed_index, name) for name in names}
    for file in [*score_files.values(), *summary_files.values()]:
        if not file.exists():
            raise FileNotFoundError(f"no score file {file}: run the scoring first")
    summaries = {name: json.loads(file.read_text()) for name, file in summary_files.items()}
    return read_score_set(score_files, summary_files), summaries


def n_non_finite(scores: ScoreSet, model: str, metrics: Sequence[str]) -> int:
    """Number of values of ``metrics`` that are not finite on the passes the metrics use."""
    return int(
        sum(
            (~np.isfinite(scores.values(model, metric))).sum()
            for metric in metrics
            if scores.has(model, metric)
        )
    )


def scores_rows(
    generator: str,
    seed_index: int,
    scores: ScoreSet,
    summaries: Mapping[str, Mapping[str, Any]],
    fits: pd.DataFrame,
    controls: RehearsalControls,
    report: ReportControls,
) -> pd.DataFrame:
    """Rows of the score table of one set: means, standard errors and the fit of each model.

    A model whose fit failed has a row with its fit status and no scores. The model of
    the generator has the fit status ``not-fitted``.
    """
    means = mean_table(scores, report.metrics, report.standard_error_metrics)
    means["p_feasible"] = [summaries[m]["p_feasible"]["estimate"] for m in means["model"]]
    means["quadrature_ok"] = [summaries[m]["quadrature_check"]["ok"] for m in means["model"]]
    means["n_non_finite_used"] = [n_non_finite(scores, m, report.metrics) for m in means["model"]]
    set_fits = fits[(fits["generator"] == generator) & (fits["seed"] == seed_index)]
    fit_part = set_fits.set_index("model")[
        ["status", "flagged", "log_likelihood", "final_log_likelihood_range"]
    ].rename(
        columns={
            "status": "fit_status",
            "log_likelihood": "train_log_likelihood",
            "final_log_likelihood_range": "final_runs_range",
        }
    )
    table = means.set_index("model").join(fit_part, how="outer")
    table = table.reindex([name for name in controls.scored_names if name in table.index])
    table.loc[controls.true_model, "fit_status"] = NOT_FITTED
    table = table.reset_index(names="model")
    table.insert(0, "seed", seed_index)
    table.insert(0, "generator", generator)
    return table


# ----- summary over the seeds ----------------------------------------------------------


def _summary_row(
    generator: str, model: str, reference: str, metric: str, part: pd.DataFrame, names: str
) -> dict[str, Any]:
    above = int((part["lower"] > 0).sum())
    below = int((part["upper"] < 0).sum())
    return {
        "generator": generator,
        "model": model,
        "reference": reference,
        "metric": metric,
        "n_seeds": len(part),
        "mean_difference": float(part["mean_difference"].mean()),
        "min_difference": float(part["mean_difference"].min()),
        "max_difference": float(part["mean_difference"].max()),
        "n_above_zero": above,
        "n_containing_zero": len(part) - above - below,
        "n_below_zero": below,
        "models_by_seed": names,
    }


def best_fitted(scores: pd.DataFrame, metric: str, true_model: str) -> pd.Series:
    """Per set, the fitted model with the highest held-out mean of ``metric``.

    ``scores`` holds the rows of one generator. The result is indexed by the seed.
    """
    fitted = scores[(scores["model"] != true_model) & scores[metric].notna()]
    best = fitted.loc[fitted.groupby("seed")[metric].idxmax()]
    return best.set_index("seed")["model"]


def summary_table(
    scores: pd.DataFrame, paired: pd.DataFrame, report: ReportControls, true_model: str
) -> pd.DataFrame:
    """Per generator, the paired differences of the named comparisons over the seeds.

    For each comparison and metric: the mean, the smallest and the largest of the
    per-seed mean differences, and the number of seeds whose interval lies above zero,
    contains zero or lies below zero. The last rows compare the best fitted model with
    the model of the generator, on the metric that the config names for the generator.
    The best fitted model is chosen per seed on the same held-out passes (highest mean
    of that metric); ``models_by_seed`` lists the choices in seed order.
    """
    rows = []
    generators = list(dict.fromkeys(paired["generator"]))
    for generator in generators:
        of_generator = paired[paired["generator"] == generator]
        for model, reference in report.summary_comparisons:
            for metric in report.summary_metrics:
                part = of_generator[
                    (of_generator["model"] == model)
                    & (of_generator["reference"] == reference)
                    & (of_generator["metric"] == metric)
                ]
                if len(part):
                    rows.append(_summary_row(generator, model, reference, metric, part, ""))
    for generator in generators:
        metric = report.best_against_truth.get(generator)
        if metric is None:
            continue
        best = best_fitted(scores[scores["generator"] == generator], metric, true_model)
        of_generator = paired[
            (paired["generator"] == generator)
            & (paired["reference"] == true_model)
            & (paired["metric"] == metric)
        ]
        part = of_generator[of_generator["model"] == of_generator["seed"].map(best)]
        part = part.sort_values("seed")
        if len(part):
            names = ";".join(part["model"])
            rows.append(_summary_row(generator, BEST_FITTED, true_model, metric, part, names))
    return pd.DataFrame(rows, columns=SUMMARY_COLUMNS)


# ----- all tables ----------------------------------------------------------------------


def build_tables(
    simulation: SimulationControls,
    controls: RehearsalControls,
    report: ReportControls,
    paths: RehearsalPaths,
    *,
    master_seed: int,
    n_resamples: int,
    level: float,
) -> dict[str, pd.DataFrame]:
    """All tables of the rehearsal, by file stem without the prefix.

    The match bootstrap of one set uses the seed keys ``(generator key, seed index)`` for
    every model, reference and metric, so all its comparisons share the resampled matches.
    """
    fits = fits_table(simulation, controls, paths)
    tables: dict[str, pd.DataFrame] = {}
    all_scores, all_paired = [], []
    table1_references = [report.table1_reference, *report.table1_extra_references]
    for generator, key, seed_index in sets(simulation):
        scores, summaries = read_set(generator, seed_index, controls, paths, fits)
        rows = scores_rows(generator, seed_index, scores, summaries, fits, controls, report)
        paired = paired_table(
            scores,
            report.references,
            report.metrics,
            master_seed=master_seed,
            seed_keys=(key, seed_index),
            n_resamples=n_resamples,
            level=level,
        )
        tables[f"table1_{generator}_seed{seed_index}"] = table1_layout(
            mean_table(scores, report.metrics),
            paired,
            table1_references,
            report.table1_difference_metrics,
        )
        paired.insert(0, "seed", seed_index)
        paired.insert(0, "generator", generator)
        all_scores.append(rows)
        all_paired.append(paired)
    tables["scores"] = pd.concat(all_scores, ignore_index=True)
    tables["paired"] = pd.concat(all_paired, ignore_index=True)
    tables["summary"] = summary_table(
        tables["scores"], tables["paired"], report, controls.true_model
    )
    tables["fits"] = fits
    return tables


def write_tables(tables: Mapping[str, pd.DataFrame], tables_dir: Path, prefix: str) -> list[Path]:
    """Write each table to ``<tables_dir>/<prefix>_<name>.csv``; the files written."""
    tables_dir.mkdir(parents=True, exist_ok=True)
    files = []
    for name, table in tables.items():
        file = tables_dir / f"{prefix}_{name}.csv"
        table.to_csv(file, index=False)
        files.append(file)
    return files


def provenance(
    simulation: SimulationControls,
    controls: RehearsalControls,
    paths: RehearsalPaths,
    *,
    config_file: Path,
    experiment_file: Path,
    repo: Path,
    master_seed: int,
    n_resamples: int,
    level: float,
    outputs: Sequence[Path],
) -> dict[str, Any]:
    """What the tables were built from: seed, config, code state and input files."""
    inputs = {
        f"{generator}/seed{seed_index}/{model}": file_sha256(
            paths.summary_file(generator, seed_index, model)
        )
        for generator, _, seed_index in sets(simulation)
        for model in controls.scored_names
        if paths.summary_file(generator, seed_index, model).exists()
    }
    return {
        "master_seed": int(master_seed),
        "bootstrap": {
            "n_resamples": int(n_resamples),
            "interval_level": float(level),
            "seed_stream": STREAM_NAME,
            "seed_keys": {
                f"{generator}/seed{seed_index}": [key, seed_index]
                for generator, key, seed_index in sets(simulation)
            },
        },
        "rows": (
            "raw scores use all held-out passes; scores ending in _B use the feasible "
            "held-out passes only (columns n and n_feasible)"
        ),
        "config": {
            "simulation": shown(config_file, repo),
            "simulation_sha256": file_sha256(config_file),
            "experiment": shown(experiment_file, repo),
        },
        "outputs": [shown(file, repo) for file in outputs],
        "score_summaries_sha256": inputs,
        **git_state(repo),
    }


# ----- figure --------------------------------------------------------------------------


def metric_words(metric: str) -> str:
    """Plain words for a score, for a panel title."""
    if is_conditioned(metric):
        base = metric.removesuffix("_B")
        return f"{METRIC_WORDS.get(base, base)} among feasible passes ({metric})"
    return f"{METRIC_WORDS.get(metric, metric)} ({metric})"


def paired_difference_figure(
    paired: pd.DataFrame,
    *,
    model: str,
    reference: str,
    panels: Sequence[str],
    generators: Sequence[str],
    stem: Path,
    note: str = "",
) -> list[Path]:
    """Paired difference ``model`` minus ``reference`` per generator, one panel per metric.

    One point with its interval per seed. Written as ``<stem>.pdf`` and ``<stem>.png`` at
    single-column width. ``note`` is a short line under the last panel.
    """
    part = paired[(paired["model"] == model) & (paired["reference"] == reference)]
    figure, axes = plt.subplots(
        len(panels), 1, figsize=(3.4, 2.15 * len(panels) + 0.35), sharex=True, squeeze=False
    )
    for axis, metric in zip(axes[:, 0], panels, strict=True):
        of_metric = part[part["metric"] == metric]
        for position, generator in enumerate(generators):
            rows = of_metric[of_metric["generator"] == generator].sort_values("seed")
            if rows.empty:
                continue
            # The seeds of one generator sit side by side, in seed order.
            offsets = (np.arange(len(rows)) - (len(rows) - 1) / 2) * 0.13
            mean = rows["mean_difference"].to_numpy()
            axis.errorbar(
                position + offsets,
                mean,
                yerr=[mean - rows["lower"].to_numpy(), rows["upper"].to_numpy() - mean],
                fmt="o",
                color=BLUE,
                markersize=3.5,
                elinewidth=1.0,
                capsize=1.8,
                capthick=1.0,
            )
        # Above the grid, below the points.
        axis.axhline(0.0, color=INK, linewidth=0.8, zorder=1)
        axis.set_title(metric_words(metric), fontsize=8, color=INK, loc="left")
        axis.set_ylabel(f"{model} minus {reference},\nnats per pass", fontsize=7.5, color=INK)
        axis.grid(axis="y", color=GRID, linewidth=0.6)
        axis.set_axisbelow(True)
        axis.tick_params(labelsize=7.5, colors=INK, length=2.5)
        for side in ("top", "right"):
            axis.spines[side].set_visible(False)
        for side in ("left", "bottom"):
            axis.spines[side].set_color(MUTED)
    last = axes[-1, 0]
    last.set_xticks(range(len(generators)), generators)
    last.set_xlim(-0.5, len(generators) - 0.5)
    last.set_xlabel("Generator of the synthetic passes", fontsize=7.5, color=INK)
    figure.tight_layout(rect=(0, 0.05 if note else 0, 1, 1))
    if note:
        figure.text(0.02, 0.012, note, fontsize=6.3, color=INK, ha="left", va="bottom")
    stem.parent.mkdir(parents=True, exist_ok=True)
    files = [stem.with_suffix(".pdf"), stem.with_suffix(".png")]
    figure.savefig(files[0])
    figure.savefig(files[1], dpi=300)
    plt.close(figure)
    return files


def figure_texts(
    scores: pd.DataFrame, report: ReportControls, n_resamples: int, level: float
) -> tuple[str, str]:
    """The note under the figure and its caption, with the row counts of the tables."""
    partly = scores.groupby("generator", sort=False).agg(
        n=("n", "max"), low=("n_feasible", "min"), high=("n_feasible", "max")
    )
    partly = partly[partly["low"] < partly["n"]]
    conditioned = [metric for metric in report.figure_panels if is_conditioned(metric)]
    note = ""
    rows_text = ""
    if conditioned and len(partly):
        names = ", ".join(partly.index)
        note = f"{', '.join(conditioned)}: feasible held-out passes only for {names}."
        counts = "; ".join(
            f"{name}: {int(row.low):,} to {int(row.high):,} of {int(row.n):,} passes per seed"
            for name, row in partly.iterrows()
        )
        rows_text = (
            f" The panel of {', '.join(conditioned)} uses the feasible held-out passes only "
            f"({counts}), because these generators also draw passes that start or end off "
            "the pitch, and the conditioned score is defined for a feasible pass only. The "
            "other panels use all held-out passes."
        )
    caption = (
        f"Paired difference {report.figure_model} minus {report.figure_reference} on the "
        "held-out passes of the synthetic sets, in nats per pass, by generator. One point "
        f"per seed with its {100 * level:g}% interval from the match bootstrap "
        f"({n_resamples:,} resamples of whole synthetic matches). Panels: "
        f"{'; '.join(metric_words(metric) for metric in report.figure_panels)}. "
        f"A value above zero means that {report.figure_model} scores better.{rows_text}\n"
    )
    return note, caption
