"""Figures of the team forecast with few matches (SPEC section 7.4 (a)).

``log_loss_by_n``: zone log-loss against the number n of adaptation matches, one line
per forecaster with the interval of the level (match bootstrap) as a bar, one panel per
budget. The team matrix is in both panels, and the global matrix is a horizontal line.
The numbers are those of the table ``levels`` of the stage ``metrics`` (tau chosen on
the validation split from the primary grid).

``gain_by_n``: the gain from team data, log-loss at n minus log-loss of the same
forecaster at n = 0, with the paired interval of this difference as a bar. The interval
of a level is much wider than the gain, because the matches differ more than the
forecasts of one match; the paired difference removes that part. The numbers are the
rows "forecaster at n minus itself at n = 0" of the table ``paired``.

Each figure is written as PDF and PNG with a CSV file of the plotted numbers, in the
style of ``cylmix.decision.destination_figures``.
"""

from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from cylmix.decision.destination import StageError, open_split, write_json  # noqa: E402
from cylmix.decision.destination_figures import TRANSITION_STYLE  # noqa: E402
from cylmix.decision.scouting_eval import GLOBAL_MATRIX, MATRIX, TEAM_MATRIX, Job  # noqa: E402
from cylmix.decision.scouting_tables import VS_OWN  # noqa: E402
from cylmix.main_figures import FAMILY_STYLE, INK, MUTED, _save, _style_axis  # noqa: E402

TEAM_LABEL = "Team transition matrix"
GLOBAL_LABEL = "Global transition matrix"
FIGURE_COLUMNS: list[str] = [
    "panel",
    "forecaster",
    "n",
    "tau",
    "log_loss",
    "lower",
    "upper",
]
GAIN_COLUMNS: list[str] = [
    "panel",
    "forecaster",
    "n",
    "tau",
    "gain",
    "lower",
    "upper",
]
# Sideways shift of the lines of one panel, in units of the distance between two n, so
# that the bars of the intervals do not hide each other.
DODGE = 0.07


def figure_numbers(levels: pd.DataFrame, budgets: tuple[str, ...]) -> pd.DataFrame:
    """The plotted rows: per budget panel its models, the team matrix and the global matrix."""
    matrices = levels[levels["kind"] == MATRIX]
    parts = []
    for budget in budgets:
        models = levels[levels["budget"] == budget]
        parts.append(pd.concat([models, matrices]).assign(panel=budget))
    return pd.concat(parts, ignore_index=True)[FIGURE_COLUMNS]


def log_loss_figure(
    numbers: pd.DataFrame, stem: Path, title: str, size: tuple[float, float]
) -> list[Path]:
    """One panel per budget: the n-curve of each forecaster with interval bars."""
    panels = list(dict.fromkeys(numbers["panel"]))
    every_n = sorted(numbers["n"].unique())
    place = {n: i for i, n in enumerate(every_n)}
    figure, axes = plt.subplots(
        1, len(panels), figsize=size, layout="constrained", sharey=True, squeeze=False
    )
    handles: dict[str, Line2D] = {}
    for axis, panel in zip(axes[0], panels, strict=True):
        rows = numbers[numbers["panel"] == panel]
        level = rows[rows["forecaster"] == GLOBAL_MATRIX]
        if not level.empty:
            axis.axhline(
                float(level["log_loss"].iloc[0]),
                color=TRANSITION_STYLE[0],
                linewidth=1.0,
                linestyle="--",
                zorder=2,
            )
            handles[GLOBAL_LABEL] = Line2D(
                [], [], color=TRANSITION_STYLE[0], linewidth=1.0, linestyle="--", label=GLOBAL_LABEL
            )
        curves = [name for name in dict.fromkeys(rows["forecaster"]) if name != GLOBAL_MATRIX]
        for i, name in enumerate(curves):
            series = rows[rows["forecaster"] == name].sort_values("n")
            team = name == TEAM_MATRIX
            colour, marker = (
                TRANSITION_STYLE if team else FAMILY_STYLE.get(name.split("-")[0], (MUTED, "o"))
            )
            x = series["n"].map(place).to_numpy() + DODGE * (i - 0.5 * (len(curves) - 1))
            y = series["log_loss"].to_numpy()
            bars = np.vstack([y - series["lower"].to_numpy(), series["upper"].to_numpy() - y])
            axis.errorbar(
                x,
                y,
                yerr=bars,
                color=colour,
                marker=marker,
                markersize=4,
                linewidth=1.2,
                elinewidth=0.8,
                capsize=1.5,
                zorder=4 if not team else 3,
            )
            label = TEAM_LABEL if team else name.split("-")[0]
            handles.setdefault(
                label,
                Line2D(
                    [], [], color=colour, marker=marker, markersize=4, linewidth=1.2, label=label
                ),
            )
        models = ", ".join(name for name in curves if name != TEAM_MATRIX)
        axis.set_title(f"Budget {panel}: {models}", fontsize=8.5, color=INK, loc="left")
        axis.set_xticks(range(len(every_n)), [str(n) for n in every_n])
        axis.set_xlabel("Matches of the team used for its weights, n", fontsize=8, color=INK)
        _style_axis(axis)
    axes[0][0].set_ylabel("Zone log-loss (nats per pass, lower is better)", fontsize=8, color=INK)
    figure.legend(
        handles=list(handles.values()),
        loc="outside lower center",
        ncols=len(handles),
        frameon=False,
        fontsize=8,
    )
    figure.suptitle(title, fontsize=9.5, color=INK, x=0.01, ha="left")
    return _save(figure, stem, numbers)


def gain_numbers(paired: pd.DataFrame, budgets: tuple[str, ...]) -> pd.DataFrame:
    """The plotted rows of the gain: per budget panel its models and the team matrix.

    ``paired`` is the table ``paired``; only its rows "at n minus itself at n = 0" are
    used. ``gain`` is their mean difference (below 0: the team data lower the log-loss).
    """
    own = paired[paired["comparison"] == VS_OWN].rename(
        columns={"model": "forecaster", "tau_model": "tau", "mean_difference": "gain"}
    )
    matrix = own[own["forecaster"] == TEAM_MATRIX]
    parts = []
    for budget in budgets:
        models = own[own["budget"] == budget]
        parts.append(pd.concat([models, matrix]).assign(panel=budget))
    return pd.concat(parts, ignore_index=True)[GAIN_COLUMNS]


def gain_figure(
    numbers: pd.DataFrame, stem: Path, title: str, size: tuple[float, float]
) -> list[Path]:
    """One panel per budget: the gain of each forecaster against n with interval bars.

    The n-axis is that of ``log_loss_figure``. At n = 0 the gain is 0 by its definition,
    so each line starts on the zero line, with no marker and no bar there.
    """
    panels = list(dict.fromkeys(numbers["panel"]))
    every_n = sorted({0, *numbers["n"].unique()})
    place = {n: i for i, n in enumerate(every_n)}
    figure, axes = plt.subplots(
        1, len(panels), figsize=size, layout="constrained", sharey=True, squeeze=False
    )
    handles: dict[str, Line2D] = {}
    for axis, panel in zip(axes[0], panels, strict=True):
        rows = numbers[numbers["panel"] == panel]
        axis.axhline(0.0, color=MUTED, linewidth=0.8, linestyle="--", zorder=2)
        curves = list(dict.fromkeys(rows["forecaster"]))
        for i, name in enumerate(curves):
            series = rows[rows["forecaster"] == name].sort_values("n")
            team = name == TEAM_MATRIX
            colour, marker = (
                TRANSITION_STYLE if team else FAMILY_STYLE.get(name.split("-")[0], (MUTED, "o"))
            )
            shift = DODGE * (i - 0.5 * (len(curves) - 1))
            x = series["n"].map(place).to_numpy() + shift
            y = series["gain"].to_numpy()
            bars = np.vstack([y - series["lower"].to_numpy(), series["upper"].to_numpy() - y])
            axis.plot([place[0] + shift, x[0]], [0.0, y[0]], color=colour, linewidth=1.2, zorder=3)
            axis.errorbar(
                x,
                y,
                yerr=bars,
                color=colour,
                marker=marker,
                markersize=4,
                linewidth=1.2,
                elinewidth=0.8,
                capsize=1.5,
                zorder=4 if not team else 3,
            )
            label = TEAM_LABEL if team else name.split("-")[0]
            handles.setdefault(
                label,
                Line2D(
                    [], [], color=colour, marker=marker, markersize=4, linewidth=1.2, label=label
                ),
            )
        models = ", ".join(name for name in curves if name != TEAM_MATRIX)
        axis.set_title(f"Budget {panel}: {models}", fontsize=8.5, color=INK, loc="left")
        axis.set_xticks(range(len(every_n)), [str(n) for n in every_n])
        axis.set_xlabel("Matches of the team used for its weights, n", fontsize=8, color=INK)
        _style_axis(axis)
    axes[0][0].set_ylabel(
        "Zone log-loss at n minus at n = 0\n(nats per pass, below 0 is a gain)",
        fontsize=8,
        color=INK,
    )
    figure.legend(
        handles=list(handles.values()),
        loc="outside lower center",
        ncols=len(handles),
        frameon=False,
        fontsize=8,
    )
    figure.suptitle(title, fontsize=9.5, color=INK, x=0.01, ha="left")
    return _save(figure, stem, numbers)


def stage_figures(job: Job, split: str) -> list[Path]:
    """Write the figures of ``split`` from the tables of the stage ``metrics``."""
    open_split(job, split)
    controls = job.controls
    table_file = job.path("tables") / split / "levels.csv"
    paired_file = job.path("tables") / split / "paired.csv"
    for file in (table_file, paired_file):
        if not file.exists():
            raise StageError(f"no table {file}: run the stage 'metrics' first")
    levels = pd.read_csv(table_file)
    numbers = figure_numbers(levels, controls.budgets)
    n_passes, n_matches = int(levels["n_passes"].iloc[0]), int(levels["n_matches"].iloc[0])
    grid = ", ".join(f"{tau:g}" for tau in controls.tau_primary)
    out = job.path("figures") / split
    level = f"{100 * float(job.bootstrap['interval_level']):g}%"
    files = log_loss_figure(
        numbers,
        out / "log_loss_by_n",
        f"Team forecast with few matches: zone log-loss by n (split {split}, {n_passes:,} "
        f"sampled passes of {n_matches} matches)\n"
        f"n = 0: no team weights. Bars: {level} match-bootstrap interval of the level.\n"
        f"tau of each forecaster and n: the value of {{{grid}}} with the lowest validation "
        "log-loss.",
        (controls.figure_width, controls.figure_height),
    )
    files += gain_figure(
        gain_numbers(pd.read_csv(paired_file), controls.budgets),
        out / "gain_by_n",
        "Gain from team data: zone log-loss at n minus the same forecaster at n = 0\n"
        f"Split {split}, {n_passes:,} sampled passes of {n_matches} matches. Below 0: the team "
        "data help.\n"
        f"Bars: {level} match-bootstrap interval of the paired difference.\n"
        f"tau of each forecaster and n: the value of {{{grid}}} with the lowest validation "
        "log-loss.",
        (controls.figure_width, controls.figure_height),
    )
    record = {
        "split": split,
        "table": job.shown(table_file),
        "gain_table": job.shown(paired_file),
        "n_passes": n_passes,
        "n_matches": n_matches,
        "figures": [job.shown(file) for file in files],
        **job.provenance(),
    }
    write_json(out / "figures.json", record)
    return [*files, out / "figures.json"]
