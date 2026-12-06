"""Figures of the completion forecasts (SPEC sections 7.3 and 7.5).

For the models of two families at one budget:

- ``reliability``: forecast probability against the share of completed passes in the 15
  equal-mass bins of the ECE (stable sort by P, ``numpy.array_split``), one panel for
  each input of Phase 6B (full; start + direction), with one reference classifier next
  to the two models. From the saved forecasts of a split.
- ``completion_surface``: P(complete | s, ell, theta) of one fixed pass (a length and a
  direction of the config; direction 0 points at the opponent goal, +x) on a grid of
  start points, full input, for the two models side by side and their difference. A
  start whose end point ``s + r u(theta)`` is off the pitch is masked. The surface
  needs the class fits and the prior only, no pass of any split.

Phase 6D (SPEC 7.5, post hoc, not part of H1):

- ``logloss_by_size``: log-loss against the size of the classifier on a log scale, one
  panel per input (start only; start + direction; full): a line per family through its
  budgets at 2 q + 1, the two references as points at their size and the constant
  forecast as a dashed line. From the metric tables of a split.

Each figure is written as PDF and PNG with a CSV file of the plotted numbers, in the
style of ``cylmix.main_figures``.
"""

from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402

from cylmix.decision import xpass_metrics  # noqa: E402
from cylmix.decision.destination import StageError, open_split, write_json  # noqa: E402
from cylmix.decision.destination_figures import TRANSITION_STYLE, _draw_pitch  # noqa: E402
from cylmix.decision.xpass import (  # noqa: E402
    INPUT_KINDS,
    ClassModels,
    completion_probability,
    load_class_models,
)
from cylmix.decision.xpass_eval import (  # noqa: E402
    Forecaster,
    Job,
    Scored,
    fit_problems,
    load_scored,
    training_prior,
)
from cylmix.main_figures import (  # noqa: E402
    FALLBACK_STYLE,
    FAMILY_STYLE,
    INK,
    MUTED,
    SURFACE,
    _save,
    _style_axis,
)
from cylmix.pitch import PITCH_LENGTH, PITCH_WIDTH, on_pitch  # noqa: E402

INPUT_TITLES: dict[str, str] = {
    "full": "Full input (start, length, direction)",
    "prepass": "Start + direction input",
    "start": "Start-only input",
}
# Panels of the figure of log-loss against size, from the least to the most input.
SIZE_PANELS: tuple[str, ...] = ("start", "prepass", "full")
SIZE_TITLES: dict[str, str] = {
    "start": "Start only",
    "prepass": "Start + direction",
    "full": "Full (start, length, direction)",
}
# The reference classifier has the colour and the marker that no family uses.
REFERENCE_STYLE: tuple[str, str] = TRANSITION_STYLE
PROBABILITY_COLOURS = "viridis"
DIFFERENCE_COLOURS = "RdBu_r"
SMOKE_TITLE = "SMOKE RUN on a subsample, not a result.\n"


def figure_models(job: Job) -> list[Forecaster]:
    """The mixtures of the figure families at the figure budget, in config order."""
    controls = job.controls
    by_family = {m.family: m for m in job.mixtures() if m.budget == controls.figure_budget}
    missing = [family for family in controls.figure_families if family not in by_family]
    if missing:
        raise StageError(f"no model of {missing} at the budget {controls.figure_budget}")
    return [by_family[family] for family in controls.figure_families]


def _style(job: Job, name: str) -> tuple[str, str]:
    if name == job.controls.figure_reference:
        return REFERENCE_STYLE
    return FAMILY_STYLE.get(name.split("-")[0], FALLBACK_STYLE)


# ----- reliability ---------------------------------------------------------------------


def reliability_numbers(
    forecasts: Mapping[tuple[str, str], np.ndarray], y: np.ndarray, n_bins: int
) -> pd.DataFrame:
    """One row per forecaster, input and bin: ``n``, mean forecast, share completed."""
    frames = []
    for (name, input), probability in forecasts.items():
        bins = xpass_metrics.reliability_bins(probability, y, n_bins)
        frame = pd.DataFrame({"input": input, "forecaster": name, "bin": np.arange(n_bins), **bins})
        frames.append(frame.assign(ece=xpass_metrics.bins_ece(bins)))
    return pd.concat(frames, ignore_index=True)


def reliability_figure(job: Job, numbers: pd.DataFrame, stem: Path, title: str) -> list[Path]:
    """One panel per input: the equal-mass bins of each forecaster and the diagonal."""
    figure, axes = plt.subplots(
        1, len(INPUT_KINDS), figsize=(7.1, 3.9), layout="constrained", squeeze=False
    )
    drawn = numbers[numbers["n"] > 0]
    low = float(min(drawn["mean_probability"].min(), drawn["mean_outcome"].min(), 0.95)) - 0.03
    low = max(low, 0.0)
    handles: dict[str, Any] = {}
    for axis, input in zip(axes[0], INPUT_KINDS, strict=True):
        axis.plot([low, 1.0], [low, 1.0], color=MUTED, linewidth=0.8, linestyle="--", zorder=1)
        for name, rows in drawn[drawn["input"] == input].groupby("forecaster", sort=False):
            colour, marker = _style(job, name)
            (handles[name],) = axis.plot(
                rows["mean_probability"],
                rows["mean_outcome"],
                color=colour,
                marker=marker,
                linewidth=1.2,
                markersize=4.5,
                markeredgecolor=SURFACE,
                markeredgewidth=0.6,
                label=name,
                zorder=3,
            )
        axis.set_xlim(low, 1.0)
        axis.set_ylim(low, 1.0)
        axis.set_aspect("equal")
        axis.set_title(INPUT_TITLES[input], fontsize=8.5, color=INK, loc="left")
        axis.set_xlabel("Forecast P(complete), mean of the bin", fontsize=8, color=INK)
        _style_axis(axis)
        axis.grid(axis="x", color="#e3e3e3", linewidth=0.6)
    axes[0][0].set_ylabel("Share of completed passes in the bin", fontsize=8, color=INK)
    figure.legend(
        handles=list(handles.values()),
        loc="outside lower center",
        ncols=len(handles),
        frameon=False,
        fontsize=8,
    )
    figure.suptitle(title, fontsize=9, color=INK, x=0.01, ha="left")
    return _save(figure, stem, numbers)


def reliability_stage(job: Job, split: str, scored: Scored) -> list[Path]:
    """Write the reliability diagram of ``split`` and a record of it."""
    names = [m.name for m in figure_models(job)] + [job.controls.figure_reference]
    forecasts = {}
    for input in INPUT_KINDS:
        for name in names:
            if (name, input) not in scored.probability:
                raise StageError(f"no forecast of {name} ({input}) on {split}: run 'predict'")
            forecasts[(name, input)] = scored.probability[(name, input)]
    numbers = reliability_numbers(forecasts, scored.y, job.controls.ece_bins)
    out = job.path("figures") / split
    what = f"budget {job.controls.figure_budget}, split {split}, {len(scored.ids):,} passes"
    files = reliability_figure(
        job,
        numbers,
        out / "reliability",
        f"{SMOKE_TITLE if job.smoke else ''}Reliability of the completion forecasts ({what})\n"
        f"{job.controls.ece_bins} bins with the same number of passes, as in the ECE.",
    )
    write_json(
        out / "figures.json",
        {
            "split": split,
            "budget": job.controls.figure_budget,
            "forecasters": names,
            "n": int(len(scored.ids)),
            "ece_bins": job.controls.ece_bins,
            "figures": [job.shown(file) for file in files],
            **job.provenance(),
        },
    )
    return [*files, out / "figures.json"]


# ----- completion surface --------------------------------------------------------------


def surface_grid(step: float) -> tuple[np.ndarray, np.ndarray]:
    """Cell centres of a grid over the pitch with cells of about ``step`` metres."""
    n_x, n_y = round(PITCH_LENGTH / step), round(PITCH_WIDTH / step)
    x = (np.arange(n_x) + 0.5) * PITCH_LENGTH / n_x
    y = (np.arange(n_y) + 0.5) * PITCH_WIDTH / n_y
    return x, y


def surface_numbers(
    models: Mapping[str, ClassModels],
    prior: float,
    length: float,
    direction: float,
    step: float,
) -> pd.DataFrame:
    """P(complete) of the fixed pass at each start of the grid, one column per model.

    Columns: ``s_x, s_y``, the end point ``e_x, e_y``, ``masked`` (the end point is off
    the pitch) and the probability of each model. The full input: z = (s, log length).
    """
    x, y = surface_grid(step)
    s_x, s_y = (grid.ravel() for grid in np.meshgrid(x, y, indexing="ij"))
    z = np.column_stack([s_x, s_y, np.full(s_x.size, np.log(length))])
    theta = np.full(s_x.size, direction)
    end = np.column_stack([s_x + length * np.cos(direction), s_y + length * np.sin(direction)])
    table = pd.DataFrame(
        {"s_x": s_x, "s_y": s_y, "e_x": end[:, 0], "e_y": end[:, 1], "masked": ~on_pitch(end)}
    )
    for name, pair in models.items():
        table[name] = completion_probability(
            pair.completed, pair.failed, prior, z, theta, input="full"
        ).probability
    return table


def _cells(table: pd.DataFrame, column: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Edges of the grid and the masked values of ``column`` as an array (y, x)."""
    x, y = np.unique(table["s_x"]), np.unique(table["s_y"])
    values = table[column].to_numpy().reshape(x.size, y.size).T
    masked = table["masked"].to_numpy().reshape(x.size, y.size).T
    edges_x = np.linspace(0.0, PITCH_LENGTH, x.size + 1)
    edges_y = np.linspace(0.0, PITCH_WIDTH, y.size + 1)
    return edges_x, edges_y, np.ma.masked_array(values, mask=masked)


def surface_figure(table: pd.DataFrame, names: Sequence[str], stem: Path, title: str) -> list[Path]:
    """The surface of each model and the difference "last model minus first model"."""
    first, last = names[0], names[-1]
    numbers = table.assign(difference=table[last] - table[first])
    shown = numbers[~numbers["masked"]]
    low = float(shown[list(names)].min().min())
    high = float(shown[list(names)].max().max())
    limit = float(np.abs(shown["difference"]).max()) or 1.0
    figure, axes = plt.subplots(1, len(names) + 1, figsize=(10.2, 2.9), layout="constrained")
    for axis, name in zip(axes, names, strict=False):
        mesh = axis.pcolormesh(
            *_cells(numbers, name), cmap=PROBABILITY_COLOURS, vmin=low, vmax=high, rasterized=True
        )
        axis.set_title(name, fontsize=8.5, color=INK, loc="left")
        _draw_pitch(axis)
    bar = figure.colorbar(mesh, ax=list(axes[: len(names)]), shrink=0.85, pad=0.02)
    bar.set_label("P(complete)", fontsize=8, color=INK)
    bar.ax.tick_params(labelsize=7.5)
    mesh = axes[-1].pcolormesh(
        *_cells(numbers, "difference"),
        cmap=DIFFERENCE_COLOURS,
        norm=TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit),
        rasterized=True,
    )
    axes[-1].set_title(f"{last} minus {first}", fontsize=8.5, color=INK, loc="left")
    _draw_pitch(axes[-1])
    bar = figure.colorbar(mesh, ax=axes[-1], shrink=0.85, pad=0.02)
    bar.set_label("Difference of P(complete)", fontsize=8, color=INK)
    bar.ax.tick_params(labelsize=7.5)
    figure.suptitle(title, fontsize=9, color=INK, x=0.01, ha="left")
    return _save(figure, stem, numbers)


def surface_stage(job: Job) -> list[Path]:
    """Write the completion surface of the figure models and a record of it."""
    specs = figure_models(job)
    for spec in specs:
        blocking, _ = fit_problems(job, spec)
        if blocking:
            raise StageError(f"the completion surface needs {spec.name}: {'; '.join(blocking)}")
    models = {spec.name: load_class_models(spec.name, job.models_dir()) for spec in specs}
    prior = training_prior(job)
    surface = job.controls.surface
    length, direction, step = surface["length_m"], surface["direction_rad"], surface["step_m"]
    table = surface_numbers(models, prior, length, direction, step)
    names = [spec.name for spec in specs]
    out = job.path("figures")
    files = surface_figure(
        table,
        names,
        out / "completion_surface",
        f"{SMOKE_TITLE if job.smoke else ''}P(complete) of a pass of {length:g} m in the "
        f"direction {direction:g} rad, by start point (full input, budget "
        f"{job.controls.figure_budget}).\n"
        "Direction 0 = straight at the opponent goal, to the right. "
        "Blank: the end point is off the pitch.",
    )
    write_json(
        out / "completion_surface.json",
        {
            "models": names,
            "input": "full",
            "length_m": length,
            "ell": float(np.log(length)),
            "direction_rad": direction,
            "direction_rule": "theta = atan2(e_y - s_y, e_x - s_x); 0 points at the opponent "
            "goal (+x)",
            "step_m": step,
            "n_cells": int(len(table)),
            "n_masked": int(table["masked"].sum()),
            "prior_completed": prior,
            "difference": f"{names[-1]} minus {names[0]}",
            "figures": [job.shown(file) for file in files],
            **job.provenance(),
        },
    )
    return [*files, out / "completion_surface.json"]


def stage_figures(job: Job, split: str) -> list[Path]:
    """The reliability diagram of ``split`` and the completion surface."""
    open_split(job, split)
    scored = load_scored(job, split)
    return [*reliability_stage(job, split, scored), *surface_stage(job)]


# ----- log-loss against size (Phase 6D) ------------------------------------------------


def size_numbers(job: Job, split: str) -> pd.DataFrame:
    """The plotted numbers: one row per forecaster and input of the metric tables."""
    folder = job.path("tables") / split
    frames = []
    for input in SIZE_PANELS:
        file = folder / f"metrics_{input}.csv"
        if not file.exists():
            raise StageError(f"no table {file}: write the metric tables first")
        table = pd.read_csv(file)
        if table["size"].isna().any():
            raise StageError(f"{file} has a forecaster without a size")
        frames.append(
            table[["input", "kind", "family", "budget", "forecaster", "size", "log_loss"]]
        )
    return pd.concat(frames, ignore_index=True)


def logloss_by_size_figure(job: Job, numbers: pd.DataFrame, stem: Path, title: str) -> list[Path]:
    """Three panels: log-loss against size (log scale), families, references, constant."""
    figure, axes = plt.subplots(
        1, len(SIZE_PANELS), figsize=(7.1, 3.2), layout="constrained", squeeze=False
    )
    handles: dict[str, Any] = {}
    for axis, input in zip(axes[0], SIZE_PANELS, strict=True):
        rows = numbers[numbers["input"] == input]
        mixtures = rows[rows["kind"] == "mixture"]
        for family, line in mixtures.groupby("family", sort=False):
            colour, marker = FAMILY_STYLE.get(family, FALLBACK_STYLE)
            line = line.sort_values("size")
            (handles[family],) = axis.plot(
                line["size"],
                line["log_loss"],
                color=colour,
                marker=marker,
                linewidth=1.2,
                markersize=4.0,
                markeredgecolor=SURFACE,
                markeredgewidth=0.6,
                label=family,
                zorder=3,
            )
        for name, marker in (("logistic", "P"), ("boosting", "X")):
            point = rows[rows["forecaster"] == name]
            if len(point):
                (handles[name],) = axis.plot(
                    point["size"],
                    point["log_loss"],
                    linestyle="none",
                    marker=marker,
                    markersize=6.0,
                    color=REFERENCE_STYLE[0] if name == "boosting" else INK,
                    markeredgecolor=SURFACE,
                    markeredgewidth=0.6,
                    label=name,
                    zorder=4,
                )
        floor = rows[rows["kind"] == "floor"]
        if len(floor):
            handles["constant P = pi_1"] = axis.axhline(
                float(floor["log_loss"].iloc[0]),
                color=MUTED,
                linewidth=0.9,
                linestyle="--",
                label="constant P = pi_1",
                zorder=1,
            )
        axis.set_xscale("log")
        axis.set_title(SIZE_TITLES[input], fontsize=8.5, color=INK, loc="left")
        axis.set_xlabel("Size (numbers stored, log scale)", fontsize=8, color=INK)
        _style_axis(axis)
    axes[0][0].set_ylabel("Log-loss (lower is better)", fontsize=8, color=INK)
    figure.legend(
        handles=list(handles.values()),
        loc="outside lower center",
        ncols=min(len(handles), 7),
        frameon=False,
        fontsize=7.5,
    )
    figure.suptitle(title, fontsize=9, color=INK, x=0.01, ha="left")
    return _save(figure, stem, numbers)


def logloss_by_size_stage(job: Job, split: str) -> list[Path]:
    """Write ``logloss_by_size`` of ``split`` (PDF, PNG and the plotted numbers)."""
    numbers = size_numbers(job, split)
    out = job.path("figures") / split
    n = int(pd.read_csv(job.path("tables") / split / "metrics_full.csv")["n"].iloc[0])
    title = (
        f"{SMOKE_TITLE if job.smoke else ''}Log-loss against size of the completion "
        f"forecasts (split {split}, {n:,} passes; post hoc, not part of H1)\n"
        "Mixtures at 2 q + 1; logistic: coefficients + intercept; boosting: 2 x splits + "
        "leaves + 1."
    )
    files = logloss_by_size_figure(job, numbers, out / "logloss_by_size", title)
    write_json(
        out / "logloss_by_size.json",
        {
            "split": split,
            "label": "post hoc, not part of H1",
            "inputs": list(SIZE_PANELS),
            "source": [
                job.shown(job.path("tables") / split / f"metrics_{i}.csv") for i in SIZE_PANELS
            ],
            "figures": [job.shown(file) for file in files],
            **job.provenance(),
        },
    )
    return [*files, out / "logloss_by_size.json"]
