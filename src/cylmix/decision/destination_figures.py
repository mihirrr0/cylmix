"""Figures of the zone forecasts (SPEC sections 7.1 and 7.2).

For the transition matrix and the models of two families at one budget:

- ``reliability``: forecast probability against observed frequency. Most of the N * 192
  pass-zone pairs have a probability near 0, so the two panels over all pairs have
  logarithmic axes: the 15 equal-mass bins of the ECE, and bins of fixed width in
  log10(p), which show the range of the larger probabilities. A third panel has the 15
  equal-mass bins of the top-label ECE on linear axes. A bin with no realized zone has
  an observed frequency of 0 and no place on a logarithmic axis: it is drawn as a
  triangle on the lower edge of the panel. A bin with fewer than ``MIN_BIN_PAIRS`` pairs
  has a hollow marker, because its observed frequency is a rough estimate. The CSV file
  has the number of pairs and the kind of marker of every bin.
- ``manager``: for three start points, the share of the real end points by zone (passes
  of the split that start within a radius of the point) next to the forecast maps. The
  maps of the models are computed at the exact point.
- ``xt_by_start_zone``: mean predicted endpoint value ``sum_z P(z | s) xT(z)`` against
  mean realized xT(end zone) of the sampled passes of each start zone, with the root mean
  square gap between the two means over the start zones, weighted by the passes of each
  zone and without weights. (The file keeps its name; the words a reader sees follow
  SPEC 7.5.)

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
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.patches import Arc, Rectangle  # noqa: E402

from cylmix.decision import metrics as zone_metrics  # noqa: E402
from cylmix.decision.baselines import load_baselines  # noqa: E402
from cylmix.decision.destination import (  # noqa: E402
    TRANSITION,
    Job,
    StageError,
    baseline_forecasts,
    open_split,
    read_sample,
    read_split,
    read_zones,
    write_json,
)
from cylmix.decision.xt import load_xt  # noqa: E402
from cylmix.decision.zones import zone_probabilities  # noqa: E402
from cylmix.main_figures import (  # noqa: E402
    FAMILY_STYLE,
    GRID,
    INK,
    MUTED,
    SURFACE,
    _save,
    _style_axis,
)
from cylmix.models import model_from_json  # noqa: E402
from cylmix.pitch import (  # noqa: E402
    N_ZONES,
    PITCH_LENGTH,
    PITCH_WIDTH,
    ZONES_X,
    ZONES_Y,
    zone_edges,
    zone_index,
)

# The baseline has a colour and a marker that no family uses.
TRANSITION_STYLE: tuple[str, str] = ("#009E73", "X")
TRANSITION_LABEL = "Transition matrix"
REAL_LABEL = "Real end points"
# One hue from light to dark for a probability map.
MAP_COLOURS = "Blues"
PAIRS_EQUAL = "pairs, equal-mass bins"
PAIRS_FIXED = "pairs, fixed log10 bins"
TOP_LABEL = "top label, equal-mass bins"
# A bin with fewer pairs than this has a hollow marker in the reliability diagram: with
# 1,000 pairs the standard error of an observed frequency is at most 0.016.
MIN_BIN_PAIRS = 1000
# How a bin is drawn (column ``mark`` of the CSV file).
FILLED = "filled"
HOLLOW = "hollow"
ZERO_EDGE = "lower edge"
EMPTY = "empty"
RELIABILITY_COLUMNS: list[str] = ["forecaster", "panel", *zone_metrics.BIN_COLUMNS, "mark"]
MAP_COLUMNS: list[str] = [
    "location",
    "x",
    "y",
    "forecaster",
    "n_real_passes",
    "zone",
    "i_x",
    "i_y",
    "probability",
]
XT_GAP_COLUMNS: list[str] = ["rms_gap_pass_weighted", "rms_gap_unweighted"]
XT_COLUMNS: list[str] = [
    "forecaster",
    "start_zone",
    "n",
    "mean_forecast",
    "mean_realized",
    *XT_GAP_COLUMNS,
]
# Lengths of the pitch markings in metres.
BOX_DEPTH, BOX_WIDTH, CIRCLE_RADIUS = 16.5, 40.32, 9.15


def _style(name: str) -> tuple[str, str]:
    if name == TRANSITION:
        return TRANSITION_STYLE
    return FAMILY_STYLE.get(name.split("-")[0], (MUTED, "o"))


def _label(name: str) -> str:
    return TRANSITION_LABEL if name == TRANSITION else name


# ----- reliability ---------------------------------------------------------------------


def reliability_numbers(
    forecasts: Mapping[str, np.ndarray],
    end_zones: np.ndarray,
    n_bins: int,
    bins_per_decade: int,
    lowest_decade: int,
) -> pd.DataFrame:
    """The bins of the three panels for each floored forecast (N, 192).

    ``mark`` says how the figure draws the bin: ``empty`` (no pair, not drawn),
    ``lower edge`` (observed frequency 0 in a panel with logarithmic axes), ``hollow``
    (fewer than ``MIN_BIN_PAIRS`` pairs) or ``filled``.
    """
    edges = np.logspace(lowest_decade, 0, -lowest_decade * bins_per_decade + 1)
    parts = []
    for name, p in forecasts.items():
        tables = {
            PAIRS_EQUAL: zone_metrics.pair_bins(p, end_zones, n_bins),
            PAIRS_FIXED: zone_metrics.fixed_bins(
                p.ravel(), zone_metrics.pair_outcomes(p, end_zones), edges
            ),
            TOP_LABEL: zone_metrics.top_label_bins(p, end_zones, n_bins),
        }
        for panel, bins in tables.items():
            table = pd.DataFrame(bins).assign(forecaster=name, panel=panel)
            table["mark"] = bin_marks(table, logarithmic=panel != TOP_LABEL)
            parts.append(table)
    return pd.concat(parts, ignore_index=True)[RELIABILITY_COLUMNS]


def bin_marks(bins: pd.DataFrame, logarithmic: bool) -> np.ndarray:
    """The kind of marker of each bin (see ``reliability_numbers``)."""
    small = np.where(bins["n"] < MIN_BIN_PAIRS, HOLLOW, FILLED)
    zero = logarithmic & (bins["mean_outcome"] == 0).to_numpy()
    return np.where(bins["n"] == 0, EMPTY, np.where(zero, ZERO_EDGE, small))


def reliability_figure(numbers: pd.DataFrame, stem: Path, title: str) -> list[Path]:
    """Three panels: all pairs (two kinds of bins, log-log) and the top label (linear).

    The line of a forecaster joins its bins with an observed frequency above 0 (all bins
    on linear axes). Filled marker: at least ``MIN_BIN_PAIRS`` pairs in the bin. Hollow
    marker: fewer. Triangle on the lower edge: observed frequency 0, at the mean forecast
    probability of the bin (at the left edge if that is below the axis).
    """
    panels = [
        (PAIRS_EQUAL, "All pass-zone pairs, 15 equal-mass bins", True),
        (PAIRS_FIXED, "All pass-zone pairs, bins of equal width in log p", True),
        (TOP_LABEL, "Most likely zone, 15 equal-mass bins", False),
    ]
    figure, axes = plt.subplots(1, 3, figsize=(10.2, 3.9), layout="constrained")
    for axis, (panel, text, logarithmic) in zip(axes, panels, strict=True):
        rows = numbers[(numbers["panel"] == panel) & (numbers["mark"] != EMPTY)]
        joined = rows[rows["mark"] != ZERO_EDGE]
        if joined.empty:
            low, high = (1.0e-6, 1.0) if logarithmic else (0.0, 1.0)
        else:
            both = joined[["mean_probability", "mean_outcome"]].to_numpy()
            low, high = (both.min() / 2, 1.0) if logarithmic else (0.0, both.max() * 1.08)
        axis.plot([low, high], [low, high], color=MUTED, linewidth=0.8, linestyle="--", zorder=1)
        for name, series in rows.groupby("forecaster", sort=False):
            colour, marker = _style(name)
            line = series[series["mark"] != ZERO_EDGE]
            axis.plot(
                line["mean_probability"],
                line["mean_outcome"],
                color=colour,
                linewidth=1.2,
                zorder=3,
            )
            for mark, face in ((FILLED, colour), (HOLLOW, SURFACE)):
                points = series[series["mark"] == mark]
                axis.scatter(
                    points["mean_probability"],
                    points["mean_outcome"],
                    s=22,
                    marker=marker,
                    facecolor=face,
                    edgecolor=SURFACE if mark == FILLED else colour,
                    linewidths=0.5 if mark == FILLED else 1.0,
                    zorder=4,
                )
            zero = series[series["mark"] == ZERO_EDGE]
            axis.scatter(
                np.maximum(zero["mean_probability"], low),
                np.full(len(zero), low),
                s=26,
                marker="v",
                facecolor=SURFACE,
                edgecolor=colour,
                linewidths=1.0,
                clip_on=False,
                zorder=5,
            )
        if logarithmic:
            axis.set_xscale("log")
            axis.set_yscale("log")
        axis.set_xlim(low, high)
        axis.set_ylim(low, high)
        _style_axis(axis)
        axis.grid(axis="x", color=GRID, linewidth=0.6)
        axis.set_title(text, fontsize=8.5, color=INK, loc="left")
        axis.set_xlabel("Mean forecast probability of the bin", fontsize=8, color=INK)
    axes[0].set_ylabel("Observed frequency", fontsize=8, color=INK)

    def key(marker: str, colour: str, face: str, label: str, line: bool = False) -> Line2D:
        return Line2D(
            [],
            [],
            color=colour,
            marker=marker,
            markersize=5,
            markerfacecolor=face,
            markeredgecolor=colour if face == SURFACE else SURFACE,
            linewidth=1.2 if line else 0,
            label=label,
        )

    names = list(dict.fromkeys(numbers["forecaster"]))
    handles = [
        key(_style(name)[1], _style(name)[0], _style(name)[0], _label(name), True) for name in names
    ]
    handles += [
        key("o", MUTED, SURFACE, f"hollow: fewer than {MIN_BIN_PAIRS:,} pairs in the bin"),
        key("v", MUTED, SURFACE, "on the lower edge: observed frequency 0"),
    ]
    figure.legend(
        handles=handles, loc="outside lower center", ncols=len(handles), frameon=False, fontsize=8
    )
    figure.suptitle(title, fontsize=9.5, color=INK, x=0.01, ha="left")
    return _save(figure, stem, numbers)


# ----- manager figure ------------------------------------------------------------------


def _draw_pitch(axis: plt.Axes) -> None:
    line = {"edgecolor": INK, "facecolor": "none", "linewidth": 0.7, "zorder": 4}
    axis.add_patch(Rectangle((0, 0), PITCH_LENGTH, PITCH_WIDTH, **line))
    axis.plot([PITCH_LENGTH / 2] * 2, [0, PITCH_WIDTH], color=INK, linewidth=0.7, zorder=4)
    for x0 in (0.0, PITCH_LENGTH - BOX_DEPTH):
        axis.add_patch(Rectangle((x0, (PITCH_WIDTH - BOX_WIDTH) / 2), BOX_DEPTH, BOX_WIDTH, **line))
    axis.add_patch(
        Arc(
            (PITCH_LENGTH / 2, PITCH_WIDTH / 2),
            2 * CIRCLE_RADIUS,
            2 * CIRCLE_RADIUS,
            edgecolor=INK,
            linewidth=0.7,
            zorder=4,
        )
    )
    axis.set_xlim(-1.5, PITCH_LENGTH + 1.5)
    axis.set_ylim(-1.5, PITCH_WIDTH + 1.5)
    axis.set_aspect("equal")
    axis.set_xticks([])
    axis.set_yticks([])
    for side in axis.spines.values():
        side.set_visible(False)


def zone_shares(points: np.ndarray) -> np.ndarray:
    """Share of the points in each zone, shape (192,); all 0 when there is no point."""
    zones = zone_index(points)
    counts = np.bincount(zones[zones >= 0], minlength=N_ZONES)
    return counts / max(counts.sum(), 1)


def manager_numbers(
    maps: Mapping[str, Mapping[str, np.ndarray]],
    locations: Sequence[Any],
    n_real: Mapping[str, int],
) -> pd.DataFrame:
    """Long table of the maps: one row per location, forecaster and zone."""
    zones = np.arange(N_ZONES)
    parts = [
        pd.DataFrame(
            {
                "location": location.name,
                "x": location.x,
                "y": location.y,
                "forecaster": name,
                "n_real_passes": n_real[location.name],
                "zone": zones,
                "i_x": zones // ZONES_Y,
                "i_y": zones % ZONES_Y,
                "probability": values,
            }
        )
        for location in locations
        for name, values in maps[location.name].items()
    ]
    return pd.concat(parts, ignore_index=True)[MAP_COLUMNS]


def manager_figure(
    maps: Mapping[str, Mapping[str, np.ndarray]],
    end_points: Mapping[str, np.ndarray],
    locations: Sequence[Any],
    radius: float,
    stem: Path,
    numbers: pd.DataFrame,
) -> list[Path]:
    """One row per start point: real end points, then one forecast map per forecaster.

    The panels of one row share the colour scale. The left touchline of the attacking
    team is at the top (y = 68 m); the team attacks to the right.
    """
    x_edges, y_edges = zone_edges()
    names = list(next(iter(maps.values())))
    figure, axes = plt.subplots(
        len(locations),
        len(names),
        figsize=(2.55 * len(names), 1.9 * len(locations) + 0.5),
        layout="constrained",
        squeeze=False,
    )
    for row, location in enumerate(locations):
        top = max(float(values.max()) for values in maps[location.name].values())
        for column, name in enumerate(names):
            axis = axes[row, column]
            grid = maps[location.name][name].reshape(ZONES_X, ZONES_Y)
            mesh = axis.pcolormesh(
                x_edges, y_edges, grid.T, cmap=MAP_COLOURS, vmin=0.0, vmax=top, zorder=1
            )
            _draw_pitch(axis)
            if name == REAL_LABEL:
                points = end_points[location.name]
                axis.scatter(
                    points[:, 0], points[:, 1], s=2.5, color=INK, alpha=0.45, linewidths=0, zorder=5
                )
            axis.scatter(
                [location.x],
                [location.y],
                s=34,
                marker="o",
                facecolor=SURFACE,
                edgecolor=INK,
                linewidths=1.3,
                zorder=6,
            )
            if row == 0:
                axis.set_title(_label(name), fontsize=8.5, color=INK)
            if column == 0:
                n = end_points[location.name].shape[0]
                axis.set_ylabel(
                    f"{location.label}\n({location.x:g}, {location.y:g}) m, n = {n}",
                    fontsize=7.5,
                    color=INK,
                )
        bar = figure.colorbar(mesh, ax=axes[row, :], shrink=0.85, pad=0.01, aspect=18)
        bar.set_label("Probability of the end zone", fontsize=7.5, color=INK)
        bar.ax.tick_params(labelsize=7, colors=INK, length=2)
        bar.outline.set_visible(False)
    figure.suptitle(
        "Where does the pass go? White dot: start point. Attack to the right. Dots in the "
        f"first column: end points of real passes that start within {radius:g} m.",
        fontsize=8.5,
        color=INK,
        x=0.01,
        ha="left",
    )
    return _save(figure, stem, numbers)


# ----- xT by start zone ----------------------------------------------------------------


def xt_numbers(
    forecasts: Mapping[str, np.ndarray],
    start_zones: np.ndarray,
    end_zones: np.ndarray,
    xt: np.ndarray,
) -> pd.DataFrame:
    """Per forecaster and start zone: passes, mean predicted endpoint value, mean realized
    xT(end zone), from the floored zone forecasts (N, 192) (``endpoint_numbers``)."""
    endpoint = {name: zone_metrics.xt_forecast(p, xt) for name, p in forecasts.items()}
    return endpoint_numbers(endpoint, start_zones, end_zones, xt)


def endpoint_numbers(
    endpoint: Mapping[str, np.ndarray],
    start_zones: np.ndarray,
    end_zones: np.ndarray,
    xt: np.ndarray,
) -> pd.DataFrame:
    """Per forecaster and start zone: passes, mean predicted endpoint value, mean realized
    xT(end zone).

    ``endpoint[name]`` is the predicted endpoint value ``sum_z P(z | s) xT(z)`` of each
    pass (N,). The two last columns repeat, in every row of a forecaster, the root mean
    square gap between the two means over its start zones: weighted by the passes of each
    zone, and with the same weight for every zone (``xt_gaps``).
    """
    counts = np.bincount(start_zones, minlength=N_ZONES)
    realized = np.bincount(start_zones, zone_metrics.xt_realized(end_zones, xt), N_ZONES)
    parts = []
    for name, values in endpoint.items():
        forecast = np.bincount(start_zones, values, N_ZONES)
        used = counts > 0
        table = pd.DataFrame(
            {
                "forecaster": name,
                "start_zone": np.flatnonzero(used),
                "n": counts[used],
                "mean_forecast": forecast[used] / counts[used],
                "mean_realized": realized[used] / counts[used],
            }
        )
        gap = np.square(table["mean_forecast"] - table["mean_realized"])
        table[XT_GAP_COLUMNS[0]] = float(np.sqrt(np.average(gap, weights=table["n"])))
        table[XT_GAP_COLUMNS[1]] = float(np.sqrt(gap.mean()))
        parts.append(table)
    return pd.concat(parts, ignore_index=True)[XT_COLUMNS]


def xt_title(what: str) -> str:
    """Title of the figure of the predicted endpoint value by start zone."""
    return (
        f"Predicted endpoint value against realized xT of the end zone, by start zone ({what})\n"
        "Predicted endpoint value = sum over the zones of P(z | s) xT(z). Marker area = passes.\n"
        "RMS gap: root mean square over the start zones of mean predicted minus mean realized."
    )


def figure_what(budget: str, split: str, n_sampled: int) -> str:
    """The part of a title that names the budget, the split and the sampled passes."""
    return f"budget {budget}, split {split}, {n_sampled} sampled passes"


def xt_gaps(numbers: pd.DataFrame) -> dict[str, dict[str, float]]:
    """Per forecaster: the two root mean square gaps of the zone means of ``xt_numbers``."""
    first = numbers.groupby("forecaster", sort=False)[XT_GAP_COLUMNS].first()
    return {name: {c: float(row[c]) for c in XT_GAP_COLUMNS} for name, row in first.iterrows()}


def xt_figure(numbers: pd.DataFrame, stem: Path, title: str) -> list[Path]:
    """One panel per forecaster: a point per start zone, area by its number of passes.

    The axes are logarithmic, because the xT of most zones is far below that of the zones
    near the goal. A start zone with a mean of 0 is in the CSV file only.
    """
    names = list(dict.fromkeys(numbers["forecaster"]))
    figure, axes = plt.subplots(
        1,
        len(names),
        figsize=(3.3 * len(names), 3.8),
        layout="constrained",
        sharex=True,
        sharey=True,
        squeeze=False,
    )
    shown = numbers[(numbers["mean_forecast"] > 0) & (numbers["mean_realized"] > 0)]
    both = shown[["mean_forecast", "mean_realized"]].to_numpy()
    low, top = (both.min() / 1.3, both.max() * 1.3) if both.size else (1e-3, 1.0)
    largest = float(numbers["n"].max())
    gaps = xt_gaps(numbers)
    for axis, name in zip(axes[0], names, strict=True):
        rows = shown[shown["forecaster"] == name]
        colour, marker = _style(name)
        axis.plot([low, top], [low, top], color=MUTED, linewidth=0.8, linestyle="--", zorder=1)
        axis.scatter(
            rows["mean_forecast"],
            rows["mean_realized"],
            s=6 + 40 * rows["n"] / largest,
            color=colour,
            marker=marker,
            alpha=0.75,
            edgecolors=SURFACE,
            linewidths=0.4,
            zorder=3,
        )
        axis.set_title(
            f"{_label(name)}\n"
            f"RMS gap, weighted by passes: {gaps[name][XT_GAP_COLUMNS[0]]:.5f}\n"
            f"RMS gap, unweighted: {gaps[name][XT_GAP_COLUMNS[1]]:.5f}",
            fontsize=8.5,
            color=INK,
            loc="left",
        )
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlim(low, top)
        axis.set_ylim(low, top)
        axis.set_aspect("equal")
        _style_axis(axis)
        axis.grid(axis="x", color=GRID, linewidth=0.6)
        axis.set_xlabel("Mean predicted endpoint value", fontsize=8, color=INK)
    axes[0, 0].set_ylabel("Mean realized xT of the end zone", fontsize=8, color=INK)
    figure.suptitle(title, fontsize=9.5, color=INK, x=0.01, ha="left")
    return _save(figure, stem, numbers)


# ----- the stage -----------------------------------------------------------------------


def stage_figures(job: Job, split: str) -> list[Path]:
    """Write the three figures of ``split`` and a record of the run."""
    locked = open_split(job, split)
    controls = job.controls
    budgets = {budget.name: budget for budget in job.main.budgets}
    if controls.figure_budget not in budgets:
        raise StageError(f"the figure budget {controls.figure_budget} is not a budget")
    specs = [budgets[controls.figure_budget].models[f] for f in controls.figure_families]
    out = job.path("figures") / split
    sample = read_sample(job, split)
    end_zones = sample["end_zone"].to_numpy()
    start_zones = sample["start_zone"].to_numpy()
    xt = load_xt(job.path("xt")).values
    baselines = load_baselines(job.path("baselines"))

    raw = {TRANSITION: baseline_forecasts(baselines, sample)[TRANSITION]}
    for spec in specs:
        if not job.zones_file(spec.name, split).exists():
            raise StageError(f"no zone file of {spec.name} on {split}: run the stage 'zones'")
        raw[spec.name] = read_zones(job, spec.name, split, sample)["probabilities"]
    # The zero rule comes before every metric, so the figures show the floored forecasts.
    forecasts = {
        name: zone_metrics.floor_probabilities(p, controls.floor) for name, p in raw.items()
    }
    what = figure_what(controls.figure_budget, split, len(sample))

    files = reliability_figure(
        reliability_numbers(
            forecasts,
            end_zones,
            controls.ece_bins,
            controls.bins_per_decade,
            controls.lowest_decade,
        ),
        out / "reliability",
        f"Reliability of the zone forecasts ({what})",
    )
    xt_table = xt_numbers(forecasts, start_zones, end_zones, xt)
    files += xt_figure(
        xt_table,
        out / "xt_by_start_zone",
        xt_title(what),
    )

    passes = read_split(job, split, ["s_x", "s_y", "e_x", "e_y"], out, locked)
    start = passes[["s_x", "s_y"]].to_numpy(dtype=float)
    end = passes[["e_x", "e_y"]].to_numpy(dtype=float)
    models = {spec.name: model_from_json(job.model_file(spec.name).read_text()) for spec in specs}
    n_panel = job.zone_controls.panel_nodes
    maps: dict[str, dict[str, np.ndarray]] = {}
    end_points: dict[str, np.ndarray] = {}
    for location in controls.figure_locations:
        point = np.array([[location.x, location.y]])
        near = np.hypot(*(start - point).T) <= controls.figure_radius
        end_points[location.name] = end[near]
        maps[location.name] = {
            REAL_LABEL: zone_shares(end[near]),
            TRANSITION: baselines.transition.predict(zone_index(point))[0],
            **{
                name: zone_probabilities(model, point, n_panel=n_panel).probabilities[0]
                for name, model in models.items()
            },
        }
    n_real = {name: int(points.shape[0]) for name, points in end_points.items()}
    files += manager_figure(
        maps,
        end_points,
        controls.figure_locations,
        controls.figure_radius,
        out / "manager",
        manager_numbers(maps, controls.figure_locations, n_real),
    )
    record = {
        "split": split,
        "budget": controls.figure_budget,
        "forecasters": list(forecasts),
        "n_sampled": int(len(sample)),
        "n_passes_split": int(len(passes)),
        "radius_m": controls.figure_radius,
        "n_real_passes": n_real,
        "reliability_min_bin_pairs": MIN_BIN_PAIRS,
        "xt_rms_gap_of_zone_means": xt_gaps(xt_table),
        "figures": [job.shown(file) for file in files],
        **job.provenance(),
    }
    write_json(out / "figures.json", record)
    return [*files, out / "figures.json"]
