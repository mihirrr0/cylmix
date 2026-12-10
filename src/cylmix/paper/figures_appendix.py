"""The figures of the appendix, drawn from committed result files.

Builder interface: see ``cylmix.paper``. Each entry of ``APPENDIX_FIGURES`` is an
``Asset(name, build, needs_data)``: ``name`` is the file stem (``fig_app_<name>``),
``build(context)`` returns a ``matplotlib.figure.Figure`` drawn at the printed size in the
style of ``cylmix.paper.style``, and ``needs_data`` is True when the builder reads
training rows through ``context.training_passes`` (built only with ``--with-data``).
``scripts/09_paper_assets.py`` writes each figure to ``<out-dir>/figures/<name>.pdf`` and
its plotted numbers to ``<plotted-dir>/<name>.csv``.

Every figure is 6.5 in wide. The ``*_numbers``-type functions (``data_numbers``,
``simulation_differences``, ``completion_sizes``, ``team_gains``, ...) return what a figure
plots together with the rows and columns of its source file, so that a test can compare
the drawn artists with the source cells. Only ``fig_app_data`` reads pass rows: the
training rows, through ``cylmix.data.load_passes`` with its default lock, and it draws
counts per cell, sector and bin, never a single pass.

Sign convention: a difference is (first model) minus (second model) in the metric's own
direction; log-loss differences below 0 favour the first model, score differences above 0.
"""

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib import patheffects
from matplotlib.colors import LogNorm, Normalize
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from matplotlib.ticker import FixedLocator, FuncFormatter, NullLocator

from cylmix.paper import Asset, Context
from cylmix.paper.figures_main import (
    MINUS,
    PARTS,
    SPLITS,
    TRANSITION,
    _budget_ticks,
    _budget_x,
    _one,
    _read,
    part_differences,
)
from cylmix.paper.style import (
    DIVERGING_MAP,
    FAMILY_ORDER,
    FONT_SIZE,
    FULL_WIDTH,
    GUIDE,
    INK,
    LINE_WIDTH,
    NAD,
    NOTE_SIZE,
    PITCH_LINE,
    REFERENCE_STYLE,
    SEQUENTIAL_MAP,
    SURFACE,
    THOUSANDS,
    apply_style,
    draw_pitch,
    errorbar,
    family_style,
    legend_handles,
    marker_kwargs,
    new_figure,
    note,
    panel_letter,
    thousands,
    zero_line,
)
from cylmix.pitch import PITCH_LENGTH, PITCH_WIDTH, ZONES_X, ZONES_Y, zone_edges

HEIGHTS: dict[str, float] = {
    "fig_app_data": 2.05,
    "fig_app_simulation": 2.5,
    "fig_app_parts": 2.3,
    "fig_app_xt": 3.92,
    "fig_app_endpoint_by_zone": 2.75,
    "fig_app_completion_surface": 2.05,
    "fig_app_completion_size": 2.65,
    "fig_app_completion_reliability": 2.8,
    "fig_app_team_report": 3.2,
    "fig_app_team_gain": 2.6,
    "fig_app_team_levels": 2.6,
}

# Committed source files, relative to the project folder; {split} is test or val,
# {input} the input of the completion forecast.
SIM_PAIRED = "results/tables/sim_paired.csv"
XT_SURFACE = "results/xt/xt_surface.csv"
ENDPOINT_BY_ZONE = "results/figures/destination/test/xt_by_start_zone.csv"
COMPLETION_SURFACE = "results/figures/xpass/completion_surface.csv"
COMPLETION_METRICS = "results/tables/xpass/test/metrics_{input}.csv"
COMPLETION_RELIABILITY = "results/figures/xpass/test/reliability.csv"
TEAM_REPORT = "results/figures/scouting/team_report_CYL-16.csv"
TEAM_PAIRED = "results/tables/scouting/test/paired.csv"
TEAM_LEVELS = "results/tables/scouting/test/levels.csv"

# Neutral colour of the data figure: no family and no reference forecaster.
DATA_COLOUR = "#5b5b5b"
PERCENT = 100.0


def _letters(pairs: Sequence[tuple[plt.Axes, str]]) -> None:
    """Label every axes with its panel letter and draw the letter at its top left."""
    for axis, letter in pairs:
        axis.set_label(letter)
        panel_letter(axis, letter)


def _header(axis: plt.Axes, text: str) -> None:
    """The name of a panel, centred above it (not a figure title)."""
    axis.set_title(text, loc="center", fontsize=FONT_SIZE)


def _even_power_label(value: float, _position: object = None) -> str:
    """The tick label of a power of ten: 1, 100, 10,000, ... in plain numbers with thousands
    separators; no label at the odd powers (10, 1,000, 100,000)."""
    return thousands(value) if round(np.log10(value)) % 2 == 0 else ""


def _decades(axis: plt.Axes, low: int, high: int, which: str = "x") -> None:
    """Log axis with ticks at the powers of ten from 10**low to 10**high; every second power
    carries a label (``_even_power_label``)."""
    ticks = [10.0**k for k in range(low, high + 1)]
    target = axis.xaxis if which == "x" else axis.yaxis
    target.set_major_locator(FixedLocator(ticks))
    # Plain numbers, not 10^k: an exponent prints at 70% of the tick size, below 7 pt. In
    # plain numbers at 8 pt, "10,000" and "100,000" need about 31 pt per decade, more than a
    # panel of the completion-size figure gives, so the odd powers keep a tick but no label.
    target.set_major_formatter(FuncFormatter(_even_power_label))
    target.set_minor_locator(NullLocator())


# ----- Data: start, direction and length of the training passes ------------------------

DATA_COLUMNS: tuple[str, ...] = ("s_x", "s_y", "theta", "ell")
# Cells of 2.5 m x 2 m; sectors of 5 degrees; 60 bins of equal width in ell = log r.
START_CELLS: tuple[int, int] = (42, 34)
SECTORS = 72
LENGTH_BINS = 60
LENGTH_TOP_M = 110.0
ROSE_RINGS: tuple[float, ...] = (1.0, 2.0)


def data_numbers(passes: pd.DataFrame) -> dict[str, np.ndarray | int]:
    """Shares (percent) of the passes by start cell, direction sector and length bin.

    ``start``: (42, 34) share per cell of 2.5 m x 2 m, indexed (x cell, y cell);
    ``direction``: (72,) share per sector of 5 degrees from -pi; ``length``: (60,) share
    per bin of ell = log r from 0 to log 110. Every pass must fall in a cell, a sector
    and a bin, so each share sums to 100.
    """
    n = len(passes)
    if n == 0:
        raise ValueError("no pass to count")
    x_edges = np.linspace(0.0, PITCH_LENGTH, START_CELLS[0] + 1)
    y_edges = np.linspace(0.0, PITCH_WIDTH, START_CELLS[1] + 1)
    theta_edges = np.linspace(-np.pi, np.pi, SECTORS + 1)
    ell_edges = np.linspace(0.0, np.log(LENGTH_TOP_M), LENGTH_BINS + 1)
    start, _, _ = np.histogram2d(passes["s_x"], passes["s_y"], bins=(x_edges, y_edges))
    direction, _ = np.histogram(passes["theta"], bins=theta_edges)
    length, _ = np.histogram(passes["ell"], bins=ell_edges)
    for name, counts in (("start", start), ("direction", direction), ("length", length)):
        if int(counts.sum()) != n:
            raise ValueError(f"{n - int(counts.sum())} passes fall outside the {name} bins")
    return {
        "n": n,
        "x_edges": x_edges,
        "y_edges": y_edges,
        "theta_edges": theta_edges,
        "ell_edges": ell_edges,
        "start": PERCENT * start / n,
        "direction": PERCENT * direction / n,
        "length": PERCENT * length / n,
    }


# Layout of the data figure in inches: (left, bottom, width, height) of each panel.
DATA_START_BOX = (0.05, 0.3, 2.3, 2.3 * PITCH_WIDTH / PITCH_LENGTH)
DATA_BAR_BOX = (2.42, 0.42, 0.07, 1.25)
DATA_ROSE_BOX = (3.3, 0.4, 1.28, 1.28)
DATA_LENGTH_BOX = (5.22, 0.42, 1.1, 1.38)


def fig_app_data(context: Context) -> plt.Figure:
    """(a) share of passes by start cell; (b) direction rose (area scale); (c) length on a
    log axis in metres. Training rows only; counts, never a single pass."""
    numbers = data_numbers(context.training_passes(list(DATA_COLUMNS)))
    apply_style()
    width, height = FULL_WIDTH, HEIGHTS["fig_app_data"]
    figure = plt.figure(figsize=(width, height))

    def box(left: float, bottom: float, w: float, h: float) -> list[float]:
        return [left / width, bottom / height, w / width, h / height]

    start = figure.add_axes(box(*DATA_START_BOX))
    rose = figure.add_axes(box(*DATA_ROSE_BOX), projection="polar")
    length = figure.add_axes(box(*DATA_LENGTH_BOX))
    _letters(((start, "a"), (rose, "b"), (length, "c")))

    mesh = start.pcolormesh(
        numbers["x_edges"],
        numbers["y_edges"],
        numbers["start"].T,
        cmap=SEQUENTIAL_MAP,
        vmin=0.0,
        zorder=1,
        gid="share of passes per cell (%)",
        rasterized=True,
    )
    draw_pitch(start, colour=SURFACE)
    start.set_xlim(0.0, PITCH_LENGTH)
    start.set_ylim(0.0, PITCH_WIDTH)
    bar = figure.colorbar(mesh, cax=figure.add_axes(box(*DATA_BAR_BOX)))
    bar.set_label("Share of passes per cell (%)", labelpad=2.0)
    bar.ax.yaxis.set_major_locator(FixedLocator([0.0, 0.05, 0.1, 0.15, 0.2]))
    bar.ax.tick_params(length=2, pad=1.5)
    bar.outline.set_visible(False)

    edges = numbers["theta_edges"]
    sectors = rose.bar(
        edges[:-1],
        np.sqrt(numbers["direction"]),
        width=np.diff(edges),
        align="edge",
        color=DATA_COLOUR,
        edgecolor=SURFACE,
        linewidth=0.3,
        zorder=2,
    )
    for sector in sectors:
        sector.set_gid("square root of the share per sector (%)")
    rings = [r for r in ROSE_RINGS if r <= float(numbers["direction"].max())]
    rose.set_rticks(np.sqrt(rings), [])
    rose.set_rlim(0.0, float(np.sqrt(numbers["direction"].max())) * 1.02)
    # The ring values go under the rose: on the rose they would sit on the sectors.
    rings_text = " and ".join(f"{r:g}%" for r in rings)
    note(
        rose,
        0.5,
        -0.15,
        f"rings: {rings_text} per 5\N{DEGREE SIGN} sector",
        ha="center",
        va="top",
    )
    rose.set_thetagrids(
        [0, 90, 180, 270],
        ["$0$", "$\\pi/2$", "$\\pm\\pi$", f"{MINUS}$\\pi/2$"],
        fontsize=NOTE_SIZE,
    )
    rose.tick_params(axis="x", pad=0.5)
    rose.grid(color=GUIDE, linewidth=0.5)
    rose.spines["polar"].set_visible(False)
    rose.set_axisbelow(False)

    metres = np.exp(numbers["ell_edges"])
    bins = length.bar(
        metres[:-1],
        numbers["length"],
        width=np.diff(metres),
        align="edge",
        color=DATA_COLOUR,
        edgecolor=SURFACE,
        linewidth=0.2,
    )
    for one in bins:
        one.set_gid("share of passes per bin (%)")
    length.set_xscale("log")
    length.set_xlim(metres[0], metres[-1])
    length.xaxis.set_major_locator(FixedLocator([1, 3, 10, 30, 100]))
    length.xaxis.set_major_formatter(THOUSANDS)
    length.xaxis.set_minor_locator(NullLocator())
    length.set_xlabel("Length $r$ (m, log scale)")
    length.set_ylabel("Share per bin (%)")
    return figure


# ----- Simulation with a known truth ---------------------------------------------------

SIM_MODEL, SIM_REFERENCE = "CYL-8", "IND-8"
# Generators with no link of the direction first, so that the zoom sits above them.
GENERATORS: tuple[str, ...] = ("G-IND", "G-BND", "G-CYL")
SIM_METRICS: tuple[tuple[str, str], ...] = (
    ("J", "joint score $J$"),
    ("F_B", "forecast score $F_B$"),
)
SEED_STEP = 0.12


def simulation_differences(context: Context) -> pd.DataFrame:
    """CYL-8 minus IND-8 by generator, score and seed (``sim_paired.csv``).

    Rows ``model == CYL-8``, ``reference == IND-8``, ``metric`` in J, F_B; columns
    ``mean_difference, lower, upper, n_rows, n_matches``. Five seeds per generator.
    """
    table = _read(context, SIM_PAIRED)
    rows = table[
        (table["model"] == SIM_MODEL)
        & (table["reference"] == SIM_REFERENCE)
        & table["metric"].isin([m for m, _ in SIM_METRICS])
        & table["generator"].isin(GENERATORS)
    ]
    counts = rows.groupby(["generator", "metric"]).size()
    if len(counts) != len(GENERATORS) * len(SIM_METRICS) or counts.nunique() != 1:
        raise ValueError("expected the same number of seeds for every generator and score")
    out = rows[
        ["generator", "metric", "seed", "mean_difference", "lower", "upper", "n_rows", "n_matches"]
    ]
    return out.rename(columns={"mean_difference": "difference"}).reset_index(drop=True)


def _seed_points(axis: plt.Axes, table: pd.DataFrame, metric: str, gid: bool) -> None:
    colour, marker = family_style("CYL")
    for position, generator in enumerate(GENERATORS):
        rows = table[(table["generator"] == generator) & (table["metric"] == metric)]
        rows = rows.sort_values("seed")
        offsets = (np.arange(len(rows)) - (len(rows) - 1) / 2) * SEED_STEP
        errorbar(
            axis,
            position + offsets,
            rows["difference"],
            rows["lower"],
            rows["upper"],
            colour,
            marker,
            True,
            gid=f"{generator}, {metric}" if gid else None,
        )


def fig_app_simulation(context: Context) -> plt.Figure:
    """CYL-8 minus IND-8 by generator, one point per seed: (a) joint score J, (b) F_B; each
    panel with a zoom on the two generators without a link of the direction."""
    table = simulation_differences(context)
    figure = new_figure(FULL_WIDTH, HEIGHTS["fig_app_simulation"])
    axes = figure.subplots(1, 2, sharey=True)
    _letters(tuple(zip(axes, "ab", strict=True)))
    small = table[table["generator"] != "G-CYL"]
    low = float(small["lower"].min())
    high = float(small["upper"].max())
    pad = 0.12 * (high - low)
    for axis, (metric, words) in zip(axes, SIM_METRICS, strict=True):
        _header(axis, words)
        _seed_points(axis, table, metric, gid=True)
        zero_line(axis)
        axis.set_xticks(range(len(GENERATORS)), GENERATORS)
        axis.set_xlim(-0.5, len(GENERATORS) - 0.5)
        axis.set_xlabel("Generator of the synthetic passes")
        zoom = axis.inset_axes([0.2, 0.42, 0.44, 0.5])
        zoom.set_label(f"{axis.get_label()}, zoom")
        _seed_points(zoom, table, metric, gid=False)
        zero_line(zoom)
        zoom.set_xticks(range(2), GENERATORS[:2], fontsize=NOTE_SIZE)
        zoom.set_xlim(-0.5, 1.5)
        zoom.set_ylim(low - pad, high + pad)
        zoom.tick_params(labelsize=NOTE_SIZE, length=2.0, pad=1.5)
        zoom.patch.set_alpha(1.0)
        for side in ("top", "right"):
            zoom.spines[side].set_visible(True)
        note(zoom, 0.03, 0.95, "zoom", ha="left", va="top")
    top = float(table["upper"].max())
    axes[0].set_ylim(float(table["lower"].min()) - 0.08 * top, top * 1.06)
    axes[0].set_ylabel(f"{SIM_MODEL} {MINUS} {SIM_REFERENCE} (nats per pass)")
    note(axes[1], 0.98, 0.03, "one point per seed", ha="right", va="bottom")
    return figure


# ----- Score parts: CYL minus IND at every budget --------------------------------------

PART_SPLIT_OFFSET: dict[str, float] = {"test": -0.1, "val": 0.1}


def fig_app_parts(context: Context) -> plt.Figure:
    """CYL minus IND in each score part by budget, one panel per part with its own scale;
    test filled, validation hollow (``table1_budgets.csv``, test and val)."""
    table = part_differences(context)
    figure = new_figure(FULL_WIDTH, HEIGHTS["fig_app_parts"])
    axes = figure.subplots(1, len(PARTS))
    _letters(tuple(zip(axes, "abcde", strict=True)))
    colour, marker = family_style("CYL")
    for axis, (part, words) in zip(axes, PARTS, strict=True):
        for split, filled in SPLITS:
            rows = table[(table["split"] == split) & (table["part"] == part)]
            errorbar(
                axis,
                [_budget_x(b) + PART_SPLIT_OFFSET[split] for b in rows["budget"]],
                rows["difference"],
                rows["lower"],
                rows["upper"],
                colour,
                marker,
                filled,
                gid=f"CYL minus IND, {part}, {split}",
            )
        zero_line(axis)
        _budget_ticks(axis, label=False)
        axis.set_xlabel(f"{words} ${part[0]}_B$")
    axes[0].set_ylabel(f"CYL {MINUS} IND (nats per pass)")
    handles = [
        Line2D([], [], linestyle="none", label="test", **marker_kwargs(colour, marker, True)),
        Line2D(
            [], [], linestyle="none", label="validation", **marker_kwargs(colour, marker, False)
        ),
        Line2D([], [], linestyle="none", marker="none", label="above 0 favors CYL"),
    ]
    figure.legend(handles=handles, loc="outside lower center", ncol=3)
    return figure


# ----- The xT surface ------------------------------------------------------------------

XT_MAP_WIDTH = 5.75
XT_LEFT = 0.12
XT_BAR_PAD = 0.1
XT_BAR_WIDTH = 0.1
XT_TICKS: tuple[float, ...] = (0.2, 0.5, 1.0, 2.0, 5.0, 10.0, 20.0)
# The box behind a zone number: opaque, no edge, 0.2 of the font size round the digits.
XT_LABEL_BOX: dict[str, object] = {
    "boxstyle": "square,pad=0.2",
    "edgecolor": "none",
    "linewidth": 0.0,
}
PITCH_MARGIN_M = 1.0


def xt_surface(context: Context) -> pd.DataFrame:
    """xT of the 192 zones (``xt_surface.csv``: ``zone, i_x, i_y, xT``) with ``xT_percent``."""
    table = _read(context, XT_SURFACE)[["zone", "i_x", "i_y", "xT"]]
    if len(table) != ZONES_X * ZONES_Y or table["zone"].nunique() != len(table):
        raise ValueError("the xT surface must hold each of the 192 zones once")
    table = table.sort_values("zone").reset_index(drop=True)
    table["xT_percent"] = PERCENT * table["xT"]
    return table


def _label_colour(rgba: Sequence[float]) -> str:
    """Ink on a light cell, white on a dark one (relative luminance of the cell)."""
    red, green, blue = (float(c) for c in rgba[:3])
    return INK if 0.2126 * red + 0.7152 * green + 0.0722 * blue > 0.45 else SURFACE


def fig_app_xt(context: Context) -> plt.Figure:
    """The xT surface on the 16 x 12 zones, in percent, log colour scale, value in each zone."""
    table = xt_surface(context)
    x_edges, y_edges = zone_edges()
    values = np.full((ZONES_Y, ZONES_X), np.nan)
    values[table["i_y"].to_numpy(), table["i_x"].to_numpy()] = table["xT_percent"].to_numpy()
    norm = LogNorm(vmin=float(np.nanmin(values)), vmax=float(np.nanmax(values)))
    colours = plt.get_cmap(SEQUENTIAL_MAP)

    apply_style()
    width, height = FULL_WIDTH, HEIGHTS["fig_app_xt"]
    figure = plt.figure(figsize=(width, height))
    map_height = (
        XT_MAP_WIDTH * (PITCH_WIDTH + 2 * PITCH_MARGIN_M) / (PITCH_LENGTH + 2 * PITCH_MARGIN_M)
    )
    bottom = (height - map_height) / 2
    axis = figure.add_axes(
        [XT_LEFT / width, bottom / height, XT_MAP_WIDTH / width, map_height / height]
    )
    axis.set_label("xT")
    mesh = axis.pcolormesh(
        x_edges,
        y_edges,
        values,
        cmap=colours,
        norm=norm,
        zorder=1,
        gid="xT (%)",
        rasterized=True,
    )
    draw_pitch(axis)
    axis.set_xlim(-PITCH_MARGIN_M, PITCH_LENGTH + PITCH_MARGIN_M)
    axis.set_ylim(-PITCH_MARGIN_M, PITCH_WIDTH + PITCH_MARGIN_M)
    centres_x = 0.5 * (x_edges[:-1] + x_edges[1:])
    centres_y = 0.5 * (y_edges[:-1] + y_edges[1:])
    for row in table.itertuples(index=False):
        rgba = colours(norm(row.xT_percent))
        axis.text(
            centres_x[row.i_x],
            centres_y[row.i_y],
            f"{row.xT_percent:.1f}",
            ha="center",
            va="center",
            fontsize=NOTE_SIZE,
            color=_label_colour(rgba),
            # A box in the colour of the cell, above the pitch lines, cuts a gap in a line
            # where it meets the number (a halo round the glyphs left the line between them).
            bbox=XT_LABEL_BOX | {"facecolor": rgba},
            zorder=5,
            gid="xT (%), label",
        )
    bar_axis = figure.add_axes(
        [
            (XT_LEFT + XT_MAP_WIDTH + XT_BAR_PAD) / width,
            (bottom + 0.1 * map_height) / height,
            XT_BAR_WIDTH / width,
            0.8 * map_height / height,
        ]
    )
    bar = figure.colorbar(mesh, cax=bar_axis)
    bar.set_label("xT (%, log scale)", labelpad=2.0)
    bar.ax.yaxis.set_major_locator(FixedLocator(list(XT_TICKS)))
    bar.ax.yaxis.set_major_formatter(THOUSANDS)
    bar.ax.yaxis.set_minor_locator(NullLocator())
    bar.ax.tick_params(length=2, pad=1.5)
    bar.outline.set_visible(False)
    return figure


# ----- Predicted endpoint value by start zone ------------------------------------------

ENDPOINT_FORECASTERS: tuple[str, ...] = (TRANSITION, "IND-24", "CYL-16")
# Marker area in pt^2 per pass of the start zone.
AREA_PER_PASS = 0.08
AREA_KEYS: tuple[int, ...] = (50, 200, 500)


def endpoint_by_zone(context: Context) -> pd.DataFrame:
    """Mean predicted endpoint value and mean realized xT per start zone, test, budget B3
    (``xt_by_start_zone.csv``: ``forecaster, start_zone, n, mean_forecast, mean_realized``)."""
    table = _read(context, ENDPOINT_BY_ZONE)
    table = table[table["forecaster"].isin(ENDPOINT_FORECASTERS)]
    columns = ["forecaster", "start_zone", "n", "mean_forecast", "mean_realized"]
    table = table[columns].reset_index(drop=True)
    if (table[["mean_forecast", "mean_realized"]] <= 0).to_numpy().any():
        raise ValueError("a start zone with a mean of 0 cannot be drawn on log axes")
    return table


def _forecaster_style(name: str) -> tuple[str, str, str]:
    """Colour, marker and label of a family model or of a reference forecaster."""
    if name in REFERENCE_STYLE:
        style = REFERENCE_STYLE[name]
        return style.colour, style.marker, style.label
    colour, marker = family_style(name)
    return colour, marker, name


def fig_app_endpoint_by_zone(context: Context) -> plt.Figure:
    """Mean predicted endpoint value against the mean xT of the zone where the pass ends, one
    point per start zone (area: passes), for the transition matrix, IND-24 and CYL-16; log
    axes."""
    table = endpoint_by_zone(context)
    figure = new_figure(FULL_WIDTH, HEIGHTS["fig_app_endpoint_by_zone"])
    axes = figure.subplots(1, len(ENDPOINT_FORECASTERS), sharex=True, sharey=True)
    _letters(tuple(zip(axes, "abc", strict=True)))
    both = PERCENT * table[["mean_forecast", "mean_realized"]].to_numpy()
    low, high = both.min() / 1.4, both.max() * 1.4
    for axis, name in zip(axes, ENDPOINT_FORECASTERS, strict=True):
        colour, marker, label = _forecaster_style(name)
        rows = table[table["forecaster"] == name].sort_values("start_zone")
        axis.plot([low, high], [low, high], color=GUIDE, linewidth=0.6, zorder=0)
        axis.scatter(
            PERCENT * rows["mean_forecast"],
            PERCENT * rows["mean_realized"],
            s=AREA_PER_PASS * rows["n"].to_numpy(dtype=float),
            marker=marker,
            facecolor=colour,
            edgecolor=SURFACE,
            linewidth=0.25,
            alpha=0.75,
            zorder=2,
            gid=name,
        )
        _header(axis, label)
        axis.set_xscale("log")
        axis.set_yscale("log")
        axis.set_xlim(low, high)
        axis.set_ylim(low, high)
        axis.set_aspect("equal")
        for which in ("x", "y"):
            target = axis.xaxis if which == "x" else axis.yaxis
            target.set_major_locator(FixedLocator([1.0, 10.0]))
            target.set_major_formatter(THOUSANDS)
            target.set_minor_locator(NullLocator())
        axis.set_xlabel("Predicted endpoint value (%)")
    axes[0].set_ylabel("xT of the zone where\nthe pass ends (%)")
    handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            marker="o",
            markersize=float(np.sqrt(AREA_PER_PASS * n)),
            markerfacecolor=GUIDE,
            markeredgecolor=GUIDE,
            label=f"{n} passes",
        )
        for n in AREA_KEYS
    ]
    handles.append(
        Line2D([], [], linestyle="none", marker="none", label="one point per start zone; means")
    )
    figure.legend(handles=handles, loc="outside lower center", ncol=len(handles))
    return figure


# ----- Completion: surface of one fixed pass -------------------------------------------

SURFACE_MODELS: tuple[str, str] = ("IND-24", "CYL-16")
SURFACE_DIFFERENCE = "difference"
SURFACE_MAP_WIDTH = 2.02
SURFACE_GAP = 0.13
SURFACE_LEFT = 0.07
SURFACE_TOP = 0.2
SURFACE_BAR_GAP = 0.1
SURFACE_BAR_HEIGHT = 0.07


def completion_surface(context: Context) -> dict[str, np.ndarray]:
    """P(completed) of a 15 m pass toward the opponent goal by start point on a 1 m grid
    (``completion_surface.csv``: ``s_x, s_y, masked, IND-24, CYL-16, difference``).

    Each array is (68, 105), indexed (y cell, x cell); a masked start (the end point would
    be off the pitch) is NaN.
    """
    table = _read(context, COMPLETION_SURFACE)
    xs = np.sort(table["s_x"].unique())
    ys = np.sort(table["s_y"].unique())
    if len(table) != len(xs) * len(ys):
        raise ValueError("the completion surface must be a full grid of start points")
    i_x = np.searchsorted(xs, table["s_x"].to_numpy())
    i_y = np.searchsorted(ys, table["s_y"].to_numpy())
    masked = table["masked"].astype(bool).to_numpy()
    out: dict[str, np.ndarray] = {"s_x": xs, "s_y": ys}
    for column in (*SURFACE_MODELS, SURFACE_DIFFERENCE):
        grid = np.full((len(ys), len(xs)), np.nan)
        grid[i_y, i_x] = np.where(masked, np.nan, table[column].to_numpy(dtype=float))
        out[column] = grid
    return out


def _grid_edges(centres: np.ndarray) -> np.ndarray:
    step = np.diff(centres)
    return np.concatenate(
        [[centres[0] - step[0] / 2], centres[:-1] + step / 2, [centres[-1] + step[-1] / 2]]
    )


def fig_app_completion_surface(context: Context) -> plt.Figure:
    """P(completed) of a 15 m pass toward the opponent goal by start point for IND-24 and
    CYL-16 (full input, B3), and CYL-16 minus IND-24 (diverging, contour at 0)."""
    surface = completion_surface(context)
    x_edges, y_edges = _grid_edges(surface["s_x"]), _grid_edges(surface["s_y"])
    probabilities = np.concatenate([surface[m].ravel() for m in SURFACE_MODELS])
    low = np.floor(np.nanmin(probabilities) * 20) / 20
    high = np.ceil(np.nanmax(probabilities) * 20) / 20
    limit = float(np.ceil(np.nanmax(np.abs(surface[SURFACE_DIFFERENCE])) * 20) / 20)

    apply_style()
    width, height = FULL_WIDTH, HEIGHTS["fig_app_completion_surface"]
    figure = plt.figure(figsize=(width, height))
    map_height = (
        SURFACE_MAP_WIDTH * (PITCH_WIDTH + 2 * PITCH_MARGIN_M) / (PITCH_LENGTH + 2 * PITCH_MARGIN_M)
    )

    def box(left: float, top: float, w: float, h: float) -> list[float]:
        return [left / width, 1.0 - (top + h) / height, w / width, h / height]

    panels = [
        (SURFACE_MODELS[0], "a", SURFACE_MODELS[0]),
        (SURFACE_MODELS[1], "b", SURFACE_MODELS[1]),
        (SURFACE_DIFFERENCE, "c", f"{SURFACE_MODELS[1]} {MINUS} {SURFACE_MODELS[0]}"),
    ]
    meshes = []
    for column, (key, letter, title) in enumerate(panels):
        left = SURFACE_LEFT + column * (SURFACE_MAP_WIDTH + SURFACE_GAP)
        axis = figure.add_axes(box(left, SURFACE_TOP, SURFACE_MAP_WIDTH, map_height))
        axis.set_label(letter)
        panel_letter(axis, letter)
        _header(axis, title)
        if key == SURFACE_DIFFERENCE:
            options = {"cmap": DIVERGING_MAP, "norm": Normalize(-limit, limit)}
        else:
            options = {"cmap": SEQUENTIAL_MAP, "norm": Normalize(low, high)}
        meshes.append(
            axis.pcolormesh(
                x_edges,
                y_edges,
                np.ma.masked_invalid(surface[key]),
                zorder=1,
                gid=key,
                rasterized=True,
                **options,
            )
        )
        if key == SURFACE_DIFFERENCE:
            # The line at 0 and the hatching below 0 keep the sign readable in grey print.
            values = np.ma.masked_invalid(surface[key])
            axis.contour(
                surface["s_x"],
                surface["s_y"],
                values,
                levels=[0.0],
                colors=INK,
                linewidths=0.6,
                zorder=3,
            )
            with plt.rc_context({"hatch.color": INK, "hatch.linewidth": 0.3}):
                axis.contourf(
                    surface["s_x"],
                    surface["s_y"],
                    values,
                    levels=[-limit, 0.0],
                    colors="none",
                    hatches=["//////"],
                    zorder=2,
                )
        draw_pitch(axis)
        axis.set_xlim(-PITCH_MARGIN_M, PITCH_LENGTH + PITCH_MARGIN_M)
        axis.set_ylim(-PITCH_MARGIN_M, PITCH_WIDTH + PITCH_MARGIN_M)
    bar_top = SURFACE_TOP + map_height + SURFACE_BAR_GAP
    shared = figure.add_axes(
        box(
            SURFACE_LEFT + 0.25 * SURFACE_MAP_WIDTH,
            bar_top,
            1.5 * SURFACE_MAP_WIDTH + SURFACE_GAP,
            SURFACE_BAR_HEIGHT,
        )
    )
    signed = figure.add_axes(
        box(
            SURFACE_LEFT + 2 * (SURFACE_MAP_WIDTH + SURFACE_GAP) + 0.1 * SURFACE_MAP_WIDTH,
            bar_top,
            0.8 * SURFACE_MAP_WIDTH,
            SURFACE_BAR_HEIGHT,
        )
    )
    for mesh, cax, label in (
        (meshes[0], shared, "Probability that the pass is completed"),
        (meshes[2], signed, "Difference (hatched: below 0)"),
    ):
        bar = figure.colorbar(mesh, cax=cax, orientation="horizontal")
        bar.set_label(label, labelpad=2.0)
        bar.ax.tick_params(length=2, pad=1.5)
        bar.ax.xaxis.set_major_formatter(
            FuncFormatter(lambda v, _: f"{v:+.1f}".replace("-", MINUS) if v else "0")
            if cax is signed
            else FuncFormatter(lambda v, _: f"{v:.1f}")
        )
        bar.outline.set_visible(False)
    return figure


# ----- Completion: log-loss against the size of the classifier -------------------------

INPUTS: tuple[tuple[str, str, str], ...] = (
    ("start", "start only", "known before\nthe pass"),
    ("prepass", "start + direction", "uses the recorded\nend point"),
    ("full", "full input", "uses the recorded\nend point"),
)
COMPLETION_REFERENCES: tuple[str, ...] = ("boosting", "logistic")
CONSTANT = "constant"


def completion_sizes(context: Context) -> pd.DataFrame:
    """Size (numbers stored) and test log-loss of every completion forecaster by input.

    Source: ``metrics_<input>.csv`` (test), columns ``input, kind, family, budget,
    forecaster, size, log_loss``; ``kind`` is floor (the constant forecast), reference
    (logistic regression, gradient boosting) or mixture.
    """
    frames = []
    for key, _, _ in INPUTS:
        table = context.read_csv(*COMPLETION_METRICS.format(input=key).split("/"))
        if set(table["input"]) != {key}:
            raise ValueError(f"the metrics of the input {key} hold other inputs")
        frames.append(
            table[["input", "kind", "family", "budget", "forecaster", "size", "log_loss"]]
        )
    return pd.concat(frames, ignore_index=True)


def fig_app_completion_size(context: Context) -> plt.Figure:
    """Completion log-loss against the size of the classifier (log scale), one panel per
    input; the start only is the main panel. Post hoc."""
    table = completion_sizes(context)
    figure = new_figure(FULL_WIDTH, HEIGHTS["fig_app_completion_size"])
    axes = figure.subplots(1, len(INPUTS), width_ratios=[1.45, 1.0, 1.0])
    _letters(tuple(zip(axes, "abc", strict=True)))
    constant = REFERENCE_STYLE[CONSTANT]
    for axis, (key, words, use) in zip(axes, INPUTS, strict=True):
        rows = table[table["input"] == key]
        _header(axis, words)
        floor = float(_one(rows[rows["kind"] == "floor"], f"constant forecast, {key}")["log_loss"])
        axis.axhline(
            floor,
            color=constant.colour,
            linestyle=constant.linestyle,
            linewidth=LINE_WIDTH,
            zorder=1,
            gid=f"{CONSTANT}, {key}",
        )
        for family in FAMILY_ORDER:
            one = rows[rows["family"] == family].sort_values("size")
            if one.empty:
                continue
            colour, marker = family_style(family)
            axis.plot(
                one["size"],
                one["log_loss"],
                color=colour,
                linewidth=0.8,
                zorder=3,
                gid=f"{family}, {key}",
                **marker_kwargs(colour, marker, True),
            )
        for name in COMPLETION_REFERENCES:
            style = REFERENCE_STYLE[name]
            point = _one(rows[rows["forecaster"] == name], f"{name}, {key}")
            axis.plot(
                [point["size"]],
                [point["log_loss"]],
                linestyle="none",
                zorder=4,
                gid=f"{name}, {key}",
                **marker_kwargs(style.colour, style.marker, True),
            )
        axis.set_xscale("log")
        axis.set_xlim(0.5, 4.0e5)
        _decades(axis, 0, 5)
        if key != "start":
            axis.xaxis.set_major_locator(FixedLocator([1.0, 100.0, 1.0e4]))
        low, high = float(rows["log_loss"].min()), float(rows["log_loss"].max())
        axis.set_ylim(low - 0.08 * (high - low), high + 0.3 * (high - low))
        note(axis, 0.97, 0.97, use, ha="right", va="top", style="italic", linespacing=1.1)
    axes[0].set_ylabel("Log-loss (nats per pass)")
    figure.supxlabel("Numbers stored by the classifier (log scale)", fontsize=FONT_SIZE)
    families = [f for f in FAMILY_ORDER if f in set(table["family"].dropna())]
    handles = legend_handles(families, line=True)
    for name in COMPLETION_REFERENCES:
        style = REFERENCE_STYLE[name]
        handles.append(
            Line2D(
                [],
                [],
                linestyle="none",
                label=style.label,
                **marker_kwargs(style.colour, style.marker, True),
            )
        )
    handles += legend_handles(references=[CONSTANT])
    handles.append(Line2D([], [], linestyle="none", marker="none", label="test; lower is better"))
    figure.legend(handles=handles, loc="outside upper center", ncol=4)
    return figure


# ----- Completion: reliability ---------------------------------------------------------

RELIABILITY_INPUTS: tuple[tuple[str, str], ...] = (
    ("full", "full input"),
    ("prepass", "start + direction"),
)
RELIABILITY_FORECASTERS: tuple[str, ...] = ("IND-24", "CYL-16", "boosting")


def completion_reliability(context: Context) -> pd.DataFrame:
    """Bins of equal size of the completion forecasts at B3 on test (``reliability.csv``:
    ``input, forecaster, bin, n, mean_probability, mean_outcome``)."""
    table = _read(context, COMPLETION_RELIABILITY)
    rows = table[
        table["input"].isin([k for k, _ in RELIABILITY_INPUTS])
        & table["forecaster"].isin(RELIABILITY_FORECASTERS)
    ]
    columns = ["input", "forecaster", "bin", "n", "mean_probability", "mean_outcome"]
    return rows[columns].reset_index(drop=True)


def fig_app_completion_reliability(context: Context) -> plt.Figure:
    """Reliability of the completion forecasts of IND-24, CYL-16 and gradient boosting:
    (a) full input, (b) start + direction; 15 bins of equal size, test."""
    table = completion_reliability(context)
    figure = new_figure(FULL_WIDTH, HEIGHTS["fig_app_completion_reliability"])
    axes = figure.subplots(1, len(RELIABILITY_INPUTS))
    _letters(tuple(zip(axes, "ab", strict=True)))
    for axis, (key, words) in zip(axes, RELIABILITY_INPUTS, strict=True):
        _header(axis, words)
        axis.plot([0.0, 1.0], [0.0, 1.0], color=GUIDE, linewidth=0.6, zorder=0)
        for name in RELIABILITY_FORECASTERS:
            rows = table[(table["input"] == key) & (table["forecaster"] == name)]
            rows = rows.sort_values("bin")
            if name in REFERENCE_STYLE:
                style = REFERENCE_STYLE[name]
                colour, marker, linestyle = style.colour, style.marker, style.linestyle
            else:
                (colour, marker), linestyle = family_style(name), "-"
            axis.plot(
                rows["mean_probability"],
                rows["mean_outcome"],
                color=colour,
                linestyle=linestyle,
                linewidth=0.8,
                zorder=2 if name in REFERENCE_STYLE else 3,
                gid=f"{name}, {key}",
                **marker_kwargs(colour, marker, True),
            )
        axis.set_xlim(0.0, 1.0)
        axis.set_ylim(0.0, 1.0)
        axis.set_aspect("equal")
        axis.set_xlabel("Mean forecast P(completed)")
        note(axis, 0.98, 0.03, "budget B3, test", ha="right", va="bottom")
    axes[0].set_ylabel("Share of passes completed")
    handles = []
    for name in RELIABILITY_FORECASTERS:
        if name in REFERENCE_STYLE:
            handles += legend_handles(references=[name])
        else:
            colour, marker = family_style(name)
            handles.append(
                Line2D(
                    [],
                    [],
                    color=colour,
                    linewidth=0.8,
                    label=name,
                    **marker_kwargs(colour, marker, True),
                )
            )
    handles.append(Line2D([], [], color=GUIDE, linewidth=0.6, label="forecast = share"))
    figure.legend(handles=handles, loc="outside right center", ncol=1)
    return figure


# ----- Team scouting: example report ---------------------------------------------------


def team_report(context: Context) -> pd.DataFrame:
    """The five components of CYL-16 whose team weight differs most from the league weight
    (``team_report_CYL-16.csv``), with ``difference_pp`` in percentage points."""
    table = _read(context, TEAM_REPORT)
    columns = [
        "rank",
        "component",
        "weight_league",
        "weight_team",
        "difference",
        "start_x",
        "start_y",
        "semi_major_m",
        "semi_minor_m",
        "ellipse_angle_deg",
        "end_x",
        "end_y",
    ]
    table = table[columns].sort_values("rank").reset_index(drop=True)
    table["difference_pp"] = PERCENT * table["difference"]
    return table


def _signed(value: float, digits: int = 1) -> str:
    return f"{value:+.{digits}f}".replace("-", MINUS)


# A rank label sits outside its ellipse, never on its edge: LABEL_GAP_M to the left of the
# ellipse at the height of its centre, or above the ellipse where less than LABEL_ROOM_M
# of pitch is left of it (the label is about 9 m long at 8 pt).
LABEL_GAP_M = 1.5
LABEL_ROOM_M = 12.0


def _half_extents(semi_major: float, semi_minor: float, angle_deg: float) -> tuple[float, float]:
    """Half width and half height of a rotated ellipse: sqrt(a^2 cos^2 t + b^2 sin^2 t) and
    sqrt(a^2 sin^2 t + b^2 cos^2 t)."""
    t = np.radians(angle_deg)
    a, b = semi_major, semi_minor
    return (
        float(np.hypot(a * np.cos(t), b * np.sin(t))),
        float(np.hypot(a * np.sin(t), b * np.cos(t))),
    )


def _rank_label_place(row: object) -> tuple[float, float, str, str]:
    """(x, y, ha, va) of the rank label of a component of ``team_report``."""
    half_x, half_y = _half_extents(row.semi_major_m, row.semi_minor_m, row.ellipse_angle_deg)
    left = row.start_x - half_x - LABEL_GAP_M
    if left >= LABEL_ROOM_M:
        return left, row.start_y, "right", "center"
    return row.start_x, row.start_y + half_y + LABEL_GAP_M, "center", "bottom"


def fig_app_team_report(context: Context) -> plt.Figure:
    """Five components of CYL-16 for one team: start ellipse (1 SD), arrow of the mean
    direction and typical length, colour and label = team weight minus league weight."""
    table = team_report(context)
    limit = float(np.ceil(np.abs(table["difference_pp"]).max()))
    norm = Normalize(-limit, limit)
    colours = plt.get_cmap(DIVERGING_MAP)
    figure = new_figure(FULL_WIDTH, HEIGHTS["fig_app_team_report"])
    axis = figure.add_subplot()
    axis.set_label("team report")
    halo = [patheffects.withStroke(linewidth=2.0, foreground=SURFACE)]
    for row in table.itertuples(index=False):
        more = row.difference_pp > 0
        axis.add_patch(
            Ellipse(
                (row.start_x, row.start_y),
                2.0 * row.semi_major_m,
                2.0 * row.semi_minor_m,
                angle=row.ellipse_angle_deg,
                facecolor=colours(norm(row.difference_pp)),
                edgecolor=INK,
                # Solid edge: more often for the team; dashed: less often (grey print).
                linestyle="-" if more else (0, (3.0, 1.5)),
                linewidth=0.8,
                zorder=2,
                gid=f"rank {row.rank}",
            )
        )
        axis.annotate(
            "",
            xy=(row.end_x, row.end_y),
            xytext=(row.start_x, row.start_y),
            arrowprops={
                "arrowstyle": "-|>,head_length=0.4,head_width=0.2",
                "color": INK,
                "linewidth": 1.0,
                "shrinkA": 0.0,
                "shrinkB": 0.0,
            },
            zorder=5,
            gid=f"rank {row.rank}, arrow",
        )
        axis.plot(
            [row.start_x],
            [row.start_y],
            linestyle="none",
            marker="o",
            markersize=2.0,
            color=INK,
            zorder=5,
        )
        x, y, ha, va = _rank_label_place(row)
        axis.text(
            x,
            y,
            f"{row.rank}: {_signed(row.difference_pp)}",
            ha=ha,
            va=va,
            color=INK,
            path_effects=halo,
            zorder=6,
            gid=f"rank {row.rank}, label",
        )
    draw_pitch(axis, colour=PITCH_LINE)
    mappable = plt.cm.ScalarMappable(norm=norm, cmap=colours)
    bar = figure.colorbar(mappable, ax=axis, shrink=0.75, aspect=25, pad=0.02)
    bar.set_label("Team weight $-$ league weight\n(percentage points)")
    bar.ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _signed(v, 0) if v else "0"))
    bar.ax.tick_params(length=2, pad=1.5)
    bar.outline.set_visible(False)
    handles = [
        Ellipse(
            (0, 0),
            1,
            1,
            facecolor=SURFACE,
            edgecolor=INK,
            linewidth=0.8,
            label="more often for the team",
        ),
        Ellipse(
            (0, 0),
            1,
            1,
            facecolor=SURFACE,
            edgecolor=INK,
            linewidth=0.8,
            linestyle=(0, (3.0, 1.5)),
            label="less often for the team",
        ),
        Line2D([], [], linestyle="none", marker="none", label="label = rank: difference"),
    ]
    axis.legend(
        handles=handles,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.0),
        ncol=3,
        fontsize=NOTE_SIZE,
        handlelength=2.0,
    )
    return figure


# ----- Team scouting: gain from team data and levels by n ------------------------------

TEAM_BUDGETS: tuple[str, ...] = ("B3", "B4")
TEAM_MATRIX = "team-matrix"
GLOBAL_MATRIX = "global-matrix"
GAIN = "forecaster at n minus itself at n = 0"
TEAM_SERIES_STEP = 0.13


def team_gains(context: Context) -> pd.DataFrame:
    """Zone log-loss at n minus the same forecaster at n = 0, test (``paired.csv``,
    comparison "forecaster at n minus itself at n = 0"; ``mean_difference, lower, upper``).

    The team's own matrix has no budget; it is shown in the panel of every budget.
    """
    table = _read(context, TEAM_PAIRED)
    rows = table[(table["grid"] == "primary") & (table["comparison"] == GAIN)]
    out = rows[["budget", "n", "model", "mean_difference", "lower", "upper"]]
    return out.rename(columns={"model": "forecaster", "mean_difference": "gain"}).reset_index(
        drop=True
    )


def team_levels(context: Context) -> pd.DataFrame:
    """Zone log-loss with team weights from n matches, test (``levels.csv``, grid primary;
    ``log_loss, lower, upper``). The team's own matrix at n = 0 is the zone transition
    matrix: the two rows must hold the same numbers."""
    table = _read(context, TEAM_LEVELS)
    table = table[table["grid"] == "primary"]
    team = _one(table[(table["forecaster"] == TEAM_MATRIX) & (table["n"] == 0)], "team, n = 0")
    matrix = _one(table[table["forecaster"] == GLOBAL_MATRIX], "global matrix")
    columns = ["log_loss", "lower", "upper"]
    if not np.array_equal(team[columns].to_numpy(), matrix[columns].to_numpy()):
        raise ValueError("the team's own matrix at n = 0 is not the zone transition matrix")
    rows = table[table["forecaster"] != GLOBAL_MATRIX]
    return rows[["budget", "n", "forecaster", *columns]].reset_index(drop=True)


def _team_series(rows: pd.DataFrame) -> list[tuple[str, pd.DataFrame]]:
    """The series of one budget in the paper order: families, then the team's own matrix."""
    series = []
    for family in FAMILY_ORDER:
        one = rows[rows["forecaster"].str.startswith(f"{family}-")]
        if not one.empty:
            series.append((str(one["forecaster"].iloc[0]), one))
    series.append((TEAM_MATRIX, rows[rows["forecaster"] == TEAM_MATRIX]))
    return series


def _team_panels(
    figure: plt.Figure,
    table: pd.DataFrame,
    value: str,
    ns: Sequence[int],
    matrix_label: str,
    legend_note: str,
) -> list[plt.Axes]:
    axes = list(figure.subplots(1, len(TEAM_BUDGETS), sharey=True))
    _letters(tuple(zip(axes, "ab", strict=True)))
    team_style = REFERENCE_STYLE["team"]
    for axis, budget in zip(axes, TEAM_BUDGETS, strict=True):
        _header(axis, f"budget {budget}")
        rows = table[(table["budget"] == budget) | (table["forecaster"] == TEAM_MATRIX)]
        series = _team_series(rows)
        for index, (name, one) in enumerate(series):
            one = one.sort_values("n")
            if list(one["n"]) != list(ns):
                raise ValueError(f"{name}: expected n = {list(ns)}")
            offset = (index - (len(series) - 1) / 2) * TEAM_SERIES_STEP
            x = np.arange(len(ns)) + offset
            if name == TEAM_MATRIX:
                colour, marker, linestyle = (
                    team_style.colour,
                    team_style.marker,
                    team_style.linestyle,
                )
            else:
                (colour, marker), linestyle = family_style(name), "-"
            axis.plot(x, one[value], color=colour, linestyle=linestyle, linewidth=0.6, zorder=2)
            errorbar(
                axis,
                x,
                one[value],
                one["lower"],
                one["upper"],
                colour,
                marker,
                True,
                gid=f"{name}, {budget}",
            )
        axis.set_xticks(range(len(ns)), [str(n) for n in ns])
        axis.set_xlim(-0.5, len(ns) - 0.5)
        axis.set_xlabel(f"Team matches ${NAD}$ (not to scale)")
    families = [f for f in FAMILY_ORDER if table["forecaster"].str.startswith(f"{f}-").any()]
    handles = legend_handles(families, line=True)
    matrix = legend_handles(references=["team"])[0]
    matrix.set_label(matrix_label)
    handles += [matrix, Line2D([], [], linestyle="none", marker="none", label=legend_note)]
    figure.legend(handles=handles, loc="outside lower center", ncol=len(handles))
    return axes


def fig_app_team_gain(context: Context) -> plt.Figure:
    """Zone log-loss with team weights from n matches minus the same forecaster at n = 0,
    at B3 and B4 (test); below 0 is a gain."""
    table = team_gains(context)
    figure = new_figure(FULL_WIDTH, HEIGHTS["fig_app_team_gain"])
    axes = _team_panels(
        figure,
        table,
        "gain",
        (1, 2, 5, 10, 20),
        REFERENCE_STYLE["team"].label,
        "test; below 0: gain",
    )
    for axis in axes:
        zero_line(axis)
    axes[0].set_ylabel(f"Log-loss at ${NAD}$ {MINUS} at ${NAD} = 0$\n(nats per pass)")
    return figure


def fig_app_team_levels(context: Context) -> plt.Figure:
    """Zone log-loss with team weights against n, at B3 and B4, with the interval of each
    level (test); the team's own matrix at n = 0 is the zone transition matrix."""
    table = team_levels(context)
    figure = new_figure(FULL_WIDTH, HEIGHTS["fig_app_team_levels"])
    axes = _team_panels(
        figure,
        table,
        "log_loss",
        (0, 1, 2, 5, 10, 20),
        f"{REFERENCE_STYLE['team'].label}\n(${NAD} = 0$: {REFERENCE_STYLE[TRANSITION].label})",
        "test; lower is better",
    )
    axes[0].set_ylabel("Zone log-loss (nats per pass)")
    return figure


APPENDIX_FIGURES: list[Asset] = [
    Asset("fig_app_data", fig_app_data, needs_data=True),
    Asset("fig_app_simulation", fig_app_simulation),
    Asset("fig_app_parts", fig_app_parts),
    Asset("fig_app_xt", fig_app_xt),
    Asset("fig_app_endpoint_by_zone", fig_app_endpoint_by_zone),
    Asset("fig_app_completion_surface", fig_app_completion_surface),
    Asset("fig_app_completion_size", fig_app_completion_size),
    Asset("fig_app_completion_reliability", fig_app_completion_reliability),
    Asset("fig_app_team_report", fig_app_team_report),
    Asset("fig_app_team_gain", fig_app_team_gain),
    Asset("fig_app_team_levels", fig_app_team_levels),
]
