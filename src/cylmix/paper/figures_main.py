"""The six figures of the main text, drawn from committed result files.

Builder interface: see ``cylmix.paper`` (``Asset``, ``Context``); the registry of this
module is ``MAIN_FIGURES``. Every builder returns a figure of the full text width. The
``*_numbers``-type functions (``forecast_levels``, ``differences_to_ind``,
``glance_numbers``, ``map_numbers``, ...) return what a figure plots together with the
rows and columns of its source file, so that a test can compare the drawn artists with
the source cells.

Two figures compute something from the committed model files, both with the library
functions that made the forecast maps ``results/figures/destination/test/manager.csv``:

- ``fig_anatomy``: the start ellipse of each component (``start_moments``,
  ``ellipse_axes``) and, at three starts on its major axis, the mean direction of a pass
  of the component given its start and its median length in that direction;
- ``fig_maps``: the zone forecast of GMM4-19 at the three start points of the maps
  (``zone_probabilities`` with the nodes per panel of ``configs/numerics.yaml``).

Before either is drawn, ``check_map_reproduction`` recomputes the IND-24 and CYL-16
columns of ``manager.csv`` and stops unless they agree bit for bit.

Sign convention: a difference is (first model) minus (second model) in the metric's own
direction. ``fig_glance`` turns every panel so that up favours CYL: a metric where lower
is better is plotted as minus the difference.
"""

from collections.abc import Sequence
from dataclasses import dataclass

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Arc, Ellipse, Rectangle
from matplotlib.ticker import MaxNLocator

from cylmix.decision.destination import DestinationControls, Location
from cylmix.decision.scouting_report import ellipse_axes, start_moments
from cylmix.decision.zones import ZoneControls, zone_probabilities
from cylmix.models import model_from_json
from cylmix.paper import Asset, Context
from cylmix.paper.style import (
    FAMILY_ORDER,
    FONT_SIZE,
    FULL_WIDTH,
    GUIDE,
    INK,
    LINE_WIDTH,
    NAD,
    NOTE_SIZE,
    REFERENCE_STYLE,
    SEQUENTIAL_MAP,
    SURFACE,
    american,
    apply_style,
    draw_pitch,
    errorbar,
    family_style,
    legend_handles,
    marker_kwargs,
    new_figure,
    note,
    panel_letter,
    zero_line,
)
from cylmix.params import n_component_params
from cylmix.pitch import N_ZONES, PITCH_LENGTH, PITCH_WIDTH, ZONES_X, ZONES_Y, zone_edges

MINUS = "\N{MINUS SIGN}"
TEST, VAL = "test", "val"
# Test points are filled, validation points hollow.
SPLITS: tuple[tuple[str, bool], ...] = ((TEST, True), (VAL, False))
BUDGETS: tuple[str, ...] = ("B1", "B2", "B3", "B4")
REFERENCE_FAMILY = "IND"
TRANSITION = "transition"
SPLIT_NOTE = "filled: test; hollow: validation"
POST_HOC = "post hoc"

# Committed source files, relative to the project folder; {split} is test or val.
MAIN_TABLE = "results/tables/main/{split}/table1_budgets.csv"
RAW_TABLE = "results/tables/main/{split}/tableS1_budgets_raw.csv"
FORECAST_CURVE = "results/figures/main/test/figure1_forecast_vs_parameters.csv"
POSTHOC_FORECAST = "results/tables/posthoc/{split}/phase5_cyl_minus_gmm4.csv"
SIM_PAIRED = "results/tables/sim_paired.csv"
ZONE_METRICS = "results/tables/destination/{split}/metrics_all.csv"
ZONE_RELIABILITY = "results/figures/destination/test/reliability.csv"
ZONE_PAIRED = "results/tables/destination/test/paired_vs_reference.csv"
ZONE_POSTHOC = "results/tables/posthoc/test/destination_cyl_minus_gmm4.csv"
ENDPOINT_POWER = "results/tables/destination/test/endpoint_value_power.csv"
COMPLETION_PAIRED = "results/tables/xpass/test/paired_within_budget.csv"
COMPLETION_POSTHOC = "results/tables/posthoc/test/xpass_cyl_minus_gmm4.csv"
TEAM_PAIRED = "results/tables/scouting/test/paired.csv"
RETRIEVAL_PAIRED = "results/tables/scouting/retrieval/test/paired.csv"
MANAGER_MAPS = "results/figures/destination/test/manager.csv"
MODEL_FILE = "results/models/{name}.json"
DESTINATION_CONFIG = "configs/destination.yaml"
NUMERICS_CONFIG = "configs/numerics.yaml"

HEIGHTS: dict[str, float] = {
    "fig_anatomy": 3.8,
    "fig_forecast": 2.5,
    "fig_parts": 2.55,
    "fig_calibration": 2.6,
    "fig_glance": 3.9,
    "fig_maps": 3.15,
}


class ReproductionError(RuntimeError):
    """The model files and library functions do not give the committed map numbers."""


def _read(context: Context, template: str, split: str = TEST) -> pd.DataFrame:
    return context.read_csv(*template.format(split=split).split("/"))


def _one(frame: pd.DataFrame, what: str) -> pd.Series:
    if len(frame) != 1:
        raise ValueError(f"expected one row of {what}, found {len(frame)}")
    return frame.iloc[0]


def _budget_x(budget: str) -> float:
    return float(BUDGETS.index(budget))


def _budget_ticks(axis: plt.Axes, label: bool = True) -> None:
    axis.set_xticks(range(len(BUDGETS)), BUDGETS)
    axis.set_xlim(-0.5, len(BUDGETS) - 0.5)
    if label:
        axis.set_xlabel("Budget")


def split_entry() -> Line2D:
    """A legend entry without a mark that explains filled and hollow markers."""
    return Line2D([], [], linestyle="none", marker="none", label=SPLIT_NOTE)


def budget_models(context: Context) -> pd.DataFrame:
    """Model, K and q of each family at each budget (``table1_budgets.csv``, test)."""
    table = _read(context, MAIN_TABLE)
    return table[["budget", "family", "model", "K", "q"]].reset_index(drop=True)


# ----- Figure 2: forecast score --------------------------------------------------------


def forecast_levels(context: Context) -> pd.DataFrame:
    """Mean ``F_B`` on test of every model of the forecast curve (IND at 8 sizes).

    Source: ``figure1_forecast_vs_parameters.csv`` (``family, model, K, q, mean``). Its 20
    models of the budgets must hold the ``F_B`` of ``table1_budgets.csv`` (test) exactly.
    """
    curve = _read(context, FORECAST_CURVE)
    if set(curve["metric"]) != {"F_B"}:
        raise ValueError("the forecast curve must hold F_B only")
    table = _read(context, MAIN_TABLE).set_index("model")["F_B"]
    shared = curve[curve["model"].isin(table.index)]
    if len(shared) != len(table) or not np.array_equal(
        shared["mean"].to_numpy(), table.loc[shared["model"]].to_numpy()
    ):
        raise ValueError("the forecast curve and the budget table disagree on F_B")
    return curve[["family", "model", "K", "q", "mean"]].reset_index(drop=True)


def differences_to_ind(context: Context, split: str, part: str = "F_B") -> pd.DataFrame:
    """Family minus IND at the same budget: ``<part>_minus_IND``, ``_lower``, ``_upper``.

    Source: ``table1_budgets.csv`` of ``split``, every row whose family is not IND.
    """
    table = _read(context, MAIN_TABLE, split)
    rows = table[table["family"] != REFERENCE_FAMILY]
    column = f"{part}_minus_IND"
    return pd.DataFrame(
        {
            "split": split,
            "part": part,
            "budget": rows["budget"],
            "family": rows["family"],
            "model": rows["model"],
            "reference": rows["reference"],
            "difference": rows[column],
            "lower": rows[f"{column}_lower"],
            "upper": rows[f"{column}_upper"],
        }
    ).reset_index(drop=True)


def cyl_minus_gmm4(context: Context, split: str) -> pd.DataFrame:
    """Paired CYL minus GMM4 in ``F_B`` on ``split`` (post hoc).

    Source: ``phase5_cyl_minus_gmm4.csv`` of ``split``, rows ``passes == split`` and
    ``metric == F_B``; columns ``mean_difference, lower, upper``.
    """
    table = _read(context, POSTHOC_FORECAST, split)
    rows = table[(table["passes"] == split) & (table["metric"] == "F_B")]
    if len(rows) != len(BUDGETS):
        raise ValueError(f"expected {len(BUDGETS)} rows of CYL minus GMM4 on {split}")
    return pd.DataFrame(
        {
            "split": split,
            "budget": rows["budget"],
            "model": rows["model"],
            "reference": rows["reference"],
            "difference": rows["mean_difference"],
            "lower": rows["lower"],
            "upper": rows["upper"],
        }
    ).reset_index(drop=True)


# Small x offsets inside a budget so that the intervals do not overlap.
FAMILY_OFFSET: dict[str, float] = {"CYL": -0.27, "GMM4": -0.09, "HIERF": 0.09, "HIERI": 0.27}
SPLIT_OFFSET: dict[str, float] = {TEST: -0.035, VAL: 0.035}


def fig_forecast(context: Context) -> plt.Figure:
    """(a) ``F_B`` against q, five families (test); (b) family minus IND with intervals;
    (c) paired CYL minus GMM4 (post hoc). Test filled, validation hollow."""
    figure = new_figure(FULL_WIDTH, HEIGHTS["fig_forecast"])
    grid = figure.add_gridspec(1, 3, width_ratios=[1.0, 1.45, 0.9])
    levels, scores, paired = (figure.add_subplot(grid[0, i]) for i in range(3))
    for axis, letter in ((levels, "a"), (scores, "b"), (paired, "c")):
        axis.set_label(letter)
        panel_letter(axis, letter)

    curve = forecast_levels(context)
    for family in FAMILY_ORDER:
        rows = curve[curve["family"] == family].sort_values("q")
        colour, marker = family_style(family)
        levels.plot(
            rows["q"],
            rows["mean"],
            color=colour,
            linewidth=LINE_WIDTH,
            gid=f"{family}, test",
            **marker_kwargs(colour, marker, True),
        )
    models = budget_models(context)
    budget_q = models[models["family"] == REFERENCE_FAMILY]["q"].tolist()
    levels.set_xscale("log")
    levels.set_xticks(budget_q, [str(q) for q in budget_q])
    levels.minorticks_off()
    levels.set_xlabel("Free parameters $q$ (log scale)")
    levels.set_ylabel("$F_B$ (nats per pass)")
    low, high = curve["mean"].min(), curve["mean"].max()
    levels.set_ylim(low - 0.06 * (high - low), high + 0.08 * (high - low))
    note(levels, 0.97, 0.04, "test", ha="right", va="bottom")

    for split, filled in SPLITS:
        table = differences_to_ind(context, split)
        for family, offset in FAMILY_OFFSET.items():
            rows = table[table["family"] == family]
            colour, marker = family_style(family)
            errorbar(
                scores,
                [_budget_x(b) + offset + SPLIT_OFFSET[split] for b in rows["budget"]],
                rows["difference"],
                rows["lower"],
                rows["upper"],
                colour,
                marker,
                filled,
                gid=f"{family} minus IND, {split}",
            )
        rows = cyl_minus_gmm4(context, split)
        colour, marker = family_style("GMM4")
        errorbar(
            paired,
            [_budget_x(b) + 2 * SPLIT_OFFSET[split] for b in rows["budget"]],
            rows["difference"],
            rows["lower"],
            rows["upper"],
            colour,
            marker,
            filled,
            gid=f"CYL minus GMM4, {split}",
        )
    for axis in (scores, paired):
        zero_line(axis)
        _budget_ticks(axis)
    scores.set_ylabel(f"Family {MINUS} IND, $F_B$ (nats per pass)")
    paired.set_ylabel(f"CYL {MINUS} GMM4, $F_B$ (nats per pass)")
    note(paired, 0.04, 0.97, POST_HOC, va="top")
    figure.legend(
        handles=[*legend_handles(FAMILY_ORDER, line=True), split_entry()],
        loc="outside lower center",
        ncol=len(FAMILY_ORDER) + 1,
    )
    return figure


# ----- Figure 3: score parts and conditioning ------------------------------------------

PARTS: tuple[tuple[str, str], ...] = (
    ("A_B", "location"),
    ("D_B", "direction"),
    ("L_B", "length"),
    ("J_B", "joint"),
    ("F_B", "forecast"),
)
PART_OFFSET: dict[str, float] = {"B1": -0.3, "B2": -0.1, "B3": 0.1, "B4": 0.3}
# Simulation with a known truth where only the pitch border links the direction.
SIMULATION = ("G-BND", "CYL-8", "IND-8")


def part_differences(context: Context) -> pd.DataFrame:
    """CYL minus IND in each score part, test and validation (``table1_budgets.csv``)."""
    frames = [differences_to_ind(context, split, part) for split, _ in SPLITS for part, _ in PARTS]
    table = pd.concat(frames, ignore_index=True)
    return table[table["family"] == "CYL"].reset_index(drop=True)


def raw_and_conditioned(context: Context) -> pd.DataFrame:
    """CYL minus IND in the raw ``F`` and in ``F_B``: real data (test) and simulation.

    Real data: ``tableS1_budgets_raw.csv`` (``F_minus_IND*``) and ``table1_budgets.csv``
    (``F_B_minus_IND*``), test, family CYL. Simulation: ``sim_paired.csv``, generator
    G-BND (only the border links the direction), CYL-8 minus IND-8, one row per seed.
    """
    raw = _read(context, RAW_TABLE)
    conditioned = _read(context, MAIN_TABLE)
    rows = []
    for budget in BUDGETS:
        a = _one(raw[(raw["budget"] == budget) & (raw["family"] == "CYL")], f"raw {budget}")
        b = _one(
            conditioned[(conditioned["budget"] == budget) & (conditioned["family"] == "CYL")],
            f"conditioned {budget}",
        )
        rows.append(
            {
                "source": "test",
                "label": budget,
                "raw": a["F_minus_IND"],
                "raw_lower": a["F_minus_IND_lower"],
                "raw_upper": a["F_minus_IND_upper"],
                "conditioned": b["F_B_minus_IND"],
                "conditioned_lower": b["F_B_minus_IND_lower"],
                "conditioned_upper": b["F_B_minus_IND_upper"],
            }
        )
    sim = _read(context, SIM_PAIRED)
    generator, model, reference = SIMULATION
    sim = sim[
        (sim["generator"] == generator) & (sim["model"] == model) & (sim["reference"] == reference)
    ]
    for seed in sorted(sim["seed"].unique()):
        one = sim[sim["seed"] == seed].set_index("metric")
        rows.append(
            {
                "source": "simulation",
                "label": f"seed {seed}",
                "raw": one.loc["F", "mean_difference"],
                "raw_lower": one.loc["F", "lower"],
                "raw_upper": one.loc["F", "upper"],
                "conditioned": one.loc["F_B", "mean_difference"],
                "conditioned_lower": one.loc["F_B", "lower"],
                "conditioned_upper": one.loc["F_B", "upper"],
            }
        )
    return pd.DataFrame(rows)


def fig_parts(context: Context) -> plt.Figure:
    """(a) CYL minus IND in each score part by budget; (b) raw against conditioned gain."""
    figure = new_figure(FULL_WIDTH, HEIGHTS["fig_parts"])
    grid = figure.add_gridspec(1, 2, width_ratios=[1.75, 1.0])
    parts, gains = figure.add_subplot(grid[0, 0]), figure.add_subplot(grid[0, 1])
    for axis, letter in ((parts, "a"), (gains, "b")):
        axis.set_label(letter)
        panel_letter(axis, letter)

    colour, marker = family_style("CYL")
    table = part_differences(context)
    ticks = [group + PART_OFFSET[b] for group in range(len(PARTS)) for b in BUDGETS]
    for group in range(1, len(PARTS)):
        parts.axvline(group - 0.5, color=GUIDE, linewidth=0.5, zorder=0)
    for split, filled in SPLITS:
        for group, (part, _) in enumerate(PARTS):
            rows = table[(table["split"] == split) & (table["part"] == part)]
            errorbar(
                parts,
                [group + PART_OFFSET[b] + SPLIT_OFFSET[split] for b in rows["budget"]],
                rows["difference"],
                rows["lower"],
                rows["upper"],
                colour,
                marker,
                filled,
                gid=f"CYL minus IND, {part}, {split}",
            )
    zero_line(parts)
    parts.set_xticks(ticks, [b[1] for _ in PARTS for b in BUDGETS], fontsize=NOTE_SIZE)
    parts.tick_params(axis="x", length=1.5, pad=1.5)
    parts.set_xlim(-0.5, len(PARTS) - 0.5)
    for group, (part, words) in enumerate(PARTS):
        parts.text(
            group,
            -0.09,
            f"{words}\n${part[0]}_B$",
            transform=parts.get_xaxis_transform(),
            ha="center",
            va="top",
            linespacing=1.1,
        )
    parts.set_ylabel(f"CYL {MINUS} IND (nats per pass)")
    parts.set_xlabel("Score part; budget B1 to B4 inside each", labelpad=24)
    note(parts, 0.02, 0.97, SPLIT_NOTE, va="top")

    gains_table = raw_and_conditioned(context)
    for source in ("test", "simulation"):
        rows = gains_table[gains_table["source"] == source]
        x = rows["raw"].to_numpy()
        y = rows["conditioned"].to_numpy()
        gains.errorbar(
            x,
            y,
            yerr=[y - rows["conditioned_lower"], rows["conditioned_upper"] - y],
            xerr=[x - rows["raw_lower"], rows["raw_upper"] - x],
            linestyle="none",
            color=colour,
            elinewidth=0.6,
            capsize=1.2,
            capthick=0.6,
            gid=f"CYL minus IND, {source}",
            zorder=3,
            **marker_kwargs(colour, marker, True),
        )
    zero_line(gains)
    zero_line(gains, horizontal=False)
    top = float(gains_table[["raw_upper", "conditioned_upper"]].to_numpy().max()) * 1.08
    gains.plot([0.0, top], [0.0, top], color=GUIDE, linewidth=0.6, zorder=0)
    gains.text(top, top, "equal ", fontsize=NOTE_SIZE, ha="right", va="bottom")
    for row in gains_table[gains_table["source"] == "test"].itertuples(index=False):
        gains.annotate(
            row.label,
            (row.raw, row.conditioned),
            xytext=(3, -3),
            textcoords="offset points",
            fontsize=NOTE_SIZE,
            va="top",
        )
    sim = gains_table[gains_table["source"] == "simulation"]
    gains.annotate(
        "simulation,\nborder link only",
        (float(sim["raw_upper"].max()), float(sim["conditioned"].mean())),
        xytext=(5, 0),
        textcoords="offset points",
        fontsize=NOTE_SIZE,
        ha="left",
        va="center",
    )
    gains.set_xlim(-0.004, top)
    gains.set_ylim(-0.007, top)
    gains.set_xlabel(f"Raw $F$, CYL {MINUS} IND (nats per pass)")
    gains.set_ylabel(f"$F_B$, CYL {MINUS} IND (nats per pass)")
    return figure


# ----- Figure 4: calibration of the zone forecasts -------------------------------------

TOP_LABEL_PANEL = "top label, equal-mass bins"
RELIABILITY_FORECASTERS: tuple[str, ...] = (TRANSITION, "IND-24", "CYL-16")
ECE_OFFSET: dict[str, float] = {
    "IND": -0.24,
    "CYL": -0.12,
    "GMM4": 0.0,
    "HIERF": 0.12,
    "HIERI": 0.24,
}


def calibration_levels(context: Context) -> pd.DataFrame:
    """Top-label calibration error of the budget models and of the transition matrix.

    Source: ``metrics_all.csv`` of test and validation, column ``top_label_ece``; the
    models of each budget come from ``table1_budgets.csv``.
    """
    models = budget_models(context)
    rows = []
    for split, _ in SPLITS:
        metrics = _read(context, ZONE_METRICS, split).set_index("model")["top_label_ece"]
        for row in models.itertuples(index=False):
            rows.append(
                {
                    "split": split,
                    "budget": row.budget,
                    "family": row.family,
                    "model": row.model,
                    "top_label_ece": metrics.loc[row.model],
                }
            )
        rows.append(
            {
                "split": split,
                "budget": "",
                "family": TRANSITION,
                "model": TRANSITION,
                "top_label_ece": metrics.loc[TRANSITION],
            }
        )
    return pd.DataFrame(rows)


def reliability_bins(context: Context) -> pd.DataFrame:
    """Bins of the most likely zone at B3 on test (``reliability.csv``, top-label panel)."""
    table = _read(context, ZONE_RELIABILITY)
    rows = table[
        (table["panel"] == TOP_LABEL_PANEL) & table["forecaster"].isin(RELIABILITY_FORECASTERS)
    ]
    columns = ["forecaster", "bin", "n", "mean_probability", "mean_outcome"]
    return rows[columns].reset_index(drop=True)


def fig_calibration(context: Context) -> plt.Figure:
    """(a) top-label calibration error by budget, five families and the transition matrix;
    (b) reliability of the most likely zone at B3 (test)."""
    figure = new_figure(FULL_WIDTH, HEIGHTS["fig_calibration"])
    grid = figure.add_gridspec(1, 2, width_ratios=[1.3, 1.0])
    levels, bins = figure.add_subplot(grid[0, 0]), figure.add_subplot(grid[0, 1])
    for axis, letter in ((levels, "a"), (bins, "b")):
        axis.set_label(letter)
        panel_letter(axis, letter)

    table = calibration_levels(context)
    matrix = REFERENCE_STYLE[TRANSITION]
    matrix_x = len(BUDGETS) - 0.25
    for split, filled in SPLITS:
        rows = table[table["split"] == split]
        for family in FAMILY_ORDER:
            one = rows[rows["family"] == family]
            colour, marker = family_style(family)
            levels.plot(
                [_budget_x(b) + ECE_OFFSET[family] + SPLIT_OFFSET[split] for b in one["budget"]],
                one["top_label_ece"],
                linestyle="none",
                gid=f"{family}, {split}",
                zorder=3,
                **marker_kwargs(colour, marker, filled),
            )
        value = float(_one(rows[rows["family"] == TRANSITION], "transition")["top_label_ece"])
        if split == TEST:
            levels.axhline(
                value, color=matrix.colour, linestyle=matrix.linestyle, linewidth=0.8, zorder=1
            )
        levels.plot(
            [matrix_x + 2 * SPLIT_OFFSET[split]],
            [value],
            linestyle="none",
            gid=f"{TRANSITION}, {split}",
            zorder=3,
            **marker_kwargs(matrix.colour, matrix.marker, filled),
        )
    levels.set_xticks([*range(len(BUDGETS)), matrix_x], [*BUDGETS, "matrix"])
    levels.set_xlim(-0.5, len(BUDGETS))
    levels.set_ylim(0.0, None)
    levels.set_xlabel("Budget")
    levels.set_ylabel("Top-label calibration error\n(probability)")
    note(levels, 0.98, 0.97, SPLIT_NOTE, ha="right", va="top")
    figure.legend(
        handles=legend_handles(FAMILY_ORDER, [TRANSITION], line=False),
        loc="outside lower center",
        ncol=len(FAMILY_ORDER) + 1,
    )

    reliability = reliability_bins(context)
    top = float(reliability[["mean_probability", "mean_outcome"]].to_numpy().max()) * 1.05
    bins.plot([0.0, top], [0.0, top], color=GUIDE, linewidth=0.6, zorder=0)
    handles = []
    for name in ("IND-24", "CYL-16", TRANSITION):
        rows = reliability[reliability["forecaster"] == name].sort_values("bin")
        if name == TRANSITION:
            colour, marker, linestyle, label = (
                matrix.colour,
                matrix.marker,
                matrix.linestyle,
                matrix.label,
            )
        else:
            (colour, marker), linestyle, label = family_style(name), "-", name
        line = bins.plot(
            rows["mean_probability"],
            rows["mean_outcome"],
            color=colour,
            linestyle=linestyle,
            linewidth=0.8,
            gid=name,
            label=label,
            zorder=2 if name == TRANSITION else 3,
            **marker_kwargs(colour, marker, True),
        )
        handles += line
    bins.set_xlim(0.0, top)
    bins.set_ylim(0.0, top)
    bins.set_aspect("equal")
    bins.set_xlabel("Forecast probability of the top zone")
    bins.set_ylabel("Observed frequency")
    bins.legend(handles=handles, loc="upper left", fontsize=NOTE_SIZE)
    note(bins, 0.98, 0.03, "budget B3, test", ha="right", va="bottom")
    return figure


# ----- Figure 5: the answer at a glance ------------------------------------------------


@dataclass(frozen=True)
class GlancePanel:
    """One metric of ``fig_glance``: ``sign`` is +1 where higher is better, else -1."""

    key: str
    label: str
    unit: str
    sign: int
    post_hoc: bool = False
    extra: str = ""


GLANCE_PANELS: tuple[GlancePanel, ...] = (
    GlancePanel("forecast", "Forecast $F_B$", "nats per pass", 1),
    GlancePanel("zone_log_loss", "Zone log-loss", "nats per pass", -1),
    GlancePanel("zone_top1", "Zone top-1", "share of passes", 1),
    GlancePanel("endpoint", "Predicted endpoint value", "$\\Delta$MSE, % of IND", -1, True),
    GlancePanel("completion", "Completion log-loss", "nats per pass", -1, True, "start only"),
    GlancePanel("team_0", "Team zone log-loss", "nats per pass", -1, False, f"${NAD}$ = 0"),
    GlancePanel("team_20", "Team zone log-loss", "nats per pass", -1, False, f"${NAD}$ = 20"),
    GlancePanel("retrieval", "Retrieval top-1", "share of players", 1),
)
VERSUS_IND = "CYL minus IND"
VERSUS_GMM4 = "CYL minus GMM4"
COMPUTED, NOT_COMPUTED, NOT_RUN = "computed", "not computed", "not run"
GLANCE_COLUMNS: list[str] = [
    "panel",
    "comparison",
    "budget",
    "status",
    "difference",
    "lower",
    "upper",
    "sign",
    "source",
]


def _glance_rows(
    panel: str,
    comparison: str,
    rows: pd.DataFrame,
    columns: tuple[str, str, str],
    source: str,
) -> list[dict[str, object]]:
    if rows["budget"].duplicated().any():
        raise ValueError(f"{panel}, {comparison}: more than one row per budget")
    found = {row["budget"]: row for _, row in rows.iterrows()}
    return [
        {
            "panel": panel,
            "comparison": comparison,
            "budget": budget,
            "status": COMPUTED,
            "difference": float(found[budget][columns[0]]),
            "lower": float(found[budget][columns[1]]),
            "upper": float(found[budget][columns[2]]),
            "source": source,
        }
        for budget in BUDGETS
        if budget in found
    ]


def _missing(
    panel: str, comparison: str, budgets: Sequence[str], status: str
) -> list[dict[str, object]]:
    return [
        {"panel": panel, "comparison": comparison, "budget": b, "status": status, "source": ""}
        for b in budgets
    ]


def glance_numbers(context: Context) -> pd.DataFrame:
    """CYL minus IND and CYL minus GMM4 on test, one row per panel, comparison and budget.

    ``difference, lower, upper`` keep the raw sign of the source file; ``sign`` turns them
    so that up favours CYL. A row without a number has the status "not computed" (no such
    comparison exists) or "not run" (the analysis did not use that budget).
    """
    rows: list[dict[str, object]] = []
    paired = ("mean_difference", "lower", "upper")
    plain = ("difference", "lower", "upper")

    table = _read(context, MAIN_TABLE)
    rows += _glance_rows(
        "forecast",
        VERSUS_IND,
        table[table["family"] == "CYL"],
        ("F_B_minus_IND", "F_B_minus_IND_lower", "F_B_minus_IND_upper"),
        MAIN_TABLE.format(split=TEST),
    )
    posthoc = _read(context, POSTHOC_FORECAST)
    posthoc = posthoc[(posthoc["passes"] == TEST) & (posthoc["metric"] == "F_B")]
    rows += _glance_rows(
        "forecast", VERSUS_GMM4, posthoc, paired, POSTHOC_FORECAST.format(split=TEST)
    )

    zones = _read(context, ZONE_PAIRED)
    zones = zones[zones["model"].str.startswith("CYL-")]
    zone_posthoc = _read(context, ZONE_POSTHOC)
    for panel, metric in (("zone_log_loss", "log_loss"), ("zone_top1", "top1")):
        rows += _glance_rows(
            panel, VERSUS_IND, zones[zones["metric"] == metric], paired, ZONE_PAIRED
        )
        rows += _glance_rows(
            panel,
            VERSUS_GMM4,
            zone_posthoc[zone_posthoc["metric"] == metric],
            paired,
            ZONE_POSTHOC,
        )

    endpoint = _read(context, ENDPOINT_POWER)
    rows += _glance_rows(
        "endpoint",
        VERSUS_IND,
        endpoint[endpoint["reference"].str.startswith("IND-")],
        ("delta_mse_percent", "lower_percent", "upper_percent"),
        ENDPOINT_POWER,
    )
    rows += _missing("endpoint", VERSUS_GMM4, BUDGETS, NOT_COMPUTED)

    completion = _read(context, COMPLETION_PAIRED)
    completion = completion[
        (completion["input"] == "start")
        & (completion["metric"] == "log_loss")
        & completion["model"].str.startswith("CYL-")
    ]
    rows += _glance_rows("completion", VERSUS_IND, completion, plain, COMPLETION_PAIRED)
    gmm4 = _read(context, COMPLETION_POSTHOC)
    gmm4 = gmm4[(gmm4["input"] == "start") & (gmm4["metric"] == "log_loss")]
    rows += _glance_rows("completion", VERSUS_GMM4, gmm4, plain, COMPLETION_POSTHOC)
    absent = [b for b in BUDGETS if b not in set(gmm4["budget"])]
    rows += _missing("completion", VERSUS_GMM4, absent, NOT_COMPUTED)

    team = _read(context, TEAM_PAIRED)
    team = team[
        (team["comparison"] == "family minus the reference family at the same n and budget")
        & team["model"].str.startswith("CYL-")
    ]
    for panel, n in (("team_0", 0), ("team_20", 20)):
        one = team[team["n"] == n]
        rows += _glance_rows(panel, VERSUS_IND, one, paired, TEAM_PAIRED)
        absent = [b for b in BUDGETS if b not in set(one["budget"])]
        rows += _missing(panel, VERSUS_IND, absent, NOT_RUN)
        rows += _missing(panel, VERSUS_GMM4, BUDGETS, NOT_COMPUTED)

    retrieval = _read(context, RETRIEVAL_PAIRED)
    retrieval = retrieval[
        (retrieval["metric"] == "top1") & retrieval["model"].str.startswith("CYL-")
    ]
    same_budget = retrieval["comparison"] == "family minus the reference family of the same budget"
    pair = (retrieval["comparison"] == "pair of two families at the same budget") & retrieval[
        "reference"
    ].str.startswith("GMM4-")
    rows += _glance_rows("retrieval", VERSUS_IND, retrieval[same_budget], plain, RETRIEVAL_PAIRED)
    rows += _glance_rows("retrieval", VERSUS_GMM4, retrieval[pair], plain, RETRIEVAL_PAIRED)

    frame = pd.DataFrame(rows).reindex(columns=GLANCE_COLUMNS)
    frame["sign"] = frame["panel"].map({panel.key: panel.sign for panel in GLANCE_PANELS})
    return frame


GLANCE_OFFSET: dict[str, float] = {VERSUS_IND: -0.12, VERSUS_GMM4: 0.12}
GLANCE_FAMILY: dict[str, str] = {VERSUS_IND: "CYL", VERSUS_GMM4: "GMM4"}
GLANCE_LABEL: dict[str, str] = {VERSUS_IND: "CYL vs IND", VERSUS_GMM4: f"CYL vs GMM4 ({POST_HOC})"}


def _glance_panel(axis: plt.Axes, panel: GlancePanel, rows: pd.DataFrame) -> None:
    lines = []
    if panel.extra:
        # The input or the n_ad of the panel goes right of its letter, at 8 pt: the script
        # of n_ad prints at 5.6 pt, and the note inside the panel stays short.
        axis.set_title(panel.extra, loc="right", fontsize=FONT_SIZE)
    if panel.post_hoc:
        lines.append(POST_HOC)
    for comparison in (VERSUS_IND, VERSUS_GMM4):
        mine = rows[rows["comparison"] == comparison]
        done = mine[mine["status"] == COMPUTED]
        colour, marker = family_style(GLANCE_FAMILY[comparison])
        if not done.empty:
            ends = np.sort(panel.sign * done[["lower", "upper"]].to_numpy(dtype=float), axis=1)
            errorbar(
                axis,
                [_budget_x(b) + GLANCE_OFFSET[comparison] for b in done["budget"]],
                panel.sign * done["difference"].to_numpy(dtype=float),
                ends[:, 0],
                ends[:, 1],
                colour,
                marker,
                True,
                gid=f"{comparison}, turned",
            )
        missing = mine[mine["status"] != COMPUTED]
        if missing.empty:
            continue
        if len(missing) == len(BUDGETS):
            lines.append(f"vs GMM4:\n{missing['status'].iloc[0]}")
            continue
        for row in missing.itertuples(index=False):
            if not (rows[rows["budget"] == row.budget]["status"] != COMPUTED).all():
                # The other comparison has a number at this budget: the note names the cell.
                lines.append(f"vs GMM4 at {row.budget}:\n{row.status}")
                continue
            axis.text(
                _budget_x(row.budget),
                0.5,
                row.status,
                transform=axis.get_xaxis_transform(),
                rotation=90,
                fontsize=NOTE_SIZE,
                ha="center",
                va="center",
                gid=f"{comparison}, {row.budget}, {row.status}",
            )
    zero_line(axis)
    _budget_ticks(axis, label=False)
    axis.set_ylabel(f"{panel.label}\n({panel.unit})")
    if lines:
        text = "\n".join(lines)
        note(axis, 0.98, 0.98, text, ha="right", va="top", linespacing=1.1, gid="note")


def fig_glance(context: Context) -> plt.Figure:
    """One panel per metric: CYL against IND and against GMM4 by budget (test), turned so
    that up favours CYL; post hoc series and panels are marked, missing cells named."""
    figure = new_figure(FULL_WIDTH, HEIGHTS["fig_glance"])
    axes = figure.subplots(2, 4)
    numbers = glance_numbers(context)
    for index, (axis, panel) in enumerate(zip(axes.ravel(), GLANCE_PANELS, strict=True)):
        letter = "abcdefgh"[index]
        axis.set_label(letter)
        panel_letter(axis, letter)
        _glance_panel(axis, panel, numbers[numbers["panel"] == panel.key])
    for axis in axes.ravel():
        # Room above the points for the notes of the panel.
        low, high = axis.get_ylim()
        axis.set_ylim(low, high + 0.35 * (high - low))
    # The two team panels are compared: one y range.
    team = [axis for axis, p in zip(axes.ravel(), GLANCE_PANELS, strict=True) if "team" in p.key]
    low = min(axis.get_ylim()[0] for axis in team)
    high = max(axis.get_ylim()[1] for axis in team)
    for axis in team:
        axis.set_ylim(low, high)
    figure.supxlabel("Budget", fontsize=FONT_SIZE)
    handles = [
        Line2D(
            [],
            [],
            linestyle="none",
            label=GLANCE_LABEL[comparison],
            **marker_kwargs(*family_style(GLANCE_FAMILY[comparison]), True),
        )
        for comparison in (VERSUS_IND, VERSUS_GMM4)
    ]
    handles.append(
        Line2D(
            [],
            [],
            linestyle="none",
            marker="none",
            label="test split; up favors CYL in every panel",
        )
    )
    figure.legend(handles=handles, loc="outside upper center", ncol=3)
    return figure


# ----- Figure 6 and the model computations: forecast maps ------------------------------


def map_settings(context: Context) -> tuple[str, tuple[Location, ...], int]:
    """Budget and start points of the maps (``configs/destination.yaml``) and the nodes per
    panel of the zone probabilities (``configs/numerics.yaml``)."""
    controls = DestinationControls.from_yaml(context.path(*DESTINATION_CONFIG.split("/")))
    zones = ZoneControls.from_yaml(context.path(*NUMERICS_CONFIG.split("/")))
    return controls.figure_budget, controls.figure_locations, zones.panel_nodes


def map_models(context: Context) -> list[str]:
    """IND, CYL and GMM4 at the budget of the maps (IND-24, CYL-16, GMM4-19)."""
    budget, _, _ = map_settings(context)
    models = budget_models(context)
    models = models[models["budget"] == budget].set_index("family")["model"]
    return [str(models.loc[family]) for family in ("IND", "CYL", "GMM4")]


def load_model(context: Context, name: str) -> object:
    """A fitted model from its committed file ``results/models/<name>.json``."""
    return model_from_json(context.path(*MODEL_FILE.format(name=name).split("/")).read_text())


def zone_forecast(model: object, location: Location, n_panel: int) -> np.ndarray:
    """P(zone | s) of the 192 zones at the start point of ``location`` (no floor)."""
    point = np.array([[location.x, location.y]], dtype=float)
    return zone_probabilities(model, point, n_panel=n_panel).probabilities[0]


def committed_maps(context: Context) -> pd.DataFrame:
    """The forecast maps of ``manager.csv`` without the column of the real end points."""
    table = _read(context, MANAGER_MAPS)
    return table[table["forecaster"] != "Real end points"].reset_index(drop=True)


def check_map_reproduction(context: Context) -> None:
    """Recompute the IND-24 and CYL-16 maps from the model files; stop unless they equal
    the committed ``manager.csv`` bit for bit."""
    _, locations, n_panel = map_settings(context)
    table = committed_maps(context)
    for name in map_models(context)[:2]:
        model = load_model(context, name)
        for location in locations:
            rows = table[(table["forecaster"] == name) & (table["location"] == location.name)]
            committed = rows.sort_values("zone")["probability"].to_numpy()
            computed = zone_forecast(model, location, n_panel)
            if committed.shape != (N_ZONES,) or not np.array_equal(committed, computed):
                raise ReproductionError(
                    f"the zone forecast of {name} at {location.name} differs from {MANAGER_MAPS}"
                )


MAP_COLUMNS: list[str] = ["location", "x", "y", "forecaster", "zone", "i_x", "i_y", "probability"]


def map_numbers(context: Context) -> pd.DataFrame:
    """Long table of the 12 maps: the transition matrix, IND-24 and CYL-16 from
    ``manager.csv``, and GMM4-19 computed at the same three points."""
    check_map_reproduction(context)
    _, locations, n_panel = map_settings(context)
    ind, cyl, gmm4 = map_models(context)
    table = committed_maps(context)
    table = table[table["forecaster"].isin([TRANSITION, ind, cyl])]
    zones = np.arange(N_ZONES)
    model = load_model(context, gmm4)
    computed = [
        pd.DataFrame(
            {
                "location": location.name,
                "x": location.x,
                "y": location.y,
                "forecaster": gmm4,
                "zone": zones,
                "i_x": zones // ZONES_Y,
                "i_y": zones % ZONES_Y,
                "probability": zone_forecast(model, location, n_panel),
            }
        )
        for location in locations
    ]
    return pd.concat([table[MAP_COLUMNS], *computed], ignore_index=True)


# Layout of the maps in inches. The pitch of each map (its colour mesh, 105 m) is drawn
# MAP_PITCH_WIDTH wide, at least 1.4 in so that a map reads at print size. The axes keep
# a margin of PITCH_MARGIN_M around it, just wider than half a pitch line, so that four
# such maps and the colour bars fit the text width.
MAP_PITCH_WIDTH = 1.405
PITCH_MARGIN_M = 0.3
MAP_WIDTH = MAP_PITCH_WIDTH * (PITCH_LENGTH + 2 * PITCH_MARGIN_M) / PITCH_LENGTH
MAP_GAP = 0.024
MAP_LEFT = 0.25
MAP_TOP = 0.2
MAP_ROW_GAP = 0.06
MAP_BAR_PAD = 0.04
MAP_BAR_WIDTH = 0.06


def fig_maps(context: Context) -> plt.Figure:
    """Zone forecasts from three start points (rows) for the transition matrix, IND-24,
    CYL-16 and GMM4-19 (columns); one colour scale per row; no realized passes."""
    numbers = map_numbers(context)
    _, locations, _ = map_settings(context)
    forecasters = [TRANSITION, *map_models(context)]
    x_edges, y_edges = zone_edges()
    apply_style()
    width, height = FULL_WIDTH, HEIGHTS["fig_maps"]
    figure = plt.figure(figsize=(width, height))
    map_height = (
        MAP_WIDTH * (PITCH_WIDTH + 2 * PITCH_MARGIN_M) / (PITCH_LENGTH + 2 * PITCH_MARGIN_M)
    )

    def box(left: float, top: float, w: float, h: float) -> list[float]:
        return [left / width, 1.0 - (top + h) / height, w / width, h / height]

    for row, location in enumerate(locations):
        here = numbers[numbers["location"] == location.name]
        top = float(here["probability"].max())
        row_top = MAP_TOP + row * (map_height + MAP_ROW_GAP)
        mesh = None
        for column, name in enumerate(forecasters):
            left = MAP_LEFT + column * (MAP_WIDTH + MAP_GAP)
            axis = figure.add_axes(box(left, row_top, MAP_WIDTH, map_height))
            axis.set_label(f"{location.name}, {name}")
            values = here[here["forecaster"] == name].sort_values("zone")["probability"]
            mesh = axis.pcolormesh(
                x_edges,
                y_edges,
                values.to_numpy().reshape(ZONES_X, ZONES_Y).T,
                cmap=SEQUENTIAL_MAP,
                vmin=0.0,
                vmax=top,
                zorder=1,
                gid=f"{location.name}, {name}",
                rasterized=True,
            )
            draw_pitch(axis)
            axis.set_xlim(-PITCH_MARGIN_M, PITCH_LENGTH + PITCH_MARGIN_M)
            axis.set_ylim(-PITCH_MARGIN_M, PITCH_WIDTH + PITCH_MARGIN_M)
            axis.plot(
                [location.x],
                [location.y],
                linestyle="none",
                marker="o",
                markersize=4.0,
                markerfacecolor=SURFACE,
                markeredgecolor=INK,
                markeredgewidth=0.8,
                zorder=6,
            )
            if row == 0:
                axis.set_title(REFERENCE_STYLE[TRANSITION].label if name == TRANSITION else name)
            if column == 0:
                axis.set_ylabel(
                    f"{american(location.label)}\n({location.x:g}, {location.y:g}) m",
                    fontsize=NOTE_SIZE,
                    labelpad=1.0,
                )
        bar_left = MAP_LEFT + len(forecasters) * MAP_WIDTH + (len(forecasters) - 1) * MAP_GAP
        bar_axis = figure.add_axes(
            box(bar_left + MAP_BAR_PAD, row_top + 0.06, MAP_BAR_WIDTH, map_height - 0.12)
        )
        bar = figure.colorbar(mesh, cax=bar_axis)
        bar.set_label("Probability", labelpad=1.0)
        bar.ax.yaxis.set_major_locator(MaxNLocator(nbins=4, steps=[1, 2, 5, 10]))
        bar.ax.tick_params(length=1.5, pad=1.0)
        bar.outline.set_visible(False)
    return figure


# ----- Figure 1: what is tested --------------------------------------------------------

# A schematic pass (no recorded pass) from the left-flank start point of the maps.
SCHEMATIC_DIRECTION_DEG = -35.0
SCHEMATIC_LENGTH_M = 24.0
SCHEMATIC_START = "left_flank"
# The labels of the schematic pass sit on an opaque white box drawn above the pitch lines
# (zorder 4) and below the marks of the pass (zorder 5), so a line that meets a label has a
# gap there. The pad is small so that a box does not reach a line its text does not meet.
SCHEMATIC_LABEL_BOX: dict[str, object] = {
    "boxstyle": "square,pad=0.1",
    "facecolor": "white",
    "edgecolor": "none",
    "linewidth": 0.0,
}
SCHEMATIC_LABEL_ZORDER = 4.5
ANGLE_NODES = 720
HIGHLIGHTED = 3
STARTS: tuple[str, ...] = ("minus", "centre", "plus")


def component_directions(model: object, points: np.ndarray, n: int = ANGLE_NODES) -> np.ndarray:
    """Mean direction of theta given the start s in each component, shape (P, K).

    p_k(theta | s) is proportional to p_k(s, theta) = vM(theta; mu_k, kappa_k)
    N(s; alpha_s + B_s u(theta), S_ss) (``component_log_prob_s_theta``); the mean
    direction is arg sum_i p_k(theta_i | s) u(theta_i) on n equally spaced nodes. For IND
    (B = 0) it is mu_k at every start.
    """
    points = np.asarray(points, dtype=float)
    theta = -np.pi + (np.arange(n) + 0.5) * 2.0 * np.pi / n
    starts = np.repeat(points, n, axis=0)
    log_p = model.component_log_prob_s_theta(starts, np.tile(theta, len(points)))
    log_p = log_p.reshape(len(points), n, -1)
    weights = np.exp(log_p - log_p.max(axis=1, keepdims=True))
    cos = np.einsum("pnk,n->pk", weights, np.cos(theta))
    sin = np.einsum("pnk,n->pk", weights, np.sin(theta))
    return np.arctan2(sin, cos)


def median_lengths(model: object, points: np.ndarray, directions: np.ndarray) -> np.ndarray:
    """exp(E[ell | s, theta]) in metres for each start (P) and component (K), with theta the
    direction of that start and component (``cond_ell_params``)."""
    out = np.empty_like(directions)
    for k in range(directions.shape[1]):
        mean, _ = model.cond_ell_params(points, directions[:, k])
        out[:, k] = np.exp(mean[:, k])
    return out


def component_geometry(model: object) -> pd.DataFrame:
    """Start ellipse of every component and the pass at three starts on its major axis.

    Ellipse: the 1-standard-deviation contour of the start (``start_moments``,
    ``ellipse_axes``). Starts: the two ends of the major axis ("minus", "plus") and the
    centre E[s]. At each start: the mean direction of theta given s and the median length
    in that direction. ``turn_deg`` is the change of the direction from "minus" to "plus".
    """
    mean, cov = start_moments(model)
    major, minor, angle = ellipse_axes(cov)
    unit = np.column_stack([np.cos(np.radians(angle)), np.sin(np.radians(angle))])
    rows = []
    for k in range(model.K):
        points = np.array([mean[k] - major[k] * unit[k], mean[k], mean[k] + major[k] * unit[k]])
        directions = component_directions(model, points)
        lengths = median_lengths(model, points, directions)
        turn = float(np.degrees(np.angle(np.exp(1j * (directions[2, k] - directions[0, k])))))
        for i, where in enumerate(STARTS):
            rows.append(
                {
                    "component": k,
                    "weight": float(model.weights[k]),
                    "centre_x": mean[k, 0],
                    "centre_y": mean[k, 1],
                    "semi_major_m": major[k],
                    "semi_minor_m": minor[k],
                    "angle_deg": angle[k],
                    "start": where,
                    "start_x": points[i, 0],
                    "start_y": points[i, 1],
                    "direction_rad": directions[i, k],
                    "length_m": lengths[i, k],
                    "turn_deg": turn,
                }
            )
    return pd.DataFrame(rows)


def highlighted_components(cyl: pd.DataFrame, ind: pd.DataFrame) -> tuple[list[int], list[int]]:
    """The CYL components whose direction turns most across the ellipse, and for each the
    IND component with the nearest start mean (each IND component used once)."""
    centres = cyl[cyl["start"] == "centre"].set_index("component")
    chosen = [int(k) for k in centres["turn_deg"].abs().sort_values(ascending=False).index]
    chosen = chosen[:HIGHLIGHTED]
    others = ind[ind["start"] == "centre"].set_index("component")
    partners: list[int] = []
    for k in chosen:
        point = centres.loc[k, ["centre_x", "centre_y"]].to_numpy(dtype=float)
        distance = np.hypot(*(others[["centre_x", "centre_y"]].to_numpy(dtype=float) - point).T)
        order = [int(j) for j in others.index[np.argsort(distance)] if int(j) not in partners]
        partners.append(order[0])
    return chosen, partners


def design_cells(context: Context) -> pd.DataFrame:
    """Free parameters per component (``cylmix.params``) and K at B1 and B4 of each family
    (``table1_budgets.csv``, test)."""
    models = budget_models(context)
    rows = []
    for family in FAMILY_ORDER:
        one = models[models["family"] == family].set_index("budget")
        rows.append(
            {
                "family": family,
                "per_component": n_component_params(family),
                "K_B1": int(one.loc[BUDGETS[0], "K"]),
                "K_B4": int(one.loc[BUDGETS[-1], "K"]),
            }
        )
    return pd.DataFrame(rows).set_index("family")


def _arrow(
    axis: plt.Axes, start: Sequence[float], end: Sequence[float], colour: str, gid: str
) -> None:
    axis.annotate(
        "",
        xy=(float(end[0]), float(end[1])),
        xytext=(float(start[0]), float(start[1])),
        arrowprops={
            "arrowstyle": "-|>,head_length=0.32,head_width=0.16",
            "color": colour,
            "linewidth": 0.8,
            "shrinkA": 0.0,
            "shrinkB": 0.0,
        },
        annotation_clip=False,
        gid=gid,
        zorder=5,
    )


def _draw_components(
    axis: plt.Axes, geometry: pd.DataFrame, chosen: Sequence[int], family: str
) -> None:
    colour, _ = family_style(family)
    for row in geometry[geometry["start"] == "centre"].itertuples(index=False):
        bold = row.component in chosen
        shape = {
            "xy": (row.centre_x, row.centre_y),
            "width": 2.0 * row.semi_major_m,
            "height": 2.0 * row.semi_minor_m,
            "angle": row.angle_deg,
        }
        axis.add_patch(
            Ellipse(
                **shape,
                facecolor="none",
                edgecolor=colour,
                alpha=0.9 if bold else 0.4,
                linewidth=0.9 if bold else 0.4,
                zorder=3 if bold else 2,
                gid=f"{family} component {row.component}",
            )
        )
        if bold:
            axis.add_patch(Ellipse(**shape, facecolor=colour, alpha=0.15, linewidth=0, zorder=2))
    for row in geometry[geometry["component"].isin(chosen)].itertuples(index=False):
        end = (
            row.start_x + row.length_m * np.cos(row.direction_rad),
            row.start_y + row.length_m * np.sin(row.direction_rad),
        )
        _arrow(axis, (row.start_x, row.start_y), end, INK, f"{family} {row.component} {row.start}")
        axis.plot(
            [row.start_x], [row.start_y], linestyle="none", marker="o", markersize=2.0, color=INK
        )


# Columns of the design map as fractions of the panel width: row names, then the four
# answers to "what depends on the start inside a component".
DESIGN_COLUMNS: tuple[tuple[str, float], ...] = (
    ("", 0.145),
    ("length only", 0.365),
    ("length and direction", 0.17),
    ("whole end point", 0.16),
    ("nothing", 0.16),
)
DESIGN_ROWS: tuple[str, ...] = ("length and\ndirection\n(polar)", "coordinates\n(Cartesian)")
DESIGN_HEADER = 0.2
# Share of the "length only" cell that holds IND; HIERF and HIERI fill the rest.
DESIGN_IND_SHARE = 0.4
CELL_FILL = "#f5f5f5"


def _design_block(
    axis: plt.Axes, x: float, top: float, name: str, colour: str, lines: Sequence[str], gid: str
) -> None:
    """A family name (bold) and lines of detail under it, centred at ``x``."""
    axis.annotate(
        name,
        (x, top),
        xytext=(0.0, -3.0),
        textcoords="offset points",
        ha="center",
        va="top",
        color=colour,
        fontweight="bold",
        gid=f"{gid}, name",
    )
    axis.annotate(
        "\n".join(lines),
        (x, top),
        xytext=(0.0, -14.0),
        textcoords="offset points",
        ha="center",
        va="top",
        fontsize=NOTE_SIZE,
        linespacing=1.15,
        gid=f"{gid}, details",
    )


def _design_map(axis: plt.Axes, cells: pd.DataFrame) -> None:
    """Rows: how the end point is described; columns: what depends on the start inside a
    component. Each fitted cell: free parameters per component and K at B1 and B4."""
    axis.set_xlim(0.0, 1.0)
    axis.set_ylim(0.0, 1.0)
    axis.axis("off")
    edges = np.cumsum([0.0, *[w for _, w in DESIGN_COLUMNS]])
    height = (1.0 - DESIGN_HEADER) / len(DESIGN_ROWS)
    axis.text(
        0.5 * (edges[1] + edges[-1]),
        1.0,
        "What depends on the start inside a component",
        ha="center",
        va="top",
    )
    axis.text(0.0, 1.0 - DESIGN_HEADER + 0.02, "End point\ndescribed by", va="bottom")
    for j, (name, _) in enumerate(DESIGN_COLUMNS[1:], start=1):
        axis.text(0.5 * (edges[j] + edges[j + 1]), 1.0 - DESIGN_HEADER + 0.02, name, ha="center")
    for i, name in enumerate(DESIGN_ROWS):
        axis.text(0.0, 1.0 - DESIGN_HEADER - (i + 0.5) * height, name, va="center")

    def frame(i: int, j: int, fill: str) -> tuple[float, float, float]:
        x0, top = edges[j], 1.0 - DESIGN_HEADER - i * height
        axis.add_patch(
            Rectangle(
                (x0 + 0.003, top - height + 0.02),
                edges[j + 1] - x0 - 0.006,
                height - 0.04,
                facecolor=fill,
                edgecolor=GUIDE,
                linewidth=0.6,
                zorder=1,
            )
        )
        return x0, edges[j + 1], top - 0.02

    def details(family: str) -> list[str]:
        row = cells.loc[family]
        return [
            f"{row.per_component} per component",
            f"K = {row.K_B1} at B1",
            f"K = {row.K_B4} at B4",
        ]

    x0, x1, top = frame(0, 1, SURFACE)
    split = x0 + DESIGN_IND_SHARE * (x1 - x0)
    axis.plot([split, split], [top - height + 0.08, top - 0.04], color=GUIDE, linewidth=0.5)
    _design_block(
        axis, 0.5 * (x0 + split), top, "IND", family_style("IND")[0], details("IND"), "IND"
    )
    _design_block(
        axis,
        0.5 * (split + x1),
        top,
        "HIERF, HIERI",
        INK,
        [*details("HIERF"), "direction: mixture of 3"],
        "HIER",
    )
    x0, x1, top = frame(0, 2, SURFACE)
    _design_block(axis, 0.5 * (x0 + x1), top, "CYL", family_style("CYL")[0], details("CYL"), "CYL")
    x0, x1, top = frame(1, 3, SURFACE)
    _design_block(
        axis, 0.5 * (x0 + x1), top, "GMM4", family_style("GMM4")[0], details("GMM4"), "GMM4"
    )
    x0, x1, top = frame(1, 4, CELL_FILL)
    _design_block(
        axis,
        0.5 * (x0 + x1),
        top,
        "GMM4",
        INK,
        ["start and end", "independent:", "not fitted"],
        "GMM4 independent",
    )
    for i, j in ((0, 3), (0, 4), (1, 1), (1, 2)):
        frame(i, j, CELL_FILL)


def fig_anatomy(context: Context) -> plt.Figure:
    """(a) one pass as start, length and direction; (b) the components of IND-24 and
    CYL-16; (c) how the families spend their parameters."""
    check_map_reproduction(context)
    _, locations, _ = map_settings(context)
    ind_name, cyl_name, _ = map_models(context)
    ind = component_geometry(load_model(context, ind_name))
    cyl = component_geometry(load_model(context, cyl_name))
    chosen_cyl, chosen_ind = highlighted_components(cyl, ind)

    figure = new_figure(FULL_WIDTH, HEIGHTS["fig_anatomy"])
    grid = figure.add_gridspec(2, 3, height_ratios=[1.0, 1.12])
    one = figure.add_subplot(grid[0, 0])
    left, right = figure.add_subplot(grid[0, 1]), figure.add_subplot(grid[0, 2])
    design = figure.add_subplot(grid[1, :])
    for axis, label in ((one, "a"), (left, "b, IND"), (right, "b, CYL"), (design, "c")):
        axis.set_label(label)
    for axis, letter in ((one, "a"), (left, "b"), (design, "c")):
        panel_letter(axis, letter)

    start = next(location for location in locations if location.name == SCHEMATIC_START)
    draw_pitch(one)
    direction = np.radians(SCHEMATIC_DIRECTION_DEG)
    end = (
        start.x + SCHEMATIC_LENGTH_M * np.cos(direction),
        start.y + SCHEMATIC_LENGTH_M * np.sin(direction),
    )
    one.plot(
        [start.x, start.x + 14.0],
        [start.y, start.y],
        color=INK,
        linewidth=0.5,
        linestyle=(0, (2.0, 1.5)),
        zorder=5,
    )
    one.add_patch(
        Arc(
            (start.x, start.y),
            20.0,
            20.0,
            theta1=SCHEMATIC_DIRECTION_DEG,
            theta2=0.0,
            edgecolor=INK,
            linewidth=0.6,
            zorder=5,
        )
    )
    _arrow(one, (start.x, start.y), end, INK, gid="schematic pass")
    one.plot([start.x], [start.y], linestyle="none", marker="o", markersize=3.5, color=INK)
    label = {"bbox": SCHEMATIC_LABEL_BOX, "zorder": SCHEMATIC_LABEL_ZORDER}
    # 3 m left of the start, so that the box stays clear of the start marker below it.
    one.text(start.x - 3.0, start.y, "start $s$", ha="right", va="center", **label)
    one.text(start.x + 12.5, start.y - 4.0, "direction $\\theta$", ha="left", va="center", **label)
    one.text(
        0.5 * (start.x + end[0]) - 2.0,
        0.5 * (start.y + end[1]) - 2.0,
        # exp, not e: the paper writes e for the end point of a pass.
        "length $r = \\exp(\\ell)$",
        ha="right",
        va="top",
        **label,
    )
    # 1 m left of the end, so that the box stays clear of the goal line.
    one.text(
        end[0] - 1.0, end[1] - 2.0, "end point", ha="left", va="top", fontsize=NOTE_SIZE, **label
    )
    one.annotate(
        "attack",
        xy=(72.0, 5.0),
        xytext=(36.0, 5.0),
        fontsize=NOTE_SIZE,
        va="center",
        arrowprops={"arrowstyle": "-|>", "color": INK, "linewidth": 0.6},
    )

    for axis, geometry, chosen, family, name in (
        (left, ind, chosen_ind, "IND", ind_name),
        (right, cyl, chosen_cyl, "CYL", cyl_name),
    ):
        draw_pitch(axis)
        _draw_components(axis, geometry, chosen, family)
        axis.set_title(name)

    _design_map(design, design_cells(context))
    return figure


MAIN_FIGURES: list[Asset] = [
    Asset("fig_anatomy", fig_anatomy),
    Asset("fig_forecast", fig_forecast),
    Asset("fig_parts", fig_parts),
    Asset("fig_calibration", fig_calibration),
    Asset("fig_glance", fig_glance),
    Asset("fig_maps", fig_maps),
]
