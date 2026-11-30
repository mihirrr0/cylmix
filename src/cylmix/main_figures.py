"""Figures of the main experiment (SPEC sections 4, 6 and 11).

Each figure is written as PDF and PNG, with a CSV file of the plotted numbers next to
it. The colours are from the Okabe-Ito palette, which stays distinct under the common
forms of colour blindness; each family also has its own marker, so the colour is never
the only sign of a family.
"""

from collections.abc import Sequence
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FixedLocator, NullLocator  # noqa: E402

from cylmix.tables import is_conditioned  # noqa: E402

INK = "#222222"
MUTED = "#8a8a8a"
GRID = "#e3e3e3"
SURFACE = "#ffffff"
# Colour and marker per family. The reference family is drawn in the ink colour.
FAMILY_STYLE: dict[str, tuple[str, str]] = {
    "IND": (INK, "o"),
    "CYL": ("#0072B2", "s"),
    "HIERF": ("#E69F00", "^"),
    "HIERI": ("#D55E00", "v"),
    "GMM4": ("#CC79A7", "D"),
}
FALLBACK_STYLE: tuple[str, str] = (MUTED, "o")
METRIC_WORDS: dict[str, str] = {
    "J": "Joint",
    "A": "Location",
    "D": "Direction",
    "L": "Length",
    "F": "Forecast",
}
FORECAST_COLUMNS: list[str] = ["family", "model", "K", "q", "metric", "mean"]
# Panels per row of the difference figure.
DIFFERENCE_COLUMNS_PER_ROW = 3
DIFFERENCE_COLUMNS: list[str] = [
    "metric",
    "budget",
    "q_budget",
    "model",
    "reference",
    "mean_difference",
    "lower",
    "upper",
]


def metric_symbol(metric: str) -> str:
    """A score name in matplotlib math text: ``F_B`` becomes ``$F_B$``."""
    base, _, suffix = metric.partition("_")
    return f"${base}_{{{suffix}}}$" if suffix else f"${base}$"


def metric_words(metric: str) -> str:
    """Plain words and the symbol of a score, for a panel title or an axis label."""
    words = METRIC_WORDS.get(metric.removesuffix("_B"), metric)
    return f"{words}, {metric_symbol(metric)}"


def _style_axis(axis: plt.Axes) -> None:
    axis.grid(axis="y", color=GRID, linewidth=0.6)
    axis.set_axisbelow(True)
    axis.tick_params(labelsize=7.5, colors=INK, length=2.5)
    for side in ("top", "right"):
        axis.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        axis.spines[side].set_color(MUTED)


def _save(figure: plt.Figure, stem: Path, numbers: pd.DataFrame) -> list[Path]:
    """Write ``<stem>.pdf``, ``<stem>.png`` and the plotted numbers as ``<stem>.csv``."""
    stem.parent.mkdir(parents=True, exist_ok=True)
    files = [stem.with_suffix(".pdf"), stem.with_suffix(".png"), stem.with_suffix(".csv")]
    # No creation date in the PDF, so the same numbers give the same file.
    figure.savefig(files[0], metadata={"CreationDate": None})
    figure.savefig(files[1], dpi=300)
    plt.close(figure)
    numbers.to_csv(files[2], index=False)
    return files


def forecast_numbers(means: pd.DataFrame, metric: str) -> pd.DataFrame:
    """The numbers of the forecast figure: one row per model with its mean of ``metric``.

    ``means`` has the columns ``family, model, K, q`` and ``metric``.
    """
    numbers = means[["family", "model", "K", "q"]].copy()
    numbers["metric"] = metric
    numbers["mean"] = means[metric].to_numpy(dtype=float)
    return numbers[FORECAST_COLUMNS]


def forecast_figure(
    numbers: pd.DataFrame,
    families: Sequence[str],
    budget_q: Sequence[int],
    stem: Path,
    passes_label: str,
) -> list[Path]:
    """Mean score against the number of free parameters, one line per family.

    ``numbers`` is the frame of ``forecast_numbers``. The x axis is logarithmic, with
    ticks at the budgets ``budget_q``. The legend sits under the axes, where no line can
    run into it.
    """
    metric = str(numbers["metric"].iloc[0])
    figure, axis = plt.subplots(figsize=(3.4, 3.0))
    for family in families:
        rows = numbers[numbers["family"] == family].sort_values("q")
        if rows.empty:
            continue
        colour, marker = FAMILY_STYLE.get(family, FALLBACK_STYLE)
        axis.plot(
            rows["q"],
            rows["mean"],
            color=colour,
            marker=marker,
            linewidth=1.3,
            markersize=5.0,
            markeredgecolor=SURFACE,
            markeredgewidth=0.7,
            label=family,
        )
    axis.set_xscale("log")
    axis.xaxis.set_major_locator(FixedLocator(list(budget_q)))
    axis.xaxis.set_minor_locator(NullLocator())
    axis.set_xticklabels([str(q) for q in budget_q])
    axis.set_xlabel("Free parameters $q$ (log scale)", fontsize=7.5, color=INK)
    where = "feasible " if is_conditioned(metric) else ""
    axis.set_ylabel(
        f"{metric_words(metric)}\n(nats per pass, {where}{passes_label} passes)",
        fontsize=7.5,
        color=INK,
    )
    _style_axis(axis)
    figure.legend(
        loc="lower center",
        ncol=len(families),
        fontsize=7,
        frameon=False,
        handlelength=1.6,
        columnspacing=1.0,
        labelcolor=INK,
    )
    figure.tight_layout(rect=(0, 0.07, 1, 1))
    return _save(figure, stem, numbers)


def difference_numbers(
    paired: pd.DataFrame,
    budgets: Sequence[tuple[str, int, str, str]],
    panels: Sequence[str],
) -> pd.DataFrame:
    """The numbers of the difference figure, one row per panel and budget.

    ``paired`` is the long frame of ``cylmix.main_tables.budget_table``. ``budgets``
    holds ``(budget, q, model, reference)`` in plot order.
    """
    rows = []
    for metric in panels:
        for budget, q, model, reference in budgets:
            row = paired[
                (paired["budget"] == budget)
                & (paired["model"] == model)
                & (paired["reference"] == reference)
                & (paired["metric"] == metric)
            ]
            if len(row) != 1:
                raise ValueError(
                    f"expected one paired row of {metric} for {model} minus {reference}, "
                    f"found {len(row)}"
                )
            row = row.iloc[0]
            rows.append(
                {
                    "metric": metric,
                    "budget": budget,
                    "q_budget": q,
                    "model": model,
                    "reference": reference,
                    "mean_difference": float(row["mean_difference"]),
                    "lower": float(row["lower"]),
                    "upper": float(row["upper"]),
                }
            )
    return pd.DataFrame(rows, columns=DIFFERENCE_COLUMNS)


def difference_figure(
    numbers: pd.DataFrame,
    model_family: str,
    reference_family: str,
    stem: Path,
    level: float,
) -> list[Path]:
    """Paired difference per budget with its interval, one panel per score.

    ``numbers`` is the frame of ``difference_numbers``. The panels fill rows of three, in
    the order of the frame. Every panel has its own y axis,
    because the job of a panel is to show where its intervals lie relative to zero; the
    sizes of the differences are compared in the table. Zero is inside every panel.
    """
    panels = list(dict.fromkeys(numbers["metric"]))
    colour, marker = FAMILY_STYLE.get(model_family, FALLBACK_STYLE)
    n_rows = -(-len(panels) // DIFFERENCE_COLUMNS_PER_ROW)
    figure, grid = plt.subplots(
        n_rows, DIFFERENCE_COLUMNS_PER_ROW, figsize=(7.1, 2.15 * n_rows + 0.3), squeeze=False
    )
    axes = grid.ravel()
    for axis in axes[len(panels) :]:
        axis.set_visible(False)
    for axis, metric in zip(axes, panels, strict=False):
        rows = numbers[numbers["metric"] == metric]
        positions = np.arange(len(rows))
        mean = rows["mean_difference"].to_numpy()
        lower, upper = rows["lower"].to_numpy(), rows["upper"].to_numpy()
        axis.axhline(0.0, color=INK, linewidth=0.8, zorder=1)
        axis.errorbar(
            positions,
            mean,
            yerr=[mean - lower, upper - mean],
            fmt=marker,
            color=colour,
            markersize=4.5,
            markeredgecolor=SURFACE,
            markeredgewidth=0.6,
            elinewidth=1.1,
            capsize=2.0,
            capthick=1.1,
            zorder=2,
        )
        low, high = min(0.0, float(lower.min())), max(0.0, float(upper.max()))
        margin = 0.08 * (high - low) if high > low else 1.0
        axis.set_ylim(low - margin, high + margin)
        axis.set_xticks(positions, [str(q) for q in rows["q_budget"]])
        axis.set_xlim(-0.5, len(rows) - 0.5)
        axis.set_title(metric_words(metric), fontsize=8, color=INK, loc="left")
        # Plain tick labels: an offset or a power of ten above the axis is easy to miss.
        axis.ticklabel_format(axis="y", style="plain", useOffset=False)
        _style_axis(axis)
        axis.set_xlabel("Free parameters $q$ of the budget", fontsize=7.5, color=INK)
    figure.supylabel(
        f"{model_family} minus {reference_family} (nats per pass, {100 * level:g}% interval)",
        fontsize=7.5,
        color=INK,
    )
    figure.tight_layout()
    return _save(figure, stem, numbers)
