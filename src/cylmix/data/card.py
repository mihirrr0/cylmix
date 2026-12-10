"""Data card and its figures.

The card is public, so it follows one rule: counts of rows and matches are given for all
splits, and every other statistic (completion rate, passes per match, the three figures,
the properties of the recorded values) uses the training split only. The validation, test
and external sets stay unseen. The rows are read with the guarded loader, which returns
training rows only.
"""

from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402

from cylmix.data.load import load_actions, load_passes  # noqa: E402
from cylmix.data.split import SPLITS, TRAIN  # noqa: E402

INK = "#222222"
MUTED = "#8a8a8a"
BLUE = "#2f6db3"
FIGURE_NAMES: tuple[str, ...] = ("data_start_heatmap", "data_direction_rose", "data_length_hist")
GRID_HEADER: list[str] = ["Competition", "h", "measured on", "matches used", "share on the grid"]
TRAIN_COLUMNS: list[str] = [
    "match_id",
    "competition_id",
    "completed",
    "sb_start_x",
    "sb_start_y",
    "sb_end_x",
    "sb_end_y",
    "s_x",
    "s_y",
    "e_x",
    "e_y",
    "r",
    "ell",
    "theta",
]
# Range of 1-unit bins of the recorded x that the card shows, and the range that is
# searched for local peaks.
X_BINS_SHOWN = range(50, 70)
X_BINS_SEARCHED = range(30, 91)


def read_train_passes(passes_path: Path) -> pd.DataFrame:
    """Training rows of the pass table. Rows of the other splits are not loaded."""
    return load_passes(passes_path, splits=(TRAIN,), columns=TRAIN_COLUMNS)


def read_train_carries(actions_path: Path) -> pd.DataFrame:
    """Recorded start x of the training carries. Rows of the other splits are not loaded."""
    actions = load_actions(
        actions_path, splits=(TRAIN,), columns=["action_type", "competition_id", "sb_start_x"]
    )
    return actions[actions["action_type"] == "Carry"]


def _table(header: list[str], rows: list[list[Any]]) -> str:
    """Markdown table. Integers get thousands separators, text is left as it is."""

    def cell(value: Any) -> str:
        return (
            f"{value:,}" if isinstance(value, int) and not isinstance(value, bool) else str(value)
        )

    align = ["---"] + ["---:"] * (len(header) - 1)
    lines = [header, align, *[[cell(v) for v in row] for row in rows]]
    return "\n".join("| " + " | ".join(line) + " |" for line in lines)


def _split_table(counts: dict[str, dict[str, int]]) -> str:
    """Competition by split table with a total column and a total row."""
    rows = []
    for name, by_split in counts.items():
        values = [by_split.get(s, 0) for s in SPLITS]
        rows.append([name, *values, sum(values)])
    totals = [sum(row[i] for row in rows) for i in range(1, len(SPLITS) + 2)]
    rows.append(["Total", *totals])
    return _table(["Competition", *SPLITS, "total"], rows)


def _value_table(summary: dict[str, Any], key: str, label: str) -> str:
    """Observed values: training matches of each core league, and all matches together.

    The column over all matches gives the full list of observed values (SPEC section 2).
    The league columns use training matches only, so that the table does not show a
    distribution of validation, test or external rows.
    """
    core = summary["core_competitions"]
    train = summary[f"{key}_train"]
    n_matches = sum(sum(by_split.values()) for by_split in summary["matches"].values())
    rows = [
        [value, *[train.get(value, {}).get(name, 0) for name in core], sum(by.values())]
        for value, by in summary[key].items()
    ]
    rows.sort(key=lambda row: -row[-1])
    header = [label, *[f"{name} (train)" for name in core], f"all {n_matches:,} matches"]
    return _table(header, rows)


def _x_bin_counts(recorded_x: pd.Series) -> np.ndarray:
    """Number of values per 1-unit bin [k, k + 1) of a recorded x coordinate."""
    return np.bincount(np.floor(recorded_x.to_numpy()).astype(int).clip(0), minlength=130)


def _known_properties(
    summary: dict[str, Any], train: pd.DataFrame, carries: pd.DataFrame, ids: dict[int, str]
) -> dict[str, str]:
    """Tables and numbers of the section "Known properties of the raw data".

    Everything here is computed from training rows, or is a property of the recording
    format taken from the build summary.
    """
    out: dict[str, str] = {}
    names = summary["competitions"]

    # a. Range of the recorded values, on the matches that were used to measure h.
    range_rows = []
    for name in names:
        report = summary["grid_report"][name]
        low, high = report["recorded_min"], report["recorded_max"]
        range_rows.append(
            [
                name,
                f"{min(low['sb_start_x'], low['sb_end_x']):g}",
                f"{max(high['sb_start_x'], high['sb_end_x']):g}",
                f"{min(low['sb_start_y'], low['sb_end_y']):g}",
                f"{max(high['sb_start_y'], high['sb_end_y']):g}",
            ]
        )
    out["ranges"] = _table(
        ["Competition", "smallest x", "largest x", "smallest y", "largest y"], range_rows
    )
    pitch = summary["pitch"]
    coarse = max(summary["grid_step"].values())
    out["coarse_names"] = ", ".join(n for n in names if summary["grid_step"][n] == coarse)
    out["coarse_step"] = f"{coarse:g}"
    out["coarse_half"] = f"{coarse / 2:g}"
    out["coarse_half_x_m"] = f"{coarse / 2 * pitch['length_m'] / pitch['statsbomb_x_max']:.2f}"
    out["coarse_half_y_m"] = f"{coarse / 2 * pitch['width_m'] / pitch['statsbomb_y_max']:.2f}"

    # b. Passes recorded outside the pitch (a count of rows, all splits).
    clipping = summary["clipping"]
    outside = {n: k for n, k in clipping["passes_recorded_outside_pitch"].items() if k}
    out["outside_count"] = ", ".join(f"{k} in {n}" for n, k in outside.items()) or "none"
    ranges = []
    for axis, limit in (("x", pitch["statsbomb_x_max"]), ("y", pitch["statsbomb_y_max"])):
        found = clipping[f"recorded_outside_{axis}"]
        if found is not None:
            values = f"{found[0]:g}" if found[0] == found[1] else f"{found[0]:g} to {found[1]:g}"
            ranges.append(f"{axis} = {values} (pitch: 0 to {limit:g})")
    out["outside_ranges"] = "; ".join(ranges) or "none"

    # c. Training passes that lie exactly on a border after the clip.
    borders = [
        ("X = 0, own goal line", "x", 0.0),
        (f"X = {pitch['length_m']:g}, opponent goal line", "x", float(pitch["length_m"])),
        ("Y = 0, right touch line", "y", 0.0),
        (f"Y = {pitch['width_m']:g}, left touch line", "y", float(pitch["width_m"])),
    ]
    on_border = np.zeros(len(train), dtype=bool)
    border_rows = []
    for label, axis, value in borders:
        start = (train[f"s_{axis}"] == value).to_numpy()
        end = (train[f"e_{axis}"] == value).to_numpy()
        on_border |= start | end
        border_rows.append([label, int(start.sum()), int(end.sum())])
    out["border_table"] = _table(["Border", "start on it", "end on it"], border_rows)
    out["border_count"] = f"{int(on_border.sum()):,}"
    out["border_share"] = f"{100 * on_border.mean():.2f}%"

    # d. Ripple of the recorded x.
    pass_bins = _x_bin_counts(train["sb_start_x"])
    carry_bins = _x_bin_counts(carries["sb_start_x"])
    out["x_table"] = _table(
        ["recorded x", "pass starts", "carry starts"],
        [[f"{k} to {k + 1}", int(pass_bins[k]), int(carry_bins[k])] for k in X_BINS_SHOWN],
    )
    peaks = [k for k in X_BINS_SEARCHED if pass_bins[k] == pass_bins[k - 3 : k + 4].max()]
    out["x_peaks"] = ", ".join(str(k) for k in peaks)
    shown = slice(X_BINS_SHOWN.start, X_BINS_SHOWN.stop)
    ratio_rows = []
    groups = [
        (ids[c], train[train["competition_id"] == c], carries[carries["competition_id"] == c])
        for c in ids
        if (train["competition_id"] == c).any()
    ]
    for name, passes_of, carries_of in [*groups, ("All four leagues", train, carries)]:
        row = [name]
        for values in (passes_of["sb_start_x"], carries_of["sb_start_x"]):
            bins = _x_bin_counts(values)[shown]
            row += [f"{X_BINS_SHOWN.start + int(bins.argmin())}", f"{bins.min() / bins.max():.2f}"]
        ratio_rows.append(row)
    out["x_ratio_table"] = _table(
        [
            "Competition",
            "lowest bin (passes)",
            "lowest / highest",
            "lowest bin (carries)",
            "lowest / highest",
        ],
        ratio_rows,
    )

    # e. Difference between neighbouring cells of the 0.1 grid, for the recorded start x.
    # For two Poisson counts with the same mean, the median of |a - b| is 0.6745 sqrt(a + b).
    cells = np.bincount(np.round(train["sb_start_x"].to_numpy() * 10).astype(np.int64))
    first, second = cells[1:-1].astype(float), cells[2:].astype(float)
    used = (first + second) > 0
    first, second = first[used], second[used]
    mean = (first + second) / 2
    out["cell_difference"] = f"{100 * np.median(np.abs(first - second) / mean):.0f}%"
    out["cell_noise"] = f"{100 * np.median(0.6745 * np.sqrt(first + second) / mean):.0f}%"
    return out


def _save(figure: plt.Figure, figures_dir: Path, name: str) -> None:
    """Save as PNG and PDF without time stamps, so that a second run gives the same files."""
    figures_dir.mkdir(parents=True, exist_ok=True)
    figure.savefig(figures_dir / f"{name}.png", dpi=200, metadata={"Software": None})
    figure.savefig(figures_dir / f"{name}.pdf", metadata={"CreationDate": None, "ModDate": None})
    plt.close(figure)


def _draw_pitch(axis: plt.Axes, length: float = 105.0, width: float = 68.0) -> None:
    """Outline, halfway line and penalty areas, as thin lines over the data."""
    style = {"color": INK, "linewidth": 0.6, "alpha": 0.7, "fill": False}
    axis.add_patch(plt.Rectangle((0, 0), length, width, **style))
    axis.plot([length / 2, length / 2], [0, width], color=INK, linewidth=0.6, alpha=0.7)
    for x in (0.0, length - 16.5):
        axis.add_patch(plt.Rectangle((x, (width - 40.32) / 2), 16.5, 40.32, **style))
    axis.set_xlim(0, length)
    axis.set_ylim(0, width)
    axis.set_aspect("equal")


def plot_start_heatmap(train: pd.DataFrame, figures_dir: Path) -> None:
    """Share of training passes that start in each cell of 2.5 m x 2 m."""
    counts, _, _ = np.histogram2d(
        train["s_x"], train["s_y"], bins=(42, 34), range=((0, 105), (0, 68))
    )
    share = 100.0 * counts / counts.sum()
    figure, axis = plt.subplots(figsize=(7.0, 4.6), constrained_layout=True)
    image = axis.imshow(
        share.T,
        origin="lower",
        extent=(0, 105, 0, 68),
        cmap="Blues",
        vmin=0,
        interpolation="nearest",
    )
    _draw_pitch(axis)
    axis.set_xlabel("X (m), the team attacks toward X = 105")
    axis.set_ylabel("Y (m), left side of the attacking team is up")
    axis.set_title(
        f"Where open-play passes start (training split, n = {len(train):,})", fontsize=10
    )
    bar = figure.colorbar(image, ax=axis, shrink=0.85, pad=0.02)
    bar.set_label("share of passes per cell (%)")
    bar.outline.set_visible(False)
    _save(figure, figures_dir, FIGURE_NAMES[0])


def plot_direction_rose(train: pd.DataFrame, figures_dir: Path) -> None:
    """Rose plot of the pass direction theta, 72 sectors of 5 degrees.

    The radius is the square root of the share, so that the area of a sector is
    proportional to the number of passes in it.
    """
    edges = np.linspace(-np.pi, np.pi, 73)
    counts, _ = np.histogram(train["theta"], bins=edges)
    share = 100.0 * counts / counts.sum()
    figure = plt.figure(figsize=(4.8, 4.8), constrained_layout=True)
    axis = figure.add_subplot(projection="polar")
    axis.bar(
        edges[:-1],
        np.sqrt(share),
        width=np.diff(edges),
        align="edge",
        color=BLUE,
        edgecolor="white",
        linewidth=0.4,
    )
    ticks = np.array([0.5, 1.0, 2.0, 3.0])
    ticks = ticks[ticks <= share.max()]
    axis.set_rticks(np.sqrt(ticks), labels=[f"{t:g}%" for t in ticks], fontsize=7, color=MUTED)
    axis.set_thetagrids(
        [0, 90, 180, 270],
        labels=["θ = 0\nopponent goal", "θ = +π/2\nleft", "θ = π\nown goal", "θ = −π/2\nright"],
        fontsize=8,
    )
    axis.grid(color=MUTED, linewidth=0.4, alpha=0.5)
    axis.spines["polar"].set_visible(False)
    axis.set_title(
        f"Direction of open-play passes (training split, n = {len(train):,})\n"
        "share per 5° sector, area scale",
        fontsize=10,
    )
    _save(figure, figures_dir, FIGURE_NAMES[1])


def plot_length_hist(train: pd.DataFrame, figures_dir: Path) -> None:
    """Histograms of the length r (1 m bins) and of the log-length ell."""
    figure, axes = plt.subplots(1, 2, figsize=(8.0, 3.2), constrained_layout=True)
    weights = np.full(len(train), 100.0 / len(train))
    axes[0].hist(train["r"], bins=np.arange(0, 81, 1.0), weights=weights, color=BLUE)
    axes[0].set_xlabel("length r (m)")
    axes[0].set_ylabel("share of passes per bin (%)")
    axes[0].set_xlim(0, 80)
    axes[1].hist(train["ell"], bins=np.linspace(0, np.log(110), 61), weights=weights, color=BLUE)
    axes[1].set_xlabel("log-length ℓ = log r")
    axes[1].set_xlim(0, np.log(110))
    for axis in axes:
        axis.spines[["top", "right"]].set_visible(False)
        axis.grid(axis="y", color=MUTED, linewidth=0.4, alpha=0.4)
        axis.set_axisbelow(True)
    figure.suptitle(f"Length of open-play passes (training split, n = {len(train):,})", fontsize=10)
    _save(figure, figures_dir, FIGURE_NAMES[2])


def _train_statistics(train: pd.DataFrame, names: dict[int, str]) -> tuple[str, str]:
    """Tables of the completion rate and of the passes per match, training split only."""
    completion, per_match = [], []
    groups = [(names[cid], group) for cid, group in train.groupby("competition_id", sort=False)]
    groups.sort(key=lambda item: list(names.values()).index(item[0]))
    for name, group in [*groups, ("All core competitions", train)]:
        completion.append([name, len(group), f"{group['completed'].mean():.4f}"])
        n = group.groupby("match_id").size()
        per_match.append(
            [name, len(n), int(n.min()), f"{n.median():.0f}", f"{n.mean():.1f}", int(n.max())]
        )
    return (
        _table(["Competition", "passes", "completion rate"], completion),
        _table(["Competition", "matches", "min", "median", "mean", "max"], per_match),
    )


def write_data_card(summary: dict[str, Any], processed_dir: Path, results_dir: Path) -> None:
    """Write ``results/data_card.md`` and the figures ``results/figures/data_*``."""
    train = read_train_passes(processed_dir / "passes.parquet")
    carries = read_train_carries(processed_dir / "actions.parquet")
    figures_dir = results_dir / "figures"
    plot_start_heatmap(train, figures_dir)
    plot_direction_rose(train, figures_dir)
    plot_length_hist(train, figures_dir)

    names = summary["competitions"]
    ids = {int(cid): name for cid, name in summary["competition_ids"].items()}
    completion_table, per_match_table = _train_statistics(train, ids)
    known = _known_properties(summary, train, carries, ids)
    source = summary["data_source"]
    n_event_files = source["n_files"] - len(names)
    code = summary["code"]
    commit = code["git_commit"] + (
        " plus uncommitted changes" if code["uncommitted_changes"] else ""
    )

    filter_rows = [["all events of type Pass", *[summary["pass_events"][n] for n in names]]]
    for step in summary["filters"]:
        filter_rows.append([f"removed by {step['filter']}", *[step["removed"][n] for n in names]])
    filter_rows.append(
        ["open-play passes kept", *[summary["filters"][-1]["remaining"][n] for n in names]]
    )
    for row in filter_rows:
        row.append(sum(row[1:]))

    grid_rows = []
    for name in names:
        report = summary["grid_report"][name]
        grid_rows.append(
            [
                name,
                f"{summary['grid_step'][name]:g}",
                report["measured_on"],
                report["n_matches_used"],
                f"{min(report['share_on_grid'].values()):.4f}",
            ]
        )
    action_rows = [
        [kind, *[sum(by[n].values()) for n in names], sum(sum(by[n].values()) for n in names)]
        for kind, by in summary["actions"].items()
    ]

    text = f"""# Data card

<img src="../paper/logos/statsbomb_logo.png" alt="StatsBomb logo" width="240">

Data source: **StatsBomb** ([StatsBomb Open Data](https://github.com/statsbomb/open-data)).

## Licence

The data are provided under the StatsBomb Public Data User Agreement (`LICENSE.pdf` in the
data repository). Its obligations for this project:

- The data must not be distributed, reproduced or passed to a third party. So the raw
  files and the tables with one row per pass or action are not in this repository. Only
  aggregated counts and figures are.
- No commercial use of the data or of an analysis made from them.
- A publication of an analysis made from the data must name StatsBomb as the source and
  show the StatsBomb logo.

## Source and versions

| Item | Value |
|---|---|
| Data repository | `{source["repository"]}` (github.com/statsbomb/open-data redirects to it) |
| Pinned commit | `{source["commit"]}` |
| Raw files | {source["n_files"]:,} ({len(names)} match lists, {n_event_files:,} event files) |
| Master seed | {summary["master_seed"]} |
| Config | `configs/{summary["config"]["path"]}`, SHA-256 `{summary["config"]["sha256"]}` |
| Code version | `{commit}` |
| `passes.parquet` SHA-256 | `{summary["sha256"]["passes.parquet"]}` |
| `actions.parquet` SHA-256 | `{summary["sha256"]["actions.parquet"]}` |
| Split mapping SHA-256 | `{summary["sha256"]["splits mapping"]}` |

The split hash is the SHA-256 of the canonical JSON of the mapping match_id → split
(sorted keys, separators `,` and `:`). It is stored in `splits.json` next to the mapping.

## Matches by competition and split

Split by match, in time order, inside each core competition: sort by (match_date,
kick_off, match_id), then the first floor(0.70 n) matches are `train`, the next
floor(0.15 n) are `val` and the rest are `test`. The two external competitions are never
used for fitting and have the split `external`.

{_split_table(summary["matches"])}

## Open-play passes by competition and split

{_split_table(summary["passes"])}

## Filters

The filters are applied in this order. Each row gives the number of passes removed.

{_table(["Step", *names, "total"], filter_rows)}

`completed` is 1 if `pass.outcome` is absent and 0 for Incomplete, Out and Pass Offside.

## Observed values of `pass.type`

All events of type Pass, before any filter. `(absent)`, Recovery and Interception are
open play. The other five values are set pieces. The league columns count the training
matches only. The last column counts all matches of the six competitions, so it is the
full list of observed values.

{_value_table(summary, "pass_type_counts", "pass.type")}

## Observed values of `pass.outcome`

All events of type Pass, before any filter. Same columns as in the table above.

{_value_table(summary, "pass_outcome_counts", "pass.outcome")}

## Coordinates and dequantization

StatsBomb records x in [0, 120] and y in [0, 80], and the acting team attacks toward
x = 120. Metres: `X = x · 105/120`, `Y = (80 − y) · 68/80`. Length `r = ‖e − s‖`,
`ell = log r`, direction `theta = atan2(e_y − s_y, e_x − s_x)` in (−π, π]. `theta = 0`
points at the opponent goal and `theta = +π/2` points to the left of the attacking team.

The coordinates are recorded on a grid with step h (StatsBomb units). h is the largest
tested step for which at least 99.9% of the coordinates are multiples of the step. For a
core competition it is measured on the training matches only. Start x, start y, end x and
end y gave the same step in each competition and in each match that was used.

{_table(GRID_HEADER, grid_rows)}

Uniform noise U(−h/2, +h/2) is added to each of the 4 recorded coordinates of a pass.
Then the point is clipped to [0, 120] × [0, 80] and converted to metres. Passes with
r < 1.0 m after this step are dropped (filter C). The recorded values without noise are
kept in the `sb_*` columns.

Seed scheme: `{summary["seed_scheme"]}`. The noise of a match does not depend on the
other matches in the build or on their order.

## Known properties of the raw data

These points do not change the build. They are listed because a model can pick them up.
Counts of passes use the training split, apart from the row count in point 2.

**1. Recorded values start at one grid step, not at 0.** Range of the recorded pass
coordinates, on the matches that were used to measure h:

{known["ranges"]}

For {known["coarse_names"]} (h = {known["coarse_step"]}) the noise is
±{known["coarse_half"]} unit, which is {known["coarse_half_x_m"]} m along X and
{known["coarse_half_y_m"]} m along Y. A range that starts at one step and ends at
the pitch size suggests that a recorded value may be the label of a grid cell and not a
rounded position. The noise is centred on the recorded value, as the design says.

**2. Passes recorded outside the pitch.** Open-play passes with a recorded coordinate
outside the pitch, all splits: {known["outside_count"]}. Recorded values:
{known["outside_ranges"]}. These points are clipped to the border, so they move by more
than half a grid step.

**3. Points exactly on a border.** A value recorded on a border leaves the pitch for half
of the noise draws and is then clipped back. {known["border_count"]} training passes
({known["border_share"]}) have a start or an end exactly on a border:

{known["border_table"]}

**4. Ripple along x.** The number of training passes per 1-unit bin of the recorded start
x is not smooth. Bins that are higher than their three neighbours on each side, between
x = {X_BINS_SEARCHED.start} and x = {X_BINS_SEARCHED.stop - 1}: {known["x_peaks"]}.
Counts around the halfway line (x = 60), four leagues pooled:

{known["x_table"]}

Lowest bin in this range and its count divided by the count of the highest bin:

{known["x_ratio_table"]}

The pattern is in the recorded values, before any noise, and it shows as stripes in the
heat map below.

**5. Neighbouring grid cells differ in frequency.** Count the training passes per 0.1-cell
of the recorded start x. For two cells next to each other, the median difference of the
two counts is {known["cell_difference"]} of their mean. Counting noise alone would give
about {known["cell_noise"]}. The dequantization noise spreads each value over its own cell
only, so this pattern stays in the data at the scale of 0.1 unit (about 9 cm).

## Action table

`actions.parquet` holds all passes (also set pieces), carries and shots, without noise,
for the expected-threat surface. `success`: pass, outcome absent; carry, always true;
shot, goal. Rows by competition:

{_table(["Action", *names, "total"], action_rows)}

## Training split only

All numbers and figures below use the training split of the four core competitions.
No statistic of the validation, test or external rows is shown in this card, apart from
the counts above.

Completion rate:

{completion_table}

Open-play passes per match:

{per_match_table}

![Start positions](figures/{FIGURE_NAMES[0]}.png)

![Directions](figures/{FIGURE_NAMES[1]}.png)

![Lengths](figures/{FIGURE_NAMES[2]}.png)
"""
    results_dir.mkdir(parents=True, exist_ok=True)
    (results_dir / "data_card.md").write_text(text, encoding="utf-8")
