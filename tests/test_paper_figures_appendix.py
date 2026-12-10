"""The appendix figures of the paper: drawn numbers against the source cells, sizes, text.

The expected numbers are read here from the committed files with plain pandas filters,
not with the functions of ``cylmix.paper.figures_appendix``; the drawn numbers are read
back from the matplotlib artists. The data figure is drawn from synthetic rows handed over
by a context that stands in for the pass table, so no test reads a pass row.
"""

import json
import re
from collections.abc import Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import Collection, QuadMesh
from matplotlib.lines import Line2D
from matplotlib.patches import Ellipse
from matplotlib.text import Annotation, Text
from matplotlib.transforms import Bbox

from cylmix.paper import Context, DataNotAllowed, build_assets, registered_assets, style
from cylmix.paper import figures_appendix as app
from cylmix.pitch import PITCH_LENGTH, PITCH_WIDTH, zone_index

ROOT = Path(__file__).resolve().parents[1]
CONTEXT = Context(root=ROOT)
NAMES = [
    "fig_app_data",
    "fig_app_simulation",
    "fig_app_parts",
    "fig_app_xt",
    "fig_app_endpoint_by_zone",
    "fig_app_completion_surface",
    "fig_app_completion_size",
    "fig_app_completion_reliability",
    "fig_app_team_report",
    "fig_app_team_gain",
    "fig_app_team_levels",
]
LETTERS = {
    "fig_app_data": "abc",
    "fig_app_simulation": "ab",
    "fig_app_parts": "abcde",
    "fig_app_xt": "",
    "fig_app_endpoint_by_zone": "abc",
    "fig_app_completion_surface": "abc",
    "fig_app_completion_size": "abc",
    "fig_app_completion_reliability": "ab",
    "fig_app_team_report": "",
    "fig_app_team_gain": "ab",
    "fig_app_team_levels": "ab",
}
SPLITS = ["test", "val"]
BUDGETS = ["B1", "B2", "B3", "B4"]
MINUS = "\N{MINUS SIGN}"


def _csv(path: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / path)


@dataclass(frozen=True)
class RowsContext(Context):
    """A context whose pass table is a given frame (the training rows of a test)."""

    rows: pd.DataFrame | None = None

    def training_passes(self, columns: Sequence[str] | None = None) -> pd.DataFrame:
        if not self.with_data:
            raise DataNotAllowed("pass rows are read only with --with-data")
        return self.rows if columns is None else self.rows[list(columns)]


def _synthetic_rows(n: int = 4000, seed: int = 7) -> pd.DataFrame:
    rng = np.random.default_rng(seed)
    rows = pd.DataFrame(
        {
            "s_x": rng.uniform(0.0, 105.0, n),
            "s_y": rng.uniform(0.0, 68.0, n),
            "theta": rng.uniform(-np.pi, np.pi, n),
            "ell": np.log(rng.uniform(1.0, 105.0, n)),
            "unused": rng.normal(size=n),
        }
    )
    # The far borders belong to the last cell, sector and bin.
    rows.loc[0, ["s_x", "s_y", "theta", "ell"]] = [105.0, 68.0, np.pi, np.log(110.0)]
    rows.loc[1, ["s_x", "s_y", "theta", "ell"]] = [0.0, 0.0, -np.pi, 0.0]
    return rows


SYNTHETIC = _synthetic_rows()


@pytest.fixture(scope="module")
def figures():
    data_context = RowsContext(root=ROOT, with_data=True, rows=SYNTHETIC)
    with matplotlib.rc_context():
        built = {
            asset.name: asset.build(data_context if asset.needs_data else CONTEXT)
            for asset in app.APPENDIX_FIGURES
        }
        for figure in built.values():
            figure.canvas.draw()
        yield built
        for figure in built.values():
            plt.close(figure)


@pytest.fixture(scope="module")
def plotted(figures):
    return {name: style.plotted_numbers(figure) for name, figure in figures.items()}


def _series(table: pd.DataFrame, panel: str, series: str, by: str = "x") -> pd.DataFrame:
    rows = table[(table["panel"] == panel) & (table["series"] == series)]
    assert not rows.empty, f"no series {series!r} in panel {panel!r}"
    return rows.sort_values([by, "index"]).reset_index(drop=True)


def _close(drawn: Sequence[float], expected: Sequence[float]) -> None:
    np.testing.assert_allclose(
        np.asarray(drawn, dtype=float), np.asarray(expected, dtype=float), rtol=0, atol=1e-12
    )


def _drawn_points(artist: object, step: float = 0.5) -> np.ndarray:
    """Points every ``step`` pixels along the lines ``artist`` draws (display coordinates);
    a marker counts as its centre."""
    if isinstance(artist, Line2D):
        lines = [artist.get_transform().transform(artist.get_xydata())]
    else:
        transform = artist.get_transform()
        paths = artist.get_paths() if isinstance(artist, Collection) else [artist.get_path()]
        lines = [
            line
            for path in paths
            for line in transform.transform_path(path).to_polygons(closed_only=False)
        ]
    points = []
    for line in lines:
        line = np.asarray(line, dtype=float)
        points.append(line)
        for a, b in zip(line[:-1], line[1:], strict=True):
            n = int(np.ceil(np.hypot(*(b - a)) / step)) + 1
            points.append(a + np.linspace(0.0, 1.0, n)[:, None] * (b - a))
    return np.concatenate(points) if points else np.empty((0, 2))


def _in_box(points: np.ndarray, box: Bbox) -> np.ndarray:
    """Which of ``points`` lie in ``box`` (display coordinates)."""
    x, y = points[:, 0], points[:, 1]
    return (x >= box.x0) & (x <= box.x1) & (y >= box.y0) & (y <= box.y1)


def _pitch_lines(axis: plt.Axes) -> list[object]:
    """The lines of ``style.draw_pitch``: the patches and lines without a gid."""
    return [
        a
        for a in [*axis.patches, *axis.lines]
        if a.get_gid() is None and not (isinstance(a, Line2D) and a.get_linestyle() == "None")
    ]


# ----- registry, data flag, every figure -----------------------------------------------


def test_registry_holds_the_appendix_figures():
    assert [asset.name for asset in app.APPENDIX_FIGURES] == NAMES
    assert [a.name for a in app.APPENDIX_FIGURES if a.needs_data] == ["fig_app_data"]
    names = [asset.name for asset in registered_assets()]
    assert len(names) == len(set(names))
    assert set(NAMES) <= set(names)
    assert set(app.HEIGHTS) == set(NAMES)
    assert "fig_app_zone_reliability" not in names


def test_data_figure_needs_the_data_flag_and_keeps_its_last_file(tmp_path):
    with pytest.raises(DataNotAllowed):
        app.fig_app_data(CONTEXT)
    old = tmp_path / "paper" / "figures" / "fig_app_data.pdf"
    old.parent.mkdir(parents=True)
    old.write_bytes(b"earlier figure")
    states = build_assets(CONTEXT, tmp_path / "paper", tmp_path / "plotted", ["fig_app_data"])
    assert list(states) == ["fig_app_data"] and states["fig_app_data"].startswith("skipped")
    assert old.read_bytes() == b"earlier figure"
    assert not (tmp_path / "plotted").exists()


@pytest.mark.parametrize("name", NAMES)
def test_size_is_the_printed_size(figures, name, tmp_path):
    figure = figures[name]
    assert tuple(figure.get_size_inches()) == pytest.approx((6.5, app.HEIGHTS[name]))
    pdf = tmp_path / f"{name}.pdf"
    with matplotlib.rc_context(style.RC):
        figure.savefig(pdf, format="pdf", metadata=style.PDF_METADATA)
    data = pdf.read_bytes()
    box = re.search(rb"/MediaBox \[ 0 0 ([\d.]+) ([\d.]+) \]", data)
    assert float(box.group(1)) == pytest.approx(72 * 6.5)
    assert float(box.group(2)) == pytest.approx(72 * app.HEIGHTS[name])
    assert b"/Type3" not in data and b"/FontFile2" in data


@pytest.mark.parametrize("name", NAMES)
def test_no_text_below_seven_points(figures, name):
    sizes = style.text_sizes(figures[name])
    assert sizes
    assert not [(text, size) for text, size in sizes if size < style.MIN_FONT_SIZE]


@pytest.mark.parametrize("name", NAMES)
def test_math_scripts_print_at_5_6_points_or_more(figures, name):
    sizes = style.glyph_sizes(figures[name])
    assert sizes
    assert not [(text, size) for text, size in sizes if size < style.MIN_SCRIPT_SIZE - 1e-9]


# Words the paper does not print: British spellings and the old names of its quantities.
OLD_WORDS = re.compile(
    r"centre|colour|metre|modelled|labelled|grey|favour|end zone|xT forecast|pre-?pass"
    r"|passing skill",
    re.IGNORECASE,
)


@pytest.mark.parametrize("name", NAMES)
def test_no_british_spelling_or_old_name_is_drawn(figures, name):
    texts = [text for text, _ in style.text_sizes(figures[name])]
    assert not [text for text in texts if OLD_WORDS.search(text)]


@pytest.mark.parametrize("name", ["fig_app_team_gain", "fig_app_team_levels"])
def test_team_figures_name_the_recent_matches(figures, name):
    texts = [text for text, _ in style.text_sizes(figures[name])]
    assert f"Team matches ${style.NAD}$ (not to scale)" in texts
    assert any(f"${style.NAD} = 0$" in text for text in texts)
    assert not [text for text in texts if re.search(r"\$n\b", text)]


def test_endpoint_figure_names_the_zone_where_the_pass_ends(figures):
    label = figures["fig_app_endpoint_by_zone"].axes[0].get_ylabel()
    assert label == "xT of the zone where\nthe pass ends (%)"


@pytest.mark.parametrize("name", NAMES)
def test_nothing_drawn_outside_the_figure(figures, name):
    figure = figures[name]
    figure.canvas.draw()
    box = figure.get_tightbbox(figure.canvas.get_renderer())
    width, height = figure.get_size_inches()
    tolerance = 1.0 / 72
    assert box.x0 >= -tolerance and box.y0 >= -tolerance
    assert box.x1 <= width + tolerance and box.y1 <= height + tolerance


@pytest.mark.parametrize("name", NAMES)
def test_panel_letters_are_nine_point_bold(figures, name):
    letters = [t for t in figures[name].findobj(Text) if re.fullmatch(r"\([a-h]\)", t.get_text())]
    assert sorted(t.get_text() for t in letters) == [f"({c})" for c in LETTERS[name]]
    assert all(t.get_fontsize() == 9 and t.get_fontweight() == "bold" for t in letters)


@pytest.mark.parametrize("name", ["fig_app_xt", "fig_app_completion_surface"])
def test_rebuild_gives_the_same_bytes(name, tmp_path):
    build = dict((a.name, a.build) for a in app.APPENDIX_FIGURES)[name]
    with matplotlib.rc_context():
        first = style.save_figure(build(CONTEXT), tmp_path / "first.pdf")
        second = style.save_figure(build(CONTEXT), tmp_path / "second.pdf")
    assert first.read_bytes() == second.read_bytes()


# ----- data figure (synthetic rows) ----------------------------------------------------


def test_data_figure_draws_the_counts_of_the_rows(plotted):
    table = plotted["fig_app_data"]
    n = len(SYNTHETIC)
    # Start cells of 2.5 m x 2 m; a point on the far border belongs to the last cell.
    i_x = np.minimum(np.floor(SYNTHETIC["s_x"] / 2.5), 41).astype(int)
    i_y = np.minimum(np.floor(SYNTHETIC["s_y"] / 2.0), 33).astype(int)
    expected = np.zeros((42, 34))
    np.add.at(expected, (i_x, i_y), 100.0 / n)
    mesh = _series(table, "a", "share of passes per cell (%)", by="index")
    assert len(mesh) == 42 * 34
    cells = (np.floor(mesh["x"] / 2.5).astype(int), np.floor(mesh["y"] / 2.0).astype(int))
    _close(mesh["value"], expected[cells])

    width = 2 * np.pi / 72
    sector = np.minimum(np.floor((SYNTHETIC["theta"] + np.pi) / width), 71).astype(int)
    share = np.bincount(sector, minlength=72) * 100.0 / n
    rose = _series(table, "b", "square root of the share per sector (%)")
    assert len(rose) == 72
    _close(rose["x"], -np.pi + width * np.arange(72))
    np.testing.assert_allclose(rose["height"] ** 2, share, atol=1e-12)

    step = np.log(110.0) / 60
    bins = np.minimum(np.floor(SYNTHETIC["ell"] / step), 59).astype(int)
    share = np.bincount(bins, minlength=60) * 100.0 / n
    length = _series(table, "c", "share of passes per bin (%)")
    assert len(length) == 60
    np.testing.assert_allclose(length["x"], np.exp(step * np.arange(60)), rtol=1e-12)
    np.testing.assert_allclose(length["height"], share, atol=1e-12)
    # Counts only: no artist of the figure carries a single pass.
    assert set(table["kind"]) == {"mesh", "rectangle"}


def test_data_figure_reads_only_its_columns_and_stops_on_a_lost_pass():
    asked = []

    @dataclass(frozen=True)
    class Recording(RowsContext):
        def training_passes(self, columns=None):
            asked.append(list(columns))
            return super().training_passes(columns)

    figure = app.fig_app_data(Recording(root=ROOT, with_data=True, rows=SYNTHETIC))
    plt.close(figure)
    assert asked == [["s_x", "s_y", "theta", "ell"]]
    outside = SYNTHETIC.copy()
    outside.loc[2, "s_x"] = 106.0
    with pytest.raises(ValueError, match="outside the start bins"):
        app.fig_app_data(RowsContext(root=ROOT, with_data=True, rows=outside))


# ----- simulation ----------------------------------------------------------------------


def test_simulation_figure_draws_the_source_cells(plotted):
    table = plotted["fig_app_simulation"]
    paired = _csv("results/tables/sim_paired.csv")
    summary = _csv("results/tables/sim_summary.csv")
    for panel, metric in (("a", "J"), ("b", "F_B")):
        for generator in ["G-IND", "G-CYL", "G-BND"]:
            source = paired[
                (paired["generator"] == generator)
                & (paired["model"] == "CYL-8")
                & (paired["reference"] == "IND-8")
                & (paired["metric"] == metric)
            ].sort_values("seed")
            assert len(source) == 5
            drawn = _series(table, panel, f"{generator}, {metric}")
            _close(drawn["y"], source["mean_difference"])
            _close(drawn["lower"], source["lower"])
            _close(drawn["upper"], source["upper"])
            # Second path: the seed mean is the row of the simulation summary.
            mean = summary[
                (summary["generator"] == generator)
                & (summary["model"] == "CYL-8")
                & (summary["reference"] == "IND-8")
                & (summary["metric"] == metric)
            ]["mean_difference"]
            assert drawn["y"].mean() == pytest.approx(float(mean.iloc[0]), abs=1e-12)


# ----- score parts ---------------------------------------------------------------------


def test_parts_figure_draws_the_source_cells(plotted):
    table = plotted["fig_app_parts"]
    for split in SPLITS:
        budgets = _csv(f"results/tables/main/{split}/table1_budgets.csv")
        cyl = budgets[budgets["family"] == "CYL"].set_index("budget").loc[BUDGETS]
        for panel, part in zip("abcde", ["A_B", "D_B", "L_B", "J_B", "F_B"], strict=True):
            drawn = _series(table, panel, f"CYL minus IND, {part}, {split}")
            column = f"{part}_minus_IND"
            _close(drawn["y"], cyl[column])
            _close(drawn["lower"], cyl[f"{column}_lower"])
            _close(drawn["upper"], cyl[f"{column}_upper"])
            assert np.allclose(drawn["x"] - np.arange(4), {"test": -0.1, "val": 0.1}[split])


# ----- xT surface and endpoint value ---------------------------------------------------


def test_xt_figure_draws_every_zone_in_percent(plotted):
    table = plotted["fig_app_xt"]
    surface = _csv("results/xt/xt_surface.csv").set_index("zone")["xT"]
    mesh = _series(table, "xT", "xT (%)", by="index")
    assert len(mesh) == 192
    zones = zone_index(mesh[["x", "y"]].to_numpy())
    _close(mesh["value"], 100.0 * surface.loc[zones])
    labels = _series(table, "xT", "xT (%), label", by="index")
    zones = zone_index(labels[["x", "y"]].to_numpy())
    assert sorted(zones) == list(range(192))
    assert labels["text"].tolist() == [f"{100.0 * surface.loc[z]:.1f}" for z in zones]
    # Second path: the values of the JSON file of the surface.
    values = json.loads((ROOT / "results/xt/xt_surface.json").read_text())["values"]
    np.testing.assert_allclose(np.ravel(values), surface.sort_index().to_numpy(), atol=1e-15)
    assert max(labels["text"], key=float) == "29.5"


def test_xt_pitch_lines_do_not_run_through_the_zone_numbers(figures):
    figure = figures["fig_app_xt"]
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    axis = next(a for a in figure.axes if a.get_label() == "xT")
    (mesh,) = [c for c in axis.collections if isinstance(c, QuadMesh)]
    cells = mesh.to_rgba(np.ma.getdata(mesh.get_array())).reshape(12, 16, 4)
    lines = _pitch_lines(axis)
    assert len(lines) == 5  # touchlines and goal lines, halfway line, two boxes, circle
    labels = [t for t in axis.texts if t.get_gid() == "xT (%), label"]
    assert len(labels) == 192
    crossed = 0
    for label in labels:
        box = label.get_window_extent(renderer)
        meets = [line for line in lines if _in_box(_drawn_points(line), box).any()]
        if not meets:
            continue
        crossed += 1
        # Where a line meets a number, an opaque box in the colour of the cell, drawn
        # above the line, covers the number: the line has a gap there.
        cover = label.get_bbox_patch()
        assert cover is not None, label.get_text()
        assert cover.get_facecolor()[3] == 1.0 and cover.get_edgecolor()[3] == 0.0
        assert all(label.get_zorder() > line.get_zorder() for line in meets)
        covered = cover.get_window_extent(renderer)
        assert covered.x0 <= box.x0 and covered.x1 >= box.x1
        assert covered.y0 <= box.y0 and covered.y1 >= box.y1
        # zone = 12 i_x + i_y; the mesh holds the cells row by row (i_y, then i_x).
        i_x, i_y = divmod(int(zone_index(np.array([label.get_position()]))[0]), 12)
        assert np.allclose(cover.get_facecolor(), cells[i_y, i_x])
    # The boxes and the halfway line meet some numbers; the test would see a line through one.
    assert crossed > 0


def test_endpoint_figure_draws_one_point_per_start_zone(figures, plotted):
    table = plotted["fig_app_endpoint_by_zone"]
    source = _csv("results/figures/destination/test/xt_by_start_zone.csv")
    for panel, name in zip("abc", ["transition", "IND-24", "CYL-16"], strict=True):
        rows = source[source["forecaster"] == name].sort_values("start_zone")
        assert len(rows) == 192 and rows["n"].sum() == 45800
        drawn = _series(table, panel, name, by="index")
        _close(drawn["x"], 100.0 * rows["mean_forecast"])
        _close(drawn["y"], 100.0 * rows["mean_realized"])
        axis = next(a for a in figures["fig_app_endpoint_by_zone"].axes if a.get_label() == panel)
        points = next(c for c in axis.collections if c.get_gid() == name)
        _close(points.get_sizes(), app.AREA_PER_PASS * rows["n"].to_numpy())
        assert axis.get_xscale() == "log" and axis.get_yscale() == "log"


# ----- completion ----------------------------------------------------------------------


def test_completion_surface_draws_the_grid_and_blanks_the_masked_starts(plotted):
    table = plotted["fig_app_completion_surface"]
    source = _csv("results/figures/xpass/completion_surface.csv")
    source = source.set_index([source["s_x"].round(6), source["s_y"].round(6)])
    for panel, column in (("a", "IND-24"), ("b", "CYL-16"), ("c", "difference")):
        mesh = _series(table, panel, column, by="index")
        assert len(mesh) == len(source) == 7140
        cells = source.loc[list(zip(mesh["x"].round(6), mesh["y"].round(6), strict=True))]
        masked = cells["masked"].astype(bool).to_numpy()
        assert masked.sum() == 1020
        assert mesh["value"][masked].isna().all()
        _close(mesh["value"][~masked], cells[column][~masked])
    shown = source[~source["masked"].astype(bool)]["difference"]
    assert round(shown.min(), 2) == -0.17 and round(shown.max(), 2) == 0.22


def test_completion_size_figure_draws_the_source_cells(plotted):
    table = plotted["fig_app_completion_size"]
    figure_rows = _csv("results/figures/xpass/test/logloss_by_size.csv")
    for panel, key in zip("abc", ["start", "prepass", "full"], strict=True):
        metrics = _csv(f"results/tables/xpass/test/metrics_{key}.csv")
        for family in ["IND", "CYL", "GMM4", "HIERF"]:
            rows = metrics[metrics["family"] == family].sort_values("size")
            drawn = _series(table, panel, f"{family}, {key}")
            _close(drawn["x"], rows["size"])
            _close(drawn["y"], rows["log_loss"])
        assert "HIERI, " + key not in set(table["series"])
        for name in ["boosting", "logistic"]:
            row = metrics[metrics["forecaster"] == name].iloc[0]
            drawn = _series(table, panel, f"{name}, {key}")
            _close(drawn[["x", "y"]].to_numpy().ravel(), [row["size"], row["log_loss"]])
        prior = metrics[metrics["kind"] == "floor"]["log_loss"].iloc[0]
        _close(_series(table, panel, f"constant, {key}")["y"], [prior, prior])
        # Second path: the numbers of the earlier figure of the same analysis.
        both = metrics.merge(
            figure_rows[figure_rows["input"] == key], on="forecaster", suffixes=("", "_figure")
        )
        assert len(both) == len(metrics)
        _close(both["size"], both["size_figure"])
        _close(both["log_loss"], both["log_loss_figure"])
    # No GMM4 classifier at B4.
    assert len(_series(table, "a", "GMM4, start")) == 3


def test_completion_size_ticks_are_plain_numbers_at_eight_points(figures):
    figure = figures["fig_app_completion_size"]
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    # Ticks at the powers of ten; the labels are plain numbers with thousands separators,
    # so no exponent prints at a script size. In (a) the odd powers keep their tick but
    # carry no label: "10,000" and "100,000" at 8 pt do not fit one decade apart.
    ticks = {"a": [1.0, 10.0, 100.0, 1.0e3, 1.0e4, 1.0e5], "b": [1.0, 100.0, 1.0e4]}
    ticks["c"] = ticks["b"]
    words = {1.0: "1", 100.0: "100", 1.0e4: "10,000"}
    axes = [a for a in figure.axes if a.get_label() in ticks]
    assert sorted(a.get_label() for a in axes) == ["a", "b", "c"]
    for axis in axes:
        assert axis.get_xscale() == "log"
        assert np.allclose(axis.get_xticks(), ticks[axis.get_label()])
        assert len(axis.get_xticks(minor=True)) == 0
        drawn = [
            (tick.get_loc(), tick.label1)
            for tick in axis.xaxis.get_major_ticks()
            if tick.label1.get_visible()
        ]
        assert {loc: label.get_text() for loc, label in drawn if label.get_text()} == words
        labels = [label for _, label in drawn if label.get_text()]
        assert all(label.get_fontsize() == 8.0 for label in labels)
        assert not [label for label in labels if "$" in label.get_text()]
        boxes = [label.get_window_extent(renderer) for label in labels]
        for first, second in zip(boxes[:-1], boxes[1:], strict=True):
            assert first.x1 < second.x0


def test_completion_reliability_figure_draws_the_bins(plotted):
    table = plotted["fig_app_completion_reliability"]
    source = _csv("results/figures/xpass/test/reliability.csv")
    for panel, key in (("a", "full"), ("b", "prepass")):
        for name in ["IND-24", "CYL-16", "boosting"]:
            rows = source[(source["input"] == key) & (source["forecaster"] == name)]
            rows = rows.sort_values("bin")
            assert len(rows) == 15
            drawn = _series(table, panel, f"{name}, {key}", by="index")
            _close(drawn["x"], rows["mean_probability"])
            _close(drawn["y"], rows["mean_outcome"])


# ----- team scouting -------------------------------------------------------------------


def test_team_report_draws_the_five_components(figures, plotted):
    table = plotted["fig_app_team_report"]
    source = _csv("results/figures/scouting/team_report_CYL-16.csv").sort_values("rank")
    assert len(source) == 5
    for row in source.itertuples(index=False):
        shape = _series(table, "team report", f"rank {row.rank}").iloc[0]
        _close(
            [shape.x, shape.y, shape.width, shape.height, shape.angle],
            [
                row.start_x,
                row.start_y,
                2 * row.semi_major_m,
                2 * row.semi_minor_m,
                row.ellipse_angle_deg,
            ],
        )
        arrow = _series(table, "team report", f"rank {row.rank}, arrow").iloc[0]
        _close(
            [arrow.x, arrow.y, arrow.x_end, arrow.y_end],
            [row.start_x, row.start_y, row.end_x, row.end_y],
        )
        label = _series(table, "team report", f"rank {row.rank}, label").iloc[0]
        sign = "+" if row.difference > 0 else MINUS
        assert label.text == f"{row.rank}: {sign}{abs(100 * row.difference):.1f}"
    # Grey print: the sign is also in the edge (solid above 0, dashed below).
    axis = figures["fig_app_team_report"].axes[0]
    for patch in axis.patches:
        if isinstance(patch, Ellipse) and patch.get_gid():
            rank = int(patch.get_gid().split()[-1])
            above = float(source[source["rank"] == rank]["difference"].iloc[0]) > 0
            assert (patch.get_linestyle() == "-") == above
    texts = " ".join(t.get_text() for t in figures["fig_app_team_report"].findobj(Text))
    assert source["team"].iloc[0] not in texts


def test_team_report_labels_sit_off_the_ellipses_arrows_and_pitch_lines(figures):
    figure = figures["fig_app_team_report"]
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    axis = next(a for a in figure.axes if a.get_label() == "team report")
    labels = [t for t in axis.texts if (t.get_gid() or "").endswith(", label")]
    ellipses = [p for p in axis.patches if isinstance(p, Ellipse) and p.get_gid()]
    arrows = [t.arrow_patch for t in axis.texts if isinstance(t, Annotation) and t.arrow_patch]
    assert len(labels) == len(ellipses) == len(arrows) == 5
    (x0, y0), (x1, y1) = axis.transData.transform([(0.0, 0.0), (PITCH_LENGTH, PITCH_WIDTH)])
    clear = 1.0 * figure.dpi / 72  # 1 pt of white round each label
    for label in labels:
        box = label.get_window_extent(renderer).padded(clear)
        for artist in [*ellipses, *arrows, *_pitch_lines(axis)]:
            assert not _in_box(_drawn_points(artist), box).any(), (label.get_text(), artist)
        # Outside every ellipse (no label inside a fill) and on the pitch.
        corners = np.array([[box.x0, box.y0], [box.x0, box.y1], [box.x1, box.y0], [box.x1, box.y1]])
        for ellipse in ellipses:
            outline = ellipse.get_transform().transform_path(ellipse.get_path())
            assert not outline.contains_points(corners).any(), label.get_text()
        assert x0 < box.x0 and box.x1 < x1 and y0 < box.y0 and box.y1 < y1


def test_team_gain_figure_draws_the_source_cells(plotted):
    table = plotted["fig_app_team_gain"]
    paired = _csv("results/tables/scouting/test/paired.csv")
    paired = paired[paired["comparison"] == "forecaster at n minus itself at n = 0"]
    earlier = _csv("results/figures/scouting/test/gain_by_n.csv")
    drawn_series = 0
    for panel, budget in (("a", "B3"), ("b", "B4")):
        names = [*paired[paired["budget"] == budget]["model"].unique(), "team-matrix"]
        assert len(names) == 5
        for name in names:
            rows = paired[paired["model"] == name].sort_values("n")
            if name != "team-matrix":
                rows = rows[rows["budget"] == budget]
            assert rows["n"].tolist() == [1, 2, 5, 10, 20]
            drawn = _series(table, panel, f"{name}, {budget}")
            _close(drawn["y"], rows["mean_difference"])
            _close(drawn["lower"], rows["lower"])
            _close(drawn["upper"], rows["upper"])
            # Second path: the numbers of the earlier figure of the same analysis.
            old = earlier[(earlier["panel"] == budget) & (earlier["forecaster"] == name)]
            _close(old.sort_values("n")["gain"], rows["mean_difference"])
            drawn_series += 1
    assert drawn_series == 10
    mixtures = paired[(paired["n"] == 20) & (paired["model"] != "team-matrix")]
    assert mixtures["mean_difference"].max().round(4) == -0.0032
    assert mixtures["mean_difference"].min().round(4) == -0.0081


def test_team_levels_figure_draws_the_source_cells(plotted):
    table = plotted["fig_app_team_levels"]
    levels = _csv("results/tables/scouting/test/levels.csv")
    levels = levels[levels["grid"] == "primary"]
    earlier = _csv("results/figures/scouting/test/log_loss_by_n.csv")
    team = levels[levels["forecaster"] == "team-matrix"].sort_values("n")
    matrix = levels[levels["forecaster"] == "global-matrix"]
    # The team's own matrix at n = 0 is the zone transition matrix.
    _close(
        team.iloc[0][["log_loss", "lower", "upper"]], matrix.iloc[0][["log_loss", "lower", "upper"]]
    )
    for panel, budget in (("a", "B3"), ("b", "B4")):
        names = [*levels[levels["budget"] == budget]["forecaster"].unique(), "team-matrix"]
        for name in names:
            rows = levels[levels["forecaster"] == name].sort_values("n")
            assert rows["n"].tolist() == [0, 1, 2, 5, 10, 20]
            drawn = _series(table, panel, f"{name}, {budget}")
            _close(drawn["y"], rows["log_loss"])
            _close(drawn["lower"], rows["lower"])
            _close(drawn["upper"], rows["upper"])
            old = earlier[(earlier["panel"] == budget) & (earlier["forecaster"] == name)]
            _close(old.sort_values("n")["log_loss"], rows["log_loss"])
