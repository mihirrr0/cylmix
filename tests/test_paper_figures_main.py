"""The six main figures of the paper: drawn numbers against the source cells, sizes, text.

The expected numbers are read here from the committed files with plain pandas filters,
not with the functions of ``cylmix.paper.figures_main``; the drawn numbers are read back
from the matplotlib artists.
"""

import importlib.util
import re
import shutil
from pathlib import Path

import matplotlib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
from matplotlib.collections import Collection, QuadMesh
from matplotlib.colors import same_color
from matplotlib.lines import Line2D
from matplotlib.patches import Patch
from matplotlib.text import Annotation, Text
from matplotlib.transforms import Bbox
from scipy import integrate, stats

from cylmix.decision.scouting_report import ellipse_axes, start_moments
from cylmix.models import model_from_json
from cylmix.paper import Asset, Context, DataNotAllowed, build_assets, registered_assets, style
from cylmix.paper import figures_main as main
from cylmix.params import n_component_params
from cylmix.pitch import PITCH_LENGTH, PITCH_WIDTH, zone_index

ROOT = Path(__file__).resolve().parents[1]
CONTEXT = Context(root=ROOT)
NAMES = ["fig_anatomy", "fig_forecast", "fig_parts", "fig_calibration", "fig_glance", "fig_maps"]
LOCATIONS = ["own_half_centre", "left_flank", "box_edge"]
BUDGETS = ["B1", "B2", "B3", "B4"]
SPLITS = ["test", "val"]


def _csv(path: str) -> pd.DataFrame:
    return pd.read_csv(ROOT / path)


@pytest.fixture(scope="module")
def figures():
    with matplotlib.rc_context():
        built = {asset.name: asset.build(CONTEXT) for asset in main.MAIN_FIGURES}
        for figure in built.values():
            figure.canvas.draw()
        yield built
        for figure in built.values():
            plt.close(figure)


@pytest.fixture(scope="module")
def plotted(figures):
    return {name: style.plotted_numbers(figure) for name, figure in figures.items()}


def _series(table: pd.DataFrame, panel: str, series: str) -> pd.DataFrame:
    rows = table[(table["panel"] == panel) & (table["series"] == series)]
    assert not rows.empty, f"no series {series!r} in panel {panel!r}"
    return rows.sort_values("x").reset_index(drop=True)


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


def _inside(points: np.ndarray, box: Bbox) -> bool:
    """True if any of ``points`` lies in ``box`` (display coordinates)."""
    x, y = points[:, 0], points[:, 1]
    return bool(np.any((x >= box.x0) & (x <= box.x1) & (y >= box.y0) & (y <= box.y1)))


# ----- registry, style and writers -----------------------------------------------------


def test_registry_holds_the_six_main_figures():
    assert [asset.name for asset in main.MAIN_FIGURES] == NAMES
    names = [asset.name for asset in registered_assets()]
    assert names[: len(NAMES)] == NAMES
    assert len(names) == len(set(names))
    assert not any(asset.needs_data for asset in main.MAIN_FIGURES)


def test_reference_styles_are_grey_and_distinct():
    styles = style.REFERENCE_STYLE
    assert set(styles) == {"transition", "team", "boosting", "logistic", "constant", "heatmap"}
    assert {s.colour for s in styles.values()} <= {style.MID_GREY, style.LIGHT_GREY}
    assert style.INK not in {s.colour for s in styles.values()}
    keys = {(s.colour, s.marker, str(s.linestyle)) for s in styles.values()}
    assert len(keys) == len(styles)
    family_markers = {marker for _, marker in style.FAMILY_STYLE.values()}
    assert not family_markers & {s.marker for s in styles.values()}
    labels = [
        h.get_label()
        for h in style.legend_handles(["HIERI", "IND", "GMM4"], ["heatmap", "transition"])
    ]
    assert labels == ["IND", "GMM4", "HIERI", "zone transition matrix", "start-zone heat map"]


def test_plotted_numbers_reads_every_kind_of_artist():
    with matplotlib.rc_context():
        figure = style.new_figure(style.HALF_WIDTH, 2.0)
        axis = figure.add_subplot()
        axis.set_label("a")
        style.errorbar(axis, [0, 1], [0.5, 0.2], [0.4, 0.1], [0.7, 0.3], "k", "o", True, "e")
        axis.plot([1, 2], [3, 4], gid="line")
        axis.plot([5], [6])  # no gid: not a plotted number
        axis.pcolormesh([0, 1, 2], [0, 1], np.array([[0.25, 0.75]]), gid="mesh")
        axis.add_patch(matplotlib.patches.Ellipse((1, 2), 4, 2, angle=30, gid="ellipse"))
        axis.annotate("", xy=(3, 4), xytext=(1, 1), arrowprops={"arrowstyle": "->"}, gid="arrow")
        axis.text(0.5, 0.5, "note", gid="text")
        table = style.plotted_numbers(figure)
        plt.close(figure)
    bars = _series(table, "a", "e")
    assert bars[["x", "y", "lower", "upper"]].to_numpy().tolist() == [
        [0.0, 0.5, 0.4, 0.7],
        [1.0, 0.2, 0.1, 0.3],
    ]
    assert _series(table, "a", "line")[["x", "y"]].to_numpy().tolist() == [[1, 3], [2, 4]]
    mesh = _series(table, "a", "mesh")
    assert mesh[["x", "y", "value"]].to_numpy().tolist() == [[0.5, 0.5, 0.25], [1.5, 0.5, 0.75]]
    ellipse = _series(table, "a", "ellipse").iloc[0]
    assert (ellipse.x, ellipse.y, ellipse.width, ellipse.height, ellipse.angle) == (1, 2, 4, 2, 30)
    arrow = _series(table, "a", "arrow").iloc[0]
    assert (arrow.x, arrow.y, arrow.x_end, arrow.y_end) == (1, 1, 3, 4)
    assert _series(table, "a", "text").iloc[0].text == "note"
    assert set(table["series"]) == {"e", "line", "mesh", "ellipse", "arrow", "text"}


def test_training_rows_need_the_data_flag(monkeypatch, tmp_path):
    with pytest.raises(DataNotAllowed):
        CONTEXT.training_passes(["s_x"])
    calls = []

    def data_figure(context):
        calls.append(context)
        raise AssertionError("built without --with-data")

    monkeypatch.setattr(
        "cylmix.paper.registered_assets", lambda: [Asset("fig_data", data_figure, True)]
    )
    states = build_assets(CONTEXT, tmp_path / "out", tmp_path / "plotted")
    assert list(states) == ["fig_data"] and states["fig_data"].startswith("skipped")
    assert not calls and not (tmp_path / "out").exists()


def test_script_writes_the_figure_and_its_numbers(tmp_path):
    spec = importlib.util.spec_from_file_location(
        "paper_assets", ROOT / "scripts" / "09_paper_assets.py"
    )
    script = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(script)
    with matplotlib.rc_context():
        code = script.main(
            [
                "--out-dir",
                str(tmp_path / "paper"),
                "--plotted-dir",
                str(tmp_path / "plotted"),
                "--only",
                "fig_forecast",
            ]
        )
    assert code == 0
    pdf = tmp_path / "paper" / "figures" / "fig_forecast.pdf"
    numbers = pd.read_csv(tmp_path / "plotted" / "fig_forecast.csv")
    assert list(numbers.columns) == style.PLOTTED_COLUMNS
    assert set(numbers["panel"]) == {"a", "b", "c"}
    data = pdf.read_bytes()
    assert data.startswith(b"%PDF") and b"CreationDate" not in data and b"Matplotlib" not in data


def test_rebuild_gives_the_same_bytes(tmp_path):
    with matplotlib.rc_context():
        first = style.save_figure(main.fig_forecast(CONTEXT), tmp_path / "first.pdf")
        second = style.save_figure(main.fig_forecast(CONTEXT), tmp_path / "second.pdf")
    assert first.read_bytes() == second.read_bytes()


# ----- every figure: size, text, fonts -------------------------------------------------


@pytest.mark.parametrize("name", NAMES)
def test_size_is_the_printed_size(figures, name, tmp_path):
    figure = figures[name]
    assert tuple(figure.get_size_inches()) == pytest.approx((6.5, main.HEIGHTS[name]))
    pdf = tmp_path / f"{name}.pdf"
    with matplotlib.rc_context(style.RC):
        figure.savefig(pdf, format="pdf", metadata=style.PDF_METADATA)
    box = re.search(rb"/MediaBox \[ 0 0 ([\d.]+) ([\d.]+) \]", pdf.read_bytes())
    assert float(box.group(1)) == pytest.approx(72 * 6.5)
    assert float(box.group(2)) == pytest.approx(72 * main.HEIGHTS[name])
    # Fonts are embedded as TrueType (pdf.fonttype 42), never as Type 3.
    assert b"/Type3" not in pdf.read_bytes()
    assert b"/FontFile2" in pdf.read_bytes()


@pytest.mark.parametrize("name", NAMES)
def test_no_text_below_seven_points(figures, name):
    sizes = style.text_sizes(figures[name])
    assert sizes
    small = [(text, size) for text, size in sizes if size < style.MIN_FONT_SIZE]
    assert not small


def test_glyph_sizes_reads_the_printed_size_of_a_math_script():
    figure = plt.figure(figsize=(2.0, 1.0))
    try:
        axis = figure.add_axes([0.0, 0.0, 1.0, 1.0])
        axis.set_axis_off()
        figure.text(0.1, 0.8, f"${style.NAD}$ = 0", fontsize=style.NOTE_SIZE)
        style.note(axis, 0.1, 0.5, f"${style.NAD}$ = 20")
        style.note(axis, 0.1, 0.2, "post hoc")
        sizes = dict(style.glyph_sizes(figure))
    finally:
        plt.close(figure)
    # A script of a 7 pt text prints at 4.9 pt; a note with a script is set at 8 pt.
    assert sizes[f"${style.NAD}$ = 0"] == pytest.approx(0.7 * 7.0)
    assert sizes[f"${style.NAD}$ = 20"] == pytest.approx(style.MIN_SCRIPT_SIZE)
    assert sizes["post hoc"] == style.NOTE_SIZE


@pytest.mark.parametrize("name", NAMES)
def test_math_scripts_print_at_5_6_points_or_more(figures, name):
    sizes = style.glyph_sizes(figures[name])
    assert sizes
    small = [(text, size) for text, size in sizes if size < style.MIN_SCRIPT_SIZE - 1e-9]
    assert not small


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


def test_glance_names_the_recent_matches_and_the_predicted_endpoint_value(figures):
    texts = [text for text, _ in style.text_sizes(figures["fig_glance"])]
    for n in (0, 20):
        assert any(f"${style.NAD}$ = {n}" in text for text in texts)
    assert not [text for text in texts if "$n$" in text]
    assert "Predicted endpoint value\n($\\Delta$MSE, % of IND)" in texts


def test_glance_names_the_input_and_n_ad_right_of_the_panel_letter(figures):
    figure = figures["fig_glance"]
    renderer = figure.canvas.get_renderer()
    axes = {axis.get_label(): axis for axis in figure.axes}
    extras = {"e": "start only", "f": f"${style.NAD}$ = 0", "g": f"${style.NAD}$ = 20"}
    for letter, axis in axes.items():
        assert axis.get_title(loc="right") == extras.get(letter, "")
    for letter, extra in extras.items():
        texts = {t.get_text(): t for t in axes[letter].findobj(Text)}
        left, right = texts[f"({letter})"], texts[extra]
        assert right.get_fontsize() == style.FONT_SIZE
        assert left.get_window_extent(renderer).x1 < right.get_window_extent(renderer).x0
    # The note of a panel stays clear of its points and bars.
    for axis in axes.values():
        notes = [t for t in axis.texts if t.get_gid() == "note"]
        marks = [a for c in axis.containers for a in c.get_children() if a is not None]
        for note in notes:
            # Padded by the radius of a marker, which is drawn round its centre.
            box = note.get_window_extent(renderer).padded(0.5 * style.MARKER_SIZE * figure.dpi / 72)
            for mark in marks:
                assert not _inside(_drawn_points(mark), box)


def test_anatomy_writes_the_exponential_as_exp(figures):
    # The paper writes e for the end point of a pass, so the length is r = exp(ell).
    texts = [text for text, size in style.text_sizes(figures["fig_anatomy"])]
    assert "length $r = \\exp(\\ell)$" in texts
    assert not [text for text in texts if re.search(r"e\^", text)]


def test_anatomy_pitch_lines_do_not_run_through_the_labels(figures):
    figure = figures["fig_anatomy"]
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    pixels = figure.dpi / 72
    axis = next(a for a in figure.axes if a.get_label() == "a")

    def colour(artist: object) -> object:
        return artist.get_edgecolor() if isinstance(artist, Patch) else artist.get_color()

    artists = [*axis.patches, *axis.lines]
    lines = [a for a in artists if same_color(colour(a), style.PITCH_LINE)]
    assert len(lines) == 5  # touchlines and goal lines, halfway line, two boxes, circle
    # The marks of the pass: the dashed reference, the angle, the start marker, the arrows.
    # An arrow is drawn at the zorder of its annotation.
    marks = [(a, a.get_zorder()) for a in artists if a not in lines]
    marks += [
        (t.arrow_patch, t.get_zorder())
        for t in axis.texts
        if isinstance(t, Annotation) and t.arrow_patch is not None
    ]
    labels = [t for t in axis.texts if t.get_text()]
    assert len(labels) == 5
    crossed = 0
    covers = []
    for label in labels:
        # The text alone: the extent of an annotation also holds its arrow.
        text = Text.get_window_extent(label, renderer)
        meets = [line for line in lines if _inside(_drawn_points(line), text)]
        cover = label.get_bbox_patch()
        if not meets and cover is None:
            continue
        crossed += bool(meets)
        # Where a line meets a label, an opaque white box drawn above the line covers the
        # label: the line has a gap there.
        assert cover is not None, label.get_text()
        assert same_color(cover.get_facecolor(), "white") and cover.get_facecolor()[3] == 1.0
        assert cover.get_edgecolor()[3] == 0.0 or cover.get_linewidth() == 0.0
        assert all(label.get_zorder() > line.get_zorder() for line in lines)
        covered = cover.get_window_extent(renderer)
        assert covered.x0 <= text.x0 and covered.x1 >= text.x1
        assert covered.y0 <= text.y0 and covered.y1 >= text.y1
        covers.append(covered)
        # The box does not shave a line its text does not meet.
        for line in lines:
            if line not in meets:
                reach = covered.padded(0.5 * line.get_linewidth() * pixels)
                assert not _inside(_drawn_points(line), reach), label.get_text()
        # The box hides no mark drawn below it (a marker counts with its radius and edge).
        for mark, zorder in marks:
            if zorder >= label.get_zorder():
                continue
            if isinstance(mark, Line2D) and mark.get_linestyle() == "None":
                width = mark.get_markersize() + mark.get_markeredgewidth()
            else:
                width = mark.get_linewidth()
            assert not _inside(_drawn_points(mark), covered.padded(0.5 * width * pixels))
    # The halfway line meets "start" and the length, the penalty-area line the end point.
    assert crossed == 3
    for i, first in enumerate(covers):
        for second in covers[i + 1 :]:
            overlap = Bbox.intersection(first, second)
            assert overlap is None or overlap.width * overlap.height == 0


def test_map_start_labels_are_printed_in_american_spelling(figures):
    labels = [axis.get_ylabel() for axis in figures["fig_maps"].axes]
    assert "Own half, center\n(30, 34) m" in labels
    assert style.american("Centre of the box, centre") == "Center of the box, center"


@pytest.mark.parametrize("name", NAMES)
def test_nothing_drawn_outside_the_figure(figures, name):
    figure = figures[name]
    figure.canvas.draw()
    # The box of everything drawn (texts included), in inches.
    box = figure.get_tightbbox(figure.canvas.get_renderer())
    width, height = figure.get_size_inches()
    tolerance = 1.0 / 72
    assert box.x0 >= -tolerance and box.y0 >= -tolerance
    assert box.x1 <= width + tolerance and box.y1 <= height + tolerance


def test_panel_letters_are_nine_point_bold(figures):
    for name in NAMES:
        letters = [
            t for t in figures[name].findobj(Text) if re.fullmatch(r"\([a-h]\)", t.get_text())
        ]
        if name == "fig_maps":
            assert not letters
            continue
        assert letters
        assert all(t.get_fontsize() == 9 and t.get_fontweight() == "bold" for t in letters)


# ----- Figure 2 ------------------------------------------------------------------------


def test_forecast_figure_draws_the_source_cells(plotted):
    table = plotted["fig_forecast"]
    curve = _csv("results/figures/main/test/figure1_forecast_vs_parameters.csv")
    budgets = _csv("results/tables/main/test/table1_budgets.csv")
    for family in ["IND", "CYL", "GMM4", "HIERF", "HIERI"]:
        drawn = _series(table, "a", f"{family}, test")
        source = curve[curve["family"] == family].sort_values("q")
        assert drawn["x"].tolist() == source["q"].tolist()
        assert drawn["y"].tolist() == source["mean"].tolist()
        # The budget models of the curve hold the F_B of the budget table.
        levels = budgets[budgets["family"] == family].set_index("q")["F_B"]
        assert drawn.set_index("x").loc[levels.index, "y"].tolist() == levels.tolist()
    assert len(_series(table, "a", "IND, test")) == 8
    for split in SPLITS:
        source = _csv(f"results/tables/main/{split}/table1_budgets.csv")
        for family in ["CYL", "GMM4", "HIERF", "HIERI"]:
            drawn = _series(table, "b", f"{family} minus IND, {split}")
            rows = source[source["family"] == family].sort_values("q_budget")
            assert drawn["y"].tolist() == rows["F_B_minus_IND"].tolist()
            assert np.allclose(drawn["lower"], rows["F_B_minus_IND_lower"], rtol=0, atol=1e-15)
            assert np.allclose(drawn["upper"], rows["F_B_minus_IND_upper"], rtol=0, atol=1e-15)
        drawn = _series(table, "c", f"CYL minus GMM4, {split}")
        paired = _csv(f"results/tables/posthoc/{split}/phase5_cyl_minus_gmm4.csv")
        rows = paired[(paired["passes"] == split) & (paired["metric"] == "F_B")]
        assert drawn["y"].tolist() == rows["mean_difference"].tolist()
        assert np.allclose(drawn["lower"], rows["lower"], rtol=0, atol=1e-15)
        assert np.allclose(drawn["upper"], rows["upper"], rtol=0, atol=1e-15)


def test_forecast_legend_follows_the_paper_order(figures):
    labels = [t.get_text() for t in figures["fig_forecast"].legends[0].get_texts()]
    assert labels[:5] == ["IND", "CYL", "GMM4", "HIERF", "HIERI"]


# ----- Figure 3 ------------------------------------------------------------------------


def test_parts_figure_draws_the_source_cells(plotted):
    table = plotted["fig_parts"]
    for split in SPLITS:
        source = _csv(f"results/tables/main/{split}/table1_budgets.csv")
        cyl = source[source["family"] == "CYL"].sort_values("q_budget")
        for part in ["A_B", "D_B", "L_B", "J_B", "F_B"]:
            drawn = _series(table, "a", f"CYL minus IND, {part}, {split}")
            assert drawn["y"].tolist() == cyl[f"{part}_minus_IND"].tolist()
            assert np.allclose(drawn["lower"], cyl[f"{part}_minus_IND_lower"], atol=1e-15)
            assert np.allclose(drawn["upper"], cyl[f"{part}_minus_IND_upper"], atol=1e-15)
    raw = _csv("results/tables/main/test/tableS1_budgets_raw.csv")
    raw = raw[raw["family"] == "CYL"].sort_values("q_budget")
    conditioned = _csv("results/tables/main/test/table1_budgets.csv")
    conditioned = conditioned[conditioned["family"] == "CYL"].sort_values("q_budget")
    drawn = _series(table, "b", "CYL minus IND, test").sort_values("y")
    expected = pd.DataFrame(
        {"x": raw["F_minus_IND"].to_numpy(), "y": conditioned["F_B_minus_IND"].to_numpy()}
    ).sort_values("y")
    assert drawn["x"].tolist() == expected["x"].tolist()
    assert drawn["y"].tolist() == expected["y"].tolist()
    sim = _csv("results/tables/sim_paired.csv")
    sim = sim[
        (sim["generator"] == "G-BND") & (sim["model"] == "CYL-8") & (sim["reference"] == "IND-8")
    ]
    raw_sim = sim[sim["metric"] == "F"].sort_values("seed")
    fb_sim = sim[sim["metric"] == "F_B"].sort_values("seed")
    drawn = _series(table, "b", "CYL minus IND, simulation").sort_values("x")
    pairs = sorted(zip(raw_sim["mean_difference"], fb_sim["mean_difference"], strict=True))
    assert list(zip(drawn["x"], drawn["y"], strict=True)) == pairs
    # The false raw gain of the simulation: raw F above 0, F_B below 0, in every seed.
    assert (drawn["x_lower"] > 0).all() and (drawn["upper"] < 0).all()


# ----- Figure 4 ------------------------------------------------------------------------


def test_calibration_figure_draws_the_source_cells(plotted):
    table = plotted["fig_calibration"]
    budgets = _csv("results/tables/main/test/table1_budgets.csv")
    for split in SPLITS:
        metrics = _csv(f"results/tables/destination/{split}/metrics_all.csv").set_index("model")
        for family in ["IND", "CYL", "GMM4", "HIERF", "HIERI"]:
            models = budgets[budgets["family"] == family].sort_values("q_budget")["model"]
            drawn = _series(table, "a", f"{family}, {split}")
            assert drawn["y"].tolist() == metrics.loc[models, "top_label_ece"].tolist()
        matrix = _series(table, "a", f"transition, {split}")
        assert matrix["y"].tolist() == [metrics.loc["transition", "top_label_ece"]]
    bins = _csv("results/figures/destination/test/reliability.csv")
    bins = bins[bins["panel"] == "top label, equal-mass bins"]
    for name in ["transition", "IND-24", "CYL-16"]:
        source = bins[bins["forecaster"] == name].sort_values("bin")
        drawn = table[(table["panel"] == "b") & (table["series"] == name)].sort_values("index")
        assert drawn["x"].tolist() == source["mean_probability"].tolist()
        assert drawn["y"].tolist() == source["mean_outcome"].tolist()


# ----- Figure 5 ------------------------------------------------------------------------


def _glance_expected() -> dict[tuple[str, str], pd.DataFrame]:
    """(panel letter, comparison) -> rows with budget, difference, lower, upper, favours."""
    keep = ["budget", "difference", "lower", "upper", "favours"]

    def frame(rows, d="mean_difference", lo="lower", hi="upper"):
        out = pd.DataFrame(
            {
                "budget": rows["budget"],
                "difference": rows[d],
                "lower": rows[lo],
                "upper": rows[hi],
                "favours": rows.get("favours", ""),
            }
        )
        return out[keep].reset_index(drop=True)

    main_table = _csv("results/tables/main/test/table1_budgets.csv")
    posthoc = _csv("results/tables/posthoc/test/phase5_cyl_minus_gmm4.csv")
    zones = _csv("results/tables/destination/test/paired_vs_reference.csv")
    zones_gmm4 = _csv("results/tables/posthoc/test/destination_cyl_minus_gmm4.csv")
    endpoint = _csv("results/tables/destination/test/endpoint_value_power.csv")
    completion = _csv("results/tables/xpass/test/paired_within_budget.csv")
    completion_gmm4 = _csv("results/tables/posthoc/test/xpass_cyl_minus_gmm4.csv")
    team = _csv("results/tables/scouting/test/paired.csv")
    retrieval = _csv("results/tables/scouting/retrieval/test/paired.csv")
    cyl_zones = zones[zones["model"].str.startswith("CYL")]
    start = (completion["input"] == "start") & (completion["metric"] == "log_loss")
    team = team[
        (team["comparison"] == "family minus the reference family at the same n and budget")
        & team["model"].str.startswith("CYL")
    ]
    top1 = retrieval[(retrieval["metric"] == "top1") & retrieval["model"].str.startswith("CYL")]
    return {
        ("a", "IND"): frame(
            main_table[main_table["family"] == "CYL"],
            "F_B_minus_IND",
            "F_B_minus_IND_lower",
            "F_B_minus_IND_upper",
        ),
        ("a", "GMM4"): frame(posthoc[(posthoc["passes"] == "test") & (posthoc["metric"] == "F_B")]),
        ("b", "IND"): frame(cyl_zones[cyl_zones["metric"] == "log_loss"]),
        ("b", "GMM4"): frame(zones_gmm4[zones_gmm4["metric"] == "log_loss"]),
        ("c", "IND"): frame(cyl_zones[cyl_zones["metric"] == "top1"]),
        ("c", "GMM4"): frame(zones_gmm4[zones_gmm4["metric"] == "top1"]),
        ("d", "IND"): frame(
            endpoint[endpoint["reference"].str.startswith("IND")],
            "delta_mse_percent",
            "lower_percent",
            "upper_percent",
        ),
        ("e", "IND"): frame(
            completion[start & completion["model"].str.startswith("CYL")], "difference"
        ),
        ("e", "GMM4"): frame(
            completion_gmm4[
                (completion_gmm4["input"] == "start") & (completion_gmm4["metric"] == "log_loss")
            ],
            "difference",
        ),
        ("f", "IND"): frame(team[team["n"] == 0]),
        ("g", "IND"): frame(team[team["n"] == 20]),
        ("h", "IND"): frame(
            top1[top1["comparison"] == "family minus the reference family of the same budget"],
            "difference",
        ),
        ("h", "GMM4"): frame(
            top1[
                (top1["comparison"] == "pair of two families at the same budget")
                & top1["reference"].str.startswith("GMM4")
            ],
            "difference",
        ),
    }


# Panels where lower is better: they are drawn as minus the difference.
LOWER_IS_BETTER = {"b", "d", "e", "f", "g"}


def test_glance_figure_draws_the_source_cells_turned_to_favour_cyl(plotted):
    table = plotted["fig_glance"]
    expected = _glance_expected()
    for (panel, other), rows in expected.items():
        series = f"CYL minus {other}, turned"
        drawn = _series(table, panel, series)
        sign = -1.0 if panel in LOWER_IS_BETTER else 1.0
        rows = rows.assign(x=[BUDGETS.index(b) for b in rows["budget"]]).sort_values("x")
        assert len(drawn) == len(rows), (panel, other)
        assert np.allclose(drawn["x"].round(), rows["x"])
        assert drawn["y"].tolist() == (sign * rows["difference"]).tolist()
        ends = np.sort(sign * rows[["lower", "upper"]].to_numpy(), axis=1)
        assert np.allclose(drawn[["lower", "upper"]].to_numpy(), ends, rtol=0, atol=1e-15)
        # Up favours CYL: where the source names CYL (the model) the interval is above 0.
        for favours, lower, upper in zip(
            rows["favours"], drawn["lower"], drawn["upper"], strict=True
        ):
            if favours == "model":
                assert lower > 0
            elif favours == "reference":
                assert upper < 0
    bars = table[table["kind"] == "errorbar"][["panel", "series"]].drop_duplicates()
    drawn_series = {(p, s.removeprefix("CYL minus ").split(",")[0]) for p, s in bars.to_numpy()}
    assert drawn_series == set(expected)


def test_glance_figure_names_the_missing_cells(plotted):
    table = plotted["fig_glance"]
    notes = table[table["series"] == "note"].set_index("panel")["text"]
    assert "post hoc" in notes["d"] and "vs GMM4:\nnot computed" in notes["d"]
    assert "post hoc" in notes["e"] and "vs GMM4 at B4:\nnot computed" in notes["e"]
    for panel in ["f", "g"]:
        assert "vs GMM4:\nnot computed" in notes[panel]
        marks = table[
            (table["panel"] == panel) & (table["kind"] == "text") & (table["text"] == "not run")
        ]
        assert sorted(marks["x"].round().astype(int)) == [0, 1]
    for panel in ["a", "b", "c", "h"]:
        assert panel not in notes.index or "not computed" not in notes[panel]


# ----- Figure 6 and the model computations ---------------------------------------------


def test_model_code_reproduces_the_committed_maps_exactly():
    maps = _csv("results/figures/destination/test/manager.csv")
    budget, locations, n_panel = main.map_settings(CONTEXT)
    assert budget == "B3" and [location.name for location in locations] == LOCATIONS
    for name in ["IND-24", "CYL-16"]:
        model = main.load_model(CONTEXT, name)
        for location in locations:
            rows = maps[(maps["forecaster"] == name) & (maps["location"] == location.name)]
            committed = rows.sort_values("zone")["probability"].to_numpy()
            assert np.array_equal(main.zone_forecast(model, location, n_panel), committed)
    main.check_map_reproduction(CONTEXT)


def test_reproduction_check_stops_on_a_changed_number(tmp_path):
    for path in [
        "configs/destination.yaml",
        "configs/numerics.yaml",
        "results/tables/main/test/table1_budgets.csv",
        "results/models/IND-24.json",
        "results/models/CYL-16.json",
    ]:
        (tmp_path / path).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy(ROOT / path, tmp_path / path)
    maps = _csv("results/figures/destination/test/manager.csv")
    row = maps.index[(maps["forecaster"] == "CYL-16") & (maps["location"] == "box_edge")][7]
    maps.loc[row, "probability"] = np.nextafter(maps.loc[row, "probability"], 1.0)
    target = tmp_path / "results/figures/destination/test/manager.csv"
    target.parent.mkdir(parents=True)
    maps.to_csv(target, index=False)
    with pytest.raises(main.ReproductionError, match="CYL-16 at box_edge"):
        main.check_map_reproduction(Context(root=tmp_path))


def test_maps_draw_the_committed_and_the_computed_forecasts(figures, plotted):
    table = plotted["fig_maps"]
    maps = _csv("results/figures/destination/test/manager.csv")
    _, locations, n_panel = main.map_settings(CONTEXT)
    gmm4 = model_from_json((ROOT / "results/models/GMM4-19.json").read_text())
    for location in locations:
        tops = []
        for name in ["transition", "IND-24", "CYL-16", "GMM4-19"]:
            drawn = table[table["series"] == f"{location.name}, {name}"]
            assert len(drawn) == 192
            zones = zone_index(drawn[["x", "y"]].to_numpy())
            drawn = pd.Series(drawn["value"].to_numpy(), index=zones).sort_index()
            if name == "GMM4-19":
                expected = main.zone_forecast(gmm4, location, n_panel)
                assert expected.sum() == pytest.approx(1.0, abs=1e-12)
            else:
                rows = maps[(maps["forecaster"] == name) & (maps["location"] == location.name)]
                expected = rows.sort_values("zone")["probability"].to_numpy()
            assert np.array_equal(drawn.to_numpy(), expected)
            tops.append(expected.max())
        # One colour scale per row, from 0 to the largest probability of the row.
        meshes = [
            a.collections[0]
            for a in figures["fig_maps"].axes
            if a.get_label().startswith(location.name)
        ]
        assert len(meshes) == 4
        assert {m.norm.vmin for m in meshes} == {0.0}
        assert {m.norm.vmax for m in meshes} == {max(tops)}


def test_map_panels_are_at_least_1_4_inches_wide(figures):
    figure = figures["fig_maps"]
    figure.canvas.draw()
    renderer = figure.canvas.get_renderer()
    maps = [a for a in figure.axes if ", " in a.get_label()]
    assert len(maps) == 12
    for axis in maps:
        # The printed map is the pitch and its colour mesh, not the axes round them.
        (x0, y0), (x1, y1) = axis.transData.transform([(0.0, 0.0), (PITCH_LENGTH, PITCH_WIDTH)])
        assert (x1 - x0) / figure.dpi >= 1.4
        (mesh,) = [c for c in axis.collections if isinstance(c, QuadMesh)]
        assert mesh.get_window_extent(renderer).width / figure.dpi >= 1.4
        # The touch and goal lines are not clipped: the margin is wider than half a line.
        box = axis.get_window_extent(renderer)
        pitch = [*axis.patches, *(ln for ln in axis.lines if ln.get_linestyle() != "None")]
        half_line = 0.5 * max(a.get_linewidth() for a in pitch) * figure.dpi / 72
        assert min(x0 - box.x0, box.x1 - x1, y0 - box.y0, box.y1 - y1) > half_line
    # No two maps, titles, row labels or colour bars overlap.
    boxes = [axis.get_tightbbox(renderer) for axis in figure.axes]
    for i, first in enumerate(boxes):
        for second in boxes[i + 1 :]:
            overlap = Bbox.intersection(first, second)
            assert overlap is None or overlap.width * overlap.height == 0
    # No realized pass: the maps hold the colour mesh and the start point only.
    for axis in maps:
        assert not [c for c in axis.collections if c.get_gid() is None]


def _conditional(model, k: int, point: np.ndarray) -> tuple[float, float]:
    """Mean direction of theta given s in component k, and the median length there, by
    numerical integration of vM(theta) N(s; alpha_s + B_s u(theta), S_ss)."""
    alpha, b, cov = model.alpha[k], model.B[k], model.cov[k]

    def density(theta: float) -> float:
        u = np.array([np.cos(theta), np.sin(theta)])
        start = stats.multivariate_normal(alpha[:2] + b[:2] @ u, cov[:2, :2]).pdf(point)
        return np.exp(model.kappa[k] * np.cos(theta - model.mu[k])) * start

    mass = integrate.quad(density, -np.pi, np.pi, limit=200)[0]

    def moment(f):
        return integrate.quad(
            lambda t: density(t) * f(t), -np.pi, np.pi, epsabs=1e-12 * mass, epsrel=0, limit=200
        )[0]

    c, s = moment(np.cos), moment(np.sin)
    theta = np.arctan2(s, c)
    u = np.array([np.cos(theta), np.sin(theta)])
    gain = np.linalg.solve(cov[:2, :2], cov[:2, 2])
    ell = alpha[2] + b[2] @ u + gain @ (point - alpha[:2] - b[:2] @ u)
    return theta, float(np.exp(ell))


def _angle_gap(a: float, b: float) -> float:
    return float(np.angle(np.exp(1j * (a - b))))


def test_anatomy_draws_the_component_geometry(plotted):
    table = plotted["fig_anatomy"]
    for family, name in [("IND", "IND-24"), ("CYL", "CYL-16")]:
        model = model_from_json((ROOT / f"results/models/{name}.json").read_text())
        mean, cov = start_moments(model)
        major, minor, angle = ellipse_axes(cov)
        drawn = table[table["kind"] == "ellipse"]
        drawn = drawn[drawn["series"].str.startswith(f"{family} component ")]
        assert len(drawn) == model.K
        k = drawn["series"].str.split(" ").str[-1].astype(int).to_numpy()
        assert np.allclose(drawn[["x", "y"]].to_numpy(), mean[k], rtol=0, atol=1e-12)
        assert np.allclose(drawn["width"], 2 * major[k])
        assert np.allclose(drawn["height"], 2 * minor[k])
        assert np.allclose(drawn["angle"], angle[k])
        arrows = table[(table["kind"] == "arrow") & table["series"].str.startswith(f"{family} ")]
        assert len(arrows) == 9
        for row in arrows.itertuples(index=False):
            k = int(row.series.split(" ")[1])
            dx, dy = row.x_end - row.x, row.y_end - row.y
            theta, length = _conditional(model, k, np.array([row.x, row.y]))
            assert _angle_gap(np.arctan2(dy, dx), theta) == pytest.approx(0, abs=1e-7)
            assert np.hypot(dx, dy) == pytest.approx(length, rel=1e-7)
            if family == "IND":
                # No link inside an IND component: one direction for its whole ellipse.
                assert _angle_gap(np.arctan2(dy, dx), model.mu[k]) == pytest.approx(0, abs=1e-9)


def test_anatomy_highlights_the_components_that_turn_most():
    cyl = main.component_geometry(main.load_model(CONTEXT, "CYL-16"))
    ind = main.component_geometry(main.load_model(CONTEXT, "IND-24"))
    chosen, partners = main.highlighted_components(cyl, ind)
    turns = cyl[cyl["start"] == "centre"].set_index("component")["turn_deg"].abs()
    assert sorted(chosen) == sorted(turns.nlargest(3).index.tolist())
    assert len(set(partners)) == 3
    assert (ind["turn_deg"].abs() < 1e-9).all()


def test_anatomy_design_map_holds_the_counts(plotted):
    table = plotted["fig_anatomy"]
    texts = table[table["kind"] == "text"].set_index("series")["text"]
    budgets = _csv("results/tables/main/test/table1_budgets.csv")
    for family, gid in [("IND", "IND"), ("CYL", "CYL"), ("GMM4", "GMM4"), ("HIERF", "HIER")]:
        k = budgets[budgets["family"] == family].set_index("budget")["K"]
        lines = texts[f"{gid}, details"].split("\n")
        assert lines[:3] == [
            f"{n_component_params(family)} per component",
            f"K = {k['B1']} at B1",
            f"K = {k['B4']} at B4",
        ]
        # The budget is spent as (K - 1) + K c = q.
        q = budgets[budgets["family"] == family].set_index("budget")["q"]
        for budget in ["B1", "B4"]:
            assert (k[budget] - 1) + k[budget] * n_component_params(family) == q[budget]
    assert budgets.groupby("family")["K"].nunique().loc["HIERI"] == 4
    assert texts["GMM4 independent, details"].endswith("not fitted")
