"""One style for every figure of the paper, and the writers of a figure and its numbers.

Sizes: the text block is 6.5 in wide; a figure is drawn at full width (6.5 in) or at half
width (3.15 in) and included without scaling, so the font sizes below are the printed
sizes. One sans-serif family (DejaVu Sans, which matplotlib ships, so every machine draws
the same glyphs) with the matching math font. Ticks and labels 8 pt, panel letters 9 pt
bold, notes 7 pt, nothing smaller.

Colours: the families keep ``FAMILY_STYLE`` of ``cylmix.main_figures`` (Okabe-Ito colours,
one marker per family). Forecasters that are not mixtures are drawn in a mid or a light
grey, each with a marker and a line style of its own, the same in every figure
(``REFERENCE_STYLE``). Test points are filled, validation points hollow.
"""

import re
from collections.abc import Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.cbook import is_math_text  # noqa: E402
from matplotlib.collections import LineCollection, PathCollection, QuadMesh  # noqa: E402
from matplotlib.container import ErrorbarContainer  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402
from matplotlib.mathtext import MathTextParser  # noqa: E402
from matplotlib.patches import Arc, Ellipse, Rectangle  # noqa: E402
from matplotlib.text import Annotation, Text  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

from cylmix.decision.destination_figures import BOX_DEPTH, BOX_WIDTH, CIRCLE_RADIUS  # noqa: E402
from cylmix.main_figures import FAMILY_STYLE  # noqa: E402
from cylmix.pitch import PITCH_LENGTH, PITCH_WIDTH  # noqa: E402

FULL_WIDTH = 6.5
HALF_WIDTH = 3.15
FONT_SIZE = 8.0
LETTER_SIZE = 9.0
NOTE_SIZE = 7.0
MIN_FONT_SIZE = 7.0
# Mathtext prints a sub- or superscript at 70% of its text. A text that holds one is set
# at FONT_SIZE or more, so every script prints at 5.6 pt or more (never 4.9 pt).
SCRIPT_SCALE = 0.7
MIN_SCRIPT_SIZE = SCRIPT_SCALE * FONT_SIZE
LINE_WIDTH = 1.0
MARKER_SIZE = 3.6
CAP_SIZE = 1.8
ERROR_LINE_WIDTH = 0.8

INK = "#222222"
SURFACE = "#ffffff"
MID_GREY = "#7f7f7f"
LIGHT_GREY = "#ababab"
ZERO_LINE = "#555555"
PITCH_LINE = "#d0d0d0"
GUIDE = "#cfcfcf"

# Legend order of the families in every figure.
FAMILY_ORDER: tuple[str, ...] = ("IND", "CYL", "GMM4", "HIERF", "HIERI")
# Sequential maps: perceptually uniform, readable in grey.
SEQUENTIAL_MAP = "viridis"
# Signed maps (centred at 0, symmetric limits, with a contour at 0 for grey print).
DIVERGING_MAP = "PuOr_r"


@dataclass(frozen=True)
class ReferenceStyle:
    """How a forecaster that is not a mixture is drawn, the same in every figure."""

    label: str
    colour: str
    marker: str
    linestyle: str | tuple[float, tuple[float, ...]]


REFERENCE_STYLE: dict[str, ReferenceStyle] = {
    "transition": ReferenceStyle("zone transition matrix", MID_GREY, "X", (0, (4.0, 2.0))),
    "team": ReferenceStyle("team's own matrix", MID_GREY, "P", (0, (4.0, 1.5, 1.0, 1.5))),
    "boosting": ReferenceStyle("gradient boosting", MID_GREY, "*", (0, (1.0, 1.2))),
    "logistic": ReferenceStyle("logistic regression", LIGHT_GREY, "p", (0, (3.0, 1.5))),
    "constant": ReferenceStyle("constant forecast", LIGHT_GREY, "", (0, (1.0, 2.0))),
    "heatmap": ReferenceStyle("start-zone heat map", LIGHT_GREY, "h", (0, (5.0, 1.5, 1.0, 1.5))),
}
REFERENCE_ORDER: tuple[str, ...] = tuple(REFERENCE_STYLE)

# The number of a team's recent matches (``\nad`` in the paper), in mathtext.
NAD = r"n_{\mathrm{ad}}"
_MATH_SCRIPT = re.compile(r"\$[^$]*[_^][^$]*\$")


def has_math_script(text: str) -> bool:
    """True if ``text`` holds a mathtext sub- or superscript, e.g. ``$n_{\\mathrm{ad}}$``."""
    return bool(_MATH_SCRIPT.search(text))


# Printed words in American spelling; labels read from the configs keep their own spelling.
AMERICAN_SPELLING: dict[str, str] = {"centre": "center"}
_BRITISH_WORD = re.compile(r"\b(" + "|".join(AMERICAN_SPELLING) + r")\b", re.IGNORECASE)


def american(label: str) -> str:
    """``label`` with each word of ``AMERICAN_SPELLING`` in American spelling (a capital
    first letter is kept), e.g. "Own half, centre" -> "Own half, center"."""

    def swap(match: re.Match[str]) -> str:
        word = match.group(0)
        new = AMERICAN_SPELLING[word.lower()]
        return new[0].upper() + new[1:] if word[0].isupper() else new

    return _BRITISH_WORD.sub(swap, label)


RC: dict[str, object] = {
    "font.family": "sans-serif",
    "font.sans-serif": ["DejaVu Sans"],
    "mathtext.fontset": "dejavusans",
    "font.size": FONT_SIZE,
    "axes.titlesize": FONT_SIZE,
    "axes.labelsize": FONT_SIZE,
    "xtick.labelsize": FONT_SIZE,
    "ytick.labelsize": FONT_SIZE,
    "legend.fontsize": FONT_SIZE,
    "legend.title_fontsize": FONT_SIZE,
    "figure.titlesize": FONT_SIZE,
    "figure.labelsize": FONT_SIZE,
    "text.color": INK,
    "axes.labelcolor": INK,
    "axes.edgecolor": MID_GREY,
    "axes.linewidth": 0.6,
    "axes.spines.top": False,
    "axes.spines.right": False,
    "axes.titlepad": 3.0,
    "axes.labelpad": 2.5,
    "axes.unicode_minus": True,
    "axes.formatter.useoffset": False,
    "xtick.color": INK,
    "ytick.color": INK,
    "xtick.major.size": 2.5,
    "ytick.major.size": 2.5,
    "xtick.major.width": 0.6,
    "ytick.major.width": 0.6,
    "xtick.major.pad": 2.0,
    "ytick.major.pad": 2.0,
    "xtick.minor.visible": False,
    "ytick.minor.visible": False,
    "lines.linewidth": LINE_WIDTH,
    "lines.markersize": MARKER_SIZE,
    "errorbar.capsize": CAP_SIZE,
    "legend.frameon": False,
    "legend.handlelength": 1.6,
    "legend.handletextpad": 0.4,
    "legend.columnspacing": 1.0,
    "legend.borderaxespad": 0.2,
    "figure.dpi": 150,
    "savefig.dpi": 300,
    "figure.constrained_layout.h_pad": 0.03,
    "figure.constrained_layout.w_pad": 0.03,
    "pdf.fonttype": 42,
    "ps.fonttype": 42,
    "pdf.compression": 6,
    "svg.hashsalt": "cylmix",
}
# Fixed metadata: no creation date and no version string, so a rebuild gives the same bytes.
PDF_METADATA: dict[str, str | None] = {
    "Creator": "cylmix",
    "Producer": None,
    "CreationDate": None,
    "ModDate": None,
}


def apply_style() -> None:
    """Set the paper style in ``matplotlib.rcParams`` (call before a figure is created)."""
    matplotlib.rcParams.update(RC)


def new_figure(width: float, height: float, **kwargs: object) -> plt.Figure:
    """A figure of the printed size with constrained layout, in the paper style."""
    apply_style()
    return plt.figure(figsize=(width, height), layout="constrained", **kwargs)


# ----- marks ---------------------------------------------------------------------------


def family_style(name: str) -> tuple[str, str]:
    """Colour and marker of a family or of a model ``family-K``."""
    family = name.split("-")[0]
    if family not in FAMILY_STYLE:
        raise ValueError(f"no style for {name!r}")
    return FAMILY_STYLE[family]


def marker_kwargs(colour: str, marker: str, filled: bool) -> dict[str, object]:
    """A filled (test) or hollow (validation) marker of the paper size."""
    return {
        "marker": marker,
        "markersize": MARKER_SIZE,
        "markerfacecolor": colour if filled else SURFACE,
        "markeredgecolor": colour,
        "markeredgewidth": 0.5 if filled else 0.8,
    }


def errorbar(
    axis: plt.Axes,
    x: Sequence[float],
    y: Sequence[float],
    lower: Sequence[float],
    upper: Sequence[float],
    colour: str,
    marker: str,
    filled: bool,
    gid: str,
    **kwargs: object,
) -> ErrorbarContainer:
    """Points with their interval [lower, upper], the same caps in every figure."""
    y = np.asarray(y, dtype=float)
    yerr = np.vstack([y - np.asarray(lower, dtype=float), np.asarray(upper, dtype=float) - y])
    if (yerr < 0).any():
        raise ValueError(f"an interval of {gid} does not hold its estimate")
    return axis.errorbar(
        np.asarray(x, dtype=float),
        y,
        yerr=yerr,
        linestyle="none",
        color=colour,
        ecolor=colour,
        elinewidth=ERROR_LINE_WIDTH,
        capsize=CAP_SIZE,
        capthick=ERROR_LINE_WIDTH,
        gid=gid,
        zorder=3,
        **marker_kwargs(colour, marker, filled),
        **kwargs,
    )


def zero_line(axis: plt.Axes, horizontal: bool = True) -> None:
    """The line at 0 of a difference axis."""
    line = axis.axhline if horizontal else axis.axvline
    line(0.0, color=ZERO_LINE, linewidth=0.6, zorder=1)


def panel_letter(axis: plt.Axes, letter: str) -> None:
    """``(a)`` at the top left of a panel, 9 pt bold."""
    axis.set_title(f"({letter})", loc="left", fontsize=LETTER_SIZE, fontweight="bold")


def note(axis: plt.Axes, x: float, y: float, text: str, **kwargs: object) -> Text:
    """A note in axes coordinates, 7 pt; 8 pt if it holds a math script (``SCRIPT_SCALE``)."""
    size = FONT_SIZE if has_math_script(text) else NOTE_SIZE
    options: dict[str, object] = {"fontsize": size, "color": INK, "transform": axis.transAxes}
    options.update(kwargs)
    return axis.text(x, y, text, **options)


def thousands(value: float, _position: object = None) -> str:
    """A tick label with thousands separators: 1234 -> 1,234; 0.25 stays 0.25."""
    if float(value).is_integer():
        return f"{int(value):,}".replace("-", "\N{MINUS SIGN}")
    return f"{value:,g}".replace("-", "\N{MINUS SIGN}")


THOUSANDS = FuncFormatter(thousands)


def draw_pitch(axis: plt.Axes, colour: str = PITCH_LINE, linewidth: float = 0.5) -> None:
    """The pitch, 105 x 68 m to scale, thin light lines; the team attacks to the right."""
    line = {"edgecolor": colour, "facecolor": "none", "linewidth": linewidth, "zorder": 4}
    axis.add_patch(Rectangle((0.0, 0.0), PITCH_LENGTH, PITCH_WIDTH, **line))
    axis.plot(
        [PITCH_LENGTH / 2] * 2, [0.0, PITCH_WIDTH], color=colour, linewidth=linewidth, zorder=4
    )
    for x0 in (0.0, PITCH_LENGTH - BOX_DEPTH):
        y0 = (PITCH_WIDTH - BOX_WIDTH) / 2
        axis.add_patch(Rectangle((x0, y0), BOX_DEPTH, BOX_WIDTH, **line))
    axis.add_patch(
        Arc(
            (PITCH_LENGTH / 2, PITCH_WIDTH / 2),
            2 * CIRCLE_RADIUS,
            2 * CIRCLE_RADIUS,
            edgecolor=colour,
            linewidth=linewidth,
            zorder=4,
        )
    )
    margin = 1.0
    axis.set_xlim(-margin, PITCH_LENGTH + margin)
    axis.set_ylim(-margin, PITCH_WIDTH + margin)
    axis.set_aspect("equal")
    axis.set_xticks([])
    axis.set_yticks([])
    for side in axis.spines.values():
        side.set_visible(False)


# ----- writers -------------------------------------------------------------------------


def save_figure(figure: plt.Figure, path: Path) -> Path:
    """Write ``figure`` as a vector PDF of its drawn size with fixed metadata, then close it."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with matplotlib.rc_context(RC):
        figure.savefig(path, format="pdf", metadata=PDF_METADATA)
    plt.close(figure)
    return path


PLOTTED_COLUMNS: list[str] = [
    "panel",
    "series",
    "kind",
    "index",
    "x",
    "y",
    "lower",
    "upper",
    "x_lower",
    "x_upper",
    "x_end",
    "y_end",
    "width",
    "height",
    "angle",
    "value",
    "text",
]


def _interval_segments(collection: LineCollection) -> tuple[str, np.ndarray]:
    """The bars of an error bar: ``("y", (n, 3) of x, low, high)`` or the same along x."""
    segments = np.array([np.asarray(s, dtype=float) for s in collection.get_segments()])
    if segments.size == 0:
        return "y", np.empty((0, 3))
    if np.allclose(segments[:, 0, 0], segments[:, 1, 0]):
        return "y", np.column_stack(
            [segments[:, 0, 0], segments[:, :, 1].min(1), segments[:, :, 1].max(1)]
        )
    return "x", np.column_stack(
        [segments[:, 0, 1], segments[:, :, 0].min(1), segments[:, :, 0].max(1)]
    )


def _rows_of_axis(axis: plt.Axes) -> list[dict[str, object]]:
    panel = axis.get_label()
    rows: list[dict[str, object]] = []
    seen: set[int] = set()

    def add(series: str, kind: str, index: int, **values: object) -> None:
        rows.append({"panel": panel, "series": series, "kind": kind, "index": index, **values})

    for container in axis.containers:
        if not isinstance(container, ErrorbarContainer):
            continue
        data_line, caps, bars = container.lines
        for artist in (data_line, *caps, *bars):
            if artist is not None:
                seen.add(id(artist))
        if data_line is None or data_line.get_gid() is None:
            continue
        xy = data_line.get_xydata()
        intervals = dict(_interval_segments(bar) for bar in bars)
        for i, (x, y) in enumerate(xy):
            values: dict[str, object] = {"x": x, "y": y}
            if "y" in intervals:
                values.update(lower=intervals["y"][i, 1], upper=intervals["y"][i, 2])
            if "x" in intervals:
                values.update(x_lower=intervals["x"][i, 1], x_upper=intervals["x"][i, 2])
            add(data_line.get_gid(), "errorbar", i, **values)
    for line in axis.lines:
        if id(line) in seen or line.get_gid() is None:
            continue
        for i, (x, y) in enumerate(line.get_xydata()):
            add(line.get_gid(), "line", i, x=x, y=y)
    for collection in axis.collections:
        if id(collection) in seen or collection.get_gid() is None:
            continue
        if isinstance(collection, QuadMesh):
            corners = collection.get_coordinates()
            centres = 0.25 * (
                corners[:-1, :-1] + corners[1:, :-1] + corners[:-1, 1:] + corners[1:, 1:]
            )
            values = np.ma.getdata(collection.get_array()).reshape(centres.shape[:2])
            for i, (centre, value) in enumerate(
                zip(centres.reshape(-1, 2), values.ravel(), strict=True)
            ):
                add(collection.get_gid(), "mesh", i, x=centre[0], y=centre[1], value=value)
        elif isinstance(collection, PathCollection):
            for i, (x, y) in enumerate(collection.get_offsets()):
                add(collection.get_gid(), "points", i, x=x, y=y)
        elif isinstance(collection, LineCollection):
            for i, segment in enumerate(collection.get_segments()):
                (x, y), (x_end, y_end) = segment[0], segment[-1]
                add(collection.get_gid(), "segment", i, x=x, y=y, x_end=x_end, y_end=y_end)
    for i, patch in enumerate(axis.patches):
        if patch.get_gid() is None:
            continue
        if isinstance(patch, Ellipse):
            x, y = patch.get_center()
            add(
                patch.get_gid(),
                "ellipse",
                i,
                x=x,
                y=y,
                width=patch.width,
                height=patch.height,
                angle=patch.angle,
            )
        elif isinstance(patch, Rectangle):
            x, y = patch.get_xy()
            add(
                patch.get_gid(),
                "rectangle",
                i,
                x=x,
                y=y,
                width=patch.get_width(),
                height=patch.get_height(),
            )
    for i, text in enumerate(axis.texts):
        if text.get_gid() is None:
            continue
        if isinstance(text, Annotation) and text.arrow_patch is not None:
            (x, y), (x_end, y_end) = text.xyann, text.xy
            add(text.get_gid(), "arrow", i, x=x, y=y, x_end=x_end, y_end=y_end)
        else:
            x, y = text.get_position()
            add(text.get_gid(), "text", i, x=x, y=y, text=text.get_text())
    return rows


def plotted_numbers(figure: plt.Figure) -> pd.DataFrame:
    """The numbers the figure plots, read back from its artists: one row per point.

    Only artists with a ``gid`` count (the gid names the series); the panel is the label of
    the axes. Error bars give ``x, y, lower, upper`` (and ``x_lower, x_upper``), lines and
    points ``x, y``, a colour mesh the cell centre and ``value``, an ellipse its centre,
    full axes and angle, an arrow its start ``x, y`` and its end ``x_end, y_end``, a text
    its position and string.
    """
    rows: list[dict[str, object]] = []
    for axis in figure.axes:
        rows += _rows_of_axis(axis)
    return pd.DataFrame(rows, columns=PLOTTED_COLUMNS)


def write_plotted(figure: plt.Figure, path: Path) -> Path:
    """Write ``plotted_numbers(figure)`` to ``path`` (full precision)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    plotted_numbers(figure).to_csv(path, index=False)
    return path


def text_sizes(figure: plt.Figure) -> list[tuple[str, float]]:
    """(text, size in pt) of every visible, non-empty text of the drawn figure."""
    figure.canvas.draw()
    return [
        (text.get_text(), float(text.get_fontsize()))
        for text in figure.findobj(Text)
        if text.get_visible() and text.get_text().strip()
    ]


def glyph_sizes(figure: plt.Figure) -> list[tuple[str, float]]:
    """(text, printed size in pt of its smallest glyph) of every visible, non-empty text.

    A mathtext line is laid out by ``MathTextParser`` at 72 dpi, so its glyph sizes are
    in points: a sub- or superscript prints at ``SCRIPT_SCALE`` of its text, a script of
    a script at ``SCRIPT_SCALE**2``. A plain line prints at the size of its text.
    """
    parser = MathTextParser("path")
    sizes = []
    for text in figure.findobj(Text):
        string = text.get_text()
        if not (text.get_visible() and string.strip()):
            continue
        smallest = float(text.get_fontsize())
        for line in string.split("\n"):
            if text.get_usetex() or not is_math_text(line):
                continue
            layout = parser.parse(line, dpi=72, prop=text.get_fontproperties())
            smallest = min([smallest, *(float(glyph[1]) for glyph in layout.glyphs)])
        sizes.append((string, smallest))
    return sizes


def legend_handles(
    families: Iterable[str] = (),
    references: Iterable[str] = (),
    line: bool = False,
) -> list[Line2D]:
    """Legend keys in the paper order: the families (with a line if ``line``), then the
    references, each with its marker and line style."""
    families = list(families)
    references = list(references)
    handles = []
    for family in FAMILY_ORDER:
        if family in families:
            colour, marker = FAMILY_STYLE[family]
            handles.append(
                Line2D(
                    [],
                    [],
                    color=colour,
                    linestyle="-" if line else "none",
                    linewidth=LINE_WIDTH,
                    label=family,
                    **marker_kwargs(colour, marker, True),
                )
            )
    for name in REFERENCE_ORDER:
        if name in references:
            style = REFERENCE_STYLE[name]
            handles.append(
                Line2D(
                    [],
                    [],
                    color=style.colour,
                    linestyle=style.linestyle,
                    linewidth=LINE_WIDTH,
                    label=style.label,
                    **marker_kwargs(style.colour, style.marker or "none", True),
                )
            )
    return handles
