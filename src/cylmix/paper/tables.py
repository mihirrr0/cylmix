"""The tables of the paper, generated from committed result files.

Builder interface: see ``cylmix.paper``. Each entry of ``TABLES`` is an
``Asset(name, build, needs_data)``: ``name`` is the file stem (``tab_<name>`` or
``tab_app_<name>``), ``build(context)`` returns a ``str`` that holds one LaTeX ``tabular``
(no ``table`` float, caption or label: the text around ``\\tabfile`` holds those), and
``needs_data`` is True when the builder reads training rows through
``context.training_passes``. ``scripts/09_paper_assets.py`` writes each table to
``<out-dir>/tables/<name>.tex`` (ASCII).

Number format (one rule for every table):

- Each number is rounded from the full-precision cell of its source file, read as text,
  with round half away from zero on the decimal string (``decimal``, never float formats).
- ``dec4``: 4 decimals; a value below 0.001 in absolute size gets 2 significant digits.
  Used for nats, probabilities, rates and correlations (differences and levels alike).
- ``fixedN``: N decimals (percent and per-100 values: 1); if a nonzero value rounds to 0,
  digits are added until it does not.
- ``int`` (exact integers), ``round0`` (whole seconds), ``sci`` (``dec4``, but values below
  0.001 in scientific form), ``sig2`` (2 significant digits; used for differences in the
  Brier score, printed in units of 0.001). No number gets more decimals than its source cell.
- A difference estimate carries an explicit ``+`` when above 0; interval ends do not.
- Estimate and interval: ``est [lower, upper]``. The estimate sits in a ``siunitx`` ``S``
  column aligned on the decimal point; the interval follows in the next column as
  ``[\num{lower}, \num{upper}]`` (left aligned), the same in every table.

Each built table keeps a trace: for every printed number, its source file, the row and
column it was read from and the rounding rule, in the order of the printed cells. The
tests parse the printed cells back and compare them with the source cells.
"""

import json
import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from decimal import ROUND_HALF_UP, Decimal
from typing import Any

import pandas as pd

from cylmix.paper import Asset, Context
from cylmix.params import n_component_params

# ----- numbers ---------------------------------------------------------------------------

SMALL = Decimal("0.001")
NUMBER_RE = re.compile(r"[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?")


def source_decimals(value: Decimal) -> int:
    """Decimals written in the source cell (0 for an integer)."""
    exponent = value.as_tuple().exponent
    return max(0, -exponent) if isinstance(exponent, int) else 0


def round_half_away(value: Decimal, decimals: int) -> Decimal:
    """Round half away from zero to ``decimals`` places (``ROUND_HALF_UP`` in ``decimal``)."""
    return value.quantize(Decimal(1).scaleb(-decimals), rounding=ROUND_HALF_UP)


def _plain(value: Decimal) -> str:
    return format(value, "f")


def two_significant(value: Decimal, cap: int) -> Decimal:
    """``value`` rounded to 2 significant digits, with at most ``cap`` decimals. A carry into
    a new leading digit keeps 2 digits: -0.99687 gives -1.0, not -1.00."""
    rounded = round_half_away(value, min(1 - value.adjusted(), cap))
    if rounded != 0 and rounded.adjusted() > value.adjusted():
        rounded = round_half_away(value, min(1 - rounded.adjusted(), cap))
    return rounded


def format_value(text: str, rule: str, sign: bool = False, scale: str = "1") -> str:
    """Print the source cell ``text`` by ``rule`` (see the module docstring)."""
    raw = Decimal(text.replace(",", "").strip())
    factor = Decimal(scale)
    if factor != Decimal(1).scaleb(factor.adjusted()):
        raise ValueError(f"scale {scale!r} is not a power of ten")
    value = raw * factor
    # A scale of 10^k moves the last source digit k places to the left.
    cap = max(0, source_decimals(raw) - factor.adjusted())
    if rule == "int":
        if value != value.to_integral_value():
            raise ValueError(f"{text!r} is not an integer")
        out = str(int(value))
    elif value == 0:
        out = "0"
    elif rule == "round0":
        out = _plain(round_half_away(value, 0))
    elif rule in ("dec4", "sci"):
        if abs(value) < SMALL:
            rounded = two_significant(value, cap)
            if rule == "sci":
                mantissa = round_half_away(rounded.scaleb(-rounded.adjusted()), 1)
                return _signed(f"{_plain(mantissa)}e{rounded.adjusted()}", value, sign)
            out = _plain(rounded)
        else:
            out = _plain(round_half_away(value, min(4, cap)))
    elif rule == "sig2":
        out = _plain(two_significant(value, cap))
    elif rule.startswith("fixed"):
        decimals = min(int(rule.removeprefix("fixed")), cap)
        rounded = round_half_away(value, decimals)
        while rounded == 0 and decimals < cap:
            decimals += 1
            rounded = round_half_away(value, decimals)
        out = _plain(rounded)
    else:
        raise ValueError(f"unknown rule {rule!r}")
    return _signed(out, value, sign)


def _signed(out: str, value: Decimal, sign: bool) -> str:
    return "+" + out if sign and value > 0 else out


@dataclass(frozen=True)
class Num:
    """One printed number and where it comes from."""

    text: str
    source: str
    locator: dict[str, Any]
    rule: str
    sign: bool = False
    scale: str = "1"


@dataclass(frozen=True)
class CI:
    """An estimate with its interval (``lower``/``upper`` None: estimate only)."""

    est: Num | str | None
    lower: Num | None = None
    upper: Num | None = None


@dataclass(frozen=True)
class Span:
    """Text over ``n`` logical columns."""

    text: "Text"
    n: int = 1
    align: str = "c"


Text = str | Num | tuple["str | Num", ...]
Cell = Text | CI | Span | None


# ----- sources ---------------------------------------------------------------------------


class Csv:
    """A committed CSV read as text, so that every cell keeps its digits."""

    def __init__(self, context: Context, *parts: str) -> None:
        self.source = "/".join(parts)
        self.frame = pd.read_csv(context.path(*parts), dtype=str, keep_default_na=False)

    def row(self, **where: str) -> "Row":
        mask = pd.Series(True, index=self.frame.index)
        for column, value in where.items():
            mask &= self.frame[column] == value
        if int(mask.sum()) != 1:
            raise ValueError(f"{self.source}: {where} selects {int(mask.sum())} rows")
        return Row(self, dict(where), self.frame[mask].iloc[0])

    def values(self, column: str) -> list[str]:
        return list(dict.fromkeys(self.frame[column]))


@dataclass(frozen=True)
class Row:
    """One row of a ``Csv``, found by the equalities ``where``."""

    csv: Csv
    where: dict[str, str]
    cells: pd.Series

    def text(self, column: str) -> str:
        return str(self.cells[column])

    def num(self, column: str, rule: str = "dec4", sign: bool = False, scale: str = "1") -> Num:
        cell = self.text(column)
        if cell == "":
            raise ValueError(f"{self.csv.source}: empty {column} in {self.where}")
        return Num(
            format_value(cell, rule, sign, scale),
            self.csv.source,
            {"row": self.where, "column": column},
            rule,
            sign,
            scale,
        )

    def ci(
        self,
        est: str,
        lower: str,
        upper: str,
        rule: str = "dec4",
        scale: str = "1",
        sign: bool = True,
    ) -> CI:
        """Estimate (signed: a difference) with its interval."""
        return CI(
            self.num(est, rule, sign, scale),
            self.num(lower, rule, False, scale),
            self.num(upper, rule, False, scale),
        )


def markdown_table(context: Context, path: str, heading: str) -> dict[str, dict[str, str]]:
    """The pipe table under ``heading`` of a markdown file: row label -> column -> cell."""
    lines = context.path(*path.split("/")).read_text(encoding="utf-8").splitlines()
    start = lines.index(heading) + 1
    end = next((i for i in range(start, len(lines)) if lines[i].startswith("## ")), len(lines))
    rows = [line for line in lines[start:end] if line.startswith("|")]
    split = [[cell.strip() for cell in line.strip("|").split("|")] for line in rows]
    header, body = split[0], split[2:]
    return {cells[0]: dict(zip(header, cells, strict=True)) for cells in body}


def md_num(context: Context, path: str, heading: str, row: str, column: str) -> Num:
    cell = markdown_table(context, path, heading)[row][column]
    return Num(
        format_value(cell, "int"),
        path,
        {"heading": heading, "row": row, "column": column},
        "int",
    )


def json_num(context: Context, path: str, keys: Sequence[str], rule: str, sign: bool) -> Num:
    # Numbers are kept as written in the file, not as binary floats.
    text = context.path(*path.split("/")).read_text(encoding="utf-8")
    node: Any = json.loads(text, parse_float=Decimal, parse_int=Decimal)
    for key in keys:
        node = node[key]
    return Num(format_value(str(node), rule, sign), path, {"keys": list(keys)}, rule, sign)


# ----- layout ----------------------------------------------------------------------------


@dataclass(frozen=True)
class Col:
    """A logical column: ``text`` (spec ``l``, ``c``, ``r`` or ``p{..}``), ``num`` (one S
    column) or ``ci`` (estimate in an S column, then its interval in brackets)."""

    kind: str
    spec: str = "l"

    @property
    def width(self) -> int:
        return {"text": 1, "num": 1, "ci": 2}[self.kind]


@dataclass
class Table:
    """A booktabs tabular built row by row; ``render`` returns it and fills ``trace``.

    ``gap``: space between logical columns instead of the default column padding.
    ``tight``: space taken off between two body rows (a smaller row spacing).
    ``width``: a ``tabular*`` of this width; the space left over goes evenly between the
    logical columns (never inside an estimate with its interval), and the block headings
    that span every column take no width, so they cannot widen the last column.
    ``ci_gap``: space between an estimate and its interval.
    ``same_format``: one ``table-format`` for the estimates of all ``ci`` columns, so
    that every ``ci`` column has the same layout.
    ``size``: a font size switch set just before the table (it ends with the float).
    """

    cols: list[Col]
    gap: str | None = None
    tight: str | None = None
    width: str | None = None
    ci_gap: str = "2.5pt"
    same_format: bool = False
    size: str | None = None
    lines: list[Any] = field(default_factory=list)
    trace: list[Num] = field(default_factory=list)

    # rows
    def header(self, *cells: Cell) -> None:
        self.lines.append(("head", list(cells)))

    def row(self, *cells: Cell) -> None:
        if sum(c.n if isinstance(c, Span) else 1 for c in cells) != len(self.cols):
            raise ValueError(f"row of {len(cells)} cells for {len(self.cols)} columns")
        self.lines.append(("row", list(cells)))

    def section(self, text: Text) -> None:
        self.lines.append(("row", [Span(text, len(self.cols), "l")]))

    def rule(self, kind: str) -> None:
        self.lines.append(("rule", kind))

    def cmid(self, first: int, last: int) -> None:
        """``\\cmidrule`` under logical columns ``first`` to ``last`` (0-based)."""
        self.lines.append(("cmid", (first, last)))

    # rendering
    def _offsets(self) -> list[int]:
        out, at = [], 1
        for col in self.cols:
            out.append(at)
            at += col.width
        return out

    def _formats(self) -> dict[int, str]:
        """``table-format`` of every S column, from the printed numbers it holds."""
        texts: dict[int, list[str]] = {}
        offsets = self._offsets()
        for kind, payload in self.lines:
            if kind not in ("row", "head"):
                continue
            index = 0
            for cell in payload:
                if isinstance(cell, Span):
                    index += cell.n
                    continue
                col, at = self.cols[index], offsets[index]
                if col.kind == "num" and isinstance(cell, Num):
                    texts.setdefault(at, []).append(cell.text)
                elif col.kind == "ci" and isinstance(cell, CI) and isinstance(cell.est, Num):
                    texts.setdefault(at, []).append(cell.est.text)
                index += 1
        if self.same_format:
            estimates = [at for col, at in zip(self.cols, offsets, strict=True) if col.kind == "ci"]
            pooled = [text for at in estimates for text in texts.get(at, [])]
            for at in estimates:
                if at in texts:
                    texts[at] = pooled
        return {at: table_format(values) for at, values in texts.items()}

    @property
    def _sep(self) -> str | None:
        """Space between logical columns, or None for the default column padding."""
        return self.gap or ("2\\tabcolsep" if self.width else None)

    def _preamble(self, formats: dict[int, str]) -> str:
        # In a tabular*, \extracolsep{\fill} stretches every later column boundary; it is
        # switched off inside an estimate with its interval and on again after it.
        fill = "\\extracolsep{\\fill}" if self.width else ""
        stop = "\\extracolsep{0pt}" if self.width else ""
        parts = ["@{}"]
        for i, (col, at) in enumerate(zip(self.cols, self._offsets(), strict=True)):
            if i and self._sep:
                parts.append(f"@{{{fill}\\hspace{{{self._sep}}}}}")
            if col.kind == "text":
                parts.append(col.spec)
            elif col.kind == "num":
                parts.append(f"S[table-format={formats.get(at, '1')}]")
            else:
                parts.append(
                    f"S[table-format={formats.get(at, '1')}]@{{{stop}\\hspace{{{self.ci_gap}}}}}l"
                )
        parts.append("@{}")
        return "".join(parts)

    def _text(self, text: Text) -> str:
        parts = text if isinstance(text, tuple) else (text,)
        out = []
        for part in parts:
            if isinstance(part, Num):
                self.trace.append(part)
                out.append(f"\\num{{{part.text}}}")
            else:
                out.append(part)
        return "".join(out)

    def _row(self, cells: list[Cell]) -> str:
        out: list[str] = []
        index = 0
        total = len(self.cols)
        for cell in cells:
            if isinstance(cell, Span):
                width = sum(c.width for c in self.cols[index : index + cell.n])
                # The span replaces the spanned templates and the space to their right.
                left = "@{}" if index == 0 or self._sep else ""
                if index + cell.n == total:
                    right = "@{}"
                else:
                    right = f"@{{\\hspace{{{self._sep}}}}}" if self._sep else ""
                text = self._text(cell.text)
                if self.width and cell.n == len(self.cols):
                    text = f"\\rlap{{{text}}}"
                out.append(f"\\multicolumn{{{width}}}{{{left}{cell.align}{right}}}{{{text}}}")
                index += cell.n
                continue
            col = self.cols[index]
            if col.kind == "ci":
                out.extend(self._ci(cell))
            elif col.kind == "num":
                if isinstance(cell, Num):
                    self.trace.append(cell)
                    out.append(cell.text)
                else:
                    out.append("" if cell is None else f"{{{self._text(cell)}}}")
            else:
                out.append("" if cell is None else self._text(cell))  # type: ignore[arg-type]
            index += 1
        return " & ".join(out) + r" \\"

    def _ci(self, cell: Cell) -> list[str]:
        if cell is None:
            return ["", ""]
        if not isinstance(cell, CI):
            return [f"{{{self._text(cell)}}}", ""]  # type: ignore[arg-type]
        est = cell.est
        if isinstance(est, Num):
            self.trace.append(est)
            first = est.text
        else:
            first = "" if est is None else f"{{{est}}}"
        if cell.lower is None or cell.upper is None:
            return [first, ""]
        self.trace.extend([cell.lower, cell.upper])
        return [first, f"[\\num{{{cell.lower.text}}},\\,\\num{{{cell.upper.text}}}]"]

    def render(self) -> str:
        self.trace = []
        formats = self._formats()
        offsets = self._offsets()
        env = "tabular*" if self.width else "tabular"
        size = f"{{{self.width}}}" if self.width else ""
        font = self.size or ""
        out = [f"{font}\\begin{{{env}}}{size}{{{self._preamble(formats)}}}", r"\toprule"]
        for index, (kind, payload) in enumerate(self.lines):
            if kind in ("row", "head"):
                line = self._row(payload)
                following = self.lines[index + 1][0] if index + 1 < len(self.lines) else None
                # A smaller row spacing between body rows that are not split by a rule.
                if self.tight and kind == "row" and following == "row":
                    line += f"[-{self.tight}]"
                out.append(line)
            elif kind == "cmid":
                first, last = payload
                start = offsets[first]
                end = offsets[last] + self.cols[last].width - 1
                trim = ("l" if first else "") + ("r" if last < len(self.cols) - 1 else "")
                out.append(
                    f"\\cmidrule({trim}){{{start}-{end}}}"
                    if trim
                    else f"\\cmidrule{{{start}-{end}}}"
                )
            else:
                out.append(f"\\{payload}")
        out += [r"\bottomrule", f"\\end{{{env}}}"]
        tex = "\n".join(out) + "\n"
        if not tex.isascii():
            raise ValueError("a table holds a non-ASCII character")
        return tex


def table_format(values: Sequence[str]) -> str:
    """The ``siunitx`` ``table-format`` that holds every printed number of a column."""
    signed, integer, decimals, exp_signed, exp_digits = False, 1, 0, False, 0
    for text in values:
        match = re.fullmatch(r"([+-]?)(\d+)(?:\.(\d+))?(?:e([+-]?)(\d+))?", text)
        if match is None:
            raise ValueError(f"not a number: {text!r}")
        signed |= bool(match[1])
        integer = max(integer, len(match[2]))
        decimals = max(decimals, len(match[3] or ""))
        if match[5]:
            exp_signed |= bool(match[4])
            exp_digits = max(exp_digits, len(match[5]))
    out = ("-" if signed else "") + str(integer) + (f".{decimals}" if decimals else "")
    if exp_digits:
        out += "e" + ("-" if exp_signed else "") + str(exp_digits)
    return out


# ----- names -----------------------------------------------------------------------------

BUDGETS = ("B1", "B2", "B3", "B4")
FAMILIES = ("IND", "CYL", "HIERF", "HIERI", "GMM4")
MAIN = "results/tables/main"
DEST = "results/tables/destination"
POSTHOC = "results/tables/posthoc"
XPASS = "results/tables/xpass"
SCOUT = "results/tables/scouting"
SPLITS = (("test", "Test"), ("val", "Validation"))
INPUTS = (("full", "full input"), ("prepass", "start + direction"), ("start", "start only"))
INPUT_LINES = {
    "full": ("full", "input"),
    "prepass": ("start +", "direction"),
    "start": ("start", "only"),
}
FORECASTER_LABEL = {
    "uniform": "Uniform",
    "marginal": "Marginal",
    "transition": "Zone transition matrix",
    "prior": "Constant forecast",
    "logistic": "Logistic regression",
    "boosting": "Gradient boosting",
    "team-matrix": "Team's own matrix",
    "global-matrix": "Zone transition matrix",
    "heatmap": "Start-zone heat map",
    "random": "Random vectors",
}
MINUS = " $-$ "
NATS = "(nats per pass)"


def label(name: str) -> str:
    """Name of a forecaster in the paper (model names stay as they are)."""
    return FORECASTER_LABEL.get(name, name)


def models_of(csv: Csv, column: str = "model") -> list[str]:
    return [m for m in csv.values(column) if m]


def models_by_budget(csv: Csv) -> list[tuple[str, str]]:
    """(budget, model) of the 20 budget models, in the order of ``table1_budgets.csv``."""
    return [(r["budget"], r["model"]) for _, r in csv.frame.iterrows()]


# ----- main tables -----------------------------------------------------------------------


def tab_data(context: Context) -> Table:
    """Matches and open-play passes by competition and split (data card)."""
    path = "results/data_card.md"
    heads = ("## Matches by competition and split", "## Open-play passes by competition and split")
    splits = (("train", "Train"), ("val", "Validation"), ("test", "Test"), ("external", "External"))
    table = Table([Col("text")] + [Col("num")] * 8, gap="6pt")
    table.header(None, Span("Matches", 4), Span("Open-play passes", 4))
    table.cmid(1, 4)
    table.cmid(5, 8)
    table.header("Competition", *[Span(name) for _, name in splits] * 2)
    table.rule("midrule")
    rows = list(markdown_table(context, path, heads[0]))
    for row in rows:
        if row == "Total":
            table.rule("midrule")
        cells = [md_num(context, path, head, row, split) for head in heads for split, _ in splits]
        table.row(row, *cells)
    return table


DENSITY = {
    "IND": "Gaussian in start and log-length; von Mises direction, independent of both",
    "CYL": "as IND, but the mean of start and log-length moves with the direction",
    "HIERF": "as IND, with three von Mises direction sub-components; one joint fit",
    "HIERI": "density of HIERF, fitted in two stages (start and log-length, then direction)",
    "GMM4": "Gaussian in the coordinates of start and end",
}


def tab_models(context: Context) -> Table:
    """Density in words, parameters per component, K and q at B1 to B4."""
    csv = Csv(context, MAIN, "test", "table1_budgets.csv")
    table = Table(
        [Col("text"), Col("text", ">{\\raggedright\\arraybackslash}p{2.25in}"), Col("num")]
        + [Col("num")] * 8
    )
    table.header(None, None, None, Span("$K$ at budget", 4), Span("$q$ at budget", 4))
    table.cmid(3, 6)
    table.cmid(7, 10)
    table.header(
        "Family", "Density of one component", Span("$q_1$"), *[Span(b) for b in BUDGETS] * 2
    )
    table.rule("midrule")
    for family in FAMILIES:
        rows = [csv.row(family=family, budget=budget) for budget in BUDGETS]
        q1 = [component_count(row) for row in rows]
        if len({c.text for c in q1}) != 1 or int(q1[0].text) != n_component_params(family):
            raise ValueError(f"parameter count of {family} does not match the library")
        ks = [row.num("K", "int") for row in rows]
        qs = [row.num("q", "int") for row in rows]
        table.row(family, DENSITY[family], q1[0], *ks, *qs)
    return table


def component_count(row: Row) -> Num:
    """``q_1 = (q - (K - 1)) / K`` of a model row (count per component)."""
    k, q = Decimal(row.text("K")), Decimal(row.text("q"))
    value = (q - (k - 1)) / k
    if value != value.to_integral_value():
        raise ValueError(f"{row.where}: q = {q} is not (K - 1) + K q1")
    return Num(str(int(value)), row.csv.source, {"row": row.where, "q1_from": ["q", "K"]}, "q1")


def tab_forecast(context: Context) -> Table:
    """F_B on test, model minus IND (test, validation) and CYL minus GMM4 (post hoc)."""
    test = Csv(context, MAIN, "test", "table1_budgets.csv")
    val = Csv(context, MAIN, "val", "table1_budgets.csv")
    gmm_test = Csv(context, POSTHOC, "test", "phase5_cyl_minus_gmm4.csv")
    gmm_val = Csv(context, POSTHOC, "val", "phase5_cyl_minus_gmm4.csv")
    table = Table(
        [Col("text"), Col("text"), Col("num"), Col("num"), Col("ci"), Col("ci")], gap="8pt"
    )
    table.header(None, None, None, Span("Nats per pass", 3))
    table.cmid(3, 5)
    table.header(
        "Budget",
        "Model",
        Span("$q$"),
        Span("$\\FB$, test"),
        Span("Difference, test"),
        Span("Difference, validation"),
    )
    table.rule("midrule")
    table.section("\\emph{Model of the row $-$ \\IND at the same budget}")
    for budget, model in models_by_budget(test):
        t, v = test.row(model=model), val.row(model=model)
        first = budget if t.text("family") == "IND" else None
        if t.text("family") == "IND":
            diffs: list[Cell] = [Span("--"), Span("--")]
        else:
            diffs = [
                t.ci("F_B_minus_IND", "F_B_minus_IND_lower", "F_B_minus_IND_upper"),
                v.ci("F_B_minus_IND", "F_B_minus_IND_lower", "F_B_minus_IND_upper"),
            ]
        table.row(first, model, t.num("q", "int"), t.num("F_B"), *diffs)
    table.rule("midrule")
    table.section("\\emph{\\CYL $-$ \\GMMfour at the same budget, post hoc}")
    for budget in BUDGETS:
        t = gmm_test.row(passes="test", budget=budget, metric="F_B")
        v = gmm_val.row(passes="val", budget=budget, metric="F_B")
        pair = t.text("model") + MINUS + t.text("reference")
        table.row(
            budget,
            Span(pair, 3, "l"),
            t.ci("mean_difference", "lower", "upper"),
            v.ci("mean_difference", "lower", "upper"),
        )
    return table


def zone_count(context: Context) -> Num:
    """Number of zones: the length of the start-zone heat map (one share per zone)."""
    csv = Csv(context, SCOUT, "retrieval", "test", "retrieval.csv")
    return csv.row(row="heatmap").num("dimension", "int")


def matrix_cells(context: Context) -> Num:
    """Free cells of a zone transition matrix: zones x (zones - 1)."""
    zones = zone_count(context)
    value = int(zones.text) * (int(zones.text) - 1)
    return Num(str(value), zones.source, {**zones.locator, "cells_from": "zones"}, "cells")


def tab_tools(context: Context) -> Table:
    """Largest mixtures minus the tools analysts use, test and validation."""
    zone = {s: Csv(context, DEST, s, "paired_vs_transition.csv") for s, _ in SPLITS}
    team = {s: Csv(context, SCOUT, s, "paired.csv") for s, _ in SPLITS}
    refs = {s: Csv(context, XPASS, s, "paired_vs_references.csv") for s, _ in SPLITS}
    retr = {s: Csv(context, SCOUT, "retrieval", s, "paired.csv") for s, _ in SPLITS}
    cells = matrix_cells(context)
    table = Table([Col("text"), Col("ci"), Col("ci")], width="\\linewidth")
    table.header("Model", Span("Model $-$ tool, test"), Span("Model $-$ tool, validation"))
    below, above = "below 0 favors the model", "above 0 favors the model"

    def block(title: Text, models: Sequence[str], get: Callable[[str, str], CI]) -> None:
        table.rule("midrule")
        table.section(title)
        for model in models:
            table.row(model, get("test", model), get("val", model))

    block(
        (
            "\\emph{Zone transition matrix (",
            cells,
            " cells): zone log-loss without team data; ",
            below,
            "}",
        ),
        ("CYL-32", "IND-48", "GMM4-38"),
        lambda s, m: (
            zone[s].row(model=m, metric="log_loss").ci("mean_difference", "lower", "upper")
        ),
    )
    for n in ("2", "20"):
        block(
            (
                f"\\emph{{Team's own matrix, $\\nad={n}$ matches (",
                cells,
                f" cells): zone log-loss; {below}}}",
            ),
            ("CYL-32", "IND-48", "GMM4-38"),
            lambda s, m, n=n: (
                team[s]
                .row(comparison="mixture minus the team matrix at the same n", model=m, n=n)
                .ci("mean_difference", "lower", "upper")
            ),
        )
    for ref, inp in (("logistic", "start"), ("boosting", "start"), ("boosting", "full")):
        size = (
            refs["test"]
            .row(
                comparison="forecaster minus a reference classifier",
                input=inp,
                reference=ref,
                model="CYL-32",
                metric="log_loss",
            )
            .num("reference_size", "int")
        )
        block(
            (
                f"\\emph{{{label(ref)} (",
                size,
                f" numbers): completion log-loss, {dict(INPUTS)[inp]}; {below}}}",
            ),
            ("CYL-32", "IND-48", "GMM4-19"),
            lambda s, m, ref=ref, inp=inp: (
                refs[s]
                .row(
                    comparison="forecaster minus a reference classifier",
                    input=inp,
                    reference=ref,
                    model=m,
                    metric="log_loss",
                )
                .ci("difference", "lower", "upper")
            ),
        )
    block(
        (
            "\\emph{Start-zone heat map (",
            zone_count(context),
            f" numbers per player): retrieval top-$1$ rate; {above}}}",
        ),
        ("CYL-32", "IND-48", "GMM4-38"),
        lambda s, m: (
            retr[s]
            .row(comparison="model minus the zone heat map", model=m, metric="top1")
            .ci("difference", "lower", "upper")
        ),
    )
    return table


# ----- appendix: models, fits and the pitch ----------------------------------------------


def stacked(*lines: str) -> str:
    """A header cell of several centred lines."""
    return "\\begin{tabular}[b]{@{}c@{}}" + " \\\\ ".join(lines) + "\\end{tabular}"


def tab_app_params(context: Context) -> Table:
    """Free parameters per component and in total of the 24 fitted models."""
    fits = Csv(context, MAIN, "test", "table5_fits.csv")
    budgets = Csv(context, MAIN, "test", "table1_budgets.csv")
    in_budget = {m: b for b, m in models_by_budget(budgets)}
    table = Table([Col("text"), Col("text"), Col("num"), Col("num"), Col("num"), Col("text", "c")])
    table.header("Family", "Model", Span("$K$"), Span("$q_1$"), Span("$q$"), "Budget")
    for family in FAMILIES:
        table.rule("midrule")
        rows = [
            fits.row(model=m) for m in models_of(fits) if fits.row(model=m).text("family") == family
        ]
        for i, row in enumerate(sorted(rows, key=lambda r: int(r.text("K")))):
            model = row.text("model")
            q1 = component_count(row)
            if int(q1.text) != n_component_params(family):
                raise ValueError(f"parameter count of {model} does not match the library")
            use = in_budget.get(model, "equal $K$ only")
            table.row(
                family if i == 0 else None, model, row.num("K", "int"), q1, row.num("q", "int"), use
            )
    return table


SAFEGUARD_WORDS = {"kappa-clip": "$\\kappa$ at bound", "child-weight-floor": "weight at floor"}


def tab_app_fits(context: Context) -> Table:
    """Fit report of the 24 main models."""
    fits = Csv(context, MAIN, "test", "table5_fits.csv")
    table = Table(
        [
            Col("text"),
            Col("text"),
            Col("num"),
            Col("num"),
            Col("text", ">{\\raggedright\\arraybackslash}p{0.74in}"),
        ]
        + [Col("text", "c"), Col("num"), Col("text", "r"), Col("num")],
        gap="6pt",
    )
    table.header(
        "Model",
        "Status",
        Span(stacked("Itera-", "tions")),
        Span(stacked("Re-", "seedings")),
        stacked("Active", "safeguards"),
        "Flag",
        Span(stacked("Training mean", "log-likelihood", NATS)),
        stacked("Range of the", "3 final runs", NATS),
        Span(stacked("Wall", "time (s)")),
    )
    table.rule("midrule")
    for model in models_of(fits):
        row = fits.row(model=model)
        codes = [c for c in row.text("safeguards_final").split(";") if c]
        words = ", ".join(SAFEGUARD_WORDS[c] for c in codes) if codes else "--"
        flag = {"True": "yes", "False": "no"}[row.text("flagged")]
        table.row(
            model,
            row.text("status"),
            row.num("iterations", "int"),
            row.num("n_reinitializations", "int"),
            words,
            flag,
            row.num("train_log_likelihood"),
            (row.num("final_range_best3", "sci"),),
            row.num("wall_seconds", "round0"),
        )
    return table


def tab_app_offpitch(context: Context) -> Table:
    """Probability outside the pitch of each main model (test starts)."""
    leak = Csv(context, MAIN, "test", "table4_leak.csv")
    table = Table([Col("text"), Col("num"), Col("num"), Col("num"), Col("num")])
    table.header(
        "Model",
        Span("$q$"),
        Span("$1-\\Pfeas$"),
        Span(stacked("Standard", "error")),
        Span(stacked("Mean of $1-G(s)$", "over test passes")),
    )
    table.rule("midrule")
    for model in models_of(leak):
        row = leak.row(model=model)
        table.row(
            model,
            row.num("q", "int"),
            row.num("leak_total"),
            row.num("leak_total_se"),
            row.num("leak_given_start"),
        )
    return table


SCORE_SYMBOL = {
    "J": "$J$",
    "A": "$A$",
    "D": "$D$",
    "L": "$L$",
    "F": "$F$",
    "F_B": "$\\FB$",
    "J_B": "$\\JB$",
    "A_B": "$A_B$",
    "D_B": "$D_B$",
    "L_B": "$L_B$",
}


def tab_app_simulation(context: Context) -> Table:
    """Simulation with a known truth: paired differences over five seeds."""
    sim = Csv(context, "results", "tables", "sim_summary.csv")
    table = Table([Col("text"), Col("text", "c")] + [Col("num")] * 6, gap="9pt")
    table.header(None, None, Span(f"Difference over seeds {NATS}", 3), Span("Seed intervals", 3))
    table.cmid(2, 4)
    table.cmid(5, 7)
    table.header(
        "Comparison",
        "Score",
        Span("Mean"),
        Span("Smallest"),
        Span("Largest"),
        Span("above 0"),
        Span("contain 0"),
        Span("below 0"),
    )
    for generator in sim.values("generator"):
        table.rule("midrule")
        table.section(f"\\emph{{Generator {generator}}}")
        for _, cells in sim.frame[sim.frame["generator"] == generator].iterrows():
            row = sim.row(
                generator=generator,
                model=cells["model"],
                reference=cells["reference"],
                metric=cells["metric"],
            )
            model, reference = cells["model"], cells["reference"]
            pair = "best fitted $-$ true" if reference == "TRUE" else model + MINUS + reference
            table.row(
                pair,
                SCORE_SYMBOL[cells["metric"]],
                row.num("mean_difference", sign=True),
                row.num("min_difference", sign=True),
                row.num("max_difference", sign=True),
                row.num("n_above_zero", "int"),
                row.num("n_containing_zero", "int"),
                row.num("n_below_zero", "int"),
            )
    return table


def tab_app_label_shuffle(context: Context) -> Table:
    """Label-shuffle control of the completion forecast (validation)."""
    nc = Csv(context, XPASS, "nc2.csv")
    table = Table([Col("text"), Col("text"), Col("num"), Col("ci"), Col("ci")])
    table.header(None, None, Span("First form"), Span("Second form, 11 shuffles", 2))
    table.cmid(2, 2)
    table.cmid(3, 4)
    table.header(
        "Model",
        "Input",
        Span(stacked("AUC of", "one shuffle")),
        Span(stacked("Mean AUC", "with $t$ interval")),
        Span(stacked("Mean log-loss $-$ constant", f"with $t$ interval {NATS}")),
    )
    table.rule("midrule")
    for model in ("IND-8", "CYL-8"):
        for inp in ("full", "prepass"):
            row = nc.row(model=model, input=inp)
            table.row(
                model,
                dict(INPUTS)[inp],
                row.num("auc_true_r0"),
                row.ci("auc_mean", "auc_lower", "auc_upper", sign=False),
                row.ci(
                    "log_loss_difference_mean",
                    "log_loss_difference_lower",
                    "log_loss_difference_upper",
                ),
            )
    return table


# ----- appendix: forecast ----------------------------------------------------------------


def parts_table(budgets: Csv, symbols: tuple[str, ...], suffix: str = "_minus_IND") -> Table:
    """Family minus IND in every score part.

    The three families with a direction and length split are the columns of the first block
    (rows: part and budget); GMM4 follows in a block with the parts as columns.
    """
    table = Table([Col("text"), Col("text"), Col("ci"), Col("ci"), Col("ci")], gap="5pt")
    model = {(r["family"], r["budget"]): r["model"] for _, r in budgets.frame.iterrows()}

    def cell(family: str, budget: str, part: str) -> CI:
        column = part + suffix
        row = budgets.row(model=model[(family, budget)])
        return row.ci(column, column + "_lower", column + "_upper")

    table.header(None, None, Span(f"Family $-$ \\IND at the same budget {NATS}", 3))
    table.cmid(2, 4)
    families = ("CYL", "HIERF", "HIERI")
    table.header(None, None, *[Span(f"\\{f} $-$ \\IND") for f in families])
    for part in symbols:
        table.rule("midrule")
        for i, budget in enumerate(BUDGETS):
            table.row(
                SCORE_SYMBOL[part] if i == 0 else None,
                budget,
                *[cell(family, budget, part) for family in families],
            )
    gmm_parts = [
        p for p in symbols if budgets.row(model=model[("GMM4", "B1")]).text(p + suffix) != ""
    ]
    if len(gmm_parts) != 3:
        raise ValueError("GMM4 is expected to have exactly three score parts")
    table.rule("midrule")
    table.header(None, None, Span(f"\\GMMfour $-$ \\IND at the same budget {NATS}", 3))
    table.cmid(2, 4)
    table.header(None, None, *[Span(SCORE_SYMBOL[p]) for p in gmm_parts])
    table.rule("midrule")
    for budget in BUDGETS:
        table.row(None, budget, *[cell("GMM4", budget, p) for p in gmm_parts])
    return table


def tab_app_forecast_val(context: Context) -> Table:
    """Every score part, model minus IND at the same budget, validation."""
    return parts_table(
        Csv(context, MAIN, "val", "table1_budgets.csv"), ("J_B", "A_B", "D_B", "L_B", "F_B")
    )


def tab_app_raw(context: Context) -> Table:
    """Raw scores (no conditioning on the pitch), model minus IND, test."""
    return parts_table(
        Csv(context, MAIN, "test", "tableS1_budgets_raw.csv"), ("J", "A", "D", "L", "F")
    )


def tab_app_cyl_gmm4(context: Context) -> Table:
    """CYL minus GMM4 in F_B and J_B on test, validation and the external sets (post hoc)."""
    test = Csv(context, POSTHOC, "test", "phase5_cyl_minus_gmm4.csv")
    val = Csv(context, POSTHOC, "val", "phase5_cyl_minus_gmm4.csv")
    table = Table([Col("text"), Col("text"), Col("ci"), Col("ci")])
    table.header("Budget", "Pair", Span(f"$\\FB$ {NATS}"), Span(f"$\\JB$ {NATS}"))
    sets = (
        (test, "test", "Test"),
        (val, "val", "Validation"),
        (test, "external/competition 9", "Bundesliga"),
        (test, "external/competition 43", "FIFA World Cup 2018"),
    )
    for csv, passes, name in sets:
        table.rule("midrule")
        table.section(f"\\emph{{{name}}}")
        for budget in BUDGETS:
            f = csv.row(passes=passes, budget=budget, metric="F_B")
            j = csv.row(passes=passes, budget=budget, metric="J_B")
            pair = f.text("model") + MINUS + f.text("reference")
            table.row(
                budget,
                pair,
                f.ci("mean_difference", "lower", "upper"),
                j.ci("mean_difference", "lower", "upper"),
            )
    return table


def tab_app_external(context: Context) -> Table:
    """F_B and J_B on the two external competitions, and model minus IND."""
    ext = Csv(context, MAIN, "test", "table3_external.csv")
    table = Table([Col("text"), Col("num"), Col("ci"), Col("num"), Col("ci")])
    table.header(None, Span("$\\FB$", 2), Span("$\\JB$", 2))
    table.cmid(1, 2)
    table.cmid(3, 4)
    table.header(
        "Model", Span("Mean"), Span("Model $-$ \\IND"), Span("Mean"), Span("Model $-$ \\IND")
    )
    for competition in ext.values("competition"):
        table.rule("midrule")
        table.section(f"\\emph{{{competition}}} {NATS}")
        for _, cells in ext.frame[ext.frame["competition"] == competition].iterrows():
            if cells["family"] == "IND":
                continue
            row = ext.row(competition=competition, model=cells["model"])
            table.row(
                cells["model"],
                row.num("F_B"),
                row.ci("F_B_minus_IND", "F_B_minus_IND_lower", "F_B_minus_IND_upper"),
                row.num("J_B"),
                row.ci("J_B_minus_IND", "J_B_minus_IND_lower", "J_B_minus_IND_upper"),
            )
    return table


def tab_app_equal_k(context: Context) -> Table:
    """CYL-K minus IND-K at K = 4, 8, 16, 32, test and validation."""
    table = Table([Col("num"), Col("num"), Col("num"), Col("ci"), Col("ci")])
    table.header(
        Span("$K$"),
        Span("$q$ of CYL-$K$"),
        Span("$q$ of IND-$K$"),
        Span(f"$\\FB$ {NATS}"),
        Span(f"$A_B$ {NATS}"),
    )
    for split, name in SPLITS:
        csv = Csv(context, MAIN, split, "table2_equal_k.csv")
        table.rule("midrule")
        table.section(f"\\emph{{{name}}}")
        for k in csv.values("K"):
            row = csv.row(K=k)
            table.row(
                row.num("K", "int"),
                row.num("q", "int"),
                row.num("q_reference", "int"),
                row.ci("F_B_minus_IND", "F_B_minus_IND_lower", "F_B_minus_IND_upper"),
                row.ci("A_B_minus_IND", "A_B_minus_IND_lower", "A_B_minus_IND_upper"),
            )
    return table


def tab_app_per_league(context: Context) -> Table:
    """CYL minus IND in F_B per training competition, test and validation."""
    test = Csv(context, MAIN, "test", "tableS2_competitions.csv")
    val = Csv(context, MAIN, "val", "tableS2_competitions.csv")
    table = Table([Col("text"), Col("text"), Col("ci"), Col("ci")])
    table.header("Competition", "Pair", Span(f"Test {NATS}"), Span(f"Validation {NATS}"))
    for competition in test.values("competition"):
        table.rule("midrule")
        for i, budget in enumerate(BUDGETS):
            t = test.row(competition=competition, budget=budget, family="CYL")
            v = val.row(competition=competition, budget=budget, family="CYL")
            if v.text("reference") != t.text("reference"):
                raise ValueError("test and validation rows compare different models")
            table.row(
                competition if i == 0 else None,
                t.text("model") + MINUS + t.text("reference"),
                t.ci("F_B_minus_IND", "F_B_minus_IND_lower", "F_B_minus_IND_upper"),
                v.ci("F_B_minus_IND", "F_B_minus_IND_lower", "F_B_minus_IND_upper"),
            )
    return table


def tab_app_seed_forecast(context: Context) -> Table:
    """CYL minus IND in F_B on validation for the four pairings of first and second fits."""
    path = "results/controls/seed_replicate.json"
    budgets = json.loads(context.path(*path.split("/")).read_text(encoding="utf-8"))["budgets"]
    keys = ("main_main", "main_replicate", "replicate_main", "replicate_replicate")
    table = Table([Col("text"), Col("text")] + [Col("num")] * 5)
    table.header(None, None, Span("CYL fit: first", 2), Span("CYL fit: second", 2), None)
    table.cmid(2, 3)
    table.cmid(4, 5)
    table.header(
        "Budget",
        "Pair",
        *[Span(stacked("IND fit:", w)) for w in ("first", "second") * 2],
        Span(stacked("Range of", "the four")),
    )
    table.rule("midrule")
    for budget in BUDGETS:
        pair = budgets[budget]["difference"].replace(" minus ", MINUS)
        cells = [json_num(context, path, ["budgets", budget, key], "dec4", True) for key in keys]
        rng = json_num(context, path, ["budgets", budget, "range_of_the_pairs"], "dec4", False)
        table.row(budget, pair, *cells, rng)
    return table


# ----- appendix: decision tasks ----------------------------------------------------------


def favors(ci: CI, higher_is_better: bool, other: str) -> str:
    """The side the interval favors: CYL, the other model, or neither (contains 0)."""
    assert isinstance(ci.lower, Num) and isinstance(ci.upper, Num)
    lower, upper = (lookup_decimal(part) for part in (ci.lower, ci.upper))
    if lower > 0:
        return "CYL" if higher_is_better else other
    if upper < 0:
        return other if higher_is_better else "CYL"
    return "neither"


_FRAMES: dict[str, pd.DataFrame] = {}


def lookup_decimal(num: Num) -> Decimal:
    """Full-precision value behind a printed number (for the side an interval favors)."""
    frame = _FRAMES[num.source]
    mask = pd.Series(True, index=frame.index)
    for column, value in num.locator["row"].items():
        mask &= frame[column] == value
    return Decimal(frame[mask].iloc[0][num.locator["column"]]) * Decimal(num.scale)


def remember(csv: Csv) -> Csv:
    _FRAMES[csv.source] = csv.frame
    return csv


SUMMARY_LABELS = {
    "F_B": ("$\\FB$",),
    "zone_ll": ("Zone", "log-loss"),
    "zone_top1": ("Zone top-$1$", "rate"),
    "endpoint": ("Predicted", "endpoint", "value, squared", "error (\\%)"),
    "full": ("Completion", "log-loss,", "full input"),
    "prepass": ("Completion", "log-loss,", "start +", "direction"),
    "start": ("Completion", "log-loss,", "start only"),
    "team0": ("Team log-loss,", "$\\nad=0$"),
    "team20": ("Team log-loss,", "$\\nad=20$"),
    "top1": ("Retrieval", "top-$1$ rate"),
}


def tab_app_summary(context: Context) -> Table:
    """CYL minus IND and CYL minus GMM4 (post hoc) across metrics, test, raw signs."""
    t1 = remember(Csv(context, MAIN, "test", "table1_budgets.csv"))
    p5 = remember(Csv(context, POSTHOC, "test", "phase5_cyl_minus_gmm4.csv"))
    zone = remember(Csv(context, DEST, "test", "paired_vs_reference.csv"))
    zone_g = remember(Csv(context, POSTHOC, "test", "destination_cyl_minus_gmm4.csv"))
    power = remember(Csv(context, DEST, "test", "endpoint_value_power.csv"))
    comp = remember(Csv(context, XPASS, "test", "paired_within_budget.csv"))
    comp_g = remember(Csv(context, POSTHOC, "test", "xpass_cyl_minus_gmm4.csv"))
    team = remember(Csv(context, SCOUT, "test", "paired.csv"))
    retr = remember(Csv(context, SCOUT, "retrieval", "test", "paired.csv"))
    cyl = {b: m for b, m in models_by_budget(t1) if m.startswith("CYL-")}
    table = Table(
        [Col("text"), Col("text"), Col("ci"), Col("text"), Col("ci"), Col("text")],
        gap="3pt",
        tight="1.7pt",
        width="\\linewidth",
        ci_gap="4pt",
    )
    table.header(None, None, Span("\\CYL $-$ \\IND", 2), Span("\\CYL $-$ \\GMMfour, post hoc", 2))
    table.cmid(2, 3)
    table.cmid(4, 5)
    # The heading "Budget" is wider than B1 to B4; it takes no width, so the space it would
    # take goes between the columns.
    table.header(
        "Metric", "\\rlap{Budget}", Span("Difference"), "Favors", Span("Difference"), "Favors"
    )

    def block(key: str, rows: list[tuple[str, CI | str, CI | str]], higher: bool) -> None:
        table.rule("midrule")
        lines = SUMMARY_LABELS[key]
        if len(lines) > len(rows):
            raise ValueError(f"the label of {key} has more lines than the block has rows")
        for i, (budget, vs_ind, vs_gmm) in enumerate(rows):
            cells: list[Cell] = [lines[i] if i < len(lines) else None, budget]
            for ci, other in ((vs_ind, "IND"), (vs_gmm, "GMM4")):
                if isinstance(ci, CI):
                    cells += [ci, favors(ci, higher, other)]
                else:
                    cells += [Span(ci, 2)]
            table.row(*cells)

    nc = "not computed"
    block(
        "F_B",
        [
            (
                b,
                t1.row(model=cyl[b]).ci(
                    "F_B_minus_IND", "F_B_minus_IND_lower", "F_B_minus_IND_upper"
                ),
                p5.row(passes="test", budget=b, metric="F_B").ci(
                    "mean_difference", "lower", "upper"
                ),
            )
            for b in BUDGETS
        ],
        True,
    )
    for key, metric, higher in (("zone_ll", "log_loss", False), ("zone_top1", "top1", True)):
        block(
            key,
            [
                (
                    b,
                    zone.row(model=cyl[b], metric=metric).ci("mean_difference", "lower", "upper"),
                    zone_g.row(budget=b, metric=metric).ci("mean_difference", "lower", "upper"),
                )
                for b in BUDGETS
            ],
            higher,
        )
    block(
        "endpoint",
        [
            (
                b,
                power.row(model=cyl[b], reference=t1.row(model=cyl[b]).text("reference")).ci(
                    "delta_mse_percent", "lower_percent", "upper_percent", "fixed1"
                ),
                nc,
            )
            for b in BUDGETS
        ],
        False,
    )
    for inp, _ in INPUTS:
        rows: list[tuple[str, CI | str, CI | str]] = []
        for b in BUDGETS:
            vs_ind = comp.row(model=cyl[b], input=inp, metric="log_loss").ci(
                "difference", "lower", "upper"
            )
            if b == "B4":
                rows.append((b, vs_ind, nc))
            else:
                rows.append(
                    (b, vs_ind, comp_g.row(input=inp, budget=b).ci("difference", "lower", "upper"))
                )
        block(inp, rows, False)
    for key, n in (("team0", "0"), ("team20", "20")):
        rows = [
            (
                b,
                team.row(
                    comparison="family minus the reference family at the same n and budget",
                    model=cyl[b],
                    n=n,
                ).ci("mean_difference", "lower", "upper"),
                nc,
            )
            for b in ("B3", "B4")
        ]
        block(key, rows, False)
    block(
        "top1",
        [
            (
                b,
                retr.row(
                    comparison="family minus the reference family of the same budget",
                    model=cyl[b],
                    metric="top1",
                ).ci("difference", "lower", "upper"),
                retr.row(
                    comparison="pair of two families at the same budget",
                    model=cyl[b],
                    metric="top1",
                ).ci("difference", "lower", "upper"),
            )
            for b in BUDGETS
        ],
        True,
    )
    return table


def tab_app_zone_levels(context: Context) -> Table:
    """Zone forecast levels of every forecaster on the sampled test passes."""
    metrics = Csv(context, DEST, "test", "metrics_all.csv")
    table = Table([Col("text"), Col("num"), Col("num")] + [Col("num")] * 5)
    table.header(
        "Forecaster",
        Span("$K$"),
        Span("$q$"),
        Span(stacked("Log-loss", NATS)),
        Span(stacked("Brier", "score")),
        Span(stacked("Top-$1$", "rate")),
        Span(stacked("Top-$5$", "rate")),
        Span(stacked("Top-label", "calibration", "error")),
    )
    table.rule("midrule")
    for model in models_of(metrics):
        row = metrics.row(model=model)
        if model in ("IND-4", "CYL-4", "HIERF-4", "HIERI-4", "GMM4-5"):
            table.rule("midrule")
        sizes: list[Cell] = (
            [row.num("K", "int"), row.num("q", "int")] if row.text("K") else [None, None]
        )
        table.row(
            label(model),
            *sizes,
            row.num("log_loss"),
            row.num("brier"),
            row.num("top1"),
            row.num("top5"),
            row.num("top_label_ece"),
        )
    return table


def tab_app_zone_vs_ind(context: Context) -> Table:
    """Zone forecast: family minus IND at the same budget, test and validation."""
    table = Table([Col("text"), Col("ci"), Col("ci"), Col("ci")], gap="5pt")
    table.header(
        "Model",
        Span(f"Log-loss {NATS}"),
        Span("Brier score ($\\times 10^{-3}$)"),
        Span("Top-$1$ rate"),
    )
    for split, name in SPLITS:
        csv = Csv(context, DEST, split, "paired_vs_reference.csv")
        table.rule("midrule")
        table.section(f"\\emph{{{name}}}: model $-$ \\IND at the same budget")
        for model in models_of(csv):
            table.row(
                model,
                csv.row(model=model, metric="log_loss").ci("mean_difference", "lower", "upper"),
                csv.row(model=model, metric="brier").ci(
                    "mean_difference", "lower", "upper", "sig2", "1000"
                ),
                csv.row(model=model, metric="top1").ci("mean_difference", "lower", "upper"),
            )
    return table


def tab_app_zone_vs_matrix(context: Context) -> Table:
    """Zone log-loss of every forecaster minus the zone transition matrix."""
    test = Csv(context, DEST, "test", "paired_vs_transition.csv")
    val = Csv(context, DEST, "val", "paired_vs_transition.csv")
    metrics = Csv(context, DEST, "test", "metrics_all.csv")
    table = Table([Col("text"), Col("num"), Col("ci"), Col("ci")])
    table.header("Forecaster", Span("$q$"), Span(f"Test {NATS}"), Span(f"Validation {NATS}"))
    table.rule("midrule")
    for model in models_of(test):
        q = metrics.row(model=model)
        if model in ("IND-4", "CYL-4", "HIERF-4", "HIERI-4", "GMM4-5"):
            table.rule("midrule")
        table.row(
            label(model),
            q.num("q", "int") if q.text("q") else None,
            test.row(model=model, metric="log_loss").ci("mean_difference", "lower", "upper"),
            val.row(model=model, metric="log_loss").ci("mean_difference", "lower", "upper"),
        )
    return table


def tab_app_zone_cyl_gmm4(context: Context) -> Table:
    """Zone forecast: CYL minus GMM4 (post hoc), test and validation."""
    table = Table([Col("text"), Col("text"), Col("ci"), Col("ci")])
    table.header("Budget", "Pair", Span(f"Log-loss {NATS}"), Span("Top-$1$ rate"))
    for split, name in SPLITS:
        csv = Csv(context, POSTHOC, split, "destination_cyl_minus_gmm4.csv")
        table.rule("midrule")
        table.section(f"\\emph{{{name}}}")
        for budget in BUDGETS:
            ll = csv.row(budget=budget, metric="log_loss")
            top = csv.row(budget=budget, metric="top1")
            table.row(
                budget,
                ll.text("model") + MINUS + ll.text("reference"),
                ll.ci("mean_difference", "lower", "upper"),
                top.ci("mean_difference", "lower", "upper"),
            )
    return table


def tab_app_endpoint_power(context: Context) -> Table:
    """Predicted endpoint value: size of the differences (post hoc), test and validation."""
    table = Table([Col("text"), Col("ci"), Col("num"), Col("num"), Col("num")], gap="8pt")
    table.header(
        "Comparison",
        Span(stacked("Difference in MSE", "(\\% of the second)")),
        Span(stacked("Mean squared", "difference (\\%)")),
        Span(stacked("Constant", "forecast (\\%)")),
        Span(stacked("Start-zone", "bound (\\%)")),
    )
    for split, name in SPLITS:
        csv = Csv(context, DEST, split, "endpoint_value_power.csv")
        table.rule("midrule")
        table.section(f"\\emph{{{name}}}")
        for _, cells in csv.frame.iterrows():
            row = csv.row(model=cells["model"], reference=cells["reference"])
            table.row(
                cells["model"] + MINUS + label(cells["reference"]).replace("Zone", "zone"),
                row.ci("delta_mse_percent", "lower_percent", "upper_percent", "fixed1"),
                row.num("forecast_msd_percent", "fixed1"),
                row.num("constant_mean_percent", "fixed1"),
                row.num("start_zone_bound_percent", "fixed1"),
            )
    return table


def tab_app_endpoint_outcome(context: Context) -> Table:
    """Squared error of the predicted endpoint value by outcome (post hoc), test."""
    csv = Csv(context, DEST, "test", "endpoint_value_by_outcome.csv")
    own = csv.frame[csv.frame["part"] == "forecaster"]
    subsets = ("all", "completed", "failed")
    table = Table([Col("text")] + [Col("num")] * 5)
    table.header(None, Span("Mean squared error", 3), Span("Share of the error (\\%)", 2))
    table.cmid(1, 3)
    table.cmid(4, 5)
    table.header(
        "Forecaster", *[Span(s) for s in ("All", "Completed", "Failed", "Completed", "Failed")]
    )
    table.rule("midrule")
    counts = {s: set(own[own["subset"] == s]["n_rows"]) for s in subsets}
    if any(len(v) != 1 for v in counts.values()):
        raise ValueError("the forecasters are scored on different passes")
    first = own["model"].iloc[0]
    # The counts are set as text (centred), so they do not set the decimal layout of the
    # error columns.
    table.row(
        "Passes",
        *[
            (csv.row(part="forecaster", model=first, subset=s).num("n_rows", "int"),)
            for s in subsets
        ],
        None,
        None,
    )
    table.rule("midrule")
    for model in list(dict.fromkeys(own["model"])):
        rows = {s: csv.row(part="forecaster", model=model, subset=s) for s in subsets}
        if model in ("IND-4", "CYL-4", "HIERF-4", "HIERI-4", "GMM4-5"):
            table.rule("midrule")
        table.row(
            label(model),
            *[rows[s].num("mse") for s in subsets],
            *[rows[s].num("share_of_squared_error", "fixed2", scale="100") for s in subsets[1:]],
        )
    return table


def math_names(text: str) -> str:
    """Quantity names of the inputs file in math."""
    for word, symbol in (
        ("s_x", "$s_x$"),
        ("s_y", "$s_y$"),
        ("theta", "$\\theta$"),
        ("ell", "$\\ell$"),
    ):
        text = re.sub(rf"\b{word}\b", lambda _, symbol=symbol: symbol, text)
    return text.replace(" = ", ": ").replace(">=", "$\\geq$")


def tab_app_inputs(context: Context) -> Table:
    """The three inputs of the completion forecast."""
    csv = Csv(context, XPASS, "inputs.csv")
    table = Table([Col("text"), Col("text"), Col("text", "c"), Col("text", "p{2.3in}")])
    table.header(
        "Input", "Quantities", stacked("Known before", "the pass"), "From the recorded end point"
    )
    table.rule("midrule")
    for inp, name in reversed(INPUTS):
        row = csv.row(input=inp)
        table.row(
            name[0].upper() + name[1:],
            math_names(row.text("quantities")),
            row.text("known_before_the_pass"),
            math_names(row.text("derived_from_recorded_end_point")),
        )
    return table


def tab_app_completion_levels(context: Context) -> Table:
    """Completion forecast levels on all test passes, by input."""
    files = {inp: Csv(context, XPASS, "test", f"metrics_{inp}.csv") for inp, _ in INPUTS}
    names = [Span(stacked(*INPUT_LINES[inp])) for inp, _ in INPUTS]
    table = Table([Col("text")] + [Col("num")] * 6, gap="10pt", tight="1.5pt")
    panels = (
        (("log_loss", f"Log-loss {NATS}"), ("auc", "Area under the ROC curve")),
        (("brier", "Brier score"), ("ece", "Calibration error")),
    )
    for index, panel in enumerate(panels):
        if index:
            table.rule("midrule")
        table.header(None, Span(panel[0][1], 3), Span(panel[1][1], 3))
        # Rules under the group headings only where sub-headings follow; else they would
        # sit on the midrule below.
        if index == 0:
            table.cmid(1, 3)
            table.cmid(4, 6)
            table.header("Forecaster", *names, *names)
        table.rule("midrule")
        for forecaster in models_of(files["full"], "forecaster"):
            cells = [
                files[inp].row(forecaster=forecaster).num(column)
                for column, _ in panel
                for inp, _ in INPUTS
            ]
            table.row(label(forecaster), *cells)
    return table


def tab_app_completion_vs_ind(context: Context) -> Table:
    """Completion log-loss: family minus IND at the same budget, by input."""
    files = {s: Csv(context, XPASS, s, "paired_within_budget.csv") for s, _ in SPLITS}
    table = Table([Col("text"), Col("ci"), Col("ci")], ci_gap="5pt")
    table.header("Model", Span(f"Test {NATS}"), Span(f"Validation {NATS}"))
    for inp, name in INPUTS:
        table.rule("midrule")
        table.section(f"\\emph{{{name[0].upper()}{name[1:]}}}: model $-$ \\IND at the same budget")
        for model in models_of(files["test"]):
            table.row(
                model,
                *[
                    files[s]
                    .row(model=model, input=inp, metric="log_loss")
                    .ci("difference", "lower", "upper")
                    for s, _ in SPLITS
                ],
            )
    return table


def tab_app_completion_refs(context: Context) -> Table:
    """Completion log-loss: each mixture minus gradient boosting, test and validation."""
    table = Table([Col("text"), Col("ci"), Col("ci"), Col("ci")], gap="8pt")
    table.header("Model", *[Span(f"{name[0].upper()}{name[1:]}") for _, name in INPUTS])
    for split, name in SPLITS:
        csv = Csv(context, XPASS, split, "paired_vs_references.csv")
        table.rule("midrule")
        table.section(f"\\emph{{{name}}}: model $-$ gradient boosting {NATS}")
        for model in models_of(csv):
            if model == "boosting":
                continue
            table.row(
                model,
                *[
                    csv.row(
                        comparison="forecaster minus a reference classifier",
                        model=model,
                        input=inp,
                        reference="boosting",
                        metric="log_loss",
                    ).ci("difference", "lower", "upper")
                    for inp, _ in INPUTS
                ],
            )
    return table


def tab_app_completion_cyl_gmm4(context: Context) -> Table:
    """Completion log-loss: CYL minus GMM4 (post hoc), B1 to B3."""
    table = Table([Col("text"), Col("ci"), Col("ci"), Col("ci")], gap="8pt")
    table.header("Budget", *[Span(f"{name[0].upper()}{name[1:]}") for _, name in INPUTS])
    for split, name in SPLITS:
        csv = Csv(context, POSTHOC, split, "xpass_cyl_minus_gmm4.csv")
        table.rule("midrule")
        table.section(f"\\emph{{{name}}}: \\CYL $-$ \\GMMfour at the same budget {NATS}")
        for budget in csv.values("budget"):
            rows = [csv.row(budget=budget, input=inp) for inp, _ in INPUTS]
            pairs = {(row.text("model"), row.text("reference")) for row in rows}
            if len(pairs) != 1:
                raise ValueError("the inputs of one budget compare different models")
            table.row(budget, *[row.ci("difference", "lower", "upper") for row in rows])
    return table


def tab_app_seeds(context: Context) -> Table:
    """Completion log-loss: the nine CYL minus IND gaps of three fits each (post hoc)."""
    table = Table(
        [Col("text"), Col("text"), Col("num"), Col("num"), Col("num"), Col("num"), Col("ci")],
        gap="7pt",
        ci_gap="5pt",
    )
    table.header(None, None, Span("Gap over the nine pairs", 4), Span("Main pair"))
    table.cmid(2, 5)
    table.cmid(6, 6)
    table.header(
        "Budget",
        "Input",
        Span("Smallest"),
        Span("Largest"),
        Span("$<0$"),
        Span("$>0$"),
        Span("Gap with interval"),
    )
    for split, name in SPLITS:
        csv = Csv(context, XPASS, split, "seed_spread.csv")
        table.rule("midrule")
        table.section(f"\\emph{{{name}}}: \\CYL $-$ \\IND {NATS}")
        for budget in BUDGETS:
            for i, (inp, inp_name) in enumerate(INPUTS):
                row = csv.row(budget=budget, input=inp)
                if row.text("n_gaps") != "9":
                    raise ValueError("a cell does not have nine gaps")
                table.row(
                    budget if i == 0 else None,
                    inp_name,
                    row.num("gap_min", sign=True),
                    row.num("gap_max", sign=True),
                    row.num("n_gaps_negative", "int"),
                    row.num("n_gaps_positive", "int"),
                    row.ci("main_gap", "main_lower", "main_upper"),
                )
    return table


POSITION_GROUPS = (
    ("all", "all", "All passes"),
    ("position group", "GK", "Goalkeepers"),
    ("position group", "DEF", "Defenders"),
    ("position group", "MID", "Midfielders"),
    ("position group", "FWD", "Forwards"),
)


def tab_app_positions(context: Context) -> Table:
    """Completion minus forecast per 100 passes by position group (post hoc)."""
    test = Csv(context, XPASS, "test", "players_calibration.csv")
    val = Csv(context, XPASS, "val", "players_calibration.csv")
    table = Table([Col("text"), Col("text"), Col("num"), Col("ci"), Col("num"), Col("ci")])
    table.header(None, None, Span("Test", 2), Span("Validation", 2))
    table.cmid(2, 3)
    table.cmid(4, 5)
    table.header(
        "Forecaster",
        "Group",
        Span("Passes"),
        Span("Gap per 100"),
        Span("Passes"),
        Span("Gap per 100"),
    )
    for forecaster in ("CYL-16", "IND-24", "boosting"):
        table.rule("midrule")
        for i, (grouping, group, name) in enumerate(POSITION_GROUPS):
            t = test.row(forecaster=forecaster, grouping=grouping, group=group)
            v = val.row(forecaster=forecaster, grouping=grouping, group=group)
            table.row(
                label(forecaster) if i == 0 else None,
                name,
                t.num("n", "int"),
                t.ci("gap_per_100", "lower", "upper", "fixed1"),
                v.num("n", "int"),
                v.ci("gap_per_100", "lower", "upper", "fixed1"),
            )
    return table


def tab_app_split_half(context: Context) -> Table:
    """Split-half reliability of completion above model expectation (post hoc)."""
    table = Table([Col("text"), Col("num")] + [Col("num")] * 4)
    table.header(None, None, Span("Correlation of the halves", 2), Span("Spearman-Brown", 2))
    table.cmid(2, 3)
    table.cmid(4, 5)
    table.header(
        "Scores",
        Span("Players"),
        Span("Pearson"),
        Span("Spearman"),
        Span("Pearson"),
        Span("Spearman"),
    )
    for split, name in SPLITS:
        csv = Csv(context, XPASS, split, "players_reliability.csv")
        table.rule("midrule")
        table.section(f"\\emph{{{name}}}")
        for forecaster in ("CYL-16", "IND-24", "boosting"):
            row = csv.row(forecaster=forecaster)
            table.row(
                label(forecaster),
                row.num("n_players", "int"),
                row.num("pearson"),
                row.num("spearman"),
                row.num("spearman_brown_pearson"),
                row.num("spearman_brown_spearman"),
            )
        row = csv.row(forecaster="CYL-16 vs boosting")
        table.row(
            "CYL-16 with boosting",
            row.num("n_players", "int"),
            None,
            row.num("spearman"),
            None,
            None,
        )
    return table


TEAM_FORECASTERS = (
    "IND-24",
    "CYL-16",
    "HIERF-16",
    "GMM4-19",
    "IND-48",
    "CYL-32",
    "HIERF-32",
    "GMM4-38",
    "team-matrix",
    "global-matrix",
)


def tab_app_team_levels(context: Context) -> Table:
    """Team forecast: zone log-loss and chosen shrinkage constant by n, test."""
    csv = Csv(context, SCOUT, "test", "levels.csv")
    ns = csv.values("n")
    table = Table([Col("text")] + [Col("num")] * len(ns))
    panels = ((f"Zone log-loss {NATS}", "log_loss", "dec4"), ("Chosen $\\tau$", "tau", "int"))
    for index, (title, column, rule) in enumerate(panels):
        if index:
            table.rule("midrule")
        table.header(None, Span(f"{title} with team weights from $\\nad$ matches", len(ns)))
        table.cmid(1, len(ns))
        table.header("Forecaster", *[Span(f"$\\nad={n}$") for n in ns])
        table.rule("midrule")
        for forecaster in TEAM_FORECASTERS:
            if forecaster == "global-matrix" and column == "tau":
                continue
            cells: list[Cell] = []
            for n in ns:
                rows = csv.frame[(csv.frame["forecaster"] == forecaster) & (csv.frame["n"] == n)]
                if rows.empty or rows.iloc[0][column] == "":
                    cells.append(None if column == "tau" or rows.empty else None)
                else:
                    cells.append(csv.row(forecaster=forecaster, n=n).num(column, rule))
            table.row(label(forecaster), *cells)
    return table


def tab_app_team_paired(context: Context) -> Table:
    """Team forecast: paired differences in zone log-loss, test and validation."""
    files = {s: Csv(context, SCOUT, s, "paired.csv") for s, _ in SPLITS}
    table = Table(
        [Col("text"), Col("num"), Col("ci"), Col("ci")],
        tight="1.5pt",
        ci_gap="5pt",
        same_format=True,
    )
    table.header("Forecaster", Span("$\\nad$"), Span(f"Test {NATS}"), Span(f"Validation {NATS}"))

    def rows(comparison: str, title: str, items: Sequence[tuple[str, str, str]]) -> None:
        table.rule("midrule")
        table.section(f"\\emph{{{title}}}")
        for model, n, name in items:
            got = [files[s].row(comparison=comparison, model=model, n=n) for s, _ in SPLITS]
            table.row(
                name,
                got[0].num("n", "int"),
                *[g.ci("mean_difference", "lower", "upper") for g in got],
            )

    gain = "forecaster at n minus itself at n = 0"
    rows(
        gain,
        "Forecaster at $\\nad$ minus itself at $\\nad=0$",
        [(m, "20", label(m)) for m in TEAM_FORECASTERS[:-1]],
    )
    family = "family minus the reference family at the same n and budget"
    rows(
        family,
        "\\CYL $-$ \\IND at the same $\\nad$ and budget",
        [
            (m, n, m + MINUS + files["test"].row(comparison=family, model=m, n=n).text("reference"))
            for m in ("CYL-16", "CYL-32")
            for n in ("0", "20")
        ],
    )
    rows(
        "mixture minus the team matrix at the same n",
        "Mixture $-$ team's own matrix at the same $\\nad$",
        [(m, n, m) for m in TEAM_FORECASTERS[:-2] for n in ("1", "2", "20")],
    )
    return table


def tab_app_retrieval_levels(context: Context) -> Table:
    """Player retrieval levels, test."""
    csv = Csv(context, SCOUT, "retrieval", "test", "retrieval.csv")
    table = Table([Col("text"), Col("num"), Col("num"), Col("ci"), Col("num")])
    table.header(
        "Vector",
        Span("$q$"),
        Span(stacked("Length", "(numbers)")),
        Span("Top-$1$ rate"),
        Span(stacked("Mean reciprocal", "rank")),
    )
    previous = None
    for _, cells in csv.frame.iterrows():
        if cells["block"] != previous:
            table.rule("midrule")
            previous = cells["block"]
        row = csv.row(block=cells["block"], row=cells["row"])
        table.row(
            label(cells["row"]),
            row.num("q", "int") if cells["q"] else None,
            row.num("dimension", "int"),
            row.ci("top1", "top1_lower", "top1_upper", sign=False)
            if cells["top1_lower"]
            else CI(row.num("top1")),
            row.num("mrr"),
        )
    return table


def tab_app_retrieval_paired(context: Context) -> Table:
    """Player retrieval top-1 rate: paired differences, test and validation.

    Rows are split and budget; each block sets three comparisons side by side. In the
    equal-K columns, K is the number of components of the CYL model of the budget.
    """
    files = {s: Csv(context, SCOUT, "retrieval", s, "paired.csv") for s, _ in SPLITS}
    budgets = Csv(context, MAIN, "test", "table1_budgets.csv")
    model = {(r["family"], r["budget"]): r["model"] for _, r in budgets.frame.iterrows()}
    same = "family minus the reference family of the same budget"
    pair = "pair of two families at the same budget"
    heat = "model minus the zone heat map"
    equal = "comparison family minus the reference family at equal K"

    def equal_k(budget: str, family: str) -> str:
        return f"{family}-{model[('CYL', budget)].split('-')[1]}"

    # (comparison, model of the budget, expected reference of the budget, header)
    Spec = tuple[str, Callable[[str], str], Callable[[str], str], str]
    blocks: list[list[Spec]] = [
        [
            (same, lambda b, f=f: model[(f, b)], lambda b: model[("IND", b)], f"\\{f} $-$ \\IND")
            for f in ("CYL", "HIERF", "HIERI")
        ],
        [
            (
                same,
                lambda b: model[("GMM4", b)],
                lambda b: model[("IND", b)],
                "\\GMMfour $-$ \\IND",
            ),
            (
                pair,
                lambda b: model[("CYL", b)],
                lambda b: model[("GMM4", b)],
                "\\CYL $-$ \\GMMfour",
            ),
            (
                equal,
                lambda b: equal_k(b, "CYL"),
                lambda b: equal_k(b, "IND"),
                "CYL-$K$ $-$ IND-$K$",
            ),
        ],
        [
            (heat, lambda b, f=f: model[(f, b)], lambda b: "heatmap", f"\\{f} $-$ heat map")
            for f in ("IND", "CYL", "HIERF")
        ],
        [
            (heat, lambda b, f=f: model[(f, b)], lambda b: "heatmap", f"{name} $-$ heat map")
            for f, name in (("HIERI", "\\HIERI"), ("GMM4", "\\GMMfour"))
        ]
        + [(heat, lambda b: equal_k(b, "IND"), lambda b: "heatmap", "IND-$K$ $-$ heat map")],
    ]
    # Twelve estimates with intervals in one row: in the body size they fill the line, so
    # the table is set one size smaller and the space left goes between the columns.
    table = Table(
        [Col("text"), Col("text")] + [Col("ci")] * 3,
        gap="3pt",
        width="\\linewidth",
        size="\\small",
    )
    used: set[tuple[str, str]] = set()
    for index, block in enumerate(blocks):
        if index:
            table.rule("midrule")
        table.header(None, None, *[Span(spec[3]) for spec in block])
        table.rule("midrule")
        for split, name in SPLITS:
            for i, budget in enumerate(BUDGETS):
                cells: list[Cell] = []
                for comparison, first, second, _ in block:
                    row = files[split].row(
                        comparison=comparison, model=first(budget), metric="top1"
                    )
                    if row.text("reference") != second(budget):
                        raise ValueError(
                            f"{comparison}: {first(budget)} is not paired with {second(budget)}"
                        )
                    used.add((comparison, first(budget)))
                    cells.append(row.ci("difference", "lower", "upper"))
                table.row(name if i == 0 else None, budget, *cells)
    for split, _ in SPLITS:
        top1 = files[split].frame[files[split].frame["metric"] == "top1"]
        every = set(zip(top1["comparison"], top1["model"], strict=True))
        if every != used:
            raise ValueError(f"{split}: the table does not hold every top-1 comparison")
    return table


# ----- registry --------------------------------------------------------------------------

BUILDERS: dict[str, Callable[[Context], Table]] = {
    "tab_data": tab_data,
    "tab_models": tab_models,
    "tab_forecast": tab_forecast,
    "tab_tools": tab_tools,
    "tab_app_params": tab_app_params,
    "tab_app_fits": tab_app_fits,
    "tab_app_offpitch": tab_app_offpitch,
    "tab_app_simulation": tab_app_simulation,
    "tab_app_label_shuffle": tab_app_label_shuffle,
    "tab_app_forecast_val": tab_app_forecast_val,
    "tab_app_cyl_gmm4": tab_app_cyl_gmm4,
    "tab_app_external": tab_app_external,
    "tab_app_equal_k": tab_app_equal_k,
    "tab_app_raw": tab_app_raw,
    "tab_app_per_league": tab_app_per_league,
    "tab_app_seed_forecast": tab_app_seed_forecast,
    "tab_app_summary": tab_app_summary,
    "tab_app_zone_levels": tab_app_zone_levels,
    "tab_app_zone_vs_ind": tab_app_zone_vs_ind,
    "tab_app_zone_vs_matrix": tab_app_zone_vs_matrix,
    "tab_app_zone_cyl_gmm4": tab_app_zone_cyl_gmm4,
    "tab_app_endpoint_power": tab_app_endpoint_power,
    "tab_app_endpoint_outcome": tab_app_endpoint_outcome,
    "tab_app_inputs": tab_app_inputs,
    "tab_app_completion_levels": tab_app_completion_levels,
    "tab_app_completion_vs_ind": tab_app_completion_vs_ind,
    "tab_app_completion_refs": tab_app_completion_refs,
    "tab_app_completion_cyl_gmm4": tab_app_completion_cyl_gmm4,
    "tab_app_seeds": tab_app_seeds,
    "tab_app_positions": tab_app_positions,
    "tab_app_split_half": tab_app_split_half,
    "tab_app_team_levels": tab_app_team_levels,
    "tab_app_team_paired": tab_app_team_paired,
    "tab_app_retrieval_levels": tab_app_retrieval_levels,
    "tab_app_retrieval_paired": tab_app_retrieval_paired,
}


def build_table(name: str, context: Context) -> tuple[str, list[Num]]:
    """The tabular of table ``name`` and the trace of its printed numbers, in order."""
    table = BUILDERS[name](context)
    tex = table.render()
    return tex, list(table.trace)


def _asset(name: str) -> Asset:
    return Asset(name, lambda context: build_table(name, context)[0])


TABLES: list[Asset] = [_asset(name) for name in BUILDERS]
