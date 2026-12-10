"""The tables of the paper: printed cells against the source cells, layout and text.

Each printed number is parsed back from the generated ``tabular`` and compared, in order,
with the trace of the builder. The source cell behind each traced number is read again
here from the committed file (plain pandas, ``json`` with the number text kept, a separate
markdown parser) and rounded again with exact fractions, a second implementation of the
rounding rules of ``cylmix.paper.tables``.
"""

import json
import math
import re
from fractions import Fraction
from pathlib import Path

import pandas as pd
import pytest

from cylmix.paper import Context
from cylmix.paper import tables as tab

ROOT = Path(__file__).resolve().parents[1]
CONTEXT = Context(root=ROOT)
OUT = ROOT / "paper" / "tables"

MAIN = ["tab_data", "tab_models", "tab_forecast", "tab_tools"]
APPENDIX = [
    "params", "fits", "offpitch", "simulation", "label_shuffle", "forecast_val", "cyl_gmm4",
    "external", "equal_k", "raw", "per_league", "seed_forecast", "summary", "zone_levels",
    "zone_vs_ind", "zone_vs_matrix", "zone_cyl_gmm4", "endpoint_power", "endpoint_outcome",
    "inputs", "completion_levels", "completion_vs_ind", "completion_refs",
    "completion_cyl_gmm4", "seeds", "positions", "split_half", "team_levels", "team_paired",
    "retrieval_levels", "retrieval_paired",
]  # fmt: skip
NAMES = MAIN + [f"tab_app_{name}" for name in APPENDIX]

NUMBER = r"[+-]?\d+(?:\.\d+)?(?:e[+-]?\d+)?"


@pytest.fixture(scope="module")
def built() -> dict[str, tuple[str, list[tab.Num]]]:
    return {name: tab.build_table(name, CONTEXT) for name in NAMES}


# ----- a second implementation of the rounding rules -------------------------------------


def source_decimals(text: str) -> int:
    match = re.fullmatch(r"[+-]?\d*(?:\.(\d*))?(?:[eE]([+-]?\d+))?", text)
    assert match is not None, text
    return max(0, len(match[1] or "") - int(match[2] or 0))


def magnitude(x: Fraction) -> int:
    """The exponent e with 10**e <= |x| < 10**(e + 1)."""
    x = abs(x)
    e = math.floor(math.log10(x))
    while Fraction(10) ** e > x:
        e -= 1
    while Fraction(10) ** (e + 1) <= x:
        e += 1
    return e


def round_away(x: Fraction, decimals: int) -> tuple[Fraction, str]:
    scaled = abs(x) * Fraction(10) ** decimals
    units = math.floor(scaled + Fraction(1, 2))
    value = (-1 if x < 0 else 1) * Fraction(units) / Fraction(10) ** decimals
    sign = "-" if x < 0 and units else ""
    if decimals == 0:
        return value, f"{sign}{units}"
    whole, part = divmod(units, 10**decimals)
    return value, f"{sign}{whole}.{part:0{decimals}d}"


def two_digits(x: Fraction, cap: int) -> tuple[Fraction, str]:
    """2 significant digits; when rounding carries into a new leading digit (0.996 to 1.00),
    the digits are counted from the new one (1.0)."""
    value, out = round_away(x, min(1 - magnitude(x), cap))
    if value != 0 and magnitude(value) > magnitude(x):
        value, out = round_away(x, min(1 - magnitude(value), cap))
    return value, out


def expected_text(text: str, rule: str, sign: bool, scale: str) -> str:
    text = text.replace(",", "").strip()
    factor = Fraction(scale)
    power = round(math.log10(factor))
    assert Fraction(10) ** power == factor
    x = Fraction(text) * factor
    cap = max(0, source_decimals(text) - power)
    if rule == "int":
        assert x.denominator == 1
        out = str(x.numerator)
    elif x == 0:
        out = "0"
    elif rule == "round0":
        out = round_away(x, 0)[1]
    elif rule in ("dec4", "sci"):
        if abs(x) < Fraction(1, 1000):
            value, out = two_digits(x, cap)
            if rule == "sci":
                e = magnitude(value)
                out = round_away(value / Fraction(10) ** e, 1)[1] + f"e{e}"
        else:
            out = round_away(x, min(4, cap))[1]
    elif rule == "sig2":
        out = two_digits(x, cap)[1]
    elif rule.startswith("fixed"):
        decimals = min(int(rule.removeprefix("fixed")), cap)
        value, out = round_away(x, decimals)
        while value == 0 and decimals < cap:
            decimals += 1
            value, out = round_away(x, decimals)
    else:
        raise AssertionError(f"unknown rule {rule}")
    return ("+" + out) if sign and x > 0 else out


def test_second_rounding_agrees_on_edge_cases() -> None:
    cases = [
        ("0.00005", "dec4", True, "1", "+0.00005"),
        ("0.000050", "dec4", True, "1", "+0.000050"),
        ("-0.012345", "dec4", True, "1", "-0.0123"),
        ("0.00012345", "dec4", True, "1", "+0.00012"),
        ("-0.000125", "dec4", False, "1", "-0.00013"),
        ("2.5", "round0", False, "1", "3"),
        ("-2.5", "round0", False, "1", "-3"),
        ("0.00000023", "sci", False, "1", "2.3e-7"),
        ("0.000449", "fixed1", False, "100", "0.04"),
        ("0.0", "dec4", True, "1", "0"),
        ("-0.00081234", "sig2", True, "1000", "-0.81"),
        # A carry into a new leading digit keeps 2 significant digits.
        ("-0.0009968705510519688", "sig2", True, "1000", "-1.0"),
        ("0.00996", "sig2", True, "1000", "+10"),
        ("0.000996", "dec4", True, "1", "+0.0010"),
        ("0.0000996", "sci", False, "1", "1.0e-4"),
        ("12", "dec4", False, "1", "12"),
    ]
    for text, rule, sign, scale, out in cases:
        assert expected_text(text, rule, sign, scale) == out, text
        assert tab.format_value(text, rule, sign, scale) == out, text


# ----- reading the sources again ---------------------------------------------------------


def csv_cell(source: str, where: dict[str, str], column: str) -> str:
    frame = pd.read_csv(ROOT / source, dtype=str, keep_default_na=False)
    for key, value in where.items():
        frame = frame[frame[key] == value]
    assert len(frame) == 1, (source, where)
    return str(frame.iloc[0][column])


def markdown_cell(source: str, heading: str, row: str, column: str) -> str:
    lines = (ROOT / source).read_text(encoding="utf-8").splitlines()
    at = lines.index(heading)
    block = []
    for line in lines[at + 1 :]:
        if line.startswith("## "):
            break
        if line.startswith("|"):
            block.append([c.strip() for c in line.strip().strip("|").split("|")])
    header = block[0]
    found = [cells for cells in block[2:] if cells[0] == row]
    assert len(found) == 1, (heading, row)
    return found[0][header.index(column)]


def json_cell(source: str, keys: list[str]) -> str:
    node = json.loads((ROOT / source).read_text(encoding="utf-8"), parse_float=str, parse_int=str)
    for key in keys:
        node = node[key]
    return str(node)


def expected(num: tab.Num) -> str:
    loc = num.locator
    if "heading" in loc:
        cell = markdown_cell(num.source, loc["heading"], loc["row"], loc["column"])
    elif "keys" in loc:
        cell = json_cell(num.source, loc["keys"])
    elif "q1_from" in loc:
        q = Fraction(csv_cell(num.source, loc["row"], "q"))
        k = Fraction(csv_cell(num.source, loc["row"], "K"))
        value = (q - (k - 1)) / k
        assert value.denominator == 1
        return str(value.numerator)
    elif "cells_from" in loc:
        zones = int(csv_cell(num.source, loc["row"], loc["column"]))
        return str(zones * (zones - 1))
    else:
        cell = csv_cell(num.source, loc["row"], loc["column"])
    return expected_text(cell, num.rule, num.sign, num.scale)


# ----- reading the printed table back ----------------------------------------------------


ROW_END = re.compile(r" \\\\(\[-(\d+(?:\.\d+)?)pt\])?$")


OPEN = re.compile(r"(?:\\small)?\\begin\{(tabular\*?)\}(\{\\linewidth\})?\{")


def environment(tex: str) -> str:
    """``tabular``, or ``tabular*`` (to the line width) for a table that fills the line.

    A table may start with a size switch (``\\small``).
    """
    match = OPEN.match(tex)
    assert match is not None and (match[1] == "tabular*") == bool(match[2]), tex[:60]
    return match[1]


def body_rows(tex: str) -> list[str]:
    lines = tex.strip().splitlines()
    env = environment(tex)
    assert lines[-1] == f"\\end{{{env}}}"
    assert lines[1] == "\\toprule" and lines[-2] == "\\bottomrule"
    return [line for line in lines[2:-2] if ROW_END.search(line)]


def cells_of(row: str) -> list[str]:
    match = ROW_END.search(row)
    assert match is not None, row
    return row[: match.start()].split(" & ")


def printed_numbers(tex: str) -> list[str]:
    out = []
    for row in body_rows(tex):
        for cell in cells_of(row):
            found = re.findall(r"\\num\{([^}]*)\}", cell)
            if found:
                out += found
            elif re.fullmatch(NUMBER, cell.strip()):
                out.append(cell.strip())
    return out


def skip_group(spec: str, at: int) -> int:
    """Index after the balanced brace group that starts at ``spec[at]``."""
    assert spec[at] == "{"
    depth = 0
    for i in range(at, len(spec)):
        depth += {"{": 1, "}": -1}.get(spec[i], 0)
        if depth == 0:
            return i + 1
    raise AssertionError(spec)


def column_count(spec: str) -> int:
    count, at = 0, 0
    while at < len(spec):
        char = spec[at]
        if char in "@>":
            at = skip_group(spec, at + 1)
        elif char == "S":
            count += 1
            at += 1
            if at < len(spec) and spec[at] == "[":
                at = spec.index("]", at) + 1
        elif char == "p":
            count += 1
            at = skip_group(spec, at + 1)
        elif char in "lcr":
            count += 1
            at += 1
        else:
            raise AssertionError(f"column type {char!r} in {spec}")
    return count


def preamble(tex: str) -> str:
    first = tex.splitlines()[0]
    start = OPEN.match(first).end() - 1
    return first[start + 1 : skip_group(first, start) - 1]


def without_math(text: str) -> str:
    return re.sub(r"\$[^$]*\$", "", text)


# ----- tests -----------------------------------------------------------------------------


def test_registry_holds_every_table() -> None:
    assert [asset.name for asset in tab.TABLES] == NAMES
    assert not any(asset.needs_data for asset in tab.TABLES)
    assert sorted(p.stem for p in OUT.glob("tab_*.tex")) == sorted(NAMES)


@pytest.mark.parametrize("name", NAMES)
def test_file_is_the_built_table(name: str, built: dict) -> None:
    assert (OUT / f"{name}.tex").read_text(encoding="ascii") == built[name][0]


@pytest.mark.parametrize("name", NAMES)
def test_printed_numbers_are_the_traced_numbers(name: str, built: dict) -> None:
    tex, trace = built[name]
    assert trace or name == "tab_app_inputs", name
    assert printed_numbers(tex) == [num.text for num in trace]


@pytest.mark.parametrize("name", NAMES)
def test_traced_numbers_match_the_source_cells(name: str, built: dict) -> None:
    _, trace = built[name]
    for num in trace:
        assert not num.source.startswith(("lab", "/")), num.source
        assert num.text == expected(num), (num.source, num.locator, num.rule)


@pytest.mark.parametrize("name", NAMES)
def test_layout(name: str, built: dict) -> None:
    tex = built[name][0]
    assert tex.isascii()
    lines = tex.splitlines()
    # Nested tabulars only stack the lines of one header cell.
    outer = environment(tex) == "tabular"
    assert sum(bool(OPEN.match(line)) for line in lines) == 1
    assert tex.count("\\begin{tabular}") == tex.count("\\end{tabular}")
    stacked = tex.count("\\begin{tabular}[b]{@{}c@{}}") + tex.count("\\begin{tabular}{@{}c@{}}")
    assert stacked == tex.count("\\begin{tabular}") - outer
    for banned in ("\\caption", "\\label", "\\begin{table}", "\\input", "\\hline", "|"):
        assert banned not in tex, banned
    spec = preamble(tex)
    assert spec.startswith("@{}") and spec.endswith("@{}")
    columns = column_count(spec)
    for row in body_rows(tex):
        width = 0
        for cell in cells_of(row):
            span = re.match(r"\\multicolumn\{(\d+)\}", cell)
            width += int(span[1]) if span else 1
        assert width == columns, row
    for line in tex.splitlines():
        for first, last in re.findall(r"\\cmidrule(?:\([lr]+\))?\{(\d+)-(\d+)\}", line):
            assert 1 <= int(first) <= int(last) <= columns


@pytest.mark.parametrize("name", NAMES)
def test_paper_names_only(name: str, built: dict) -> None:
    tex = built[name][0]
    text = without_math(tex)
    assert "_" not in text
    for raw in ("prepass", "xt_", "metrics", "log_loss", "minus_IND", "csv", "results/"):
        assert raw not in tex, raw


def test_no_player_names(built: dict) -> None:
    names: set[str] = set()
    for split in ("test", "val"):
        for file in ("players_top10.csv", "face_validity.csv"):
            path = ROOT / "results" / "tables" / "xpass" / split / file
            if path.exists():
                names |= set(pd.read_csv(path, dtype=str)["player"].dropna())
    assert names
    for tex, _ in built.values():
        assert not [player for player in names if player in tex]


def test_estimates_and_intervals_have_one_layout(built: dict) -> None:
    for name, (tex, _) in built.items():
        for interval in re.findall(r"\[[^\]]*\\num[^\]]*\]", tex):
            assert re.fullmatch(rf"\[\\num\{{{NUMBER}\}},\\,\\num\{{{NUMBER}\}}\]", interval), (
                name,
                interval,
            )
        assert "S[table-format=" in tex or name == "tab_app_inputs", name


def test_zero_is_printed_only_for_an_exact_zero(built: dict) -> None:
    for name, (_, trace) in built.items():
        for num in trace:
            if num.text == "0" and num.rule != "int":
                assert Fraction(expected_source_cell(num)) == 0, (name, num.locator)


def expected_source_cell(num: tab.Num) -> str:
    return csv_cell(num.source, num.locator["row"], num.locator["column"])


RETRIEVAL = "results/tables/scouting/retrieval/{}/paired.csv"


def test_retrieval_table_holds_every_top1_comparison_once(built: dict) -> None:
    tex, trace = built["tab_app_retrieval_paired"]
    got = [
        (
            num.source,
            num.locator["row"]["comparison"],
            num.locator["row"]["model"],
            num.locator["column"],
        )
        for num in trace
    ]
    want = []
    zeros = 0
    for split in ("test", "val"):
        frame = pd.read_csv(ROOT / RETRIEVAL.format(split), dtype=str)
        frame = frame[frame["metric"] == "top1"]
        assert len(frame) == 48
        for _, row in frame.iterrows():
            for column in ("difference", "lower", "upper"):
                want.append((RETRIEVAL.format(split), row["comparison"], row["model"], column))
                zeros += Fraction(row[column]) == 0
    assert sorted(got) == sorted(want)
    assert len(set(got)) == len(got)
    assert sum(text == "0" for text in printed_numbers(tex)) == zeros >= 2


def test_row_spacing_is_only_reduced_a_little(built: dict) -> None:
    tight = set()
    for name, (tex, _) in built.items():
        for row in body_rows(tex):
            skip = ROW_END.search(row)[2]
            if skip is not None:
                assert float(skip) <= 2
                tight.add(name)
    assert tight == {"tab_app_summary", "tab_app_team_paired", "tab_app_completion_levels"}


def test_summary_sides_follow_the_intervals(built: dict) -> None:
    tex = built["tab_app_summary"][0]
    # First label line of each metric block: is a higher value better?
    higher = {
        "$\\FB$": True,
        "Zone": False,
        "Zone top-$1$": True,
        "Predicted": False,
        "Completion": False,
        "Team log-loss,": False,
        "Retrieval": True,
    }
    block_higher = None
    checked = 0
    for row in body_rows(tex):
        cells = cells_of(row)
        if len(cells) < 4 or not re.fullmatch(r"B\d", cells[1].strip()):
            continue
        if cells[0].strip() in higher:
            block_higher = higher[cells[0].strip()]
        assert block_higher is not None
        rest = cells[2:]
        for other in ("IND", "GMM4"):
            if rest[0].startswith("\\multicolumn"):
                rest = rest[1:]
                continue
            interval, side = rest[1], rest[2].strip()
            lower, upper = (Fraction(v) for v in re.findall(r"\\num\{([^}]*)\}", interval))
            if lower > 0:
                want = "CYL" if block_higher else other
            elif upper < 0:
                want = other if block_higher else "CYL"
            else:
                want = "neither"
            assert side == want, row
            checked += 1
            rest = rest[3:]
    assert checked >= 50


def test_tool_sizes_match_the_metrics_files(built: dict) -> None:
    _, trace = built["tab_tools"]
    sizes = [num for num in trace if num.locator.get("column") == "reference_size"]
    assert len(sizes) == 3
    for num in sizes:
        where = num.locator["row"]
        metrics = pd.read_csv(
            ROOT / "results/tables/xpass/test" / f"metrics_{where['input']}.csv", dtype=str
        )
        match = metrics[
            (metrics["kind"] == "reference") & (metrics["forecaster"] == where["reference"])
        ]
        assert match["size"].tolist() == [num.text]


def test_q1_matches_the_parameter_count(built: dict) -> None:
    # Counted by hand from the densities: mean, covariance and the direction terms.
    counts = {"IND": 11, "CYL": 17, "HIERF": 17, "HIERI": 17, "GMM4": 14}
    for name in ("tab_models", "tab_app_params"):
        found = {}
        for num in built[name][1]:
            if num.rule == "q1":
                family = (
                    re.match(r"[A-Z]+\d?(?=-)|[A-Z]+\d?$", num.locator["row"].get("model", ""))
                    or None
                )
                key = num.locator["row"].get("family") or (family[0] if family else None)
                found[key] = int(num.text)
        assert found == counts, (name, found)


@pytest.mark.parametrize(
    "name", ["tab_tools", "tab_app_summary", "tab_app_team_paired", "tab_app_team_levels"]
)
def test_recent_matches_are_printed_with_the_paper_macro(built: dict, name: str) -> None:
    tex = built[name][0]
    assert "$\\nad" in tex
    assert not re.search(r"\$n\b", tex)
    assert "\\newcommand{\\nad}" in (ROOT / "paper" / "macros.tex").read_text()
