"""Tables of the team forecast with few matches (SPEC section 7.4 (a), amendment 10).

Built from the per-pass zone log-loss of the stage ``forecast`` and the tau of the
stage ``choose-tau``:

- ``levels``: zone log-loss of each forecaster at each n with its chosen tau (n = 0 is
  the frozen model; for the team matrix it is the global matrix), with the interval of
  the level;
- ``paired``: paired differences "model minus reference": each family minus the
  reference family at the same n and budget, each mixture minus the team matrix at the
  same n, each forecaster at n minus itself at n = 0, each forecaster minus the global
  matrix;
- ``levels_long_grid`` and ``paired_long_grid``: the same with tau chosen on the longer
  grid, so that a choice on the edge of the primary grid can be read;
- ``iterated``: iterated weights against one-step weights at the primary budget;
- ``seed_sensitivity`` (validation only): CYL minus IND for the four pairings of the
  main and the second fits, with the range, and a mark for a second fit that is the
  solution of the main fit again;
- ``mechanism`` (validation only, never a result): weights and team matrices learned
  from the scored validation matches themselves, against the honest run.

Every interval is the match bootstrap of SPEC section 6 (``cylmix.stats``). All tables
of one split use the same seed keys, so they share the resampled matches. The log-loss
is a loss: a negative difference favours the model.
"""

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cylmix.decision.destination import StageError, write_json
from cylmix.decision.destination_tables import favours
from cylmix.decision.scouting_eval import (
    GLOBAL_MATRIX,
    ITERATED,
    LONG,
    MAIN_FIT,
    MODEL,
    OWN,
    PRIMARY,
    SECOND_FIT,
    SELF,
    STEP,
    Forecaster,
    Job,
    Scored,
    choose_taus,
    column,
    load_scored,
    read_adapt,
    read_taus,
)
from cylmix.main_report import EMPTY_CELL, tex_count, tex_number, tex_tabular, tex_text
from cylmix.main_tables import interval_position
from cylmix.stats import bootstrap_mean_difference

LOG_LOSS = "log_loss"
VS_FAMILY = "family minus the reference family at the same n and budget"
VS_TEAM_MATRIX = "mixture minus the team matrix at the same n"
VS_OWN = "forecaster at n minus itself at n = 0"
VS_GLOBAL = "forecaster minus the global matrix"
LEVEL_COLUMNS: list[str] = [
    "grid",
    "forecaster",
    "kind",
    "budget",
    "family",
    "K",
    "n",
    "tau",
    "tau_on_edge",
    "log_loss",
    "lower",
    "upper",
    "n_below_floor",
    "n_passes",
    "n_matches",
]
PAIRED_COLUMNS: list[str] = [
    "grid",
    "comparison",
    "budget",
    "n",
    "model",
    "reference",
    "tau_model",
    "tau_reference",
    "mean_model",
    "mean_reference",
    "mean_difference",
    "lower",
    "upper",
    "interval",
    "favours",
    "n_passes",
    "n_matches",
]
ITERATED_COLUMNS: list[str] = [
    "grid",
    "model",
    "n",
    "tau_step",
    "log_loss_step",
    "tau_iterated",
    "tau_iterated_on_edge",
    "log_loss_iterated",
    "mean_difference",
    "lower",
    "upper",
    "interval",
    "max_rounds",
    "n_teams_not_converged",
]
SEED_COLUMNS: list[str] = [
    "budget",
    "n",
    "ind_fit",
    "cyl_fit",
    "model",
    "reference",
    "tau_model",
    "tau_reference",
    "mean_model",
    "mean_reference",
    "mean_difference",
    "lower",
    "upper",
    "interval",
    "range_low",
    "range_high",
    "n_passes",
    "n_matches",
    "same_as_main",
]
# Two fits are taken as the same solution when their n = 0 log-loss differs by at most
# this on every pass. Other labels of the components do not change the zone forecast.
SAME_FIT_TOLERANCE = 1.0e-6
MECHANISM_PAIRS: tuple[tuple[str, str, str], ...] = (
    ("self_minus_honest", "self", "honest"),
    ("honest_minus_n0", "honest", "n0"),
    ("self_minus_n0", "self", "n0"),
)
MECHANISM_COLUMNS: list[str] = [
    "forecaster",
    "budget",
    "tau",
    "n_honest",
    "log_loss_n0",
    "log_loss_honest",
    "log_loss_self",
    *(f"{name}{suffix}" for name, _, _ in MECHANISM_PAIRS for suffix in ("", "_lower", "_upper")),
    "n_passes",
    "n_matches",
]


@dataclass(frozen=True)
class Cell:
    """The per-pass log-loss of one forecaster at one n, with its tau (None at n = 0)."""

    name: str
    values: np.ndarray
    tau: float | None = None
    on_edge: bool | None = None


@dataclass(frozen=True)
class Curves:
    """The n-curves of the forecasters: per-pass values with the chosen tau of one grid.

    ``chosen[label][kind][n]`` holds the tau of each grid (``scouting_eval.choose_taus``).
    """

    scored: Scored
    chosen: Mapping[str, Any]
    grid: str

    def at(self, forecaster: Forecaster, n: int, kind: str = STEP) -> Cell:
        """The cell of ``forecaster`` at ``n``; n = 0 is the column without adaptation."""
        values = self.scored.values[forecaster.label]
        name = _shown(forecaster)
        if n == 0:
            return Cell(name, values[OWN].to_numpy())
        entry = self.chosen[forecaster.label][kind][str(n)]
        tau = float(entry[self.grid])
        return Cell(
            name, values[column(kind, n, tau)].to_numpy(), tau, bool(entry[f"{self.grid}_on_edge"])
        )

    def global_matrix(self, matrix: Forecaster) -> Cell:
        """The global matrix: the team matrix without adaptation."""
        return Cell(GLOBAL_MATRIX, self.scored.values[matrix.label][OWN].to_numpy())


def _shown(forecaster: Forecaster) -> str:
    """Name of a forecaster in a table: a second fit is marked."""
    return (
        f"{forecaster.name} ({SECOND_FIT} fit)" if forecaster.fit == SECOND_FIT else forecaster.name
    )


def bootstrap_settings(job: Job, split: str) -> dict[str, Any]:
    """Seed and size of the match bootstrap of ``split``."""
    if split not in job.controls.seed_keys:
        raise StageError(f"the split {split} has no bootstrap seed key in the config")
    return {
        "master_seed": job.master_seed,
        "seed_keys": (job.controls.seed_keys[split],),
        "n_resamples": int(job.bootstrap["n_resamples"]),
        "level": float(job.bootstrap["interval_level"]),
    }


def _interval(scored: Scored, values: np.ndarray, bootstrap: Mapping[str, Any]) -> Any:
    return bootstrap_mean_difference(
        values,
        scored.ids["match_id"].to_numpy(),
        scored.ids["competition_id"].to_numpy(),
        **bootstrap,
    )


def difference(
    scored: Scored, model: Cell, reference: Cell, bootstrap: Mapping[str, Any]
) -> dict[str, Any]:
    """Mean of "model minus reference" with its match-bootstrap interval."""
    interval = _interval(scored, model.values - reference.values, bootstrap)
    return {
        "model": model.name,
        "reference": reference.name,
        "tau_model": model.tau,
        "tau_reference": reference.tau,
        "mean_model": float(model.values.mean()),
        "mean_reference": float(reference.values.mean()),
        "mean_difference": interval.mean_difference,
        "lower": interval.lower,
        "upper": interval.upper,
        "interval": interval_position(interval.lower, interval.upper),
        "favours": favours(LOG_LOSS, interval.lower, interval.upper),
        "n_passes": interval.n_passes,
        "n_matches": interval.n_matches,
    }


# ----- levels and paired differences ---------------------------------------------------


def level_table(job: Job, curves: Curves, bootstrap: Mapping[str, Any]) -> pd.DataFrame:
    """Zone log-loss of each forecaster at each n, with the interval of the level."""
    scored = curves.scored
    rows = []

    def add(forecaster: Forecaster, cell: Cell, n: int, below: int) -> None:
        interval = _interval(scored, cell.values, bootstrap)
        rows.append(
            {
                "grid": curves.grid,
                "forecaster": cell.name,
                "kind": forecaster.kind,
                "budget": forecaster.budget,
                "family": forecaster.family,
                "K": forecaster.K,
                "n": n,
                "tau": cell.tau,
                "tau_on_edge": cell.on_edge,
                "log_loss": interval.mean_difference,
                "lower": interval.lower,
                "upper": interval.upper,
                "n_below_floor": below,
                "n_passes": interval.n_passes,
                "n_matches": interval.n_matches,
            }
        )

    for forecaster in job.forecasters():
        floored = scored.records[forecaster.label]["n_below_floor"]
        for n in (0, *job.controls.n_values):
            cell = curves.at(forecaster, n)
            name = OWN if n == 0 else column(STEP, n, cell.tau)
            add(forecaster, cell, n, int(floored[name]))
    matrix = job.matrix()
    add(
        matrix,
        curves.global_matrix(matrix),
        0,
        int(scored.records[matrix.label]["n_below_floor"][OWN]),
    )
    table = pd.DataFrame(rows, columns=LEVEL_COLUMNS)
    return table.astype({"K": "Int64"})


def paired_table(job: Job, curves: Curves, bootstrap: Mapping[str, Any]) -> pd.DataFrame:
    """The paired differences of SPEC section 7.4, "Intervals of (a)"."""
    controls = job.controls
    scored = curves.scored
    models, matrix = job.models(), job.matrix()
    reference = {m.budget: m for m in models if m.family == controls.reference_family}
    every_n = (0, *controls.n_values)
    rows = []

    def add(comparison: str, budget: str | None, n: int, model: Cell, other: Cell) -> None:
        rows.append(
            {
                "grid": curves.grid,
                "comparison": comparison,
                "budget": budget,
                "n": n,
                **difference(scored, model, other, bootstrap),
            }
        )

    for model in models:
        if model.family == controls.reference_family:
            continue
        for n in every_n:
            add(
                VS_FAMILY,
                model.budget,
                n,
                curves.at(model, n),
                curves.at(reference[model.budget], n),
            )
    for model in models:
        for n in controls.n_values:
            add(VS_TEAM_MATRIX, model.budget, n, curves.at(model, n), curves.at(matrix, n))
    for forecaster in (*models, matrix):
        for n in controls.n_values:
            add(VS_OWN, forecaster.budget, n, curves.at(forecaster, n), curves.at(forecaster, 0))
    for forecaster in (*models, matrix):
        for n in every_n if forecaster.kind == MODEL else controls.n_values:
            add(
                VS_GLOBAL,
                forecaster.budget,
                n,
                curves.at(forecaster, n),
                curves.global_matrix(matrix),
            )
    return pd.DataFrame(rows, columns=PAIRED_COLUMNS)


def iterated_table(
    job: Job, scored: Scored, chosen: Mapping[str, Any], bootstrap: Mapping[str, Any]
) -> pd.DataFrame:
    """Iterated weights against one-step weights, each with its own chosen tau."""
    controls = job.controls
    taus = list(controls.tau_long)
    rows = []
    for grid in (PRIMARY, LONG):
        curves = Curves(scored, chosen, grid)
        for model in job.models():
            if model.budget != controls.iterated_budget:
                continue
            adapt = read_adapt(job, model)
            for i, n in enumerate(controls.n_values):
                step, iterated = curves.at(model, n), curves.at(model, n, ITERATED)
                result = difference(scored, iterated, step, bootstrap)
                j = taus.index(iterated.tau)
                rows.append(
                    {
                        "grid": grid,
                        "model": model.name,
                        "n": n,
                        "tau_step": step.tau,
                        "log_loss_step": result["mean_reference"],
                        "tau_iterated": iterated.tau,
                        "tau_iterated_on_edge": iterated.on_edge,
                        "log_loss_iterated": result["mean_model"],
                        "mean_difference": result["mean_difference"],
                        "lower": result["lower"],
                        "upper": result["upper"],
                        "interval": result["interval"],
                        "max_rounds": int(adapt["rounds"][i, :, j].max()),
                        "n_teams_not_converged": int((~adapt["converged"][i, :, j]).sum()),
                    }
                )
    return pd.DataFrame(rows, columns=ITERATED_COLUMNS)


# ----- LaTeX ---------------------------------------------------------------------------


def _interval_cell(mean: float, lower: float, upper: float, decimals: int) -> str:
    cells = [tex_number(value, decimals) for value in (mean, lower, upper)]
    return f"{cells[0]} [{cells[1]}, {cells[2]}]"


def _tau_cell(tau: Any) -> str:
    return EMPTY_CELL if tau is None or pd.isna(tau) else tex_count(tau)


def _grid_text(grid: Sequence[float]) -> str:
    return "{" + ", ".join(f"{tau:g}" for tau in grid) + "}"


def _n_header(every_n: Sequence[int]) -> list[str]:
    return [f"$n = {n}$" for n in every_n]


def levels_latex(table: pd.DataFrame, decimals: int, notes: Sequence[str]) -> str:
    """The levels as a ``booktabs`` tabular: one row per forecaster, one column per n."""
    every_n = sorted(table["n"].unique())
    groups = []
    keys = table["budget"].fillna("")
    for _, rows in table.groupby(keys, sort=False):
        group = []
        for name, cells in rows.groupby("forecaster", sort=False):
            by_n = cells.set_index("n")
            line = [tex_text("" if pd.isna(cells["budget"].iloc[0]) else cells["budget"].iloc[0])]
            line.append(tex_text(name))
            for n in every_n:
                if n not in by_n.index:
                    line.append(EMPTY_CELL)
                    continue
                cell = tex_number(by_n.loc[n, "log_loss"], decimals)
                tau = by_n.loc[n, "tau"]
                line.append(cell if pd.isna(tau) else f"{cell} ({tex_count(tau)})")
            group.append(line)
        groups.append(group)
    header = ["Budget", "Forecaster", *_n_header(every_n)]
    return tex_tabular("ll" + "r" * len(every_n), header, groups, notes)


def paired_latex(table: pd.DataFrame, decimals: int, notes: Sequence[str]) -> str:
    """Paired differences as ``mean [lower, upper]`` cells, one column per n."""
    every_n = sorted(table["n"].unique())
    groups = []
    for _, rows in table.groupby("comparison", sort=False):
        group = []
        for (model, reference), cells in rows.groupby(["model", "reference"], sort=False):
            by_n = cells.set_index("n")
            line = [tex_text(model), tex_text(reference)]
            for n in every_n:
                if n not in by_n.index:
                    line.append(EMPTY_CELL)
                    continue
                row = by_n.loc[n]
                line.append(
                    _interval_cell(row["mean_difference"], row["lower"], row["upper"], decimals)
                )
            group.append(line)
        groups.append(group)
    header = ["Model", "Reference", *_n_header(every_n)]
    return tex_tabular("ll" + "r" * len(every_n), header, groups, notes)


def iterated_latex(table: pd.DataFrame, decimals: int, small: int, notes: Sequence[str]) -> str:
    """Iterated against one-step weights; the rows of the primary grid."""
    header = ["Model", "$n$", "$\\tau$ one step", "one step", "$\\tau$ iterated", "iterated"]
    header += ["$\\Delta$ iterated $-$ one step", "rounds", "not converged"]
    groups = []
    for _, rows in table[table["grid"] == PRIMARY].groupby("model", sort=False):
        groups.append(
            [
                [
                    tex_text(row["model"]),
                    tex_count(row["n"]),
                    _tau_cell(row["tau_step"]),
                    tex_number(row["log_loss_step"], decimals),
                    _tau_cell(row["tau_iterated"]),
                    tex_number(row["log_loss_iterated"], decimals),
                    _interval_cell(row["mean_difference"], row["lower"], row["upper"], small),
                    tex_count(row["max_rounds"]),
                    tex_count(row["n_teams_not_converged"]),
                ]
                for _, row in rows.iterrows()
            ]
        )
    return tex_tabular("lr" + "r" * (len(header) - 2), header, groups, notes)


def seed_latex(table: pd.DataFrame, decimals: int, notes: Sequence[str]) -> str:
    """CYL minus IND for the pairings of fits: one row per pairing, one column per n."""
    every_n = sorted(table["n"].unique())
    groups = []
    for budget, rows in table.groupby("budget", sort=False):
        group = []
        for (ind_fit, cyl_fit), cells in rows.groupby(["ind_fit", "cyl_fit"], sort=False):
            by_n = cells.set_index("n")
            line = [tex_text(budget), tex_text(f"IND {ind_fit}, CYL {cyl_fit}")]
            line += [
                _interval_cell(
                    by_n.loc[n, "mean_difference"],
                    by_n.loc[n, "lower"],
                    by_n.loc[n, "upper"],
                    decimals,
                )
                for n in every_n
            ]
            group.append(line)
        by_n = rows.drop_duplicates("n").set_index("n")
        line = [tex_text(budget), "range of the means"]
        line += [
            f"[{tex_number(by_n.loc[n, 'range_low'], decimals)}, "
            f"{tex_number(by_n.loc[n, 'range_high'], decimals)}]"
            for n in every_n
        ]
        group.append(line)
        groups.append(group)
    header = ["Budget", "Fits", *_n_header(every_n)]
    return tex_tabular("ll" + "r" * len(every_n), header, groups, notes)


def mechanism_latex(table: pd.DataFrame, decimals: int, small: int, notes: Sequence[str]) -> str:
    header = ["Forecaster", "$n = 0$", "honest", "self"]
    header += ["self $-$ honest", "honest $-$ ($n = 0$)", "self $-$ ($n = 0$)"]
    groups = []
    for _, rows in table.groupby(table["budget"].fillna(""), sort=False):
        groups.append(
            [
                [
                    tex_text(row["forecaster"]),
                    *(
                        tex_number(row[f"log_loss_{name}"], decimals)
                        for name in ("n0", "honest", "self")
                    ),
                    *(
                        _interval_cell(row[name], row[f"{name}_lower"], row[f"{name}_upper"], small)
                        for name, _, _ in MECHANISM_PAIRS
                    ),
                ]
                for _, row in rows.iterrows()
            ]
        )
    return tex_tabular("l" + "r" * (len(header) - 1), header, groups, notes)


# ----- the stages ----------------------------------------------------------------------


def _write(out: Path, tables: Mapping[str, pd.DataFrame], latex: Mapping[str, str]) -> list[Path]:
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for stem, table in tables.items():
        table.to_csv(out / f"{stem}.csv", index=False)
        (out / f"{stem}.tex").write_text(latex[stem])
        files += [out / f"{stem}.csv", out / f"{stem}.tex"]
    return files


def _notes(job: Job, scored: Scored, bootstrap: Mapping[str, Any]) -> tuple[str, str]:
    passes = (
        f"Split {scored.split}: {len(scored.ids)} sampled passes of "
        f"{scored.ids['match_id'].nunique()} matches (the sample of the zone forecasts)."
    )
    interval = (
        f"Cells: mean difference [lower, upper], {100 * bootstrap['level']:g}% match-bootstrap "
        f"interval, B = {bootstrap['n_resamples']}, seed keys {list(bootstrap['seed_keys'])}. "
        "Zone log-loss, lower is better: a negative difference favours the model."
    )
    return passes, interval


def _record(job: Job, bootstrap: Mapping[str, Any], files: Sequence[Path]) -> dict[str, Any]:
    return {
        "bootstrap": {
            **bootstrap,
            "seed_keys": list(bootstrap["seed_keys"]),
            "stream": "bootstrap",
        },
        "difference": "model minus reference, zone log-loss (lower is better)",
        "tables": [job.shown(file) for file in files],
        **job.provenance(),
    }


def stage_metrics(job: Job, split: str) -> list[Path]:
    """Write the levels, the paired differences and the iterated table of ``split``.

    Every tau comes from the record of the stage ``choose-tau`` (validation split).
    """
    controls = job.controls
    record = read_taus(job)
    chosen = record["chosen"]
    scored = load_scored(job, split, job.forecasters())
    bootstrap = bootstrap_settings(job, split)
    tables, latex = {}, {}
    passes_note, interval_note = _notes(job, scored, bootstrap)
    decimals, small = controls.mean_decimals, controls.difference_decimals
    for grid, suffix in ((PRIMARY, ""), (LONG, "_long_grid")):
        curves = Curves(scored, chosen, grid)
        grid_note = (
            f"tau chosen on the split {record['split']} from {_grid_text(controls.grid(grid))} "
            f"({grid} grid), for each forecaster and n."
        )
        levels = level_table(job, curves, bootstrap)
        paired = paired_table(job, curves, bootstrap)
        tables[f"levels{suffix}"], tables[f"paired{suffix}"] = levels, paired
        latex[f"levels{suffix}"] = levels_latex(
            levels,
            decimals,
            [
                "Team forecast with few matches (SPEC 7.4): zone log-loss by the number n of "
                "adaptation matches; in brackets the chosen tau. " + passes_note,
                grid_note,
                "n = 0: the frozen model with its own weights; the team matrix with n = 0 is "
                "the global matrix.",
            ],
        )
        latex[f"paired{suffix}"] = paired_latex(
            paired,
            small,
            [
                "Groups, in this order: "
                + "; ".join([VS_FAMILY, VS_TEAM_MATRIX, VS_OWN, VS_GLOBAL])
                + ".",
                passes_note,
                interval_note,
                grid_note,
            ],
        )
    tables["iterated"] = iterated_table(job, scored, chosen, bootstrap)
    latex["iterated"] = iterated_latex(
        tables["iterated"],
        decimals,
        small,
        [
            f"Supplement of SPEC 7.4: iterated team weights at the budget "
            f"{controls.iterated_budget} (tolerance {controls.iteration_tolerance:g}, at most "
            f"{controls.iteration_max_rounds} rounds), each with its own tau of the primary grid.",
            "rounds: the largest number of rounds of a team; not converged: teams that "
            "reached the limit. " + passes_note,
            interval_note,
        ],
    )
    files = _write(job.path("tables") / split, tables, latex)
    levels = tables["levels"]
    write_json(
        job.results_dir(split) / "metrics.json",
        {
            "split": split,
            "n": int(len(scored.ids)),
            "n_matches": int(scored.ids["match_id"].nunique()),
            "tau_file": job.shown(job.tau_file),
            "tau_split": record["split"],
            "levels": {
                grid: {
                    name: {
                        str(row["n"]): {
                            "tau": None if pd.isna(row["tau"]) else float(row["tau"]),
                            "log_loss": float(row["log_loss"]),
                            "lower": float(row["lower"]),
                            "upper": float(row["upper"]),
                        }
                        for _, row in rows.iterrows()
                    }
                    for name, rows in table.groupby("forecaster", sort=False)
                }
                for grid, table in ((PRIMARY, levels), (LONG, tables["levels_long_grid"]))
            },
            "phase6a_n0_differences": {
                label: scored.records[label]["phase6a"].get("difference")
                for label in scored.records
            },
            **_record(job, bootstrap, files),
        },
    )
    return [*files, job.results_dir(split) / "metrics.json"]


def second_fit_gaps(job: Job, scored: Scored) -> dict[str, float]:
    """Per second fit: the largest per-pass gap of its n = 0 log-loss to the main fit.

    A second fit can reach the solution of the main fit with other labels of the
    components. Its zone forecast is then the same on every pass, so the gap is 0 up to
    rounding, and every row made with it repeats the row of the main fit.
    """
    mains = {(f.budget, f.family): f for f in job.models()}
    gaps = {}
    for fit in job.replicates():
        second = scored.values[fit.label][OWN].to_numpy()
        main = scored.values[mains[fit.budget, fit.family].label][OWN].to_numpy()
        gaps[fit.label] = float(np.abs(second - main).max())
    return gaps


def seed_table(job: Job, curves: Curves, bootstrap: Mapping[str, Any]) -> pd.DataFrame:
    """CYL minus IND for the four pairings of main and second fits, at each n and budget.

    ``same_as_main``: the pairing has a second fit, and each second fit in it is the
    same solution as its main fit (gap of ``second_fit_gaps`` at most
    ``SAME_FIT_TOLERANCE``); the row then repeats a row with the main fit.
    """
    controls = job.controls
    reference_family = controls.reference_family
    fits = {(f.budget, f.family, f.fit): f for f in (*job.models(), *job.replicates())}
    gaps = second_fit_gaps(job, curves.scored)
    repeated = {(f.budget, f.family): gaps[f.label] <= SAME_FIT_TOLERANCE for f in job.replicates()}
    rows = []
    for budget in controls.budgets:
        for family in controls.replicate_families:
            if family == reference_family:
                continue
            for n in (0, *controls.n_values):
                block = []
                for reference_fit in (MAIN_FIT, SECOND_FIT):
                    for model_fit in (MAIN_FIT, SECOND_FIT):
                        result = difference(
                            curves.scored,
                            curves.at(fits[budget, family, model_fit], n),
                            curves.at(fits[budget, reference_family, reference_fit], n),
                            bootstrap,
                        )
                        pairing = ((reference_family, reference_fit), (family, model_fit))
                        seconds = [
                            repeated[budget, name] for name, fit in pairing if fit == SECOND_FIT
                        ]
                        block.append(
                            {
                                "budget": budget,
                                "n": n,
                                "ind_fit": reference_fit,
                                "cyl_fit": model_fit,
                                **result,
                                "same_as_main": bool(seconds) and all(seconds),
                            }
                        )
                means = [row["mean_difference"] for row in block]
                rows += [
                    {**row, "range_low": min(means), "range_high": max(means)} for row in block
                ]
    return pd.DataFrame(rows, columns=SEED_COLUMNS)


def write_seed_table(job: Job) -> list[Path]:
    """Seed sensitivity on the validation split (SPEC section 7.4).

    The tau of a second fit is chosen as for every forecaster: for each n, the tau of
    the primary grid with the lowest validation log-loss of that fit.
    """
    controls = job.controls
    split = controls.validation_split
    if set(controls.replicate_families) != {controls.reference_family, "CYL"}:
        raise StageError("the seed sensitivity compares CYL with the reference family")
    replicates = job.replicates()
    mains = [m for m in job.models() if m.family in controls.replicate_families]
    scored = load_scored(job, split, [*mains, *replicates])
    chosen = dict(read_taus(job)["chosen"])
    for forecaster in replicates:
        chosen[forecaster.label] = choose_taus(job, scored.values[forecaster.label])
    bootstrap = bootstrap_settings(job, split)
    table = seed_table(job, Curves(scored, chosen, PRIMARY), bootstrap)
    gaps = second_fit_gaps(job, scored)
    same = [f.name for f in replicates if gaps[f.label] <= SAME_FIT_TOLERANCE]
    passes_note, interval_note = _notes(job, scored, bootstrap)
    latex = seed_latex(
        table,
        controls.difference_decimals,
        [
            "Seed sensitivity (SPEC 7.4, validation only): CYL minus IND, zone log-loss, for "
            "the four pairings of the main and the second fit of each family.",
            passes_note,
            interval_note,
            f"tau of each fit and n: the value of {_grid_text(controls.tau_primary)} with the "
            "lowest validation log-loss of that fit.",
            "A second fit can be the same solution as the main fit with other labels of the "
            "components; a row with it then repeats the row with the main fit. Second fits "
            f"with the n = 0 log-loss of the main fit on every pass (within "
            f"{SAME_FIT_TOLERANCE:g}): {', '.join(same) if same else 'none'}.",
        ],
    )
    files = _write(
        job.path("tables") / split, {"seed_sensitivity": table}, {"seed_sensitivity": latex}
    )
    record_file = job.results_dir(split) / "replicate.json"
    write_json(
        record_file,
        {
            "split": split,
            "chosen": {f.label: chosen[f.label] for f in replicates},
            "log_loss_n0": {f.label: float(scored.values[f.label][OWN].mean()) for f in replicates},
            "max_gap_to_main_n0": gaps,
            "same_as_main": {label: gap <= SAME_FIT_TOLERANCE for label, gap in gaps.items()},
            "same_fit_tolerance": SAME_FIT_TOLERANCE,
            "model_files": {f.label: job.shown(job.model_file(f)) for f in replicates},
            **_record(job, bootstrap, files),
        },
    )
    return [*files, record_file]


def mechanism_table(job: Job, scored: Scored, bootstrap: Mapping[str, Any]) -> pd.DataFrame:
    """Weights from the scored matches themselves against the honest run, same tau."""
    controls = job.controls
    tau, n = controls.mechanism_tau, controls.mechanism_n
    rows = []
    for forecaster in job.forecasters():
        values = scored.values[forecaster.label]
        cells = {
            "n0": Cell(forecaster.name, values[OWN].to_numpy()),
            "honest": Cell(forecaster.name, values[column(STEP, n, tau)].to_numpy(), tau),
            "self": Cell(forecaster.name, values[column(SELF, tau=tau)].to_numpy(), tau),
        }
        row: dict[str, Any] = {
            "forecaster": forecaster.name,
            "budget": forecaster.budget,
            "tau": tau,
            "n_honest": n,
            **{f"log_loss_{name}": float(cell.values.mean()) for name, cell in cells.items()},
        }
        for name, model, reference in MECHANISM_PAIRS:
            result = difference(scored, cells[model], cells[reference], bootstrap)
            row.update(
                {
                    name: result["mean_difference"],
                    f"{name}_lower": result["lower"],
                    f"{name}_upper": result["upper"],
                    "n_passes": result["n_passes"],
                    "n_matches": result["n_matches"],
                }
            )
        rows.append(row)
    return pd.DataFrame(rows, columns=MECHANISM_COLUMNS)


def write_mechanism_table(job: Job) -> list[Path]:
    """Mechanism test on the validation split (SPEC section 7.4; never a result)."""
    controls = job.controls
    split = controls.validation_split
    if job.final:
        raise StageError("the mechanism test is a validation stage")
    scored = load_scored(job, split, job.forecasters())
    bootstrap = bootstrap_settings(job, split)
    table = mechanism_table(job, scored, bootstrap)
    passes_note, interval_note = _notes(job, scored, bootstrap)
    latex = mechanism_latex(
        table,
        controls.mean_decimals,
        controls.difference_decimals,
        [
            "Mechanism test (SPEC 7.4, validation only, never a result). self: team weights "
            "and team matrices learned from all validation passes of the team, the matches "
            f"that are scored. honest: the {controls.mechanism_n} latest training matches. "
            f"Both with tau = {controls.mechanism_tau:g}.",
            "The row of the team matrix has the global matrix in the column n = 0.",
            passes_note,
            interval_note,
        ],
    )
    files = _write(job.path("tables") / split, {"mechanism": table}, {"mechanism": latex})
    record_file = job.results_dir(split) / "mechanism.json"
    write_json(
        record_file,
        {
            "split": split,
            "tau": controls.mechanism_tau,
            "n_honest": controls.mechanism_n,
            "note": "the self-adapted weights saw the scored passes: this is a test of the "
            "mechanism, not a result",
            **_record(job, bootstrap, files),
        },
    )
    return [*files, record_file]
