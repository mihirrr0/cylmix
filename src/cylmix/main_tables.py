"""Tables and the H1 decision rule of the main experiment (SPEC sections 1, 4 and 6).

Everything here works on per-pass score tables that are already in memory
(``cylmix.tables.ScoreSet``), on score summaries and on fit reports. Nothing here reads
the passes. The functions that read and write files are in ``cylmix.main_report``.

Models. The parameter budgets B1 to B4 of ``configs/budgets.yaml`` name one model per
family. The table of a budget compares each model with the reference family (IND) of the
same budget: the difference is always "model minus reference". The equal-K comparison is
CYL-K minus IND-K.

Bootstrap seed. All intervals come from ``cylmix.stats.paired_bootstrap`` with the
stream ``cylmix.seeds.stream(master_seed, "bootstrap", *seed_keys)``, that is
``numpy.random.SeedSequence(entropy=master_seed, spawn_key=(crc32("bootstrap"),
*seed_keys))``. The keys depend on the passes only:

- all passes of one split: ``seed_keys = (k,)`` with ``k`` the key of the split in the
  config (``report.seed_keys``: val 51, test 52, external 53);
- the passes of one competition of that split: ``seed_keys = (k, competition_id)``.

So every model, reference and score on the same passes uses the same resampled matches,
and the draws do not depend on the order in which the tables are built.

Rows. A raw score uses all passes. A score of the model conditioned on the feasible set
(name ending in ``_B``) uses the feasible passes only. Each table states ``n`` and
``n_feasible``.
"""

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from cylmix.params import n_params
from cylmix.stats import DEFAULT_LEVEL, DEFAULT_N_RESAMPLES
from cylmix.tables import ScoreSet, difference_columns, mean_table, paired_table

# Top-level key of the block for tables and figures in configs/main_experiment.yaml.
CONFIG_BLOCK = "report"
# Column of the per-pass tables with log G(s); the leak given the start comes from it.
LOG_G = "log_G"
# target = sum of parts, in every row (SPEC section 6). A model is checked on each
# identity whose columns it has, so GMM4 (no D and L) is checked on J = A + F.
IDENTITIES: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("J", ("A", "D", "L")),
    ("F", ("D", "L")),
    ("J", ("A", "F")),
    ("J_B", ("A_B", "D_B", "L_B")),
    ("F_B", ("D_B", "L_B")),
    ("J_B", ("A_B", "F_B")),
)
# Position of an interval relative to zero.
ABOVE = "above 0"
CONTAINS = "contains 0"
BELOW = "below 0"
# Outcomes of the decision rule of H1.
HELPS = "helps"
DOES_NOT_HELP = "does not help"
MIXED = "mixed"
H1_BUDGETS = 4
H1_MAJORITY = 3
H1_RULE = (
    "Delta = F_B(CYL) - F_B(IND) at each of the 4 budgets, with its 95% match-bootstrap "
    'interval. "helps": the interval is above 0 at 3 or 4 budgets. "does not help": the '
    'interval contains 0 or is below 0 at 3 or 4 budgets. "mixed": all other cases.'
)


@dataclass(frozen=True)
class ModelSpec:
    """One model of the experiment: ``<family>-<K>`` with its number of free parameters."""

    family: str
    K: int
    q: int

    @property
    def name(self) -> str:
        """Name of the model in file names and tables."""
        return f"{self.family}-{self.K}"


@dataclass(frozen=True)
class Budget:
    """One parameter budget: its name, its q and the model of each family."""

    name: str
    q: int
    models: dict[str, ModelSpec]


@dataclass(frozen=True)
class MainControls:
    """Content of the ``report`` block of the main config, with the budgets."""

    families: tuple[str, ...]
    reference_family: str
    comparison_family: str
    budgets: tuple[Budget, ...]
    equal_k: tuple[tuple[ModelSpec, ModelSpec], ...]
    models: tuple[ModelSpec, ...]
    conditioned_metrics: tuple[str, ...]
    raw_metrics: tuple[str, ...]
    external_metrics: tuple[str, ...]
    h1_metric: str
    verdict_split: str
    external_split: str
    seed_keys: dict[str, int]
    identity_tolerance: float
    leak_tolerance: float
    mean_decimals: int
    difference_decimals: int
    figure_metric: str
    figure_panels: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.reference_family not in self.families:
            raise ValueError(f"the reference family {self.reference_family} is not a family")
        if self.comparison_family not in self.families:
            raise ValueError(f"the comparison family {self.comparison_family} is not a family")
        if self.comparison_family == self.reference_family:
            raise ValueError("the comparison family is the reference family")
        metrics = {*self.conditioned_metrics, *self.raw_metrics}
        used = {*self.external_metrics, self.h1_metric, self.figure_metric, *self.figure_panels}
        missing = sorted(used - metrics)
        if missing:
            raise ValueError(f"metrics {missing} are used but are not in the lists of metrics")
        if self.h1_metric not in self.conditioned_metrics:
            raise ValueError("the H1 metric must be one of the conditioned metrics")
        if len(set(self.seed_keys.values())) != len(self.seed_keys):
            raise ValueError("two splits have the same bootstrap seed key")
        for split in (self.verdict_split, self.external_split):
            if split not in self.seed_keys:
                raise ValueError(f"the split {split} has no bootstrap seed key")

    @property
    def model_names(self) -> list[str]:
        """Names of all models, by family and then by K."""
        return [spec.name for spec in self.models]

    def seed_keys_of(self, split: str, competition_id: int | None = None) -> tuple[int, ...]:
        """Keys of the bootstrap seed stream of one set of passes (see the module text)."""
        if split not in self.seed_keys:
            raise ValueError(f"the split {split!r} has no bootstrap seed key in the config")
        if competition_id is None:
            return (self.seed_keys[split],)
        return (self.seed_keys[split], int(competition_id))

    @classmethod
    def from_mappings(
        cls, config: Mapping[str, Any], budgets_config: Mapping[str, Any]
    ) -> "MainControls":
        """Build the controls from the main config and the content of the budgets config."""
        block = config[CONFIG_BLOCK]
        families = tuple(map(str, block["families"]))
        children = int(budgets_config["hier_children"])

        def spec(family: str, K: int) -> ModelSpec:
            return ModelSpec(family, int(K), n_params(family, int(K), children))

        budgets = tuple(
            Budget(str(name), int(entry["q"]), {f: spec(f, entry["K"][f]) for f in families})
            for name, entry in budgets_config["budgets"].items()
        )
        reference_family = str(block["reference_family"])
        comparison_family = str(block["comparison_family"])
        ablation = budgets_config["equal_k_ablation"]
        if set(ablation) != {comparison_family, reference_family}:
            raise ValueError(
                f"the equal-K block of the budgets config is for {sorted(ablation)}, not "
                f"for {comparison_family} and {reference_family}"
            )
        equal_k = tuple(
            (spec(comparison_family, K), spec(reference_family, K))
            for K in ablation[comparison_family]
        )
        by_family: dict[str, set[int]] = {family: set() for family in families}
        for budget in budgets:
            for family, model in budget.models.items():
                by_family[family].add(model.K)
        for model, reference in equal_k:
            by_family[model.family].add(model.K)
            by_family[reference.family].add(reference.K)
        for family, listed in ablation.items():
            if set(map(int, listed)) != by_family[family]:
                raise ValueError(
                    f"the {family} list of the equal-K block of the budgets config is not "
                    f"the set of {family} models of the budgets and the equal-K comparison"
                )
        metrics, h1, latex, figures = (
            block["metrics"],
            block["h1"],
            block["latex"],
            block["figures"],
        )
        return cls(
            families=families,
            reference_family=reference_family,
            comparison_family=comparison_family,
            budgets=budgets,
            equal_k=equal_k,
            models=tuple(spec(f, K) for f in families for K in sorted(by_family[f])),
            conditioned_metrics=tuple(map(str, metrics["conditioned"])),
            raw_metrics=tuple(map(str, metrics["raw"])),
            external_metrics=tuple(map(str, metrics["external"])),
            h1_metric=str(h1["metric"]),
            verdict_split=str(h1["verdict_split"]),
            external_split=str(block["external_split"]),
            seed_keys={str(split): int(key) for split, key in block["seed_keys"].items()},
            identity_tolerance=float(block["identity_tolerance"]),
            leak_tolerance=float(block["leak_tolerance"]),
            mean_decimals=int(latex["mean_decimals"]),
            difference_decimals=int(latex["difference_decimals"]),
            figure_metric=str(figures["forecast_metric"]),
            figure_panels=tuple(map(str, figures["difference_panels"])),
        )


# ----- identity checks -----------------------------------------------------------------


def identity_label(target: str, parts: Sequence[str]) -> str:
    """An identity as text, for example ``J_B = A_B + D_B + L_B``."""
    return f"{target} = {' + '.join(parts)}"


def check_identities(scores: ScoreSet, tolerance: float) -> dict[str, dict[str, Any]]:
    """Check the identities of SPEC section 6 in every row of every per-pass table.

    For each identity of ``IDENTITIES`` and each model that has its columns:
    ``|target - sum of parts| <= tolerance`` on every pass that the scores use (all passes
    for raw scores, feasible passes for ``_B`` scores). A larger deviation, or one that is
    not a number, raises ``ValueError``. The result maps each identity to its largest
    deviation, the model that has it and the number of models checked.
    """
    result: dict[str, dict[str, Any]] = {}
    for target, parts in IDENTITIES:
        label = identity_label(target, parts)
        worst, worst_model, n_models = 0.0, None, 0
        for model in scores.models:
            if not all(scores.has(model, column) for column in (target, *parts)):
                continue
            n_models += 1
            total = sum(scores.values(model, part) for part in parts)
            with np.errstate(invalid="ignore"):
                deviation = np.abs(scores.values(model, target) - total)
            if deviation.size == 0:
                continue
            bad = ~(deviation <= tolerance)
            if bad.any():
                row = int(np.flatnonzero(scores.rows(target))[np.flatnonzero(bad)[0]])
                raise ValueError(
                    f"identity {label} fails for {model}: {int(bad.sum())} passes, the first "
                    f"is {scores.passes['event_id'].iloc[row]!r} (row {row}) with a deviation "
                    f"of {deviation[bad][0]!r} (tolerance {tolerance:g})"
                )
            largest = float(deviation.max())
            if worst_model is None or largest > worst:
                worst, worst_model = largest, model
        result[label] = {"largest_deviation": worst, "model": worst_model, "n_models": n_models}
    return result


def check_table_identities(table: pd.DataFrame, tolerance: float, name: str) -> float:
    """Check the identities on the means of each table row; the largest deviation.

    An identity is checked in a row when the table has its columns and the row has a
    value in each of them. A deviation above ``tolerance`` raises ``ValueError``.
    """
    largest = 0.0
    for target, parts in IDENTITIES:
        columns = [target, *parts]
        if not all(column in table.columns for column in columns):
            continue
        rows = table[table[columns].notna().all(axis=1)]
        deviation = (rows[target] - rows[list(parts)].sum(axis=1)).abs()
        bad = ~(deviation <= tolerance)
        if bad.any():
            first = rows[bad].iloc[0]
            raise ValueError(
                f"identity {identity_label(target, parts)} fails in the table {name}, row of "
                f"{first['model']}: deviation {deviation[bad].iloc[0]!r} (tolerance {tolerance:g})"
            )
        if len(deviation):
            largest = max(largest, float(deviation.max()))
    return largest


# ----- score tables --------------------------------------------------------------------


def n_matches(scores: ScoreSet) -> int:
    """Number of matches among the passes."""
    return int(scores.passes["match_id"].nunique())


def _difference_cells(
    paired: pd.DataFrame, model: str, metrics: Sequence[str], family: str
) -> dict[str, float]:
    """The difference columns of one table row, NaN where there is no pair."""
    by_metric = paired[paired["model"] == model].set_index("metric")
    cells: dict[str, float] = {}
    for metric in metrics:
        names = difference_columns(metric, family)
        for name, source in zip(names, ("mean_difference", "lower", "upper"), strict=True):
            cells[name] = (
                float(by_metric.at[metric, source]) if metric in by_metric.index else np.nan
            )
    return cells


def budget_table(
    scores: ScoreSet,
    controls: MainControls,
    metrics: Sequence[str],
    *,
    master_seed: int,
    seed_keys: Sequence[int],
    n_resamples: int = DEFAULT_N_RESAMPLES,
    level: float = DEFAULT_LEVEL,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The main-table layout: one row per budget and family, and the paired rows behind it.

    Table columns: ``budget, q_budget, family, model, K, q, reference, n, n_feasible,
    n_matches``, the mean of each metric, and for each metric ``<metric>_minus_<R>``,
    ``..._lower`` and ``..._upper`` with ``R`` the reference family: the paired difference
    to the reference model of the same budget (column ``reference``) with its
    match-bootstrap interval. The row of the reference has empty difference cells, and so
    has a metric that a family does not have (GMM4: ``D`` and ``L``).

    The second frame is the long form: ``budget`` and the columns of
    ``cylmix.tables.paired_table``.
    """
    names = [
        budget.models[family].name for budget in controls.budgets for family in controls.families
    ]
    means = mean_table(scores.select(names), metrics).set_index("model")
    matches = n_matches(scores)
    rows, parts = [], []
    for budget in controls.budgets:
        reference = budget.models[controls.reference_family]
        members = [budget.models[family] for family in controls.families]
        paired = paired_table(
            scores.select([spec.name for spec in members]),
            [reference.name],
            metrics,
            master_seed=master_seed,
            seed_keys=seed_keys,
            n_resamples=n_resamples,
            level=level,
        )
        for spec in members:
            rows.append(
                {
                    "budget": budget.name,
                    "q_budget": budget.q,
                    "family": spec.family,
                    "model": spec.name,
                    "K": spec.K,
                    "q": spec.q,
                    "reference": reference.name,
                    "n": scores.n,
                    "n_feasible": scores.n_feasible,
                    "n_matches": matches,
                    **{metric: float(means.at[spec.name, metric]) for metric in metrics},
                    **_difference_cells(paired, spec.name, metrics, controls.reference_family),
                }
            )
        paired.insert(0, "budget", budget.name)
        parts.append(paired)
    return pd.DataFrame(rows), pd.concat(parts, ignore_index=True)


def equal_k_table(
    scores: ScoreSet,
    controls: MainControls,
    metrics: Sequence[str],
    *,
    master_seed: int,
    seed_keys: Sequence[int],
    n_resamples: int = DEFAULT_N_RESAMPLES,
    level: float = DEFAULT_LEVEL,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The equal-K comparison: one row per K, CYL-K minus IND-K, and the paired rows.

    Table columns: ``K, model, reference, q, q_reference, n, n_feasible, n_matches``, for
    each metric the mean of the model (``<metric>``) and of the reference
    (``<metric>_reference``), and the difference columns as in ``budget_table``.
    """
    names = list(dict.fromkeys(spec.name for pair in controls.equal_k for spec in pair))
    means = mean_table(scores.select(names), metrics).set_index("model")
    matches = n_matches(scores)
    rows, parts = [], []
    for model, reference in controls.equal_k:
        paired = paired_table(
            scores.select([reference.name, model.name]),
            [reference.name],
            metrics,
            master_seed=master_seed,
            seed_keys=seed_keys,
            n_resamples=n_resamples,
            level=level,
        )
        row: dict[str, Any] = {
            "K": model.K,
            "model": model.name,
            "reference": reference.name,
            "q": model.q,
            "q_reference": reference.q,
            "n": scores.n,
            "n_feasible": scores.n_feasible,
            "n_matches": matches,
        }
        for metric in metrics:
            row[metric] = float(means.at[model.name, metric])
            row[f"{metric}_reference"] = float(means.at[reference.name, metric])
        row.update(_difference_cells(paired, model.name, metrics, reference.family))
        rows.append(row)
        paired.insert(0, "K", model.K)
        parts.append(paired)
    return pd.DataFrame(rows), pd.concat(parts, ignore_index=True)


def check_competitions(scores: ScoreSet, competitions: Mapping[int, str], split: str) -> None:
    """Raise ``ValueError`` if the passes are not from exactly the named competitions."""
    found = {int(value) for value in np.unique(scores.passes["competition_id"].to_numpy())}
    expected = {int(key) for key in competitions}
    if found != expected:
        raise ValueError(
            f"the score tables of the split {split} hold the competitions {sorted(found)}, "
            f"expected {sorted(expected)}"
        )


def competition_tables(
    scores: ScoreSet,
    controls: MainControls,
    metrics: Sequence[str],
    competitions: Mapping[int, str],
    split: str,
    *,
    master_seed: int,
    n_resamples: int = DEFAULT_N_RESAMPLES,
    level: float = DEFAULT_LEVEL,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """``budget_table`` on the passes of each competition, one after the other.

    Both frames get the first columns ``competition_id`` and ``competition``. The matches
    are resampled inside the one competition, with the seed keys
    ``(key of the split, competition_id)``.
    """
    check_competitions(scores, competitions, split)
    competition_of_pass = scores.passes["competition_id"].to_numpy()
    tables, paired_parts = [], []
    for competition_id, name in competitions.items():
        part, paired = budget_table(
            scores.subset(competition_of_pass == competition_id),
            controls,
            metrics,
            master_seed=master_seed,
            seed_keys=controls.seed_keys_of(split, competition_id),
            n_resamples=n_resamples,
            level=level,
        )
        for frame in (part, paired):
            frame.insert(0, "competition", name)
            frame.insert(0, "competition_id", int(competition_id))
        tables.append(part)
        paired_parts.append(paired)
    return pd.concat(tables, ignore_index=True), pd.concat(paired_parts, ignore_index=True)


# ----- leak and fit tables -------------------------------------------------------------


def leak_table(
    scores: ScoreSet,
    summaries: Mapping[str, Mapping[str, Any]],
    controls: MainControls,
) -> pd.DataFrame:
    """Leak metrics of SPEC section 6, one row per model.

    ``leak_total`` = 1 - P(F) and its Monte Carlo standard error come from the score
    summary (the estimate of the scoring script; the per-pass tables do not hold it).
    ``leak_given_start`` = mean of 1 - G(s) over all scored passes is computed here from
    the per-pass column ``log_G`` and must agree with the value of the summary within
    ``controls.leak_tolerance``: two paths to the same number. ``quadrature_ok`` and
    ``n_non_finite`` (over all score columns) repeat the checks of the summary.
    """
    rows = []
    for spec in controls.models:
        summary = summaries[spec.name]
        with np.errstate(invalid="ignore"):
            given_start = float(np.mean(-np.expm1(scores.values(spec.name, LOG_G))))
        recorded = summary["leak"]["leak_given_start"]
        if not math.isfinite(given_start):
            raise ValueError(f"the mean of 1 - G(s) of {spec.name} is not finite")
        if recorded is None or abs(given_start - float(recorded)) > controls.leak_tolerance:
            raise ValueError(
                f"the mean of 1 - G(s) of {spec.name} is {given_start!r} from the per-pass "
                f"table and {recorded!r} in the score summary"
            )
        p_feasible = summary["p_feasible"]
        rows.append(
            {
                "model": spec.name,
                "family": spec.family,
                "K": spec.K,
                "q": spec.q,
                "n": scores.n,
                "p_feasible": float(p_feasible["estimate"]),
                "leak_total": 1.0 - float(p_feasible["estimate"]),
                "leak_total_se": float(p_feasible["standard_error"]),
                "n_mc_samples": int(p_feasible["n_samples"]),
                "leak_given_start": given_start,
                "leak_given_start_summary": float(recorded),
                "n_infeasible": int(summary["n_infeasible"]),
                "n_non_finite": int(sum(summary["non_finite"].values())),
                "quadrature_ok": bool(summary["quadrature_check"]["ok"]),
            }
        )
    return pd.DataFrame(rows)


def final_run_ranges(values: Sequence[float | None]) -> tuple[int, float, float]:
    """Number of final runs with a finite log-likelihood, range of all and of the best 3.

    A range is the largest minus the smallest value. With fewer than 3 finite values the
    range of the best 3 is the range of those that exist. No finite value gives NaN.
    """
    finite = sorted(
        (float(value) for value in values if value is not None and math.isfinite(value)),
        reverse=True,
    )
    if not finite:
        return 0, math.nan, math.nan
    best = finite[:3]
    return len(finite), finite[0] - finite[-1], best[0] - best[-1]


def fits_table(reports: Mapping[str, Mapping[str, Any]], controls: MainControls) -> pd.DataFrame:
    """Fit report, one row per model.

    ``train_log_likelihood`` is the mean log-likelihood per training pass of the kept
    run. ``n_final_runs`` is the number of final runs in the report (it is read, not
    assumed). ``final_range_all`` is the largest minus the smallest training
    log-likelihood of the final runs that did not fail, ``final_range_best3`` the same
    for the best 3 of them. ``safeguards_final`` lists the safeguards active in the last
    update of the kept run, joined with ``;``.
    """
    rows = []
    for spec in controls.models:
        report = reports[spec.name]
        values = report["final_log_likelihoods"]
        n_finite, range_all, range_best3 = final_run_ranges(values)
        recorded = report.get("final_log_likelihood_range")
        if recorded is not None and abs(float(recorded) - range_all) > 1e-9:
            raise ValueError(
                f"the fit report of {spec.name} gives the range {recorded!r} of its final "
                f"runs, and the runs themselves give {range_all!r}"
            )
        rows.append(
            {
                "model": spec.name,
                "family": spec.family,
                "K": spec.K,
                "q": spec.q,
                "status": report["status"],
                "flagged": bool(report["flagged"]),
                "iterations": report["iterations"],
                "n_reinitializations": report["n_reinitializations"],
                "n_prior_reinitializations": report.get("n_prior_reinitializations"),
                "safeguards_final": ";".join(report.get("safeguards_final") or []),
                "train_log_likelihood": report["log_likelihood"],
                "n_final_runs": len(values),
                "n_final_runs_failed": len(values) - n_finite,
                "final_range_all": range_all,
                "final_range_best3": range_best3,
                "wall_seconds": report["wall_seconds"],
            }
        )
    frame = pd.DataFrame(rows)
    for column in ("iterations", "n_reinitializations", "n_prior_reinitializations"):
        frame[column] = frame[column].astype("Int64")
    return frame


# ----- H1 ------------------------------------------------------------------------------


def interval_position(lower: float, upper: float) -> str:
    """Where an interval lies: above 0 (``lower > 0``), below 0 (``upper < 0``) or around it.

    An interval that touches 0 (``lower == 0`` or ``upper == 0``) contains 0.
    """
    if not (math.isfinite(lower) and math.isfinite(upper)) or lower > upper:
        raise ValueError(f"not an interval: [{lower!r}, {upper!r}]")
    if lower > 0.0:
        return ABOVE
    if upper < 0.0:
        return BELOW
    return CONTAINS


def h1_verdict(intervals: Sequence[tuple[float, float]]) -> str:
    """The decision rule of H1 (SPEC section 1), applied to the 4 budget intervals.

    ``intervals`` holds ``(lower, upper)`` of Delta = F_B(CYL) - F_B(IND), one per budget.
    "helps": the interval is above 0 at 3 or 4 budgets. "does not help": the interval
    contains 0 or is below 0 at 3 or 4 budgets. "mixed": all other cases (2 and 2).
    """
    if len(intervals) != H1_BUDGETS:
        raise ValueError(f"H1 needs the intervals of {H1_BUDGETS} budgets, got {len(intervals)}")
    above = sum(interval_position(lower, upper) == ABOVE for lower, upper in intervals)
    if above >= H1_MAJORITY:
        return HELPS
    if len(intervals) - above >= H1_MAJORITY:
        return DOES_NOT_HELP
    return MIXED


def h1_outcome(paired: pd.DataFrame, controls: MainControls) -> dict[str, Any]:
    """The rule of H1 on the paired rows of the budget table, with the per-budget numbers.

    ``paired`` is the long frame of ``budget_table``. The result holds ``outcome`` (one
    of the three words), ``n_above``, ``n_contains``, ``n_below`` and ``budgets``: per
    budget the two models, the difference, its interval, the position of the interval and
    the model that is better there (``neither`` when the interval contains 0).
    """
    budgets = []
    for budget in controls.budgets:
        model = budget.models[controls.comparison_family]
        reference = budget.models[controls.reference_family]
        row = paired[
            (paired["budget"] == budget.name)
            & (paired["model"] == model.name)
            & (paired["reference"] == reference.name)
            & (paired["metric"] == controls.h1_metric)
        ]
        if len(row) != 1:
            raise ValueError(
                f"budget {budget.name}: expected one paired row of {controls.h1_metric} for "
                f"{model.name} minus {reference.name}, found {len(row)}"
            )
        row = row.iloc[0]
        position = interval_position(float(row["lower"]), float(row["upper"]))
        better = {ABOVE: model.name, BELOW: reference.name, CONTAINS: "neither"}[position]
        budgets.append(
            {
                "budget": budget.name,
                "q": budget.q,
                "model": model.name,
                "reference": reference.name,
                "mean_difference": float(row["mean_difference"]),
                "lower": float(row["lower"]),
                "upper": float(row["upper"]),
                "interval": position,
                "better": better,
                "n_rows": int(row["n_rows"]),
                "n_matches": int(row["n_matches"]),
            }
        )
    positions = [entry["interval"] for entry in budgets]
    return {
        "outcome": h1_verdict([(entry["lower"], entry["upper"]) for entry in budgets]),
        "metric": controls.h1_metric,
        "difference": f"{controls.comparison_family} minus {controls.reference_family}",
        "n_above": positions.count(ABOVE),
        "n_contains": positions.count(CONTAINS),
        "n_below": positions.count(BELOW),
        "budgets": budgets,
    }
