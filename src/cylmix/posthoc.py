"""Post hoc tables of SPEC section 7.5 (amendment 12, Phase 6D): post hoc, not part of H1.

No model is scored again and no number that exists changes. Every number comes from the
saved per-pass files:

- Phase 5: ``<scores>/<model>__<split>.parquet`` (``F_B``, ``J_B``, ``feasible``), the
  folder of the block ``report`` of ``configs/main_experiment.yaml``;
- Phase 6A: the sample ``sample__<split>.parquet`` and the per-pass values
  ``values__<forecaster>__<split>.parquet`` of the folder ``zones`` of
  ``configs/destination.yaml``.

Tables (each labelled "post hoc, not part of H1"):

- ``phase5_cyl_minus_gmm4``: CYL minus GMM4 at equal budget, ``F_B`` and ``J_B``, with the
  bootstrap of Phase 5: ``cylmix.tables.paired_table`` on the feasible passes, seed keys
  ``(key of the split,)`` for all passes of a split and ``(key of the split,
  competition_id)`` for one competition (``MainControls.seed_keys_of``). The validation
  split; the test split and each external competition in the stage ``final``. Before a
  row is written, the same code computes the CYL minus IND rows of the published Phase 5
  table ``paired_differences.csv`` again, and they must be equal to the last bit.
- ``destination_cyl_minus_gmm4``: zone log-loss and top-1 hit rate of the 6A values,
  ``destination_tables.paired_table`` with the seed key of 6A.
- ``endpoint_value_by_outcome`` and ``endpoint_value_power`` (SPEC 7.2, 7.5), in the 6A
  tables folder: the predicted endpoint value ``sum_z P(z | s) xT(z)`` on completed and on
  failed passes, and the size of the differences against what the data allow.

The 6A tables and the figure of the predicted endpoint value by start zone are drawn
again with the words of SPEC 7.5 from the same saved values; their numbers must give the
existing CSV files byte for byte, else nothing is written.

Lock of the locked splits (SPEC section 2): the stage ``final`` uses the lock of
``cylmix.decision.destination``. Before anything is read, the running code must be the
last commit of its repository and no earlier final run may exist. Every per-pass file of
a locked split adds one row to the access log before it is read.
"""

import io
import json
import logging
import subprocess
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from functools import cached_property
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow.parquet as pq

from cylmix.config import competitions, load_config
from cylmix.data.load import LOCKED_SPLITS, check_splits
from cylmix.decision import destination
from cylmix.decision import destination_tables as dtables
from cylmix.decision import metrics as zone_metrics
from cylmix.decision.destination import (
    BASELINES,
    ID_COLUMNS,
    TRANSITION,
    DestinationControls,
    StageError,
    append_access,
    code_state,
    logged_outputs,
    open_split,
    read_json,
    read_split,
    write_json,
)
from cylmix.decision.xt import load_xt
from cylmix.main_report import (
    SPLIT_WORDS,
    MainPaths,
    tex_count,
    tex_metric,
    tex_number,
    tex_small,
    tex_tabular,
    tex_text,
)
from cylmix.main_tables import MainControls, interval_position
from cylmix.provenance import file_sha256, git_state, shown
from cylmix.stats import paired_bootstrap
from cylmix.tables import ScoreSet, paired_table, read_score_set

logger = logging.getLogger(__name__)

CONFIG_BLOCK = "posthoc"
LABEL = "post hoc, not part of H1"
# The label at the start of a caption sentence.
CAPTION_LABEL = "Post hoc, not part of H1"
PHASE5_TABLE = "phase5_cyl_minus_gmm4"
DESTINATION_TABLE = "destination_cyl_minus_gmm4"
BY_OUTCOME_TABLE = "endpoint_value_by_outcome"
POWER_TABLE = "endpoint_value_power"
# Records: the CYL - GMM4 tables in the post hoc folder, the endpoint tables and the
# words of the 6A tables in the 6A tables folder, and the end of a final run.
POSTHOC_RECORD = "phase5_destination.json"
ENDPOINT_RECORD = "endpoint_value.json"
RELABEL_RECORD = "relabel.json"
FINAL_RECORD = "phase5_destination_final.json"
# The published Phase 5 table of all paired rows, and the 6A figure drawn again.
PHASE5_PUBLISHED = "paired_differences.csv"
FIGURE_STEM = "xt_by_start_zone"
ALL_PASSES = "all"
COMPLETED = "completed"
FAILED = "failed"
SUBSETS: tuple[str, ...] = (ALL_PASSES, COMPLETED, FAILED)
FORECASTER_PART = "forecaster"
PAIRED_PART = "paired difference"
ALL_COMPETITIONS = "all competitions"
SQUARED_ERROR = "xt_squared_error"
ENDPOINT = "xt_forecast"
DIRECTION_HIGHER = "higher is better"
PHASE5_COLUMNS: list[str] = [
    "label",
    "passes",
    "split",
    "competition_id",
    "competition",
    "budget",
    "model",
    "q",
    "reference",
    "q_reference",
    "metric",
    "mean_difference",
    "lower",
    "upper",
    "n_rows",
    "n_matches",
    "seed_keys",
    "n_resamples",
]
DESTINATION_COLUMNS: list[str] = [
    "label",
    "split",
    "budget",
    "model",
    "q",
    "reference",
    "q_reference",
    "metric",
    "direction",
    "mean_model",
    "mean_reference",
    "mean_difference",
    "lower",
    "upper",
    "interval",
    "favours",
    "n_rows",
    "n_matches",
    "seed_keys",
    "n_resamples",
]
BY_OUTCOME_COLUMNS: list[str] = [
    "label",
    "part",
    "budget",
    "model",
    "q",
    "reference",
    "q_reference",
    "subset",
    "n_rows",
    "n_matches",
    "mse",
    "rmse",
    "share_of_squared_error",
    "mse_reference",
    "delta_mse",
    "lower",
    "upper",
    "interval",
    "favours",
    "seed_keys",
    "n_resamples",
]
POWER_COLUMNS: list[str] = [
    "label",
    "budget",
    "model",
    "q",
    "reference",
    "q_reference",
    "n_rows",
    "n_matches",
    "mse_model",
    "mse_reference",
    "delta_mse",
    "lower",
    "upper",
    "delta_mse_percent",
    "lower_percent",
    "upper_percent",
    "forecast_msd",
    "forecast_msd_percent",
    "mse_constant_mean",
    "constant_mean_percent",
    "mse_start_zone_bound",
    "start_zone_bound_percent",
    "seed_keys",
    "n_resamples",
]
ENDPOINT_WORDS = (
    "Predicted endpoint value of a pass: sum over the zones of P(z | s) xT(z), compared "
    "with xT of the realized end zone (SPEC 7.2). A failed pass is valued at the zone "
    "where it ended, while the xT surface gives a failed move 0."
)


# ----- controls and job ----------------------------------------------------------------


@dataclass(frozen=True)
class PosthocControls:
    """Content of the ``posthoc`` block of ``configs/posthoc.yaml``."""

    paths: dict[str, str]
    family: str
    reference_family: str
    phase5_metrics: tuple[str, ...]
    destination_metrics: tuple[str, ...]
    endpoint_family: str
    endpoint_reference_family: str
    transition_budget: str
    value_added_tolerance: float
    share_tolerance: float

    def __post_init__(self) -> None:
        if self.family == self.reference_family:
            raise ValueError("the family of the equal-budget comparison is its reference")
        if self.endpoint_family == self.endpoint_reference_family:
            raise ValueError("the family of the endpoint comparison is its reference")
        unknown = sorted(set(self.destination_metrics) - set(zone_metrics.VALUE_COLUMNS))
        if unknown:
            raise ValueError(f"the 6A metrics {unknown} are not per-pass values of 6A")

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any]) -> "PosthocControls":
        """Build the controls from the content of the config file."""
        block = config[CONFIG_BLOCK]
        equal, endpoint, tolerances = (
            block["equal_budget"],
            block["endpoint_value"],
            block["tolerances"],
        )
        return cls(
            paths={str(key): str(value) for key, value in block["paths"].items()},
            family=str(equal["family"]),
            reference_family=str(equal["reference_family"]),
            phase5_metrics=tuple(map(str, equal["phase5_metrics"])),
            destination_metrics=tuple(map(str, equal["destination_metrics"])),
            endpoint_family=str(endpoint["family"]),
            endpoint_reference_family=str(endpoint["reference_family"]),
            transition_budget=str(endpoint["transition_budget"]),
            value_added_tolerance=float(tolerances["value_added"]),
            share_tolerance=float(tolerances["share"]),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "PosthocControls":
        """Read the ``posthoc`` block of the config file."""
        return cls.from_mapping(load_config(path))


@dataclass(frozen=True)
class PosthocJob:
    """One stage: the controls, the folders and the state of the lock.

    ``root`` holds ``data/``, ``results/`` and the config files that the controls name;
    ``repo`` is the git repository of the code. ``final`` opens the locked splits.
    """

    controls: PosthocControls
    root: Path
    repo: Path
    config_file: Path
    final: bool = False

    def path(self, key: str) -> Path:
        return self.root / self.controls.paths[key]

    @cached_property
    def destination(self) -> destination.Job:
        """The job of the 6A code: its files, its seed keys and its lock."""
        config = self.path("destination")
        return destination.Job(
            controls=DestinationControls.from_yaml(config),
            root=self.root,
            repo=self.repo,
            config_file=config,
            final=self.final,
            jobs=1,
        )

    @cached_property
    def main_config(self) -> dict[str, Any]:
        return load_config(self.path("main"))

    @cached_property
    def main(self) -> MainControls:
        """Budgets, families, splits and seed keys of the main experiment."""
        return MainControls.from_mappings(self.main_config, load_config(self.path("budgets")))

    @cached_property
    def main_paths(self) -> MainPaths:
        return MainPaths.under(self.root, self.main_config)

    @cached_property
    def experiment(self) -> dict[str, Any]:
        return load_config(self.path("experiment"))

    @property
    def master_seed(self) -> int:
        return int(self.experiment["master_seed"])

    @property
    def n_resamples(self) -> int:
        return int(self.experiment["bootstrap"]["n_resamples"])

    @property
    def level(self) -> float:
        return float(self.experiment["bootstrap"]["interval_level"])

    def bootstrap(self) -> dict[str, Any]:
        return {
            "master_seed": self.master_seed,
            "n_resamples": self.n_resamples,
            "level": self.level,
        }

    def competitions(self, group: str) -> dict[int, str]:
        """``{competition_id: name}`` of the core or the external competitions."""
        return {
            int(entry["competition_id"]): str(entry["name"])
            for entry in competitions(self.experiment)
            if entry["group"] == group
        }

    def tables_dir(self, split: str) -> Path:
        return self.path("tables") / split

    def shown(self, path: Path) -> str:
        return shown(path, self.repo)

    def provenance(self) -> dict[str, Any]:
        """Seed, configs and state of the code, for every result file.

        Taken at the first call, which ``run`` makes before it writes anything: the
        outputs of a run are tracked files, and the state must not include them.
        """
        return dict(self._provenance)

    @cached_property
    def _provenance(self) -> dict[str, Any]:
        configs = {
            key: {"file": self.shown(self.path(key)), "sha256": file_sha256(self.path(key))}
            for key in ("experiment", "budgets", "main", "destination")
        }
        return {
            "master_seed": self.master_seed,
            "config": {
                "file": self.shown(self.config_file),
                "sha256": file_sha256(self.config_file),
                **configs,
            },
            "final": self.final,
            **code_state(self.destination),
        }


# ----- pairs and sets of passes --------------------------------------------------------


@dataclass(frozen=True)
class Pair:
    """One comparison "model minus reference"; ``q`` is None for a baseline."""

    budget: str
    model: str
    q: int | None
    reference: str
    q_reference: int | None


@dataclass(frozen=True)
class PassSet:
    """The passes of a split or of one competition of it, with their bootstrap keys."""

    split: str
    competition_id: int | None
    competition: str
    seed_keys: tuple[int, ...]

    @property
    def label(self) -> str:
        """The name of the set in the Phase 5 tables (``main_report``)."""
        if self.competition_id is None:
            return self.split
        return f"{self.split}/competition {self.competition_id}"


def equal_budget_pairs(main: MainControls, family: str, reference_family: str) -> list[Pair]:
    """``family`` minus ``reference_family`` at every budget, in the order of the budgets."""
    pairs = []
    for budget in main.budgets:
        missing = [f for f in (family, reference_family) if f not in budget.models]
        if missing:
            raise StageError(f"the budget {budget.name} has no model of {missing}")
        model, reference = budget.models[family], budget.models[reference_family]
        pairs.append(Pair(budget.name, model.name, model.q, reference.name, reference.q))
    return pairs


def endpoint_pairs(main: MainControls, controls: PosthocControls) -> list[Pair]:
    """The family minus its reference at every budget, then the family at the transition
    budget minus the transition matrix."""
    pairs = equal_budget_pairs(main, controls.endpoint_family, controls.endpoint_reference_family)
    budgets = {budget.name: budget for budget in main.budgets}
    if controls.transition_budget not in budgets:
        raise StageError(f"the budget {controls.transition_budget} is not a budget")
    model = budgets[controls.transition_budget].models[controls.endpoint_family]
    pairs.append(Pair(controls.transition_budget, model.name, model.q, TRANSITION, None))
    return pairs


def whole_split(main: MainControls, split: str) -> PassSet:
    return PassSet(split, None, ALL_COMPETITIONS, main.seed_keys_of(split))


def competition_sets(main: MainControls, split: str, names: Mapping[int, str]) -> list[PassSet]:
    """One set per competition, with the keys ``(key of the split, competition_id)``."""
    return [
        PassSet(split, competition_id, name, main.seed_keys_of(split, competition_id))
        for competition_id, name in names.items()
    ]


def guard_split(job: PosthocJob, split: str, locked: bool) -> None:
    """Before a per-pass file of ``split`` is read: a locked split needs a final job and
    the logged read (``locked``), and a split that is not locked is never logged."""
    check_splits([split], allow_locked=job.final)
    if (split in LOCKED_SPLITS) != locked:
        raise StageError(f"the split {split} is read with locked = {locked}: not allowed")


def keys_text(keys: Sequence[int]) -> str:
    """The seed keys of a row as JSON text, e.g. ``[53, 9]``."""
    return json.dumps([int(key) for key in keys])


# ----- Phase 5: CYL - GMM4 -------------------------------------------------------------


def phase5_rows(
    scores: ScoreSet,
    pairs: Sequence[Pair],
    metrics: Sequence[str],
    pass_set: PassSet,
    *,
    master_seed: int,
    n_resamples: int,
    level: float,
) -> pd.DataFrame:
    """Paired rows "model minus reference" with the rule of Phase 5.

    ``cylmix.tables.paired_table`` on the passes of ``pass_set`` (a competition is cut out
    with ``ScoreSet.subset``, as ``main_tables.competition_tables`` does): a conditioned
    score uses the feasible passes, the seed keys are those of the set.
    """
    if pass_set.competition_id is not None:
        rows = scores.passes["competition_id"].to_numpy() == pass_set.competition_id
        scores = scores.subset(rows)
    parts = []
    for pair in pairs:
        part = paired_table(
            scores.select([pair.model, pair.reference]),
            [pair.reference],
            metrics,
            master_seed=master_seed,
            seed_keys=pass_set.seed_keys,
            n_resamples=n_resamples,
            level=level,
        )
        parts.append(part.assign(budget=pair.budget, q=pair.q, q_reference=pair.q_reference))
    frame = pd.concat(parts, ignore_index=True)
    frame["label"] = LABEL
    frame["passes"] = pass_set.label
    frame["split"] = pass_set.split
    frame["competition_id"] = pd.array([pass_set.competition_id] * len(frame), dtype="Int64")
    frame["competition"] = pass_set.competition
    frame["seed_keys"] = keys_text(pass_set.seed_keys)
    frame["n_resamples"] = int(n_resamples)
    return frame.astype({"q": "Int64", "q_reference": "Int64"})[PHASE5_COLUMNS]


def read_phase5(
    job: PosthocJob,
    split: str,
    names: Sequence[str],
    metrics: Sequence[str],
    *,
    locked: bool,
    output: Path,
) -> ScoreSet:
    """The per-pass Phase 5 scores of ``names`` on ``split``.

    On a locked split every file adds a row to the access log before it is read.
    """
    guard_split(job, split, locked)
    files = {name: job.main_paths.scores_file(name, split) for name in names}
    missing = [job.shown(file) for file in files.values() if not file.exists()]
    if missing:
        raise StageError(f"per-pass score files of {split} are missing: {missing}")
    if locked:
        for name, file in files.items():
            rows = pq.read_metadata(file).num_rows
            append_access(job.destination, split, rows, output, job.main_paths.model_file(name))
    return read_score_set(files, columns=metrics)


def reproduce_phase5(
    job: PosthocJob,
    scores: Mapping[str, ScoreSet],
    table_split: str,
    pass_sets: Sequence[PassSet],
) -> dict[str, Any]:
    """The CYL minus IND rows of the published Phase 5 table, computed again here.

    For every set of ``pass_sets`` (the whole split and each competition), every budget
    and every metric of the post hoc table: ``phase5_rows`` against the row of
    ``<main tables>/<table_split>/paired_differences.csv``. Raises ``StageError`` unless
    the means, the bounds and the counts are equal to the last bit.
    """
    main, metrics = job.main, job.controls.phase5_metrics
    file = job.main_paths.tables_out(table_split) / PHASE5_PUBLISHED
    if not file.exists():
        raise StageError(f"no published Phase 5 table {file}")
    published = pd.read_csv(file)
    published = published[published["comparison"] == "budget"]
    pairs = equal_budget_pairs(main, main.comparison_family, main.reference_family)
    worst, compared, counts_equal = 0.0, 0, True
    for pass_set in pass_sets:
        ours = phase5_rows(scores[pass_set.split], pairs, metrics, pass_set, **job.bootstrap())
        theirs = published[published["passes"] == pass_set.label]
        merged = ours.merge(
            theirs,
            on=["budget", "model", "reference", "metric"],
            how="left",
            suffixes=("", "_published"),
            validate="one_to_one",
        )
        if merged["mean_difference_published"].isna().any():
            raise StageError(f"{file} has no row for some pairs of {pass_set.label}")
        for column in ("mean_difference", "lower", "upper"):
            gap = (merged[column] - merged[f"{column}_published"]).abs().max()
            worst = max(worst, float(gap))
        for column in ("n_rows", "n_matches"):
            counts_equal &= bool(
                (merged[column].astype(int) == merged[f"{column}_published"].astype(int)).all()
            )
        compared += len(merged)
    result = {
        "file": job.shown(file),
        "comparison": f"{main.comparison_family} minus {main.reference_family}",
        "metrics": list(metrics),
        "passes": [pass_set.label for pass_set in pass_sets],
        "n_rows_compared": compared,
        "max_abs_difference": worst,
        "counts_equal": counts_equal,
        "identical": worst == 0.0 and counts_equal,
    }
    if not result["identical"]:
        raise StageError(f"the Phase 5 rule does not give the published rows again: {result}")
    return result


def phase5_latex(
    table: pd.DataFrame, metrics: Sequence[str], decimals: int, notes: Sequence[str]
) -> str:
    """One row per set of passes and budget: ``mean [lower, upper]`` per metric."""
    header = ["Passes", "Budget", "Model", "$q$", "Reference", "$q$"]
    header += [tex_metric(metric, "\\Delta ") for metric in metrics]
    groups = []
    for _, rows in table.groupby("passes", sort=False):
        group = []
        for (budget, model, reference), cells in rows.groupby(
            ["budget", "model", "reference"], sort=False
        ):
            first = cells.iloc[0]
            split = first["split"]
            whole = pd.isna(first["competition_id"])
            name = SPLIT_WORDS.get(split, split) if whole else first["competition"]
            line = [tex_text(name), tex_text(budget), tex_text(model), tex_count(first["q"])]
            line += [tex_text(reference), tex_count(first["q_reference"])]
            by_metric = cells.set_index("metric")
            for metric in metrics:
                numbers = [
                    tex_number(by_metric.loc[metric, column], decimals)
                    for column in ("mean_difference", "lower", "upper")
                ]
                line.append(f"{numbers[0]} [{numbers[1]}, {numbers[2]}]")
            group.append(line)
        groups.append(group)
    return tex_tabular("llllll" + "r" * len(metrics), header, groups, notes)


def phase5_part(job: PosthocJob, split: str, *, locked: bool) -> tuple[list[Path], dict[str, Any]]:
    """The Phase 5 table of ``split``; with the split of the verdict also the external
    competitions. Returns the files and the part of the record."""
    main, controls = job.main, job.controls
    metrics = controls.phase5_metrics
    pairs = equal_budget_pairs(main, controls.family, controls.reference_family)
    checks = equal_budget_pairs(main, main.comparison_family, main.reference_family)
    names = list(dict.fromkeys(name for p in [*pairs, *checks] for name in (p.model, p.reference)))
    out = job.tables_dir(split)
    table_file = out / f"{PHASE5_TABLE}.csv"

    sources = [split]
    if split == main.verdict_split:
        sources.append(main.external_split)
    scores = {
        source: read_phase5(job, source, names, metrics, locked=locked, output=table_file)
        for source in sources
    }
    pass_sets = [whole_split(main, split)]
    check_sets = [
        whole_split(main, split),
        *competition_sets(main, split, job.competitions("core")),
    ]
    if main.external_split in sources:
        external = competition_sets(main, main.external_split, job.competitions("external"))
        pass_sets += external
        check_sets += external
    reproduction = reproduce_phase5(job, scores, split, check_sets)
    table = pd.concat(
        [phase5_rows(scores[s.split], pairs, metrics, s, **job.bootstrap()) for s in pass_sets],
        ignore_index=True,
    )

    level_text = f"{100 * job.level:g}%"
    notes = [
        f"{CAPTION_LABEL} (SPEC 7.5). {controls.family} minus {controls.reference_family} "
        "at equal budget, per pass in nats; higher is better, so a positive difference "
        f"favours {controls.family}.",
        "Scores of the model conditioned on the feasible set; feasible passes only.",
        f"Cells: mean difference [lower, upper], {level_text} match-bootstrap interval, "
        f"B = {job.n_resamples}, the seed keys of Phase 5: (key of the split) for all "
        "passes, (key of the split, competition_id) for one competition.",
    ]
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(table_file, index=False)
    tex_file = table_file.with_suffix(".tex")
    tex_file.write_text(phase5_latex(table, metrics, main.difference_decimals, notes))
    record = {
        "pairs": [asdict(pair) for pair in pairs],
        "metrics": list(metrics),
        "pass_sets": {
            s.label: {"competition": s.competition, "seed_keys": list(s.seed_keys)}
            for s in pass_sets
        },
        "score_files": {
            source: [job.shown(job.main_paths.scores_file(name, source)) for name in names]
            for source in sources
        },
        "reproduction_of_phase5": reproduction,
    }
    return [table_file, tex_file], record


# ----- 6A: reading, CYL - GMM4, the words of the tables --------------------------------


@dataclass
class Saved6A:
    """The saved 6A outputs of one split: sample, per-pass values, completion flags."""

    split: str
    sample: pd.DataFrame
    values: dict[str, pd.DataFrame]
    completed: np.ndarray


def completed_flags(passes: pd.DataFrame, event_ids: Sequence[Any]) -> np.ndarray:
    """The ``completed`` flag of each sampled pass, joined on the event id."""
    joined = pd.DataFrame({"event_id": np.asarray(event_ids)}).merge(
        passes[["event_id", "completed"]], on="event_id", how="left", validate="one_to_one"
    )
    missing = int(joined["completed"].isna().sum())
    if missing:
        raise StageError(f"{missing} sampled passes are not in the pass table")
    return joined["completed"].to_numpy(dtype=bool)


def read_6a(job: PosthocJob, split: str, *, locked: bool, output: Path) -> Saved6A:
    """The sample, the per-pass values of every 6A forecaster and the completion flags.

    On a locked split the sample and every values file add a row to the access log
    before they are read, and the read of the pass table adds one (``read_split``).
    """
    guard_split(job, split, locked)
    dest = job.destination
    names = [*BASELINES, *(spec.name for spec in dest.models())]
    files = {name: dest.values_file(name, split) for name in names}
    sample_file = dest.sample_file(split)
    missing = [dest.shown(f) for f in [sample_file, *files.values()] if not f.exists()]
    if missing:
        raise StageError(f"saved 6A files of {split} are missing: {missing}")
    if locked:
        append_access(dest, split, pq.read_metadata(sample_file).num_rows, output, None)
        for name, file in files.items():
            model = None if name in BASELINES else dest.model_file(name)
            append_access(dest, split, pq.read_metadata(file).num_rows, output, model)
    sample = destination.read_sample(dest, split)
    values = dtables.load_values(dest, split, names)
    ids = sample[ID_COLUMNS].reset_index(drop=True)
    if not values[names[0]][ID_COLUMNS].reset_index(drop=True).equals(ids):
        raise StageError(f"the per-pass values of {split} are not on the passes of the sample")
    passes = read_split(dest, split, ["event_id", "completed"], output, locked)
    return Saved6A(split, sample, values, completed_flags(passes, sample["event_id"]))


def destination_rows(
    values: Mapping[str, pd.DataFrame],
    pairs: Sequence[Pair],
    metrics: Sequence[str],
    split: str,
    *,
    master_seed: int,
    seed_keys: Sequence[int],
    n_resamples: int,
    level: float,
) -> pd.DataFrame:
    """Paired rows of the 6A values with the rule of 6A (``destination_tables.paired_table``)."""
    table = dtables.paired_table(
        values,
        [(pair.budget, pair.model, pair.reference) for pair in pairs],
        LABEL,
        master_seed=master_seed,
        seed_keys=seed_keys,
        n_resamples=n_resamples,
        level=level,
        metrics=metrics,
    )
    q = {pair.model: pair.q for pair in pairs} | {
        pair.reference: pair.q_reference for pair in pairs
    }
    table = table.rename(columns={"n": "n_rows"})
    table["label"] = LABEL
    table["split"] = split
    table["q"] = pd.array(table["model"].map(q).tolist(), dtype="Int64")
    table["q_reference"] = pd.array(table["reference"].map(q).tolist(), dtype="Int64")
    table["seed_keys"] = keys_text(seed_keys)
    table["n_resamples"] = int(n_resamples)
    return table[DESTINATION_COLUMNS]


def destination_latex(
    table: pd.DataFrame, metrics: Sequence[str], decimals: int, notes: Sequence[str]
) -> str:
    """One row per budget: ``mean [lower, upper]`` per metric."""
    header = ["Budget", "Model", "$q$", "Reference", "$q$"]
    header += [f"$\\Delta$ {dtables.TEX_NAMES[metric]}" for metric in metrics]
    group = []
    for (budget, model, reference), cells in table.groupby(
        ["budget", "model", "reference"], sort=False
    ):
        first = cells.iloc[0]
        line = [tex_text(budget), tex_text(model), tex_count(first["q"])]
        line += [tex_text(reference), tex_count(first["q_reference"])]
        by_metric = cells.set_index("metric")
        for metric in metrics:
            numbers = [
                tex_number(by_metric.loc[metric, column], decimals)
                for column in ("mean_difference", "lower", "upper")
            ]
            line.append(f"{numbers[0]} [{numbers[1]}, {numbers[2]}]")
        group.append(line)
    return tex_tabular("lllll" + "r" * len(metrics), header, [group], notes)


def destination_part(job: PosthocJob, saved: Saved6A) -> tuple[list[Path], dict[str, Any]]:
    """CYL minus GMM4 on the 6A values: zone log-loss and top-1, every budget."""
    dest, controls = job.destination, job.controls
    split = saved.split
    pairs = equal_budget_pairs(job.main, controls.family, controls.reference_family)
    seed_keys = (dest.controls.seed_keys[split],)
    table = destination_rows(
        saved.values,
        pairs,
        controls.destination_metrics,
        split,
        seed_keys=seed_keys,
        **job.bootstrap(),
    )
    # The same difference from the published 6A rows of each family against IND.
    published = pd.read_csv(dest.path("tables") / split / "paired_vs_reference.csv")
    published = published.set_index(["model", "metric"])["mean_difference"]
    gaps = [
        abs(
            row["mean_difference"]
            - (
                published[(row["model"], row["metric"])]
                - published[(row["reference"], row["metric"])]
            )
        )
        for _, row in table.iterrows()
    ]
    level_text = f"{100 * job.level:g}%"
    first = next(iter(saved.values.values()))
    notes = [
        f"{CAPTION_LABEL} (SPEC 7.5). {controls.family} minus {controls.reference_family} "
        "at equal budget on the zone forecasts of 6A (SPEC 7.1).",
        f"Split {split}: {len(first)} sampled passes of {first['match_id'].nunique()} matches. "
        "Log-loss: lower is better (a negative difference favours "
        f"{controls.family}); top-1: higher is better.",
        f"Cells: mean difference [lower, upper], {level_text} match-bootstrap interval, "
        f"B = {job.n_resamples}, seed keys {list(seed_keys)} (the keys of 6A).",
    ]
    out = job.tables_dir(split)
    out.mkdir(parents=True, exist_ok=True)
    table_file = out / f"{DESTINATION_TABLE}.csv"
    table.to_csv(table_file, index=False)
    tex_file = table_file.with_suffix(".tex")
    tex_file.write_text(
        destination_latex(
            table, controls.destination_metrics, dest.controls.difference_decimals, notes
        )
    )
    record = {
        "pairs": [asdict(pair) for pair in pairs],
        "metrics": list(controls.destination_metrics),
        "seed_keys": list(seed_keys),
        "consistency_with_published_6a": {
            "rule": "mean difference = (model - IND) - (reference - IND) of paired_vs_reference",
            "max_abs_difference": float(max(gaps)),
        },
    }
    return [table_file, tex_file], record


def compare_with_csv(frame: pd.DataFrame, file: Path) -> dict[str, Any]:
    """``frame`` against the CSV file it must give again.

    ``identical_text``: ``frame.to_csv`` is the file byte for byte. ``max_abs_difference``:
    the largest gap of a number, 0 when every number is equal. (The CSV reader of pandas 3
    gives every float back exactly, so a number of the file is the number that was written.)
    """
    if not file.exists():
        raise StageError(f"no existing file {file} to compare with")
    text = frame.to_csv(index=False)
    old = pd.read_csv(file)
    new = pd.read_csv(io.StringIO(text))
    same_layout = list(old.columns) == list(new.columns) and old.shape == new.shape
    worst, same_missing = 0.0, True
    if same_layout:
        for column in new.columns:
            a, b = new[column], old[column]
            same_missing &= bool((a.isna() == b.isna()).all())
            if pd.api.types.is_numeric_dtype(a) and pd.api.types.is_numeric_dtype(b):
                both = a.notna() & b.notna()
                if both.any():
                    gap = np.abs(a[both].to_numpy(float) - b[both].to_numpy(float)).max()
                    worst = max(worst, float(gap))
            else:
                same_missing &= bool((a.astype(str) == b.astype(str)).all())
    return {
        "identical_text": text == file.read_text(),
        "same_layout": same_layout,
        "same_text_cells_and_missing_cells": same_missing,
        "max_abs_difference": worst if same_layout else None,
    }


def relabel_part(job: PosthocJob, saved: Saved6A) -> tuple[list[Path], dict[str, Any]]:
    """The 6A tables and the figure by start zone again, with the words of SPEC 7.5.

    The numbers come from the saved values; each CSV must be equal to the existing file
    byte for byte before the LaTeX files and the figure are written (the CSV files of the
    tables are left as they are).
    """
    # Imported here: only this part needs the figure code.
    from cylmix.decision import destination_figures as figures

    dest, split = job.destination, saved.split
    build = dtables.build_tables(dest, split, saved.values, dest.models())
    tables_out = dest.path("tables") / split
    checks = {
        dest.shown(tables_out / f"{stem}.csv"): compare_with_csv(
            build.tables[stem], tables_out / f"{stem}.csv"
        )
        for stem in dtables.TABLE_STEMS
    }

    budgets = {budget.name: budget for budget in job.main.budgets}
    controls = dest.controls
    if controls.figure_budget not in budgets:
        raise StageError(f"the figure budget {controls.figure_budget} is not a budget")
    names = [TRANSITION]
    names += [budgets[controls.figure_budget].models[f].name for f in controls.figure_families]
    xt = load_xt(dest.path("xt")).values
    numbers = figures.endpoint_numbers(
        {name: saved.values[name][ENDPOINT].to_numpy(dtype=float) for name in names},
        saved.sample["start_zone"].to_numpy(),
        saved.sample["end_zone"].to_numpy(),
        xt,
    )
    stem = dest.path("figures") / split / FIGURE_STEM
    checks[dest.shown(stem.with_suffix(".csv"))] = compare_with_csv(
        numbers, stem.with_suffix(".csv")
    )
    bad = [name for name, check in checks.items() if not check["identical_text"]]
    if bad:
        raise StageError(f"the saved values do not give the existing files again: {bad} {checks}")

    files = []
    for stem_name in dtables.TABLE_STEMS:
        tex = tables_out / f"{stem_name}.tex"
        tex.write_text(build.latex[stem_name])
        files.append(tex)
    what = figures.figure_what(controls.figure_budget, split, len(saved.sample))
    files += figures.xt_figure(numbers, stem, figures.xt_title(what))
    record = {
        "split": split,
        "what": "the 6A tables and the figure of the predicted endpoint value by start zone, "
        "drawn again with the words of SPEC 7.5 from the saved per-pass values",
        "checks": checks,
        "max_abs_difference": max(check["max_abs_difference"] for check in checks.values()),
        "files": [dest.shown(file) for file in files],
        "bootstrap": build.record["bootstrap"],
        **job.provenance(),
    }
    record_file = tables_out / RELABEL_RECORD
    write_json(record_file, record)
    return [*files, record_file], record


# ----- the predicted endpoint value (SPEC 7.2, 7.5) ------------------------------------


def outcome_masks(completed: np.ndarray) -> dict[str, np.ndarray]:
    """Boolean masks of all passes, the completed and the failed ones."""
    completed = np.asarray(completed, dtype=bool)
    return {
        ALL_PASSES: np.ones(completed.size, dtype=bool),
        COMPLETED: completed,
        FAILED: ~completed,
    }


def outcome_levels(
    errors: Mapping[str, np.ndarray],
    completed: np.ndarray,
    match_ids: np.ndarray,
    q: Mapping[str, int | None],
) -> pd.DataFrame:
    """Per forecaster and subset: passes, MSE, RMSE and the share of the squared error.

    ``share`` = (sum of the squared errors of the subset) / (sum over all passes), so the
    shares of the completed and the failed passes add up to 1.
    """
    rows = []
    for name, error in errors.items():
        total = float(error.sum())
        for subset, mask in outcome_masks(completed).items():
            mse = float(error[mask].mean())
            rows.append(
                {
                    "label": LABEL,
                    "part": FORECASTER_PART,
                    "budget": "",
                    "model": name,
                    "q": q.get(name),
                    "reference": "",
                    "q_reference": None,
                    "subset": subset,
                    "n_rows": int(mask.sum()),
                    "n_matches": int(pd.unique(match_ids[mask]).size),
                    "mse": mse,
                    "rmse": float(np.sqrt(mse)),
                    "share_of_squared_error": float(error[mask].sum()) / total,
                }
            )
    return pd.DataFrame(rows)


def outcome_pairs(
    errors: Mapping[str, np.ndarray],
    completed: np.ndarray,
    match_ids: np.ndarray,
    competition_ids: np.ndarray,
    pairs: Sequence[Pair],
    *,
    master_seed: int,
    seed_keys: Sequence[int],
    n_resamples: int,
    level: float,
) -> pd.DataFrame:
    """Paired ΔMSE "model minus reference" of the squared errors on each subset.

    The match bootstrap of SPEC section 6 on the passes of the subset, with the keys of
    6A: a subset keeps the matches that have a pass in it.
    """
    rows = []
    for pair in pairs:
        for subset, mask in outcome_masks(completed).items():
            ours, theirs = errors[pair.model][mask], errors[pair.reference][mask]
            interval = paired_bootstrap(
                ours,
                theirs,
                match_ids[mask],
                competition_ids[mask],
                master_seed=master_seed,
                seed_keys=seed_keys,
                n_resamples=n_resamples,
                level=level,
            )
            mse = float(ours.mean())
            rows.append(
                {
                    "label": LABEL,
                    "part": PAIRED_PART,
                    "budget": pair.budget,
                    "model": pair.model,
                    "q": pair.q,
                    "reference": pair.reference,
                    "q_reference": pair.q_reference,
                    "subset": subset,
                    "n_rows": interval.n_passes,
                    "n_matches": interval.n_matches,
                    "mse": mse,
                    "rmse": float(np.sqrt(mse)),
                    "mse_reference": float(theirs.mean()),
                    "delta_mse": interval.mean_difference,
                    "lower": interval.lower,
                    "upper": interval.upper,
                    "interval": interval_position(interval.lower, interval.upper),
                    "favours": dtables.favours(SQUARED_ERROR, interval.lower, interval.upper),
                    "seed_keys": keys_text(seed_keys),
                    "n_resamples": int(n_resamples),
                }
            )
    return pd.DataFrame(rows)


def by_outcome_table(levels: pd.DataFrame, paired: pd.DataFrame) -> pd.DataFrame:
    """The levels, then the paired rows, in the columns of ``BY_OUTCOME_COLUMNS``."""
    table = pd.concat([levels, paired], ignore_index=True)
    for column in BY_OUTCOME_COLUMNS:
        if column not in table:
            table[column] = np.nan
    return table.astype({"q": "Int64", "q_reference": "Int64", "n_resamples": "Int64"})[
        BY_OUTCOME_COLUMNS
    ]


def start_zone_means(values: np.ndarray, start_zones: np.ndarray) -> np.ndarray:
    """The mean of ``values`` over the passes of the start zone of each pass, shape (N,)."""
    sums = np.bincount(start_zones, weights=values)
    counts = np.bincount(start_zones)
    return sums[start_zones] / counts[start_zones]


def power_rows(
    forecasts: Mapping[str, np.ndarray],
    errors: Mapping[str, np.ndarray],
    realized: np.ndarray,
    start_zones: np.ndarray,
    match_ids: np.ndarray,
    competition_ids: np.ndarray,
    pairs: Sequence[Pair],
    *,
    master_seed: int,
    seed_keys: Sequence[int],
    n_resamples: int,
    level: float,
) -> pd.DataFrame:
    """How large the ΔMSE of each pair is against what the data allow, all passes.

    Percent columns are 100 x value / MSE of the reference, a fixed number of the split
    (the interval in percent is the bootstrap interval of ΔMSE divided by it).
    ``forecast_msd`` = mean of (forecast of the model - forecast of the reference)^2.
    ``mse_constant_mean``: the realized endpoint value against its mean over the passes.
    ``mse_start_zone_bound``: against its mean over the passes of the same start zone; it
    is computed on the scored passes themselves (in-sample, optimistic), so it is a bound
    and not a model.
    """
    constant = float(np.mean(np.square(realized - realized.mean())))
    bound = float(np.mean(np.square(realized - start_zone_means(realized, start_zones))))
    rows = []
    for pair in pairs:
        interval = paired_bootstrap(
            errors[pair.model],
            errors[pair.reference],
            match_ids,
            competition_ids,
            master_seed=master_seed,
            seed_keys=seed_keys,
            n_resamples=n_resamples,
            level=level,
        )
        reference = float(errors[pair.reference].mean())
        msd = float(np.mean(np.square(forecasts[pair.model] - forecasts[pair.reference])))
        rows.append(
            {
                "label": LABEL,
                "budget": pair.budget,
                "model": pair.model,
                "q": pair.q,
                "reference": pair.reference,
                "q_reference": pair.q_reference,
                "n_rows": interval.n_passes,
                "n_matches": interval.n_matches,
                "mse_model": float(errors[pair.model].mean()),
                "mse_reference": reference,
                "delta_mse": interval.mean_difference,
                "lower": interval.lower,
                "upper": interval.upper,
                "delta_mse_percent": 100.0 * interval.mean_difference / reference,
                "lower_percent": 100.0 * interval.lower / reference,
                "upper_percent": 100.0 * interval.upper / reference,
                "forecast_msd": msd,
                "forecast_msd_percent": 100.0 * msd / reference,
                "mse_constant_mean": constant,
                "constant_mean_percent": 100.0 * constant / reference,
                "mse_start_zone_bound": bound,
                "start_zone_bound_percent": 100.0 * bound / reference,
                "seed_keys": keys_text(seed_keys),
                "n_resamples": int(n_resamples),
            }
        )
    return pd.DataFrame(rows, columns=POWER_COLUMNS).astype({"q": "Int64", "q_reference": "Int64"})


def value_added_check(
    forecasts: Mapping[str, np.ndarray],
    realized: np.ndarray,
    start_values: np.ndarray,
    tolerance: float,
) -> dict[str, Any]:
    """Error of the value added against the error of the endpoint value.

    Value added: forecast ``f - xT(start)`` against realized ``xT(end) - xT(start)``.
    ``xT(start)`` is the same for every forecaster, so the error equals ``f - xT(end)``;
    in floating point the two differ by rounding only. Reports the largest gap of the
    errors and of the squared errors over all passes, per forecaster and overall.
    """
    per = {}
    for name, forecast in forecasts.items():
        endpoint = forecast - realized
        added = (forecast - start_values) - (realized - start_values)
        per[name] = {
            "error": float(np.abs(endpoint - added).max()),
            "squared_error": float(np.abs(np.square(endpoint) - np.square(added)).max()),
        }
    worst_error = max(entry["error"] for entry in per.values())
    worst_squared = max(entry["squared_error"] for entry in per.values())
    return {
        "rule": "error of the value added (f - xT(start)) - (xT(end) - xT(start)) against "
        "the error of the endpoint value f - xT(end)",
        "max_abs_difference_error": worst_error,
        "max_abs_difference_squared_error": worst_squared,
        "tolerance": tolerance,
        "ok": max(worst_error, worst_squared) <= tolerance,
        "per_forecaster": per,
    }


def tex_significant(value: Any, digits: int = 3) -> str:
    """A number with ``digits`` significant digits, as ``$7.93\\times10^{-4}$``."""
    if value is None or pd.isna(value):
        return tex_small(value)
    if float(value) == 0.0:
        return "$0$"
    mantissa, exponent = f"{float(value):.{digits - 1}e}".split("e")
    return f"${mantissa}\\times10^{{{int(exponent)}}}$"


def _subset_cells(rows: pd.DataFrame, column: str, render: Any) -> list[str]:
    by_subset = rows.set_index("subset")
    return [render(by_subset.loc[subset, column]) for subset in SUBSETS]


def by_outcome_latex(table: pd.DataFrame, decimals: int, notes: Sequence[str]) -> str:
    """Two tabulars: the levels of each forecaster, then the paired ΔMSE."""
    levels = table[table["part"] == FORECASTER_PART]
    header = ["Forecaster", "$q$", "RMSE all", "RMSE completed", "RMSE failed"]
    header += ["share completed", "share failed"]
    group = []
    for name, rows in levels.groupby("model", sort=False):
        line = [tex_text(name), tex_count(rows["q"].iloc[0])]
        line += _subset_cells(rows, "rmse", lambda v: tex_number(v, decimals))
        line += _subset_cells(rows, "share_of_squared_error", lambda v: tex_number(v, 3))[1:]
        group.append(line)
    first = tex_tabular("ll" + "r" * 5, header, [group], notes)

    paired = table[table["part"] == PAIRED_PART]
    header = ["Budget", "Model", "Reference"]
    header += [f"$\\Delta$MSE {subset}" for subset in SUBSETS]
    group = []
    for (budget, model, reference), rows in paired.groupby(
        ["budget", "model", "reference"], sort=False
    ):
        line = [tex_text(budget), tex_text(model), tex_text(reference)]
        by_subset = rows.set_index("subset")
        for subset in SUBSETS:
            cells = [tex_small(by_subset.loc[subset, c]) for c in ("delta_mse", "lower", "upper")]
            line.append(f"{cells[0]} [{cells[1]}, {cells[2]}]")
        group.append(line)
    second = tex_tabular("lll" + "r" * len(SUBSETS), header, [group], [])
    return first + "\n" + second


def power_latex(table: pd.DataFrame, notes: Sequence[str]) -> str:
    """One row per pair: ΔMSE in percent with its interval, and the scale of the split."""
    header = ["Budget", "Model", "Reference", "$\\Delta$MSE (\\%)", "MSD (\\%)"]
    header += ["MSE reference", "MSE constant mean", "start-zone bound"]
    group = []
    for _, row in table.iterrows():
        percent = [
            tex_number(row[c], 2) for c in ("delta_mse_percent", "lower_percent", "upper_percent")
        ]
        line = [tex_text(row["budget"]), tex_text(row["model"]), tex_text(row["reference"])]
        line += [
            f"{percent[0]} [{percent[1]}, {percent[2]}]",
            tex_number(row["forecast_msd_percent"], 2),
        ]
        line += [
            tex_significant(row[c])
            for c in ("mse_reference", "mse_constant_mean", "mse_start_zone_bound")
        ]
        group.append(line)
    return tex_tabular("lll" + "r" * 5, header, [group], notes)


def endpoint_part(job: PosthocJob, saved: Saved6A) -> tuple[list[Path], dict[str, Any]]:
    """The two tables of the predicted endpoint value and the value-added check."""
    dest, controls = job.destination, job.controls
    split = saved.split
    xt_file = dest.path("xt")
    xt = load_xt(xt_file).values
    start_zones = saved.sample["start_zone"].to_numpy()
    realized = zone_metrics.xt_realized(saved.sample["end_zone"].to_numpy(), xt)
    match_ids = saved.sample["match_id"].to_numpy()
    competition_ids = saved.sample["competition_id"].to_numpy()
    forecasts = {n: v[ENDPOINT].to_numpy(dtype=float) for n, v in saved.values.items()}
    errors = {n: v[SQUARED_ERROR].to_numpy(dtype=float) for n, v in saved.values.items()}

    # The saved squared error is (saved forecast - xT(end zone))^2 of the present surface.
    saved_gap = max(
        float(np.abs(errors[n] - np.square(forecasts[n] - realized)).max()) for n in forecasts
    )
    if saved_gap > controls.value_added_tolerance:
        raise StageError(f"the saved squared errors are not those of the surface ({saved_gap})")
    value_added = value_added_check(
        forecasts, realized, xt[start_zones], controls.value_added_tolerance
    )
    if not value_added["ok"]:
        raise StageError(f"the error of the value added differs: {value_added}")

    q = {spec.name: spec.q for spec in dest.models()}
    pairs = endpoint_pairs(job.main, controls)
    seed_keys = (dest.controls.seed_keys[split],)
    bootstrap = {"seed_keys": seed_keys, **job.bootstrap()}
    levels = outcome_levels(errors, saved.completed, match_ids, q)
    paired = outcome_pairs(errors, saved.completed, match_ids, competition_ids, pairs, **bootstrap)
    by_outcome = by_outcome_table(levels, paired)
    power = power_rows(
        forecasts, errors, realized, start_zones, match_ids, competition_ids, pairs, **bootstrap
    )

    shares = levels[levels["subset"] != ALL_PASSES].groupby("model", sort=False)
    share_gap = float((shares["share_of_squared_error"].sum() - 1.0).abs().max())
    if share_gap > controls.share_tolerance:
        raise StageError(f"the shares of the squared error do not add up to 1 ({share_gap})")
    # The rows on all passes must be the published 6A rows of the squared error.
    published = pd.concat(
        [
            pd.read_csv(dest.path("tables") / split / f"{stem}.csv")
            for stem in ("paired_vs_reference", "paired_vs_transition")
        ]
    )
    published = published[published["metric"] == SQUARED_ERROR].set_index(["model", "reference"])
    on_all = paired[paired["subset"] == ALL_PASSES].set_index(["model", "reference"])
    consistency = max(
        float((on_all[c] - published.loc[on_all.index, p]).abs().max())
        for c, p in (("delta_mse", "mean_difference"), ("lower", "lower"), ("upper", "upper"))
    )

    n_completed = int(saved.completed.sum())
    n, n_matches = len(saved.sample), int(pd.unique(match_ids).size)
    level_text = f"{100 * job.level:g}%"
    passes_note = (
        f"Split {split}: {n} sampled passes of {n_matches} matches, {n_completed} completed "
        f"and {n - n_completed} failed (column completed of the pass table)."
    )
    interval_note = (
        f"Intervals: {level_text} match bootstrap on the passes of the subset, "
        f"B = {job.n_resamples}, seed keys {list(seed_keys)} (the keys of 6A)."
    )
    by_outcome_notes = [
        f"{CAPTION_LABEL} (SPEC 7.5). Predicted endpoint value by outcome of the pass.",
        ENDPOINT_WORDS,
        passes_note,
        "share: the part of the sum of the squared errors that falls on the completed or "
        "the failed passes (the two add up to 1).",
        "Delta MSE: model minus reference, lower is better (a negative difference favours "
        "the model). " + interval_note,
    ]
    power_notes = [
        f"{CAPTION_LABEL} (SPEC 7.5). Size of the differences of the predicted endpoint "
        "value, all sampled passes.",
        ENDPOINT_WORDS,
        passes_note,
        "Delta MSE (%): model minus reference as a percent of the MSE of the reference; "
        "the interval is the bootstrap interval of Delta MSE divided by that MSE. " + interval_note,
        "MSD (%): mean squared difference of the two forecasts, percent of the MSE of the "
        "reference.",
        "MSE constant mean: the realized endpoint value against its mean over the passes. "
        "start-zone bound: against its mean over the passes of the same start zone, on the "
        "scored passes themselves (in-sample, optimistic): a bound, not a model.",
    ]
    out = dest.path("tables") / split
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for stem, table, latex in (
        (
            BY_OUTCOME_TABLE,
            by_outcome,
            by_outcome_latex(by_outcome, dest.controls.mean_decimals, by_outcome_notes),
        ),
        (POWER_TABLE, power, power_latex(power, power_notes)),
    ):
        table.to_csv(out / f"{stem}.csv", index=False)
        (out / f"{stem}.tex").write_text(latex)
        files += [out / f"{stem}.csv", out / f"{stem}.tex"]
    record = {
        "label": LABEL,
        "split": split,
        "n": n,
        "n_matches": n_matches,
        "n_completed": n_completed,
        "n_failed": n - n_completed,
        "outcome": "column completed of the pass table, joined on the event id of the sample",
        "xt_file": dest.shown(xt_file),
        "xt_sha256": file_sha256(xt_file),
        "sample": {
            "file": dest.shown(dest.sample_file(split)),
            "event_ids_sha256": read_json(dest.sample_record_file(split))["event_ids_sha256"],
        },
        "pairs": [asdict(pair) for pair in pairs],
        "value_added": value_added,
        "saved_squared_error": {
            "max_abs_difference": saved_gap,
            "tolerance": controls.value_added_tolerance,
        },
        "shares": {"max_abs_deviation_from_1": share_gap, "tolerance": controls.share_tolerance},
        "consistency_with_published_6a": {
            "rule": "delta MSE and interval on all passes against the rows of the squared "
            "error in paired_vs_reference.csv and paired_vs_transition.csv",
            "max_abs_difference": consistency,
        },
        "bootstrap": {**job.bootstrap(), "seed_keys": list(seed_keys), "stream": "bootstrap"},
        "tables": [dest.shown(file) for file in files],
        **job.provenance(),
    }
    record_file = out / ENDPOINT_RECORD
    write_json(record_file, record)
    return [*files, record_file], record


# ----- the stages ----------------------------------------------------------------------


def run(job: PosthocJob, split: str, *, locked: bool) -> list[Path]:
    """All tables of ``split``: Phase 5, then the parts of the saved 6A outputs."""
    job.provenance()
    out = job.tables_dir(split)
    phase5_files, phase5_record = phase5_part(job, split, locked=locked)
    endpoint_record_file = job.destination.path("tables") / split / ENDPOINT_RECORD
    saved = read_6a(job, split, locked=locked, output=endpoint_record_file)
    relabel_files, relabel = relabel_part(job, saved)
    destination_files, destination_record = destination_part(job, saved)
    endpoint_files, endpoint = endpoint_part(job, saved)
    files = [*phase5_files, *destination_files]
    record = {
        "label": LABEL,
        "split": split,
        "phase5": phase5_record,
        "destination": destination_record,
        "bootstrap": {
            **job.bootstrap(),
            "stream": "bootstrap",
            "phase5_seed_keys": job.main.seed_keys,
            "destination_seed_keys": job.destination.controls.seed_keys,
        },
        "tables": [job.shown(file) for file in files],
        "other_outputs": {
            "endpoint_value": [job.shown(file) for file in endpoint_files],
            "relabel": [job.shown(file) for file in relabel_files],
        },
        "checks": {
            "phase5_reproduced": phase5_record["reproduction_of_phase5"]["identical"],
            "relabel_max_abs_difference": relabel["max_abs_difference"],
            "value_added_max_abs_difference": max(
                endpoint["value_added"]["max_abs_difference_error"],
                endpoint["value_added"]["max_abs_difference_squared_error"],
            ),
        },
        **job.provenance(),
    }
    record_file = out / POSTHOC_RECORD
    write_json(record_file, record)
    return [*files, record_file, *relabel_files, *endpoint_files]


def stage_validation(job: PosthocJob) -> list[Path]:
    """The validation split; reads no locked file."""
    split = job.destination.controls.validation_split
    if open_split(job.destination, split):
        raise StageError(f"the validation split {split} is a locked split")
    return run(job, split, locked=False)


def _git_text(folder: Path, *arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(folder), *arguments], capture_output=True, text=True, check=False
    )


def check_running_code(
    job: PosthocJob, script: Path | None = None, code_repo: Path | None = None
) -> None:
    """Refuse a final run whose ``repo`` is not the repository of the running code.

    The lock compares ``job.repo`` with its last commit, which says something about the
    code that runs only if this module and ``script`` are tracked files of it, and the
    results and the access log must be written to that repository (``root``). With
    ``code_repo`` (tests on a toy project only) that folder is taken as the repository
    of the code.
    """
    repo = job.repo.resolve()
    if code_repo is None:
        for file in (Path(__file__), *([] if script is None else [script])):
            file = Path(file).resolve()
            top = _git_text(file.parent, "rev-parse", "--show-toplevel")
            if top.returncode != 0 or Path(top.stdout.strip()).resolve() != repo:
                raise StageError(
                    f"refused: {file} is not in the repository {repo} (run it without --repo)"
                )
            if _git_text(repo, "ls-files", "--error-unmatch", "--", str(file)).returncode != 0:
                raise StageError(f"refused: the running code file {file} is not tracked in {repo}")
    elif Path(code_repo).resolve() != repo:
        raise StageError(f"refused: the repository {repo} is not the one of the code")
    if job.root.resolve() != repo:
        raise StageError(
            f"refused: the final run writes to the repository of the code, and the root "
            f"{job.root} is another folder (run it without --root)"
        )


def stage_final(
    job: PosthocJob, *, script: Path | None = None, code_repo: Path | None = None
) -> list[Path]:
    """The split of the verdict and the external competitions, one time.

    Before anything is read: the running code is the last commit of ``job.repo``
    (``check_running_code`` and the lock of ``cylmix.decision.destination`` for both
    locked splits), and no final run was done before (no final record, and no row of
    the access log names an output of this stage). Then every per-pass file of a locked
    split is logged before it is read.
    """
    if not job.final:
        raise StageError("the final run needs a job with final = True")
    started = datetime.now(UTC).isoformat(timespec="seconds")
    main, dest = job.main, job.destination
    split, external = main.verdict_split, main.external_split
    check_running_code(job, script, code_repo)
    for locked_split in (split, external):
        if not open_split(dest, locked_split):
            raise StageError(f"the split {locked_split} is not a locked split")
    done_file = job.tables_dir(split) / FINAL_RECORD
    outputs = {
        job.shown(job.tables_dir(split) / f"{PHASE5_TABLE}.csv"),
        job.shown(dest.path("tables") / split / ENDPOINT_RECORD),
    }
    log = dest.path("access_log")
    logged = (logged_outputs(log, split) | logged_outputs(log, external)) & outputs
    if done_file.exists() or logged:
        raise StageError(
            f"refused: the final run of {split} was done ({job.shown(done_file)}, "
            f"logged outputs {sorted(logged)})"
        )
    files = run(job, split, locked=True)
    write_json(
        done_file,
        {
            "label": LABEL,
            "split": split,
            "external_split": external,
            "outputs": [job.shown(file) for file in files],
            "started_utc": started,
            "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_commit": git_state(job.repo)["git_commit"],
            **job.provenance(),
        },
    )
    return [*files, done_file]
