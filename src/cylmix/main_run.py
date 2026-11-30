"""Run the main experiment: fits, validation scores, controls and the final scoring.

The work is a list of tasks, one fit or one scoring each. A task runs
``scripts/03_fit.py`` or ``scripts/score_model.py`` as its own process, with its output
in one log file, one task at a time. Stages:

- ``fit``: the models of ``configs/budgets.yaml`` on the training rows.
- ``score-val``: every fitted model on the validation rows.
- ``controls``: the floor model IND-1, the direction shuffle NC1 and a second fit of
  the models of the central comparison with other seed streams (SPEC section 8).
- ``final``: the main models on the locked splits. Each model and split is scored once.

A stage can be started again. A task is skipped when its outputs exist and belong to the
present inputs: for a fit the same controls (``controls_sha256`` of the fit report), the
same passes file, the same seed and stream keys and the model file of the report; for a
scoring the same model file and the same scoring controls. An output that exists and
does not belong to the present inputs is ``stale``: it is never used and never
overwritten without ``overwrite_stale``.

The outputs of the controls stay out of the folders of the main models, so the tables of
the main experiment do not read them.
"""

import csv
import json
import logging
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cylmix.config import load_config
from cylmix.data import load_passes
from cylmix.data.load import LOCKED_SPLITS
from cylmix.data.split import TRAIN
from cylmix.em import NUMERICAL_FAILURE
from cylmix.fitting import check_family, controls_sha256, fit_controls
from cylmix.models import model_from_json
from cylmix.provenance import file_sha256
from cylmix.scoring import ScoringControls
from cylmix.seeds import stream
from cylmix.stats import paired_bootstrap

logger = logging.getLogger(__name__)

FIT_SCRIPT = "03_fit.py"
SCORE_SCRIPT = "score_model.py"
STAGES: tuple[str, ...] = ("fit", "score-val", "controls", "final")

# States of a task after a stage.
DONE = "done"
SKIPPED = "skipped"
STALE = "stale"
ERROR = "error"
BLOCKED = "blocked"
REFUSED = "refused"
FAILED_FIT = NUMERICAL_FAILURE

ID_COLUMNS: tuple[str, ...] = ("event_id", "match_id", "competition_id")
MODEL_COLUMNS: tuple[str, ...] = ("s_x", "s_y", "ell", "theta")
SPLIT_COLUMN = "split"
# Metrics of the score summaries that the run summary and the controls read.
SUMMARY_METRICS: tuple[str, ...] = ("J_B", "F_B")
FLOOR_METRICS: tuple[str, ...] = ("J", "F", "J_B", "F_B")
BOOTSTRAP_METRIC = "J"


class StageError(RuntimeError):
    """A stage cannot start (for example the final scoring on a tree with changes)."""


@dataclass(frozen=True)
class ModelSpec:
    """One model: family and number of components."""

    family: str
    K: int

    @property
    def name(self) -> str:
        return f"{self.family}-{self.K}"


def _specs(entries: Sequence[Mapping[str, Any]]) -> tuple[ModelSpec, ...]:
    return tuple(ModelSpec(check_family(str(e["family"])), int(e["K"])) for e in entries)


def main_models(budgets: Mapping[str, Any], family_order: Sequence[str]) -> tuple[ModelSpec, ...]:
    """The models of the main experiment in fitting order.

    Per family in ``family_order``, by growing K: the K of every budget, and for a family
    of the equal-K comparison also its K of ``equal_k_ablation``. With the budgets of this
    project these are 24 models.
    """
    models = []
    for family in family_order:
        check_family(family)
        ks = {int(budget["K"][family]) for budget in budgets["budgets"].values()}
        ks |= {int(k) for k in budgets.get("equal_k_ablation", {}).get(family, [])}
        models += [ModelSpec(family, k) for k in sorted(ks)]
    return tuple(models)


def budget_pairs(
    budgets: Mapping[str, Any], family: str, reference: str
) -> list[tuple[str, ModelSpec, ModelSpec]]:
    """Per budget: its name, the model of ``family`` and the model of ``reference``."""
    return [
        (
            name,
            ModelSpec(family, int(budget["K"][family])),
            ModelSpec(reference, int(budget["K"][reference])),
        )
        for name, budget in budgets["budgets"].items()
    ]


@dataclass(frozen=True)
class RunControls:
    """Settings of the run, read from the block ``fits`` of the main experiment config.

    All paths are relative to the project folder.
    """

    passes: str
    numerics: str
    experiment: str
    budgets: str
    models_dir: str
    scores_dir: str
    summaries_dir: str
    logs_dir: str
    run_summary: str
    final_summary: str
    access_log: str
    family_order: tuple[str, ...]
    fit_jobs: int
    score_jobs: int
    validation_split: str
    final_splits: tuple[str, ...]
    controls_dir: str
    control_data_dir: str
    floor: ModelSpec
    nc1_models: tuple[ModelSpec, ModelSpec]
    nc1_stream_key: int
    nc1_shuffle_stream: str
    nc1_bootstrap_key: int
    replicate_family: str
    replicate_reference: str
    replicate_stream_key: int
    replicate_metric: str

    def __post_init__(self) -> None:
        if self.fit_jobs < 1 or self.score_jobs < 1:
            raise ValueError("fit_jobs and score_jobs must be at least 1")
        if self.validation_split in LOCKED_SPLITS or self.validation_split == TRAIN:
            raise ValueError(f"{self.validation_split!r} is not a validation split")
        for split in self.final_splits:
            if split not in LOCKED_SPLITS:
                raise ValueError(f"the final scoring is for the locked splits, got {split!r}")
        if self.nc1_stream_key == self.replicate_stream_key:
            raise ValueError("NC1 and the seed replicate need two stream keys")

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any]) -> "RunControls":
        """Build the settings from the content of the main experiment config."""
        fits = config["fits"]
        paths, controls = fits["paths"], fits["controls"]
        nc1, replicate = controls["nc1"], controls["seed_replicate"]
        reference, model = _specs([nc1["reference"], nc1["model"]])
        return cls(
            passes=str(paths["passes"]),
            numerics=str(paths["numerics"]),
            experiment=str(paths["experiment"]),
            budgets=str(paths["budgets"]),
            models_dir=str(paths["models"]),
            scores_dir=str(paths["scores"]),
            summaries_dir=str(paths["summaries"]),
            logs_dir=str(paths["logs"]),
            run_summary=str(paths["run_summary"]),
            final_summary=str(paths["final_summary"]),
            access_log=str(paths["access_log"]),
            family_order=tuple(str(family) for family in fits["family_order"]),
            fit_jobs=int(fits["fit_jobs"]),
            score_jobs=int(fits["score_jobs"]),
            validation_split=str(fits["validation_split"]),
            final_splits=tuple(str(split) for split in fits["final_splits"]),
            controls_dir=str(paths["controls"]),
            control_data_dir=str(paths["control_data"]),
            floor=_specs([controls["floor"]])[0],
            nc1_models=(reference, model),
            nc1_stream_key=int(nc1["stream_key"]),
            nc1_shuffle_stream=str(nc1["shuffle_stream"]),
            nc1_bootstrap_key=int(nc1["bootstrap_key"]),
            replicate_family=check_family(str(replicate["family"])),
            replicate_reference=check_family(str(replicate["reference"])),
            replicate_stream_key=int(replicate["stream_key"]),
            replicate_metric=str(replicate["metric"]),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RunControls":
        """Read the main experiment config file."""
        return cls.from_mapping(load_config(path))


@dataclass(frozen=True)
class Run:
    """One run: the settings, the project folder and the folder of the scripts.

    ``root`` holds ``data/``, ``results/`` and the config files that the settings name.
    ``repo`` is the git repository of the code (the final scoring reads its state).
    """

    controls: RunControls
    root: Path
    scripts_dir: Path
    repo: Path
    python: str = sys.executable

    def path(self, relative: str | Path) -> Path:
        return self.root / relative

    @property
    def numerics(self) -> dict[str, Any]:
        return load_config(self.path(self.controls.numerics))

    @property
    def budgets(self) -> dict[str, Any]:
        return load_config(self.path(self.controls.budgets))

    @property
    def master_seed(self) -> int:
        return int(load_config(self.path(self.controls.experiment))["master_seed"])

    def models(self) -> tuple[ModelSpec, ...]:
        return main_models(self.budgets, self.controls.family_order)

    # Folders of one group of models: "" is the main experiment, any other name is a
    # control, kept in sub-folders that the tables of the main experiment do not read.
    def models_dir(self, group: str = "") -> Path:
        return self.path(self.controls.models_dir) / group

    def scores_dir(self, group: str = "") -> Path:
        return self.path(self.controls.scores_dir) / group

    def summaries_dir(self, group: str = "") -> Path:
        return self.path(self.controls.summaries_dir) / group

    def model_file(self, name: str, group: str = "") -> Path:
        return self.models_dir(group) / f"{name}.json"

    def fit_report_file(self, name: str, group: str = "") -> Path:
        return self.models_dir(group) / f"{name}.fit.json"

    def scores_file(self, name: str, split: str, group: str = "") -> Path:
        return self.scores_dir(group) / f"{name}__{split}.parquet"

    def summary_file(self, name: str, split: str, group: str = "") -> Path:
        return self.summaries_dir(group) / f"{name}__{split}.json"

    def log_file(self, kind: str, name: str, group: str = "") -> Path:
        return self.path(self.controls.logs_dir) / group / f"{kind}_{name}.log"


@dataclass(frozen=True)
class Task:
    """One fit or one scoring: its command, its log file and what tells its state."""

    kind: str
    label: str
    command: tuple[str, ...]
    log_file: Path
    state: Callable[[], str]


@dataclass(frozen=True)
class Outcome:
    """Result of one task: its state, the exit code (``None`` if not run) and the time."""

    task: Task
    state: str
    returncode: int | None = None
    seconds: float = 0.0


def read_json(path: str | Path) -> dict[str, Any] | None:
    """Content of a JSON file, or ``None`` if it is absent, cut short or not a mapping."""
    try:
        content = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    return content if isinstance(content, dict) else None


# ----- fits ----------------------------------------------------------------------------


def fit_state(
    run: Run,
    spec: ModelSpec,
    *,
    group: str = "",
    passes: Path | None = None,
    stream_keys: Sequence[int] = (),
) -> str:
    """State of a fit from its files: ``done``, ``numerical-failure``, ``stale`` or ``""``.

    ``""`` means that there is no fit report. ``stale`` means that a report exists and
    was made with other controls, another passes file, another seed or other stream
    keys, or that its model file is not the one it describes.
    """
    report = read_json(run.fit_report_file(spec.name, group))
    if report is None:
        return STALE if run.fit_report_file(spec.name, group).exists() else ""
    passes = run.path(run.controls.passes) if passes is None else passes
    expected = controls_sha256(fit_controls(spec.family, run.numerics))
    same = (
        report.get("controls_sha256") == expected
        and report.get("data", {}).get("sha256") == file_sha256(passes)
        and report.get("master_seed") == run.master_seed
        and list(report.get("stream_keys", [])) == [int(key) for key in stream_keys]
    )
    if not same:
        return STALE
    if report.get("status") == NUMERICAL_FAILURE:
        return FAILED_FIT
    model = run.model_file(spec.name, group)
    if not model.exists() or report.get("model_sha256") != file_sha256(model):
        return STALE
    return DONE


def fit_task(
    run: Run,
    spec: ModelSpec,
    *,
    group: str = "",
    passes: Path | None = None,
    stream_keys: Sequence[int] = (),
) -> Task:
    """The task that fits ``spec`` on the training rows of ``passes`` for the group ``group``."""
    passes = run.path(run.controls.passes) if passes is None else passes
    command = [
        run.python,
        str(run.scripts_dir / FIT_SCRIPT),
        spec.family,
        str(spec.K),
        str(passes),
        str(run.models_dir(group)),
        "--numerics",
        str(run.path(run.controls.numerics)),
        "--experiment",
        str(run.path(run.controls.experiment)),
        "--repo",
        str(run.repo),
        "--jobs",
        str(run.controls.fit_jobs),
    ]
    if stream_keys:
        command += ["--stream-keys", *(str(int(key)) for key in stream_keys)]
    return Task(
        kind="fit",
        label=f"fit {group + '/' if group else ''}{spec.name}",
        command=tuple(command),
        log_file=run.log_file("fit", spec.name, group),
        state=lambda: fit_state(run, spec, group=group, passes=passes, stream_keys=stream_keys),
    )


# ----- scores --------------------------------------------------------------------------


def score_state(run: Run, name: str, split: str, *, group: str = "") -> str:
    """State of a scoring from its files: ``done``, ``stale`` or ``""`` (no output).

    ``stale``: a summary or a per-pass table exists and does not belong to the present
    model file, split and scoring controls, or one of the two files is absent.
    """
    summary_file = run.summary_file(name, split, group)
    scores_file = run.scores_file(name, split, group)
    if not summary_file.exists() and not scores_file.exists():
        return ""
    summary = read_json(summary_file)
    model = run.model_file(name, group)
    if summary is None or not scores_file.exists() or not model.exists():
        return STALE
    scoring = asdict(ScoringControls.from_mapping(run.numerics["scoring"]))
    same = (
        summary.get("model_sha256") == file_sha256(model)
        and summary.get("split") == split
        and summary.get("master_seed") == run.master_seed
        and summary.get("config", {}).get("scoring") == scoring
    )
    return DONE if same else STALE


def score_task(
    run: Run,
    name: str,
    split: str,
    *,
    group: str = "",
    passes: Path | None = None,
    final: bool = False,
) -> Task:
    """The task that scores the model ``name`` of ``group`` on ``split``."""
    passes = run.path(run.controls.passes) if passes is None else passes
    command = [
        run.python,
        str(run.scripts_dir / SCORE_SCRIPT),
        str(run.model_file(name, group)),
        "--split",
        split,
        "--passes",
        str(passes),
        "--scores-dir",
        str(run.scores_dir(group)),
        "--results-dir",
        str(run.summaries_dir(group)),
        "--access-log",
        str(run.path(run.controls.access_log)),
        "--numerics",
        str(run.path(run.controls.numerics)),
        "--experiment",
        str(run.path(run.controls.experiment)),
        "--repo",
        str(run.repo),
        "--jobs",
        str(run.controls.score_jobs),
    ]
    if final:
        command.append("--final")
    return Task(
        kind="score",
        label=f"score {group + '/' if group else ''}{name} on {split}",
        command=tuple(command),
        log_file=run.log_file(f"score_{split}", name, group),
        state=lambda: score_state(run, name, split, group=group),
    )


# ----- running -------------------------------------------------------------------------


def run_command(task: Task, cwd: str | Path) -> int:
    """Run the command of a task with its output in the log file of the task."""
    task.log_file.parent.mkdir(parents=True, exist_ok=True)
    with task.log_file.open("w") as log:
        done = subprocess.run(
            task.command, cwd=str(cwd), stdout=log, stderr=subprocess.STDOUT, check=False
        )
    return done.returncode


def run_tasks(
    run: Run,
    tasks: Sequence[Task],
    *,
    overwrite_stale: bool = False,
    blocked: Callable[[Task], bool] = lambda task: False,
    execute: Callable[[Task], int] | None = None,
) -> list[Outcome]:
    """Run the tasks one after the other; outcomes in task order.

    A task whose outputs belong to the present inputs is skipped. A task with a stale
    output is not run, and its output is not used, unless ``overwrite_stale``. The state
    after a command is read from the files of the task, so an exit code alone never
    counts as success.
    """
    execute = execute or (lambda task: run_command(task, run.root))
    outcomes = []
    for task in tasks:
        before = task.state()
        if blocked(task):
            logger.warning("%s: blocked, an input does not exist", task.label)
            outcomes.append(Outcome(task, BLOCKED))
            continue
        if before in (DONE, FAILED_FIT):
            logger.info("%s: finished before (%s), skipped", task.label, before)
            outcomes.append(Outcome(task, SKIPPED))
            continue
        if before == STALE and not overwrite_stale:
            logger.warning(
                "%s: an output exists that was made with other inputs or controls. It is "
                "not used and not replaced (--overwrite-stale replaces it)",
                task.label,
            )
            outcomes.append(Outcome(task, STALE))
            continue
        start = time.perf_counter()
        returncode = execute(task)
        seconds = time.perf_counter() - start
        state = task.state() or ERROR
        if state == STALE:
            state = ERROR
        level = logging.INFO if state == DONE else logging.WARNING
        logger.log(level, "%s: %s (exit code %d, %.1f s)", task.label, state, returncode, seconds)
        outcomes.append(Outcome(task, state, returncode, seconds))
    return outcomes


def _chosen(models: Sequence[ModelSpec], names: Sequence[str] | None) -> list[ModelSpec]:
    if not names:
        return list(models)
    known = {model.name: model for model in models}
    unknown = [name for name in names if name not in known]
    if unknown:
        raise ValueError(f"not models of this stage: {unknown}; expected some of {list(known)}")
    return [known[name] for name in names]


def stage_fit(run: Run, names: Sequence[str] | None = None, **options: Any) -> list[Outcome]:
    """Fit the main models, in the order of ``main_models``."""
    tasks = [fit_task(run, spec) for spec in _chosen(run.models(), names)]
    return run_tasks(run, tasks, **options)


def stage_score(
    run: Run, split: str, names: Sequence[str] | None = None, **options: Any
) -> list[Outcome]:
    """Score every fitted main model on ``split`` (not a locked split)."""
    if split in LOCKED_SPLITS:
        raise StageError(f"the split {split!r} is locked: it is scored by the stage 'final'")
    specs = _chosen(run.models(), names)
    tasks = [score_task(run, spec.name, split) for spec in specs]
    unfitted = {
        task.label for spec, task in zip(specs, tasks, strict=True) if fit_state(run, spec) != DONE
    }
    return run_tasks(run, tasks, blocked=lambda task: task.label in unfitted, **options)


# ----- controls ------------------------------------------------------------------------


def shuffle_directions(
    passes: pd.DataFrame, master_seed: int, shuffle_stream: str, splits: Sequence[str]
) -> pd.DataFrame:
    """Copy of ``passes`` with theta permuted across the passes of each split (NC1).

    The permutation of split number i of ``splits`` comes from the seed stream
    ``stream(master_seed, shuffle_stream, i)``. The rows keep their start position, their
    length and their identifiers; only the direction moves, and only inside its split.
    So the link between direction and (s, ell) is removed and each split keeps its own
    set of directions.
    """
    out = passes.copy()
    theta = out["theta"].to_numpy(dtype=float).copy()
    labels = out[SPLIT_COLUMN].to_numpy()
    for index, split in enumerate(splits):
        rows = np.flatnonzero(labels == split)
        rng = np.random.default_rng(stream(master_seed, shuffle_stream, index))
        theta[rows] = theta[rows[rng.permutation(rows.shape[0])]]
    out["theta"] = theta
    return out


def nc1_passes_file(run: Run) -> Path:
    return run.path(run.controls.control_data_dir) / "nc1" / "passes.parquet"


def build_nc1_passes(run: Run) -> Path:
    """Write the table of the NC1 control: training and validation rows with shuffled theta.

    The file holds the identifiers, the model columns and the split of each row and
    nothing else. It is written again on every call: it depends only on the passes file,
    the master seed and the stream name, so its bytes do not change.
    """
    splits = (TRAIN, run.controls.validation_split)
    columns = [*ID_COLUMNS, *MODEL_COLUMNS, SPLIT_COLUMN]
    passes = load_passes(run.path(run.controls.passes), splits=splits, columns=columns)
    shuffled = shuffle_directions(passes, run.master_seed, run.controls.nc1_shuffle_stream, splits)
    target = nc1_passes_file(run)
    target.parent.mkdir(parents=True, exist_ok=True)
    shuffled.to_parquet(target, index=False)
    return target


def nc1_result(run: Run) -> dict[str, Any]:
    """Paired match bootstrap of ``J`` of the two NC1 models on the shuffled validation rows.

    ``J`` is the log-density of a pass, ``log p(s, ell, theta)``. Only this score is used:
    a pass with a shuffled direction can end off the pitch, where the scores of the
    conditioned model are not defined.
    """
    controls = run.controls
    reference, model = controls.nc1_models
    passes_file = nc1_passes_file(run)
    rows = load_passes(
        passes_file,
        splits=controls.validation_split,
        columns=[*ID_COLUMNS, *MODEL_COLUMNS, SPLIT_COLUMN],
    )
    z = rows[["s_x", "s_y", "ell"]].to_numpy(dtype=float)
    theta = rows["theta"].to_numpy(dtype=float)
    values, fits = {}, {}
    for spec in (reference, model):
        file = run.model_file(spec.name, "controls/nc1")
        values[spec.name] = model_from_json(file.read_text()).log_prob(z, theta)
        report = read_json(run.fit_report_file(spec.name, "controls/nc1")) or {}
        fits[spec.name] = {
            "model_sha256": file_sha256(file),
            "status": report.get("status"),
            "flagged": report.get("flagged"),
            "training_log_likelihood": report.get("log_likelihood"),
            "mean_" + BOOTSTRAP_METRIC: float(values[spec.name].mean()),
            "n_non_finite": int((~np.isfinite(values[spec.name])).sum()),
        }
    interval = paired_bootstrap(
        values[model.name],
        values[reference.name],
        rows["match_id"].to_numpy(),
        rows["competition_id"].to_numpy(),
        master_seed=run.master_seed,
        seed_keys=(controls.nc1_bootstrap_key,),
    )
    return {
        "control": "NC1, direction shuffle",
        "metric": BOOTSTRAP_METRIC,
        "difference": f"{model.name} minus {reference.name}",
        "split": controls.validation_split,
        "n_passes": int(theta.shape[0]),
        "n_matches": int(interval.n_matches),
        "mean_difference": float(interval.mean_difference),
        "lower": float(interval.lower),
        "upper": float(interval.upper),
        "interval_contains_zero": bool(interval.lower <= 0.0 <= interval.upper),
        "n_resamples": int(interval.n_resamples),
        "master_seed": run.master_seed,
        "seeds": {
            "shuffle_stream": controls.nc1_shuffle_stream,
            "shuffle_keys": {TRAIN: 0, controls.validation_split: 1},
            "fit_stream_keys": [controls.nc1_stream_key],
            "bootstrap_stream": "bootstrap",
            "bootstrap_keys": [controls.nc1_bootstrap_key],
        },
        "passes_file": str(passes_file.relative_to(run.root)),
        "passes_sha256": file_sha256(passes_file),
        "models": fits,
    }


def _means(run: Run, name: str, split: str, group: str = "") -> dict[str, Any] | None:
    summary = read_json(run.summary_file(name, split, group))
    if summary is None or score_state(run, name, split, group=group) != DONE:
        return None
    return summary["mean"]


def floor_result(run: Run) -> dict[str, Any]:
    """Every fitted main model against the floor model on the validation rows."""
    split, floor = run.controls.validation_split, run.controls.floor
    base = _means(run, floor.name, split, "controls/floor")
    rows = {}
    for spec in run.models():
        means = _means(run, spec.name, split)
        values = [
            None if m is None else m.get(metric) for m in (base, means) for metric in FLOOR_METRICS
        ]
        if any(value is None for value in values):
            # No score summary, or a mean that is not finite (written as null).
            rows[spec.name] = None
            continue
        gains = {metric: means[metric] - base[metric] for metric in FLOOR_METRICS}
        rows[spec.name] = {**gains, "beats_floor": all(gain > 0.0 for gain in gains.values())}
    scored = [row for row in rows.values() if row is not None]
    return {
        "control": "floor",
        "floor_model": floor.name,
        "split": split,
        "metrics": list(FLOOR_METRICS),
        "floor_mean": None if base is None else {metric: base[metric] for metric in FLOOR_METRICS},
        "model_minus_floor": rows,
        "n_models_scored": len(scored),
        "n_models_missing": len(rows) - len(scored),
        "all_beat_floor": bool(scored) and all(row["beats_floor"] for row in scored),
    }


def replicate_result(run: Run) -> dict[str, Any]:
    """Main fit against the fit with other seed streams, per model and per budget.

    Per budget, the difference of the validation score between the comparison family and
    the reference family is given for both main fits, both replicate fits and the two
    mixed pairs. The spread of the four values shows how much of a difference between
    the families can come from the start of the fits alone.
    """
    controls = run.controls
    split, metric, group = controls.validation_split, controls.replicate_metric, "replicate"

    def one(name: str, where: str) -> dict[str, Any] | None:
        report = read_json(run.fit_report_file(name, where))
        means = _means(run, name, split, where)
        if report is None or means is None:
            return None
        return {
            "training_log_likelihood": report.get("log_likelihood"),
            "final_log_likelihood_range": report.get("final_log_likelihood_range"),
            "flagged": report.get("flagged"),
            **{key: means[key] for key in SUMMARY_METRICS},
        }

    models, budgets = {}, {}
    for budget, model, reference in budget_pairs(
        run.budgets, controls.replicate_family, controls.replicate_reference
    ):
        for spec in (model, reference):
            models[spec.name] = {"main": one(spec.name, ""), "replicate": one(spec.name, group)}
        pairs = {}
        for label, a, b in (
            ("main_main", "main", "main"),
            ("replicate_replicate", "replicate", "replicate"),
            ("main_replicate", "main", "replicate"),
            ("replicate_main", "replicate", "main"),
        ):
            first, second = models[model.name][a], models[reference.name][b]
            values = [None if fit is None else fit.get(metric) for fit in (first, second)]
            pairs[label] = None if None in values else values[0] - values[1]
        known = [value for value in pairs.values() if value is not None]
        budgets[budget] = {
            "difference": f"{model.name} minus {reference.name}",
            "pairs_are": "fit of the first model, fit of the second model",
            **pairs,
            "range_of_the_pairs": (max(known) - min(known)) if len(known) == len(pairs) else None,
        }
    return {
        "control": "seed replicate",
        "split": split,
        "metric": metric,
        "master_seed": run.master_seed,
        "replicate_stream_keys": [controls.replicate_stream_key],
        "models": models,
        "budgets": budgets,
    }


def replicate_models(run: Run) -> list[ModelSpec]:
    """Models of the seed replicate: both families of the central comparison at every budget."""
    controls = run.controls
    pairs = budget_pairs(run.budgets, controls.replicate_family, controls.replicate_reference)
    return [pair[2] for pair in pairs] + [pair[1] for pair in pairs]


def _write_json(path: Path, content: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(content, indent=1, allow_nan=False) + "\n")


def stage_controls(
    run: Run, parts: Sequence[str] = ("floor", "nc1", "replicate"), **options: Any
) -> list[Outcome]:
    """Fit and score the control models and write the three result files of the controls."""
    controls = run.controls
    split = controls.validation_split
    folder = run.path(controls.controls_dir)
    outcomes: list[Outcome] = []

    def scored(specs: Sequence[ModelSpec], group: str, keys: Sequence[int] = ()) -> None:
        fits = run_tasks(
            run, [fit_task(run, s, group=group, stream_keys=keys) for s in specs], **options
        )
        usable = [
            spec for spec in specs if fit_state(run, spec, group=group, stream_keys=keys) == DONE
        ]
        scores = run_tasks(
            run, [score_task(run, s.name, split, group=group) for s in usable], **options
        )
        outcomes.extend([*fits, *scores])

    if "floor" in parts:
        scored([controls.floor], "controls/floor")
        _write_json(folder / "floor.json", floor_result(run))
    if "nc1" in parts:
        passes = build_nc1_passes(run)
        keys = (controls.nc1_stream_key,)
        tasks = [
            fit_task(run, spec, group="controls/nc1", passes=passes, stream_keys=keys)
            for spec in controls.nc1_models
        ]
        outcomes.extend(run_tasks(run, tasks, **options))
        if all(task.state() == DONE for task in tasks):
            _write_json(folder / "nc1.json", nc1_result(run))
        else:
            logger.warning("NC1: a fit is missing, nc1.json is not written")
    if "replicate" in parts:
        scored(replicate_models(run), "replicate", (controls.replicate_stream_key,))
        _write_json(folder / "seed_replicate.json", replicate_result(run))
    return outcomes


# ----- final scoring -------------------------------------------------------------------


def git(repo: Path, *arguments: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), *arguments], check=True, capture_output=True, text=True
    )
    return done.stdout.strip()


def logged_accesses(run: Run) -> set[tuple[str, str]]:
    """``(model file name, split)`` of every row of the access log of the locked splits."""
    log = run.path(run.controls.access_log)
    if not log.exists():
        return set()
    with log.open(newline="") as f:
        return {(Path(row["model_file"]).name, row["split"]) for row in csv.DictReader(f)}


def final_problems(run: Run, specs: Sequence[ModelSpec]) -> list[str]:
    """Reasons why the final scoring must not start. An empty list means it can start.

    The final scoring needs a tree without changes in tracked files, every model file
    and fit report in the commit, and a finished fit with the present controls for every
    model. Then the commit that the access log records holds the code, the controls and
    the models that were scored.
    """
    problems = []
    if git(run.repo, "status", "--porcelain", "--untracked-files=no"):
        problems.append("the git tree has changes in tracked files: commit them first")
    for spec in specs:
        if fit_state(run, spec) != DONE:
            problems.append(f"{spec.name}: no finished fit with the present controls")
            continue
        for file in (run.model_file(spec.name), run.fit_report_file(spec.name)):
            tracked = subprocess.run(
                ["git", "-C", str(run.repo), "ls-files", "--error-unmatch", str(file.resolve())],
                capture_output=True,
                check=False,
            )
            if tracked.returncode != 0:
                problems.append(f"{file.name} is not in the commit: add and commit it first")
    return problems


def stage_final(run: Run, names: Sequence[str] | None = None) -> list[Outcome]:
    """Score the main models on the locked splits, each model and split one time.

    A model and split with a row in the access log or with an output file is refused: a
    locked split is read once per model. Nothing is ever overwritten in this stage.
    """
    specs = _chosen(run.models(), names)
    problems = final_problems(run, specs)
    if problems:
        raise StageError("the final scoring does not start:\n  " + "\n  ".join(problems))
    outcomes = []
    for split in run.controls.final_splits:
        for spec in specs:
            task = score_task(run, spec.name, split, final=True)
            seen = (run.model_file(spec.name).name, split) in logged_accesses(run)
            exists = (
                run.summary_file(spec.name, split).exists()
                or run.scores_file(spec.name, split).exists()
            )
            if seen or exists:
                logger.warning(
                    "%s: refused, %s",
                    task.label,
                    "it is in the access log" if seen else "an output exists",
                )
                outcomes.append(Outcome(task, REFUSED))
                continue
            start = time.perf_counter()
            returncode = run_command(task, run.root)
            state = DONE if returncode == 0 and task.state() == DONE else ERROR
            outcomes.append(Outcome(task, state, returncode, time.perf_counter() - start))
            logger.info("%s: %s (exit code %d)", task.label, state, returncode)
    return outcomes


# ----- summary -------------------------------------------------------------------------


def fit_row(run: Run, name: str, group: str = "") -> dict[str, Any]:
    """The fields of a fit report that the run summary shows."""
    report = read_json(run.fit_report_file(name, group)) or {}
    return {
        "model": f"{group + '/' if group else ''}{name}",
        "status": report.get("status"),
        "flagged": report.get("flagged"),
        "safeguards_final": report.get("safeguards_final"),
        "iterations": report.get("iterations"),
        "log_likelihood": report.get("log_likelihood"),
        "final_log_likelihood_range": report.get("final_log_likelihood_range"),
        "n_search_runs_at_limit": sum(
            run_["status"] != "converged" for run_ in report.get("short_runs", [])
        ),
        "wall_seconds": report.get("wall_seconds"),
        "controls_sha256": report.get("controls_sha256"),
    }


def score_row(run: Run, name: str, split: str, group: str = "") -> dict[str, Any]:
    """The fields of a score summary that the run summary shows."""
    summary = read_json(run.summary_file(name, split, group)) or {}
    check = summary.get("quadrature_check", {})
    non_finite = summary.get("non_finite")
    return {
        "model": f"{group + '/' if group else ''}{name}",
        "split": split,
        "n_passes": summary.get("n_passes"),
        "quadrature_ok": check.get("ok"),
        "n_non_finite": None if non_finite is None else int(sum(non_finite.values())),
        "n_infeasible": summary.get("n_infeasible"),
        **{metric: summary.get("mean", {}).get(metric) for metric in SUMMARY_METRICS},
    }


def _cell(value: Any) -> str:
    if value is None:
        return "-"
    if isinstance(value, bool):
        return "yes" if value else "no"
    if isinstance(value, float):
        return f"{value:.6f}" if abs(value) < 1000 else f"{value:.0f}"
    if isinstance(value, list):
        return ",".join(str(item) for item in value) or "none"
    return str(value)


def format_table(rows: Sequence[Mapping[str, Any]], columns: Sequence[str]) -> str:
    """Plain text table with one line per row."""
    cells = [[_cell(row.get(column)) for column in columns] for row in rows]
    widths = [
        max(len(column), *(len(line[i]) for line in cells)) for i, column in enumerate(columns)
    ]
    lines = ["  ".join(column.ljust(width) for column, width in zip(columns, widths, strict=True))]
    lines += ["  ".join(c.ljust(w) for c, w in zip(line, widths, strict=True)) for line in cells]
    return "\n".join(lines)


FIT_COLUMNS = (
    "model",
    "task",
    "status",
    "flagged",
    "safeguards_final",
    "iterations",
    "log_likelihood",
    "final_log_likelihood_range",
    "wall_seconds",
)
SCORE_COLUMNS = (
    "model",
    "split",
    "task",
    "quadrature_ok",
    "n_non_finite",
    "n_infeasible",
    *SUMMARY_METRICS,
)


def summarize(run: Run, stage: str, outcomes: Sequence[Outcome]) -> dict[str, Any]:
    """Summary of a stage from the files of its tasks; also written to the run summary file.

    The file keeps one entry per stage, so a later stage does not remove an earlier one.
    The stage ``final`` has a file of its own. The run summary of the earlier stages is
    part of the commit that the final scoring starts from, and a change of it would make
    the git tree count as changed when the stage is started again.
    """
    fits, scores = [], []
    for outcome in outcomes:
        kind, _, rest = outcome.task.label.partition(" ")
        if kind == "fit":
            group, _, name = rest.rpartition("/")
            fits.append({**fit_row(run, name, group), "task": outcome.state})
        else:
            target, _, split = rest.partition(" on ")
            group, _, name = target.rpartition("/")
            scores.append({**score_row(run, name, split, group), "task": outcome.state})
    states: dict[str, int] = {}
    for outcome in outcomes:
        states[outcome.state] = states.get(outcome.state, 0) + 1
    entry = {
        "stage": stage,
        "tasks": states,
        "task_seconds": float(sum(outcome.seconds for outcome in outcomes)),
        "fits": fits,
        "scores": scores,
    }
    name = run.controls.final_summary if stage == "final" else run.controls.run_summary
    file = run.path(name)
    content = read_json(file) or {}
    content[stage] = entry
    _write_json(file, content)
    return entry


def format_summary(entry: Mapping[str, Any]) -> str:
    """The summary of a stage as text for the terminal."""
    parts = [f"stage {entry['stage']}: tasks {entry['tasks']}, {entry['task_seconds']:.0f} s"]
    if entry["fits"]:
        parts.append(format_table(entry["fits"], FIT_COLUMNS))
    if entry["scores"]:
        parts.append(format_table(entry["scores"], SCORE_COLUMNS))
    return "\n\n".join(parts)


def problems(outcomes: Sequence[Outcome]) -> list[str]:
    """Tasks that did not end as ``done`` or ``skipped``."""
    return [
        f"{outcome.task.label}: {outcome.state}"
        for outcome in outcomes
        if outcome.state not in (DONE, SKIPPED)
    ]
