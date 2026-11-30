"""Fits and scores of the simulation rehearsal (SPEC section 9).

Every synthetic set gets the same list of models, fitted on its training rows, and each
fitted model and the model of the generator are scored on its held-out rows. One fit and
one scoring are one task: a command of ``scripts/03_fit.py`` or ``scripts/score_model.py``
that runs in its own process. A task is skipped when its outputs exist and belong to the
present inputs, so a run that stopped can be started again.

File layout, with ``<set> = <generator>/seed<k>``:

- passes: ``data/sim/<set>/passes.parquet``
- fitted model and fit report: ``results/models/sim/<set>/<MODEL>.json`` and ``.fit.json``
- model of the generator: ``results/models/sim/<generator>/TRUE.json``
- per-pass scores: ``data/scores/sim/<set>/<MODEL>.parquet``
- score summary: ``results/scores/sim/<set>/<MODEL>.json``
"""

import json
import logging
import operator
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from cylmix.config import load_config
from cylmix.em import NUMERICAL_FAILURE
from cylmix.fitting import check_family
from cylmix.provenance import file_sha256
from cylmix.simulate import PASSES_NAME, TRUE_MODEL_NAME, SimulationControls
from cylmix.tables import RAW_METRICS

logger = logging.getLogger(__name__)

FIT = "fit"
SCORE = "score"
FIT_SCRIPT = "03_fit.py"
SCORE_SCRIPT = "score_model.py"

# States of a task after a run.
DONE = "done"
SKIPPED = "skipped"
FAILED_FIT = NUMERICAL_FAILURE
ERROR = "error"
BLOCKED = "blocked"


@dataclass(frozen=True)
class ModelSpec:
    """One model of the list: family and number of components."""

    family: str
    K: int

    @property
    def name(self) -> str:
        """Model name, for example ``CYL-8``."""
        return f"{self.family}-{self.K}"


@dataclass(frozen=True)
class RehearsalControls:
    """Models, threads and the scored split, read from the simulation config.

    ``numerics`` is the file of the estimation and scoring controls of the rehearsal,
    relative to the project folder. The rehearsal has its own file: it keeps the
    controls it was run with when those of the main experiment change.
    """

    models: tuple[ModelSpec, ...]
    numerics: str
    fit_jobs: int
    fit_workers: int
    score_split: str
    true_model: str
    score_jobs: int
    score_workers: int

    def __post_init__(self) -> None:
        names = [model.name for model in self.models]
        if not names or len(set(names)) != len(names):
            raise ValueError(f"the model list must hold distinct models, got {names}")
        if self.true_model in names:
            raise ValueError(f"{self.true_model!r} is the name of the model of the generator")
        for name in ("fit_jobs", "fit_workers", "score_jobs", "score_workers"):
            if getattr(self, name) < 1:
                raise ValueError(f"{name} must be at least 1, got {getattr(self, name)}")

    @classmethod
    def from_mapping(cls, simulation: Mapping[str, Any]) -> "RehearsalControls":
        """Build the controls from the content of the simulation config."""
        fits, scoring = simulation["fits"], simulation["scoring"]
        models = tuple(
            ModelSpec(check_family(str(entry["family"])), operator.index(entry["K"]))
            for entry in fits["models"]
        )
        return cls(
            models=models,
            numerics=str(simulation["numerics"]),
            fit_jobs=int(fits["jobs"]),
            fit_workers=int(fits["workers"]),
            score_split=str(scoring["split"]),
            true_model=str(scoring["true_model"]),
            score_jobs=int(scoring["jobs"]),
            score_workers=int(scoring["workers"]),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RehearsalControls":
        """Read the simulation config file."""
        return cls.from_mapping(load_config(path))

    @property
    def model_names(self) -> list[str]:
        """Names of the fitted models, in config order."""
        return [model.name for model in self.models]

    @property
    def scored_names(self) -> list[str]:
        """Names of the scored models: the fitted ones and the model of the generator."""
        return [*self.model_names, self.true_model]


@dataclass(frozen=True)
class RehearsalPaths:
    """Folders of the rehearsal. ``under(root)`` gives the layout of the module text."""

    root: Path
    data_dir: Path
    models_dir: Path
    scores_dir: Path
    summaries_dir: Path
    tables_dir: Path
    figures_dir: Path
    logs_dir: Path

    @classmethod
    def under(cls, root: str | Path) -> "RehearsalPaths":
        """The standard folders below the repository ``root``."""
        root = Path(root)
        return cls(
            root=root,
            data_dir=root / "data" / "sim",
            models_dir=root / "results" / "models" / "sim",
            scores_dir=root / "data" / "scores" / "sim",
            summaries_dir=root / "results" / "scores" / "sim",
            tables_dir=root / "results" / "tables",
            figures_dir=root / "results" / "figures",
            logs_dir=root / "data" / "logs" / "sim",
        )

    @staticmethod
    def set_name(generator: str, seed_index: int) -> str:
        """Relative folder of one synthetic set."""
        return f"{generator}/seed{seed_index}"

    def passes_file(self, generator: str, seed_index: int) -> Path:
        return self.data_dir / self.set_name(generator, seed_index) / PASSES_NAME

    def fit_dir(self, generator: str, seed_index: int) -> Path:
        return self.models_dir / self.set_name(generator, seed_index)

    def true_model_file(self, generator: str) -> Path:
        return self.models_dir / generator / TRUE_MODEL_NAME

    def model_file(self, generator: str, seed_index: int, model: str) -> Path:
        return self.fit_dir(generator, seed_index) / f"{model}.json"

    def fit_report_file(self, generator: str, seed_index: int, model: str) -> Path:
        return self.fit_dir(generator, seed_index) / f"{model}.fit.json"

    def scores_file(self, generator: str, seed_index: int, model: str) -> Path:
        return self.scores_dir / self.set_name(generator, seed_index) / f"{model}.parquet"

    def summary_file(self, generator: str, seed_index: int, model: str) -> Path:
        return self.summaries_dir / self.set_name(generator, seed_index) / f"{model}.json"

    def log_file(self, kind: str, generator: str, seed_index: int, model: str) -> Path:
        return self.logs_dir / self.set_name(generator, seed_index) / f"{kind}_{model}.log"


@dataclass(frozen=True)
class Task:
    """One fit or one scoring: its command and the files that tell if it is finished."""

    kind: str
    generator: str
    seed_index: int
    model: str
    command: tuple[str, ...]
    log_file: Path

    @property
    def label(self) -> str:
        return f"{self.kind} {self.generator}/seed{self.seed_index}/{self.model}"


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


def sets(simulation: SimulationControls) -> list[tuple[str, int, int]]:
    """All synthetic sets as ``(generator, generator key, seed index)``."""
    return [
        (generator.name, generator.key, seed_index)
        for generator in simulation.generators
        for seed_index in range(simulation.n_seeds)
    ]


# ----- fits ----------------------------------------------------------------------------


def fit_tasks(
    simulation: SimulationControls,
    controls: RehearsalControls,
    paths: RehearsalPaths,
    scripts_dir: str | Path,
    python: str = sys.executable,
) -> list[Task]:
    """One fit task per synthetic set and model.

    All models of one set get the same seed-stream keys, the key of the generator and the
    seed index, so they start from the same subsample of the training rows.
    """
    tasks = []
    for generator, key, seed_index in sets(simulation):
        for model in controls.models:
            command = (
                python,
                str(Path(scripts_dir) / FIT_SCRIPT),
                model.family,
                str(model.K),
                str(paths.passes_file(generator, seed_index)),
                str(paths.fit_dir(generator, seed_index)),
                "--stream-keys",
                str(key),
                str(seed_index),
                "--jobs",
                str(controls.fit_jobs),
                "--numerics",
                str(paths.root / controls.numerics),
            )
            log = paths.log_file(FIT, generator, seed_index, model.name)
            tasks.append(Task(FIT, generator, seed_index, model.name, command, log))
    return tasks


def fit_finished(task: Task, paths: RehearsalPaths) -> bool:
    """True if the fit report of the task exists and belongs to the present passes file.

    The report must be readable, name the SHA-256 of the passes file as it is now, and
    the model file must be the one the report describes. A fit that ended as a numerical
    failure is finished too: it has a report and no model, and a new run with the same
    seeds would end the same way.
    """
    report = read_json(paths.fit_report_file(task.generator, task.seed_index, task.model))
    passes = paths.passes_file(task.generator, task.seed_index)
    if report is None or "status" not in report or not passes.exists():
        return False
    if report.get("data", {}).get("sha256") != file_sha256(passes):
        return False
    if report["status"] == NUMERICAL_FAILURE:
        return True
    model = paths.model_file(task.generator, task.seed_index, task.model)
    return model.exists() and report.get("model_sha256") == file_sha256(model)


def fit_state(task: Task, paths: RehearsalPaths) -> str:
    """State of a fit after its command ran: ``done``, ``numerical-failure`` or ``error``."""
    if not fit_finished(task, paths):
        return ERROR
    report = read_json(paths.fit_report_file(task.generator, task.seed_index, task.model))
    return FAILED_FIT if report["status"] == NUMERICAL_FAILURE else DONE


# ----- scores --------------------------------------------------------------------------


def scored_model_file(task: Task, controls: RehearsalControls, paths: RehearsalPaths) -> Path:
    """Model file that a score task reads: a fitted model or the model of the generator."""
    return _model_file(task.generator, task.seed_index, task.model, controls, paths)


def _model_file(
    generator: str, seed_index: int, model: str, controls: RehearsalControls, paths: RehearsalPaths
) -> Path:
    if model == controls.true_model:
        return paths.true_model_file(generator)
    return paths.model_file(generator, seed_index, model)


def score_tasks(
    simulation: SimulationControls,
    controls: RehearsalControls,
    paths: RehearsalPaths,
    scripts_dir: str | Path,
    python: str = sys.executable,
) -> list[Task]:
    """One score task per synthetic set and scored model, on the held-out rows."""
    tasks = []
    for generator, _, seed_index in sets(simulation):
        for model in controls.scored_names:
            log = paths.log_file(SCORE, generator, seed_index, model)
            command = (
                python,
                str(Path(scripts_dir) / SCORE_SCRIPT),
                str(_model_file(generator, seed_index, model, controls, paths)),
                "--split",
                controls.score_split,
                "--name",
                model,
                "--passes",
                str(paths.passes_file(generator, seed_index)),
                "--scores-dir",
                str(paths.scores_file(generator, seed_index, model).parent),
                "--results-dir",
                str(paths.summary_file(generator, seed_index, model).parent),
                "--jobs",
                str(controls.score_jobs),
                "--numerics",
                str(paths.root / controls.numerics),
            )
            tasks.append(Task(SCORE, generator, seed_index, model, command, log))
    return tasks


def score_finished(task: Task, controls: RehearsalControls, paths: RehearsalPaths) -> bool:
    """True if the summary and the per-pass table exist and belong to the present model file."""
    summary = read_json(paths.summary_file(task.generator, task.seed_index, task.model))
    model = scored_model_file(task, controls, paths)
    if summary is None or not model.exists():
        return False
    if not paths.scores_file(task.generator, task.seed_index, task.model).exists():
        return False
    return summary.get("model_sha256") == file_sha256(model)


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
    tasks: Sequence[Task],
    *,
    finished: Callable[[Task], bool],
    state_after: Callable[[Task], str],
    blocked: Callable[[Task], bool] = lambda task: False,
    force: bool = False,
    workers: int = 1,
    run: Callable[[Task], int],
) -> list[Outcome]:
    """Run the tasks that are not finished, ``workers`` at a time; outcomes in task order.

    A finished task is skipped unless ``force``. A blocked task (its input does not
    exist) is not run. ``state_after`` reads the state of a task from its outputs after
    its command ran, so an exit code alone never counts as success.
    """

    def one(task: Task) -> Outcome:
        if blocked(task):
            logger.warning("%s: blocked, its model file does not exist", task.label)
            return Outcome(task, BLOCKED)
        if not force and finished(task):
            logger.info("%s: finished before, skipped", task.label)
            return Outcome(task, SKIPPED)
        start = time.perf_counter()
        returncode = run(task)
        seconds = time.perf_counter() - start
        state = state_after(task)
        level = logging.INFO if state == DONE else logging.WARNING
        logger.log(level, "%s: %s (exit code %d, %.1f s)", task.label, state, returncode, seconds)
        return Outcome(task, state, returncode, seconds)

    with ThreadPoolExecutor(max_workers=workers) as pool:
        return list(pool.map(one, tasks))


def run_fits(
    simulation: SimulationControls,
    controls: RehearsalControls,
    paths: RehearsalPaths,
    scripts_dir: str | Path,
    *,
    force: bool = False,
    run: Callable[[Task], int] | None = None,
) -> list[Outcome]:
    """Run all fits that are not finished."""
    return run_tasks(
        fit_tasks(simulation, controls, paths, scripts_dir),
        finished=lambda task: fit_finished(task, paths),
        state_after=lambda task: fit_state(task, paths),
        force=force,
        workers=controls.fit_workers,
        run=run or (lambda task: run_command(task, paths.root)),
    )


def run_scores(
    simulation: SimulationControls,
    controls: RehearsalControls,
    paths: RehearsalPaths,
    scripts_dir: str | Path,
    *,
    force: bool = False,
    run: Callable[[Task], int] | None = None,
) -> list[Outcome]:
    """Run all scorings that are not finished. A model without a model file is blocked."""
    return run_tasks(
        score_tasks(simulation, controls, paths, scripts_dir),
        finished=lambda task: score_finished(task, controls, paths),
        state_after=lambda task: DONE if score_finished(task, controls, paths) else ERROR,
        blocked=lambda task: not scored_model_file(task, controls, paths).exists(),
        force=force,
        workers=controls.score_workers,
        run=run or (lambda task: run_command(task, paths.root)),
    )


def count_states(outcomes: Sequence[Outcome]) -> dict[str, int]:
    """Number of outcomes per state."""
    counts: dict[str, int] = {}
    for outcome in outcomes:
        counts[outcome.state] = counts.get(outcome.state, 0) + 1
    return counts


# ----- checks of the outputs -----------------------------------------------------------


def fit_overview(
    simulation: SimulationControls, controls: RehearsalControls, paths: RehearsalPaths
) -> dict[str, Any]:
    """Number of fit reports per status, and the fits that are flagged or have no report."""
    by_status: dict[str, int] = {}
    flagged, missing = [], []
    for generator, _, seed_index in sets(simulation):
        for model in controls.model_names:
            name = f"{generator}/seed{seed_index}/{model}"
            report = read_json(paths.fit_report_file(generator, seed_index, model))
            if report is None:
                missing.append(name)
                continue
            by_status[report["status"]] = by_status.get(report["status"], 0) + 1
            if report.get("flagged"):
                flagged.append(name)
    return {"by_status": by_status, "flagged": flagged, "missing": missing}


def score_problems(
    simulation: SimulationControls, controls: RehearsalControls, paths: RehearsalPaths
) -> list[str]:
    """Problems in the score summaries, one line each; empty if there is none.

    A summary is a problem when it does not exist, when its quadrature check is not ok,
    or when a raw score (J, A, D, L, F) has a value that is not finite. The conditioned
    scores are not checked here: they are minus infinity or undefined for a pass outside
    the feasible set, and two generators draw such passes.
    """
    problems = []
    for generator, _, seed_index in sets(simulation):
        for model in controls.scored_names:
            name = f"{generator}/seed{seed_index}/{model}"
            summary = read_json(paths.summary_file(generator, seed_index, model))
            if summary is None:
                problems.append(f"{name}: no score summary")
                continue
            if summary["quadrature_check"].get("ok") is not True:
                problems.append(f"{name}: quadrature check not ok")
            bad = {
                metric: summary["non_finite"][metric]
                for metric in RAW_METRICS
                if summary["non_finite"].get(metric)
            }
            if bad:
                problems.append(f"{name}: values that are not finite: {bad}")
    return problems
