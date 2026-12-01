"""Queue of the class fits of the pass-completion model (SPEC section 7.3, "Rules of xPass").

Each family is fitted on the completed and on the failed training passes with the K of
the budget (4 families x 4 budgets x 2 classes = 32 fits), and the models of the label
shuffle NC2 on the two permuted classes of each of its permutations, the replicates
r = 0, 1, ... (SPEC sections 7.3 and 8). Every fit runs ``scripts/03_fit.py`` as its own
process on a class file of ``cylmix.decision.xpass_data``, so it follows the start rule of
SPEC section 5 with the controls of the numerics config. The stream keys of a fit are
``(xpass, class name)``, ``(xpass-nc2, class name)`` for the replicate 0 of the label
shuffle and ``(xpass-nc2, class name, r)`` for the replicate r >= 1.

The queue runs one fit at a time, by growing budget, with the fits of the replicate 0 of
the label shuffle right after the budgets named in the config and the fits of the other
replicates at the end. It can be started again:

- a fit whose model and report exist, belong to the present inputs (controls, class
  file, seed, stream keys) and have the status ``converged`` is skipped;
- a fit that ended as ``max-iterations`` or ``numerical-failure`` with the present inputs
  is kept and reported again (the same inputs give the same result); it runs again only
  with ``rerun_not_converged``;
- a fit made with other inputs is ``stale``: it is reported and not replaced, unless
  ``overwrite_stale`` is set;
- a fit that was cut off has no report and runs again.

A fit that does not converge, or that is flagged, is reported with a warning and the
queue goes on. One line per finished fit is appended to ``fits.log``.
"""

import logging
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import Any

from cylmix.config import load_config
from cylmix.decision.xpass_data import (
    CLASS_LABELS,
    ClassDataPaths,
    add_replicates,
    build_class_data,
    class_data_problems,
    class_file,
    fit_stream_keys,
    group_replicate,
    manifest_entries,
    read_manifest,
    replicate_group,
)
from cylmix.em import CONVERGED, NUMERICAL_FAILURE
from cylmix.fitting import check_family, controls_sha256, fit_controls
from cylmix.provenance import file_sha256

logger = logging.getLogger(__name__)

FIT_SCRIPT = "03_fit.py"
FIT_LOG = "fits.log"

# States of a fit from its files, next to the status values of a fit report.
MISSING = ""
STALE = "stale"
ERROR = "error"
# What the queue did with a fit.
RAN = "ran"
SKIPPED = "skipped"
KEPT = "kept"
REFUSED = "refused"
# What the stage "prepare" did with the class files.
PREPARED_ALL = "written"
PREPARED_REPLICATES = "replicates written"
PREPARED_NOTHING = "kept"
# Selector of all fits of the replicates r >= 1 of a control: "<control>-replicates".
REPLICATES_SUFFIX = "-replicates"


class StageError(RuntimeError):
    """A stage cannot start (for example the class files are absent)."""


@dataclass(frozen=True)
class XPassControls:
    """The blocks of ``configs/xpass.yaml`` that the class data and the class fits use."""

    passes: str
    experiment: str
    numerics: str
    budgets: str
    class_data: str
    manifest: str
    models: str
    logs: str
    time_reference: str
    families: tuple[str, ...]
    budget_names: tuple[str, ...]
    fit_stream: str
    nc2_stream: str
    nc2_group: str
    nc2_models: tuple[tuple[str, int], ...]
    nc2_replicates: int
    jobs: int
    nc2_after: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.nc2_replicates < 1:
            raise ValueError("the label shuffle has at least one replicate")

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any]) -> "XPassControls":
        if dict(config["classes"]) != CLASS_LABELS:
            raise ValueError(f"the classes of the config must be {CLASS_LABELS}")
        paths, nc2, fits = config["paths"], config["nc2"], config["fits"]
        return cls(
            passes=str(paths["passes"]),
            experiment=str(paths["experiment"]),
            numerics=str(paths["numerics"]),
            budgets=str(paths["budgets"]),
            class_data=str(paths["class_data"]),
            manifest=str(paths["manifest"]),
            models=str(paths["models"]),
            logs=str(paths["logs"]),
            time_reference=str(paths["time_reference"]),
            families=tuple(check_family(str(family)) for family in config["families"]),
            budget_names=tuple(str(name) for name in config["budgets"]),
            fit_stream=str(config["streams"]["fit"]),
            nc2_stream=str(config["streams"]["nc2"]),
            nc2_group=str(nc2["group"]),
            nc2_models=tuple(
                (check_family(str(entry["family"])), int(entry["K"])) for entry in nc2["models"]
            ),
            nc2_replicates=int(nc2["replicates"]),
            jobs=int(fits["jobs"]),
            nc2_after=tuple(str(name) for name in fits["nc2_after"]),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "XPassControls":
        return cls.from_mapping(load_config(path))


@dataclass(frozen=True)
class ClassFit:
    """One class fit: the model, the class, the group and the stream keys.

    ``group`` is ``""`` for the real classes, the name of the control for the replicate 0
    of the label shuffle and ``<control>/r<r>`` for the replicate r >= 1. ``budget`` is
    the budget of the model (``None`` for the label shuffle).
    """

    family: str
    K: int
    class_name: str
    group: str
    budget: str | None
    stream_keys: tuple[int, ...]

    @property
    def model(self) -> str:
        return f"{self.family}-{self.K}"

    @property
    def name(self) -> str:
        """Stem of the output files."""
        return f"{self.model}__{self.class_name}"

    @property
    def label(self) -> str:
        return f"{self.group}/{self.name}" if self.group else self.name

    @property
    def replicate(self) -> int:
        """Replicate of the label shuffle (0 also for the real classes)."""
        return group_replicate(self.group) if self.group else 0

    @property
    def selectors(self) -> tuple[str, ...]:
        """Names that select this fit: the fit, its model (both classes) or its group.

        A fit of a replicate r >= 1 of the control ``nc2`` also has the name
        ``nc2-replicates``, the name of all fits of these replicates.
        """
        prefix = f"{self.group}/" if self.group else ""
        names = (self.label, f"{prefix}{self.model}")
        if not self.group:
            return names
        if not self.replicate:
            return (*names, self.group)
        return (*names, self.group, self.group.partition("/")[0] + REPLICATES_SUFFIX)


def planned_fits(controls: XPassControls, budgets: Mapping[str, Any]) -> list[ClassFit]:
    """All class fits in queue order (SPEC 7.3, "Families", "Classes", "NC2").

    The budgets go by growing size ``q``; inside a budget the families in config order,
    each with both classes. The fits of the replicate 0 of the label shuffle come right
    after the last budget of ``nc2_after``, or after the budgets if none of these is
    fitted. The fits of the replicates r >= 1 come after everything else, one replicate
    after the other, so a queue that is cut off leaves whole replicates.
    """
    table = budgets["budgets"]
    names = sorted(controls.budget_names, key=lambda name: int(table[name]["q"]))

    def shuffle_fits(replicate: int) -> list[ClassFit]:
        group = replicate_group(controls.nc2_group, replicate)
        return [
            ClassFit(
                family, K, name, group, None, fit_stream_keys(controls.nc2_stream, name, replicate)
            )
            for family, K in controls.nc2_models
            for name in CLASS_LABELS
        ]

    nc2 = shuffle_fits(0)
    later = [fit for r in range(1, controls.nc2_replicates) for fit in shuffle_fits(r)]
    early = [name for name in names if name in controls.nc2_after]
    fits: list[ClassFit] = []
    for budget in names:
        for family in controls.families:
            K = int(table[budget]["K"][family])
            fits += [
                ClassFit(family, K, name, "", budget, fit_stream_keys(controls.fit_stream, name))
                for name in CLASS_LABELS
            ]
        if early and budget == early[-1]:
            fits += nc2
    return (fits if early else fits + nc2) + later


def select_fits(
    fits: Sequence[ClassFit],
    only: Sequence[str] | None = None,
    skip_families: Sequence[str] = (),
) -> list[ClassFit]:
    """The fits named by ``only`` (default: all) without the families ``skip_families``.

    A name of ``only`` is a fit (``CYL-4__failed``, ``nc2/CYL-8__failed``,
    ``nc2/r3/CYL-8__failed``), a model with both classes (``CYL-4``, ``nc2/CYL-8``,
    ``nc2/r3/CYL-8``), a whole group (``nc2`` = the replicate 0 of the label shuffle,
    ``nc2/r3`` = its replicate 3) or all replicates r >= 1 (``nc2-replicates``). A name
    that selects nothing raises ``ValueError``. The queue order is kept.
    """
    for family in skip_families:
        check_family(family)
    if only:
        unknown = [name for name in only if not any(name in fit.selectors for fit in fits)]
        if unknown:
            raise ValueError(f"no fit has the name {unknown}")
    return [
        fit
        for fit in fits
        if fit.family not in skip_families
        and (not only or any(name in fit.selectors for name in only))
    ]


@dataclass(frozen=True)
class Job:
    """One run of the class data or of the queue: config, folders and the interpreter."""

    controls: XPassControls
    root: Path
    repo: Path
    python: str = sys.executable

    def path(self, relative: str | Path) -> Path:
        return self.root / relative

    @property
    def master_seed(self) -> int:
        return int(load_config(self.path(self.controls.experiment))["master_seed"])

    @property
    def numerics(self) -> dict[str, Any]:
        return load_config(self.path(self.controls.numerics))

    @property
    def budgets(self) -> dict[str, Any]:
        return load_config(self.path(self.controls.budgets))

    @property
    def data_paths(self) -> ClassDataPaths:
        return ClassDataPaths(
            passes=self.path(self.controls.passes),
            class_data=self.path(self.controls.class_data),
            manifest=self.path(self.controls.manifest),
            nc2_group=self.controls.nc2_group,
        )

    @property
    def seed_inputs(self) -> dict[str, Any]:
        """Keyword arguments of the class data functions."""
        return {
            "master_seed": self.master_seed,
            "fit_stream": self.controls.fit_stream,
            "nc2_stream": self.controls.nc2_stream,
            "repo": self.repo,
            "replicates": self.controls.nc2_replicates,
        }

    def fits(self) -> list[ClassFit]:
        return planned_fits(self.controls, self.budgets)

    def data_file(self, fit: ClassFit) -> Path:
        return class_file(self.data_paths.folder(fit.group), fit.class_name)

    def models_dir(self, group: str = "") -> Path:
        return self.path(self.controls.models) / group

    def model_file(self, fit: ClassFit) -> Path:
        return self.models_dir(fit.group) / f"{fit.name}.json"

    def report_file(self, fit: ClassFit) -> Path:
        return self.models_dir(fit.group) / f"{fit.name}.fit.json"

    def log_file(self, fit: ClassFit) -> Path:
        return self.path(self.controls.logs) / fit.group / f"fit_{fit.name}.log"

    @property
    def fit_log(self) -> Path:
        return self.path(self.controls.logs) / FIT_LOG

    def reference_report(self, fit: ClassFit) -> Path:
        return self.path(self.controls.time_reference) / f"{fit.model}.fit.json"


# ----- class data ----------------------------------------------------------------------


def stage_prepare(job: Job, force: bool = False) -> str:
    """Write the class files and the manifest; ``"kept"`` if they exist and are current.

    The files are kept when the manifest was made from the present pass table, seed and
    streams and every class file has the recorded hash, because the fit reports name the
    class files by their hash. When only files of the replicates r >= 1 of the label
    shuffle are absent or not current, these are written and every other file stays as it
    is (``"replicates written"``). ``force`` writes all files again.
    """
    data, inputs = job.data_paths, job.seed_inputs
    if force or class_data_problems(data, groups=["", data.nc2_group], **inputs):
        build_class_data(data, **inputs)
        return PREPARED_ALL
    return PREPARED_REPLICATES if add_replicates(data, **inputs) else PREPARED_NOTHING


def checked_manifest(job: Job, fits: Sequence[ClassFit] | None = None) -> dict[str, Any]:
    """The manifest of class files that are current, or ``StageError`` with the reasons.

    ``fits`` limits the check to the class files of these fits (default: all files), so
    a queue of other fits does not need the files of the replicates of the label shuffle.
    """
    groups = None if fits is None else list(dict.fromkeys(fit.group for fit in fits))
    problems = class_data_problems(job.data_paths, **job.seed_inputs, groups=groups)
    if problems:
        raise StageError("class data: " + "; ".join(problems) + " (run the stage 'prepare')")
    manifest = read_manifest(job.data_paths.manifest)
    assert manifest is not None
    return manifest


def data_entry(manifest: Mapping[str, Any], fit: ClassFit) -> dict[str, Any]:
    """Manifest entry of the class file of ``fit`` (hash, row count)."""
    return manifest_entries(manifest, fit.group)[fit.class_name]


# ----- state of a fit ------------------------------------------------------------------


def read_report(job: Job, fit: ClassFit) -> dict[str, Any] | None:
    """The fit report of ``fit``, or ``None`` if it is absent or cut short."""
    return read_manifest(job.report_file(fit))


def fit_state(job: Job, fit: ClassFit, manifest: Mapping[str, Any]) -> str:
    """State of a fit from its files.

    ``""``: no report (never run, or cut off). ``stale``: a report exists and was made
    with other controls, another class file, another seed or other stream keys, or the
    model file is not the one it describes. Else the status of the report: ``converged``,
    ``max-iterations`` or ``numerical-failure``.
    """
    report_file = job.report_file(fit)
    report = read_report(job, fit)
    if report is None:
        return STALE if report_file.exists() else MISSING
    same = (
        report.get("controls_sha256") == controls_sha256(fit_controls(fit.family, job.numerics))
        and report.get("data", {}).get("sha256") == data_entry(manifest, fit)["sha256"]
        and report.get("master_seed") == job.master_seed
        and list(report.get("stream_keys", [])) == list(fit.stream_keys)
        and report.get("model") == fit.model
    )
    if not same:
        return STALE
    status = str(report.get("status"))
    if status == NUMERICAL_FAILURE:
        return status
    model = job.model_file(fit)
    if not model.exists() or report.get("model_sha256") != file_sha256(model):
        return STALE
    return status


# ----- time estimate -------------------------------------------------------------------


def estimated_minutes(reference: Mapping[str, Any] | None, n_rows: int) -> float | None:
    """Minutes of a fit on ``n_rows`` rows, from the report of the same model on other rows.

    The cost of an EM iteration is close to linear in the number of rows. The estimate
    keeps the iteration counts of the reference fit and scales the rows of each run: a
    final run goes from the rows of the reference to ``n_rows``, a search run keeps its
    subsample (or ``n_rows`` if the class is smaller). The real iteration counts of a
    class differ, so this is a rough value. ``None`` without a usable reference.
    """
    if reference is None:
        return None
    try:
        short = [(run["iterations"], run["n_points"]) for run in reference["short_runs"]]
        final = [(run["iterations"], run["n_points"]) for run in reference["final_runs"]]
        seconds = float(reference["wall_seconds"])
    except (KeyError, TypeError):
        return None
    old = sum(t * m for t, m in short + final)
    new = sum(t * min(m, n_rows) for t, m in short) + sum(t * n_rows for t, _ in final)
    return seconds / 60.0 * new / old if old > 0 else None


@dataclass(frozen=True)
class PlanRow:
    """One line of the plan: a fit, its rows, its state and the time estimate."""

    fit: ClassFit
    n_rows: int
    state: str
    minutes: float | None


def plan(job: Job, fits: Sequence[ClassFit]) -> list[PlanRow]:
    """State and time estimate of each fit of ``fits`` (their class files must be current)."""
    manifest = checked_manifest(job, fits)
    rows = []
    for fit in fits:
        n_rows = int(data_entry(manifest, fit)["n_passes"])
        reference = read_manifest(job.reference_report(fit))
        rows.append(
            PlanRow(
                fit, n_rows, fit_state(job, fit, manifest), estimated_minutes(reference, n_rows)
            )
        )
    return rows


def plan_text(rows: Sequence[PlanRow]) -> str:
    """The plan as a text table, with the minutes per family and in total."""

    def shown(minutes: float | None) -> str:
        return "n/a" if minutes is None else f"{minutes:.1f}"

    lines = [
        f"{'#':>3}  {'fit':<28}{'budget':<8}{'K':>3}  {'class':<11}{'rows':>8}  "
        f"{'state':<18}{'est. min':>8}"
    ]
    for number, row in enumerate(rows, start=1):
        fit = row.fit
        lines.append(
            f"{number:>3}  {fit.label:<28}{fit.budget or fit.group:<8}{fit.K:>3}  "
            f"{fit.class_name:<11}{row.n_rows:>8}  {row.state or 'to fit':<18}"
            f"{shown(row.minutes):>8}"
        )
    lines.append("")
    families = list(dict.fromkeys(row.fit.family for row in rows))
    groups: list[tuple[str, list[PlanRow]]] = [
        (family, [row for row in rows if row.fit.family == family]) for family in families
    ]
    groups.append(("all", list(rows)))
    for name, members in groups:
        known = [row.minutes for row in members if row.minutes is not None]
        open_rows = [row for row in members if row.state != CONVERGED]
        open_known = [row.minutes for row in open_rows if row.minutes is not None]
        lines.append(
            f"{name:<6} {len(members):>2} fits, about {sum(known):7.1f} min; "
            f"not converged yet: {len(open_rows):>2} fits, about {sum(open_known):7.1f} min"
            + ("" if len(known) == len(members) else " (some without estimate)")
        )
    return "\n".join(lines)


# ----- queue ---------------------------------------------------------------------------


@dataclass(frozen=True)
class Outcome:
    """What the queue did with one fit and the result of the fit.

    ``action``: ``ran``, ``skipped`` (converged before), ``kept`` (not converged before,
    same inputs), ``refused`` (stale output, not replaced). ``state`` is the state of the
    fit after the action; ``error`` when the process left no usable report.
    """

    fit: ClassFit
    action: str
    state: str
    flagged: bool | None = None
    iterations: int | None = None
    log_likelihood: float | None = None
    minutes: float = 0.0
    returncode: int | None = None

    @property
    def problem(self) -> str | None:
        """Why this fit needs a look, or ``None`` for a converged fit without a flag."""
        if self.state != CONVERGED:
            return f"{self.fit.label}: {self.state} ({self.action})"
        if self.flagged:
            return f"{self.fit.label}: converged, but flagged (a safeguard was active)"
        return None


def fit_command(job: Job, fit: ClassFit) -> tuple[str, ...]:
    """The command of one class fit: ``scripts/03_fit.py`` on the class file of ``fit``."""
    return (
        job.python,
        str(job.repo / "scripts" / FIT_SCRIPT),
        fit.family,
        str(fit.K),
        str(job.data_file(fit)),
        str(job.models_dir(fit.group)),
        "--name",
        fit.name,
        "--stream-keys",
        *(str(key) for key in fit.stream_keys),
        "--jobs",
        str(job.controls.jobs),
        "--numerics",
        str(job.path(job.controls.numerics)),
        "--experiment",
        str(job.path(job.controls.experiment)),
        "--repo",
        str(job.repo),
    )


def run_command(command: Sequence[str], log_file: Path, cwd: str | Path) -> int:
    """Run a command with its output in ``log_file``; the process ends with this one."""
    log_file.parent.mkdir(parents=True, exist_ok=True)
    with log_file.open("w") as log:
        process = subprocess.Popen(command, cwd=str(cwd), stdout=log, stderr=subprocess.STDOUT)
        try:
            return process.wait()
        finally:
            # An interrupt of the queue must not leave a fit running in the background.
            if process.poll() is None:
                process.terminate()
                process.wait()


def log_line(outcome: Outcome) -> str:
    """One line of ``fits.log``: name, status, flag, iterations, log-likelihood, minutes."""
    value = outcome.log_likelihood
    fields = [
        datetime.now().isoformat(timespec="seconds"),
        outcome.fit.label,
        f"status={outcome.state}",
        f"flagged={outcome.flagged}",
        f"iterations={outcome.iterations}",
        f"log_likelihood={'None' if value is None else format(value, '.6f')}",
        f"minutes={outcome.minutes:.1f}",
    ]
    if outcome.state == ERROR:
        fields.append(f"returncode={outcome.returncode}")
    return " ".join(fields)


def _outcome(job: Job, fit: ClassFit, manifest: Mapping[str, Any], action: str, **more) -> Outcome:
    """Outcome of ``fit`` from its files as they are now."""
    state = fit_state(job, fit, manifest)
    report = read_report(job, fit) or {}
    if action == RAN and state in (MISSING, STALE):
        # The process ended without a report that belongs to this fit.
        return Outcome(fit, action, ERROR, **more)
    return Outcome(
        fit,
        action,
        state,
        flagged=report.get("flagged"),
        iterations=report.get("iterations"),
        log_likelihood=report.get("log_likelihood"),
        **more,
    )


def run_fits(
    job: Job,
    fits: Sequence[ClassFit],
    *,
    overwrite_stale: bool = False,
    rerun_not_converged: bool = False,
    execute: Callable[[ClassFit], int] | None = None,
) -> list[Outcome]:
    """Run the missing fits of ``fits`` one after the other; outcomes in queue order.

    The rules of the module text decide what runs. A fit that fails, does not converge
    or is flagged gets a warning, and the queue goes on with the next fit. ``execute``
    replaces the process of one fit (for tests); it returns the exit code.
    """
    manifest = checked_manifest(job, fits)
    if execute is None:

        def execute(fit: ClassFit) -> int:
            return run_command(fit_command(job, fit), job.log_file(fit), job.repo)

    outcomes: list[Outcome] = []
    for number, fit in enumerate(fits, start=1):
        state = fit_state(job, fit, manifest)
        if state == CONVERGED:
            outcome = _outcome(job, fit, manifest, SKIPPED)
        elif state == STALE and not overwrite_stale:
            outcome = Outcome(fit, REFUSED, STALE)
        elif state not in (MISSING, STALE) and not rerun_not_converged:
            outcome = _outcome(job, fit, manifest, KEPT)
        else:
            logger.info("fit %d of %d: %s", number, len(fits), fit.label)
            # Old files go first, so a fit that is cut off leaves no mixed pair of files.
            job.model_file(fit).unlink(missing_ok=True)
            job.report_file(fit).unlink(missing_ok=True)
            started = time.perf_counter()
            returncode = execute(fit)
            minutes = (time.perf_counter() - started) / 60.0
            outcome = _outcome(job, fit, manifest, RAN, minutes=minutes, returncode=returncode)
            job.fit_log.parent.mkdir(parents=True, exist_ok=True)
            with job.fit_log.open("a") as log:
                log.write(log_line(outcome) + "\n")
            logger.info("%s", log_line(outcome))
        if outcome.problem:
            logger.warning("!!! CHECK THIS FIT !!! %s", outcome.problem)
        outcomes.append(outcome)
    return outcomes


def problems(outcomes: Sequence[Outcome]) -> list[str]:
    """The fits that need a look: not converged, flagged, stale or failed."""
    return [outcome.problem for outcome in outcomes if outcome.problem]
