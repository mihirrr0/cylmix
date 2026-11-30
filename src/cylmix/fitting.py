"""Fit one model on the training passes of a data file and write it with a fit report.

This is the one fitting path of all families (SPEC section 5). IND, CYL, HIERF and HIERI
use the stable start of ``cylmix.init.fit``: seeding and search runs on a subsample, then
the best search runs to convergence on all rows. GMM4 uses ``fit_gmm4``, which follows the
same rule on the same subsample. The data file is
any parquet table with the model columns ``s_x, s_y, ell, theta`` and a ``split`` column:
the real pass table or a synthetic one. Only its training rows are read.

Two files are written: ``<name>.json`` with the parameters of the kept model, and
``<name>.fit.json`` with the fit report (status, iterations, safeguards, the training
log-likelihood of every final run, seed, config values, data file, code state and time).
A fit that ends as ``numerical-failure`` is reported like any other fit.
"""

import hashlib
import json
import logging
import math
import operator
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from cylmix.config import load_config
from cylmix.data import load_passes
from cylmix.data.split import TRAIN
from cylmix.em import NUMERICAL_FAILURE, EMControls, FitReport, NumericalFailure, run_fit
from cylmix.init import (
    SEEDING_STREAM,
    SUBSAMPLE_STREAM,
    InitControls,
    first_model,
    fit,
    subsample_rows,
)
from cylmix.models import EM_FAMILIES, GMM4Controls, fit_gmm4, get_family
from cylmix.provenance import file_sha256, git_state, shown
from cylmix.seeds import stream

logger = logging.getLogger(__name__)

GMM4_NAME = "GMM4"
FAMILIES: tuple[str, ...] = (*EM_FAMILIES, GMM4_NAME)
MODEL_COLUMNS: tuple[str, ...] = ("s_x", "s_y", "ell", "theta")
DEFAULT_JOBS = 4
DEFAULT_TIMING_ITERATIONS = 5


@dataclass(frozen=True)
class Fitted:
    """Result of ``fit_family``.

    ``report`` is the report of the kept run and ``model`` its model. ``final_reports``
    are the runs on all rows (the full runs of the stable start) and ``short_reports``
    the search runs on the subsample.
    ``config`` holds the config values that the fit used and ``wall_seconds`` its time.
    """

    family: str
    K: int
    model: Any
    report: FitReport
    final_reports: tuple[FitReport, ...]
    short_reports: tuple[FitReport, ...]
    config: dict[str, Any]
    wall_seconds: float


def check_family(family: str) -> str:
    """The family name, or ``ValueError`` if it is not one of ``FAMILIES``."""
    if family not in FAMILIES:
        raise ValueError(f"unknown family {family!r}, expected one of {list(FAMILIES)}")
    return family


def load_training_arrays(path: str | Path, split: str = TRAIN) -> tuple[np.ndarray, np.ndarray]:
    """``z`` (N, 3) = (s_x, s_y, ell) and ``theta`` (N,) of the training rows of ``path``.

    Models are fitted on the training split only (SPEC section 2), so every other value
    of ``split`` raises ``ValueError`` before the file is opened. The row order of the
    file is kept: the subsample of the stable start is drawn by row number.
    """
    if split != TRAIN:
        raise ValueError(f"models are fitted on the split {TRAIN!r} only, got {split!r}")
    passes = load_passes(path, splits=TRAIN, columns=MODEL_COLUMNS)
    z = passes[["s_x", "s_y", "ell"]].to_numpy(dtype=float)
    theta = passes["theta"].to_numpy(dtype=float)
    return z, theta


def fit_controls(family: str, numerics: Mapping[str, Any]) -> dict[str, Any]:
    """The config values that a fit of ``family`` uses, as plain dictionaries.

    These are the blocks ``em`` and ``initialization`` of the numerics config, and
    ``gmm4`` for GMM4. They go into the fit report, and ``controls_sha256`` of them tells
    if a stored fit was made with the controls of a config file.
    """
    check_family(family)
    config: dict[str, Any] = {
        "em": asdict(EMControls.from_mapping(numerics["em"])),
        "initialization": asdict(InitControls.from_mapping(numerics["initialization"])),
    }
    if family == GMM4_NAME:
        config["gmm4"] = asdict(GMM4Controls.from_mapping(numerics["gmm4"]))
    return config


def controls_sha256(config: Mapping[str, Any]) -> str:
    """SHA-256 of the fit controls ``config`` (``fit_controls``), from their sorted JSON text."""
    text = json.dumps(config, sort_keys=True, allow_nan=False)
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def fit_family(
    family: str,
    K: int,
    z: np.ndarray,
    theta: np.ndarray,
    numerics: Mapping[str, Any],
    master_seed: int,
    *,
    stream_keys: Sequence[int] = (),
    n_jobs: int = DEFAULT_JOBS,
) -> Fitted:
    """Fit ``family``-K with the controls of the numerics config ``numerics``.

    ``stream_keys`` go to the seed streams of the fit: give each data set of the same
    size its own keys, or they share the subsample rows and the seeding draws.
    ``NumericalFailure`` of the fit (no run left a usable model) is not caught here.
    """
    check_family(family)
    keys = tuple(operator.index(key) for key in stream_keys)
    controls = EMControls.from_mapping(numerics["em"])
    init_controls = InitControls.from_mapping(numerics["initialization"])
    config = fit_controls(family, numerics)
    started = time.perf_counter()
    if family == GMM4_NAME:
        done = fit_gmm4(
            K,
            z,
            theta,
            controls,
            master_seed,
            gmm4_controls=GMM4Controls.from_mapping(numerics["gmm4"]),
            init_controls=init_controls,
            stream_keys=keys,
        )
        model, report = done.model, done.report
        final_reports, short_reports = done.full_reports, done.short_reports
    else:
        result = fit(
            family,
            K,
            z,
            theta,
            controls,
            master_seed,
            init_controls=init_controls,
            n_jobs=n_jobs,
            stream_keys=keys,
        )
        model, report = result.model, result.report
        final_reports, short_reports = result.full_reports, result.short_reports
    return Fitted(
        family=family,
        K=int(K),
        model=model,
        report=report,
        final_reports=tuple(final_reports),
        short_reports=tuple(short_reports),
        config=config,
        wall_seconds=time.perf_counter() - started,
    )


def time_iterations(
    family: str,
    K: int,
    z: np.ndarray,
    theta: np.ndarray,
    numerics: Mapping[str, Any],
    master_seed: int,
    *,
    iterations: int = DEFAULT_TIMING_ITERATIONS,
    stream_keys: Sequence[int] = (),
    n_jobs: int = DEFAULT_JOBS,
) -> dict[str, Any]:
    """Time of one EM iteration on all rows, and the largest time of the whole fit.

    Compute rule of SPEC section 5: measure one iteration first, then estimate the total.
    The start is the one of search run 0 of the fit (seeding on the subsample), followed
    by ``iterations`` EM iterations on all rows. The time of the seeding and of the set-up
    of the run is inside the measured time, so the value per iteration is a little high.
    For GMM4 it is one scikit-learn run from its own start with ``iterations`` updates on
    all rows, and one more update from the parameters it reached.

    ``worst_case_seconds`` assumes that every run goes to the iteration limit: the search
    runs on the subsample and the final runs on all rows. HIERI has two stages per run,
    each with its own limit, so its worst case is two times this value.
    """
    check_family(family)
    keys = tuple(operator.index(key) for key in stream_keys)
    controls = EMControls.from_mapping(numerics["em"])
    limited = replace(controls, max_iterations=int(iterations))
    n = int(theta.shape[0])
    started = time.perf_counter()
    init_controls = InitControls.from_mapping(numerics["initialization"])
    n_final = init_controls.n_full_runs
    n_sub = min(n, init_controls.subsample_size)
    short_equivalent = init_controls.n_short_runs * init_controls.short_run_iterations * n_sub / n
    if family == GMM4_NAME:
        # One search run on all rows with the wanted number of updates, and the shortest
        # final run that the rule allows.
        done = fit_gmm4(
            K,
            z,
            theta,
            replace(controls, max_iterations=1),
            master_seed,
            gmm4_controls=GMM4Controls.from_mapping(numerics["gmm4"]),
            init_controls=replace(
                init_controls,
                subsample_size=n,
                n_short_runs=1,
                short_run_iterations=int(iterations),
                n_full_runs=1,
            ),
            stream_keys=keys,
        )
        measured = done.short_reports[0].iterations + done.report.iterations
    else:
        plug_in = get_family(family)
        rows = subsample_rows(
            n, init_controls.subsample_size, stream(master_seed, SUBSAMPLE_STREAM, *keys)
        )
        rng = np.random.default_rng(stream(master_seed, SEEDING_STREAM, K, 0, *keys))
        start = first_model(plug_in, K, z[rows], theta[rows], rng, controls, init_controls)
        _, report = run_fit(plug_in, start.model, z, theta, limited, n_jobs=n_jobs)
        measured = report.iterations
    elapsed = time.perf_counter() - started
    per_iteration = elapsed / measured if measured else float("nan")
    return {
        "model": f"{family}-{K}",
        "n_passes": n,
        "n_jobs": int(n_jobs),
        "iterations_measured": int(measured),
        "seconds_measured": elapsed,
        "seconds_per_iteration": _plain(per_iteration),
        "worst_case_seconds": _plain(
            per_iteration * (n_final * controls.max_iterations + short_equivalent)
        ),
    }


def _plain(value: float) -> float | None:
    """A float for strict JSON: a non-finite value becomes null."""
    return float(value) if math.isfinite(value) else None


def run_summary(report: FitReport) -> dict[str, Any]:
    """One EM run in a few fields: the report without its trace."""
    out = {
        "status": report.status,
        "iterations": report.iterations,
        "best_iteration": report.best_iteration,
        "n_points": report.n_points,
        "log_likelihood": _plain(report.log_likelihood),
        "n_reinitializations": report.n_reinitializations,
        "n_prior_reinitializations": report.n_prior_reinitializations,
        "safeguards": list(report.safeguards),
        "safeguards_final": list(report.safeguards_final),
        "prior_safeguards": list(report.prior_safeguards),
        "flagged": report.flagged,
        "error": report.error,
        "seed": None if report.seed is None else dict(report.seed),
    }
    if report.stages:
        out["stages"] = [run_summary(stage) for stage in report.stages]
    return out


def effective_iterations(reports: Sequence[FitReport], n: int) -> float:
    """Iterations of all runs in units of one iteration on ``n`` rows.

    A run on m rows with t iterations counts as t m / n, because the cost of an iteration
    is close to linear in the number of rows.
    """
    return float(sum(report.iterations * report.n_points / n for report in reports))


def fit_summary(fitted: Fitted) -> dict[str, Any]:
    """The fit report of ``fitted`` as a plain dictionary (without file and code fields).

    ``final_log_likelihoods`` are the mean training log-likelihoods of all final runs, in
    run order, and ``final_log_likelihood_range`` is the largest minus the smallest
    finite one: the risk that comes from the start (SPEC section 5, initialization
    step 4). ``search_log_likelihoods`` are the subsample log-likelihoods at the end of
    all search runs, in seed order; ``short_runs`` holds their status and iterations.
    ``seconds_per_iteration`` is the wall time over ``effective_iterations``. It holds
    the time of the seeding too, so it is an upper value.
    """
    report = fitted.report
    n = report.n_points
    values = [_plain(run.log_likelihood) for run in fitted.final_reports]
    finite = [value for value in values if value is not None]
    work = effective_iterations([*fitted.short_reports, *fitted.final_reports], n)
    return {
        "model": f"{fitted.family}-{fitted.K}",
        "family": fitted.family,
        "n_components": fitted.K,
        "n_params": int(fitted.model.n_params),
        "status": report.status,
        "flagged": report.flagged,
        "iterations": report.iterations,
        "best_iteration": report.best_iteration,
        "n_reinitializations": report.n_reinitializations,
        "n_prior_reinitializations": report.n_prior_reinitializations,
        "safeguards": list(report.safeguards),
        "safeguards_final": list(report.safeguards_final),
        "prior_safeguards": list(report.prior_safeguards),
        "error": report.error,
        "log_likelihood": _plain(report.log_likelihood),
        "final_log_likelihoods": values,
        "final_log_likelihood_range": (max(finite) - min(finite)) if finite else None,
        "search_log_likelihoods": [_plain(run.log_likelihood) for run in fitted.short_reports],
        "n_final_runs_failed": sum(run.status == NUMERICAL_FAILURE for run in fitted.final_reports),
        "kept_final_run": next(i for i, run in enumerate(fitted.final_reports) if run is report),
        "final_runs": [run_summary(run) for run in fitted.final_reports],
        "short_runs": [run_summary(run) for run in fitted.short_reports],
        "trace": [_plain(value) for value in report.trace],
        "wall_seconds": fitted.wall_seconds,
        "effective_iterations": work,
        "seconds_per_iteration": fitted.wall_seconds / work if work > 0 else None,
    }


def fit_to_files(
    family: str,
    K: int,
    data_file: str | Path,
    out_dir: str | Path,
    *,
    master_seed: int,
    numerics_file: str | Path,
    experiment_file: str | Path,
    repo: str | Path,
    name: str | None = None,
    split: str = TRAIN,
    stream_keys: Sequence[int] = (),
    n_jobs: int = DEFAULT_JOBS,
) -> dict[str, Any]:
    """Fit ``family``-K on the training rows of ``data_file`` and write both result files.

    Writes ``<out_dir>/<name>.json`` (the model) and ``<out_dir>/<name>.fit.json`` (the
    fit report, which is also returned). ``name`` defaults to ``<family>-<K>``. If the fit
    raises ``NumericalFailure`` there is no model: the report is still written, with the
    status ``numerical-failure``, the reason in ``error`` and no model file.
    """
    check_family(family)
    name = name or f"{family}-{K}"
    out_dir = Path(out_dir)
    model_file = out_dir / f"{name}.json"
    report_file = out_dir / f"{name}.fit.json"
    keys = [operator.index(key) for key in stream_keys]
    numerics = load_config(numerics_file)
    controls = fit_controls(family, numerics)
    code = git_state(repo)
    z, theta = load_training_arrays(data_file, split)
    n = int(theta.shape[0])
    logger.info("%s-%d on %d training passes of %s", family, K, n, data_file)

    try:
        fitted = fit_family(
            family, K, z, theta, numerics, master_seed, stream_keys=keys, n_jobs=n_jobs
        )
    except NumericalFailure as failure:
        fitted = None
        summary: dict[str, Any] = {
            "model": f"{family}-{K}",
            "family": family,
            "n_components": int(K),
            "status": NUMERICAL_FAILURE,
            "flagged": True,
            "error": str(failure),
        }
    else:
        summary = fit_summary(fitted)

    out_dir.mkdir(parents=True, exist_ok=True)
    if fitted is None:
        files: dict[str, Any] = {"model_file": None, "model_sha256": None}
    else:
        model_file.write_text(fitted.model.to_json())
        files = {
            "model_file": shown(model_file, repo),
            "model_sha256": file_sha256(model_file),
        }
    report = {
        **summary,
        **files,
        "data": {
            "file": shown(data_file, repo),
            "sha256": file_sha256(data_file),
            "split": split,
            "n_passes": n,
            "columns": list(MODEL_COLUMNS),
        },
        "master_seed": int(master_seed),
        "stream_keys": keys,
        "n_jobs": int(n_jobs),
        "config": {
            "numerics": shown(numerics_file, repo),
            "experiment": shown(experiment_file, repo),
            **controls,
        },
        "controls_sha256": controls_sha256(controls),
        **code,
    }
    report_file.write_text(json.dumps(report, indent=1, allow_nan=False) + "\n")
    logger.info("fit report written to %s", report_file)
    return report
