"""Zone forecasts of the fitted models on a fixed sample of passes (SPEC sections 7.1, 7.2).

The stages of ``scripts/06a_destination.py``; each one reads the saved outputs of the
stage before it, and no model is fitted here.

``sample``       a fixed number of passes per match, the same passes for every model
``convergence``  the node test of the zone probabilities on the fitted models
``zones``        P(zone | s) of each model on the sampled passes
``metrics``      the metrics of ``cylmix.decision.metrics`` for the baselines and the
                 models, and the check of the feasible mass against the score tables

The tables and the figures are in ``destination_tables`` and ``destination_figures``.

Sample: for a match with more passes than ``passes_per_match``, the rows are drawn
without replacement with ``cylmix.seeds.stream(master_seed, <sample stream>, match_id)``;
a match with fewer passes keeps all. The draw of one match does not depend on the other
matches.

Lock of the test split (SPEC section 2): a locked split is opened only with ``final``,
on a git tree whose code is exactly the last commit. Every read of the pass table of a
locked split, and every computation of the zones of a model on it, adds one row to the
access log, and neither is done a second time.

The access log is a tracked file, and each stage of a final run is a call of its own, so
the log differs from the commit as soon as the first stage has added its row. The lock
and the records therefore read the state of the tree without the access log
(``code_state``): new rows after the committed rows are allowed, every other change in
a tracked file and every code file that git does not track still close the lock. A
record names the file that was left out (``git_dirty_ignores``) and the state of the
log (``access_log_state``).
"""

import csv
import hashlib
import json
import logging
import os
import subprocess
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cylmix.config import load_config
from cylmix.data import load_passes
from cylmix.data.load import LOCKED_SPLITS, check_splits
from cylmix.decision import metrics as zone_metrics
from cylmix.decision.baselines import Baselines, load_baselines, uniform_forecast
from cylmix.decision.xt import load_xt
from cylmix.decision.zones import ZoneControls, zone_convergence, zone_probabilities
from cylmix.main_tables import MainControls, ModelSpec
from cylmix.models import model_from_json
from cylmix.pitch import N_ZONES, on_pitch, zone_index
from cylmix.provenance import file_sha256, git_state, shown
from cylmix.seeds import stream, subsample_rows

logger = logging.getLogger(__name__)

CONFIG_BLOCK = "forecasts"
UNIFORM = "uniform"
MARGINAL = "marginal"
TRANSITION = "transition"
BASELINES: tuple[str, ...] = (UNIFORM, MARGINAL, TRANSITION)

SAMPLE_COLUMNS: list[str] = ["event_id", "match_id", "competition_id", "s_x", "s_y", "e_x", "e_y"]
ID_COLUMNS: list[str] = ["event_id", "match_id", "competition_id", "start_zone", "end_zone"]
# Column format of the access log of the locked splits, as scripts/score_model.py writes it.
ACCESS_LOG_COLUMNS: list[str] = [
    "utc_time",
    "split",
    "model_file",
    "model_sha256",
    "git_commit",
    "n_passes",
    "output",
]
CONVERGENCE_COLUMNS: list[str] = [
    "model",
    "family",
    "K",
    "n_starts",
    "n_panel",
    "doubled_panel",
    "mean_tv",
    "max_tv",
    "tolerance",
    "mean_below_tolerance",
    "max_below_tolerance",
]
# States of one task of a stage.
DONE = "done"
SKIPPED = "skipped"
REFUSED = "refused"
MISSING = "missing input"
FAILED = "check failed"
# Starts of one call of the zone probabilities, in units of ``chunk_rows``. The blocks
# end where the chunks of one call over all starts end, so the values are the same.
BLOCK_CHUNKS = 256
# States of the access log against the last commit (``access_log_state`` of a record).
LOG_COMMITTED = "as in the commit"
LOG_APPENDED = "rows added since the commit"
LOG_NEW = "not in the commit"
LOG_CHANGED = "committed rows changed or removed"


class StageError(RuntimeError):
    """A stage cannot run (a missing input, an output of other settings, the lock)."""


@dataclass(frozen=True)
class Location:
    """A start point of the manager figure, in metres."""

    name: str
    label: str
    x: float
    y: float


@dataclass(frozen=True)
class DestinationControls:
    """Content of the ``forecasts`` block of ``configs/destination.yaml``."""

    paths: dict[str, str]
    validation_split: str
    passes_per_match: int
    sample_stream: str
    convergence_stream: str
    check_passes: int
    check_stream: str
    feasible_tolerance: float
    row_sum_tolerance: float
    floor: float
    ece_bins: int
    seed_keys: dict[str, int]
    mean_decimals: int
    difference_decimals: int
    figure_budget: str
    figure_families: tuple[str, ...]
    figure_radius: float
    figure_locations: tuple[Location, ...]
    bins_per_decade: int
    lowest_decade: int

    def __post_init__(self) -> None:
        if self.passes_per_match < 1:
            raise ValueError("passes_per_match must be at least 1")
        if len(set(self.seed_keys.values())) != len(self.seed_keys):
            raise ValueError("two splits have the same bootstrap seed key")

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any]) -> "DestinationControls":
        """Build the controls from the content of the config file."""
        block = config[CONFIG_BLOCK]
        sample, check, figures = block["sample"], block["feasible_check"], block["figures"]
        return cls(
            paths={str(key): str(value) for key, value in block["paths"].items()},
            validation_split=str(block["validation_split"]),
            passes_per_match=int(sample["passes_per_match"]),
            sample_stream=str(sample["stream"]),
            convergence_stream=str(block["convergence"]["stream"]),
            check_passes=int(check["passes"]),
            check_stream=str(check["stream"]),
            feasible_tolerance=float(check["tolerance"]),
            row_sum_tolerance=float(check["row_sum_tolerance"]),
            floor=float(block["probability_floor"]),
            ece_bins=int(block["ece_bins"]),
            seed_keys={str(split): int(key) for split, key in block["seed_keys"].items()},
            mean_decimals=int(block["latex"]["mean_decimals"]),
            difference_decimals=int(block["latex"]["difference_decimals"]),
            figure_budget=str(figures["budget"]),
            figure_families=tuple(map(str, figures["families"])),
            figure_radius=float(figures["radius_m"]),
            figure_locations=tuple(
                Location(str(e["name"]), str(e["label"]), float(e["x"]), float(e["y"]))
                for e in figures["locations"]
            ),
            bins_per_decade=int(figures["reliability"]["bins_per_decade"]),
            lowest_decade=int(figures["reliability"]["lowest_decade"]),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "DestinationControls":
        """Read the ``forecasts`` block of the config file."""
        return cls.from_mapping(load_config(path))


@dataclass(frozen=True)
class Job:
    """One call of a stage: the controls, the folders and the state of the lock.

    ``root`` holds ``data/``, ``results/`` and the config files that the controls name;
    a path of the controls may also be absolute. ``repo`` is the git repository of the
    code. ``final`` opens the locked splits. ``jobs`` is the number of threads.
    """

    controls: DestinationControls
    root: Path
    repo: Path
    config_file: Path
    final: bool = False
    jobs: int = 8

    def path(self, key: str) -> Path:
        return self.root / self.controls.paths[key]

    @property
    def master_seed(self) -> int:
        return int(load_config(self.path("experiment"))["master_seed"])

    @property
    def bootstrap(self) -> dict[str, Any]:
        return load_config(self.path("experiment"))["bootstrap"]

    @property
    def zone_controls(self) -> ZoneControls:
        return ZoneControls.from_yaml(self.path("numerics"))

    @property
    def main(self) -> MainControls:
        """Budgets, families and models of the main experiment."""
        return MainControls.from_mappings(
            load_config(self.path("main")), load_config(self.path("budgets"))
        )

    def models(self, names: Sequence[str] | None = None) -> list[ModelSpec]:
        """The models of the main experiment, or those of ``names`` in the same order."""
        specs = list(self.main.models)
        if not names:
            return specs
        unknown = sorted(set(names) - {spec.name for spec in specs})
        if unknown:
            raise StageError(f"unknown models {unknown}")
        return [spec for spec in specs if spec.name in set(names)]

    def model_file(self, name: str) -> Path:
        return self.path("models") / f"{name}.json"

    def sample_file(self, split: str) -> Path:
        return self.path("zones") / f"sample__{split}.parquet"

    def zones_file(self, name: str, split: str) -> Path:
        return self.path("zones") / f"{name}__{split}.npz"

    def values_file(self, name: str, split: str) -> Path:
        return self.path("zones") / f"values__{name}__{split}.parquet"

    def results_dir(self, split: str) -> Path:
        return self.path("results") / split

    def sample_record_file(self, split: str) -> Path:
        return self.results_dir(split) / "sample.json"

    def summary_file(self, name: str, split: str) -> Path:
        return self.results_dir(split) / f"{name}.json"

    def shown(self, path: Path) -> str:
        return shown(path, self.repo)

    def provenance(self) -> dict[str, Any]:
        """Seed, config and state of the code, for every result file."""
        return {
            "master_seed": self.master_seed,
            "config": {
                "file": self.shown(self.config_file),
                "sha256": file_sha256(self.config_file),
                "numerics": self.shown(self.path("numerics")),
                "experiment": self.shown(self.path("experiment")),
            },
            "final": self.final,
            **code_state(self),
        }


# ----- the lock ------------------------------------------------------------------------


def _git_bytes(repo: Path, *arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(repo), *arguments], capture_output=True, check=False)


def access_log_state(job: Job) -> tuple[str | None, str]:
    """Path of the access log in the repository (None if outside) and its state.

    ``LOG_COMMITTED``: the file is the one of the last commit (or there is no file).
    ``LOG_APPENDED``: the committed bytes are the start of the file, and more follows.
    ``LOG_NEW``: the last commit has no such file. ``LOG_CHANGED``: anything else, that
    is a committed row was changed or removed.
    """
    log = job.path("access_log")
    try:
        relative = log.resolve().relative_to(job.repo.resolve()).as_posix()
    except ValueError:
        return None, LOG_NEW
    committed = _git_bytes(job.repo, "show", f"HEAD:{relative}")
    if committed.returncode != 0:
        return relative, LOG_NEW
    present = log.read_bytes() if log.exists() else None
    if present == committed.stdout:
        return relative, LOG_COMMITTED
    if present is not None and present.startswith(committed.stdout):
        return relative, LOG_APPENDED
    return relative, LOG_CHANGED


def code_state(job: Job) -> dict[str, Any]:
    """State of the code for the lock and for the records, without the access log.

    As ``cylmix.provenance.git_state``, but ``git_dirty`` is true when a tracked file
    other than the access log differs from the last commit: a final run adds rows to
    that file between its stages. ``git_dirty_ignores`` names the file that was left out
    (None if the log is not in the repository) and ``access_log_state`` says how it
    differs from the commit.
    """
    state = git_state(job.repo)
    relative, log_state = access_log_state(job)
    if relative is not None:
        others = _git_bytes(
            job.repo,
            "status",
            "--porcelain",
            "--untracked-files=no",
            "--",
            ":(top)",
            f":(top,exclude){relative}",
        )
        if others.returncode != 0:
            raise StageError(f"git status failed: {others.stderr.decode(errors='replace')}")
        state["git_dirty"] = bool(others.stdout.strip())
    return {**state, "git_dirty_ignores": relative, "access_log_state": log_state}


def open_split(job: Job, split: str) -> bool:
    """Check that ``split`` may be read; return True if it is a locked split.

    A locked split needs ``final`` and code that is exactly the last commit: no change
    in a tracked file and no code file that git does not track. The access log alone may
    differ from the commit, and only by rows after the committed rows (``code_state``).
    The check comes before anything is read.
    """
    check_splits([split], allow_locked=job.final)
    locked = split in LOCKED_SPLITS
    if locked:
        state = code_state(job)
        if state["git_dirty"] or state["git_untracked_code"]:
            raise StageError(
                f"the split {split} needs a clean git tree: commit the changes in tracked "
                f"files and the new code files first ({state['git_untracked_code']})"
            )
        if state["access_log_state"] == LOG_CHANGED:
            raise StageError(
                f"the access log {state['git_dirty_ignores']} lost or changed a committed "
                f"row: the split {split} stays closed"
            )
    return locked


def logged_outputs(log: Path, split: str) -> set[str]:
    """The ``output`` entries of the rows of the access log that belong to ``split``."""
    if not log.exists():
        return set()
    with log.open(newline="") as f:
        return {row["output"] for row in csv.DictReader(f) if row["split"] == split}


def append_access(job: Job, split: str, n_passes: int, output: Path, model: Path | None) -> None:
    """Add one row to the access log. ``model`` is None for a read without a model."""
    log = job.path("access_log")
    log.parent.mkdir(parents=True, exist_ok=True)
    is_new = not log.exists()
    row = {
        "utc_time": datetime.now(UTC).isoformat(timespec="seconds"),
        "split": split,
        "model_file": "" if model is None else job.shown(model),
        "model_sha256": "" if model is None else file_sha256(model),
        "git_commit": git_state(job.repo)["git_commit"],
        "n_passes": int(n_passes),
        "output": job.shown(output),
    }
    with log.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ACCESS_LOG_COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def read_split(
    job: Job, split: str, columns: Sequence[str], output: Path, locked: bool
) -> pd.DataFrame:
    """The passes of ``split``. A read of a locked split is logged with its ``output``."""
    passes = load_passes(job.path("passes"), splits=split, allow_locked=job.final, columns=columns)
    if locked:
        append_access(job, split, len(passes), output, None)
    return passes.reset_index(drop=True)


# ----- files ---------------------------------------------------------------------------


def write_json(path: Path, record: Mapping[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record, indent=1, allow_nan=False) + "\n")


def read_json(path: Path) -> dict[str, Any]:
    return json.loads(path.read_text())


def ids_sha256(event_ids: Sequence[Any]) -> str:
    """SHA-256 of the event ids, one per line, in the order given."""
    return hashlib.sha256("\n".join(map(str, event_ids)).encode("utf-8")).hexdigest()


# ----- sample --------------------------------------------------------------------------


def draw_sample(
    match_ids: np.ndarray, per_match: int, master_seed: int, stream_name: str
) -> np.ndarray:
    """Sorted row positions of the sample: ``per_match`` rows of each match, or all.

    The rows of match m are drawn without replacement with the stream
    ``(master_seed, stream_name, m)``, among its rows in the order of the table.
    """
    match_ids = np.asarray(match_ids)
    order = np.argsort(match_ids, kind="stable")
    matches, starts, counts = np.unique(match_ids[order], return_index=True, return_counts=True)
    kept = []
    for match, start, count in zip(matches.tolist(), starts.tolist(), counts.tolist(), strict=True):
        keep = subsample_rows(count, per_match, stream(master_seed, stream_name, int(match)))
        kept.append(order[start : start + count][keep])
    return np.sort(np.concatenate(kept)) if kept else np.empty(0, dtype=np.int64)


def _sample_settings(job: Job) -> dict[str, Any]:
    return {
        "passes_per_match": job.controls.passes_per_match,
        "master_seed": job.master_seed,
        "seed_stream": job.controls.sample_stream,
    }


def stage_sample(job: Job, split: str) -> str:
    """Draw the sample of ``split`` and save its passes and a record of the draw."""
    locked = open_split(job, split)
    out, record_file = job.sample_file(split), job.sample_record_file(split)
    settings = _sample_settings(job)
    if out.exists() or (locked and job.shown(out) in logged_outputs(job.path("access_log"), split)):
        if locked:
            logger.warning("sample of %s: refused, a locked split is sampled one time", split)
            return REFUSED
        old = read_json(record_file) if record_file.exists() else {}
        if any(old.get(key) != value for key, value in settings.items()):
            raise StageError(
                f"{out} was drawn with other settings ({record_file}); remove it and the "
                "zone files made from it to draw a new sample"
            )
        logger.info("sample of %s: exists with the present settings, skipped", split)
        return SKIPPED

    passes = read_split(job, split, SAMPLE_COLUMNS, out, locked)
    rows = draw_sample(
        passes["match_id"].to_numpy(),
        job.controls.passes_per_match,
        job.master_seed,
        job.controls.sample_stream,
    )
    sample = passes.iloc[rows].reset_index(drop=True)
    start = sample[["s_x", "s_y"]].to_numpy(dtype=float)
    end = sample[["e_x", "e_y"]].to_numpy(dtype=float)
    off = int((~on_pitch(start)).sum() + (~on_pitch(end)).sum())
    if off:
        raise StageError(f"{off} start or end points of the sample are off the pitch")
    sample["start_zone"] = zone_index(start)
    sample["end_zone"] = zone_index(end)
    out.parent.mkdir(parents=True, exist_ok=True)
    sample.to_parquet(out, index=False)

    per_match = passes.groupby("match_id").size()
    write_json(
        record_file,
        {
            "split": split,
            **settings,
            "seed_rule": "cylmix.seeds.stream(master_seed, seed_stream, match_id)",
            "n_passes_split": int(len(passes)),
            "n_matches": int(per_match.size),
            "n_matches_kept_whole": int((per_match <= job.controls.passes_per_match).sum()),
            "n_sampled": int(len(sample)),
            "event_ids_sha256": ids_sha256(sample["event_id"]),
            "sample_file": job.shown(out),
            **job.provenance(),
        },
    )
    logger.info("sample of %s: %d passes of %d matches", split, len(sample), per_match.size)
    return DONE


def read_sample(job: Job, split: str) -> pd.DataFrame:
    """The saved sample of ``split``, checked against its record."""
    out, record_file = job.sample_file(split), job.sample_record_file(split)
    if not (out.exists() and record_file.exists()):
        raise StageError(f"no sample of the split {split}: run the stage 'sample' first")
    sample = pd.read_parquet(out)
    record = read_json(record_file)
    if ids_sha256(sample["event_id"]) != record["event_ids_sha256"]:
        raise StageError(f"{out} does not hold the passes of its record {record_file}")
    return sample


# ----- convergence ---------------------------------------------------------------------


def stage_convergence(job: Job, names: Sequence[str] | None = None) -> dict[str, str]:
    """Node test of SPEC section 7.1 on the fitted models, one row per doubling.

    The starts are a fixed subsample of the validation sample. Writes
    ``zone_convergence.csv`` and a record next to it; a model whose rows exist for the
    same starts and controls is not computed again.
    """
    split = job.controls.validation_split
    sample = read_sample(job, split)
    controls = job.zone_controls
    rows = subsample_rows(
        len(sample),
        controls.convergence_starts,
        stream(job.master_seed, job.controls.convergence_stream),
    )
    starts = sample[["s_x", "s_y"]].to_numpy(dtype=float)[rows]
    key = {
        "split": split,
        "n_starts": int(rows.size),
        "starts_sha256": ids_sha256(sample["event_id"].to_numpy()[rows]),
        "first_panel": controls.panel_nodes,
        "tolerance": controls.convergence_tolerance,
        "master_seed": job.master_seed,
        "seed_stream": job.controls.convergence_stream,
    }
    table_file = job.path("results") / "zone_convergence.csv"
    record_file = table_file.with_suffix(".json")
    done = pd.DataFrame(columns=CONVERGENCE_COLUMNS)
    if table_file.exists() and record_file.exists():
        old = read_json(record_file)
        if all(old.get(name) == value for name, value in key.items()):
            done = pd.read_csv(table_file)
        else:
            logger.warning("%s was made with other starts or controls: replaced", table_file)

    states = {}
    for spec in job.models(names):
        if (done["model"] == spec.name).any():
            states[spec.name] = SKIPPED
            continue
        model = model_from_json(job.model_file(spec.name).read_text())
        begin = time.perf_counter()
        result = zone_convergence(
            model,
            starts,
            tolerance=controls.convergence_tolerance,
            first_panel=controls.panel_nodes,
            chunk_rows=controls.chunk_rows,
            n_jobs=job.jobs,
        )
        new = pd.DataFrame(
            [
                {
                    "model": spec.name,
                    "family": spec.family,
                    "K": spec.K,
                    "n_starts": result.n_starts,
                    "n_panel": step.n_panel,
                    "doubled_panel": step.doubled_panel,
                    "mean_tv": step.mean_tv,
                    "max_tv": step.max_tv,
                    "tolerance": result.tolerance,
                    "mean_below_tolerance": step.mean_tv < result.tolerance,
                    "max_below_tolerance": step.max_tv < result.tolerance,
                }
                for step in result.steps
            ],
            columns=CONVERGENCE_COLUMNS,
        )
        done = new if done.empty else pd.concat([done, new], ignore_index=True)
        table_file.parent.mkdir(parents=True, exist_ok=True)
        done.to_csv(table_file, index=False)
        first = done[(done["n_panel"] == controls.panel_nodes)]
        write_json(
            record_file,
            {
                **key,
                "n_models": int(first["model"].nunique()),
                "all_mean_below_tolerance": bool(first["mean_below_tolerance"].all()),
                "all_max_below_tolerance": bool(first["max_below_tolerance"].all()),
                "largest_mean_tv": float(first["mean_tv"].max()),
                "largest_max_tv": float(first["max_tv"].max()),
                "table": job.shown(table_file),
                **job.provenance(),
            },
        )
        # The zones use ``panel_nodes``: the test must pass at that number, not at a larger one.
        passed = result.converged and result.n_panel == controls.panel_nodes
        states[spec.name] = DONE if passed else FAILED
        logger.info(
            "%s: %d -> %d nodes, mean TV %.3g, largest %.3g, %.1f s",
            spec.name,
            result.steps[0].n_panel,
            result.steps[0].doubled_panel,
            result.steps[0].mean_tv,
            result.steps[0].max_tv,
            time.perf_counter() - begin,
        )
    return states


# ----- zones ---------------------------------------------------------------------------


def compute_zones(
    model: Any, starts: np.ndarray, controls: ZoneControls, n_jobs: int
) -> tuple[np.ndarray, np.ndarray]:
    """``zone_probabilities`` over the starts in blocks, so that the progress is logged.

    A block is a whole number of chunks of ``chunk_rows`` starts, so each start is in
    the same chunk as in one call over all starts and gets the same value.
    """
    block = BLOCK_CHUNKS * controls.chunk_rows
    probabilities, feasible = [], []
    for a in range(0, starts.shape[0], block):
        part = zone_probabilities(
            model,
            starts[a : a + block],
            n_panel=controls.panel_nodes,
            chunk_rows=controls.chunk_rows,
            n_jobs=n_jobs,
        )
        probabilities.append(part.probabilities)
        feasible.append(part.feasible)
        logger.info("  %d of %d starts", min(a + block, starts.shape[0]), starts.shape[0])
    return np.concatenate(probabilities), np.concatenate(feasible)


def read_zones(job: Job, name: str, split: str, sample: pd.DataFrame) -> dict[str, np.ndarray]:
    """The saved zone forecast of a model, checked against the sample."""
    with np.load(job.zones_file(name, split)) as data:
        zones = {key: data[key] for key in ("probabilities", "feasible", "event_id")}
    same = (
        zones["event_id"].shape == (len(sample),)
        and (zones["event_id"] == sample["event_id"].to_numpy().astype(str)).all()
    )
    if not same or zones["probabilities"].shape != (len(sample), N_ZONES):
        raise StageError(
            f"{job.zones_file(name, split)} does not belong to the present sample of {split}"
        )
    return zones


def stage_zones(job: Job, split: str, names: Sequence[str] | None = None) -> dict[str, str]:
    """P(zone | s) of each model on the sampled passes, one file per model.

    A model whose file exists is skipped. On a locked split a model whose file exists or
    whose output is in the access log is refused: its zones are computed one time.
    """
    locked = open_split(job, split)
    sample = read_sample(job, split)
    starts = sample[["s_x", "s_y"]].to_numpy(dtype=float)
    event_ids = sample["event_id"].to_numpy().astype(str)
    controls = job.zone_controls
    states = {}
    for spec in job.models(names):
        out, model_file = job.zones_file(spec.name, split), job.model_file(spec.name)
        if locked and (
            out.exists() or job.shown(out) in logged_outputs(job.path("access_log"), split)
        ):
            logger.warning(
                "%s on %s: refused, the zones exist or are in the access log", spec.name, split
            )
            states[spec.name] = REFUSED
            continue
        if out.exists():
            read_zones(job, spec.name, split, sample)
            states[spec.name] = SKIPPED
            continue
        model_text = model_file.read_text()
        if locked:
            # The access is logged before any zone of the locked split is computed.
            append_access(job, split, len(sample), out, model_file)
        logger.info("%s on %d passes of %s", spec.name, len(sample), split)
        begin = time.perf_counter()
        probabilities, feasible = compute_zones(
            model_from_json(model_text), starts, controls, job.jobs
        )
        meta = {
            "model": spec.name,
            "model_sha256": hashlib.sha256(model_text.encode("utf-8")).hexdigest(),
            "split": split,
            "n_panel": controls.panel_nodes,
            **job.provenance(),
        }
        out.parent.mkdir(parents=True, exist_ok=True)
        # Written under another name first: a file with the final name is complete.
        partial = out.with_name(out.stem + ".partial.npz")
        np.savez(
            partial,
            probabilities=probabilities,
            feasible=feasible,
            event_id=event_ids,
            meta=np.array(json.dumps(meta)),
        )
        os.replace(partial, out)
        states[spec.name] = DONE
        logger.info("%s on %s: done in %.1f s", spec.name, split, time.perf_counter() - begin)
    return states


# ----- metrics -------------------------------------------------------------------------


def baseline_forecasts(baselines: Baselines, sample: pd.DataFrame) -> dict[str, np.ndarray]:
    """The (N, 192) forecast of each baseline for the sampled passes."""
    n = len(sample)
    return {
        UNIFORM: uniform_forecast(n),
        MARGINAL: baselines.marginal.predict(n),
        TRANSITION: baselines.transition.predict(sample["start_zone"].to_numpy()),
    }


def check_rows(job: Job, probabilities: np.ndarray) -> dict[str, Any]:
    """Rows of a forecast before the zero rule: no negative cell, each row sums to 1."""
    error = float(np.abs(probabilities.sum(axis=1) - 1.0).max())
    lowest = float(probabilities.min())
    return {
        "min_probability": lowest,
        "rows_non_negative": lowest >= 0.0,
        "max_row_sum_error": error,
        "row_sum_tolerance": job.controls.row_sum_tolerance,
        "rows_sum_to_one": error <= job.controls.row_sum_tolerance,
    }


def check_feasible(
    job: Job, name: str, split: str, sample: pd.DataFrame, feasible: np.ndarray
) -> dict[str, Any]:
    """The sum before the division against exp(log G) of the per-pass score table.

    On a fixed random subsample of the sampled passes (the same rows for every model),
    joined on the event id. The score table is an earlier, separate computation of G(s).
    """
    scores_file = job.path("scores") / f"{name}__{split}.parquet"
    rows = subsample_rows(
        len(sample), job.controls.check_passes, stream(job.master_seed, job.controls.check_stream)
    )
    record: dict[str, Any] = {
        "seed_stream": job.controls.check_stream,
        "scores_file": job.shown(scores_file),
        "tolerance": job.controls.feasible_tolerance,
    }
    if not scores_file.exists():
        return {**record, "n": 0, "max_abs_difference": None, "ok": False, "problem": "no table"}
    ours = pd.DataFrame(
        {"event_id": sample["event_id"].to_numpy()[rows], "feasible": feasible[rows]}
    )
    theirs = pd.read_parquet(scores_file, columns=["event_id", "log_G"])
    joined = ours.merge(theirs, on="event_id", how="left", validate="one_to_one")
    difference = (joined["feasible"] - np.exp(joined["log_G"])).abs()
    n_found = int(joined["log_G"].notna().sum())
    largest = float(difference.max()) if n_found else None
    return {
        **record,
        "n": int(rows.size),
        "n_found": n_found,
        "max_abs_difference": largest,
        "mean_abs_difference": float(difference.mean()) if n_found else None,
        "ok": n_found == rows.size and largest <= job.controls.feasible_tolerance,
    }


def _score(
    job: Job,
    name: str,
    split: str,
    sample: pd.DataFrame,
    probabilities: np.ndarray,
    xt: np.ndarray,
    extra: Mapping[str, Any],
    columns: Mapping[str, np.ndarray],
) -> dict[str, Any]:
    """Metrics of one forecaster: writes its per-pass values and its summary."""
    summary, values = zone_metrics.summarize(
        probabilities,
        sample["end_zone"].to_numpy(),
        xt,
        floor=job.controls.floor,
        n_bins=job.controls.ece_bins,
    )
    values_file = job.values_file(name, split)
    values_file.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.concat(
        [sample[ID_COLUMNS].reset_index(drop=True), pd.DataFrame({**values, **columns})], axis=1
    )
    frame.to_parquet(values_file, index=False)
    record = {
        "forecaster": name,
        "split": split,
        "n_matches": int(sample["match_id"].nunique()),
        **summary,
        **extra,
        "sample": {
            "passes_per_match": job.controls.passes_per_match,
            "event_ids_sha256": ids_sha256(sample["event_id"]),
        },
        "values_file": job.shown(values_file),
        **job.provenance(),
    }
    write_json(job.summary_file(name, split), record)
    return record


def stage_metrics(job: Job, split: str, names: Sequence[str] | None = None) -> dict[str, str]:
    """Metrics of the baselines and of the models on the sampled passes of ``split``."""
    open_split(job, split)
    sample = read_sample(job, split)
    xt_file, baselines_file = job.path("xt"), job.path("baselines")
    xt = load_xt(xt_file).values
    baselines = load_baselines(baselines_file)
    inputs = {
        "xt_file": job.shown(xt_file),
        "xt_sha256": file_sha256(xt_file),
        "baselines_file": job.shown(baselines_file),
        "baselines_sha256": file_sha256(baselines_file),
    }
    states = {}
    for name, probabilities in baseline_forecasts(baselines, sample).items():
        extra = {"kind": "baseline", "check": check_rows(job, probabilities), **inputs}
        if name == TRANSITION:
            extra["alpha"] = float(baselines.alpha)
        record = _score(job, name, split, sample, probabilities, xt, extra, {})
        states[name] = DONE
        logger.info("%s: log-loss %.4f, top-1 %.4f", name, record["log_loss"], record["top1"])

    for spec in job.models(names):
        if not job.zones_file(spec.name, split).exists():
            logger.warning("%s on %s: no zone file, run the stage 'zones'", spec.name, split)
            states[spec.name] = MISSING
            continue
        zones = read_zones(job, spec.name, split, sample)
        check = {
            **check_rows(job, zones["probabilities"]),
            "feasible_mass": check_feasible(job, spec.name, split, sample, zones["feasible"]),
        }
        check["ok"] = bool(
            check["rows_non_negative"] and check["rows_sum_to_one"] and check["feasible_mass"]["ok"]
        )
        extra = {
            "kind": "model",
            "family": spec.family,
            "n_components": spec.K,
            "n_params": spec.q,
            "model_file": job.shown(job.model_file(spec.name)),
            "model_sha256": file_sha256(job.model_file(spec.name)),
            "zones_file": job.shown(job.zones_file(spec.name, split)),
            "n_zero_probabilities": int((zones["probabilities"] == 0.0).sum()),
            "mean_leak_given_start": float(np.mean(1.0 - zones["feasible"])),
            "check": check,
            **inputs,
        }
        record = _score(
            job,
            spec.name,
            split,
            sample,
            zones["probabilities"],
            xt,
            extra,
            {"feasible": zones["feasible"]},
        )
        states[spec.name] = DONE if check["ok"] else FAILED
        logger.info(
            "%s: log-loss %.4f, top-1 %.4f, feasible mass against the scores %s (check %s)",
            spec.name,
            record["log_loss"],
            record["top1"],
            check["feasible_mass"]["max_abs_difference"],
            "ok" if check["ok"] else "FAILED",
        )
    return states


def problems(states: Mapping[str, str]) -> list[str]:
    """The tasks of a stage that did not end well, as text lines."""
    return [f"{name}: {state}" for name, state in states.items() if state in (MISSING, FAILED)]
