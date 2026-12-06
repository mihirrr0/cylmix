"""Completion forecasts of the class fits and of the references on a split (SPEC 7.3, 7.5).

The stages of ``scripts/06b_xpass.py`` and of ``scripts/06d_xpass.py``; each one reads the
saved outputs of the stage before it, and no class model is fitted here.

``references``  the logistic regression and the boosting of both inputs, fitted on the
                training passes and tuned on the validation passes, saved to disk
``predict``     P(complete) of every forecaster for both inputs on all passes of a split
``metrics``     log-loss, Brier, AUC and ECE of every forecaster, the paired differences
                with the match bootstrap, and the tables
``nc2``         the label shuffle: class fits on permuted training labels, scored on
                the validation passes with permuted and with their true labels
``final``       the locked split, one time: ``predict``, ``metrics``, the reliability
                diagram and the table of the players

Forecasters: the mixtures of the families and budgets of the config (two class fits
each), ``logistic``, ``boosting`` and ``prior`` (the constant forecast P = pi_1, the
floor). Inputs: ``full`` = (s, ell, theta), ``prepass`` = (s, theta), shown as "start +
direction", and (Phase 6D, SPEC 7.5) ``start`` = s, shown as "start only". The stages of
Phase 6B use the first two; ``stage_6d_val`` and ``stage_6d_final`` add the third, the
seed replicates of the class fits (scored, never fitted here) and the post hoc tables.

Format of the per-pass files, under ``data/xpass/predictions/<split>/`` (never committed):

- ``passes.parquet``: one row per pass of the split in the row order of the pass table,
  columns ``event_id, match_id, competition_id, player_id, completed``;
- ``passes.json``: the number of rows and ``event_ids_sha256`` = SHA-256 of the event
  ids in that order, each id followed by a newline;
- ``<name>__<input>.npz`` for each forecaster and input, with two float64 arrays of
  shape (N,), row i for row i of ``passes.parquet``: ``probability`` = P(complete)
  after the clip to [1e-12, 1 - 1e-12] (the metrics use this array) and ``unclipped``
  = the same forecast before the clip;
- ``<name>__<input>.json``: ``event_ids_sha256`` of the passes the arrays belong to,
  ``n_clipped``, ``n_nonfinite``, the smallest and the largest probability, and the
  hashes of the model files. A reader compares the hash with ``passes.json``, so arrays
  that do not belong to the rows of ``passes.parquet`` are refused.

The folder ``nc2`` has the same layout for the models of the label shuffle: the files of
its first permutation (replicate 0) and the pass list of the validation split are in the
folder itself, and the forecasts of the replicate r >= 1 are in ``nc2/r<r>/`` (they
belong to the rows of ``nc2/passes.parquet``).

Leakage rules. The prior, the class fits and the references come from the training
passes. The validation passes are used for the grid and the early stopping of the
references only. Each input reads only its own columns of the pass table
(``PASS_COLUMNS``): the start + direction path never loads ``ell`` or a column of the end
point, the start-only path loads ``s_x, s_y`` only, and no column other than
``s_x, s_y, ell, theta`` reaches a forecaster. Rows of the locked split are read by the
final stages only.

The seed replicates r = 1, 2 of the class fits of IND and CYL (SPEC 7.5) are in
``results/models/xpass/<group>/r<r>/`` with the file names of the main fits; their
forecasts go to ``data/xpass/predictions/<split>/<group>/r<r>/`` and belong to the rows
of ``<split>/passes.parquet``.

Lock of the test split (SPEC section 2), with the functions of
``cylmix.decision.destination``: the stage ``final`` needs code that is exactly the last
commit, adds one row to the access log for every read of the pass table and for every
forecast file before it is computed, never computes a logged forecast again, and
refuses to run a second time. The commit that is checked is the one of the repository
that holds the running code (``check_running_code``), and the results and the access log
are in that repository. A final scoring that goes on after an earlier, unfinished one
says so in its record (``resumed``).
"""

import csv
import logging
import os
import subprocess
import time
import zlib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from scipy.special import expit

from cylmix.config import load_config
from cylmix.data.split import TRAIN
from cylmix.decision import xpass_fits, xpass_metrics
from cylmix.decision.destination import (
    ACCESS_LOG_COLUMNS,
    DONE,
    FAILED,
    MISSING,
    REFUSED,
    SKIPPED,
    StageError,
    code_state,
    logged_outputs,
    open_split,
    read_json,
    read_split,
    write_json,
)
from cylmix.decision.xpass import (
    ALL_INPUTS,
    INPUT_KINDS,
    START,
    class_model_paths,
    completion_probability,
    load_class_models,
)
from cylmix.decision.xpass_data import (
    CLASS_LABELS,
    REPLICATE_PREFIX,
    event_ids_sha256,
    fit_stream_keys,
    manifest_entries,
    read_manifest,
    replicate_group,
)
from cylmix.decision.xpass_fits import ClassFit, XPassControls
from cylmix.decision.xpass_references import (
    BOOSTING,
    ID_COLUMNS,
    LOGISTIC,
    PASS_COLUMNS,
    REFERENCES,
    Reference,
    fit_boosting,
    fit_logistic,
    load_reference,
    raw_inputs,
    save_reference,
)
from cylmix.em import CONVERGED, MAX_ITERATIONS
from cylmix.provenance import file_sha256, git_state, shown
from cylmix.seeds import stream, subsample_rows

logger = logging.getLogger(__name__)

CONFIG_BLOCK = "evaluation"
PRIOR = "prior"
MIXTURE, REFERENCE, FLOOR = "mixture", "reference", "floor"
# A forecaster of the list "allow_missing" whose inputs are not there.
LEFT_OUT = "left out on purpose"
# A check of the label shuffle that could not be made: forecasts are not there.
NOT_DONE = "not done"
# The AUC of a forecast without signal.
AUC_OF_CHANCE = 0.5
PASSES_FILE = "passes.parquet"
PASSES_RECORD = "passes.json"
FINAL_RECORD = "final.json"
LABEL = "completed"
EVENT_ID = "event_id"
# Fits with these states are used; a fit that stopped at the iteration limit is
# reported in every record made from it.
USABLE_FITS: tuple[str, ...] = (CONVERGED, MAX_ITERATIONS)


@dataclass(frozen=True)
class Forecaster:
    """One row of the tables. ``q`` is the number of parameters of one class density."""

    name: str
    kind: str
    family: str | None = None
    K: int | None = None
    budget: str | None = None
    q_budget: int | None = None
    q: int | None = None


@dataclass(frozen=True)
class EvalControls:
    """The block ``evaluation`` of ``configs/xpass.yaml``, with the blocks of the fits."""

    fits: XPassControls
    paths: dict[str, str]
    validation_split: str
    final_split: str
    allow_missing: tuple[str, ...]
    reference_family: str
    chunk_rows: int
    ece_bins: int
    references_stream: str
    logistic: dict[str, Any]
    boosting: dict[str, Any]
    seed_keys: dict[str, int]
    nc2_auc_range: tuple[float, float]
    nc2_interval_level: float
    mean_decimals: int
    difference_decimals: int
    figure_budget: str
    figure_families: tuple[str, ...]
    figure_reference: str
    surface: dict[str, float]
    face_validity: dict[str, Any]
    smoke_train_rows: int
    smoke_rows: int
    smoke_stream: str
    phase6d: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        if len(set(self.seed_keys.values())) != len(self.seed_keys):
            raise ValueError("two splits have the same bootstrap seed key")
        if self.chunk_rows < 1:
            raise ValueError("chunk_rows must be at least 1")
        if not 0.0 < self.nc2_interval_level < 1.0:
            raise ValueError("nc2_interval_level must be inside (0, 1)")

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any]) -> "EvalControls":
        block = config[CONFIG_BLOCK]
        references, figures, smoke = block["references"], block["figures"], block["smoke"]
        low, high = (float(value) for value in block["nc2_auc_range"])
        return cls(
            fits=XPassControls.from_mapping(config),
            paths={
                **{str(key): str(value) for key, value in config["paths"].items()},
                **{str(key): str(value) for key, value in block["paths"].items()},
            },
            validation_split=str(block["validation_split"]),
            final_split=str(block["final_split"]),
            allow_missing=tuple(str(name) for name in block["allow_missing"]),
            reference_family=str(block["reference_family"]),
            chunk_rows=int(block["chunk_rows"]),
            ece_bins=int(block["ece_bins"]),
            references_stream=str(references["stream"]),
            logistic=dict(references[LOGISTIC]),
            boosting=dict(references[BOOSTING]),
            seed_keys={str(split): int(key) for split, key in block["seed_keys"].items()},
            nc2_auc_range=(low, high),
            nc2_interval_level=float(block["nc2_interval_level"]),
            mean_decimals=int(block["latex"]["mean_decimals"]),
            difference_decimals=int(block["latex"]["difference_decimals"]),
            figure_budget=str(figures["budget"]),
            figure_families=tuple(str(family) for family in figures["families"]),
            figure_reference=str(figures["reference"]),
            surface={str(key): float(value) for key, value in figures["surface"].items()},
            face_validity=dict(block["face_validity"]),
            smoke_train_rows=int(smoke["train_rows"]),
            smoke_rows=int(smoke["rows"]),
            smoke_stream=str(smoke["stream"]),
            phase6d=dict(block.get("phase6d") or {}),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "EvalControls":
        return cls.from_mapping(load_config(path))


@dataclass(frozen=True)
class Job:
    """One call of a stage: the controls, the folders and the state of the lock.

    ``root`` holds ``data/``, ``results/`` and the config files that the controls name.
    ``repo`` is the git repository of the code. ``final`` opens the locked split.
    ``smoke`` runs on a subsample of the rows and marks every output. ``allow_missing``
    adds names to the list of the config.
    """

    controls: EvalControls
    root: Path
    repo: Path
    config_file: Path
    final: bool = False
    jobs: int = 8
    smoke: bool = False
    allow_missing: tuple[str, ...] = field(default=())

    def path(self, key: str) -> Path:
        return self.root / self.controls.paths[key]

    def shown(self, path: Path) -> str:
        return shown(path, self.repo)

    @property
    def fit_job(self) -> xpass_fits.Job:
        return xpass_fits.Job(controls=self.controls.fits, root=self.root, repo=self.repo)

    @property
    def master_seed(self) -> int:
        return int(load_config(self.path("experiment"))["master_seed"])

    @property
    def bootstrap(self) -> dict[str, Any]:
        return load_config(self.path("experiment"))["bootstrap"]

    @property
    def budgets(self) -> dict[str, Any]:
        return load_config(self.path("budgets"))["budgets"]

    @property
    def allowed_missing(self) -> frozenset[str]:
        return frozenset(self.controls.allow_missing) | frozenset(self.allow_missing)

    def budget_names(self) -> list[str]:
        """The budgets of the config by growing size."""
        table = self.budgets
        return sorted(self.controls.fits.budget_names, key=lambda name: int(table[name]["q"]))

    def mixtures(self) -> list[Forecaster]:
        """The mixtures of the config: budgets by growing size, families in config order."""
        table = self.budgets
        out = []
        for budget in self.budget_names():
            entry = table[budget]
            for family in self.controls.fits.families:
                K = int(entry["K"][family])
                q = entry.get("gmm4_q") if family == "GMM4" else entry["q"]
                out.append(
                    Forecaster(
                        name=f"{family}-{K}",
                        kind=MIXTURE,
                        family=family,
                        K=K,
                        budget=budget,
                        q_budget=int(entry["q"]),
                        q=None if q is None else int(q),
                    )
                )
        return out

    def forecasters(self, names: Sequence[str] | None = None) -> list[Forecaster]:
        """The floor, the references and the mixtures, or those of ``names``."""
        every = [
            Forecaster(PRIOR, FLOOR),
            *(Forecaster(name, REFERENCE) for name in REFERENCES),
            *self.mixtures(),
        ]
        if not names:
            return every
        unknown = sorted(set(names) - {forecaster.name for forecaster in every})
        if unknown:
            raise StageError(f"unknown forecasters {unknown}")
        return [forecaster for forecaster in every if forecaster.name in set(names)]

    def nc2_forecasters(self) -> list[Forecaster]:
        return [
            Forecaster(f"{family}-{K}", MIXTURE, family=family, K=K)
            for family, K in self.controls.fits.nc2_models
        ]

    def models_dir(self, group: str = "") -> Path:
        return self.fit_job.models_dir(group)

    def predictions_dir(self, group: str) -> Path:
        """Folder of the per-pass files of a split, or of the label shuffle."""
        return self.path("predictions") / group

    def summary_file(self, name: str, input: str, split: str) -> Path:
        return self.path("results") / split / f"{name}__{input}.json"

    def reference_file(self, name: str, input: str) -> Path:
        return self.path("references") / f"{name}__{input}.joblib"

    def reference_record_file(self, name: str, input: str) -> Path:
        return self.path("references") / f"{name}__{input}.json"

    @property
    def references_record(self) -> Path:
        return self.path("results") / "references.json"

    def smoke_record(self) -> dict[str, Any] | bool:
        if not self.smoke:
            return False
        return {
            "note": "SMOKE RUN on a subsample of the rows: a test of the code, not a result",
            "train_rows": self.controls.smoke_train_rows,
            "rows": self.controls.smoke_rows,
            "seed_stream": self.controls.smoke_stream,
        }

    def provenance(self) -> dict[str, Any]:
        """Seed, config and state of the code, for every result file."""
        return {
            "master_seed": self.master_seed,
            "config": {
                "file": self.shown(self.config_file),
                "sha256": file_sha256(self.config_file),
                "experiment": self.shown(self.path("experiment")),
                "budgets": self.shown(self.path("budgets")),
            },
            "final": self.final,
            "smoke": self.smoke_record(),
            **code_state(self),
        }


def name_key(name: str) -> int:
    """Integer key of a name: CRC-32 of its text, the rule of ``cylmix.seeds.stream``."""
    return zlib.crc32(name.encode("utf-8"))


# ----- the passes ----------------------------------------------------------------------


def read_passes(
    job: Job, split: str, columns: Sequence[str], output: Path, locked: bool
) -> pd.DataFrame:
    """Rows of ``split`` with ``columns``, in the order of the pass table.

    A read of a locked split is logged with ``output``. A smoke run keeps a fixed random
    subsample of the rows, the same rows for every read of the split.
    """
    passes = read_split(job, split, columns, output, locked)
    if job.smoke:
        size = job.controls.smoke_train_rows if split == TRAIN else job.controls.smoke_rows
        seed = stream(job.master_seed, job.controls.smoke_stream, name_key(split))
        passes = passes.iloc[subsample_rows(len(passes), size, seed)].reset_index(drop=True)
    return passes


def labels(passes: pd.DataFrame) -> np.ndarray:
    """The column ``completed`` as 0 and 1."""
    y = passes[LABEL].to_numpy()
    if not np.isin(y, (0, 1)).all():
        raise StageError("the column 'completed' must hold 0 and 1 only")
    return y.astype(np.int8)


def training_prior(job: Job) -> float:
    """pi_1 of the manifest of the class data, made from the present pass table."""
    manifest_file = job.path("manifest")
    manifest = read_manifest(manifest_file)
    if manifest is None:
        raise StageError(f"no manifest of the class data at {manifest_file}")
    if manifest["passes"]["split"] != TRAIN:
        raise StageError("the prior of the manifest is not the one of the training passes")
    if manifest["passes"]["sha256"] != file_sha256(job.path("passes")):
        raise StageError("the pass table is not the one of the manifest of the class data")
    prior = manifest["prior"]
    if prior["pi_completed"] != prior["n_completed"] / prior["n_passes"]:
        raise StageError("the prior of the manifest is not n_completed / n_passes")
    return float(prior["pi_completed"])


def passes_files(job: Job, group: str) -> tuple[Path, Path]:
    folder = job.predictions_dir(group)
    return folder / PASSES_FILE, folder / PASSES_RECORD


def read_ids(job: Job, group: str) -> pd.DataFrame:
    """The saved id table of a group, checked against its record."""
    table_file, record_file = passes_files(job, group)
    if not (table_file.exists() and record_file.exists()):
        raise StageError(f"no pass list {table_file}: run the stage 'predict' first")
    ids = pd.read_parquet(table_file)
    record = read_json(record_file)
    if list(ids.columns) != list(ID_COLUMNS):
        raise StageError(f"{table_file} does not have the columns {list(ID_COLUMNS)}")
    if (
        len(ids) != record["n_passes"]
        or event_ids_sha256(ids[EVENT_ID]) != record["event_ids_sha256"]
    ):
        raise StageError(f"{table_file} does not hold the passes of its record {record_file}")
    if bool(record.get("smoke")) != job.smoke:
        raise StageError(f"{table_file} is {'not ' if job.smoke else ''}a smoke output")
    return ids


def ensure_ids(job: Job, split: str, group: str, locked: bool) -> pd.DataFrame:
    """Write the id table of ``split`` to the folder of ``group`` if it is not there."""
    table_file, record_file = passes_files(job, group)
    if table_file.exists() and record_file.exists():
        return read_ids(job, group)
    if locked and job.shown(table_file) in logged_outputs(job.path("access_log"), split):
        raise StageError(
            f"{table_file} is in the access log but not on disk: the locked split is not "
            "read a second time"
        )
    ids = read_passes(job, split, ID_COLUMNS, table_file, locked)[list(ID_COLUMNS)]
    labels(ids)
    if ids[EVENT_ID].duplicated().any():
        raise StageError(f"an event id of the split {split} is there more than one time")
    table_file.parent.mkdir(parents=True, exist_ok=True)
    ids.to_parquet(table_file, index=False)
    write_json(
        record_file,
        {
            "split": split,
            "n_passes": int(len(ids)),
            "n_matches": int(ids["match_id"].nunique()),
            "n_completed": int(labels(ids).sum()),
            "columns": list(ID_COLUMNS),
            "event_ids_sha256": event_ids_sha256(ids[EVENT_ID]),
            "event_ids_rule": "SHA-256 of the event ids in row order, each followed by a newline",
            **job.provenance(),
        },
    )
    return ids


def read_inputs(
    job: Job, split: str, input: str, ids: pd.DataFrame, output: Path, locked: bool
) -> pd.DataFrame:
    """The columns of the pass table that ``input`` may read, for the rows of ``ids``."""
    frame = read_passes(job, split, [EVENT_ID, *PASS_COLUMNS[input]], output, locked)
    if not frame[EVENT_ID].equals(ids[EVENT_ID]):
        raise StageError(f"the passes of {split} are not in the order of the saved id table")
    return frame.drop(columns=[EVENT_ID])


def mixture_arrays(inputs: pd.DataFrame, input: str) -> tuple[np.ndarray, np.ndarray | None]:
    """``(z, theta)`` for the full input, ``(s, theta)`` for the start + direction input
    and ``(s, None)`` for the start-only input, whose table has no ``theta`` column."""
    columns = [name for name in PASS_COLUMNS[input] if name != "theta"]
    theta = inputs["theta"].to_numpy(dtype=float) if "theta" in PASS_COLUMNS[input] else None
    return inputs[columns].to_numpy(dtype=float), theta


# ----- class fits and references on disk -----------------------------------------------


def class_fits(job: Job, forecaster: Forecaster, group: str = "") -> list[ClassFit]:
    """The two class fits of a mixture, of the real classes or of the label shuffle."""
    return [
        fit
        for fit in job.fit_job.fits()
        if fit.group == group and fit.family == forecaster.family and fit.K == forecaster.K
    ]


def fit_problems(job: Job, forecaster: Forecaster, group: str = "") -> tuple[list[str], list[str]]:
    """Why the class fits of a mixture cannot be used, and what to know when they can.

    First list: a class fit is absent, was made from other inputs or failed. Second
    list: a class fit stopped at the iteration limit or is flagged; it is used and the
    note goes into every record.
    """
    manifest = read_manifest(job.path("manifest"))
    if manifest is None:
        return [f"no manifest of the class data at {job.path('manifest')}"], []
    fit_job = job.fit_job
    fits = class_fits(job, forecaster, group)
    if len(fits) != len(CLASS_LABELS):
        return [f"{forecaster.name} is not a model of the config"], []
    blocking, notes = [], []
    for fit in fits:
        try:
            state = xpass_fits.fit_state(fit_job, fit, manifest)
        except KeyError:
            # A replicate of the label shuffle that the stage "prepare" has not written.
            blocking.append(f"{fit.label}: no class data in the manifest")
            continue
        if state not in USABLE_FITS:
            blocking.append(f"{fit.label}: {state or 'no fit'}")
            continue
        report = xpass_fits.read_report(fit_job, fit) or {}
        if state != CONVERGED:
            notes.append(f"{fit.label}: {state}")
        if report.get("flagged"):
            notes.append(f"{fit.label}: flagged")
    return blocking, notes


# ----- seed replicates of the class fits (SPEC 7.5) ------------------------------------


def seed_settings(job: Job) -> dict[str, Any]:
    """The block ``phase6d.seeds`` of the config."""
    settings = job.controls.phase6d.get("seeds")
    if not settings:
        raise StageError("the config has no block evaluation.phase6d.seeds")
    return settings


def seed_replicates(job: Job) -> list[int]:
    """The seed replicates r >= 1 of the config; r = 0 is the main fit."""
    replicates = [int(r) for r in seed_settings(job)["replicates"]]
    if any(r < 1 for r in replicates) or len(set(replicates)) != len(replicates):
        raise StageError(f"the seed replicates must be distinct and >= 1, got {replicates}")
    return replicates


def seed_models_dir(job: Job, replicate: int) -> Path:
    """Folder of the class fits of the seed replicate r: ``<models>/<group>/r<r>``."""
    return job.models_dir() / str(seed_settings(job)["group"]) / f"{REPLICATE_PREFIX}{replicate}"


def seed_forecasters(job: Job) -> list[Forecaster]:
    """The mixtures that have seed replicates: the families and budgets of the config."""
    settings = seed_settings(job)
    families, budgets = set(settings["families"]), set(settings["budgets"])
    return [m for m in job.mixtures() if m.family in families and m.budget in budgets]


def seed_group(split: str, replicate: int, job: Job) -> str:
    """Folder of the forecasts of a seed replicate below the predictions folder."""
    return f"{split}/{seed_settings(job)['group']}/{REPLICATE_PREFIX}{replicate}"


def seed_fit_problems(
    job: Job, forecaster: Forecaster, replicate: int
) -> tuple[list[str], list[str]]:
    """Why the class fits of a seed replicate cannot be used, and what to know when they can.

    A fit is used when its model file and its report exist, the report has a usable
    status, the hash of the model file, the master seed, the stream keys
    ``(stream, class name, r)`` of SPEC 7.5 and the hash of the class file of the main
    fits (the same training passes). Second list: a fit that stopped at the iteration
    limit or is flagged; it is used and the note goes into every record.
    """
    settings = seed_settings(job)
    manifest = read_manifest(job.path("manifest"))
    if manifest is None:
        return [f"no manifest of the class data at {job.path('manifest')}"], []
    classes = manifest_entries(manifest)
    folder = seed_models_dir(job, replicate)
    blocking, notes = [], []
    for class_name, model_file in zip(
        CLASS_LABELS, class_model_paths(forecaster.name, folder), strict=True
    ):
        label = f"{forecaster.name}__{class_name} (seed replicate {replicate})"
        report_file = model_file.with_suffix(".fit.json")
        report = read_manifest(report_file)
        if report is None or not model_file.exists():
            blocking.append(f"{label}: no fit")
            continue
        state = str(report.get("status"))
        same = (
            report.get("master_seed") == job.master_seed
            and list(report.get("stream_keys", []))
            == list(fit_stream_keys(str(settings["stream"]), class_name, replicate))
            and report.get("data", {}).get("sha256") == classes[class_name]["sha256"]
            and report.get("model_sha256") == file_sha256(model_file)
        )
        if not same:
            blocking.append(f"{label}: stale (other seed, stream keys, class file or model)")
        elif state not in USABLE_FITS:
            blocking.append(f"{label}: {state}")
        else:
            if state != CONVERGED:
                notes.append(f"{label}: {state}")
            if report.get("flagged"):
                notes.append(f"{label}: flagged")
    return blocking, notes


def read_references_record(job: Job) -> dict[str, Any]:
    if not job.references_record.exists():
        raise StageError(f"no {job.references_record}: run the stage 'references' first")
    return read_json(job.references_record)


def reference_entry(job: Job, name: str, input: str) -> dict[str, Any]:
    """The record of a fitted reference in ``references.json``."""
    record = read_references_record(job)
    if bool(record.get("smoke")) != job.smoke:
        raise StageError(f"{job.references_record} is {'not ' if job.smoke else ''}a smoke output")
    for entry in record["references"]:
        if entry["reference"] == name and entry["input"] == input:
            return entry
    raise StageError(f"{job.references_record} has no entry of {name} ({input})")


def reference_problems(job: Job, name: str, input: str) -> list[str]:
    """Why the saved reference cannot be used: no record, no file or another file."""
    try:
        entry = reference_entry(job, name, input)
    except StageError as error:
        return [str(error)]
    file = job.reference_file(name, input)
    if not file.exists():
        return [f"no file {file}"]
    if file_sha256(file) != entry["estimator_sha256"]:
        return [f"{file} is not the file of {job.references_record}"]
    return []


def missing_inputs(
    job: Job, forecaster: Forecaster, input: str, group: str = "", replicate: int | None = None
) -> list[str]:
    """Reasons why ``forecaster`` cannot be computed for ``input``; empty if it can.

    ``replicate`` names a seed replicate r >= 1 of the class fits (SPEC 7.5).
    """
    if forecaster.kind == MIXTURE and replicate is not None:
        return seed_fit_problems(job, forecaster, replicate)[0]
    if forecaster.kind == MIXTURE:
        return fit_problems(job, forecaster, group)[0]
    if forecaster.kind == REFERENCE:
        return reference_problems(job, forecaster.name, input)
    return []


def missing_state(job: Job, forecaster: Forecaster) -> str:
    return LEFT_OUT if forecaster.name in job.allowed_missing else MISSING


# ----- references ----------------------------------------------------------------------


def reference_seed(job: Job, name: str, input: str) -> int:
    """``random_state`` of a reference, from the stream (stream, name, input)."""
    seed = stream(job.master_seed, job.controls.references_stream, name_key(name), name_key(input))
    return int(seed.generate_state(1)[0])


def _reference_settings(job: Job, name: str, input: str, data: Mapping[str, Any]) -> dict[str, Any]:
    """What decides a fitted reference: the grid, the seed and the passes."""
    grid = job.controls.logistic if name == LOGISTIC else job.controls.boosting
    return {
        "reference": name,
        "input": input,
        "grid_settings": dict(grid),
        "master_seed": job.master_seed,
        "seed_stream": job.controls.references_stream,
        "random_state": reference_seed(job, name, input),
        "data": dict(data),
        "smoke": job.smoke_record(),
    }


def fit_reference(
    job: Job,
    name: str,
    input: str,
    training: pd.DataFrame,
    validation: pd.DataFrame,
) -> tuple[Reference, dict[str, Any]]:
    """Fit one reference on ``training`` and tune it on ``validation`` (SPEC 7.3)."""
    raw_train, raw_val = raw_inputs(training, input), raw_inputs(validation, input)
    y_train, y_val = labels(training), labels(validation)
    if name == LOGISTIC:
        settings = job.controls.logistic
        return fit_logistic(
            raw_train,
            y_train,
            raw_val,
            y_val,
            input=input,
            grid=settings["C"],
            max_iter=settings["max_iter"],
            tol=settings["tol"],
        )
    settings = job.controls.boosting
    return fit_boosting(
        raw_train,
        y_train,
        raw_val,
        y_val,
        input=input,
        learning_rates=settings["learning_rate"],
        max_leaf_nodes=settings["max_leaf_nodes"],
        max_iter=settings["max_iter"],
        n_iter_no_change=settings["n_iter_no_change"],
        random_state=reference_seed(job, name, input),
    )


def stage_references(
    job: Job, names: Sequence[str] | None = None, inputs: Sequence[str] = INPUT_KINDS
) -> dict[str, str]:
    """Fit and save the references of ``inputs``; write ``references.json``.

    Training passes for the fits, validation passes for the grid and the early stopping.
    A reference whose file exists and was made with the present settings and passes is
    skipped. ``references.json`` lists every saved reference of every input. The locked
    splits are never opened here.
    """
    if job.final:
        raise StageError("the references are fitted before the final scoring, not in it")
    wanted = [name for name in REFERENCES if not names or name in names]
    validation_split = job.controls.validation_split
    prior = training_prior(job)
    states: dict[str, str] = {}
    for input in inputs:
        columns = [EVENT_ID, LABEL, *PASS_COLUMNS[input]]
        training = validation = None
        for name in wanted:
            label = f"{name} ({input})"
            out, record_file = (
                job.reference_file(name, input),
                job.reference_record_file(name, input),
            )
            if training is None:
                training = read_passes(job, TRAIN, columns, out, False)
                validation = read_passes(job, validation_split, columns, out, False)
                data = {
                    "training_split": TRAIN,
                    "n_training": int(len(training)),
                    "training_event_ids_sha256": event_ids_sha256(training[EVENT_ID]),
                    "training_completion_rate": float(labels(training).mean()),
                    "validation_split": validation_split,
                    "n_validation": int(len(validation)),
                    "validation_event_ids_sha256": event_ids_sha256(validation[EVENT_ID]),
                }
                if not job.smoke and data["training_completion_rate"] != prior:
                    raise StageError("the training passes do not have the prior of the manifest")
            settings = _reference_settings(job, name, input, data)
            if out.exists() and record_file.exists():
                old = read_json(record_file)
                same = all(old.get(key) == value for key, value in settings.items())
                if same and old.get("estimator_sha256") == file_sha256(out):
                    states[label] = SKIPPED
                    continue
                logger.warning("%s was made with other settings or passes: fitted again", out)
            logger.info(
                "%s: %d training and %d validation passes", label, len(training), len(validation)
            )
            begin = time.perf_counter()
            reference, record = fit_reference(job, name, input, training, validation)
            sha256 = save_reference(reference, out)
            write_json(
                record_file,
                {
                    **settings,
                    **record,
                    "estimator_file": job.shown(out),
                    "estimator_sha256": sha256,
                    "n_threads": job.jobs,
                    "seconds": time.perf_counter() - begin,
                    **job.provenance(),
                },
            )
            states[label] = DONE
            logger.info(
                "%s: chosen %s, %.1f s", label, record["chosen"], time.perf_counter() - begin
            )
    entries = [
        read_json(job.reference_record_file(name, input))
        for name in REFERENCES
        for input in ALL_INPUTS
        if job.reference_record_file(name, input).exists()
    ]
    write_json(
        job.references_record,
        {
            "rule": "SPEC section 7.3: fitted on the training passes; the validation passes "
            "choose the grid cell and stop the boosting",
            "references": entries,
            **job.provenance(),
        },
    )
    return states


# ----- predict -------------------------------------------------------------------------


@dataclass(frozen=True)
class Prediction:
    """A saved forecast: the two arrays and the record next to them."""

    probability: np.ndarray
    unclipped: np.ndarray
    record: dict[str, Any]


def prediction_files(job: Job, group: str, name: str, input: str) -> tuple[Path, Path]:
    folder = job.predictions_dir(group)
    return folder / f"{name}__{input}.npz", folder / f"{name}__{input}.json"


def read_prediction(job: Job, group: str, name: str, input: str, ids: pd.DataFrame) -> Prediction:
    """A saved forecast, refused if it does not belong to the rows of ``ids``."""
    array_file, record_file = prediction_files(job, group, name, input)
    record = read_json(record_file)
    with np.load(array_file) as data:
        probability, unclipped = data["probability"], data["unclipped"]
    if (
        record["event_ids_sha256"] != event_ids_sha256(ids[EVENT_ID])
        or probability.shape != (len(ids),)
        or unclipped.shape != (len(ids),)
    ):
        raise StageError(f"{array_file} does not belong to the passes of the saved id table")
    return Prediction(probability, unclipped, record)


def mixture_forecast(
    job: Job,
    name: str,
    group: str,
    prior: float,
    inputs: pd.DataFrame,
    input: str,
    folder: Path | None = None,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """Clipped and unclipped P(complete) of a pair of class fits, in chunks of rows.

    The class fits are read from ``folder`` (default: the folder of ``group``).
    """
    models = load_class_models(name, job.models_dir(group) if folder is None else folder)
    x, theta = mixture_arrays(inputs, input)
    probability, log_odds, n_clipped, n_nonfinite = [], [], 0, 0
    for a in range(0, x.shape[0], job.controls.chunk_rows):
        rows = slice(a, a + job.controls.chunk_rows)
        part = completion_probability(
            models.completed,
            models.failed,
            prior,
            x[rows],
            None if theta is None else theta[rows],
            input=input,
            n_jobs=job.jobs,
        )
        probability.append(part.probability)
        log_odds.append(part.log_odds)
        n_clipped += part.n_clipped
        n_nonfinite += part.n_nonfinite
    # The forecast before the clip is 1 / (1 + exp(-d)) of the log-odds d.
    return np.concatenate(probability), expit(np.concatenate(log_odds)), n_clipped, n_nonfinite


def forecast(
    job: Job,
    forecaster: Forecaster,
    group: str,
    prior: float,
    inputs: pd.DataFrame,
    input: str,
    replicate: int | None = None,
) -> tuple[np.ndarray, np.ndarray, int, int]:
    """``(probability, unclipped, n_clipped, n_nonfinite)`` of one forecaster and input."""
    if forecaster.kind == MIXTURE:
        folder = None if replicate is None else seed_models_dir(job, replicate)
        return mixture_forecast(job, forecaster.name, group, prior, inputs, input, folder)
    if forecaster.kind == REFERENCE:
        entry = reference_entry(job, forecaster.name, input)
        reference = load_reference(
            job.reference_file(forecaster.name, input), entry["estimator_sha256"]
        )
        unclipped = reference.predict(raw_inputs(inputs, input))
    else:
        unclipped = np.full(len(inputs), prior)
    probability, n_clipped = xpass_metrics.clip_probability(unclipped)
    return probability, unclipped, n_clipped, int((~np.isfinite(unclipped)).sum())


def input_files(
    job: Job, forecaster: Forecaster, input: str, group: str, replicate: int | None = None
) -> list[Path]:
    """The files that decide the forecast: class models, saved reference or manifest."""
    if forecaster.kind == MIXTURE and replicate is not None:
        return list(class_model_paths(forecaster.name, seed_models_dir(job, replicate)))
    if forecaster.kind == MIXTURE:
        return [job.fit_job.model_file(fit) for fit in class_fits(job, forecaster, group)]
    if forecaster.kind == REFERENCE:
        return [job.reference_file(forecaster.name, input)]
    return [job.path("manifest")]


def log_access(
    job: Job, split: str, n_passes: int, output: Path, models: Sequence[Path], note: str = ""
) -> None:
    """One row of the access log for ``output``; several model files are joined by ';'.

    ``note`` says what was read when it is not the pass table; it follows the output in
    brackets.
    """
    log = job.path("access_log")
    log.parent.mkdir(parents=True, exist_ok=True)
    is_new = not log.exists()
    row = {
        "utc_time": datetime.now(UTC).isoformat(timespec="seconds"),
        "split": split,
        "model_file": ";".join(job.shown(model) for model in models),
        "model_sha256": ";".join(file_sha256(model) for model in models),
        "git_commit": git_state(job.repo)["git_commit"],
        "n_passes": int(n_passes),
        "output": job.shown(output) + (f" ({note})" if note else ""),
    }
    with log.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ACCESS_LOG_COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def logged_rows(job: Job, split: str) -> list[dict[str, str]]:
    """The rows of the access log that belong to ``split``, in the order of the file."""
    log = job.path("access_log")
    if not log.exists():
        return []
    with log.open(newline="") as f:
        return [row for row in csv.DictReader(f) if row["split"] == split]


def _is_current(job: Job, record_file: Path, expected: Mapping[str, Any]) -> bool:
    if not record_file.exists():
        return False
    old = read_json(record_file)
    return all(old.get(key) == value for key, value in expected.items())


def predict_group(
    job: Job,
    split: str,
    group: str,
    forecasters: Sequence[Forecaster],
    locked: bool,
    model_group: str = "",
    ids_group: str | None = None,
    inputs: Sequence[str] = INPUT_KINDS,
    replicate: int | None = None,
) -> dict[str, str]:
    """Forecasts of ``forecasters`` on the passes of ``split``, saved in the folder ``group``.

    ``model_group`` is the group of the class fits (``""`` or a replicate of the label
    shuffle), and ``replicate`` a seed replicate r >= 1 of SPEC 7.5 (its class fits are
    in ``seed_models_dir``). ``ids_group`` is the folder of the pass list (default:
    ``group``), so the replicates share one list. On an open split a forecast whose
    files exist and were made from the present inputs is skipped, and one made from
    other inputs is computed again. On a locked split a forecast whose file exists or
    whose output is in the access log is refused.
    """
    prior = training_prior(job)
    ids = ensure_ids(job, split, group if ids_group is None else ids_group, locked)
    ids_sha256 = event_ids_sha256(ids[EVENT_ID])
    folder = job.predictions_dir(group)
    states: dict[str, str] = {}
    for input in inputs:
        todo: list[tuple[Forecaster, dict[str, Any]]] = []
        for forecaster in forecasters:
            label = f"{forecaster.name} ({input})"
            array_file, record_file = prediction_files(job, group, forecaster.name, input)
            if locked and (
                array_file.exists()
                or job.shown(array_file) in logged_outputs(job.path("access_log"), split)
            ):
                logger.warning("%s on %s: refused, it exists or is in the access log", label, split)
                states[label] = REFUSED
                continue
            reasons = missing_inputs(job, forecaster, input, model_group, replicate)
            if reasons:
                states[label] = missing_state(job, forecaster)
                logger.warning("%s: %s (%s)", label, states[label], "; ".join(reasons))
                continue
            files = input_files(job, forecaster, input, model_group, replicate)
            expected = {
                "event_ids_sha256": ids_sha256,
                "prior_completed": prior,
                "input_files": [job.shown(file) for file in files],
                "input_sha256": [file_sha256(file) for file in files],
            }
            if array_file.exists() and _is_current(job, record_file, expected):
                states[label] = SKIPPED
                continue
            todo.append((forecaster, expected))
        if not todo:
            continue
        pass_inputs = read_inputs(job, split, input, ids, folder, locked)
        for forecaster, expected in todo:
            label = f"{forecaster.name} ({input})"
            array_file, record_file = prediction_files(job, group, forecaster.name, input)
            files = input_files(job, forecaster, input, model_group, replicate)
            if locked:
                # The access is logged before any forecast of the locked split is computed.
                log_access(job, split, len(ids), array_file, files)
            begin = time.perf_counter()
            probability, unclipped, n_clipped, n_nonfinite = forecast(
                job, forecaster, model_group, prior, pass_inputs, input, replicate
            )
            seconds = time.perf_counter() - begin
            finite = np.isfinite(probability)
            notes = []
            if forecaster.kind == MIXTURE and replicate is not None:
                notes = seed_fit_problems(job, forecaster, replicate)[1]
            elif forecaster.kind == MIXTURE:
                notes = fit_problems(job, forecaster, model_group)[1]
            record = {
                "forecaster": forecaster.name,
                "kind": forecaster.kind,
                "input": input,
                "columns_read": list(PASS_COLUMNS[input]) if forecaster.kind != FLOOR else [],
                "split": split,
                "group": group,
                **({} if replicate is None else {"seed_replicate": replicate}),
                "n": int(len(ids)),
                **expected,
                "n_clipped": int(n_clipped),
                "n_nonfinite": int(n_nonfinite),
                "min_probability": float(probability[finite].min()) if finite.any() else None,
                "max_probability": float(probability[finite].max()) if finite.any() else None,
                "fit_notes": notes,
                "seconds": seconds,
                "arrays": {
                    "file": job.shown(array_file),
                    "probability": "P(complete), clipped to [1e-12, 1 - 1e-12], float64 (N,)",
                    "unclipped": "the same forecast before the clip, float64 (N,)",
                },
                **job.provenance(),
            }
            array_file.parent.mkdir(parents=True, exist_ok=True)
            # Written under another name first: a file with the final name is complete.
            partial = array_file.with_name(array_file.stem + ".partial.npz")
            np.savez(partial, probability=probability, unclipped=unclipped)
            os.replace(partial, array_file)
            write_json(record_file, record)
            states[label] = DONE if finite.all() else FAILED
            logger.info(
                "%s on %s: %d passes, %d clipped, %d not finite, %.1f s",
                label,
                split,
                len(ids),
                n_clipped,
                n_nonfinite,
                seconds,
            )
    return states


def stage_predict(job: Job, split: str, names: Sequence[str] | None = None) -> dict[str, str]:
    """P(complete) of every forecaster for both inputs on all passes of ``split``."""
    locked = open_split(job, split)
    return predict_group(job, split, split, job.forecasters(names), locked)


# ----- metrics -------------------------------------------------------------------------


@dataclass(frozen=True)
class Scored:
    """The forecasts of one split that the tables and the figures use.

    ``probability[(name, input)]`` holds the clipped forecast of the passes of ``ids``
    and ``summaries`` the record of its metrics. ``states`` has one entry per
    forecaster and input, also for those that are not there.
    """

    ids: pd.DataFrame
    probability: dict[tuple[str, str], np.ndarray]
    summaries: dict[tuple[str, str], dict[str, Any]]
    states: dict[str, str]

    @property
    def y(self) -> np.ndarray:
        return labels(self.ids)


def load_scored(
    job: Job,
    split: str,
    names: Sequence[str] | None = None,
    write: bool | Sequence[str] = False,
    inputs: Sequence[str] = INPUT_KINDS,
) -> Scored:
    """Read the saved forecasts of ``split`` and compute the metrics of each one.

    With ``write`` the summary of each forecaster and input is written to
    ``results/xpass/<split>/<name>__<input>.json``; a list of inputs writes those inputs
    only (the summaries of the other inputs keep the record of the run that made them).
    """
    write_inputs = set(inputs) if write is True else set(write or ())
    ids = read_ids(job, split)
    y = labels(ids)
    probability: dict[tuple[str, str], np.ndarray] = {}
    summaries: dict[tuple[str, str], dict[str, Any]] = {}
    states: dict[str, str] = {}
    for forecaster in job.forecasters(names):
        for input in inputs:
            label = f"{forecaster.name} ({input})"
            array_file, record_file = prediction_files(job, split, forecaster.name, input)
            if not (array_file.exists() and record_file.exists()):
                states[label] = missing_state(job, forecaster)
                logger.warning("%s on %s: %s, no forecast file", label, split, states[label])
                continue
            saved = read_prediction(job, split, forecaster.name, input, ids)
            if not np.isfinite(saved.probability).all():
                states[label] = FAILED
                logger.warning("%s on %s: a forecast is not finite, no metrics", label, split)
                continue
            clipped, n_clipped = xpass_metrics.clip_probability(saved.unclipped)
            if not np.array_equal(clipped, saved.probability):
                raise StageError(f"{array_file}: 'probability' is not the clip of 'unclipped'")
            summary = {
                "forecaster": forecaster.name,
                "kind": forecaster.kind,
                "input": input,
                "split": split,
                "family": forecaster.family,
                "n_components": forecaster.K,
                "budget": forecaster.budget,
                "q_budget": forecaster.q_budget,
                "q": forecaster.q,
                "n_matches": int(ids["match_id"].nunique()),
                **xpass_metrics.summarize(saved.probability, y, job.controls.ece_bins),
                "ece_bins": job.controls.ece_bins,
                "n_clipped": int(n_clipped),
                "n_nonfinite": int(saved.record["n_nonfinite"]),
                "min_probability": float(saved.probability.min()),
                "max_probability": float(saved.probability.max()),
                "prior_completed": saved.record["prior_completed"],
                "fit_notes": saved.record["fit_notes"],
                "input_files": saved.record["input_files"],
                "input_sha256": saved.record["input_sha256"],
                "event_ids_sha256": saved.record["event_ids_sha256"],
                "prediction_file": job.shown(array_file),
                **job.provenance(),
            }
            if input in write_inputs:
                write_json(job.summary_file(forecaster.name, input, split), summary)
            probability[(forecaster.name, input)] = saved.probability
            summaries[(forecaster.name, input)] = summary
            states[label] = DONE
    return Scored(ids, probability, summaries, states)


def stage_metrics(job: Job, split: str, names: Sequence[str] | None = None) -> dict[str, str]:
    """Metrics of every forecaster, paired differences and tables of ``split``."""
    open_split(job, split)
    if split not in job.controls.seed_keys:
        raise StageError(f"the split {split} has no bootstrap seed key in the config")
    scored = load_scored(job, split, names, write=True)
    # Imported here: the stages before this one do not need the table code.
    from cylmix.decision.xpass_tables import write_tables

    files = write_tables(job, split, scored)
    return {**scored.states, **{str(file): "written" for file in files}}


# ----- label shuffle -------------------------------------------------------------------


def validation_permutation(job: Job, y: np.ndarray) -> np.ndarray:
    """One permutation of the validation labels (SPEC 7.3, "NC2", check (a)).

    Drawn with ``cylmix.seeds.stream(master_seed, <stream of the control>, key)``, key =
    CRC-32 of the name of the validation split.
    """
    controls = job.controls
    seed = stream(job.master_seed, controls.fits.nc2_stream, name_key(controls.validation_split))
    return np.random.default_rng(seed).permutation(y)


def stage_nc2(job: Job) -> dict[str, str]:
    """NC2 (SPEC sections 7.3 and 8): class fits on permuted training labels.

    The validation passes only. Writes the forecasts of every replicate like the stage
    ``predict``, ``nc2.json`` and the table ``nc2`` (CSV and LaTeX). Per model and input:

    - check (a), the gate: the AUC of the replicate 0 against one permutation of the
      validation labels is inside the range of the config;
    - check (b): the AUC and "log-loss minus the log-loss of the constant forecast pi_1"
      of every replicate against the true labels, their mean, standard deviation, range
      and t interval; the interval of the mean AUC must contain 0.5;
    - the first form of the gate (replicate 0, true labels, the same range), kept in
      the record with its result.

    A replicate whose class fits are not there is reported; what can be computed is
    computed, and check (b) is then ``not done``.
    """
    if job.final:
        raise StageError("the label shuffle uses the validation passes only")
    controls = job.controls
    split, base = controls.validation_split, controls.fits.nc2_group
    n_replicates = controls.fits.nc2_replicates
    forecasters = job.nc2_forecasters()
    states: dict[str, str] = {}
    found: list[dict[str, str]] = []
    for r in range(n_replicates):
        group = replicate_group(base, r)
        made = predict_group(
            job, split, group, forecasters, False, model_group=group, ids_group=base
        )
        prefix = f"{REPLICATE_PREFIX}{r}/" if r else ""
        states.update({prefix + label: state for label, state in made.items()})
        found.append(made)
    ids = read_ids(job, base)
    y = labels(ids)
    y_permuted = validation_permutation(job, y)
    prior = training_prior(job)
    prior_loss = xpass_metrics.log_loss(np.full(len(ids), prior), y)
    low, high = controls.nc2_auc_range
    level = controls.nc2_interval_level

    rows = []
    for forecaster in forecasters:
        for input in INPUT_KINDS:
            label = f"{forecaster.name} ({input})"
            scored, missing = [], []
            permuted_auc = None
            for r in range(n_replicates):
                group = replicate_group(base, r)
                if found[r].get(label) not in (DONE, SKIPPED):
                    missing.append(r)
                    continue
                saved = read_prediction(job, group, forecaster.name, input, ids)
                loss = xpass_metrics.log_loss(saved.probability, y)
                if r == 0:
                    permuted_auc = xpass_metrics.auc(saved.probability, y_permuted)
                scored.append(
                    {
                        "replicate": r,
                        "auc": xpass_metrics.auc(saved.probability, y),
                        "log_loss": loss,
                        "log_loss_minus_prior": loss - prior_loss,
                        "n_clipped": saved.record["n_clipped"],
                        "n_nonfinite": saved.record["n_nonfinite"],
                        "min_probability": saved.record["min_probability"],
                        "max_probability": saved.record["max_probability"],
                        "fit_notes": saved.record["fit_notes"],
                        "input_files": saved.record["input_files"],
                        "input_sha256": saved.record["input_sha256"],
                        "prediction_file": job.shown(
                            prediction_files(job, group, forecaster.name, input)[0]
                        ),
                    }
                )
            first = next((entry for entry in scored if entry["replicate"] == 0), None)
            auc_summary = xpass_metrics.t_summary(
                [entry["auc"] for entry in scored], level, AUC_OF_CHANCE
            )
            loss_summary = xpass_metrics.t_summary(
                [entry["log_loss_minus_prior"] for entry in scored], level, 0.0
            )
            a_passed = None if permuted_auc is None else bool(low <= permuted_auc <= high)
            b_passed = None if missing else auc_summary["contains_centre"]
            rows.append(
                {
                    "model": forecaster.name,
                    "input": input,
                    "permuted_validation": {
                        "replicate": 0,
                        "auc": permuted_auc,
                        "passed": a_passed,
                    },
                    "true_labels": {
                        "n_replicates": len(scored),
                        "missing_replicates": missing,
                        "auc": auc_summary,
                        "log_loss_minus_prior": loss_summary,
                        "passed": b_passed,
                        "replicates": scored,
                    },
                    "first_form": {
                        "replicate": 0,
                        "auc": None if first is None else first["auc"],
                        "log_loss": None if first is None else first["log_loss"],
                        "passed": None if first is None else bool(low <= first["auc"] <= high),
                    },
                }
            )
            states[f"check (a) of {label}"] = (
                NOT_DONE if a_passed is None else DONE if a_passed else FAILED
            )
            states[f"check (b) of {label}"] = (
                NOT_DONE if b_passed is None else DONE if b_passed else FAILED
            )

    def verdict(values: Sequence[bool | None]) -> bool | None:
        """``None`` while a part is not done, else whether every part passed."""
        return None if any(value is None for value in values) else all(values)

    seed = stream(job.master_seed, controls.fits.nc2_stream, name_key(split))
    check_a = verdict([row["permuted_validation"]["passed"] for row in rows])
    check_b = verdict([row["true_labels"]["passed"] for row in rows])
    first_form = verdict([row["first_form"]["passed"] for row in rows])
    record = {
        "control": "NC2, label shuffle (SPEC sections 7.3 and 8, amendment 8)",
        "rule": "class fits on permutations of the training labels (replicates r = 0, 1, "
        "...); the validation passes are scored (a) for r = 0 with one permutation of "
        "their labels and (b) for every r with their true labels",
        "split": split,
        "n": int(len(ids)),
        "n_completed": int(y.sum()),
        "prior_completed": prior,
        "log_loss_of_the_prior": prior_loss,
        "replicates": {
            "planned": n_replicates,
            "stream": controls.fits.nc2_stream,
            "rule": "r = 0: cylmix.seeds.stream(master_seed, stream); r >= 1: "
            "cylmix.seeds.stream(master_seed, stream, r); class fits of r >= 1 in the "
            f"sub-folder {REPLICATE_PREFIX}<r>",
        },
        "validation_permutation": {
            "stream": controls.fits.nc2_stream,
            "key": split,
            "seed_entropy": int(seed.entropy),
            "seed_spawn_key": [int(key) for key in seed.spawn_key],
            "rule": "numpy.random.default_rng(cylmix.seeds.stream(master_seed, stream, "
            "crc32(key))).permutation(completed), rows in the order of passes.parquet",
            "n_labels_changed": int((y != y_permuted).sum()),
        },
        "auc_range": [low, high],
        "interval_level": level,
        "models": rows,
        "check_a": {
            "rule": "gate of SPEC section 8: for r = 0 the AUC against the permuted "
            "validation labels is inside auc_range",
            "passed": check_a,
        },
        "check_b": {
            "rule": "true validation labels, all replicates: the t interval of the mean "
            "AUC, mean +- t_quantile * sd / sqrt(n) with sd of divisor n - 1, contains 0.5; "
            "the same summary of 'log-loss minus log-loss of the constant forecast pi_1' "
            "is reported without a check",
            "done": check_b is not None,
            "missing": {
                f"{row['model']} ({row['input']})": row["true_labels"]["missing_replicates"]
                for row in rows
                if row["true_labels"]["missing_replicates"]
            },
            "passed": check_b,
        },
        "first_form": {
            "rule": "form of amendment 7, replaced by amendment 8 and kept in the record: "
            "for r = 0 the AUC against the true validation labels is inside auc_range",
            "passed": first_form,
        },
        "gate_passed": check_a,
        "predictions": job.shown(job.predictions_dir(base)),
        **job.provenance(),
    }
    write_json(job.path("results") / "nc2.json", record)
    # Imported here: the stages before this one do not need the table code.
    from cylmix.decision.xpass_tables import write_nc2_table

    states.update({str(file): "written" for file in write_nc2_table(job, record)})
    return states


# ----- final ---------------------------------------------------------------------------


def _git_text(folder: Path, *arguments: str) -> subprocess.CompletedProcess:
    return subprocess.run(
        ["git", "-C", str(folder), *arguments], capture_output=True, text=True, check=False
    )


def check_running_code(job: Job, script: Path | None = None, code_repo: Path | None = None) -> None:
    """Refuse a final scoring whose ``repo`` is not the repository of the running code.

    The lock compares ``job.repo`` with its last commit. That says something about the
    code that runs only if this package and ``script`` are tracked files of that
    repository. ``job.root`` must be the same folder, so that the results and the
    access log of the scoring are in the repository of the code. With ``code_repo``
    (tests on a toy project only) that folder is taken as the repository of the code.
    """
    repo = job.repo.resolve()
    if code_repo is None:
        for file in (Path(__file__), *([] if script is None else [script])):
            file = Path(file).resolve()
            top = _git_text(file.parent, "rev-parse", "--show-toplevel")
            if top.returncode != 0 or Path(top.stdout.strip()).resolve() != repo:
                raise StageError(
                    f"refused: the final scoring checks the repository of the running code, "
                    f"and {file} is not in the repository {repo} (run it without --repo)"
                )
            if _git_text(repo, "ls-files", "--error-unmatch", "--", str(file)).returncode != 0:
                raise StageError(
                    f"refused: the running code file {file} is not a tracked file of {repo}"
                )
    elif Path(code_repo).resolve() != repo:
        raise StageError(f"refused: the repository {repo} is not the one of the code")
    if job.root.resolve() != repo:
        raise StageError(
            f"refused: the final scoring writes its results and the access log to the "
            f"repository of the code, and the root {job.root} is another folder (run it "
            "without --root)"
        )


def stage_final(
    job: Job, *, script: Path | None = None, code_repo: Path | None = None
) -> dict[str, str]:
    """The locked split, one time: forecasts, metrics, tables, reliability and players.

    Before the split is read: ``job.repo`` is the repository of the running code (this
    package and ``script``), the code is its last commit, no final scoring was done
    before, and every forecaster that is not in the list of allowed absences has its
    inputs (class fits, saved references). The references are the saved files of the
    stage ``references``; nothing is fitted or tuned here.

    ``code_repo`` is for tests that run this code on a toy project: the folder that is
    taken as the repository of the code. The command line does not set it.

    The record ``final.json`` has the commit and the time of the run. If the access log
    has rows of the forecasts of an earlier run (a final scoring that did not end, or
    whose record was removed), no logged forecast is computed again, the metrics and
    the tables are written again by the present code, and the record says
    ``resumed: true`` with the commits of both.
    """
    split = job.controls.final_split
    started = datetime.now(UTC).isoformat(timespec="seconds")
    if job.smoke:
        raise StageError("the final scoring is not a smoke run")
    check_running_code(job, script, code_repo)
    open_split(job, split)
    done_file = job.path("results") / split / FINAL_RECORD
    if done_file.exists():
        raise StageError(f"refused: the final scoring of {split} was done ({done_file})")
    absent = [
        f"{forecaster.name} ({input}): {'; '.join(reasons)}"
        for forecaster in job.forecasters()
        for input in INPUT_KINDS
        if (reasons := missing_inputs(job, forecaster, input))
        and forecaster.name not in job.allowed_missing
    ]
    if absent:
        raise StageError(
            "the final scoring needs every forecaster or its name in the allowed absences: "
            + " | ".join(absent)
        )
    commit = git_state(job.repo)["git_commit"]
    # Rows of the forecasts of this split that an earlier run left in the access log.
    folder = job.shown(job.predictions_dir(split))
    earlier = [row for row in logged_rows(job, split) if row["output"].startswith(folder)]
    earlier_commits = sorted({row["git_commit"] for row in earlier})
    if earlier:
        logger.warning(
            "the final scoring of %s goes on after an earlier run (%d rows of the access "
            "log, commits %s); if the code changed since, log it as a post-test fix",
            split,
            len(earlier),
            earlier_commits,
        )
    forecasts = stage_predict(job, split)
    states = {f"forecast of {label}": state for label, state in forecasts.items()}
    states.update(stage_metrics(job, split))
    bad = problems(states)
    if bad:
        raise StageError("the final scoring is not complete: " + " | ".join(bad))
    # Imported here: the stages before this one need neither figures nor the last table.
    from cylmix.decision.xpass_figures import reliability_stage
    from cylmix.decision.xpass_tables import write_face_validity

    scored = load_scored(job, split)
    files = [*reliability_stage(job, split, scored), *write_face_validity(job, split, scored)]
    states.update({str(file): "written" for file in files})
    write_json(
        done_file,
        {
            "split": split,
            "n": int(len(scored.ids)),
            "forecasters": sorted({name for name, _ in scored.probability}),
            "left_out": sorted(label for label, state in forecasts.items() if state == LEFT_OUT),
            "states": states,
            "started_utc": started,
            "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "resumed": bool(earlier),
            # The code that wrote the metrics, the tables and the figures: this run.
            "metrics_git_commit": commit,
            "earlier_run": {
                "rule": "rows of the access log for the forecasts of this split that were "
                "there before this run; these forecasts were not computed again",
                "n_log_rows": len(earlier),
                "first_utc_time": earlier[0]["utc_time"],
                "last_utc_time": earlier[-1]["utc_time"],
                "forecast_git_commits": earlier_commits,
                "same_commit_as_this_run": earlier_commits == [commit],
            }
            if earlier
            else None,
            **job.provenance(),
        },
    )
    return states


def problems(states: Mapping[str, str]) -> list[str]:
    """The tasks of a stage that did not end well, as text lines."""
    bad = (MISSING, FAILED, NOT_DONE)
    return [f"{name}: {state}" for name, state in states.items() if state in bad]


# ----- Phase 6D (SPEC 7.5): start-only input, sizes, seed spread, players --------------

# A seed replicate whose class fits are not there yet, on the validation split: it is
# reported and its budget is left out of the table of the seed spread.
SEED_PENDING = "seed fit not there yet (reported)"


def phase6d_record_file(job: Job, split: str) -> Path:
    """Done record of the final stage of Phase 6D (the one of Phase 6B is ``final.json``)."""
    return job.path("results") / split / str(job.controls.phase6d["final_record"])


def seed_readiness(job: Job) -> dict[int, dict[str, list[str]]]:
    """For each seed replicate and mixture with replicates: the reasons it cannot be used."""
    return {
        r: {m.name: seed_fit_problems(job, m, r)[0] for m in seed_forecasters(job)}
        for r in seed_replicates(job)
    }


def predict_seeds(
    job: Job, split: str, locked: bool, inputs: Sequence[str] = ALL_INPUTS
) -> tuple[dict[str, str], dict[int, list[str]]]:
    """Forecasts of the seed replicates with class fits; the names of those without.

    The forecasts belong to the pass list of ``split`` and go to the folder
    ``<split>/<group>/r<r>``. A replicate without its class fits is not computed.
    """
    states: dict[str, str] = {}
    absent: dict[int, list[str]] = {}
    for replicate, reasons in seed_readiness(job).items():
        ready = [m for m in seed_forecasters(job) if not reasons[m.name]]
        absent[replicate] = [name for name, why in reasons.items() if why]
        for name in absent[replicate]:
            logger.warning("seed replicate %d of %s: %s", replicate, name, "; ".join(reasons[name]))
            states[f"{name} (seed replicate {replicate})"] = SEED_PENDING
        if not ready:
            continue
        group = seed_group(split, replicate, job)
        done = predict_group(
            job, split, group, ready, locked, ids_group=split, inputs=inputs, replicate=replicate
        )
        states.update({f"{label} (seed replicate {replicate})": s for label, s in done.items()})
    return states, absent


def read_seed_forecasts(
    job: Job, split: str, ids: pd.DataFrame, inputs: Sequence[str] = ALL_INPUTS
) -> dict[tuple[str, str, int], np.ndarray]:
    """The saved forecasts of the seed replicates, key (name, input, r); absent ones left out."""
    out: dict[tuple[str, str, int], np.ndarray] = {}
    for replicate in seed_replicates(job):
        group = seed_group(split, replicate, job)
        for forecaster in seed_forecasters(job):
            for input in inputs:
                array_file, record_file = prediction_files(job, group, forecaster.name, input)
                if array_file.exists() and record_file.exists():
                    saved = read_prediction(job, group, forecaster.name, input, ids)
                    out[(forecaster.name, input, replicate)] = saved.probability
    return out


def log_forecast_reads(job: Job, split: str, ids: pd.DataFrame, output: Path, what: str) -> None:
    """One row of the access log for a read of saved forecasts of the locked split."""
    log_access(job, split, len(ids), output, [], what)


def _phase6d_outputs(
    job: Job, split: str, scored: Scored, seed_probability: Mapping[tuple[str, str, int], Any]
) -> list[Path]:
    # Imported here: the stages before this one need neither tables nor figures.
    from cylmix.decision import xpass_figures, xpass_tables

    files = xpass_tables.write_tables(job, split, scored, inputs=ALL_INPUTS, check_unchanged=True)
    files += xpass_tables.write_inputs_table(job)
    files += xpass_tables.write_posthoc_table(job, split, scored)
    files += xpass_tables.write_seed_spread(
        job, split, scored, seed_probability, required=job.final
    )
    files += xpass_tables.write_players(job, split, scored)
    files += xpass_figures.logloss_by_size_stage(job, split)
    files += xpass_figures.reliability_stage(job, split, scored)
    return files


def stage_6d_val(job: Job) -> dict[str, str]:
    """Phase 6D on the validation split (SPEC 7.5); nothing of the locked split is read.

    1. The references of the start-only input (fitted on the training passes, tuned on
       the validation passes); the saved references of the other inputs are skipped.
    2. Forecasts of every forecaster for the three inputs; saved ones are skipped, so
       the forecasts of Phase 6B are used as they are.
    3. Forecasts of the seed replicates whose class fits are there; a replicate that is
       not there is reported and its budget is left out of the seed table.
    4. The tables of Phase 6B again, with the size column and the start-only rows; the
       numbers of the earlier tables are checked to be the same (``unchanged``). The
       table of the inputs, the post hoc table CYL - GMM4, the seed spread, the player
       tables, the figure of log-loss against size and the reliability diagram.
    5. The table of the label shuffle again, with the size column.
    """
    if job.final:
        raise StageError("the stage 'val' does not read the locked split")
    split = job.controls.validation_split
    open_split(job, split)
    states = {f"reference {k}": v for k, v in stage_references(job, inputs=ALL_INPUTS).items()}
    forecasts = predict_group(job, split, split, job.forecasters(), False, inputs=ALL_INPUTS)
    states.update({f"forecast of {k}": v for k, v in forecasts.items()})
    seed_states, _ = predict_seeds(job, split, locked=False)
    states.update({f"forecast of {k}": v for k, v in seed_states.items()})
    if problems(states):
        return states
    ids = read_ids(job, split)
    scored = load_scored(job, split, write=[START], inputs=ALL_INPUTS)
    states.update(scored.states)
    files = _phase6d_outputs(job, split, scored, read_seed_forecasts(job, split, ids))
    from cylmix.decision.xpass_tables import write_nc2_table

    if (job.path("results") / "nc2.json").exists():
        files += write_nc2_table(job, read_json(job.path("results") / "nc2.json"))
    states.update({job.shown(file): "written" for file in files})
    return states


def stage_6d_final(
    job: Job, *, script: Path | None = None, code_repo: Path | None = None
) -> dict[str, str]:
    """Phase 6D on the locked split, one time (SPEC 7.5, "Test step").

    Before the split is read: ``job.repo`` is the repository of the running code, the
    code is its last commit (``open_split``), the final scoring of Phase 6B is done (its
    forecasts of the full and the start + direction inputs are used as they are), this
    stage was not run before, the saved references of the start-only input exist, and
    every seed replicate has its class fits (a missing one is an error here).

    Then: the start-only forecasts of every forecaster and the forecasts of the seed
    replicates (each one a row of the access log before it is computed); one row of the
    access log for the read of the saved forecasts of the split by the tables; the
    tables, figures and player tables of ``stage_6d_val`` (the reads of the pass table
    and of the event files by the player tables are rows of the access log); the
    LaTeX table of the players of Phase 6B with the words of SPEC 7.5; the captions and
    labels of the saved JSON records with the words of SPEC 7.5 (words only, checked
    before the split is read; old and new text in the record); and the record
    ``final_6d.json``. Nothing is fitted or tuned.
    """
    split = job.controls.final_split
    started = datetime.now(UTC).isoformat(timespec="seconds")
    if job.smoke:
        raise StageError("the final scoring is not a smoke run")
    if not job.final:
        raise StageError("the final scoring needs a job with final = True")
    check_running_code(job, script, code_repo)
    open_split(job, split)
    done_file = phase6d_record_file(job, split)
    if done_file.exists():
        raise StageError(
            f"refused: the final scoring of Phase 6D on {split} was done ({done_file})"
        )
    if not (job.path("results") / split / FINAL_RECORD).exists():
        raise StageError(f"the final scoring of Phase 6B on {split} must come first")
    absent = [
        f"{forecaster.name} ({START}): {'; '.join(reasons)}"
        for forecaster in job.forecasters()
        if (reasons := missing_inputs(job, forecaster, START))
        and forecaster.name not in job.allowed_missing
    ]
    absent += [
        f"{forecaster.name} ({input}): no saved forecast of Phase 6B"
        for forecaster in job.forecasters()
        for input in INPUT_KINDS
        if forecaster.name not in job.allowed_missing
        and not prediction_files(job, split, forecaster.name, input)[0].exists()
    ]
    absent += [
        f"{name} (seed replicate {r}): {'; '.join(why)}"
        for r, reasons in seed_readiness(job).items()
        for name, why in reasons.items()
        if why
    ]
    if absent:
        raise StageError("the final scoring of Phase 6D needs every input: " + " | ".join(absent))
    from cylmix.decision.xpass_tables import (
        reworded_records,
        rewrite_face_validity_latex,
        rewrite_records,
    )

    # The saved records with old reader words are checked before the split is read, so
    # that a record whose words cannot change alone stops the stage here.
    record_folders = [job.path(key) for key in ("results", "tables", "figures")]
    reworded_records(record_folders)
    commit = git_state(job.repo)["git_commit"]
    forecasts = predict_group(job, split, split, job.forecasters(), True, inputs=(START,))
    states = {f"forecast of {label}": state for label, state in forecasts.items()}
    seed_states, _ = predict_seeds(job, split, locked=True)
    states.update({f"forecast of {label}": state for label, state in seed_states.items()})
    bad = problems(states)
    if bad:
        raise StageError("the final scoring is not complete: " + " | ".join(bad))
    ids = read_ids(job, split)
    log_forecast_reads(
        job,
        split,
        ids,
        job.path("tables") / split,
        "saved forecasts of the split, read by the tables and figures of Phase 6D",
    )
    scored = load_scored(job, split, write=[START], inputs=ALL_INPUTS)
    states.update(scored.states)
    bad = problems(scored.states)
    if bad:
        raise StageError("the final scoring is not complete: " + " | ".join(bad))
    files = _phase6d_outputs(job, split, scored, read_seed_forecasts(job, split, ids))
    files += rewrite_face_validity_latex(job, split)
    plans = reworded_records(record_folders)
    reworded = rewrite_records(job, plans)
    files += [plan.file for plan in plans]
    states.update({job.shown(file): "written" for file in files})
    write_json(
        done_file,
        {
            "split": split,
            "n": int(len(ids)),
            "states": states,
            "started_utc": started,
            "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_commit": commit,
            "reworded": reworded,
            "reworded_rule": "SPEC 7.5 words in the captions and labels of the saved "
            "records; every other field byte for byte as before",
            "rule": "SPEC 7.5: one final test step of Phase 6D, after a commit, with the "
            "lock and the access log of the earlier phases",
            **job.provenance(),
        },
    )
    return states
