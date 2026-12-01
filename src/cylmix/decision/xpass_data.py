"""Class data of the pass-completion model (SPEC section 7.3, "Rules of xPass").

The classifier needs two density fits per family: one on the completed training passes
(class 1) and one on the failed training passes (class 0). This module builds the two
class tables, the prior ``pi_1 = n_1 / (n_1 + n_0)``, and the label shuffle NC2 of SPEC
section 8: a permutation of the column ``completed`` of the training passes, then the
same class split. The control has several permutations, the replicates r = 0, 1, ...
(SPEC 7.3, "NC2"): r = 0 is drawn from the stream of the control without a further key
and its files are in the folder of the control; r >= 1 has the key r and the sub-folder
``r<r>``.

Only the training split is read, through ``cylmix.data.load_passes``. A class table that
holds a row of another split is refused before anything is written.

The class tables are written as parquet files with the model columns and a ``split``
column, the format that ``cylmix.fitting.fit_to_files`` reads. A JSON manifest records
the row counts, the prior, the hashes of the files and of the event ids, and the seed. The
manifest has no per-pass data. The entry of the replicate 0 is ``nc2.classes``; the
replicates r >= 1 are in ``nc2.replicates`` under their number.
"""

import hashlib
import json
import zlib
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cylmix.data import load_passes
from cylmix.data.split import TRAIN
from cylmix.provenance import file_sha256, git_state, shown
from cylmix.seeds import stream

LABEL_COLUMN = "completed"
SPLIT_COLUMN = "split"
ID_COLUMN = "event_id"
# Class names with their value of the label column (SPEC 7.3: completed is class 1).
CLASS_LABELS: dict[str, int] = {"completed": 1, "failed": 0}
# Columns of a class file: ids, the model columns of the fits, the label and the split.
CLASS_COLUMNS: tuple[str, ...] = (
    ID_COLUMN,
    "match_id",
    "s_x",
    "s_y",
    "ell",
    "theta",
    LABEL_COLUMN,
    SPLIT_COLUMN,
)
FILE_PATTERN = "train_{name}.parquet"
# Sub-folder of the replicate r >= 1 of the label shuffle: r1, r2, ...
REPLICATE_PREFIX = "r"
REPLICATE_SEED_RULE = (
    "numpy.random.default_rng(cylmix.seeds.stream(master_seed, stream, r))"
    ".permutation(completed) for the replicate r >= 1, rows in the order of the pass table; "
    "the replicate 0 is the permutation of the entry 'classes'"
)


@dataclass(frozen=True)
class Prior:
    """Class counts of the training passes and the prior of SPEC 7.3.

    ``pi_completed = n_completed / (n_completed + n_failed)`` and
    ``pi_failed = 1 - pi_completed``.
    """

    n_completed: int
    n_failed: int

    @property
    def n_passes(self) -> int:
        return self.n_completed + self.n_failed

    @property
    def pi_completed(self) -> float:
        return self.n_completed / self.n_passes

    @property
    def pi_failed(self) -> float:
        return 1.0 - self.pi_completed

    def to_dict(self) -> dict[str, Any]:
        return {
            "n_completed": self.n_completed,
            "n_failed": self.n_failed,
            "n_passes": self.n_passes,
            "pi_completed": self.pi_completed,
            "pi_failed": self.pi_failed,
        }


def load_training_passes(path: str | Path) -> pd.DataFrame:
    """The training passes of ``path`` with the columns of a class file, in file order.

    There is no argument for the split: the class fits and the prior use the training
    passes only (SPEC 7.3), and the locked splits are never opened here.
    """
    passes = load_passes(path, splits=TRAIN, columns=CLASS_COLUMNS)
    check_training_rows(passes)
    return passes.reset_index(drop=True)


def check_training_rows(passes: pd.DataFrame) -> None:
    """Raise ``ValueError`` if ``passes`` has no ``split`` column or a row of another split."""
    if SPLIT_COLUMN not in passes.columns:
        raise ValueError(f"the passes need the column {SPLIT_COLUMN!r}")
    other = sorted(set(passes[SPLIT_COLUMN].unique()) - {TRAIN})
    if other:
        raise ValueError(f"class data use the split {TRAIN!r} only, found rows of {other}")


def labels(passes: pd.DataFrame) -> np.ndarray:
    """The column ``completed`` as integers 0 and 1; any other value raises ``ValueError``."""
    column = passes[LABEL_COLUMN]
    if column.isna().any():
        raise ValueError(f"the column {LABEL_COLUMN!r} has missing values")
    values = column.to_numpy()
    if not np.isin(values, (0, 1)).all():
        raise ValueError(f"the column {LABEL_COLUMN!r} must hold 0 and 1 only")
    return values.astype(np.int8)


def completion_prior(passes: pd.DataFrame) -> Prior:
    """Counts of the two classes of ``passes`` and the prior ``pi_1`` (SPEC 7.3, "Prior")."""
    check_training_rows(passes)
    y = labels(passes)
    n_completed = int(y.sum())
    prior = Prior(n_completed=n_completed, n_failed=int(y.size) - n_completed)
    if prior.n_completed == 0 or prior.n_failed == 0:
        raise ValueError("both classes need at least one pass")
    return prior


def class_tables(passes: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Split ``passes`` by the column ``completed`` (SPEC 7.3, "Classes").

    Returns ``{"completed": rows with 1, "failed": rows with 0}``. Each row goes to
    exactly one table and the row order of ``passes`` is kept inside each table, because
    the subsample of the start rule is drawn by row number.
    """
    check_training_rows(passes)
    y = labels(passes)
    return {
        name: passes.loc[y == label].reset_index(drop=True) for name, label in CLASS_LABELS.items()
    }


def replicate_keys(replicate: int) -> tuple[int, ...]:
    """Extra stream keys of the replicate ``r`` of the label shuffle: none for 0, else ``(r,)``.

    SPEC 7.3, "NC2": "r = 0 has no further key, r = 1..10 have the key r". So the
    replicate 0 is the permutation that the control had when it was a single one.
    """
    replicate = int(replicate)
    if replicate < 0:
        raise ValueError("a replicate is 0 or a positive integer")
    return (replicate,) if replicate else ()


def replicate_group(group: str, replicate: int) -> str:
    """Folder of a replicate inside the folder of the control: ``nc2``, ``nc2/r1``, ..."""
    return f"{group}/{REPLICATE_PREFIX}{replicate}" if replicate_keys(replicate) else group


def group_replicate(group: str) -> int:
    """The replicate of a group name: 0 for ``nc2``, 3 for ``nc2/r3``."""
    _, _, tail = group.partition("/")
    if not tail:
        return 0
    number = tail.removeprefix(REPLICATE_PREFIX)
    if not tail.startswith(REPLICATE_PREFIX) or not number.isdecimal() or int(number) < 1:
        raise ValueError(f"{group!r} is not the group of a replicate")
    return int(number)


def permuted_labels(
    completed: np.ndarray, master_seed: int, stream_name: str, replicate: int = 0
) -> np.ndarray:
    """One random permutation of the labels (SPEC 7.3, "NC2").

    The generator is seeded with ``cylmix.seeds.stream(master_seed, stream_name)`` for the
    replicate 0 and with ``cylmix.seeds.stream(master_seed, stream_name, r)`` for the
    replicate r >= 1. A permutation moves the labels between passes and keeps the count
    of each class.
    """
    rng = np.random.default_rng(stream(master_seed, stream_name, *replicate_keys(replicate)))
    return rng.permutation(np.asarray(completed))


def shuffled_passes(
    passes: pd.DataFrame, master_seed: int, stream_name: str, replicate: int = 0
) -> pd.DataFrame:
    """``passes`` with the column ``completed`` replaced by its permutation (NC2).

    All other columns stay with their pass, so a permuted class is a random draw of the
    training passes with the size of the real class.
    """
    out = passes.copy()
    out[LABEL_COLUMN] = permuted_labels(labels(passes), master_seed, stream_name, replicate)
    return out


def name_key(name: str) -> int:
    """Integer key of a name: CRC-32 of its text, the rule of ``cylmix.seeds.stream``."""
    return zlib.crc32(name.encode("utf-8"))


def fit_stream_keys(stream_name: str, class_name: str, replicate: int = 0) -> tuple[int, ...]:
    """Stream keys of a class fit: ``(key of the stream name, key of the class name)``.

    SPEC 7.3: "The seeds use the stream keys ``xpass`` and the class name". The fit takes
    integer keys, so each name is turned into an integer with ``name_key``. A replicate
    r >= 1 of the label shuffle adds the key r: the permuted classes of all replicates
    have the same sizes, so without it they would share the subsample rows and the
    starts.
    """
    return (name_key(stream_name), name_key(class_name), *replicate_keys(replicate))


def event_ids_sha256(event_ids: Iterable[Any]) -> str:
    """SHA-256 of the event ids in row order, one id per line."""
    digest = hashlib.sha256()
    for event_id in event_ids:
        digest.update(f"{event_id}\n".encode())
    return digest.hexdigest()


def class_file(folder: str | Path, name: str) -> Path:
    """Path of the class file of the class ``name`` in ``folder``."""
    if name not in CLASS_LABELS:
        raise ValueError(f"unknown class {name!r}, expected one of {list(CLASS_LABELS)}")
    return Path(folder) / FILE_PATTERN.format(name=name)


def write_class_files(
    tables: Mapping[str, pd.DataFrame],
    folder: str | Path,
    *,
    stream_name: str,
    repo: str | Path,
    true_labels: Mapping[str, np.ndarray] | None = None,
    replicate: int = 0,
) -> dict[str, Any]:
    """Write one parquet file per class and return their manifest entries.

    Each entry holds the file, its hash, the row count, the label, the hash of the event
    ids and the stream keys of the fits on this file. With ``true_labels`` (the recorded
    labels of the rows of each table, for the label shuffle) it also holds the number of
    rows whose recorded label is 1. ``replicate`` is the replicate of the label shuffle
    that the tables belong to.
    """
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    entries: dict[str, Any] = {}
    for name, label in CLASS_LABELS.items():
        table = tables[name]
        check_training_rows(table)
        if not (labels(table) == label).all():
            raise ValueError(f"the table of the class {name!r} holds rows of the other class")
        path = class_file(folder, name)
        table.loc[:, list(CLASS_COLUMNS)].to_parquet(path, index=False)
        entry: dict[str, Any] = {
            "file": shown(path, repo),
            "sha256": file_sha256(path),
            "label": label,
            "n_passes": int(len(table)),
            "event_ids_sha256": event_ids_sha256(table[ID_COLUMN]),
            "stream_keys": list(fit_stream_keys(stream_name, name, replicate)),
        }
        if true_labels is not None:
            entry["n_recorded_completed"] = int(np.asarray(true_labels[name]).sum())
        entries[name] = entry
    return entries


@dataclass(frozen=True)
class ClassDataPaths:
    """Files of the class data: the pass table, the output folders and the manifest."""

    passes: Path
    class_data: Path
    manifest: Path
    nc2_group: str

    def folder(self, group: str = "") -> Path:
        """Folder of the class files of a group.

        ``""``: the real classes. The name of the control: the replicate 0 of the label
        shuffle. ``<control>/r<r>``: the replicate r >= 1.
        """
        return self.class_data / group if group else self.class_data


def _shuffled_classes(
    passes: pd.DataFrame,
    paths: ClassDataPaths,
    replicate: int,
    *,
    master_seed: int,
    nc2_stream: str,
    repo: str | Path,
) -> tuple[int, dict[str, Any]]:
    """Write the two class files of one replicate of the label shuffle.

    Returns the number of passes whose label changed and the manifest entries.
    """
    shuffled = shuffled_passes(passes, master_seed, nc2_stream, replicate)
    recorded = labels(passes)
    permuted = labels(shuffled)
    entries = write_class_files(
        class_tables(shuffled),
        paths.folder(replicate_group(paths.nc2_group, replicate)),
        stream_name=nc2_stream,
        repo=repo,
        true_labels={name: recorded[permuted == label] for name, label in CLASS_LABELS.items()},
        replicate=replicate,
    )
    return int((recorded != permuted).sum()), entries


def _replicate_entry(
    passes: pd.DataFrame, paths: ClassDataPaths, replicate: int, **seeds: Any
) -> dict[str, Any]:
    """Manifest entry of the replicate r >= 1: its key, its classes and the code state."""
    n_changed, entries = _shuffled_classes(passes, paths, replicate, **seeds)
    return {
        "replicate": int(replicate),
        "stream_keys_of_the_permutation": list(replicate_keys(replicate)),
        "n_labels_changed": n_changed,
        "classes": entries,
        **git_state(seeds["repo"]),
    }


def _write_manifest(paths: ClassDataPaths, manifest: Mapping[str, Any]) -> None:
    paths.manifest.parent.mkdir(parents=True, exist_ok=True)
    paths.manifest.write_text(json.dumps(manifest, indent=1, allow_nan=False) + "\n")


def build_class_data(
    paths: ClassDataPaths,
    *,
    master_seed: int,
    fit_stream: str,
    nc2_stream: str,
    repo: str | Path,
    replicates: int = 1,
) -> dict[str, Any]:
    """Write all class files and the manifest; return the manifest.

    Real classes: the training passes split by ``completed``. Label shuffle: the same
    passes with a permutation of ``completed`` (stream ``nc2_stream``), split in the
    same way, for each of the ``replicates`` permutations r = 0, 1, ... The prior is the
    one of the recorded labels (SPEC 7.3, "Prior", "NC2").
    """
    if replicates < 1:
        raise ValueError("the label shuffle has at least one replicate")
    passes = load_training_passes(paths.passes)
    prior = completion_prior(passes)
    real = class_tables(passes)
    classes = write_class_files(real, paths.class_data, stream_name=fit_stream, repo=repo)

    seeds = {"master_seed": master_seed, "nc2_stream": nc2_stream, "repo": repo}
    n_changed, nc2_classes = _shuffled_classes(passes, paths, 0, **seeds)
    manifest = {
        "passes": {
            "file": shown(paths.passes, repo),
            "sha256": file_sha256(paths.passes),
            "split": TRAIN,
            "n_passes": int(len(passes)),
            "event_ids_sha256": event_ids_sha256(passes[ID_COLUMN]),
        },
        "columns": list(CLASS_COLUMNS),
        "master_seed": int(master_seed),
        "prior": prior.to_dict(),
        "fit_stream": fit_stream,
        "classes": classes,
        "nc2": {
            "stream": nc2_stream,
            "seed_rule": "numpy.random.default_rng(cylmix.seeds.stream(master_seed, stream))"
            ".permutation(completed), rows in the order of the pass table",
            "n_labels_changed": n_changed,
            "classes": nc2_classes,
        },
        **git_state(repo),
    }
    if replicates > 1:
        manifest["nc2"]["replicate_seed_rule"] = REPLICATE_SEED_RULE
        manifest["nc2"]["replicates"] = {
            str(r): _replicate_entry(passes, paths, r, **seeds) for r in range(1, replicates)
        }
    _write_manifest(paths, manifest)
    return manifest


def add_replicates(
    paths: ClassDataPaths,
    *,
    master_seed: int,
    fit_stream: str,
    nc2_stream: str,
    repo: str | Path,
    replicates: int,
) -> list[int]:
    """Write the class files of the replicates r >= 1 that are not there; return their r.

    The class files of the real classes and of the replicate 0 must be current: they
    and their manifest entries are not touched, because the fit reports name the class
    files by their hash. A replicate whose two files have the hashes of the manifest is
    kept; every other one is written, and its entry is added to the manifest.
    """
    seeds = {"master_seed": master_seed, "fit_stream": fit_stream, "nc2_stream": nc2_stream}
    base = class_data_problems(paths, repo=repo, groups=["", paths.nc2_group], **seeds)
    if base:
        raise ValueError("the class data are not current: " + "; ".join(base))
    manifest = read_manifest(paths.manifest)
    assert manifest is not None
    todo = [
        r
        for r in range(1, replicates)
        if _group_problems(manifest, paths, replicate_group(paths.nc2_group, r), repo)
    ]
    if not todo:
        return []
    passes = load_training_passes(paths.passes)
    if event_ids_sha256(passes[ID_COLUMN]) != manifest["passes"]["event_ids_sha256"]:
        raise ValueError("the training passes are not those of the manifest")
    entries = dict(manifest["nc2"].get("replicates", {}))
    for r in todo:
        entries[str(r)] = _replicate_entry(
            passes, paths, r, master_seed=master_seed, nc2_stream=nc2_stream, repo=repo
        )
    manifest["nc2"]["replicate_seed_rule"] = REPLICATE_SEED_RULE
    manifest["nc2"]["replicates"] = dict(sorted(entries.items(), key=lambda item: int(item[0])))
    _write_manifest(paths, manifest)
    return todo


def read_manifest(path: str | Path) -> dict[str, Any] | None:
    """The manifest, or ``None`` if the file is absent or not a JSON mapping."""
    try:
        content = json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None
    return content if isinstance(content, dict) else None


def manifest_entries(manifest: Mapping[str, Any], group: str = "") -> dict[str, Any]:
    """Class entries of a group of the manifest.

    ``""``: the real classes. The name of the control: the replicate 0 of the label
    shuffle. ``<control>/r<r>``: the replicate r >= 1; ``KeyError`` if it is not there.
    """
    if not group:
        return dict(manifest["classes"])
    replicate = group_replicate(group)
    if not replicate:
        return dict(manifest["nc2"]["classes"])
    return dict(manifest["nc2"]["replicates"][str(replicate)]["classes"])


def data_groups(nc2_group: str, replicates: int = 1) -> list[str]:
    """All groups of class files: the real classes, then the replicates of the control."""
    return ["", *(replicate_group(nc2_group, r) for r in range(replicates))]


def _group_problems(
    manifest: Mapping[str, Any], paths: ClassDataPaths, group: str, repo: str | Path
) -> list[str]:
    """Reasons why the class files of one group are not those of the manifest."""
    try:
        entries = manifest_entries(manifest, group)
    except KeyError:
        return [f"the manifest has no class files of the group {group!r}"]
    problems = []
    for name, entry in entries.items():
        path = class_file(paths.folder(group), name)
        if not path.exists():
            problems.append(f"no class file {shown(path, repo)}")
        elif entry["sha256"] != file_sha256(path):
            problems.append(f"{shown(path, repo)} is not the file of the manifest")
    return problems


def class_data_problems(
    paths: ClassDataPaths,
    *,
    master_seed: int,
    fit_stream: str,
    nc2_stream: str,
    repo: str | Path,
    groups: Sequence[str] | None = None,
    replicates: int = 1,
) -> list[str]:
    """Reasons why the class files on disk are not those of the manifest and the inputs.

    An empty list means: the manifest exists, it was made from the present pass table
    with the present seed and streams, and every class file has the hash that the
    manifest records. ``groups`` limits the check of the files (default: the real
    classes and the ``replicates`` permutations of the label shuffle).
    """
    manifest = read_manifest(paths.manifest)
    if manifest is None:
        return [f"no manifest at {shown(paths.manifest, repo)}"]
    problems = []
    try:
        if manifest["passes"]["sha256"] != file_sha256(paths.passes):
            problems.append("the pass table is not the one of the manifest")
        if manifest["master_seed"] != int(master_seed):
            problems.append("the master seed is not the one of the manifest")
        if manifest["fit_stream"] != fit_stream or manifest["nc2"]["stream"] != nc2_stream:
            problems.append("the seed streams are not those of the manifest")
        for group in data_groups(paths.nc2_group, replicates) if groups is None else groups:
            problems += _group_problems(manifest, paths, group, repo)
    except (KeyError, TypeError) as error:
        problems.append(f"the manifest cannot be read: {error!r}")
    return problems
