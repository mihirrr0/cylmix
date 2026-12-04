"""Player retrieval: the stages of ``scripts/06c_retrieval.py`` (SPEC 7.4 (b), amendments 10, 11).

``vectors``   the style vectors of every model, and the zone heat map, for every player
              with at least one pass of a split; saved with the pass counts of the
              players, so the tables can be built again without the passes
``retrieve``  gallery = training vectors of the eligible players, queries = their
              vectors of a later split; ranks, top-k, MRR, intervals and the tables
``final``     the locked split, one time: its vectors and the tables of train against
              test

No model is fitted here. The numbers are those of ``cylmix.decision.retrieval`` and the
tables those of ``cylmix.decision.retrieval_tables``.

Pools: all eligible players of the four leagues (primary), and one pool per league
(supplement). The league of a player is the competition of most of his training passes
(the smaller competition id on a tie).

Lock of the test split (SPEC section 2): the rules of ``cylmix.decision.destination``.
A locked split is opened only by ``final``, on a git tree whose code is exactly the last
commit. The read of the pass table gets its row in the access log right after the read
returns, because the row holds the number of rows read; the vectors of each model get
their row before they are computed. No logged vector file is made a second time: a
``final`` run that stopped can go on only from complete files (the array with its
record), and it fails with the name of the file when a logged file is incomplete or gone.
"""

import logging
import os
import time
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cylmix.config import competitions, load_config
from cylmix.decision import retrieval_tables as tables
from cylmix.decision.destination import (
    DONE,
    FAILED,
    MISSING,
    REFUSED,
    SKIPPED,
    StageError,
    append_access,
    code_state,
    logged_outputs,
    open_split,
    read_json,
    read_split,
    write_json,
)
from cylmix.decision.retrieval import (
    MRR,
    chance_mrr,
    draw_player_counts,
    eligible_players,
    heatmap_vectors,
    metric_names,
    player_index,
    player_scores,
    positions,
    random_vectors,
    retrieval_ranks,
    style_vectors,
)
from cylmix.main_tables import MainControls
from cylmix.models import model_from_json
from cylmix.provenance import file_sha256, git_state, shown
from cylmix.seeds import stream

logger = logging.getLogger(__name__)

MODEL, HEATMAP, RANDOM = "model", "heatmap", "random"
HEATMAP_NAME, RANDOM_NAME = "heatmap", "random"
LABELS: dict[str, str] = {HEATMAP_NAME: "zone heat map", RANDOM_NAME: "random vectors"}
EQUAL_K_BLOCK = "equal K"
REFERENCE_BLOCK = "reference"
ALL_PLAYERS = "all"
WITHIN_BUDGET = "family minus the reference family of the same budget"
EXTRA_PAIR = "pair of two families at the same budget"
VS_HEATMAP = "model minus the zone heat map"
EQUAL_K = "comparison family minus the reference family at equal K"
PASS_COLUMNS: list[str] = ["player_id", "competition_id", "s_x", "s_y", "ell", "theta"]
COMPETITION_PREFIX = "n_passes_competition_"
WRITTEN = "written"
FINAL_RECORD = "final.json"


@dataclass(frozen=True)
class RetrievalControls:
    """Content of ``configs/retrieval.yaml``."""

    paths: dict[str, str]
    gallery_split: str
    validation_split: str
    final_split: str
    min_gallery_passes: int
    min_query_passes: int
    top_k: tuple[int, ...]
    chunk_rows: int
    distance_chunk_rows: int
    row_sum_tolerance: float
    reference_family: str
    extra_pairs: tuple[tuple[str, str], ...]
    paired_metrics: tuple[str, ...]
    bootstrap_stream: str
    seed_keys: dict[str, int]
    random_stream: str
    random_dimension: int
    random_replicates: int
    random_check_tolerance: float
    replicate_folder: str
    replicate_group: str
    replicate_models: tuple[str, ...]
    percent_decimals: int
    mrr_decimals: int
    random_percent_decimals: int
    random_mrr_decimals: int
    report: dict[str, Any]

    def __post_init__(self) -> None:
        if self.min_gallery_passes < 1 or self.min_query_passes < 1:
            raise ValueError("the pass counts of the eligibility must be at least 1")
        if not self.top_k or min(self.top_k) < 1 or len(set(self.top_k)) != len(self.top_k):
            raise ValueError("top_k must hold different positive integers")
        if self.chunk_rows < 1 or self.distance_chunk_rows < 1:
            raise ValueError("the chunk sizes must be at least 1")
        if self.random_replicates < 2:
            raise ValueError("the row of the random vectors needs at least 2 draws")
        if len(set(self.seed_keys.values())) != len(self.seed_keys):
            raise ValueError("two splits have the same bootstrap seed key")
        unknown = sorted(set(self.paired_metrics) - set(metric_names(self.top_k)))
        if unknown:
            raise ValueError(f"the paired metrics {unknown} are not metrics of the tables")
        if self.gallery_split in (self.validation_split, self.final_split):
            raise ValueError("the gallery split cannot be a query split")

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any]) -> "RetrievalControls":
        eligibility, random, seeds = (
            config["eligibility"],
            config["random"],
            config["seed_sensitivity"],
        )
        return cls(
            paths={str(key): str(value) for key, value in config["paths"].items()},
            gallery_split=str(config["gallery_split"]),
            validation_split=str(config["validation_split"]),
            final_split=str(config["final_split"]),
            min_gallery_passes=int(eligibility["min_gallery_passes"]),
            min_query_passes=int(eligibility["min_query_passes"]),
            top_k=tuple(int(k) for k in config["top_k"]),
            chunk_rows=int(config["chunk_rows"]),
            distance_chunk_rows=int(config["distance_chunk_rows"]),
            row_sum_tolerance=float(config["row_sum_tolerance"]),
            reference_family=str(config["reference_family"]),
            extra_pairs=tuple(
                (str(pair["model"]), str(pair["reference"])) for pair in config["extra_pairs"]
            ),
            paired_metrics=tuple(str(metric) for metric in config["paired_metrics"]),
            bootstrap_stream=str(config["bootstrap"]["stream"]),
            seed_keys={
                str(split): int(key) for split, key in config["bootstrap"]["seed_keys"].items()
            },
            random_stream=str(random["stream"]),
            random_dimension=int(random["dimension"]),
            random_replicates=int(random["replicates"]),
            random_check_tolerance=float(random["check_tolerance"]),
            replicate_folder=str(seeds["folder"]),
            replicate_group=str(seeds["group"]),
            replicate_models=tuple(str(name) for name in seeds["models"]),
            percent_decimals=int(config["latex"]["percent_decimals"]),
            mrr_decimals=int(config["latex"]["mrr_decimals"]),
            random_percent_decimals=int(config["latex"]["random_percent_decimals"]),
            random_mrr_decimals=int(config["latex"]["random_mrr_decimals"]),
            report=dict(config["report"]),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "RetrievalControls":
        return cls.from_mapping(load_config(path))


@dataclass(frozen=True)
class Row:
    """One row of the retrieval table. ``q`` is the number of free parameters of a model."""

    name: str
    kind: str
    block: str
    family: str | None = None
    K: int | None = None
    q: int | None = None


@dataclass(frozen=True)
class Source:
    """One set of saved vectors: a model (main fit or second fit) or the heat map."""

    name: str
    kind: str
    group: str = ""
    model_file: Path | None = None


@dataclass(frozen=True)
class Pool:
    """A set of eligible players: their positions in the eligible list and the seed keys."""

    name: str
    index: np.ndarray
    seed_keys: tuple[int, ...]


@dataclass(frozen=True)
class Job:
    """One call of a stage: the controls, the folders and the state of the lock.

    ``root`` holds ``data/``, ``results/`` and the config files that the controls name.
    ``repo`` is the git repository of the code. ``final`` opens the locked split.
    """

    controls: RetrievalControls
    root: Path
    repo: Path
    config_file: Path
    final: bool = False
    jobs: int = 4

    def path(self, key: str) -> Path:
        return self.root / self.controls.paths[key]

    def shown(self, path: Path) -> str:
        return shown(path, self.repo)

    @property
    def master_seed(self) -> int:
        return int(load_config(self.path("experiment"))["master_seed"])

    @property
    def bootstrap(self) -> dict[str, Any]:
        return load_config(self.path("experiment"))["bootstrap"]

    @property
    def main(self) -> MainControls:
        """Budgets, families and models of the main experiment."""
        return MainControls.from_mappings(
            load_config(self.path("main")), load_config(self.path("budgets"))
        )

    @property
    def leagues(self) -> dict[int, str]:
        """Competition id -> name of the core competitions."""
        listed = competitions(load_config(self.path("experiment")))
        return {int(c["competition_id"]): str(c["name"]) for c in listed if c["group"] == "core"}

    def rows(self) -> list[Row]:
        """The rows of the table: budgets by growing size, equal-K models, references."""
        main = self.main
        in_budget = {spec.name for budget in main.budgets for spec in budget.models.values()}
        rows = []
        for budget in sorted(main.budgets, key=lambda budget: budget.q):
            for family in main.families:
                spec = budget.models[family]
                rows.append(Row(spec.name, MODEL, budget.name, family, spec.K, spec.q))
        rows += [
            Row(spec.name, MODEL, EQUAL_K_BLOCK, spec.family, spec.K, spec.q)
            for spec in main.models
            if spec.name not in in_budget
        ]
        return [
            *rows,
            Row(HEATMAP_NAME, HEATMAP, REFERENCE_BLOCK),
            Row(RANDOM_NAME, RANDOM, REFERENCE_BLOCK),
        ]

    def sources(self, replicates: bool = True) -> list[Source]:
        """The vector files of a split: the models, the heat map and the second fits."""
        models = [
            Source(row.name, MODEL, "", self.path("models") / f"{row.name}.json")
            for row in self.rows()
            if row.kind == MODEL
        ]
        out = [*models, Source(HEATMAP_NAME, HEATMAP)]
        if replicates:
            folder, group = (
                self.root / self.controls.replicate_folder,
                self.controls.replicate_group,
            )
            out += [
                Source(name, MODEL, group, folder / f"{name}.json")
                for name in self.controls.replicate_models
            ]
        return out

    def vector_file(self, name: str, split: str, group: str = "") -> Path:
        return self.path("vectors") / group / f"{name}__{split}.npz"

    def players_file(self, split: str) -> Path:
        return self.path("vectors") / f"players__{split}.csv"

    def results_dir(self, split: str) -> Path:
        return self.path("results") / split

    def tables_dir(self, split: str) -> Path:
        return self.path("tables") / split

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
            **code_state(self),
        }


def label(source: Source) -> str:
    return f"{source.group}/{source.name}" if source.group else source.name


def record_file(array_file: Path) -> Path:
    return array_file.with_suffix(".json")


def partial_file(array_file: Path) -> Path:
    """Name of a vector file while it is written; the final name is for a complete file."""
    return array_file.with_name(array_file.stem + ".partial.npz")


# ----- vectors -------------------------------------------------------------------------


def players_table(player_ids: np.ndarray, competition_ids: np.ndarray) -> pd.DataFrame:
    """One row per player: all his passes and his passes in each competition, by id."""
    counts = pd.crosstab(
        pd.Series(player_ids, name="player_id"), pd.Series(competition_ids, name="competition")
    )
    counts = counts.sort_index().sort_index(axis=1)
    counts.columns = [f"{COMPETITION_PREFIX}{int(c)}" for c in counts.columns]
    counts.insert(0, "n_passes", counts.sum(axis=1))
    return counts.reset_index().astype("int64")


def read_players(job: Job, split: str) -> pd.DataFrame:
    """The saved pass counts of the players of ``split`` (stage ``vectors``)."""
    file = job.players_file(split)
    if not file.exists():
        raise StageError(f"no player list {file}: run the stage 'vectors' for {split} first")
    return pd.read_csv(file).astype("int64")


def _expected(job: Job, source: Source, split: str, passes_sha256: str) -> dict[str, Any]:
    model = source.model_file
    return {
        "name": source.name,
        "group": source.group,
        "split": split,
        "passes_sha256": passes_sha256,
        "model_file": None if model is None else job.shown(model),
        "model_sha256": None if model is None else file_sha256(model),
    }


def _record_is_current(array_file: Path, expected: Mapping[str, Any]) -> bool:
    record = record_file(array_file)
    if not record.exists():
        return False
    old = read_json(record)
    return all(old.get(key) == value for key, value in expected.items())


def _is_current(array_file: Path, expected: Mapping[str, Any]) -> bool:
    return array_file.exists() and _record_is_current(array_file, expected)


def _keep_locked(job: Job, source: Source, split: str, passes_sha256: str) -> None:
    """A vector file of a locked split that is on disk or in the access log: keep or fail.

    The vectors of a locked split are computed one time. A run that stopped goes on from
    a complete file only: the array with the record of the present passes and model. A
    run that stopped between the two renames of ``stage_vectors`` left the record and
    the finished array under its partial name; that array gets its name here, with no
    read of the split. Every other state needs a second computation, so the stage fails
    and names the file.
    """
    array_file = job.vector_file(source.name, split, source.group)
    model_there = source.model_file is None or source.model_file.exists()
    record_there = model_there and _record_is_current(
        array_file, _expected(job, source, split, passes_sha256)
    )
    partial = partial_file(array_file)
    finished = (
        record_there
        and not array_file.exists()
        and partial.exists()
        and file_sha256(partial) == read_json(record_file(array_file))["arrays"].get("sha256")
    )
    if finished:
        os.replace(partial, array_file)
        logger.warning("%s: the finished array of an earlier run got its name", array_file)
    if record_there and array_file.exists():
        return
    raise StageError(
        f"{array_file} of the locked split {split} is on disk or in the access log, but "
        f"it is not complete: the array or its record {record_file(array_file).name} of the "
        "present passes and model is missing. An earlier run stopped here. The vectors of "
        "a locked split are not computed a second time; to make this file again is a "
        "post-test fix that must be decided and logged first."
    )


def _vectors(
    job: Job, source: Source, passes: pd.DataFrame, codes: np.ndarray, n_players: int
) -> np.ndarray:
    if source.kind == HEATMAP:
        start = passes[["s_x", "s_y"]].to_numpy(dtype=float)
        return heatmap_vectors(start, codes, n_players)
    model = model_from_json(source.model_file.read_text())
    z = passes[["s_x", "s_y", "ell"]].to_numpy(dtype=float)
    theta = passes["theta"].to_numpy(dtype=float)
    return style_vectors(model, z, theta, codes, n_players, job.controls.chunk_rows)


def stage_vectors(
    job: Job, split: str, names: Sequence[str] | None = None, replicates: bool = True
) -> dict[str, str]:
    """Style vectors of every source for the players of ``split``.

    On an open split a vector file that was made from the present passes and the
    present model is skipped, and one made from other inputs is made again. On a locked
    split a vector file that exists or whose output is in the access log is never made
    again: a complete one is refused (kept as it is), an incomplete one stops the stage
    with its name (``_keep_locked``).
    """
    locked = open_split(job, split)
    sources = job.sources(replicates)
    if names:
        unknown = sorted(set(names) - {source.name for source in sources})
        if unknown:
            raise StageError(f"unknown vectors {unknown}")
        sources = [source for source in sources if source.name in set(names)]
    passes_sha256 = file_sha256(job.path("passes"))
    logged = logged_outputs(job.path("access_log"), split) if locked else set()
    states: dict[str, str] = {}
    todo: list[tuple[Source, dict[str, Any]]] = []
    for source in sources:
        array_file = job.vector_file(source.name, split, source.group)
        if locked and (array_file.exists() or job.shown(array_file) in logged):
            _keep_locked(job, source, split, passes_sha256)
            logger.warning(
                "%s on %s: refused, it exists or is in the access log", label(source), split
            )
            states[label(source)] = REFUSED
        elif source.model_file is not None and not source.model_file.exists():
            logger.warning("%s: no model file %s", label(source), source.model_file)
            states[label(source)] = MISSING
        elif _is_current(array_file, expected := _expected(job, source, split, passes_sha256)):
            states[label(source)] = SKIPPED
        else:
            todo.append((source, expected))
    players_file = job.players_file(split)
    if not todo and players_file.exists():
        return states
    if locked and not players_file.exists() and job.shown(players_file) in logged:
        raise StageError(
            f"{players_file} is in the access log but not on disk: the locked split is not "
            "read a second time"
        )

    frame = read_split(job, split, PASS_COLUMNS, players_file, locked)
    n_read = len(frame)
    passes = frame.dropna(subset=["player_id"]).reset_index(drop=True)
    players, codes = player_index(passes["player_id"].to_numpy(dtype=np.int64))
    listed = players_table(players[codes], passes["competition_id"].to_numpy())
    if locked and players_file.exists() and not read_players(job, split).equals(listed):
        raise StageError(f"{players_file} does not hold the players of the split {split}")
    players_file.parent.mkdir(parents=True, exist_ok=True)
    listed.to_csv(players_file, index=False)
    n_passes = listed["n_passes"].to_numpy()

    for source, expected in todo:
        array_file = job.vector_file(source.name, split, source.group)
        if locked:
            # The access is logged before any vector of the locked split is computed.
            append_access(job, split, len(passes), array_file, source.model_file)
        begin = time.perf_counter()
        vectors = _vectors(job, source, passes, codes, players.shape[0])
        seconds = time.perf_counter() - begin
        finite = bool(np.isfinite(vectors).all())
        error = float(np.abs(vectors.sum(axis=1) - 1.0).max()) if finite else None
        record = {
            **expected,
            "kind": source.kind,
            "n_players": int(players.shape[0]),
            "n_passes": int(len(passes)),
            "n_passes_without_player": int(n_read - len(passes)),
            "dimension": int(vectors.shape[1]),
            "columns_read": list(PASS_COLUMNS),
            "max_row_sum_error": error,
            "row_sum_tolerance": job.controls.row_sum_tolerance,
            "seconds": seconds,
            "arrays": {
                "file": job.shown(array_file),
                "player_id": "sorted ids of the players with at least one pass, int64 (P,)",
                "n_passes": "passes of each player in the split, int64 (P,)",
                "vectors": "style vector of each player, float64 (P, dimension)",
            },
            **job.provenance(),
        }
        array_file.parent.mkdir(parents=True, exist_ok=True)
        # Both files are written under other names first, then renamed back to back: a
        # file with its final name is complete. The old array goes first, so a new record
        # is never next to an array of other inputs. A run that stops between the two
        # renames leaves the record and the finished partial array (``_keep_locked``).
        partial = partial_file(array_file)
        np.savez(partial, player_id=players, n_passes=n_passes, vectors=vectors)
        record["arrays"]["sha256"] = file_sha256(partial)
        partial_record = record_file(array_file).with_suffix(".partial.json")
        write_json(partial_record, record)
        array_file.unlink(missing_ok=True)
        os.replace(partial_record, record_file(array_file))
        os.replace(partial, array_file)
        good = finite and error <= job.controls.row_sum_tolerance
        states[label(source)] = DONE if good else FAILED
        logger.info(
            "%s on %s: %d players, %d numbers per player, %.1f s",
            label(source),
            split,
            players.shape[0],
            vectors.shape[1],
            seconds,
        )
    return states


def load_vectors(
    job: Job, source: Source, split: str, players: pd.DataFrame, passes_sha256: str
) -> tuple[np.ndarray | None, str]:
    """The saved vectors of ``source`` in the order of ``players``, or None and the reason."""
    array_file = job.vector_file(source.name, split, source.group)
    if not array_file.exists():
        return None, f"no file {array_file}"
    if source.model_file is not None and not source.model_file.exists():
        return None, f"no model file {source.model_file}"
    if not _is_current(array_file, _expected(job, source, split, passes_sha256)):
        return None, f"{array_file} was made from other passes or another model"
    with np.load(array_file) as stored:
        ids, n_passes, vectors = stored["player_id"], stored["n_passes"], stored["vectors"]
    same = np.array_equal(ids, players["player_id"].to_numpy()) and np.array_equal(
        n_passes, players["n_passes"].to_numpy()
    )
    if not same or vectors.shape[0] != len(players):
        return None, f"{array_file} does not hold the players of the player list"
    return vectors, ""


# ----- retrieval -----------------------------------------------------------------------


def player_leagues(players: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Competition of most of the passes of each player, and whether two share the top.

    On a tie the smaller competition id is taken.
    """
    columns = sorted(
        (c for c in players.columns if c.startswith(COMPETITION_PREFIX)),
        key=lambda c: int(c.removeprefix(COMPETITION_PREFIX)),
    )
    ids = np.array([int(c.removeprefix(COMPETITION_PREFIX)) for c in columns])
    counts = players[columns].to_numpy()
    tied = (counts == counts.max(axis=1, keepdims=True)).sum(axis=1) > 1
    return ids[counts.argmax(axis=1)], tied


def random_pair(job: Job, split: str, n: int, replicate: int) -> tuple[np.ndarray, np.ndarray]:
    """Gallery and query vectors of the random control, independent of each other."""
    controls = job.controls
    seed = stream(job.master_seed, controls.random_stream, controls.seed_keys[split], replicate)
    rng = np.random.default_rng(seed)
    gallery = random_vectors(n, controls.random_dimension, rng)
    return gallery, random_vectors(n, controls.random_dimension, rng)


def random_draws(job: Job, split: str, n: int, pools: Sequence[Pool]) -> dict[str, np.ndarray]:
    """Metrics of every draw of the random control in every pool: pool -> (R, M).

    Draw r is ``random_pair(job, split, n, r)``, r = 0 .. R - 1; the pool of a league
    takes its players out of the same draw. The columns are those of ``player_scores``.
    """
    controls = job.controls
    width = len(controls.top_k) + 1
    out = {pool.name: np.empty((controls.random_replicates, width)) for pool in pools}
    for r in range(controls.random_replicates):
        gallery, queries = random_pair(job, split, n, r)
        for pool in pools:
            ranks = retrieval_ranks(
                queries[pool.index], gallery[pool.index], controls.distance_chunk_rows
            )
            out[pool.name][r] = player_scores(ranks, controls.top_k).mean(axis=0)
    return out


def chance_values(n: int, top_k: Sequence[int]) -> np.ndarray:
    """Expected metrics of vectors without information: top-k = k / n, MRR = H_n / n."""
    return np.array([*(min(k, n) / n for k in top_k), chance_mrr(n)])


def random_check(job: Job, draws: np.ndarray, n: int) -> dict[str, Any]:
    """The mean of the draws (R, M) of the random control against chance.

    Each mean must be within ``check_tolerance`` standard errors (standard deviation
    over the draws divided by the root of their number) of its chance value.
    """
    controls = job.controls
    mean = draws.mean(axis=0)
    error = draws.std(axis=0, ddof=1) / np.sqrt(draws.shape[0])
    chance = chance_values(n, controls.top_k)
    inside = np.abs(mean - chance) <= controls.random_check_tolerance * error
    cells = {
        metric: {
            "mean": float(mean[i]),
            "standard_error": float(error[i]),
            "chance": float(chance[i]),
            "inside": bool(inside[i]),
        }
        for i, metric in enumerate(metric_names(controls.top_k))
    }
    return {
        "rule": "mean over the draws r = 0..R-1 of the random control (the row of the table); "
        "each mean must be within check_tolerance standard errors of chance (top-k: k / N, "
        "MRR: H_N / N)",
        "n_players": int(n),
        "dimension": controls.random_dimension,
        "replicates": controls.random_replicates,
        "check_tolerance": controls.random_check_tolerance,
        **cells,
        "passed": bool(inside.all()),
    }


def _pairs(job: Job, present: set[str]) -> list[dict[str, Any]]:
    """The paired differences of SPEC 7.4 whose two rows are there."""
    main, controls = job.main, job.controls
    pairs = []
    budgets = sorted(main.budgets, key=lambda budget: budget.q)
    for budget in budgets:
        reference = budget.models[controls.reference_family].name
        for family in main.families:
            if family != controls.reference_family:
                pairs.append((WITHIN_BUDGET, budget.name, budget.models[family].name, reference))
    for model_family, reference_family in controls.extra_pairs:
        for budget in budgets:
            names = (budget.models[model_family].name, budget.models[reference_family].name)
            pairs.append((EXTRA_PAIR, budget.name, *names))
    for row in job.rows():
        if row.kind == MODEL:
            budget = None if row.block == EQUAL_K_BLOCK else row.block
            pairs.append((VS_HEATMAP, budget, row.name, HEATMAP_NAME))
    # Supplement (amendment 11). Last, so the rows above keep their place in the file.
    for model, reference in main.equal_k:
        pairs.append((EQUAL_K, EQUAL_K_BLOCK, model.name, reference.name))
    return [
        {"comparison": comparison, "budget": budget, "model": model, "reference": reference}
        for comparison, budget, model, reference in pairs
        if model in present and reference in present
    ]


def stage_retrieve(job: Job, split: str) -> dict[str, str]:
    """Ranks, metrics, intervals and tables of the gallery split against ``split``.

    Reads the saved vectors and player lists only, never the pass table. A row whose
    vectors are not there, or were made from other inputs, is reported and left out.
    """
    controls = job.controls
    gallery_split = controls.gallery_split
    if split == gallery_split:
        raise StageError("the query split must be another split than the gallery split")
    open_split(job, split)
    metrics = metric_names(controls.top_k)
    level = float(job.bootstrap["interval_level"])
    n_resamples = int(job.bootstrap["n_resamples"])
    passes_sha256 = file_sha256(job.path("passes"))

    listed = {name: read_players(job, name) for name in (gallery_split, split)}
    gallery_players, query_players = listed[gallery_split], listed[split]
    eligible = eligible_players(
        gallery_players["player_id"].to_numpy(),
        gallery_players["n_passes"].to_numpy(),
        query_players["player_id"].to_numpy(),
        query_players["n_passes"].to_numpy(),
        controls.min_gallery_passes,
        controls.min_query_passes,
    )
    n = int(eligible.shape[0])
    if n < 2:
        raise StageError(f"only {n} eligible players of {gallery_split} and {split}")
    at = {
        name: positions(table["player_id"].to_numpy(), eligible) for name, table in listed.items()
    }
    league_of_all, tied = player_leagues(gallery_players)
    league = league_of_all[at[gallery_split]]
    # A player stays in the pool of his training league when he plays the later split
    # in another one; the count goes into the note of the table.
    later_league = player_leagues(query_players)[0][at[split]]
    n_moved = int((later_league != league).sum())
    names = job.leagues
    key = controls.seed_keys[split]
    pools = [Pool(ALL_PLAYERS, np.arange(n), (key,))]
    pools += [
        Pool(names.get(int(c), f"competition {int(c)}"), np.flatnonzero(league == c), (key, int(c)))
        for c in np.unique(league)
    ]
    seeds = {
        pool.name: stream(job.master_seed, controls.bootstrap_stream, *pool.seed_keys)
        for pool in pools
    }
    counts = {
        pool.name: draw_player_counts(pool.index.shape[0], n_resamples, seeds[pool.name])
        for pool in pools
    }

    def vectors_of(source: Source) -> tuple[np.ndarray, np.ndarray] | str:
        pair = []
        for name in (gallery_split, split):
            vectors, reason = load_vectors(job, source, name, listed[name], passes_sha256)
            if vectors is None:
                return reason
            pair.append(vectors[at[name]])
        return pair[0], pair[1]

    states: dict[str, str] = {}
    sources = {source.name: source for source in job.sources(replicates=False)}
    ranks: dict[tuple[str, str], np.ndarray] = {}
    dimension: dict[str, int] = {}
    self_top1: dict[str, float] = {}
    rows = job.rows()
    for row in rows:
        if row.kind == RANDOM:
            # The ranks on file are those of the first draw; the table row is the mean.
            pair: tuple[np.ndarray, np.ndarray] | str = random_pair(job, split, n, 0)
        else:
            pair = vectors_of(sources[row.name])
        if isinstance(pair, str):
            logger.warning("%s: %s (%s)", row.name, MISSING, pair)
            states[row.name] = MISSING
            continue
        gallery, queries = pair
        dimension[row.name] = int(gallery.shape[1])
        for pool in pools:
            # The gallery of a pool holds the players of the pool only.
            ranks[(pool.name, row.name)] = retrieval_ranks(
                queries[pool.index], gallery[pool.index], controls.distance_chunk_rows
            )
        # The gallery against itself: every player is his own nearest neighbour.
        own = retrieval_ranks(gallery, gallery, controls.distance_chunk_rows)
        self_top1[row.name] = float((own == 1).mean())
        states[row.name] = DONE
    present = {row.name for row in rows if states[row.name] == DONE}
    if not present:
        raise StageError(f"no vectors of {gallery_split} and {split}: run the stage 'vectors'")

    def scores(pool: str, name: str) -> np.ndarray:
        return player_scores(ranks[(pool, name)], controls.top_k)

    def row_cells(row: Row, pool: str) -> dict[str, Any]:
        return {
            "pool": pool,
            "block": row.block,
            "row": row.name,
            "kind": row.kind,
            "family": row.family,
            "K": row.K,
            "q": row.q,
            "dimension": dimension[row.name],
        }

    # One draw of the random vectors is too noisy to read: its row is the mean over
    # the draws, with the standard error of that mean (amendment 11).
    drawn = random_draws(job, split, n, pools)

    def levels(pool: Pool) -> list[dict[str, Any]]:
        return [
            tables.draws_record(
                row_cells(row, pool.name), drawn[pool.name], pool.index.shape[0], metrics
            )
            if row.kind == RANDOM
            else tables.level_record(
                row_cells(row, pool.name),
                scores(pool.name, row.name),
                counts[pool.name],
                level,
                metrics,
            )
            for row in rows
            if row.name in present
        ]

    built = {
        "retrieval": tables.level_table(levels(pools[0]), metrics),
        "paired": tables.paired_table(
            [
                record
                for pair in _pairs(job, present)
                for record in tables.paired_records(
                    {"pool": ALL_PLAYERS, **pair},
                    scores(ALL_PLAYERS, pair["model"]),
                    scores(ALL_PLAYERS, pair["reference"]),
                    counts[ALL_PLAYERS],
                    level,
                    metrics,
                )
            ]
        ),
        "by_league": tables.level_table(
            [record for pool in pools[1:] for record in levels(pool)], metrics
        ),
    }

    # Seed sensitivity: development only, so the final scoring never makes this table.
    spread: dict[str, Any] | None = None
    if split == controls.validation_split and not job.final:
        records = []
        by_name = {row.name: row for row in rows}
        for source in job.sources():
            if source.group != controls.replicate_group:
                continue
            pair = vectors_of(source) if source.name in present else f"no main row {source.name}"
            if isinstance(pair, str):
                logger.warning("%s: %s (%s)", label(source), MISSING, pair)
                states[label(source)] = MISSING
                continue
            second = retrieval_ranks(pair[1], pair[0], controls.distance_chunk_rows)
            row = by_name[source.name]
            records.append(
                tables.seed_record(
                    {
                        "model": row.name,
                        "family": row.family,
                        "K": row.K,
                        "dimension": int(pair[0].shape[1]),
                    },
                    scores(ALL_PLAYERS, row.name),
                    player_scores(second, controls.top_k),
                    counts[ALL_PLAYERS],
                    level,
                    metrics,
                )
            )
            states[label(source)] = DONE
        built["seed_sensitivity"] = tables.seed_table(records, metrics)
        spread = tables.seed_spread(built["seed_sensitivity"], metrics)

    check = random_check(job, drawn[ALL_PLAYERS], n)
    states["random control"] = DONE if check["passed"] else FAILED
    not_own = {name: value for name, value in self_top1.items() if value < 1.0}
    states["gallery against itself"] = FAILED if not_own else DONE

    # ----- files -----
    level_text = f"{100 * level:g}%"
    pool_note = (
        f"Gallery: {gallery_split} vectors; queries: {split} vectors. Players with at least "
        f"{controls.min_gallery_passes} passes in {gallery_split} and at least "
        f"{controls.min_query_passes} in {split}: N = {n} in one pool of all leagues."
    )
    rule_note = (
        "Style vector: mean responsibility of the passes of a player (HIER: the leaves). "
        "Rank by L1 distance; a tie counts against the player. Top-k in percent."
    )
    interval_note = (
        f"Intervals: {level_text} percentile, {n_resamples} resamples of the players "
        f"(queries), the gallery stays whole; stream {controls.bootstrap_stream}."
    )
    chance = chance_values(n, controls.top_k)
    chance_text = ", ".join(
        f"{tables.metric_header(metric)} "
        + (f"{value:.4f}" if metric == MRR else f"{100 * value:.2f}%")
        for metric, value in zip(metrics, chance, strict=True)
    )
    random_note = (
        f"Row '{LABELS[RANDOM_NAME]}' ({controls.random_dimension} numbers, uniform on the "
        f"simplex): mean over {controls.random_replicates} independent draws of the gallery "
        "and the queries, plus or minus the standard error of that mean; it has no "
        f"bootstrap interval. Stream {controls.random_stream}."
    )
    chance_note = f"Chance for N = {n} (top-k: k / N, MRR: H_N / N): {chance_text}."
    league_chance = "; ".join(
        f"{pool.name} (N = {pool.index.shape[0]}): top-1 {100 / pool.index.shape[0]:.2f}%, "
        f"MRR {chance_mrr(pool.index.shape[0]):.4f}"
        for pool in pools[1:]
    )
    block_note = (
        f"Blocks: the budgets; '{EQUAL_K_BLOCK}': the {controls.reference_family} models of "
        "the equal-K comparison; the zone heat map (192 start-zone shares) and random vectors."
    )
    decimals = (controls.percent_decimals, controls.mrr_decimals)
    random_decimals = (controls.random_percent_decimals, controls.random_mrr_decimals)
    latex = {
        "retrieval": tables.level_latex(
            built["retrieval"],
            metrics,
            metrics,
            LABELS,
            *decimals,
            [pool_note, rule_note, interval_note, random_note, chance_note, block_note],
            draws_decimals=random_decimals,
        ),
        "paired": tables.paired_latex(
            built["paired"],
            controls.paired_metrics,
            LABELS,
            *decimals,
            [
                pool_note,
                "Cells: model minus reference on the same players [lower, upper]; top-1 in "
                "percentage points. A positive difference favours the model.",
                interval_note + " Both rows of a pair use the same drawn players.",
                f"Last block, '{EQUAL_K_BLOCK}' (supplement): the two families with the same "
                "number of components K, so the model has more parameters than the "
                "reference. The blocks above compare at an equal parameter budget.",
            ],
        ),
        "by_league": tables.level_latex(
            built["by_league"],
            metrics,
            controls.paired_metrics,
            LABELS,
            *decimals,
            [
                "Supplement: one pool per league. The league of a player is the league of "
                f"most of his {gallery_split} passes. A few players play the later split in "
                f"another league: {n_moved} of the {n} players have most of their {split} "
                f"passes in another league and stay in the pool of their {gallery_split} "
                "league.",
                rule_note,
                interval_note + " The pool of a league has the further seed key competition_id.",
                f"Row '{LABELS[RANDOM_NAME]}': mean over {controls.random_replicates} draws "
                "plus or minus its standard error, on the players of the pool.",
                f"Chance: {league_chance}.",
            ],
            by_pool=True,
            draws_decimals=random_decimals,
        ),
    }
    if "seed_sensitivity" in built:
        latex["seed_sensitivity"] = tables.seed_latex(
            built["seed_sensitivity"],
            controls.paired_metrics,
            *decimals,
            [
                "Supplement, validation only: the second fit of a model (another subsample "
                "and other starts) against its main fit.",
                pool_note,
                "Delta: second minus main on the same players [lower, upper]; top-1 in "
                "percentage points.",
                interval_note,
            ],
        )
    out = job.tables_dir(split)
    out.mkdir(parents=True, exist_ok=True)
    files: list[Path] = []
    for stem, table in built.items():
        table.to_csv(out / f"{stem}.csv", index=False)
        (out / f"{stem}.tex").write_text(latex[stem])
        files += [out / f"{stem}.csv", out / f"{stem}.tex"]

    results = job.results_dir(split)
    results.mkdir(parents=True, exist_ok=True)
    players = pd.DataFrame(
        {
            "player_id": eligible,
            "league_competition_id": league,
            "league": [names.get(int(c), "") for c in league],
            f"n_passes_{gallery_split}": gallery_players["n_passes"].to_numpy()[at[gallery_split]],
            f"n_passes_{split}": query_players["n_passes"].to_numpy()[at[split]],
        }
    )
    players.to_csv(results / "eligible_players.csv", index=False)
    in_order = [row.name for row in rows if row.name in present]
    rank_table = pd.DataFrame({"player_id": eligible})
    for name in in_order:
        rank_table[name] = ranks[(ALL_PLAYERS, name)]
    rank_table.to_csv(results / "ranks.csv", index=False)
    bootstrap = {
        "stream": controls.bootstrap_stream,
        "n_resamples": n_resamples,
        "level": level,
        "unit": "eligible players (queries), drawn with replacement; the gallery stays whole",
        "pools": {
            pool.name: {
                "n_players": int(pool.index.shape[0]),
                "seed_keys": list(pool.seed_keys),
                "seed_entropy": int(seeds[pool.name].entropy),
                "seed_spawn_key": [int(k) for k in seeds[pool.name].spawn_key],
            }
            for pool in pools
        },
    }
    record = {
        "gallery_split": gallery_split,
        "query_split": split,
        "eligibility": {
            "min_gallery_passes": controls.min_gallery_passes,
            "min_query_passes": controls.min_query_passes,
            f"n_players_{gallery_split}": int(len(gallery_players)),
            f"n_players_{split}": int(len(query_players)),
            f"n_enough_passes_{gallery_split}": int(
                (gallery_players["n_passes"] >= controls.min_gallery_passes).sum()
            ),
            f"n_enough_passes_{split}": int(
                (query_players["n_passes"] >= controls.min_query_passes).sum()
            ),
            "n_eligible": n,
            "league_rule": "competition of most of the training passes of the player; the "
            "smaller competition id on a tie",
            "n_eligible_with_a_league_tie": int(tied[at[gallery_split]].sum()),
            f"n_eligible_with_another_league_in_{split}": n_moved,
            "n_eligible_per_league": {pool.name: int(pool.index.shape[0]) for pool in pools[1:]},
        },
        "top_k": list(controls.top_k),
        "rank_rule": "1 + number of other gallery players with an L1 distance smaller than "
        "or equal to that of the own training vector",
        "chance": dict(zip(metrics, chance.tolist(), strict=True)),
        "random_row": {
            "rule": "mean over the draws r = 0..R-1 of the random vectors and the standard "
            "error of that mean (sample standard deviation / sqrt(R)); no bootstrap interval",
            "stream": controls.random_stream,
            "seed_keys": [controls.seed_keys[split], "r"],
            "replicates": controls.random_replicates,
            "dimension": controls.random_dimension,
            "ranks_file_column": f"'{RANDOM_NAME}' in ranks.csv holds the ranks of the draw "
            "r = 0 only",
        },
        "rows": built["retrieval"].to_dict(orient="records"),
        "not_scored": {name: state for name, state in states.items() if state == MISSING},
        "gallery_against_itself_top1": self_top1,
        "random_control": check,
        "seed_sensitivity_spread": spread,
        "bootstrap": bootstrap,
        "vectors": job.shown(job.path("vectors")),
        "passes_sha256": passes_sha256,
        "files": [
            job.shown(results / "eligible_players.csv"),
            job.shown(results / "ranks.csv"),
            *(job.shown(file) for file in files),
        ],
        **job.provenance(),
    }
    write_json(results / "summary.json", _plain(record))
    write_json(
        out / "metadata.json",
        {
            "gallery_split": gallery_split,
            "query_split": split,
            "n_eligible": n,
            "difference": "model minus reference",
            "bootstrap": bootstrap,
            "tables": [job.shown(file) for file in files],
            "summary": job.shown(results / "summary.json"),
            **job.provenance(),
        },
    )
    written = [
        *files,
        out / "metadata.json",
        results / "summary.json",
        results / "eligible_players.csv",
        results / "ranks.csv",
    ]
    states.update({str(file): WRITTEN for file in written})
    return states


def _plain(value: Any) -> Any:
    """The record with missing table cells as None, so it is valid JSON."""
    if isinstance(value, dict):
        return {key: _plain(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_plain(item) for item in value]
    if value is pd.NA or (isinstance(value, float) and np.isnan(value)):
        return None
    if isinstance(value, np.generic):
        return value.item()
    return value


# ----- final ---------------------------------------------------------------------------


def stage_final(
    job: Job, *, script: Path | None = None, code_repo: Path | None = None
) -> dict[str, str]:
    """The locked split, one time: its vectors and the tables of train against test.

    Before the split is read: ``job.repo`` is the repository of the running code (this
    package and ``script``), the code is its last commit, no final scoring was done
    before, and every model file is there. The seed sensitivity is not part of it.

    ``code_repo`` is for tests that run this code on a toy project: the folder that is
    taken as the repository of the code. The command line does not set it.
    """
    # Imported here: the other stages do not need the code of the completion forecasts.
    from cylmix.decision.xpass_eval import check_running_code

    split = job.controls.final_split
    started = datetime.now(UTC).isoformat(timespec="seconds")
    package = Path(__file__).parent
    code = [package / f"{name}.py" for name in ("retrieval", "retrieval_run", "retrieval_tables")]
    for file in (script, *code):
        check_running_code(job, file, code_repo)
    open_split(job, split)
    done_file = job.results_dir(split) / FINAL_RECORD
    if done_file.exists():
        raise StageError(f"refused: the final scoring of {split} was done ({done_file})")
    absent = [
        str(source.model_file)
        for source in job.sources(replicates=False)
        if source.model_file is not None and not source.model_file.exists()
    ]
    if absent:
        raise StageError("the final scoring needs every model file: " + " | ".join(absent))
    commit = git_state(job.repo)["git_commit"]
    folder = job.shown(job.path("vectors"))
    earlier = sorted(
        output
        for output in logged_outputs(job.path("access_log"), split)
        if output.startswith(folder)
    )
    if earlier:
        logger.warning(
            "the final scoring of %s goes on after an earlier run (%d rows of the access "
            "log); if the code changed since, log it as a post-test fix",
            split,
            len(earlier),
        )

    states: dict[str, str] = {}
    for name in (job.controls.gallery_split, split):
        made = stage_vectors(job, name, replicates=False)
        states.update({f"vectors of {key} ({name})": state for key, state in made.items()})
    bad = problems(states)
    if bad:
        raise StageError("the final scoring is not complete: " + " | ".join(bad))
    states.update(stage_retrieve(job, split))
    bad = problems(states)
    if bad:
        raise StageError("the final scoring is not complete: " + " | ".join(bad))
    write_json(
        done_file,
        {
            "split": split,
            "gallery_split": job.controls.gallery_split,
            "states": states,
            "started_utc": started,
            "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "resumed": bool(earlier),
            "outputs_logged_before_this_run": earlier,
            "tables_git_commit": commit,
            **job.provenance(),
        },
    )
    return states


def problems(states: Mapping[str, str]) -> list[str]:
    """The tasks of a stage that did not end well, as text lines."""
    return [f"{name}: {state}" for name, state in states.items() if state in (MISSING, FAILED)]
