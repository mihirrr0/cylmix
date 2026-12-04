"""Stages of the team forecast with few matches (SPEC section 7.4 (a), amendment 10).

The stages of ``scripts/06c_scouting.py``; each one reads the saved outputs of the stage
before it, and no model is fitted here.

``adapt``       training passes: the adaptation matches ``A(T, n)`` with the date check,
                the soft counts of every model and the zone counts of every team, and
                for the supplement the iterated weights. Validation passes: the counts
                of the mechanism test (weights learned from the scored matches).
``forecast``    per-pass zone log-loss on the Phase 6A sample of a split, for every
                forecaster, n and tau: one pass over the zone masses of the components
                serves every weight setting
``choose-tau``  validation only: the tau of each forecaster and n on both grids, and the
                team weights with the chosen tau
``replicate``   validation only: the same for the second-seed fits

The tables are in ``scouting_tables`` and the figure in ``scouting_figures``.

Columns of a per-pass file: ``own`` (n = 0: the frozen model, or the global matrix),
``step__n<n>__tau<tau>`` (one-step team weights, or the team matrix),
``iter__n<n>__tau<tau>`` (iterated weights) and, on the validation split only,
``self__tau<tau>`` (the mechanism test).

Lock of the test split: as in ``cylmix.decision.destination``. A locked split is opened
only by the stage ``final``; the read of its pass table and every forecast file on it
add a row to the access log, and no logged forecast is computed a second time.
"""

import hashlib
import json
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

from cylmix.config import load_config
from cylmix.data import load_passes
from cylmix.decision import destination, scouting
from cylmix.decision.baselines import load_baselines
from cylmix.decision.destination import (
    DONE,
    FAILED,
    MISSING,
    SKIPPED,
    StageError,
    append_access,
    code_state,
    ids_sha256,
    logged_outputs,
    open_split,
    read_json,
    write_json,
)
from cylmix.decision.zones import ZoneControls
from cylmix.models import model_from_json
from cylmix.pitch import on_pitch, zone_index
from cylmix.provenance import file_sha256, git_state, shown

logger = logging.getLogger(__name__)

CONFIG_BLOCK = "scouting"
TEAM_MATRIX = "team-matrix"
GLOBAL_MATRIX = "global-matrix"
# Kinds of forecasters.
MODEL = "model"
REPLICATE = "replicate"
MATRIX = "matrix"
# Kinds of columns of a per-pass file.
OWN = "own"
STEP = "step"
ITERATED = "iter"
SELF = "self"
# Names of the two grids of tau.
PRIMARY = "primary"
LONG = "long"
MAIN_FIT = "main"
SECOND_FIT = "second"
ID_COLUMNS: list[str] = ["event_id", "match_id", "competition_id", "team_id"]
PASS_COLUMNS: list[str] = [
    "event_id",
    "match_id",
    "team_id",
    "match_date",
    "s_x",
    "s_y",
    "e_x",
    "e_y",
    "ell",
    "theta",
]
TEAM_COLUMNS: list[str] = ["event_id", "match_id", "team_id", "match_date"]
FINAL_RECORD = "final.json"


def column(kind: str, n: int | None = None, tau: float | None = None) -> str:
    """Name of the column of a weight setting in a per-pass file."""
    if kind == OWN:
        return OWN
    if kind == SELF:
        return f"{SELF}__tau{tau:g}"
    return f"{kind}__n{n}__tau{tau:g}"


def tau_key(tau: float) -> str:
    """Key of a tau in a JSON record (JSON keys are text)."""
    return f"{float(tau):g}"


@dataclass(frozen=True)
class Forecaster:
    """One forecaster: a fitted model (main or second fit) or the team matrix.

    ``label`` is its name in file names, ``name`` the name of the model.
    """

    label: str
    name: str
    kind: str
    family: str | None = None
    K: int | None = None
    budget: str | None = None
    fit: str = MAIN_FIT


@dataclass(frozen=True)
class ScoutingControls:
    """Content of the ``scouting`` block of ``configs/scouting.yaml``."""

    paths: dict[str, str]
    validation_split: str
    final_split: str
    families: tuple[str, ...]
    reference_family: str
    primary_budget: str
    sensitivity_budget: str
    n_values: tuple[int, ...]
    tau_primary: tuple[float, ...]
    tau_long: tuple[float, ...]
    transition_alpha: float
    iterated_budget: str
    iteration_tolerance: float
    iteration_max_rounds: int
    replicate_families: tuple[str, ...]
    mechanism_tau: float
    mechanism_n: int
    floor: float
    phase6a_tolerance: float
    count_tolerance: float
    seed_keys: dict[str, int]
    mean_decimals: int
    difference_decimals: int
    figure_width: float
    figure_height: float

    def __post_init__(self) -> None:
        if list(self.n_values) != sorted(set(self.n_values)) or self.n_values[0] < 1:
            raise ValueError("n_matches must be positive whole numbers that go up")
        if not set(self.tau_primary) <= set(self.tau_long):
            raise ValueError("every tau of the primary grid must be on the long grid")
        if min(self.tau_long) <= 0.0:
            raise ValueError("tau must be positive")
        if self.reference_family not in self.families:
            raise ValueError(f"the reference family {self.reference_family} is not a family")
        if not set(self.replicate_families) <= set(self.families):
            raise ValueError("a family of the second fits is not a family of the forecast")
        if self.iterated_budget not in self.budgets:
            raise ValueError("the budget of the iterated weights is not a budget of the forecast")
        if self.mechanism_tau not in self.tau_long or self.mechanism_n not in self.n_values:
            raise ValueError("the tau and the n of the mechanism test must be on the grids")
        if len(set(self.seed_keys.values())) != len(self.seed_keys):
            raise ValueError("two splits have the same bootstrap seed key")

    @property
    def budgets(self) -> tuple[str, str]:
        """The primary budget, then the sensitivity budget."""
        return (self.primary_budget, self.sensitivity_budget)

    def grid(self, name: str) -> tuple[float, ...]:
        return {PRIMARY: self.tau_primary, LONG: self.tau_long}[name]

    @classmethod
    def from_mapping(cls, config: Mapping[str, Any]) -> "ScoutingControls":
        block = config[CONFIG_BLOCK]
        tau, iterated, mechanism = block["tau"], block["iterated"], block["mechanism"]
        return cls(
            paths={str(key): str(value) for key, value in block["paths"].items()},
            validation_split=str(block["validation_split"]),
            final_split=str(block["final_split"]),
            families=tuple(str(family) for family in block["families"]),
            reference_family=str(block["reference_family"]),
            primary_budget=str(block["primary_budget"]),
            sensitivity_budget=str(block["sensitivity_budget"]),
            n_values=tuple(int(n) for n in block["n_matches"]),
            tau_primary=tuple(float(value) for value in tau[PRIMARY]),
            tau_long=tuple(float(value) for value in tau[LONG]),
            transition_alpha=float(block["transition_alpha"]),
            iterated_budget=str(iterated["budget"]),
            iteration_tolerance=float(iterated["tolerance"]),
            iteration_max_rounds=int(iterated["max_rounds"]),
            replicate_families=tuple(str(family) for family in block["replicate"]["families"]),
            mechanism_tau=float(mechanism["tau"]),
            mechanism_n=int(mechanism["n_matches"]),
            floor=float(block["probability_floor"]),
            phase6a_tolerance=float(block["phase6a_tolerance"]),
            count_tolerance=float(block["count_tolerance"]),
            seed_keys={str(split): int(key) for split, key in block["seed_keys"].items()},
            mean_decimals=int(block["latex"]["mean_decimals"]),
            difference_decimals=int(block["latex"]["difference_decimals"]),
            figure_width=float(block["figure"]["width"]),
            figure_height=float(block["figure"]["height"]),
        )

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ScoutingControls":
        return cls.from_mapping(load_config(path))


@dataclass(frozen=True)
class Job:
    """One call of a stage: the controls, the folders and the state of the lock.

    ``root`` holds ``data/``, ``results/`` and the config files that the controls name.
    ``repo`` is the git repository of the code. ``final`` opens the locked split.
    ``jobs`` is the number of threads.
    """

    controls: ScoutingControls
    root: Path
    repo: Path
    config_file: Path
    final: bool = False
    jobs: int = 8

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
    def zone_controls(self) -> ZoneControls:
        return ZoneControls.from_yaml(self.path("numerics"))

    @property
    def destination(self) -> destination.Job:
        """The job of the zone forecasts of Phase 6A: its samples are scored here."""
        config = self.path("destination")
        return destination.Job(
            controls=destination.DestinationControls.from_yaml(config),
            root=self.root,
            repo=self.repo,
            config_file=config,
            final=self.final,
            jobs=self.jobs,
        )

    def _model(self, budget: str, family: str, fit: str) -> Forecaster:
        K = int(load_config(self.path("budgets"))["budgets"][budget]["K"][family])
        name = f"{family}-{K}"
        if fit == MAIN_FIT:
            return Forecaster(name, name, MODEL, family, K, budget)
        return Forecaster(f"{REPLICATE}__{name}", name, REPLICATE, family, K, budget, SECOND_FIT)

    def models(self) -> list[Forecaster]:
        """The fitted models of the forecast: primary budget first, families in config order."""
        return [
            self._model(budget, family, MAIN_FIT)
            for budget in self.controls.budgets
            for family in self.controls.families
        ]

    def matrix(self) -> Forecaster:
        return Forecaster(TEAM_MATRIX, TEAM_MATRIX, MATRIX)

    def forecasters(self, names: Sequence[str] | None = None) -> list[Forecaster]:
        """The models and the team matrix, or those of ``names``."""
        every = [*self.models(), self.matrix()]
        if not names:
            return every
        unknown = sorted(set(names) - {forecaster.label for forecaster in every})
        if unknown:
            raise StageError(f"unknown forecasters {unknown}")
        return [forecaster for forecaster in every if forecaster.label in set(names)]

    def replicates(self) -> list[Forecaster]:
        """The second-seed fits of the seed sensitivity."""
        return [
            self._model(budget, family, SECOND_FIT)
            for budget in self.controls.budgets
            for family in self.controls.replicate_families
        ]

    def model_file(self, forecaster: Forecaster) -> Path:
        folder = "replicate_models" if forecaster.kind == REPLICATE else "models"
        return self.path(folder) / f"{forecaster.name}.json"

    def adapt_file(self, label: str) -> Path:
        return self.path("data") / "adapt" / f"{label}.npz"

    def mechanism_file(self, label: str) -> Path:
        return self.path("data") / "adapt" / f"mechanism__{label}.npz"

    def teams_file(self, split: str) -> Path:
        return self.path("data") / f"teams__{split}.parquet"

    def loss_file(self, label: str, split: str) -> Path:
        return self.path("data") / f"loss__{label}__{split}.parquet"

    def results_dir(self, split: str) -> Path:
        return self.path("results") / split

    def forecast_record(self, label: str, split: str) -> Path:
        return self.results_dir(split) / f"forecast__{label}.json"

    @property
    def adaptation_record(self) -> Path:
        return self.path("results") / "adaptation.json"

    @property
    def adapt_record(self) -> Path:
        return self.path("results") / "adapt.json"

    @property
    def tau_file(self) -> Path:
        return self.path("results") / "tau.json"

    def weights_file(self, label: str, n: int) -> Path:
        return self.path("results") / "weights" / f"{label}__n{n}.csv"

    def provenance(self) -> dict[str, Any]:
        """Seed, config and state of the code, for every result file."""
        return {
            "master_seed": self.master_seed,
            "config": {
                "file": self.shown(self.config_file),
                "sha256": file_sha256(self.config_file),
                "numerics": self.shown(self.path("numerics")),
                "experiment": self.shown(self.path("experiment")),
                "budgets": self.shown(self.path("budgets")),
            },
            "final": self.final,
            **code_state(self),
        }


def _sha256(record: Any) -> str:
    return hashlib.sha256(json.dumps(record, sort_keys=True).encode("utf-8")).hexdigest()


def _save_npz(path: Path, arrays: Mapping[str, np.ndarray], key: Mapping[str, Any]) -> None:
    """Write the arrays with their key. A file with the final name is complete."""
    path.parent.mkdir(parents=True, exist_ok=True)
    partial = path.with_name(path.stem + ".partial.npz")
    np.savez_compressed(partial, **arrays, key=np.array(json.dumps(key, sort_keys=True)))
    os.replace(partial, path)


def _load_npz(path: Path) -> dict[str, Any]:
    with np.load(path) as data:
        arrays = {name: data[name] for name in data.files if name != "key"}
        arrays["key"] = json.loads(str(data["key"]))
    return arrays


def _has_key(path: Path, key: Mapping[str, Any]) -> bool:
    if not path.exists():
        return False
    with np.load(path) as data:
        return json.loads(str(data["key"])) == json.loads(json.dumps(key, sort_keys=True))


# ----- adaptation ----------------------------------------------------------------------


@dataclass(frozen=True)
class TeamPasses:
    """Passes of the teams as arrays, the rows of a team next to each other.

    ``team`` (N,) is the position of the team in ``team_ids``. ``rank`` (N,) is the rank
    of the match of the pass among the latest matches of its team (0 = the latest); the
    rows of a team go by growing rank, so the passes of ``A(T, n)`` are the first rows
    of the team. ``z`` (N, 3) = (s_x, s_y, ell).
    """

    team_ids: np.ndarray
    team: np.ndarray
    rank: np.ndarray
    z: np.ndarray
    theta: np.ndarray
    start_zone: np.ndarray
    end_zone: np.ndarray

    @property
    def n_teams(self) -> int:
        return int(self.team_ids.size)


def _zones(passes: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    start = passes[["s_x", "s_y"]].to_numpy(dtype=float)
    end = passes[["e_x", "e_y"]].to_numpy(dtype=float)
    off = int((~on_pitch(start)).sum() + (~on_pitch(end)).sum())
    if off:
        raise StageError(f"{off} start or end points are off the pitch")
    return zone_index(start), zone_index(end)


def team_passes(passes: pd.DataFrame, team_ids: np.ndarray, ranks: pd.DataFrame) -> TeamPasses:
    """The passes of the (team, match) pairs of ``ranks``, sorted by team and rank."""
    rows = passes.merge(ranks[["team_id", "match_id", "rank"]], on=["team_id", "match_id"])
    rows = rows.sort_values(["team_id", "rank"], kind="stable").reset_index(drop=True)
    team = np.searchsorted(team_ids, rows["team_id"].to_numpy())
    if (team >= team_ids.size).any() or (team_ids[team] != rows["team_id"].to_numpy()).any():
        raise StageError("a pass belongs to a team that has no adaptation match")
    start_zone, end_zone = _zones(rows)
    return TeamPasses(
        team_ids=team_ids,
        team=team,
        rank=rows["rank"].to_numpy(),
        z=rows[["s_x", "s_y", "ell"]].to_numpy(dtype=float),
        theta=rows["theta"].to_numpy(dtype=float),
        start_zone=start_zone,
        end_zone=end_zone,
    )


@dataclass(frozen=True)
class Adaptation:
    """What the stage ``adapt`` reads: the adaptation passes and the validation passes."""

    table: pd.DataFrame
    train: TeamPasses
    val: TeamPasses
    key: str


def read_adaptation(job: Job, with_record: bool = False) -> Adaptation:
    """The adaptation sets from the training passes, after the hard date check.

    The check is against the matches of the validation split; the stage ``forecast``
    repeats it against the scored matches of its split. With ``with_record`` the sets
    are written to ``adaptation.json``.
    """
    controls = job.controls
    train = load_passes(job.path("passes"), columns=PASS_COLUMNS)
    val = load_passes(job.path("passes"), splits=controls.validation_split, columns=PASS_COLUMNS)
    try:
        matches = scouting.team_matches(train)
        table = scouting.adaptation_matches(matches, max(controls.n_values))
        val_matches = scouting.team_matches(val)
        dates = scouting.check_adaptation(table, val_matches)
    except scouting.ScoutingError as error:
        raise StageError(f"adaptation sets: {error}") from error
    team_ids = np.sort(table["team_id"].unique())
    # Every validation match of a team has rank 0: all of them are its scored matches.
    own = team_passes(val, team_ids, val_matches.assign(rank=0))
    result = Adaptation(
        table=table,
        train=team_passes(train, team_ids, table),
        val=own,
        key=_sha256(table[["team_id", "match_id", "rank"]].to_numpy().tolist()),
    )
    if with_record:
        _write_adaptation_record(job, result, matches, dates)
    return result


def _write_adaptation_record(
    job: Job, adaptation: Adaptation, matches: pd.DataFrame, dates: pd.DataFrame
) -> None:
    controls = job.controls
    table = adaptation.table
    available = matches.groupby("team_id").size()
    by_team = dates.set_index("team_id")
    gap = pd.to_datetime(dates["first_scored_date"]) - pd.to_datetime(dates["last_adaptation_date"])
    teams = []
    for team_id, rows in table.groupby("team_id", sort=True):
        sets = {}
        for n in controls.n_values:
            used = rows[rows["rank"] < n]
            sets[str(n)] = {
                "match_ids": [int(m) for m in used["match_id"]],
                "match_dates": [str(d) for d in used["match_date"]],
                "n_passes": int(used["n_passes"].sum()),
            }
        teams.append(
            {
                "team_id": int(team_id),
                "n_training_matches": int(available[team_id]),
                "last_adaptation_date": str(by_team.loc[team_id, "last_adaptation_date"]),
                "first_validation_match_date": str(by_team.loc[team_id, "first_scored_date"]),
                "n_validation_matches": int(by_team.loc[team_id, "n_scored_matches"]),
                "adaptation": sets,
            }
        )
    write_json(
        job.adaptation_record,
        {
            "rule": "A(T, n) = the n training matches of team T with the latest "
            "(match_date, match_id); the same sets serve the validation and the test scoring",
            "n_values": list(controls.n_values),
            "n_teams": len(teams),
            "adaptation_sha256": adaptation.key,
            "date_check": {
                "rule": "no scored match is in an adaptation set, and every adaptation match "
                "of a team is strictly earlier than every scored match of that team",
                "scored_split": controls.validation_split,
                "ok": True,
                "n_teams_checked": int(len(dates)),
                "smallest_gap_days": int(gap.dt.days.min()),
            },
            "teams": teams,
            **job.provenance(),
        },
    )


def _counts_by_n(job: Job, passes: TeamPasses, values: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Soft counts (n, T, K) and pass counts (n, T) of ``A(T, n)`` for each n of the config."""
    counts, sizes = [], []
    for n in job.controls.n_values:
        used = passes.rank < n
        counts.append(scouting.soft_counts(values[used], passes.team[used], passes.n_teams))
        sizes.append(np.bincount(passes.team[used], minlength=passes.n_teams))
    return np.stack(counts), np.stack(sizes)


def _iterate(job: Job, model: Any, passes: TeamPasses, sizes: np.ndarray) -> dict[str, np.ndarray]:
    """Iterated weights (n, T, J, K) on the long grid of tau, with rounds and flags."""
    controls = job.controls
    taus = np.asarray(controls.tau_long)
    log_density = model.component_log_prob(passes.z, passes.theta)
    first = np.searchsorted(passes.team, np.arange(passes.n_teams))
    shape = (len(controls.n_values), passes.n_teams, taus.size)
    weights = np.empty((*shape, model.K))
    rounds = np.empty(shape, dtype=np.int64)
    converged = np.empty(shape, dtype=bool)
    for i in range(shape[0]):
        for team in range(passes.n_teams):
            # The rows of a team go by growing rank: the first rows are those of A(T, n).
            rows = slice(first[team], first[team] + sizes[i, team])
            result = scouting.iterated_weights(
                log_density[rows],
                model.weights,
                taus,
                controls.iteration_tolerance,
                controls.iteration_max_rounds,
            )
            weights[i, team], rounds[i, team] = result.weights, result.rounds
            converged[i, team] = result.converged
    return {"iterated": weights, "rounds": rounds, "converged": converged}


def adapt_key(job: Job, forecaster: Forecaster, adaptation: Adaptation) -> dict[str, Any]:
    """What the adaptation file of a forecaster depends on."""
    controls = job.controls
    iterated = forecaster.kind == MODEL and forecaster.budget == controls.iterated_budget
    key: dict[str, Any] = {
        "forecaster": forecaster.label,
        "adaptation_sha256": adaptation.key,
        "n_values": list(controls.n_values),
        "iterated": {
            "taus": list(controls.tau_long),
            "tolerance": controls.iteration_tolerance,
            "max_rounds": controls.iteration_max_rounds,
        }
        if iterated
        else None,
    }
    if forecaster.kind != MATRIX:
        key["model_sha256"] = file_sha256(job.model_file(forecaster))
    return key


def adapt_forecaster(job: Job, forecaster: Forecaster, adaptation: Adaptation) -> dict[str, Any]:
    """Write the adaptation file of one forecaster (and its mechanism file); a summary.

    A model: soft counts ``counts`` (n, T, K) and ``n_passes`` (n, T), and at the
    iterated budget the weights of the supplement. The team matrix: zone counts
    ``counts`` (n, T, 192, 192). The mechanism file has the same counts from all
    validation passes of each team (``counts`` (T, K) or (T, 192, 192)).
    """
    controls = job.controls
    train, val = adaptation.train, adaptation.val
    key = adapt_key(job, forecaster, adaptation)
    base = {"team_ids": train.team_ids, "n_values": np.asarray(controls.n_values)}
    summary: dict[str, Any] = {"forecaster": forecaster.label, "kind": forecaster.kind}
    if forecaster.kind == MATRIX:
        counts = np.stack(
            [
                scouting.team_transition_counts(
                    train.start_zone[train.rank < n],
                    train.end_zone[train.rank < n],
                    train.team[train.rank < n],
                    train.n_teams,
                )
                for n in controls.n_values
            ]
        )
        sizes = counts.sum(axis=(2, 3))
        _save_npz(
            job.adapt_file(forecaster.label),
            {**base, "counts": counts.astype(np.int32), "n_passes": sizes},
            key,
        )
        own = scouting.team_transition_counts(val.start_zone, val.end_zone, val.team, val.n_teams)
        _save_npz(
            job.mechanism_file(forecaster.label),
            {"team_ids": val.team_ids, "counts": own.astype(np.int32)},
            key,
        )
        return {**summary, "n_passes_largest_n": int(sizes[-1].sum())}

    model = model_from_json(job.model_file(forecaster).read_text())
    counts, sizes = _counts_by_n(job, train, model.responsibilities(train.z, train.theta))
    # SPEC 7.4: the soft counts of a team add up to its number of passes.
    gap = float(np.abs(counts.sum(axis=2) - sizes).max())
    if gap > controls.count_tolerance:
        raise StageError(f"{forecaster.label}: the soft counts miss the pass counts by {gap:g}")
    arrays = {**base, "prior": model.weights, "counts": counts, "n_passes": sizes}
    summary.update(K=int(model.K), n_passes_largest_n=int(sizes[-1].sum()), max_count_gap=gap)
    if key["iterated"] is not None:
        iterated = _iterate(job, model, train, sizes)
        arrays.update(iterated)
        summary["iterated"] = {
            "max_rounds_used": int(iterated["rounds"].max()),
            "n_runs": int(iterated["converged"].size),
            "n_not_converged": int((~iterated["converged"]).sum()),
        }
    _save_npz(job.adapt_file(forecaster.label), arrays, key)
    if forecaster.kind == MODEL:
        own = scouting.soft_counts(model.responsibilities(val.z, val.theta), val.team, val.n_teams)
        _save_npz(
            job.mechanism_file(forecaster.label),
            {
                "team_ids": val.team_ids,
                "counts": own,
                "n_passes": np.bincount(val.team, minlength=val.n_teams),
            },
            key,
        )
    return summary


def _adapt(job: Job, forecasters: Sequence[Forecaster], adaptation: Adaptation) -> dict[str, str]:
    """Adaptation files of the forecasters; a finished file of the same inputs is kept."""
    states = {}
    summaries = read_json(job.adapt_record)["forecasters"] if job.adapt_record.exists() else {}
    for forecaster in forecasters:
        label = forecaster.label
        if forecaster.kind != MATRIX and not job.model_file(forecaster).exists():
            logger.warning("%s: no model file %s", label, job.model_file(forecaster))
            states[f"adapt {label}"] = MISSING
            continue
        key = adapt_key(job, forecaster, adaptation)
        files = [job.adapt_file(label)]
        files += [] if forecaster.kind == REPLICATE else [job.mechanism_file(label)]
        if all(_has_key(file, key) for file in files) and label in summaries:
            states[f"adapt {label}"] = SKIPPED
            continue
        begin = time.perf_counter()
        summaries[label] = adapt_forecaster(job, forecaster, adaptation)
        summaries[label]["seconds"] = round(time.perf_counter() - begin, 1)
        states[f"adapt {label}"] = DONE
        logger.info("adapt %s: done in %.1f s", label, summaries[label]["seconds"])
        write_json(job.adapt_record, {"forecasters": summaries, **job.provenance()})
    return states


def stage_adapt(job: Job, names: Sequence[str] | None = None) -> dict[str, str]:
    """Adaptation sets, soft counts and zone counts from the training passes.

    Reads the training split, and the validation split for the date check and for the
    counts of the mechanism test. No locked split is read.
    """
    if job.final:
        raise StageError("the stage 'adapt' reads no locked split and is not a final stage")
    adaptation = read_adaptation(job, with_record=True)
    states = {"adaptation sets": DONE}
    states.update(_adapt(job, job.forecasters(names), adaptation))
    return states


def _check_adaptation_sets(job: Job, file: Path, key: Mapping[str, Any]) -> None:
    """Stop if the counts of ``file`` were made from other sets than ``adaptation.json``.

    The date check of a scored split reads the sets of ``adaptation.json``. It covers
    the counts of a file only if the file was made from these same sets.
    """
    if not job.adaptation_record.exists():
        raise StageError("no adaptation sets: run the stage 'adapt' first")
    present = read_json(job.adaptation_record)["adaptation_sha256"]
    if key.get("adaptation_sha256") != present:
        raise StageError(
            f"{file} was made from other adaptation sets than those of "
            f"{job.adaptation_record} (adaptation_sha256 {key.get('adaptation_sha256')} "
            f"against {present}): run the stage 'adapt' again"
        )


def read_adapt(job: Job, forecaster: Forecaster) -> dict[str, Any]:
    """The adaptation file of a forecaster, checked against the present inputs.

    The file must be made from the adaptation sets of ``adaptation.json``, with the
    present model file and the present values of n.
    """
    file = job.adapt_file(forecaster.label)
    if not file.exists():
        raise StageError(f"no adaptation file of {forecaster.label}: run the stage 'adapt' first")
    arrays = _load_npz(file)
    _check_adaptation_sets(job, file, arrays["key"])
    if forecaster.kind != MATRIX and arrays["key"]["model_sha256"] != file_sha256(
        job.model_file(forecaster)
    ):
        raise StageError(f"{file} was made with another model file: run the stage 'adapt' again")
    if arrays["key"]["n_values"] != list(job.controls.n_values):
        raise StageError(f"{file} was made with other numbers of matches")
    return arrays


# ----- scored passes -------------------------------------------------------------------


def scored_passes(job: Job, split: str, locked: bool) -> pd.DataFrame:
    """The Phase 6A sample of ``split`` with the team and the date of each pass.

    The team comes from the pass table, joined on the event id; the join is saved, so a
    locked pass table is read one time (with a row in the access log). Before the passes
    are returned, the adaptation sets are checked against the scored matches.
    """
    sample = destination.read_sample(job.destination, split)
    file = job.teams_file(split)
    if file.exists():
        teams = pd.read_parquet(file)
    else:
        passes = load_passes(
            job.path("passes"), splits=split, allow_locked=job.final, columns=TEAM_COLUMNS
        )
        if locked:
            append_access(job, split, len(passes), file, None)
        teams = sample[["event_id"]].merge(
            passes[["event_id", "team_id", "match_date"]],
            on="event_id",
            how="left",
            validate="one_to_one",
        )
        file.parent.mkdir(parents=True, exist_ok=True)
        teams.to_parquet(file, index=False)
    if len(teams) != len(sample) or (teams["event_id"] != sample["event_id"]).any():
        raise StageError(f"{file} does not belong to the present sample of {split}")
    if teams["team_id"].isna().any():
        raise StageError(f"{int(teams['team_id'].isna().sum())} sampled passes have no team")
    scored = sample.assign(
        team_id=teams["team_id"].to_numpy().astype(np.int64),
        match_date=teams["match_date"].to_numpy(),
    )
    if not job.adaptation_record.exists():
        raise StageError("no adaptation sets: run the stage 'adapt' first")
    sets = read_json(job.adaptation_record)
    largest = str(max(job.controls.n_values))
    adaptation = pd.DataFrame(
        [
            {"team_id": team["team_id"], "match_id": match, "match_date": date}
            for team in sets["teams"]
            for match, date in zip(
                team["adaptation"][largest]["match_ids"],
                team["adaptation"][largest]["match_dates"],
                strict=True,
            )
        ]
    )
    try:
        scouting.check_adaptation(adaptation, scouting.team_matches(scored))
    except scouting.ScoutingError as error:
        raise StageError(f"date check of the split {split}: {error}") from error
    return scored


def team_index(team_ids: np.ndarray, scored: pd.DataFrame) -> np.ndarray:
    """Position of the team of each scored pass in ``team_ids``."""
    teams = scored["team_id"].to_numpy()
    index = np.searchsorted(team_ids, teams)
    if (index >= team_ids.size).any() or (
        team_ids[np.minimum(index, team_ids.size - 1)] != teams
    ).any():
        raise StageError("a scored pass belongs to a team without adaptation matches")
    return index


# ----- forecast ------------------------------------------------------------------------


def _with_mechanism(job: Job, forecaster: Forecaster, split: str) -> bool:
    """The mechanism test is a validation tool: its column exists on that split only."""
    return forecaster.kind != REPLICATE and split == job.controls.validation_split and not job.final


def _read_mechanism(job: Job, forecaster: Forecaster, adapt: Mapping[str, Any]) -> dict[str, Any]:
    file = job.mechanism_file(forecaster.label)
    if not file.exists():
        raise StageError(f"no mechanism file of {forecaster.label}: run the stage 'adapt' first")
    own = _load_npz(file)
    _check_adaptation_sets(job, file, own["key"])
    if own["key"] != adapt["key"] or not np.array_equal(own["team_ids"], adapt["team_ids"]):
        raise StageError(f"{file} does not belong to the adaptation file: run 'adapt' again")
    return own


def model_settings(
    job: Job, forecaster: Forecaster, adapt: Mapping[str, Any], split: str
) -> tuple[list[str], np.ndarray]:
    """The weight settings of a model: column names and weights (J, T, K).

    ``own``: the weights pi of the model for every team. ``step``: the one-step team
    weights for each n and each tau of the long grid (it holds the primary grid).
    ``iter``: the iterated weights where the adaptation file has them. ``self``
    (validation only): weights from the validation passes of the team.
    """
    controls = job.controls
    prior = adapt["prior"]
    n_teams = adapt["team_ids"].size
    columns, weights = [OWN], [np.tile(prior, (n_teams, 1))]
    for i, n in enumerate(controls.n_values):
        for tau in controls.tau_long:
            columns.append(column(STEP, n, tau))
            weights.append(
                scouting.shrunk_weights(adapt["counts"][i], adapt["n_passes"][i], prior, tau)
            )
    if "iterated" in adapt:
        for i, n in enumerate(controls.n_values):
            for j, tau in enumerate(controls.tau_long):
                columns.append(column(ITERATED, n, tau))
                weights.append(adapt["iterated"][i, :, j, :])
    if _with_mechanism(job, forecaster, split):
        own = _read_mechanism(job, forecaster, adapt)
        columns.append(column(SELF, tau=controls.mechanism_tau))
        weights.append(
            scouting.shrunk_weights(own["counts"], own["n_passes"], prior, controls.mechanism_tau)
        )
    return columns, np.stack(weights)


def global_matrix(job: Job) -> np.ndarray:
    """The global transition matrix of SPEC section 7.1 with the alpha of the config."""
    baselines = load_baselines(job.path("baselines"))
    alpha = job.controls.transition_alpha
    if baselines.alpha != alpha:
        raise StageError(
            f"the global matrix of Phase 6A has alpha = {baselines.alpha:g}, and the team "
            f"matrix is specified with alpha = {alpha:g}"
        )
    return baselines.transition.matrix


def matrix_losses(
    job: Job, forecaster: Forecaster, adapt: Mapping[str, Any], scored: pd.DataFrame, split: str
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Per-pass log-loss of the global matrix and of the team matrix for each n and tau."""
    controls = job.controls
    start = scored["start_zone"].to_numpy()
    end = scored["end_zone"].to_numpy()
    team = team_index(adapt["team_ids"], scored)
    global_rows = global_matrix(job)[start]
    columns, forecasts = [OWN], [global_rows]
    for i, n in enumerate(controls.n_values):
        count_rows = adapt["counts"][i][team, start]
        for tau in controls.tau_long:
            columns.append(column(STEP, n, tau))
            forecasts.append(scouting.shrunk_transition_rows(count_rows, global_rows, tau))
    if _with_mechanism(job, forecaster, split):
        own = _read_mechanism(job, forecaster, adapt)
        columns.append(column(SELF, tau=controls.mechanism_tau))
        forecasts.append(
            scouting.shrunk_transition_rows(
                own["counts"][team, start], global_rows, controls.mechanism_tau
            )
        )
    scores = [scouting.floored_log_loss(table, end, controls.floor) for table in forecasts]
    return (
        columns,
        np.column_stack([loss for loss, _ in scores]),
        np.column_stack([below for _, below in scores]),
    )


def model_losses(
    job: Job, forecaster: Forecaster, adapt: Mapping[str, Any], scored: pd.DataFrame, split: str
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Per-pass log-loss of a model under every weight setting."""
    model = model_from_json(job.model_file(forecaster).read_text())
    if not np.array_equal(model.weights, adapt["prior"]):
        raise StageError(f"the adaptation file of {forecaster.label} has other model weights")
    columns, weights = model_settings(job, forecaster, adapt, split)
    zones = job.zone_controls
    result = scouting.zone_log_loss(
        model,
        scored[["s_x", "s_y"]].to_numpy(dtype=float),
        scored["end_zone"].to_numpy(),
        weights,
        team_index(adapt["team_ids"], scored),
        floor=job.controls.floor,
        n_panel=zones.panel_nodes,
        chunk_rows=zones.chunk_rows,
        n_jobs=job.jobs,
        progress=lambda done, total: logger.info("  %d of %d passes", done, total),
    )
    return columns, result.log_loss, result.below_floor


def phase6a_check(job: Job, forecaster: Forecaster, split: str, own: float) -> dict[str, Any]:
    """The n = 0 log-loss against the stored value of Phase 6A on the same sample."""
    if forecaster.kind == REPLICATE:
        return {"ok": True, "note": "a second fit has no Phase 6A value"}
    name = destination.TRANSITION if forecaster.kind == MATRIX else forecaster.name
    file = job.destination.summary_file(name, split)
    if not file.exists():
        return {"ok": False, "file": job.shown(file), "problem": "no Phase 6A summary"}
    stored = float(read_json(file)["log_loss"])
    return {
        "file": job.shown(file),
        "log_loss": stored,
        "difference": own - stored,
        "tolerance": job.controls.phase6a_tolerance,
        "ok": abs(own - stored) <= job.controls.phase6a_tolerance,
    }


def forecast_key(
    job: Job, forecaster: Forecaster, adapt: Mapping[str, Any], scored: pd.DataFrame, split: str
) -> dict[str, Any]:
    """What a per-pass file depends on: the sample, the adaptation and the settings."""
    controls = job.controls
    return {
        "forecaster": forecaster.label,
        "split": split,
        "event_ids_sha256": ids_sha256(scored["event_id"]),
        "adapt_key_sha256": _sha256(adapt["key"]),
        "tau_long": list(controls.tau_long),
        "mechanism_tau": controls.mechanism_tau
        if _with_mechanism(job, forecaster, split)
        else None,
        "floor": controls.floor,
        "transition_alpha": controls.transition_alpha if forecaster.kind == MATRIX else None,
        "panel_nodes": None if forecaster.kind == MATRIX else job.zone_controls.panel_nodes,
    }


COLUMN_NOTES: dict[str, str] = {
    OWN: "n = 0: the forecaster as fitted, without team data",
    STEP: "one-step team weights (or the team matrix) from the n latest training matches "
    "of the team, shrunk with tau",
    ITERATED: "iterated team weights from the same matches (supplement)",
    SELF: "mechanism test: weights (or the team matrix) learned from the scored matches "
    "themselves, shrunk with tau. A check of the method, never a result",
}


def column_notes(columns: Sequence[str]) -> dict[str, str]:
    """What the kinds of per-pass columns in ``columns`` hold, for the run record."""
    kinds = dict.fromkeys(name.split("__")[0] for name in columns)
    return {kind: COLUMN_NOTES[kind] for kind in kinds}


def forecast_one(
    job: Job, forecaster: Forecaster, scored: pd.DataFrame, split: str, locked: bool
) -> str:
    """Write the per-pass file and the record of one forecaster; the state of the task."""
    label = forecaster.label
    out, record_file = job.loss_file(label, split), job.forecast_record(label, split)
    model_file = None if forecaster.kind == MATRIX else job.model_file(forecaster)
    if model_file is not None and not model_file.exists():
        logger.warning("%s: no model file %s", label, model_file)
        return MISSING
    adapt = read_adapt(job, forecaster)
    key = forecast_key(job, forecaster, adapt, scored, split)
    if out.exists() and record_file.exists():
        record = read_json(record_file)
        if record.get("key") != key:
            raise StageError(
                f"{out} was made with other inputs or settings ({record_file}); remove both "
                "to compute it again"
            )
        # A record written before the notes existed gets them; nothing else changes.
        notes = column_notes(list(record["log_loss"]))
        if record.get("column_notes") != notes:
            before = list(record).index("log_loss") + 1
            fields = [(k, v) for k, v in record.items() if k != "column_notes"]
            write_json(
                record_file, dict([*fields[:before], ("column_notes", notes), *fields[before:]])
            )
        # A kept forecast keeps the result of its check against Phase 6A.
        return SKIPPED if record["phase6a"]["ok"] else FAILED
    if locked:
        if out.exists() or job.shown(out) in logged_outputs(job.path("access_log"), split):
            raise StageError(
                f"refused: the forecast {out} of the locked split is in the access log or "
                "has no record; a locked forecast is computed one time"
            )
        # The access is logged before any forecast of the locked split is computed.
        append_access(job, split, len(scored), out, model_file)
    logger.info("%s on %d passes of %s", label, len(scored), split)
    begin = time.perf_counter()
    losses = matrix_losses if forecaster.kind == MATRIX else model_losses
    columns, loss, below = losses(job, forecaster, adapt, scored, split)
    frame = pd.concat(
        [scored[ID_COLUMNS].reset_index(drop=True), pd.DataFrame(loss, columns=columns)], axis=1
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    partial = out.with_name(out.stem + ".partial.parquet")
    frame.to_parquet(partial, index=False)
    os.replace(partial, out)
    means = {name: float(value) for name, value in zip(columns, loss.mean(axis=0), strict=True)}
    check = phase6a_check(job, forecaster, split, means[OWN])
    write_json(
        record_file,
        {
            "forecaster": forecaster.name,
            "label": label,
            "kind": forecaster.kind,
            "fit": forecaster.fit,
            "family": forecaster.family,
            "n_components": forecaster.K,
            "budget": forecaster.budget,
            "split": split,
            "n": int(len(scored)),
            "n_matches": int(scored["match_id"].nunique()),
            "n_teams": int(scored["team_id"].nunique()),
            "key": key,
            "log_loss": means,
            "column_notes": column_notes(columns),
            "n_below_floor": {
                name: int(count) for name, count in zip(columns, below.sum(axis=0), strict=True)
            },
            "phase6a": check,
            "model_file": None if model_file is None else job.shown(model_file),
            "model_sha256": None if model_file is None else file_sha256(model_file),
            "values_file": job.shown(out),
            "seconds": round(time.perf_counter() - begin, 1),
            **job.provenance(),
        },
    )
    logger.info(
        "%s on %s: n = 0 log-loss %.6f, against Phase 6A %s, %.1f s",
        label,
        split,
        means[OWN],
        check.get("difference"),
        time.perf_counter() - begin,
    )
    return DONE if check["ok"] else FAILED


def _forecast(job: Job, split: str, forecasters: Sequence[Forecaster]) -> dict[str, str]:
    locked = open_split(job, split)
    scored = scored_passes(job, split, locked)
    return {
        f"forecast {forecaster.label}": forecast_one(job, forecaster, scored, split, locked)
        for forecaster in forecasters
    }


def stage_forecast(job: Job, split: str, names: Sequence[str] | None = None) -> dict[str, str]:
    """Per-pass zone log-loss of every forecaster, n and tau on the sample of ``split``.

    A finished forecast of the same inputs is kept. The n = 0 column of each main model
    must give the Phase 6A log-loss again, else the task has the state "check failed".
    """
    return _forecast(job, split, job.forecasters(names))


def stage_replicate(job: Job) -> dict[str, str]:
    """The second-seed fits on the validation sample: adaptation, then the forecast."""
    if job.final:
        raise StageError("the seed sensitivity is a validation stage")
    states = _adapt(job, job.replicates(), read_adaptation(job))
    bad = problems(states)
    if bad:
        return states
    states.update(_forecast(job, job.controls.validation_split, job.replicates()))
    return states


# ----- reading the per-pass files ------------------------------------------------------


@dataclass(frozen=True)
class Scored:
    """Per-pass log-loss of several forecasters on the same passes.

    ``ids``: the id columns of the passes. ``values[label]``: one column per weight
    setting. ``records[label]``: the record of the forecast.
    """

    split: str
    ids: pd.DataFrame
    values: dict[str, pd.DataFrame]
    records: dict[str, dict[str, Any]]


def load_scored(job: Job, split: str, forecasters: Sequence[Forecaster]) -> Scored:
    """Read the per-pass files of the forecasters; they must hold the same passes."""
    open_split(job, split)
    ids, values, records = None, {}, {}
    for forecaster in forecasters:
        label = forecaster.label
        file, record_file = job.loss_file(label, split), job.forecast_record(label, split)
        if not (file.exists() and record_file.exists()):
            raise StageError(f"no forecast of {label} on {split}: run the stage 'forecast' first")
        frame = pd.read_parquet(file)
        if ids is None:
            ids = frame[ID_COLUMNS]
        elif not frame[ID_COLUMNS].equals(ids):
            raise StageError(f"{file} holds other passes than the forecasts before it")
        values[label] = frame.drop(columns=ID_COLUMNS)
        records[label] = read_json(record_file)
    if ids is None:
        raise StageError("no forecaster was given")
    return Scored(split, ids, values, records)


# ----- tau -----------------------------------------------------------------------------


def choose_taus(job: Job, values: pd.DataFrame) -> dict[str, Any]:
    """The tau of each n on both grids, for each kind of adapted column of ``values``.

    Returns ``{kind: {n: {"primary": tau, "long": tau, "log_loss": {tau: mean}}}}``.
    Rule of SPEC 7.4: the lowest log-loss of the grid; a tie goes to the larger tau.
    """
    controls = job.controls
    chosen: dict[str, Any] = {}
    for kind in (STEP, ITERATED):
        if column(kind, controls.n_values[0], controls.tau_long[0]) not in values:
            continue
        chosen[kind] = {}
        for n in controls.n_values:
            losses = {tau: float(values[column(kind, n, tau)].mean()) for tau in controls.tau_long}
            entry: dict[str, Any] = {}
            for grid in (PRIMARY, LONG):
                entry[grid] = scouting.choose_tau(losses, controls.grid(grid))
                # A choice on the edge of the grid says that the grid may be too short.
                entry[f"{grid}_on_edge"] = entry[grid] in (
                    min(controls.grid(grid)),
                    max(controls.grid(grid)),
                )
            entry["log_loss"] = {tau_key(tau): loss for tau, loss in losses.items()}
            chosen[kind][str(n)] = entry
    return chosen


def write_team_weights(job: Job, forecaster: Forecaster, chosen: Mapping[str, Any]) -> list[Path]:
    """One file per n: the one-step weights of each team with the chosen primary tau."""
    adapt = read_adapt(job, forecaster)
    files = []
    for i, n in enumerate(job.controls.n_values):
        tau = float(chosen[STEP][str(n)][PRIMARY])
        weights = scouting.shrunk_weights(
            adapt["counts"][i], adapt["n_passes"][i], adapt["prior"], tau
        )
        table = pd.DataFrame(
            {"team_id": adapt["team_ids"], "n_passes": adapt["n_passes"][i], "tau": tau}
        )
        table = pd.concat(
            [table, pd.DataFrame(weights, columns=[f"w{k}" for k in range(weights.shape[1])])],
            axis=1,
        )
        file = job.weights_file(forecaster.label, n)
        file.parent.mkdir(parents=True, exist_ok=True)
        table.to_csv(file, index=False)
        files.append(file)
    return files


def stage_choose_tau(job: Job) -> dict[str, str]:
    """Choose tau on the validation split and write ``tau.json`` and the team weights."""
    controls = job.controls
    split = controls.validation_split
    if job.final:
        raise StageError("tau is chosen on the validation split, never in a final run")
    forecasters = job.forecasters()
    scored = load_scored(job, split, forecasters)
    chosen = {f.label: choose_taus(job, scored.values[f.label]) for f in forecasters}
    write_json(
        job.tau_file,
        {
            "split": split,
            "n": int(len(scored.ids)),
            "rule": "for each forecaster and n: the tau of the grid with the lowest zone "
            "log-loss on the validation sample; equal log-losses go to the larger tau",
            "grids": {PRIMARY: list(controls.tau_primary), LONG: list(controls.tau_long)},
            "n_values": list(controls.n_values),
            "log_loss_n0": {
                f.label: float(scored.values[f.label][OWN].mean()) for f in forecasters
            },
            "chosen": chosen,
            "event_ids_sha256": ids_sha256(scored.ids["event_id"]),
            **job.provenance(),
        },
    )
    states = {job.shown(job.tau_file): DONE}
    for forecaster in job.models():
        for file in write_team_weights(job, forecaster, chosen[forecaster.label]):
            states[job.shown(file)] = DONE
    return states


def read_taus(job: Job) -> dict[str, Any]:
    """The record of the stage ``choose-tau``, checked against the grids of the config."""
    if not job.tau_file.exists():
        raise StageError("no chosen tau: run the stage 'choose-tau' on the validation split")
    record = read_json(job.tau_file)
    controls = job.controls
    same = (
        record["split"] == controls.validation_split
        and record["grids"] == {PRIMARY: list(controls.tau_primary), LONG: list(controls.tau_long)}
        and record["n_values"] == list(controls.n_values)
    )
    if not same:
        raise StageError(f"{job.tau_file} was made with other grids: run 'choose-tau' again")
    return record


# ----- final ---------------------------------------------------------------------------


def stage_final(
    job: Job, *, script: Path | None = None, code_repo: Path | None = None
) -> dict[str, str]:
    """The locked split, one time: forecasts, tables and the figure.

    Before the split is read: ``job.repo`` is the repository of the running code, the
    code is its last commit, no final scoring was done before, and the adaptation files
    and the tau of the validation split exist. Nothing is chosen here: every tau comes
    from ``tau.json``. The mechanism test and the seed sensitivity are validation tools
    and are not run.

    ``code_repo`` is for tests that run this code on a toy project.
    """
    # Imported here: the stages before this one need neither the lock of the running
    # code, nor tables, nor figures.
    from cylmix.decision.scouting_figures import stage_figures
    from cylmix.decision.scouting_tables import stage_metrics
    from cylmix.decision.xpass_eval import check_running_code

    split = job.controls.final_split
    started = datetime.now(UTC).isoformat(timespec="seconds")
    if not job.final:
        raise StageError("the final scoring needs a job with final = True")
    check_running_code(job, script, code_repo)
    open_split(job, split)
    done_file = job.results_dir(split) / FINAL_RECORD
    if done_file.exists():
        raise StageError(f"refused: the final scoring of {split} was done ({done_file})")
    read_taus(job)
    for forecaster in job.forecasters():
        read_adapt(job, forecaster)
    states = stage_forecast(job, split)
    bad = problems(states)
    if bad:
        raise StageError("the final scoring is not complete: " + " | ".join(bad))
    states.update({job.shown(file): "written" for file in stage_metrics(job, split)})
    states.update({job.shown(file): "written" for file in stage_figures(job, split)})
    write_json(
        done_file,
        {
            "split": split,
            "states": states,
            "tau_file": job.shown(job.tau_file),
            "tau_sha256": file_sha256(job.tau_file),
            "started_utc": started,
            "finished_utc": datetime.now(UTC).isoformat(timespec="seconds"),
            "git_commit": git_state(job.repo)["git_commit"],
            **job.provenance(),
        },
    )
    return states


def problems(states: Mapping[str, str]) -> list[str]:
    """The tasks of a stage that did not end well, as text lines."""
    return [f"{name}: {state}" for name, state in states.items() if state in (MISSING, FAILED)]
