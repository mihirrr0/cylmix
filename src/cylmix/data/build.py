"""Build the pass table and the action table of SPEC section 2.

Steps, in this fixed order:

1. Read the match lists and assign the split of each match (``split.py``).
2. Parse all events of type "Pass", "Carry" and "Shot" (``parse.py``).
3. Count all values of ``pass.type`` and ``pass.outcome``. Stop if a value is not in the
   lists of SPEC section 2.
4. Filter A: drop set-piece passes (Corner, Free Kick, Goal Kick, Throw-in, Kick Off).
5. Filter B: drop passes with outcome Unknown or Injury Clearance.
6. Measure the grid step h of the recorded coordinates for each competition.
7. Add U(-h/2, +h/2) noise to the 4 coordinates, clip to the pitch, convert to metres,
   compute r, ell = log r and theta.
8. Filter C: drop passes with r < 1.0 m.

Output files in ``data/processed/``:

``passes.parquet``
    One row per open-play pass that passes filters A to C. ``sb_*`` columns hold the
    StatsBomb values exactly as recorded (no noise). ``s_x, s_y, e_x, e_y, r, ell, theta``
    are the model variables in metres, after noise and clipping. ``completed`` is 1 if
    ``pass.outcome`` is absent, else 0 (Incomplete, Out, Pass Offside).

``actions.parquet``
    All passes (also set pieces and the passes dropped by filters B and C), all carries
    and all shots, for the expected-threat surface. No noise is added: the surface is
    made of zones, and the table joins to ``passes.parquet`` by ``event_id``.
    ``success`` is: pass, ``pass.outcome`` absent; carry, always true; shot, the shot is
    a goal. ``goal`` is true only for a shot with outcome "Goal". ``start_*_m`` and
    ``end_*_m`` are the recorded points in metres, clipped to the pitch (a few recorded
    points lie up to one unit outside it). A shot end point is the place where the shot
    stopped or left the pitch, without its height.

``splits.json``
    match_id -> split, see ``split.splits_document``.

Rows are sorted by (competition_id, match_id, event_index), and nothing in the files
depends on the time of the build, so two runs give byte-identical files.

Statistics of validation, test or external rows are never used to set a value in these
files, with one exception that cannot be avoided: the grid step of an external
competition is measured on its own matches. It is a property of the recording format and
is applied only to that competition.
"""

import hashlib
import json
import logging
import platform
import subprocess
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.parquet as pq
from joblib import Parallel, delayed

from cylmix.config import competitions
from cylmix.data.coordinates import Pitch, clip_to_pitch, length_and_direction, to_metres
from cylmix.data.dequantize import STREAM_NAME, dequantize, measure_grid_step
from cylmix.data.download import events_source, local_path
from cylmix.data.parse import PASS, parse_match_file, read_matches
from cylmix.data.split import EXTERNAL, SPLITS, TRAIN, assign_splits, splits_document

logger = logging.getLogger(__name__)

# Values of pass.type and pass.outcome listed in SPEC section 2.
OPEN_PLAY_TYPES: tuple[str, ...] = ("Recovery", "Interception")
SET_PIECE_TYPES: tuple[str, ...] = ("Corner", "Free Kick", "Goal Kick", "Throw-in", "Kick Off")
FAILED_OUTCOMES: tuple[str, ...] = ("Incomplete", "Out", "Pass Offside")
DROPPED_OUTCOMES: tuple[str, ...] = ("Unknown", "Injury Clearance")
ABSENT = "(absent)"

RAW_COORDINATES: list[str] = ["sb_start_x", "sb_start_y", "sb_end_x", "sb_end_y"]
MODEL_COLUMNS: list[str] = ["s_x", "s_y", "e_x", "e_y", "r", "ell", "theta"]
SORT_COLUMNS: list[str] = ["competition_id", "match_id", "event_index"]

PASS_TABLE_COLUMNS: list[str] = [
    "event_id",
    "match_id",
    "competition_id",
    "season_id",
    "team_id",
    "opponent_id",
    "player_id",
    "position",
    "match_date",
    "period",
    "minute",
    "second",
    "possession",
    "possession_team_id",
    "event_index",
    "pass_type",
    "outcome",
    "completed",
    "height",
    "body_part",
    "under_pressure",
    *RAW_COORDINATES,
    "sb_length",
    "sb_angle",
    *MODEL_COLUMNS,
    "split",
]

ACTION_TABLE_COLUMNS: list[str] = [
    "event_id",
    "match_id",
    "competition_id",
    "season_id",
    "team_id",
    "event_index",
    "period",
    "action_type",
    "pass_type",
    *RAW_COORDINATES,
    "start_x_m",
    "start_y_m",
    "end_x_m",
    "end_y_m",
    "success",
    "goal",
    "split",
]

FILTER_SET_PIECE = "A: set-piece pass (Corner, Free Kick, Goal Kick, Throw-in, Kick Off)"
FILTER_OUTCOME = "B: outcome Unknown or Injury Clearance"
FILTER_SHORT = "C: length below {minimum} m after dequantization"


class BuildError(RuntimeError):
    """The data do not agree with SPEC section 2. The build stops and nothing is written."""


def sha256_of_file(path: Path) -> str:
    """SHA-256 of the bytes of a file."""
    digest = hashlib.sha256()
    with path.open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            digest.update(block)
    return digest.hexdigest()


def _parse_checked(raw_dir: Path, match_id: int, sha256: str) -> tuple[pd.DataFrame, pd.DataFrame]:
    return parse_match_file(raw_dir, match_id, expected_sha256=sha256)


def parse_all(
    matches: pd.DataFrame, raw_dir: Path, manifest: dict[str, Any], n_jobs: int
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Parse the event files of all matches. The content of each file is checked against
    the SHA-256 in the download manifest."""
    sha256 = {entry["path"]: entry["sha256"] for entry in manifest["files"]}
    jobs = []
    for match_id in matches["match_id"]:
        path = local_path(events_source(int(match_id)))
        if path not in sha256:
            raise BuildError(f"match {match_id} has no event file in the manifest")
        jobs.append(delayed(_parse_checked)(raw_dir, int(match_id), sha256[path]))
    results = Parallel(n_jobs=n_jobs)(jobs)
    passes = pd.concat([r[0] for r in results], ignore_index=True)
    others = pd.concat([r[1] for r in results], ignore_index=True)
    return passes, others


def _by_competition(frame: pd.DataFrame, names: dict[int, str]) -> dict[str, int]:
    """Row count per competition name, with 0 for a competition without rows."""
    counts = frame["competition_id"].value_counts()
    return {name: int(counts.get(competition_id, 0)) for competition_id, name in names.items()}


def value_counts(frame: pd.DataFrame, column: str, names: dict[int, str]) -> dict[str, dict]:
    """Count of each value of ``column`` per competition. An absent value is "(absent)"."""
    values = frame[column].astype(object).where(frame[column].notna(), ABSENT)
    table = pd.crosstab(values, frame["competition_id"])
    return {
        str(value): {
            name: int(row.get(competition_id, 0)) for competition_id, name in names.items()
        }
        for value, row in table.iterrows()
    }


def check_known_values(type_counts: dict[str, dict], outcome_counts: dict[str, dict]) -> None:
    """Stop if a value of pass.type or pass.outcome is not listed in SPEC section 2."""
    known_types = {ABSENT, *OPEN_PLAY_TYPES, *SET_PIECE_TYPES}
    known_outcomes = {ABSENT, *FAILED_OUTCOMES, *DROPPED_OUTCOMES}
    unknown_types = sorted(set(type_counts) - known_types)
    unknown_outcomes = sorted(set(outcome_counts) - known_outcomes)
    if unknown_types or unknown_outcomes:
        raise BuildError(
            f"values outside SPEC section 2: pass.type {unknown_types}, "
            f"pass.outcome {unknown_outcomes}"
        )


def measure_grid_steps(
    passes: pd.DataFrame, matches: pd.DataFrame, names: dict[int, str]
) -> tuple[dict[int, float], dict[str, Any]]:
    """Grid step h of each competition, in StatsBomb units, and a report.

    For a core competition h is measured on the training matches only. For an external
    competition it is measured on its own matches. The 4 coordinates (start x, start y,
    end x, end y) are measured one by one, for the competition and for each match that is
    used. The build stops if these steps are not all equal, because SPEC section 2 has one
    step per competition.

    The report also holds the number of matches per step over all matches of a core
    competition. That part is a check of the recording format for the build log. It is
    never used to set h.
    """
    per_match = passes.groupby("match_id", sort=True)[RAW_COORDINATES].agg(
        lambda values: measure_grid_step(values.to_numpy())[0]
    )
    steps: dict[int, float] = {}
    report: dict[str, Any] = {}
    for competition_id, name in names.items():
        of_competition = matches.loc[matches["competition_id"] == competition_id]
        external = (of_competition["split"] == EXTERNAL).all()
        used_ids = (
            of_competition["match_id"]
            if external
            else (of_competition.loc[of_competition["split"] == TRAIN, "match_id"])
        )
        used = passes[passes["match_id"].isin(used_ids)]
        measured = {c: measure_grid_step(used[c].to_numpy()) for c in RAW_COORDINATES}
        steps_found = {step for step, _ in measured.values()}
        match_steps = per_match.loc[per_match.index.isin(used_ids), RAW_COORDINATES]
        steps_found |= set(np.unique(match_steps.to_numpy()))
        all_matches = per_match.loc[per_match.index.isin(of_competition["match_id"])]
        report[name] = {
            "measured_on": "own matches" if external else "training matches",
            "n_matches_used": int(len(used_ids)),
            "n_passes_used": int(len(used)),
            "step": {c: measured[c][0] for c in RAW_COORDINATES},
            "share_on_grid": {c: measured[c][1] for c in RAW_COORDINATES},
            "recorded_min": {c: float(used[c].min()) for c in RAW_COORDINATES},
            "recorded_max": {c: float(used[c].max()) for c in RAW_COORDINATES},
            "matches_per_step_used": _matches_per_step(match_steps),
            "matches_per_step_all_splits": _matches_per_step(all_matches[RAW_COORDINATES]),
        }
        if len(steps_found) != 1 or not np.isfinite(next(iter(steps_found))):
            raise BuildError(f"{name}: no single grid step, found {report[name]}")
        steps[competition_id] = float(next(iter(steps_found)))
        check = {
            s for column in report[name]["matches_per_step_all_splits"].values() for s in column
        }
        if check != {str(steps[competition_id])}:
            logger.warning("%s: matches outside training have another grid step", name)
    return steps, report


def _matches_per_step(match_steps: pd.DataFrame) -> dict[str, dict[str, int]]:
    """Number of matches per measured step, for each of the 4 coordinates."""
    return {
        column: {str(step): int(n) for step, n in match_steps[column].value_counts().items()}
        for column in match_steps.columns
    }


def add_model_columns(
    passes: pd.DataFrame, step: np.ndarray, master_seed: int, pitch: Pitch
) -> tuple[pd.DataFrame, np.ndarray]:
    """Add s_x, s_y, e_x, e_y, r, ell and theta (SPEC section 2).

    Noise U(-h/2, +h/2) on the 4 recorded coordinates, then clip to [0, 120] x [0, 80],
    then metres, then length and direction. ``passes`` must be sorted by match and event
    index, because row i of a match gets the i-th noise draw of that match.

    Also returns a boolean array (n, 4): which coordinates were changed by the clip.
    """
    raw = passes[RAW_COORDINATES].to_numpy(dtype=float)
    noisy = dequantize(raw, passes["match_id"].to_numpy(), step, master_seed)
    start_x, start_y = clip_to_pitch(noisy[:, 0], noisy[:, 1], pitch)
    end_x, end_y = clip_to_pitch(noisy[:, 2], noisy[:, 3], pitch)
    clipped = np.column_stack([start_x, start_y, end_x, end_y]) != noisy
    s_x, s_y = to_metres(start_x, start_y, pitch)
    e_x, e_y = to_metres(end_x, end_y, pitch)
    r, ell, theta = length_and_direction(s_x, s_y, e_x, e_y)
    out = passes.assign(s_x=s_x, s_y=s_y, e_x=e_x, e_y=e_y, r=r, ell=ell, theta=theta)
    return out, clipped


def build_actions(
    all_passes: pd.DataFrame, others: pd.DataFrame, matches: pd.DataFrame, pitch: Pitch
) -> pd.DataFrame:
    """Table of all passes, carries and shots (see the module docstring for the flags)."""
    passes = all_passes[["event_id", "match_id", "team_id", "event_index", "period", "pass_type"]]
    passes = passes.assign(
        action_type=PASS,
        success=all_passes["outcome"].isna().to_numpy(),
        goal=False,
        **{c: all_passes[c] for c in RAW_COORDINATES},
    )
    others = others.assign(
        pass_type=pd.Series(pd.NA, index=others.index, dtype="str"),
        success=np.where(others["action_type"] == "Carry", True, others["goal"]),
    )
    actions = pd.concat([passes, others], ignore_index=True)
    if actions[RAW_COORDINATES].isna().any().any():
        raise BuildError("an action has no start or end location")
    start_x, start_y = to_metres(
        *clip_to_pitch(actions["sb_start_x"], actions["sb_start_y"], pitch)
    )
    end_x, end_y = to_metres(*clip_to_pitch(actions["sb_end_x"], actions["sb_end_y"], pitch))
    actions = actions.assign(start_x_m=start_x, start_y_m=start_y, end_x_m=end_x, end_y_m=end_y)
    actions = actions.merge(
        matches[["match_id", "competition_id", "season_id", "split"]],
        on="match_id",
        how="left",
        validate="many_to_one",
    )
    actions = actions.astype({"success": "bool", "goal": "bool", "action_type": "str"})
    return actions.sort_values(SORT_COLUMNS, kind="stable", ignore_index=True)[ACTION_TABLE_COLUMNS]


def write_parquet(frame: pd.DataFrame, path: Path) -> str:
    """Write a table and return the SHA-256 of the file. No time stamp goes into the file."""
    path.parent.mkdir(parents=True, exist_ok=True)
    table = pa.Table.from_pandas(frame, preserve_index=False)
    pq.write_table(table, path, compression="zstd")
    return sha256_of_file(path)


def _git(*arguments: str) -> str:
    try:
        result = subprocess.run(
            ["git", *arguments],
            cwd=Path(__file__).resolve().parent,
            capture_output=True,
            text=True,
            check=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return "unknown"
    return result.stdout.strip()


def _range_outside(values: np.ndarray, upper: float) -> list[float] | None:
    """Smallest and largest recorded value outside [0, upper], or None if there is none."""
    outside = values[(values < 0) | (values > upper)]
    return [float(outside.min()), float(outside.max())] if outside.size else None


def _counts_by_competition_and_split(frame: pd.DataFrame, names: dict[int, str]) -> dict[str, dict]:
    """Row count per competition name and split, with 0 where there are no rows."""
    counts = frame.groupby(["competition_id", "split"]).size()
    return {
        name: {split: int(counts.get((competition_id, split), 0)) for split in SPLITS}
        for competition_id, name in names.items()
    }


def build_dataset(
    config: dict[str, Any],
    config_path: Path,
    raw_dir: Path,
    processed_dir: Path,
    n_jobs: int = -1,
) -> dict[str, Any]:
    """Run the build, write the three files and return the summary of the build.

    The summary holds counts for all splits (matches, rows, filters, values of pass.type
    and pass.outcome) and properties of the recording format (grid step, range of the
    recorded values, clipped points). It holds no other statistic of the data.
    """
    master_seed = int(config["master_seed"])
    pitch = Pitch.from_config(config)
    minimum_length = float(config["min_pass_length_m"])
    fractions = (config["split"]["train_fraction"], config["split"]["val_fraction"])
    names = {c["competition_id"]: c["name"] for c in competitions(config)}

    manifest = json.loads((raw_dir / "manifest.json").read_text(encoding="utf-8"))
    if manifest["commit"] != config["data_source"]["commit"]:
        raise BuildError("the raw files were not downloaded from the commit in the config")

    # 1. Matches and split.
    matches = read_matches(config, raw_dir)
    matches["split"] = assign_splits(matches, *fractions)
    core = matches[matches["group"] == "core"]
    core_counts = {s: int((core["split"] == s).sum()) for s in ("train", "val", "test")}
    if core_counts != config["split"]["expected_matches"]:
        raise BuildError(f"core split {core_counts} is not the expected split")
    logger.info("matches: %d, core split %s", len(matches), core_counts)

    # 2. Parse.
    all_passes, others = parse_all(matches, raw_dir, manifest, n_jobs)
    match_columns = ["match_id", "competition_id", "season_id", "match_date", "split"]
    all_passes = all_passes.merge(
        matches[[*match_columns, "home_team_id", "away_team_id"]],
        on="match_id",
        how="left",
        validate="many_to_one",
    )
    all_passes = all_passes.sort_values(SORT_COLUMNS, kind="stable", ignore_index=True)
    if set(all_passes["match_id"]) != set(matches["match_id"]):
        raise BuildError("a match has no pass")
    event_ids = pd.concat([all_passes["event_id"], others["event_id"]])
    if event_ids.duplicated().any():
        raise BuildError("event ids are not unique")
    logger.info("parsed %d passes, %d carries and shots", len(all_passes), len(others))

    # 3. Observed values.
    type_counts = value_counts(all_passes, "pass_type", names)
    outcome_counts = value_counts(all_passes, "outcome", names)
    check_known_values(type_counts, outcome_counts)
    train_events = all_passes[all_passes["split"] == TRAIN]
    type_counts_train = value_counts(train_events, "pass_type", names)
    outcome_counts_train = value_counts(train_events, "outcome", names)

    # 4. and 5. Filters A and B.
    filters: list[dict[str, Any]] = []
    n_pass_events = _by_competition(all_passes, names)

    def apply(frame: pd.DataFrame, keep: pd.Series | np.ndarray, label: str) -> pd.DataFrame:
        kept = frame[keep]
        filters.append(
            {
                "filter": label,
                "removed": _by_competition(frame[~keep], names),
                "remaining": _by_competition(kept, names),
            }
        )
        logger.info("filter %s: removed %d, %d remain", label, len(frame) - len(kept), len(kept))
        return kept

    passes = apply(all_passes, ~all_passes["pass_type"].isin(SET_PIECE_TYPES), FILTER_SET_PIECE)
    passes = apply(passes, ~passes["outcome"].isin(DROPPED_OUTCOMES), FILTER_OUTCOME)
    required = [*RAW_COORDINATES, "sb_length", "sb_angle", "team_id", "period", "possession"]
    missing = passes[required].isna().sum()
    if missing.any():
        raise BuildError(f"missing values in required columns: {missing[missing > 0].to_dict()}")

    # 6. Grid step.
    steps, grid_report = measure_grid_steps(passes, matches, names)
    logger.info("grid step per competition: %s", {names[c]: h for c, h in steps.items()})

    # 7. Model variables.
    step_per_row = passes["competition_id"].map(steps).to_numpy(dtype=float)
    passes, clipped = add_model_columns(passes, step_per_row, master_seed, pitch)
    outside = ~(
        passes["sb_start_x"].between(0, pitch.statsbomb_x_max)
        & passes["sb_end_x"].between(0, pitch.statsbomb_x_max)
        & passes["sb_start_y"].between(0, pitch.statsbomb_y_max)
        & passes["sb_end_y"].between(0, pitch.statsbomb_y_max)
    )
    recorded_x = passes[["sb_start_x", "sb_end_x"]].to_numpy().ravel()
    recorded_y = passes[["sb_start_y", "sb_end_y"]].to_numpy().ravel()
    clip_report = {
        "recorded_outside_x": _range_outside(recorded_x, pitch.statsbomb_x_max),
        "recorded_outside_y": _range_outside(recorded_y, pitch.statsbomb_y_max),
        "passes_recorded_outside_pitch": _by_competition(passes[outside], names),
        "passes_with_a_clipped_coordinate": _by_competition(passes[clipped.any(axis=1)], names),
        "clipped_coordinates": int(clipped.sum()),
    }

    # 8. Filter C.
    passes = apply(
        passes, passes["r"] >= minimum_length, FILTER_SHORT.format(minimum=minimum_length)
    )

    is_home = passes["team_id"] == passes["home_team_id"]
    if not (is_home | (passes["team_id"] == passes["away_team_id"])).all():
        raise BuildError("a pass is by a team that does not play in the match")
    passes = passes.assign(
        opponent_id=np.where(is_home, passes["away_team_id"], passes["home_team_id"]),
        completed=passes["outcome"].isna().astype("int8"),
    )[PASS_TABLE_COLUMNS].reset_index(drop=True)
    if not np.isfinite(passes[MODEL_COLUMNS].to_numpy()).all():
        raise BuildError("a model column has a missing or infinite value")

    actions = build_actions(all_passes, others, matches, pitch)

    # Write.
    processed_dir.mkdir(parents=True, exist_ok=True)
    document = splits_document(matches, *fractions)
    (processed_dir / "splits.json").write_text(
        json.dumps(document, indent=1) + "\n", encoding="utf-8"
    )
    passes_sha256 = write_parquet(passes, processed_dir / "passes.parquet")
    actions_sha256 = write_parquet(actions, processed_dir / "actions.parquet")
    logger.info("passes.parquet  %d rows  sha256 %s", len(passes), passes_sha256)
    logger.info("actions.parquet %d rows  sha256 %s", len(actions), actions_sha256)
    logger.info("splits mapping sha256 %s", document["sha256"])

    action_counts = {
        kind: _counts_by_competition_and_split(group, names)
        for kind, group in actions.groupby("action_type", sort=True)
    }
    return {
        "master_seed": master_seed,
        "seed_scheme": (
            f"numpy.random.SeedSequence(entropy=master_seed, spawn_key=(crc32('{STREAM_NAME}'), "
            "match_id)); one generator (numpy default_rng, PCG64) per match; one call "
            "uniform(-0.5, 0.5, size=(n, 4)) for the n open-play passes of the match that "
            "remain after filters A and B, in event index order, columns (start x, start y, "
            "end x, end y); noise = h * draw"
        ),
        "config": {"path": config_path.name, "sha256": sha256_of_file(config_path)},
        "code": {
            "git_commit": _git("rev-parse", "HEAD"),
            "uncommitted_changes": _git("status", "--porcelain", "--untracked-files=all") != "",
        },
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
            "pyarrow": pa.__version__,
        },
        "data_source": {
            "repository": manifest["repository"],
            "commit": manifest["commit"],
            "n_files": manifest["n_files"],
            "manifest_sha256": sha256_of_file(raw_dir / "manifest.json"),
        },
        "competitions": list(names.values()),
        "core_competitions": [c["name"] for c in competitions(config) if c["group"] == "core"],
        "pitch": dict(config["pitch"]),
        "competition_ids": {str(cid): name for cid, name in names.items()},
        "matches": _counts_by_competition_and_split(matches, names),
        "pass_events": n_pass_events,
        "pass_type_counts": type_counts,
        "pass_outcome_counts": outcome_counts,
        "pass_type_counts_train": type_counts_train,
        "pass_outcome_counts_train": outcome_counts_train,
        "filters": filters,
        "grid_step": {names[c]: h for c, h in steps.items()},
        "grid_report": grid_report,
        "clipping": clip_report,
        "passes": _counts_by_competition_and_split(passes, names),
        "actions": action_counts,
        "sha256": {
            "passes.parquet": passes_sha256,
            "actions.parquet": actions_sha256,
            "splits mapping": document["sha256"],
        },
    }
