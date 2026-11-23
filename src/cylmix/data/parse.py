"""Read the stored StatsBomb files into flat tables.

Nothing is filtered or converted here. The tables hold the values exactly as they are in
the JSON files, so that every later step can be checked against the source.
"""

import gzip
import hashlib
import json
from pathlib import Path
from typing import Any

import pandas as pd

from cylmix.config import competitions
from cylmix.data.download import events_source, local_path, matches_source

PASS, CARRY, SHOT = "Pass", "Carry", "Shot"

PASS_COLUMNS: dict[str, str] = {
    "event_id": "str",
    "match_id": "int64",
    "team_id": "int64",
    "player_id": "Int64",
    "position": "str",
    "period": "int16",
    "minute": "int16",
    "second": "int16",
    "possession": "int32",
    "possession_team_id": "int64",
    "event_index": "int32",
    "pass_type": "str",
    "outcome": "str",
    "height": "str",
    "body_part": "str",
    "under_pressure": "bool",
    "sb_start_x": "float64",
    "sb_start_y": "float64",
    "sb_end_x": "float64",
    "sb_end_y": "float64",
    "sb_length": "float64",
    "sb_angle": "float64",
}

OTHER_ACTION_COLUMNS: dict[str, str] = {
    "event_id": "str",
    "match_id": "int64",
    "team_id": "int64",
    "event_index": "int32",
    "period": "int16",
    "action_type": "str",
    "sb_start_x": "float64",
    "sb_start_y": "float64",
    "sb_end_x": "float64",
    "sb_end_y": "float64",
    "goal": "bool",
}


def read_json_gz(path: Path) -> Any:
    """Decode one gzip-compressed JSON file."""
    with gzip.open(path, "rt", encoding="utf-8") as f:
        return json.load(f)


def read_matches(config: dict[str, Any], raw_dir: Path) -> pd.DataFrame:
    """One row per match of the competitions in the config, from the stored match lists.

    Raises if a competition does not list the number of matches fixed in the config.
    """
    rows: list[dict[str, Any]] = []
    for competition in competitions(config):
        source = matches_source(competition["competition_id"], competition["season_id"])
        listed = read_json_gz(raw_dir / local_path(source))
        if len(listed) != competition["matches"]:
            raise RuntimeError(
                f"{competition['name']}: {len(listed)} matches listed, "
                f"expected {competition['matches']}"
            )
        for match in listed:
            rows.append(
                {
                    "match_id": match["match_id"],
                    "competition_id": competition["competition_id"],
                    "season_id": competition["season_id"],
                    "competition": competition["name"],
                    "group": competition["group"],
                    "match_date": match["match_date"],
                    "kick_off": match["kick_off"],
                    "home_team_id": match["home_team"]["home_team_id"],
                    "away_team_id": match["away_team"]["away_team_id"],
                }
            )
    matches = pd.DataFrame(rows)
    if matches["match_id"].duplicated().any():
        raise RuntimeError("a match is listed more than one time")
    return matches


def _name(record: dict[str, Any], key: str) -> str | None:
    """``record[key]["name"]``, or None if the key is absent."""
    value = record.get(key)
    return None if value is None else value["name"]


def _xy(location: list[float] | None) -> tuple[float, float]:
    """First two entries of a location (shot ends can have a height), NaN if absent."""
    if location is None:
        return float("nan"), float("nan")
    return float(location[0]), float(location[1])


def _frame(rows: list[dict[str, Any]], columns: dict[str, str]) -> pd.DataFrame:
    frame = pd.DataFrame(rows, columns=list(columns))
    return frame.astype(columns)


def parse_events(events: list[dict[str, Any]], match_id: int) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Passes, and carries and shots, of one match.

    Returns two tables: all events of type "Pass" (columns ``PASS_COLUMNS``), and all
    events of type "Carry" or "Shot" (columns ``OTHER_ACTION_COLUMNS``). Absent JSON
    fields become missing values. ``under_pressure`` is absent in the JSON when false.
    """
    passes: list[dict[str, Any]] = []
    others: list[dict[str, Any]] = []
    for event in events:
        kind = event["type"]["name"]
        if kind not in (PASS, CARRY, SHOT):
            continue
        start_x, start_y = _xy(event.get("location"))
        detail = event.get(kind.lower(), {})
        end_x, end_y = _xy(detail.get("end_location"))
        if kind == PASS:
            player = event.get("player")
            passes.append(
                {
                    "event_id": event["id"],
                    "match_id": match_id,
                    "team_id": event["team"]["id"],
                    "player_id": None if player is None else player["id"],
                    "position": _name(event, "position"),
                    "period": event["period"],
                    "minute": event["minute"],
                    "second": event["second"],
                    "possession": event["possession"],
                    "possession_team_id": event["possession_team"]["id"],
                    "event_index": event["index"],
                    "pass_type": _name(detail, "type"),
                    "outcome": _name(detail, "outcome"),
                    "height": _name(detail, "height"),
                    "body_part": _name(detail, "body_part"),
                    "under_pressure": bool(event.get("under_pressure", False)),
                    "sb_start_x": start_x,
                    "sb_start_y": start_y,
                    "sb_end_x": end_x,
                    "sb_end_y": end_y,
                    "sb_length": detail.get("length", float("nan")),
                    "sb_angle": detail.get("angle", float("nan")),
                }
            )
        else:
            others.append(
                {
                    "event_id": event["id"],
                    "match_id": match_id,
                    "team_id": event["team"]["id"],
                    "event_index": event["index"],
                    "period": event["period"],
                    "action_type": kind,
                    "sb_start_x": start_x,
                    "sb_start_y": start_y,
                    "sb_end_x": end_x,
                    "sb_end_y": end_y,
                    "goal": kind == SHOT and _name(detail, "outcome") == "Goal",
                }
            )
    return _frame(passes, PASS_COLUMNS), _frame(others, OTHER_ACTION_COLUMNS)


def parse_match_file(
    raw_dir: Path, match_id: int, expected_sha256: str | None = None
) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read and parse the stored event file of one match.

    If ``expected_sha256`` is given, the uncompressed content must have this SHA-256
    (the value in the download manifest).
    """
    path = raw_dir / local_path(events_source(match_id))
    if not path.exists():
        raise FileNotFoundError(f"no event file for match {match_id}: {path}")
    content = gzip.decompress(path.read_bytes())
    if expected_sha256 is not None and hashlib.sha256(content).hexdigest() != expected_sha256:
        raise ValueError(f"{path} does not have the SHA-256 of the manifest")
    return parse_events(json.loads(content), match_id)
