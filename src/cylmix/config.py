"""Read the experiment constants from ``configs/experiment.yaml``."""

from pathlib import Path
from typing import Any

import yaml


def load_config(path: str | Path) -> dict[str, Any]:
    """Parse one YAML config file into a dictionary."""
    with Path(path).open() as f:
        config = yaml.safe_load(f)
    if not isinstance(config, dict):
        raise ValueError(f"{path} does not hold a mapping")
    return config


def competitions(config: dict[str, Any]) -> list[dict[str, Any]]:
    """All competitions of SPEC section 2 as one list, core first, in config order.

    Each entry gets a ``group`` key (``"core"`` or ``"external"``). External competitions
    are never used for fitting, so they do not get a train/validation/test split.
    """
    out: list[dict[str, Any]] = []
    for group in ("core", "external"):
        for entry in config["competitions"][group]:
            out.append({**entry, "group": group})
    return out
