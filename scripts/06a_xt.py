"""Fit the xT surface and the zone baselines (SPEC sections 7.1 and 7.2).

    uv run python scripts/06a_xt.py

The xT surface uses the training actions (all passes, carries and shots). The baselines
(marginal end-zone frequency and the 192 x 192 transition matrix) use the training
passes; the smoothing value α of the matrix is the one with the lowest zone log-loss on
all validation passes. The test split and the external split are not read.

Outputs:

    results/xt/xt_surface.json                    surface, counts and the record of the run
    results/xt/xt_surface.csv                     one row per zone
    results/figures/destination/xt_surface.pdf    heat map (also .png)
    results/destination/baselines.json            baselines, α and validation log-losses
"""

import argparse
import logging
import platform
from pathlib import Path

import numpy as np
import pandas as pd

from cylmix.config import load_config
from cylmix.data import load_actions, load_passes
from cylmix.decision.baselines import Baselines, fit_baselines
from cylmix.decision.xt import ACTION_COLUMNS, XTSurface, fit_xt, surface_table, xt_figure
from cylmix.pitch import ZONES_Y, zone_index
from cylmix.provenance import file_sha256, git_state, shown

ROOT = Path(__file__).resolve().parents[1]
TRAIN, VAL = "train", "val"
PASS_COLUMNS = ["s_x", "s_y", "e_x", "e_y"]
# Nothing in this script is random. The master seed is recorded as in all result files.
SEED_NOTE = "no random number is used"


def _record(args: argparse.Namespace, block: str, config: dict, data: Path, rows: dict) -> dict:
    """What a result file records about the run: seed, config, input, code state."""
    return {
        "master_seed": int(load_config(args.experiment)["master_seed"]),
        "seed_use": SEED_NOTE,
        "config": {
            "file": shown(args.config, args.repo),
            "sha256": file_sha256(args.config),
            block: dict(config[block]),
            "experiment": shown(args.experiment, args.repo),
            "experiment_sha256": file_sha256(args.experiment),
        },
        "input": shown(data, args.repo),
        "input_sha256": file_sha256(data),
        "rows": rows,
        "versions": {
            "python": platform.python_version(),
            "numpy": np.__version__,
            "pandas": pd.__version__,
        },
        **git_state(args.repo),
    }


def xt_surface(args: argparse.Namespace, config: dict) -> XTSurface:
    """Fit the surface on the training actions and write the JSON, the CSV and the figure."""
    controls = config["xt"]
    actions = load_actions(args.actions, splits=(TRAIN,), columns=[*ACTION_COLUMNS, "split"])
    surface = fit_xt(
        actions,
        tolerance=float(controls["tolerance"]),
        max_iterations=int(controls["max_iterations"]),
    )
    rows = {
        "split": TRAIN,
        "n_actions": len(actions),
        "n_by_type": {k: int(v) for k, v in actions["action_type"].value_counts().items()},
        "n_dropped": surface.n_dropped,
    }
    args.xt_dir.mkdir(parents=True, exist_ok=True)
    surface_file = args.xt_dir / "xt_surface.json"
    surface_file.write_text(surface.to_json(_record(args, "xt", config, args.actions, rows)))
    surface_table(surface).to_csv(args.xt_dir / "xt_surface.csv", index=False)
    title = f"xT of each zone in percent (training actions, n = {len(actions):,})"
    xt_figure(surface, args.figures_dir / "xt_surface", title=title)
    best = int(np.argmax(surface.values))
    logging.info(
        "xT: %d iterations, converged %s, max change %.3g, %d actions dropped",
        surface.iterations,
        surface.converged,
        surface.max_change,
        surface.n_dropped,
    )
    logging.info(
        "xT: min %.6f, max %.6f in zone %d (i_x %d, i_y %d); surface in %s",
        surface.values.min(),
        surface.values.max(),
        best,
        best // ZONES_Y,
        best % ZONES_Y,
        surface_file,
    )
    return surface


def zone_baselines(args: argparse.Namespace, config: dict) -> Baselines:
    """Fit the baselines on the training passes, choose α on validation, write the JSON."""
    passes = load_passes(args.passes, splits=(TRAIN, VAL), columns=[*PASS_COLUMNS, "split"])
    start = zone_index(passes[["s_x", "s_y"]].to_numpy(dtype=float))
    end = zone_index(passes[["e_x", "e_y"]].to_numpy(dtype=float))
    train = (passes["split"] == TRAIN).to_numpy()
    val = (passes["split"] == VAL).to_numpy()
    alphas = [float(alpha) for alpha in config["baselines"]["alphas"]]
    baselines = fit_baselines(start[train], end[train], start[val], end[val], alphas)
    rows = {
        "fit_split": TRAIN,
        "alpha_split": VAL,
        "n_train": int(train.sum()),
        "n_val": int(val.sum()),
    }
    args.destination_dir.mkdir(parents=True, exist_ok=True)
    file = args.destination_dir / "baselines.json"
    file.write_text(baselines.to_json(_record(args, "baselines", config, args.passes, rows)))
    losses = baselines.validation_log_loss
    logging.info(
        "validation log-loss: uniform %.6f, marginal %.6f, transition %s; alpha = %g; %s",
        losses["uniform"],
        losses["marginal"],
        {alpha: round(loss, 6) for alpha, loss in losses["transition"].items()},
        baselines.alpha,
        file,
    )
    return baselines


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    processed = ROOT / "data" / "processed"
    parser.add_argument("--actions", type=Path, default=processed / "actions.parquet")
    parser.add_argument("--passes", type=Path, default=processed / "passes.parquet")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "destination.yaml")
    parser.add_argument("--experiment", type=Path, default=ROOT / "configs" / "experiment.yaml")
    parser.add_argument("--xt-dir", type=Path, default=ROOT / "results" / "xt")
    parser.add_argument("--destination-dir", type=Path, default=ROOT / "results" / "destination")
    parser.add_argument(
        "--figures-dir", type=Path, default=ROOT / "results" / "figures" / "destination"
    )
    parser.add_argument("--repo", type=Path, default=ROOT, help="git repository of the code")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    config = load_config(args.config)
    xt_surface(args, config)
    zone_baselines(args, config)


if __name__ == "__main__":
    main()
