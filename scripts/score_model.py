"""Score one fitted model on the passes of one split (SPEC section 6).

    uv run python scripts/score_model.py results/models/CYL-32.json --split val

Writes the per-pass scores to ``data/scores/<name>.parquet`` (not committed: per-pass
tables of the data may not be redistributed) and a summary to
``results/scores/<name>.json``. The feasible mass P(F) of the model is a Monte Carlo
estimate with the master seed of ``configs/experiment.yaml``. The summary also holds a
quadrature check on a fixed random sample of the passes: the change of log p(s) and of
log G(s) when the node counts are doubled, the number of passes with G(s) > 1, and a
verdict ``ok``. If the verdict is false, a warning goes to stderr; the outputs are still
written.

The splits ``test`` and ``external`` are locked (SPEC section 2). They are read only with
``--final``, which also needs a git tree without changes in tracked files, and each such
read adds one row to ``results/test_access_log.csv``.
"""

import argparse
import csv
import hashlib
import json
import logging
import math
import subprocess
import sys
from dataclasses import asdict
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from cylmix.config import load_config
from cylmix.data import load_passes
from cylmix.data.load import LOCKED_SPLITS, check_splits
from cylmix.models import model_from_json
from cylmix.scoring import (
    FEASIBLE_STREAM,
    ScoringControls,
    leak_metrics,
    p_feasible_mc,
    quadrature_check,
    score_passes,
    summarize_scores,
)
from cylmix.seeds import stream

ROOT = Path(__file__).resolve().parents[1]
ID_COLUMNS = ["event_id", "match_id", "competition_id"]
MODEL_COLUMNS = ["s_x", "s_y", "ell", "theta"]
QUADRATURE_STREAM = "quadrature-check"
ACCESS_LOG_COLUMNS = [
    "utc_time",
    "split",
    "model_file",
    "model_sha256",
    "git_commit",
    "n_passes",
    "output",
]


def _git(repo: Path, *arguments: str) -> str:
    done = subprocess.run(
        ["git", "-C", str(repo), *arguments], check=True, capture_output=True, text=True
    )
    return done.stdout.strip()


def _shown(path: Path, repo: Path) -> str:
    """The path relative to the repository when it is inside it, else as given."""
    try:
        return str(path.resolve().relative_to(repo.resolve()))
    except ValueError:
        return str(path)


def _plain(value: float) -> float | None:
    """A float for strict JSON: a non-finite value becomes null (its count is reported)."""
    return float(value) if math.isfinite(value) else None


def _number(value: float | int | bool | None) -> float | int | bool | str | None:
    """A value of the quadrature check for strict JSON: null means not applicable, and a
    value that is not finite is written as text, so that it cannot pass for a null."""
    if value is None or isinstance(value, bool | int):
        return value
    return float(value) if math.isfinite(value) else str(value)


def _append_access(log: Path, row: dict[str, object]) -> None:
    log.parent.mkdir(parents=True, exist_ok=True)
    is_new = not log.exists()
    with log.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=ACCESS_LOG_COLUMNS)
        if is_new:
            writer.writeheader()
        writer.writerow(row)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("model", type=Path, help="model JSON file")
    parser.add_argument("--split", default="val", help="train, val, test or external")
    parser.add_argument("--final", action="store_true", help="final scoring: opens locked splits")
    parser.add_argument("--name", help="stem of the output files (default: <model>__<split>)")
    parser.add_argument(
        "--passes", type=Path, default=ROOT / "data" / "processed" / "passes.parquet"
    )
    parser.add_argument("--scores-dir", type=Path, default=ROOT / "data" / "scores")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results" / "scores")
    parser.add_argument("--access-log", type=Path, default=ROOT / "results" / "test_access_log.csv")
    parser.add_argument("--numerics", type=Path, default=ROOT / "configs" / "numerics.yaml")
    parser.add_argument("--experiment", type=Path, default=ROOT / "configs" / "experiment.yaml")
    parser.add_argument("--repo", type=Path, default=ROOT, help="git repository of the code")
    parser.add_argument("--jobs", type=int, default=8, help="threads")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    # The lock is checked before anything is read.
    check_splits([args.split], allow_locked=args.final)
    locked = args.split in LOCKED_SPLITS
    commit = _git(args.repo, "rev-parse", "HEAD")
    dirty = bool(_git(args.repo, "status", "--porcelain", "--untracked-files=no"))
    if args.final and dirty:
        raise SystemExit(
            "final scoring needs a clean git tree: commit the changes in tracked files first"
        )

    controls = ScoringControls.from_yaml(args.numerics)
    master_seed = int(load_config(args.experiment)["master_seed"])
    model_bytes = args.model.read_bytes()
    model_sha256 = hashlib.sha256(model_bytes).hexdigest()
    model = model_from_json(model_bytes.decode("utf-8"))
    label = f"{getattr(model, 'fit_method', None) or model.family}-{model.K}"
    name = args.name or f"{args.model.stem}__{args.split}"
    scores_file = args.scores_dir / f"{name}.parquet"
    summary_file = args.results_dir / f"{name}.json"

    passes = load_passes(
        args.passes, splits=args.split, allow_locked=args.final, columns=ID_COLUMNS + MODEL_COLUMNS
    )
    n = len(passes)
    if locked:
        # The access is logged as soon as the rows are read, before any score exists.
        _append_access(
            args.access_log,
            {
                "utc_time": datetime.now(UTC).isoformat(timespec="seconds"),
                "split": args.split,
                "model_file": _shown(args.model, args.repo),
                "model_sha256": model_sha256,
                "git_commit": commit,
                "n_passes": n,
                "output": _shown(summary_file, args.repo),
            },
        )
    logging.info("%s on %d passes of the split %s", label, n, args.split)

    z = passes[["s_x", "s_y", "ell"]].to_numpy(dtype=float)
    theta = passes["theta"].to_numpy(dtype=float)
    p_feasible, p_error = p_feasible_mc(
        model,
        controls.feasible_mc_samples,
        master_seed,
        block=controls.feasible_mc_block,
        n_jobs=args.jobs,
    )
    logging.info("P(F) = %.6f (standard error %.6f)", p_feasible, p_error)
    table = score_passes(
        model, z, theta, p_feasible=p_feasible, controls=controls, n_jobs=args.jobs
    )

    args.scores_dir.mkdir(parents=True, exist_ok=True)
    args.results_dir.mkdir(parents=True, exist_ok=True)
    frame = pd.concat([passes[ID_COLUMNS].reset_index(drop=True), pd.DataFrame(table)], axis=1)
    frame.to_parquet(scores_file, index=False)

    statistics = summarize_scores(table)
    leak = leak_metrics(p_feasible, table["log_G"])
    # The same passes for every model: the sample depends on the seed and on n alone.
    rng = np.random.default_rng(stream(master_seed, QUADRATURE_STREAM))
    sample = np.sort(rng.choice(n, size=min(controls.quadrature_check_passes, n), replace=False))
    # The changes under doubled nodes on the sample, and G > 1 on all scored passes.
    check = quadrature_check(
        model, z[sample, :2], controls=controls, n_jobs=args.jobs, log_g=table["log_G"]
    )
    n_above = check["n_log_G_above_tolerance"]
    summary = {
        "model": label,
        "family": model.family,
        "n_components": model.K,
        "n_params": model.n_params,
        "model_file": _shown(args.model, args.repo),
        "model_sha256": model_sha256,
        "split": args.split,
        "final": args.final,
        "n_passes": n,
        "n_infeasible": int((~table["feasible"]).sum()),
        "master_seed": master_seed,
        "seed_stream": FEASIBLE_STREAM,
        "config": {
            "numerics": _shown(args.numerics, args.repo),
            "experiment": _shown(args.experiment, args.repo),
            "scoring": asdict(controls),
        },
        "git_commit": commit,
        "git_dirty": dirty,
        "p_feasible": {
            "estimate": p_feasible,
            "standard_error": p_error,
            "n_samples": controls.feasible_mc_samples,
        },
        "leak": {key: _plain(value) for key, value in leak.items()},
        "quadrature_check": {
            "seed_stream": QUADRATURE_STREAM,
            **{key: _number(value) for key, value in check.items()},
        },
        "mean": {key: _plain(value) for key, value in statistics["mean"].items()},
        "non_finite": statistics["non_finite"],
        "scores_file": _shown(scores_file, args.repo),
    }
    summary_file.write_text(json.dumps(summary, indent=1, allow_nan=False) + "\n")
    logging.info("scores written to %s, summary to %s", scores_file, summary_file)
    logging.info("quadrature check: %s", summary["quadrature_check"])
    if sum(statistics["non_finite"].values()) or summary["n_infeasible"] or n_above:
        logging.warning(
            "non-finite values per column: %s, infeasible passes: %d, passes with G > 1: %d",
            statistics["non_finite"],
            summary["n_infeasible"],
            n_above,
        )
    if not check["ok"]:
        print(
            f"WARNING: quadrature check FAILED for {label} on {args.split}: "
            f"largest change of log p(s) {check['log_p_s_max_change']}, "
            f"of log G {check['log_G_max_change']} (tolerance {check['tolerance']:g}), "
            f"passes with G > 1: {n_above}. The scores of this model are not reliable.",
            file=sys.stderr,
        )


if __name__ == "__main__":
    main()
