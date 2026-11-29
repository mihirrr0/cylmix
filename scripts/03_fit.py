"""Fit one model on the training passes of a data file (SPEC section 5).

    uv run python scripts/03_fit.py CYL 8 data/processed/passes.parquet results/models

Writes ``<out>/<name>.json`` (the model) and ``<out>/<name>.fit.json`` (the fit report:
status, iterations, safeguards, the training log-likelihood of all final runs, seed,
config values, data file, git commit and time). The data file is the real pass table or a
synthetic table with the same model columns. Only rows of the split ``train`` are read.

The exit code is 1 when the fit ends as ``numerical-failure``. The report is written in
that case too.

With ``--time-only`` nothing is fitted or written: a few EM iterations on all rows are
timed and the time of one iteration and of the whole fit in the worst case are printed
(compute rule of SPEC section 5).
"""

import argparse
import json
import logging
from pathlib import Path

from cylmix.config import load_config
from cylmix.data.split import TRAIN
from cylmix.em import NUMERICAL_FAILURE
from cylmix.fitting import (
    DEFAULT_JOBS,
    DEFAULT_TIMING_ITERATIONS,
    FAMILIES,
    fit_to_files,
    load_training_arrays,
    time_iterations,
)

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("family", choices=FAMILIES)
    parser.add_argument("K", type=int, help="number of components")
    parser.add_argument("data", type=Path, help="parquet file with the passes")
    parser.add_argument("out", type=Path, help="output folder")
    parser.add_argument("--seed", type=int, help="master seed (default: the one of the config)")
    parser.add_argument("--split", default=TRAIN, help="only 'train' is accepted")
    parser.add_argument(
        "--stream-keys",
        type=int,
        nargs="*",
        default=[],
        help="extra integers of the seed streams, one set per data set of the same size",
    )
    parser.add_argument("--name", help="stem of the output files (default: <family>-<K>)")
    parser.add_argument("--jobs", type=int, default=DEFAULT_JOBS, help="threads of the E-step")
    parser.add_argument(
        "--time-only",
        type=int,
        nargs="?",
        const=DEFAULT_TIMING_ITERATIONS,
        metavar="ITERATIONS",
        help="time this number of EM iterations on all rows, print the estimate and stop",
    )
    parser.add_argument("--numerics", type=Path, default=ROOT / "configs" / "numerics.yaml")
    parser.add_argument("--experiment", type=Path, default=ROOT / "configs" / "experiment.yaml")
    parser.add_argument("--repo", type=Path, default=ROOT, help="git repository of the code")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    if args.split != TRAIN:
        parser.error(f"models are fitted on the split {TRAIN!r} only, got {args.split!r}")
    master_seed = (
        args.seed if args.seed is not None else load_config(args.experiment)["master_seed"]
    )

    if args.time_only is not None:
        z, theta = load_training_arrays(args.data, args.split)
        timing = time_iterations(
            args.family,
            args.K,
            z,
            theta,
            load_config(args.numerics),
            master_seed,
            iterations=args.time_only,
            stream_keys=args.stream_keys,
            n_jobs=args.jobs,
        )
        print(json.dumps(timing, indent=1))
        return 0

    report = fit_to_files(
        args.family,
        args.K,
        args.data,
        args.out,
        master_seed=int(master_seed),
        numerics_file=args.numerics,
        experiment_file=args.experiment,
        repo=args.repo,
        name=args.name,
        split=args.split,
        stream_keys=args.stream_keys,
        n_jobs=args.jobs,
    )
    logging.info(
        "%s: status %s, flagged %s, %s iterations, mean log-likelihood %s, "
        "range of the final runs %s, %.1f s",
        report["model"],
        report["status"],
        report["flagged"],
        report.get("iterations"),
        report.get("log_likelihood"),
        report.get("final_log_likelihood_range"),
        report.get("wall_seconds", float("nan")),
    )
    return 1 if report["status"] == NUMERICAL_FAILURE else 0


if __name__ == "__main__":
    raise SystemExit(main())
