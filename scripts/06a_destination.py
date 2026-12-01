"""Zone forecasts of the fitted models: sample, zones, metrics, tables, figures (SPEC 7.1, 7.2).

    uv run python scripts/06a_destination.py sample --split val
    uv run python scripts/06a_destination.py convergence
    uv run python scripts/06a_destination.py zones --split val
    uv run python scripts/06a_destination.py metrics --split val
    uv run python scripts/06a_destination.py tables --split val
    uv run python scripts/06a_destination.py figures --split val

Each stage reads the saved outputs of the stage before it. The models of
``results/models/`` are never fitted again. ``scripts/06a_xt.py`` must have written the
xT surface and the baselines before the stage ``metrics``.

``sample``       a fixed number of passes of each match, the same for every model
``convergence``  node test of the zone probabilities on 500 validation starts per model
``zones``        P(zone | s) of each model on the sampled passes (skips finished models)
``metrics``      metrics of the baselines and the models, per-pass values, and the check
                 of the feasible mass against the per-pass score tables
``tables``       metric levels and paired differences with match-bootstrap intervals
``figures``      reliability diagram, forecast maps for three start points, xT by start zone

Per-pass outputs go to ``data/zones/`` (never committed), summaries to
``results/destination/<split>/``, tables to ``results/tables/destination/<split>/`` and
figures to ``results/figures/destination/<split>/``. The settings are in the block
``forecasts`` of ``configs/destination.yaml``.

The split ``test`` is locked (SPEC section 2). A stage reads it only with ``--final``,
which needs a git tree whose code is exactly the last commit. Every read of the locked
pass table and every zone computation of a model on it adds a row to
``results/test_access_log.csv``; the sample and the zones of a model are made one time.
"""

import argparse
import logging
from pathlib import Path

from cylmix.decision.destination import (
    DestinationControls,
    Job,
    StageError,
    problems,
    stage_convergence,
    stage_metrics,
    stage_sample,
    stage_zones,
)

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("sample", "convergence", "zones", "metrics", "tables", "figures")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--split", default="val", help="val or test (test needs --final)")
    parser.add_argument("--final", action="store_true", help="final scoring: opens locked splits")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "destination.yaml")
    parser.add_argument("--root", type=Path, default=ROOT, help="folder of data/ and results/")
    parser.add_argument("--repo", type=Path, default=ROOT, help="git repository of the code")
    parser.add_argument("--models", nargs="*", help="names of models (default: all)")
    parser.add_argument("--jobs", type=int, default=8, help="threads")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    job = Job(
        controls=DestinationControls.from_yaml(args.config),
        root=args.root.resolve(),
        repo=args.repo.resolve(),
        config_file=args.config.resolve(),
        final=args.final,
        jobs=args.jobs,
    )
    states: dict[str, str] = {}
    try:
        if args.stage == "sample":
            states = {f"sample of {args.split}": stage_sample(job, args.split)}
        elif args.stage == "convergence":
            if args.split != job.controls.validation_split:
                parser.error("the convergence test uses the validation split")
            states = stage_convergence(job, args.models)
        elif args.stage == "zones":
            states = stage_zones(job, args.split, args.models)
        elif args.stage == "metrics":
            states = stage_metrics(job, args.split, args.models)
        elif args.stage == "tables":
            # Imported here: the stages before this one do not need the table code.
            from cylmix.decision.destination_tables import stage_tables

            states = {str(f): "written" for f in stage_tables(job, args.split, args.models)}
        else:
            from cylmix.decision.destination_figures import stage_figures

            states = {str(f): "written" for f in stage_figures(job, args.split)}
    except StageError as error:
        logging.error("%s", error)
        return 1
    for name, state in states.items():
        print(f"{name}: {state}", flush=True)
    bad = problems(states)
    for line in bad:
        logging.warning("problem: %s", line)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
