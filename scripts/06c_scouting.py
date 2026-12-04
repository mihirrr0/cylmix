"""Team forecast with few matches: adaptation, forecasts, tau, tables, figure (SPEC 7.4 a).

    uv run python scripts/06c_scouting.py adapt
    uv run python scripts/06c_scouting.py forecast --split val
    uv run python scripts/06c_scouting.py choose-tau
    uv run python scripts/06c_scouting.py metrics --split val
    uv run python scripts/06c_scouting.py replicate
    uv run python scripts/06c_scouting.py mechanism
    uv run python scripts/06c_scouting.py figures --split val
    uv run python scripts/06c_scouting.py final

Each stage reads the saved outputs of the stage before it. The models of
``results/models/`` are never fitted again: only the mixing weights of a team are
learned, from its n latest training matches.

``adapt``       the adaptation matches of every team and n with the date check (no
                adaptation match may be on or after a scored match of the team), the
                soft counts of every model, the zone counts of the team matrix, the
                iterated weights of the supplement, and from the validation passes the
                counts of the mechanism test (skips a finished forecaster)
``forecast``    per-pass zone log-loss on the sample of the zone forecasts, for every
                forecaster, n and tau; the n = 0 column must give the stored zone
                log-loss of the model again (skips a finished forecaster)
``choose-tau``  validation only: tau of each forecaster and n on the primary and on the
                long grid, and the team weights with the chosen tau
``metrics``     levels, paired differences with match-bootstrap intervals (primary and
                long grid) and the iterated weights
``replicate``   validation only: the second-seed fits, and CYL minus IND for the four
                pairings of fits
``mechanism``   validation only, never a result: weights learned from the scored
                matches themselves against the honest run
``figures``     zone log-loss against n and the gain against n, one panel per budget
``final``       the test split, one time: forecasts, tables and figure with the tau of
                the validation split; nothing is chosen

Per-pass outputs go to ``data/scouting/`` (never committed), records to
``results/scouting/``, tables to ``results/tables/scouting/<split>/`` and the figure to
``results/figures/scouting/<split>/``. The settings are in ``configs/scouting.yaml``.

The split ``test`` is locked (SPEC section 2). Only the stage ``final`` reads it. It
needs a git tree whose code is exactly the last commit, adds a row to
``results/test_access_log.csv`` for the read of the pass table and for every forecast
file, never computes a logged forecast again and refuses to run a second time. The tree
that is checked is the repository of this script and of the installed package:
``final`` refuses a ``--repo`` or a ``--root`` that is another folder. With any other
stage the split ``test`` ends with a message and the exit code 1.
"""

import argparse
import logging
from pathlib import Path

from threadpoolctl import threadpool_limits

from cylmix.data import LockedSplitError
from cylmix.decision.scouting_eval import (
    Job,
    ScoutingControls,
    StageError,
    problems,
    stage_adapt,
    stage_choose_tau,
    stage_final,
    stage_forecast,
    stage_replicate,
)

ROOT = Path(__file__).resolve().parents[1]
STAGES = (
    "adapt",
    "forecast",
    "choose-tau",
    "metrics",
    "replicate",
    "mechanism",
    "figures",
    "final",
)
WITH_SPLIT = ("forecast", "metrics", "figures")
WITH_ONLY = ("adapt", "forecast")


def main(argv: list[str] | None = None, *, code_repo: Path | None = None) -> int:
    """Run one stage. ``code_repo`` is for the tests only (see ``stage_final``)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--split", default=None, help="split of forecast, metrics and figures")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "scouting.yaml")
    parser.add_argument("--root", type=Path, default=ROOT, help="folder of data/ and results/")
    parser.add_argument("--repo", type=Path, default=ROOT, help="git repository of the code")
    parser.add_argument("--only", nargs="+", metavar="NAME", help="forecasters (default: all)")
    parser.add_argument("--jobs", type=int, default=8, help="threads")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    controls = ScoutingControls.from_yaml(args.config)
    job = Job(
        controls=controls,
        root=args.root.resolve(),
        repo=args.repo.resolve(),
        config_file=args.config.resolve(),
        final=args.stage == "final",
        jobs=args.jobs,
    )
    if args.stage not in WITH_SPLIT and args.split is not None:
        parser.error(f"the stage {args.stage} has no --split")
    if args.stage not in WITH_ONLY and args.only:
        parser.error(f"the stage {args.stage} has no --only")
    split = args.split or controls.validation_split

    states: dict[str, str] = {}
    try:
        with threadpool_limits(limits=args.jobs):
            if args.stage == "adapt":
                states = stage_adapt(job, args.only)
            elif args.stage == "forecast":
                states = stage_forecast(job, split, args.only)
            elif args.stage == "choose-tau":
                states = stage_choose_tau(job)
            elif args.stage == "final":
                states = stage_final(job, script=Path(__file__), code_repo=code_repo)
            elif args.stage == "figures":
                # Imported here: the stages before this one do not need the figure code.
                from cylmix.decision.scouting_figures import stage_figures

                states = {str(f): "written" for f in stage_figures(job, split)}
            else:
                from cylmix.decision import scouting_tables

                if args.stage == "metrics":
                    files = scouting_tables.stage_metrics(job, split)
                elif args.stage == "replicate":
                    states = stage_replicate(job)
                    files = [] if problems(states) else scouting_tables.write_seed_table(job)
                else:
                    files = scouting_tables.write_mechanism_table(job)
                states.update({str(f): "written" for f in files})
    except (StageError, LockedSplitError) as error:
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
