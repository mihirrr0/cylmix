"""Post hoc tables of SPEC 7.5: CYL - GMM4 at equal budget, the predicted endpoint value.

    uv run python scripts/06d_posthoc.py val
    uv run python scripts/06d_posthoc.py final

Post hoc, not part of H1. No model is scored again: every number comes from the saved
per-pass files of Phase 5 (``data/scores/``) and Phase 6A (``data/zones/``).

``val``    the validation split:
           - CYL - GMM4 of the Phase 5 scores F_B and J_B at the four budgets, with the
             bootstrap of Phase 5; the same code first gives the published CYL - IND rows
             of the validation split again, to the last bit
           - CYL - GMM4 of the 6A zone log-loss and top-1 hit rate
           - the 6A tables and the figure by start zone drawn again with the words of
             SPEC 7.5 (their CSV files must come out byte for byte)
           - the predicted endpoint value by outcome of the pass and the size of its
             differences, and the check that the error of the value added is the error of
             the endpoint value
``final``  the same on the test split and, for Phase 5, on each external competition

Outputs: ``results/tables/posthoc/<split>/`` (CYL - GMM4) and
``results/tables/destination/<split>/`` (predicted endpoint value, LaTeX of the 6A tables).
The settings are in ``configs/posthoc.yaml``.

The splits ``test`` and ``external`` are locked (SPEC section 2). Only the stage ``final``
reads them. It needs a git tree whose code is exactly the last commit, adds a row to
``results/test_access_log.csv`` for every per-pass file of a locked split before it is
read and refuses to run a second time. The tree that is checked is the repository of
this script and of the installed package: ``final`` refuses a ``--repo`` or a ``--root``
that is another folder.
"""

import argparse
import logging
from pathlib import Path

from threadpoolctl import threadpool_limits

from cylmix.data import LockedSplitError
from cylmix.decision.destination import StageError
from cylmix.posthoc import PosthocControls, PosthocJob, stage_final, stage_validation

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("val", "final")


def main(argv: list[str] | None = None, *, code_repo: Path | None = None) -> int:
    """Run one stage. ``code_repo`` is for the tests only (see ``stage_final``)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "posthoc.yaml")
    parser.add_argument("--root", type=Path, default=ROOT, help="folder of data/ and results/")
    parser.add_argument("--repo", type=Path, default=ROOT, help="git repository of the code")
    parser.add_argument("--jobs", type=int, default=4, help="threads")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    job = PosthocJob(
        controls=PosthocControls.from_yaml(args.config),
        root=args.root.resolve(),
        repo=args.repo.resolve(),
        config_file=args.config.resolve(),
        final=args.stage == "final",
    )
    try:
        with threadpool_limits(limits=args.jobs):
            if args.stage == "val":
                files = stage_validation(job)
            else:
                files = stage_final(job, script=Path(__file__), code_repo=code_repo)
    except (StageError, LockedSplitError) as error:
        logging.error("%s", error)
        return 1
    for file in files:
        print(f"{job.shown(file)}: written", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
