"""Player retrieval from the style of the passes, and the example team report (SPEC 7.4).

    uv run python scripts/06c_retrieval.py vectors
    uv run python scripts/06c_retrieval.py retrieve --split val
    uv run python scripts/06c_retrieval.py report
    uv run python scripts/06c_retrieval.py final

"Can we recognise a player from the style of his passes?" The fitted models stay frozen
and nothing is fitted here. Each stage reads the saved outputs of the stage before it.

``vectors``   style vector of every player with at least one pass of the split, for each
              of the 24 models (mean responsibility of his passes; the 3K leaves for
              HIERF and HIERI), the zone heat map (192 start-zone shares) and the second
              fits of the seed sensitivity; without ``--split`` the training and the
              validation split. Files: ``data/scouting/retrieval/vectors/`` (skips a
              vector file made from the present passes and model)
``retrieve``  gallery = training vectors of the eligible players, queries = their
              vectors of the split; rank by L1 distance, top-1, top-3, top-5, top-10 and
              MRR with bootstrap intervals over the players; the paired differences
              (equal budget, and CYL-K minus IND-K at equal K); one pool per league; the
              seed sensitivity; the row of random vectors as the mean over independent
              draws; the checks "random vectors are at chance" and "the gallery against
              itself is 100% top-1"
``report``    the example report of one team: the components that the team uses more or
              less than the league, on the pitch. It needs the weights file of
              ``scripts/06c_scouting.py`` and reads no pass
``final``     the test split, one time: its vectors and the tables of train against test

A row whose inputs are not there is reported and the exit code is 1. Summaries go to
``results/scouting/retrieval/<split>/``, tables to
``results/tables/scouting/retrieval/<split>/`` and the report to
``results/figures/scouting/``. The settings are in ``configs/retrieval.yaml``.

The split ``test`` is locked (SPEC section 2). Only the stage ``final`` reads it. It
needs a git tree whose code is exactly the last commit, adds a row to
``results/test_access_log.csv`` for the read of the pass table and for the vector file
of every model, never makes a logged vector file again and refuses to run a second
time. The tree that is checked is the repository of this script and of the installed
package: ``final`` refuses a ``--repo`` or a ``--root`` that is another folder. With any
other stage the split ``test`` ends with a message and the exit code 1.
"""

import argparse
import logging
from pathlib import Path

from threadpoolctl import threadpool_limits

from cylmix.data import LockedSplitError
from cylmix.decision.destination import StageError
from cylmix.decision.retrieval_run import (
    Job,
    RetrievalControls,
    problems,
    stage_final,
    stage_retrieve,
    stage_vectors,
)

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("vectors", "retrieve", "report", "final")


def main(argv: list[str] | None = None, *, code_repo: Path | None = None) -> int:
    """Run one stage. ``code_repo`` is for the tests only (see ``stage_final``)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--split", default=None, help="split of vectors and retrieve")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "retrieval.yaml")
    parser.add_argument("--root", type=Path, default=ROOT, help="folder of data/ and results/")
    parser.add_argument("--repo", type=Path, default=ROOT, help="git repository of the code")
    parser.add_argument("--only", nargs="+", metavar="NAME", help="vectors (default: all)")
    parser.add_argument("--jobs", type=int, default=4, help="threads")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    controls = RetrievalControls.from_yaml(args.config)
    job = Job(
        controls=controls,
        root=args.root.resolve(),
        repo=args.repo.resolve(),
        config_file=args.config.resolve(),
        final=args.stage == "final",
        jobs=args.jobs,
    )
    if args.stage in ("report", "final") and args.split is not None:
        parser.error(f"the stage {args.stage} has no --split")
    if args.stage != "vectors" and args.only:
        parser.error(f"the stage {args.stage} has no --only")

    states: dict[str, str] = {}
    try:
        with threadpool_limits(limits=args.jobs):
            if args.stage == "vectors":
                splits = (
                    [args.split]
                    if args.split
                    else [
                        controls.gallery_split,
                        controls.validation_split,
                    ]
                )
                for split in splits:
                    made = stage_vectors(job, split, args.only)
                    states.update({f"{name} ({split})": state for name, state in made.items()})
            elif args.stage == "retrieve":
                states = stage_retrieve(job, args.split or controls.validation_split)
            elif args.stage == "report":
                # Imported here: the other stages do not need the figure code.
                from cylmix.decision.scouting_report import stage_report

                states = stage_report(job)
            else:
                states = stage_final(job, script=Path(__file__), code_repo=code_repo)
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
