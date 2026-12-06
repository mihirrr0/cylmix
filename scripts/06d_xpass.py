"""Completion forecasts, Phase 6D: start-only input, sizes, seed spread, players (SPEC 7.5).

    uv run python scripts/06d_xpass.py val
    uv run python scripts/06d_xpass.py final

Post hoc, not part of H1. No class model is fitted here: the class fits of
``scripts/06b_fit_classes.py`` (the main fits and the seed replicates) are scored.

``val``     the validation split: the references of the start-only input (fitted on
            the training passes, tuned on the validation passes); the forecasts of every
            forecaster for the three inputs (full; start + direction; start only) and
            of the seed replicates whose class fits are there (a saved forecast is
            skipped, so the run can be started again when more replicates exist); the
            tables of Phase 6B again with the size column and the start-only rows (a
            changed number of an earlier table is refused); the table of the inputs;
            the post hoc table CYL - GMM4; the seed spread (budgets with every
            replicate only, the others are reported); the player tables; the figure of
            log-loss against size and the reliability diagram; the label shuffle table
            with the size column
``final``   the test split, one time, after the final scoring of Phase 6B: the
            start-only forecasts, the forecasts of the seed replicates (each one a row
            of the access log), and the tables and figures of ``val``; a missing seed
            replicate is an error; the captions and labels of the saved records get
            the words of SPEC 7.5 (words only; the old and new text in the record)

Per-pass forecasts go to ``data/xpass/predictions/<split>/`` (seed replicates in
``<split>/seeds/r<r>/``), tables to ``results/tables/xpass/<split>/`` (the table of the
inputs to ``results/tables/xpass/``, the post hoc table to
``results/tables/posthoc/<split>/``) and figures to ``results/figures/xpass/<split>/``.
The settings are in the block ``evaluation`` of ``configs/xpass.yaml`` (``phase6d``).

The split ``test`` is locked (SPEC section 2). Only the stage ``final`` reads it, with
the lock of ``cylmix.decision.destination``: it needs a git tree whose code is exactly
the last commit, adds a row to ``results/test_access_log.csv`` for every read of the
pass table, for every forecast before it is computed, for the read of the saved
forecasts by the tables and for every event file read for the names of the listed
players, and refuses to run a second time (``results/xpass/test/final_6d.json``). The
tree that is checked is the repository of this script and of the installed package:
``final`` refuses a ``--repo`` or a ``--root`` that is another folder.
"""

import argparse
import logging
from pathlib import Path

from threadpoolctl import threadpool_limits

from cylmix.data import LockedSplitError
from cylmix.decision.destination import StageError
from cylmix.decision.xpass_eval import (
    EvalControls,
    Job,
    problems,
    stage_6d_final,
    stage_6d_val,
)

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("val", "final")


def main(argv: list[str] | None = None, *, code_repo: Path | None = None) -> int:
    """Run one stage. ``code_repo`` is for the tests only (see ``stage_6d_final``)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "xpass.yaml")
    parser.add_argument("--root", type=Path, default=ROOT, help="folder of data/ and results/")
    parser.add_argument("--repo", type=Path, default=ROOT, help="git repository of the code")
    parser.add_argument("--jobs", type=int, default=4, help="threads")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    controls = EvalControls.from_yaml(args.config)
    job = Job(
        controls=controls,
        root=args.root.resolve(),
        repo=args.repo.resolve(),
        config_file=args.config.resolve(),
        final=args.stage == "final",
        jobs=args.jobs,
    )
    states: dict[str, str] = {}
    try:
        with threadpool_limits(limits=args.jobs):
            if args.stage == "val":
                states = stage_6d_val(job)
            else:
                states = stage_6d_final(job, script=Path(__file__), code_repo=code_repo)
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
