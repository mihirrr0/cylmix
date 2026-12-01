"""Completion forecasts: references, forecasts, metrics, label shuffle, figures (SPEC 7.3).

    uv run python scripts/06b_xpass.py references
    uv run python scripts/06b_xpass.py predict --split val
    uv run python scripts/06b_xpass.py metrics --split val
    uv run python scripts/06b_xpass.py nc2
    uv run python scripts/06b_xpass.py figures --split val
    uv run python scripts/06b_xpass.py final

Each stage reads the saved outputs of the stage before it. The class fits of
``scripts/06b_fit_classes.py`` are never fitted again.

``references``  logistic regression and gradient boosting for both inputs: fitted on the
                training passes, grid and early stopping on the validation passes; the
                fitted models go to ``data/xpass/references/`` and the whole grid to
                ``results/xpass/references.json`` (skips a finished reference)
``predict``     P(complete) of the 16 mixtures, the two references and the constant
                forecast, for both inputs, on all passes of the split (skips a finished
                forecast); per-pass files in ``data/xpass/predictions/<split>/``
``metrics``     log-loss, Brier, AUC and ECE of every forecaster, the paired differences
                with match-bootstrap intervals, and the tables
``nc2``         label shuffle: the class fits on each permutation of the training
                labels, scored on the validation passes. Check (a): first permutation,
                AUC against permuted validation labels inside the range of the config.
                Check (b): all permutations against the true labels, t interval of the
                mean AUC contains 0.5. ``results/xpass/nc2.json`` and the table
                ``results/tables/xpass/nc2``; a permutation without class fits is
                reported and check (b) is then not done (exit code 1)
``figures``     reliability diagram of the split and the completion surface
``final``       the test split, one time: forecasts, metrics, tables, reliability
                diagram and the sanity table of the players

A forecaster whose class fits are not there is reported and the exit code is 1, unless
its name is given with ``--allow-missing`` (or in the config list): then it is left out
on purpose. Summaries go to ``results/xpass/<split>/``, tables to
``results/tables/xpass/<split>/`` and figures to ``results/figures/xpass/``. The
settings are in the block ``evaluation`` of ``configs/xpass.yaml``.

The split ``test`` is locked (SPEC section 2). Only the stage ``final`` reads it. It
needs a git tree whose code is exactly the last commit, adds a row to
``results/test_access_log.csv`` for every read of the pass table, for every forecast
file and for every event file read for the names of the listed players, never computes
a logged forecast again and refuses to run a second time. It uses the saved references
and fits nothing. The tree that is checked is the repository of this script and of the
installed package: ``final`` refuses a ``--repo`` or a ``--root`` that is another folder.
With any other stage the split ``test`` ends with a message and the exit code 1.

``--smoke`` runs a stage on a fixed random subsample of the rows, to test the code and
to time it. It needs a ``--root`` outside the project folder, and every file it writes
says that it is a smoke output.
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
    stage_final,
    stage_metrics,
    stage_nc2,
    stage_predict,
    stage_references,
)

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("references", "predict", "metrics", "nc2", "figures", "final")


def main(argv: list[str] | None = None, *, code_repo: Path | None = None) -> int:
    """Run one stage. ``code_repo`` is for the tests only (see ``stage_final``)."""
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--split", default=None, help="split of predict, metrics and figures")
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "xpass.yaml")
    parser.add_argument("--root", type=Path, default=ROOT, help="folder of data/ and results/")
    parser.add_argument("--repo", type=Path, default=ROOT, help="git repository of the code")
    parser.add_argument("--only", nargs="+", metavar="NAME", help="forecasters (default: all)")
    parser.add_argument(
        "--allow-missing",
        nargs="+",
        default=[],
        metavar="NAME",
        help="forecasters that may be left out when their class fits are not there",
    )
    parser.add_argument("--jobs", type=int, default=8, help="threads")
    parser.add_argument("--smoke", action="store_true", help="subsample of the rows, scratch root")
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
        smoke=args.smoke,
        allow_missing=tuple(args.allow_missing),
    )
    if args.smoke and job.root == job.repo:
        parser.error("a smoke run needs a --root outside the project folder")
    split = args.split or controls.validation_split
    if args.stage in ("references", "nc2", "final") and args.split is not None:
        parser.error(f"the stage {args.stage} has no --split")
    if args.stage in ("references", "nc2", "final") and args.only:
        parser.error(f"the stage {args.stage} has no --only")

    states: dict[str, str] = {}
    try:
        with threadpool_limits(limits=args.jobs):
            if args.stage == "references":
                states = stage_references(job)
            elif args.stage == "predict":
                states = stage_predict(job, split, args.only)
            elif args.stage == "metrics":
                states = stage_metrics(job, split, args.only)
            elif args.stage == "nc2":
                states = stage_nc2(job)
            elif args.stage == "figures":
                # Imported here: the stages before this one do not need the figure code.
                from cylmix.decision.xpass_figures import stage_figures

                states = {str(f): "written" for f in stage_figures(job, split)}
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
