"""Run one stage of the main experiment (SPEC sections 4 to 8).

    uv run python scripts/run_main_experiment.py fit
    uv run python scripts/run_main_experiment.py score-val
    uv run python scripts/run_main_experiment.py controls
    uv run python scripts/run_main_experiment.py final

``fit`` fits the 24 models of ``configs/budgets.yaml`` on the training rows.
``score-val`` scores every fitted model on the validation rows. ``controls`` runs the
floor model, the direction shuffle and the second fits with other seed streams.
``final`` scores the 24 models on the locked splits ``test`` and ``external``: it needs a
git tree without changes, with the model files in the commit, and it scores each model
and split one time only.

One task runs at a time. Each task writes its own log file under ``data/logs/main/``.
A stage can be started again: a task whose outputs exist and belong to the present
inputs and controls is skipped. An output made with other controls is reported as
``stale`` and is neither used nor replaced, unless ``--overwrite-stale`` is given.

After the stage a table of all its tasks is printed and written to
``results/main_run_summary.json`` (stage ``final``: ``results/main_final_summary.json``).
The exit code is 1 if a task did not end well. The settings are in the block ``fits`` of
``configs/main_experiment.yaml``.
"""

import argparse
import logging
from pathlib import Path

from cylmix.main_run import (
    STAGES,
    Run,
    RunControls,
    StageError,
    format_summary,
    problems,
    stage_controls,
    stage_final,
    stage_fit,
    stage_score,
    summarize,
)

ROOT = Path(__file__).resolve().parents[1]
CONTROL_PARTS = ("floor", "nc1", "replicate")


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "main_experiment.yaml")
    parser.add_argument("--root", type=Path, default=ROOT, help="folder of data/ and results/")
    parser.add_argument("--repo", type=Path, default=ROOT, help="git repository of the code")
    parser.add_argument("--models", nargs="*", help="names of main models (default: all)")
    parser.add_argument(
        "--parts", nargs="*", choices=CONTROL_PARTS, help="parts of the controls (default: all)"
    )
    parser.add_argument(
        "--overwrite-stale",
        action="store_true",
        help="run a task again whose output was made with other inputs or controls",
    )
    args = parser.parse_args(argv)
    if args.stage == "final" and args.overwrite_stale:
        parser.error("the final scoring never replaces an output")

    run = Run(
        controls=RunControls.from_yaml(args.config),
        root=args.root.resolve(),
        scripts_dir=Path(__file__).resolve().parent,
        repo=args.repo.resolve(),
    )
    log_file = run.path(run.controls.logs_dir) / f"stage_{args.stage}.log"
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_file)],
    )
    options = {"overwrite_stale": args.overwrite_stale}
    try:
        if args.stage == "fit":
            outcomes = stage_fit(run, args.models, **options)
        elif args.stage == "score-val":
            outcomes = stage_score(run, run.controls.validation_split, args.models, **options)
        elif args.stage == "controls":
            outcomes = stage_controls(run, args.parts or CONTROL_PARTS, **options)
        else:
            outcomes = stage_final(run, args.models)
    except StageError as error:
        logging.error("%s", error)
        return 1
    print(format_summary(summarize(run, args.stage, outcomes)), flush=True)
    bad = problems(outcomes)
    for line in bad:
        logging.warning("problem: %s", line)
    logging.info("%d problems, log in %s", len(bad), log_file)
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
