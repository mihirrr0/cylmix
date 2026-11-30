"""Fit and score the models of the simulation rehearsal (SPEC section 9).

    uv run python scripts/04_fit_and_score_sim.py

For every synthetic set of ``scripts/04_simulate.py`` this fits the models listed in
``configs/simulation.yaml`` on the training rows (``scripts/03_fit.py``) and then scores
each fitted model and the model of the generator on the held-out rows
(``scripts/score_model.py``). Both steps use the controls of the file ``numerics`` of that
config, ``configs/numerics_simulation.yaml``, and not those of the main experiment.
Fitted models and fit reports go to ``results/models/sim/<generator>/seed<k>/``, per-pass
scores to ``data/scores/sim/<generator>/seed<k>/`` (not committed) and score summaries to
``results/scores/sim/<generator>/seed<k>/``.

A task whose outputs exist and belong to the present inputs is skipped, so a run that
stopped can be started again. ``--force`` runs everything again. The log of the run is
``data/logs/sim_fit_and_score.log``; the output of each task is in ``data/logs/sim/``.

The exit code is 1 when a task ended with an error, a fit ended as a numerical failure,
a fit report or a score summary is missing, or a score summary has a problem (quadrature
check not ok, raw score not finite). Flagged fits are listed and do not change the exit code.
"""

import argparse
import logging
import time
from pathlib import Path

from cylmix.rehearsal import (
    DONE,
    SKIPPED,
    RehearsalControls,
    RehearsalPaths,
    count_states,
    fit_overview,
    run_fits,
    run_scores,
    score_problems,
)
from cylmix.simulate import SimulationControls

ROOT = Path(__file__).resolve().parents[1]
LOG_NAME = "sim_fit_and_score.log"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "simulation.yaml")
    parser.add_argument("--root", type=Path, default=ROOT, help="folder of data/ and results/")
    parser.add_argument("--force", action="store_true", help="run finished tasks again")
    parser.add_argument("--fits-only", action="store_true", help="stop after the fits")
    parser.add_argument("--scores-only", action="store_true", help="do not run the fits")
    args = parser.parse_args(argv)
    if args.fits_only and args.scores_only:
        parser.error("--fits-only and --scores-only exclude each other")

    paths = RehearsalPaths.under(args.root)
    log_file = paths.logs_dir.parent / LOG_NAME
    log_file.parent.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.StreamHandler(), logging.FileHandler(log_file)],
    )
    simulation = SimulationControls.from_yaml(args.config)
    controls = RehearsalControls.from_yaml(args.config)
    scripts_dir = Path(__file__).resolve().parent
    start = time.perf_counter()
    outcomes = []

    if not args.scores_only:
        fits = run_fits(simulation, controls, paths, scripts_dir, force=args.force)
        outcomes += fits
        logging.info(
            "fits: %s, %.0f s", count_states(fits), sum(outcome.seconds for outcome in fits)
        )
    if not args.fits_only:
        scores = run_scores(simulation, controls, paths, scripts_dir, force=args.force)
        outcomes += scores
        logging.info(
            "scores: %s, %.0f s", count_states(scores), sum(outcome.seconds for outcome in scores)
        )

    overview = fit_overview(simulation, controls, paths)
    logging.info("fit reports by status: %s", overview["by_status"])
    logging.info("flagged fits (%d): %s", len(overview["flagged"]), overview["flagged"])
    problems = [f"{name}: no fit report" for name in overview["missing"]]
    if not args.fits_only:
        problems += score_problems(simulation, controls, paths)
    problems += [
        f"{outcome.task.label}: {outcome.state}"
        for outcome in outcomes
        if outcome.state not in (DONE, SKIPPED)
    ]
    for problem in problems:
        logging.warning("problem: %s", problem)
    logging.info(
        "%d problems, wall time %.0f s, log in %s",
        len(problems),
        time.perf_counter() - start,
        log_file,
    )
    return 1 if problems else 0


if __name__ == "__main__":
    raise SystemExit(main())
