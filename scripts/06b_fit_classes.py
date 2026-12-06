"""Class fits of the pass-completion model: class data, plan and the queue of fits (SPEC 7.3).

    uv run python scripts/06b_fit_classes.py prepare
    uv run python scripts/06b_fit_classes.py plan
    uv run python scripts/06b_fit_classes.py fit
    uv run python scripts/06b_fit_classes.py fit --only CYL-4
    uv run python scripts/06b_fit_classes.py fit --skip-family GMM4
    uv run python scripts/06b_fit_classes.py fit --only nc2-replicates
    uv run python scripts/06b_fit_classes.py plan --seeds configs/xpass_seeds.yaml
    uv run python scripts/06b_fit_classes.py fit --seeds configs/xpass_seeds.yaml

``prepare``  the training passes split into the completed and the failed class, the same
             split after each permutation of the labels (control NC2, replicates
             r = 0, 1, ...), and a manifest with the row counts, the prior and the
             hashes; files that exist and are current are not written again
``plan``     the list of the fits in queue order with K, class, rows, state and a time
             estimate from the fits of the same models on all training passes
``fit``      every fit that is not there yet, one at a time, each with
             ``scripts/03_fit.py`` (start rule of SPEC section 5); writes the class data
             first if there is no manifest yet

The stage ``fit`` can be stopped and started again: converged fits are skipped. A fit
that does not converge or is flagged gets a warning and the queue goes on; the exit code
is 1 if a fit did not end as ``converged``. One line per finished fit goes to
``data/logs/xpass/fits.log``, the full output of a fit to ``data/logs/xpass/fit_<name>.log``.

Names for ``--only``: a fit (``CYL-4__failed``, ``nc2/CYL-8__failed``,
``nc2/r3/CYL-8__failed``), a model with both classes (``CYL-4``, ``nc2/CYL-8``,
``nc2/r3/CYL-8``), the fits of the first permutation of the label shuffle (``nc2``), the
fits of its replicate 3 (``nc2/r3``) or the fits of all replicates r >= 1
(``nc2-replicates``). The fits of these replicates are the last ones of the queue.

With ``--seeds`` the stages ``plan`` and ``fit`` work on the seed replicates of SPEC
section 7.5 instead: the main IND and CYL class fits fitted again with new seeds on the
same class files, in ``results/models/xpass/seeds/r<r>/``, one line per finished fit in
``data/logs/xpass/seeds/fits.log``. They need the main fits. Their names for ``--only``:
``seeds/r1/CYL-4__failed``, ``seeds/r1/CYL-4``, ``seeds/r1`` or ``seeds``.

Only the training split is read. The settings are in ``configs/xpass.yaml``.
"""

import argparse
import logging
import signal
import sys
from pathlib import Path

from cylmix.decision.xpass_data import data_groups, manifest_entries, read_manifest
from cylmix.decision.xpass_fits import (
    CONVERGED,
    Job,
    SeedControls,
    StageError,
    XPassControls,
    plan,
    plan_text,
    problems,
    run_fits,
    select_fits,
    stage_prepare,
)

ROOT = Path(__file__).resolve().parents[1]
STAGES = ("prepare", "plan", "fit")


def _terminate(signum: int, frame: object) -> None:
    # A plain exit unwinds the queue, which ends the fit that is running.
    sys.exit(128 + signum)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "xpass.yaml")
    parser.add_argument("--root", type=Path, default=ROOT, help="folder of data/ and results/")
    parser.add_argument("--repo", type=Path, default=ROOT, help="git repository of the code")
    parser.add_argument("--only", nargs="+", metavar="NAME", help="fits to plan or to run")
    parser.add_argument(
        "--seeds",
        type=Path,
        metavar="CONFIG",
        help="plan or fit the seed replicates of this config (configs/xpass_seeds.yaml)",
    )
    parser.add_argument(
        "--skip-family", nargs="+", default=[], metavar="FAMILY", help="families to leave out"
    )
    parser.add_argument("--force", action="store_true", help="prepare: write the files again")
    parser.add_argument(
        "--overwrite-stale", action="store_true", help="fit: replace fits made with other inputs"
    )
    parser.add_argument(
        "--rerun-not-converged",
        action="store_true",
        help="fit: run again the fits that ended as max-iterations or numerical-failure",
    )
    args = parser.parse_args(argv)
    if args.seeds is not None and args.stage == "prepare":
        parser.error("the seed replicates read the class files of the main fits: no --seeds here")
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    signal.signal(signal.SIGTERM, _terminate)

    job = Job(
        controls=XPassControls.from_yaml(args.config),
        root=args.root.resolve(),
        repo=args.repo.resolve(),
        seeds=None if args.seeds is None else SeedControls.from_yaml(args.seeds),
    )
    try:
        fits = select_fits(job.fits(), args.only, args.skip_family)
        if args.stage == "prepare":
            state = stage_prepare(job, force=args.force)
            manifest = read_manifest(job.data_paths.manifest) or {}
            print(f"class data: {state}")
            print(f"prior: {manifest.get('prior')}")
            for group in data_groups(job.controls.nc2_group, job.controls.nc2_replicates):
                for name, entry in manifest_entries(manifest, group).items():
                    print(
                        f"{entry['file']}: {entry['n_passes']} passes "
                        f"({group or 'classes'}, {name}) sha256 {entry['sha256']}"
                    )
            return 0
        if args.stage == "plan":
            print(plan_text(plan(job, fits)))
            return 0
        if read_manifest(job.data_paths.manifest) is None:
            logging.info("class data: %s", stage_prepare(job))
        # Class files that exist and are not current are never replaced here: the queue
        # stops with the reasons, and the stage "prepare" decides.
        outcomes = run_fits(
            job,
            fits,
            overwrite_stale=args.overwrite_stale,
            rerun_not_converged=args.rerun_not_converged,
        )
    except (StageError, ValueError) as error:
        logging.error("%s", error)
        return 2
    for outcome in outcomes:
        print(f"{outcome.fit.label}: {outcome.state} ({outcome.action})", flush=True)
    bad = problems(outcomes)
    for line in bad:
        logging.warning("!!! CHECK THIS FIT !!! %s", line)
    logging.info("%d fits, %d need a look", len(outcomes), len(bad))
    return 0 if all(outcome.state == CONVERGED for outcome in outcomes) else 1


if __name__ == "__main__":
    raise SystemExit(main())
