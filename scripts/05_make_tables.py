"""Build score tables: means per model and paired differences to a reference (SPEC section 6).

All tables, figures and the H1 file of the main experiment, for one split:

    uv run python scripts/05_make_tables.py --config configs/main_experiment.yaml --split val
    uv run python scripts/05_make_tables.py --config configs/main_experiment.yaml --split test

This reads the fit reports, the score summaries and the per-pass scores of the models of
``configs/budgets.yaml`` and writes ``results/tables/main/<split>/`` and
``results/figures/main/<split>/`` (see ``cylmix.main_report`` for the files). The split
``val`` gives ``h1_validation_preview``; only the split ``test`` gives ``h1_verdict``,
and it also reads the score files of the external split and needs a clean git tree.

All tables and the figure of the simulation rehearsal, from the config alone:

    uv run python scripts/05_make_tables.py --config configs/simulation.yaml

This reads the fit reports, the score summaries and the per-pass scores written by
``scripts/04_fit_and_score_sim.py`` and writes ``results/tables/sim_*.csv``,
``results/tables/sim_tables.json`` (seed, config, code state, inputs) and
``results/figures/sim_paired_difference.pdf``, ``.png`` and ``.txt`` (caption).

One table for any set of per-pass score files of models scored on the same passes:

    uv run python scripts/05_make_tables.py --scores IND-12=a.parquet CYL-8=b.parquet \
        --summaries IND-12=a.json CYL-8=b.json --reference IND-12 --out table.csv

Each row is one model: number of free parameters ``q``, mean of each score, and the
paired difference "model minus reference" with its match-bootstrap interval. Raw scores
use all passes; scores of the conditioned model (``_B``) use the feasible passes only.
The columns ``n`` and ``n_feasible`` give both counts.
"""

import argparse
import json
import logging
from pathlib import Path

from cylmix.config import competitions, load_config
from cylmix.main_report import MainPaths, build, require_clean_code, write
from cylmix.main_tables import CONFIG_BLOCK, MainControls
from cylmix.rehearsal import RehearsalControls, RehearsalPaths
from cylmix.rehearsal_report import (
    ReportControls,
    build_tables,
    figure_texts,
    paired_difference_figure,
    provenance,
    write_tables,
)
from cylmix.simulate import SimulationControls
from cylmix.tables import METRICS, read_score_set, table1

ROOT = Path(__file__).resolve().parents[1]


def _named_files(entries: list[str], parser: argparse.ArgumentParser) -> dict[str, Path]:
    """``NAME=FILE`` arguments as a mapping, in the order given."""
    files: dict[str, Path] = {}
    for entry in entries:
        name, separator, file = entry.partition("=")
        if not separator or not name or not file:
            parser.error(f"expected NAME=FILE, got {entry!r}")
        files[name] = Path(file)
    return files


def simulation_tables(args: argparse.Namespace, master_seed: int, bootstrap: dict) -> None:
    """All tables and the figure of the simulation rehearsal."""
    simulation = SimulationControls.from_yaml(args.config)
    controls = RehearsalControls.from_yaml(args.config)
    report = ReportControls.from_yaml(args.config)
    paths = RehearsalPaths.under(args.root)
    n_resamples, level = int(bootstrap["n_resamples"]), float(bootstrap["interval_level"])
    tables = build_tables(
        simulation,
        controls,
        report,
        paths,
        master_seed=master_seed,
        n_resamples=n_resamples,
        level=level,
    )
    outputs = write_tables(tables, paths.tables_dir, report.prefix)
    note, caption = figure_texts(tables["scores"], report, n_resamples, level)
    stem = paths.figures_dir / f"{report.prefix}_{report.figure_name}"
    outputs += paired_difference_figure(
        tables["paired"],
        model=report.figure_model,
        reference=report.figure_reference,
        panels=report.figure_panels,
        generators=[generator.name for generator in simulation.generators],
        stem=stem,
        note=note,
    )
    stem.with_suffix(".txt").write_text(caption)
    outputs.append(stem.with_suffix(".txt"))
    record = provenance(
        simulation,
        controls,
        paths,
        config_file=args.config,
        experiment_file=args.experiment,
        repo=args.repo,
        master_seed=master_seed,
        n_resamples=n_resamples,
        level=level,
        outputs=outputs,
    )
    record_file = paths.tables_dir / f"{report.prefix}_tables.json"
    record_file.write_text(json.dumps(record, indent=1) + "\n")
    logging.info("%d files written, record in %s", len(outputs), record_file)


def main_tables(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    config: dict,
    experiment: dict,
    master_seed: int,
) -> None:
    """All tables, figures and the H1 file of the main experiment for one split."""
    controls = MainControls.from_mappings(config, load_config(args.budgets))
    if args.split is None:
        parser.error("the main experiment needs --split")
    if args.split == controls.verdict_split:
        require_clean_code(args.repo, args.split)
    paths = MainPaths.under(args.root, config)
    names = {
        group: {
            int(entry["competition_id"]): str(entry["name"])
            for entry in competitions(experiment)
            if entry["group"] == group
        }
        for group in ("core", "external")
    }
    bootstrap = {
        "master_seed": master_seed,
        "n_resamples": int(experiment["bootstrap"]["n_resamples"]),
        "level": float(experiment["bootstrap"]["interval_level"]),
    }
    result = build(controls, paths, args.split, names, **bootstrap)
    outputs = write(
        result,
        controls,
        paths,
        **bootstrap,
        config_files={"main": args.config, "budgets": args.budgets, "experiment": args.experiment},
        report_block=config[CONFIG_BLOCK],
        repo=args.repo,
    )
    logging.info("H1 rule on the split %s: %s", args.split, result.h1["outcome"])
    logging.info("%d files written, record in %s", len(outputs), outputs[-1])


def one_table(
    args: argparse.Namespace,
    parser: argparse.ArgumentParser,
    master_seed: int,
    bootstrap: dict,
) -> None:
    """One table from the score files named on the command line."""
    if not args.reference or args.out is None:
        parser.error("--scores needs --reference and --out")
    scores = read_score_set(
        _named_files(args.scores, parser), _named_files(args.summaries or [], parser)
    )
    table = table1(
        scores,
        args.reference[0],
        args.metrics,
        difference_metrics=args.difference_metrics or args.metrics,
        extra_references=args.reference[1:],
        master_seed=master_seed,
        seed_keys=args.seed_keys,
        n_resamples=int(bootstrap["n_resamples"]),
        level=float(bootstrap["interval_level"]),
    )
    args.out.parent.mkdir(parents=True, exist_ok=True)
    table.to_csv(args.out, index=False)
    logging.info("table of %d models written to %s", len(table), args.out)


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(
        description=__doc__.splitlines()[0], formatter_class=argparse.RawDescriptionHelpFormatter
    )
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "simulation.yaml")
    parser.add_argument("--experiment", type=Path, default=ROOT / "configs" / "experiment.yaml")
    parser.add_argument("--budgets", type=Path, default=ROOT / "configs" / "budgets.yaml")
    parser.add_argument(
        "--split", choices=["val", "test"], help="split of the main experiment tables"
    )
    parser.add_argument("--root", type=Path, default=ROOT, help="folder of data/ and results/")
    parser.add_argument("--repo", type=Path, default=ROOT, help="git repository of the code")
    parser.add_argument("--seed", type=int, help="master seed (default: the one of the config)")
    explicit = parser.add_argument_group("one table from explicit score files")
    explicit.add_argument("--scores", nargs="+", metavar="NAME=FILE", help="per-pass score files")
    explicit.add_argument("--summaries", nargs="+", metavar="NAME=FILE", help="score summaries")
    explicit.add_argument(
        "--reference", nargs="+", help="reference model; more names give extra columns"
    )
    explicit.add_argument("--metrics", nargs="+", default=list(METRICS))
    explicit.add_argument("--difference-metrics", nargs="+", help="default: all metrics")
    explicit.add_argument(
        "--seed-keys", type=int, nargs="*", default=[], help="keys of the bootstrap seed stream"
    )
    explicit.add_argument("--out", type=Path, help="CSV file of the table")
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")

    experiment = load_config(args.experiment)
    master_seed = int(args.seed if args.seed is not None else experiment["master_seed"])
    if args.scores:
        one_table(args, parser, master_seed, experiment["bootstrap"])
        return
    config = load_config(args.config)
    if CONFIG_BLOCK in config:
        main_tables(args, parser, config, experiment, master_seed)
    else:
        simulation_tables(args, master_seed, experiment["bootstrap"])


if __name__ == "__main__":
    main()
