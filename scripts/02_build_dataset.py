"""Build the pass table, the action table and the split manifest, then the data card.

    uv run python scripts/02_build_dataset.py

Reads ``data/raw/`` (see ``scripts/01_download.py``). Writes ``data/processed/``, a log and
a summary in ``data/logs/``, and ``results/data_card.md`` with its figures. The master seed
and all other constants come from ``configs/experiment.yaml``.
"""

import argparse
import json
import logging
from pathlib import Path

from cylmix.config import load_config
from cylmix.data.build import build_dataset
from cylmix.data.card import write_data_card

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiment.yaml")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    parser.add_argument("--results-dir", type=Path, default=ROOT / "results")
    parser.add_argument("--jobs", type=int, default=-1, help="parallel workers for parsing")
    args = parser.parse_args()

    log_dir = args.data_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(log_dir / "build.log"), logging.StreamHandler()],
    )
    config = load_config(args.config)
    logging.info("master seed %d, config %s", config["master_seed"], args.config)
    summary = build_dataset(
        config, args.config, args.data_dir / "raw", args.data_dir / "processed", n_jobs=args.jobs
    )
    logging.info("seed scheme: %s", summary["seed_scheme"])
    (log_dir / "build_summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    write_data_card(summary, args.data_dir / "processed", args.results_dir)
    logging.info("data card written to %s", args.results_dir / "data_card.md")


if __name__ == "__main__":
    main()
