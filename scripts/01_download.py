"""Download the StatsBomb Open Data files used in this project.

    uv run python scripts/01_download.py

The commit of the data repository is fixed in ``configs/experiment.yaml``. Files go to
``data/raw/`` (gzip) and progress is written to ``data/logs/download.log``. The script can
be stopped and started again: complete files are kept.
"""

import argparse
import logging
from pathlib import Path

from cylmix.config import load_config
from cylmix.data.download import download_all

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--config", type=Path, default=ROOT / "configs" / "experiment.yaml")
    parser.add_argument("--data-dir", type=Path, default=ROOT / "data")
    args = parser.parse_args()

    log_dir = args.data_dir / "logs"
    log_dir.mkdir(parents=True, exist_ok=True)
    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s %(levelname)s %(message)s",
        handlers=[logging.FileHandler(log_dir / "download.log"), logging.StreamHandler()],
    )
    download_all(load_config(args.config), args.data_dir / "raw")


if __name__ == "__main__":
    main()
