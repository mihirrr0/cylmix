"""Figures and tables of the paper, drawn from the committed result files.

    uv run python scripts/09_paper_assets.py
    uv run python scripts/09_paper_assets.py --with-data
    uv run python scripts/09_paper_assets.py --only fig_forecast fig_maps

Figures go to ``<out-dir>/figures/<name>.pdf``, tables to ``<out-dir>/tables/<name>.tex``
and the numbers each figure plots, read back from its artists, to
``<plotted-dir>/<name>.csv``. The builders are the registries of ``cylmix.paper``
(``figures_main``, ``figures_appendix``, ``tables``). Figures of pass rows read the
training rows only, and only with ``--with-data``; without it their last PDF is kept.
"""

import argparse
from pathlib import Path

from cylmix.paper import Context, build_assets

ROOT = Path(__file__).resolve().parents[1]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--out-dir", type=Path, default=ROOT / "paper", help="paper folder")
    parser.add_argument(
        "--plotted-dir",
        type=Path,
        default=ROOT / "paper" / "build" / "plotted",
        help="folder of the plotted numbers (not committed)",
    )
    parser.add_argument(
        "--with-data", action="store_true", help="also build the figures of training rows"
    )
    parser.add_argument("--only", nargs="*", help="names of the assets to build (default: all)")
    parser.add_argument("--root", type=Path, default=ROOT, help="folder of results/ and configs/")
    args = parser.parse_args(argv)
    states = build_assets(
        Context(root=args.root.resolve(), with_data=args.with_data),
        args.out_dir.resolve(),
        args.plotted_dir.resolve(),
        args.only,
    )
    for name, state in states.items():
        print(f"{name}: {state}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
