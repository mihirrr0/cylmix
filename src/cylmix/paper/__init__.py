"""Figures and tables of the paper, drawn from committed result files.

Builder interface, the same for the three modules ``figures_main``, ``figures_appendix``
and ``tables``. Each module holds one registry, a list of ``Asset``:
``MAIN_FIGURES``, ``APPENDIX_FIGURES`` and ``TABLES``.

    Asset(name, build, needs_data=False)

- ``name`` is the file stem: ``fig_<name>`` for a figure, ``tab_<name>`` for a table.
- ``build(context)`` takes a ``Context`` and returns a ``matplotlib.figure.Figure`` (a
  figure) or a ``str`` that holds one LaTeX ``tabular`` (a table). It reads files only
  through the context: ``context.path(...)`` and ``context.read_csv(...)`` for the
  committed files under ``results/`` and ``configs/``, and ``context.training_passes``
  for pass rows (training rows only, through ``cylmix.data.load_passes`` and its lock).
- ``needs_data`` is True for a builder that calls ``context.training_passes``. Such an
  asset is built only when the context has ``with_data``; otherwise its last file stays.

``build_assets`` runs the builders and writes

- a figure to ``<out_dir>/figures/<name>.pdf`` (``style.save_figure``: fixed metadata,
  so the same numbers give the same bytes) and the numbers it plots, read back from its
  artists, to ``<plotted_dir>/<name>.csv`` (``style.write_plotted``);
- a table to ``<out_dir>/tables/<name>.tex``.

A figure builder draws at the printed size (``style.FULL_WIDTH`` or ``style.HALF_WIDTH``)
and calls ``style.apply_style`` before it creates the figure. Every artist that carries
plotted numbers gets a ``gid`` (the name of its series) and every axes a label (the panel
name, e.g. ``a``); ``style.plotted_numbers`` reads only those artists.
"""

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import pandas as pd

from cylmix.config import load_config

# Config whose ``fits.paths.passes`` names the pass table.
PASSES_CONFIG = ("configs", "main_experiment.yaml")
FIGURES_FOLDER = "figures"
TABLES_FOLDER = "tables"


class DataNotAllowed(RuntimeError):
    """A builder asked for pass rows, but the context was made without ``with_data``."""


@dataclass(frozen=True)
class Context:
    """What a builder may read: committed files under ``root`` and, with ``with_data``,
    the training rows of the pass table."""

    root: Path
    with_data: bool = False

    def path(self, *parts: str) -> Path:
        return self.root.joinpath(*parts)

    def read_csv(self, *parts: str) -> pd.DataFrame:
        return pd.read_csv(self.path(*parts))

    def training_passes(self, columns: Sequence[str] | None = None) -> pd.DataFrame:
        """Training rows of the pass table, read with the default lock of ``load_passes``."""
        if not self.with_data:
            raise DataNotAllowed("pass rows are read only with --with-data")
        # Imported here: the figures of committed files do not need the data package.
        from cylmix.data import load_passes

        relative = load_config(self.path(*PASSES_CONFIG))["fits"]["paths"]["passes"]
        return load_passes(self.path(relative), columns=columns)


# What a builder returns: a matplotlib Figure or a str with one LaTeX tabular.
Built = Any


@dataclass(frozen=True)
class Asset:
    """One figure or table of the paper and the function that builds it."""

    name: str
    build: Callable[[Context], Built]
    needs_data: bool = False


def registered_assets() -> list[Asset]:
    """The assets of the three registries, main figures first."""
    # Imported here so that the registries can import this module.
    from cylmix.paper.figures_appendix import APPENDIX_FIGURES
    from cylmix.paper.figures_main import MAIN_FIGURES
    from cylmix.paper.tables import TABLES

    assets = [*MAIN_FIGURES, *APPENDIX_FIGURES, *TABLES]
    names = [asset.name for asset in assets]
    repeated = sorted({name for name in names if names.count(name) > 1})
    if repeated:
        raise ValueError(f"asset names used more than once: {repeated}")
    return assets


def write_built(built: Built, name: str, out_dir: Path, plotted_dir: Path) -> list[Path]:
    """Write one built asset: a figure as PDF plus its plotted numbers, a table as .tex."""
    from matplotlib.figure import Figure

    from cylmix.paper.style import save_figure, write_plotted

    if isinstance(built, Figure):
        csv = write_plotted(built, plotted_dir / f"{name}.csv")
        pdf = save_figure(built, out_dir / FIGURES_FOLDER / f"{name}.pdf")
        return [pdf, csv]
    if isinstance(built, str):
        tex = out_dir / TABLES_FOLDER / f"{name}.tex"
        tex.parent.mkdir(parents=True, exist_ok=True)
        tex.write_text(built if built.endswith("\n") else built + "\n", encoding="ascii")
        return [tex]
    raise TypeError(f"the builder of {name} returned {type(built).__name__}")


def build_assets(
    context: Context,
    out_dir: Path,
    plotted_dir: Path,
    names: Sequence[str] | None = None,
) -> dict[str, str]:
    """Build the registered assets (or those of ``names``); returns the state of each file.

    An asset that needs pass rows is skipped without ``context.with_data``; its file from
    an earlier run is kept.
    """
    assets = registered_assets()
    if names:
        unknown = sorted(set(names) - {asset.name for asset in assets})
        if unknown:
            raise ValueError(f"unknown assets {unknown}")
        assets = [asset for asset in assets if asset.name in set(names)]
    states: dict[str, str] = {}
    for asset in assets:
        if asset.needs_data and not context.with_data:
            states[asset.name] = "skipped: needs --with-data (earlier file kept)"
            continue
        for path in write_built(asset.build(context), asset.name, out_dir, plotted_dir):
            states[str(path)] = "written"
    return states
