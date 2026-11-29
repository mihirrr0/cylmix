# cylmix

Cylindrical mixture models for soccer passes.

**Status: work in progress.**

## Research question

A pass has a start position, a length and a direction. Mixture models of passes usually
keep these parts independent inside each component, so the component label is the only
link between them. This project tests whether a cylindrical mixture, which links the
position, the length and the direction inside each component, gives a better tool for
decisions (for example, where the next pass will go) than models that keep them
independent. All models are compared at the same number of free parameters.

## Install and test

Requires Python 3.12 and [uv](https://docs.astral.sh/uv/).

```
uv sync
make test
make lint
```

## Layout

```
src/cylmix/        library
scripts/           entry points, one per step
configs/           YAML: parameter budgets, numerical controls, experiment constants
tests/             unit tests
results/models/    fitted parameters (JSON)
results/tables/    tables (CSV, LaTeX)
results/figures/   figures (PDF, PNG)
data/              raw and processed data (not in the repository)
```

## Data

Data source: **StatsBomb**. This project uses
[StatsBomb Open Data](https://github.com/statsbomb/open-data): the 2015/16 season of the
Premier League, La Liga, Serie A and Ligue 1 for fitting and testing, and the Bundesliga
2015/16 and the FIFA World Cup 2018 as external test sets.

The data are not included in this repository and are not redistributed. Their use is
subject to the StatsBomb Public Data User Agreement (`LICENSE.pdf` in the data
repository), which does not allow redistribution or commercial use of the data. Only
aggregated counts and figures are stored here (`results/data_card.md`).

To get the data and build the tables:

```
uv run python scripts/01_download.py        # about 470 MB on disk, into data/raw/
uv run python scripts/02_build_dataset.py   # writes data/processed/ and the data card
```

The download reads one fixed commit of the data repository (set in
`configs/experiment.yaml`) and can be stopped and started again. The build writes
`passes.parquet` (one row per open-play pass, in metres, with length and direction),
`actions.parquet` (passes, carries and shots) and `splits.json` (the split of each match).
It uses the master seed of `configs/experiment.yaml`, and a second run gives the same
files byte for byte. `results/data_card.md` describes the filters, the split and the
coordinate convention.

## Simulation study

Before the real experiment, the full pipeline runs on synthetic passes with a known
truth. Three generators are built from fits on the training split: samples of the fitted
IND-8 (no link inside components), samples of the fitted CYL-8 (a link inside
components), and samples of the fitted IND-8 kept only when the pass is on the pitch (a
link from the pitch boundary only). Each has 5 seeds, 200,000 training passes and 50,000
held-out passes.

```
uv run python scripts/03_fit.py IND 8 data/processed/passes.parquet results/models
uv run python scripts/03_fit.py CYL 8 data/processed/passes.parquet results/models
uv run python scripts/04_simulate.py            # 15 synthetic sets into data/sim/
uv run python scripts/04_fit_and_score_sim.py   # 75 fits and 90 scorings, about 20 minutes
uv run python scripts/05_make_tables.py --config configs/simulation.yaml
```

The settings are in `configs/simulation.yaml`. The tables are `results/tables/sim_*.csv`
and the figure is `results/figures/sim_paired_difference.pdf`.

## License

The code in this repository is released under the MIT License (see `LICENSE`). The
license covers the code only. It does not cover the StatsBomb data.
