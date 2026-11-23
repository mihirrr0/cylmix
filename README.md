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

Data source: StatsBomb. This project uses
[StatsBomb Open Data](https://github.com/statsbomb/open-data).

The data is not included in this repository. Its use is subject to the StatsBomb Public
Data User Agreement (`LICENSE.pdf` in the data repository), which does not allow
redistribution or commercial use of the data.

## License

The code in this repository is released under the MIT License (see `LICENSE`). The
license covers the code only. It does not cover the StatsBomb data.
