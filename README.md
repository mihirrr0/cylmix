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
uv run python scripts/03_fit.py IND 8 data/processed/passes.parquet results/models/sim/generators \
    --numerics configs/numerics_simulation.yaml
uv run python scripts/03_fit.py CYL 8 data/processed/passes.parquet results/models/sim/generators \
    --numerics configs/numerics_simulation.yaml
uv run python scripts/04_simulate.py            # 15 synthetic sets into data/sim/
uv run python scripts/04_fit_and_score_sim.py   # 75 fits and 90 scorings, about 20 minutes
uv run python scripts/05_make_tables.py --config configs/simulation.yaml
```

The settings are in `configs/simulation.yaml`. The study was run with an earlier start
rule (10 short runs of 20 EM iterations, the best 3 run on all rows, stop tolerance
1e-6). These controls are kept in `configs/numerics_simulation.yaml`, and the two
generator fits are kept in `results/models/sim/generators/`, so the study can be built
again as it was. The main experiment uses `configs/numerics.yaml`. The tables are `results/tables/sim_*.csv`
and the figure is `results/figures/sim_paired_difference.pdf`.

## Main experiment: fits, scores and controls

One script runs the main experiment in stages. Each stage runs one task at a time (a
fit with 4 threads or a scoring with 8), writes one log file per task to
`data/logs/main/`, and prints a table of its tasks at the end. The table is also written
to `results/main_run_summary.json`.

```
uv run python scripts/run_main_experiment.py fit         # 24 models on the training split
uv run python scripts/run_main_experiment.py score-val   # every model on the validation split
uv run python scripts/run_main_experiment.py controls    # floor, direction shuffle, second fits
uv run python scripts/run_main_experiment.py final       # test and external split, one time
```

**How a model is fitted.** All families use one start rule (`configs/numerics.yaml`):
30 seeds are run with EM to convergence on a random subsample of 100,000 training
passes, the 3 seeds with the highest subsample log-likelihood are continued on all
training passes, and the one with the highest training log-likelihood is kept. EM stops
when the mean log-likelihood changes by less than 1e-8 (relative). The fit report
`results/models/<name>.fit.json` holds the subsample log-likelihood, status and
iterations of all 30 search runs and the training log-likelihood of the 3 final runs.

**A stage can be started again.** A task is skipped when its outputs exist and belong
to the present inputs: the same passes file, seed and controls for a fit
(`controls_sha256` in the fit report), the same model file and scoring controls for a
scoring. An output that was made with other controls is reported as `stale`. It is not
used and not replaced, unless `--overwrite-stale` is given.

**Controls** (`results/controls/`):

| File | Content |
|---|---|
| `floor.json` | every fitted model minus the one-component model IND-1 on the validation split |
| `nc1.json` | direction shuffle: theta is permuted across passes, inside the training split and inside the validation split; CYL-8 minus IND-8 on the score `J`, with a match bootstrap interval that must contain 0 |
| `seed_replicate.json` | the IND and CYL models of the four budgets fitted a second time with other seed streams (another subsample, other starts); per budget the difference CYL minus IND on `F_B` for all four pairs of fits |

The control models are in `results/models/controls/` and `results/models/replicate/`, and
their scores in the sub-folders of the same names. The tables below do not read them.

**Final scoring.** The stage `final` reads the locked splits. It starts only when the
git tree has no change in a tracked file and the 24 model files and fit reports are in
the commit. It scores each model once on `test` and once on `external`, adds one row per
scoring to `results/test_access_log.csv`, and refuses a model and split that has a row
in this log or an output file. Its table goes to `results/main_final_summary.json`.

## Main experiment: tables and figures

The main experiment has 24 models (`configs/budgets.yaml`): IND, CYL, HIERF, HIERI and
GMM4 at four parameter budgets, and IND-K for the comparison at equal K. Once the models
are fitted (`scripts/03_fit.py`) and scored on a split (`scripts/score_model.py`), one
command builds every table and figure of that split:

```
uv run python scripts/05_make_tables.py --config configs/main_experiment.yaml --split val
uv run python scripts/05_make_tables.py --config configs/main_experiment.yaml --split test
```

The code reads the fit reports (`results/models/<name>.fit.json`), the per-pass score
tables (`data/scores/<name>__<split>.parquet`) and the score summaries
(`results/scores/<name>__<split>.json`). It never reads the table of passes. The split
`test` also reads the score files of the split `external` and needs a clean git tree.

Outputs, in `results/tables/main/<split>/` and `results/figures/main/<split>/`:

| File | Content |
|---|---|
| `table1_budgets` | per budget and family: mean `J_B`, `A_B`, `D_B`, `L_B`, `F_B` and the difference to IND of the same budget |
| `tableS1_budgets_raw` | the same for the raw scores `J`, `A`, `D`, `L`, `F` |
| `table2_equal_k` | CYL-K minus IND-K for K = 4, 8, 16, 32 |
| `table3_external` | `F_B` and `J_B` for the Bundesliga and the World Cup 2018 (split `test` only) |
| `table4_leak` | `1 - P(feasible)` with its Monte Carlo standard error, and the mean of `1 - G(s)` |
| `table5_fits` | fit report per model: status, iterations, safeguards, final runs and their range, time |
| `tableS2_competitions` | Table 1 for each of the four leagues |
| `paired_differences.csv` | every paired difference of the tables, one row each |
| `h1_validation_preview` (`val`), `h1_verdict` (`test`) | the decision rule of H1 with the numbers of each budget (JSON and text) |
| `figure1_forecast_vs_parameters` | `F_B` against the number of free parameters, all models |
| `figure2_difference_by_budget` | CYL minus IND per budget, one panel per score |
| `metadata.json` | seeds, config, git commit, SHA-256 of all inputs, results of the checks |

Each table is a CSV file with unrounded numbers and a LaTeX file (`booktabs`) with
rounded ones; a table with one block per competition has one LaTeX file per competition.
Each figure is a PDF, a PNG and a CSV file with the plotted numbers.

Differences are "model minus IND" on the same passes. The interval is the 95% percentile
interval of a bootstrap over whole matches, drawn inside each competition, with 5,000
resamples. Its random stream is
`numpy.random.SeedSequence(master_seed, spawn_key=(crc32("bootstrap"), k))` for all
passes of a split and `(crc32("bootstrap"), k, competition_id)` for one competition,
with `k` = 51 (`val`), 52 (`test`), 53 (`external`) from `configs/main_experiment.yaml`.
So every comparison on the same passes uses the same resampled matches.

The build stops with an error if the models were not scored on the same passes in the
same order, if `J = A + D + L`, `F = D + L` or the same identities of the `_B` scores
fail by more than 1e-9 in any row, or if a file of one of the 24 models is missing. The
scores ending in `_B` use the feasible passes only; the tables state `n` and `n_feasible`.

The decision rule of H1 is defined on the test split. A run with `--split val` writes
`h1_validation_preview`, which applies the same rule to the validation split and is
labelled as a preview.

## License

The code in this repository is released under the MIT License (see `LICENSE`). The
license covers the code only. It does not cover the StatsBomb data.
