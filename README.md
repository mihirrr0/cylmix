# cylmix

Cylindrical mixture models for soccer passes.

## Research question

A pass has a start position, a length and a direction. A mixture model describes passes
as a sum of K typical patterns, the components. This project asks: when the direction is
linked to the start and the length inside each component, is the model a better tool for
decisions (for example, where the next pass will go) than a model without this link? The
models are compared at the same number of free parameters (GMM4 cannot match it exactly and
is within 5%).

| Model family | Inside one component |
|---|---|
| IND | a Gaussian on start x, start y and log-length with a full covariance, times a separate von Mises distribution (a bell curve on the circle) for the direction |
| CYL | the same, but the mean of start and length moves with the direction |
| HIERF, HIERI | as IND, with three direction curves per component; HIERF is fitted in one step, HIERI in two steps (the recipe of SoccerMix in our representation) |
| GMM4 | a Gaussian on start x, start y, end x and end y; no angle |

**IND is not fully independent.** It links start and length. Only the direction is
independent inside a component. So CYL against IND tests one thing: the link of the
direction to the start and the length.

`CYL-16` means the family CYL with K = 16 components. The four parameter budgets B1 to B4
are q = 71, 143, 287 and 575 free parameters (`configs/budgets.yaml`).

## Main result

The main score is `F_B`: the mean log density of where a pass goes, given its start, for
passes that stay on the pitch. Higher is better, and the unit is nats per pass. The rule
for the main claim (H1) was fixed before any result: "helps" if the 95% interval of
CYL − IND on the test split is above 0 at three or four of the four budgets.

**Verdict: the link helps.** At the same number of parameters CYL forecasts better than
IND at all four budgets on the test split and on the validation split; on the two external
sets the interval contains 0 in 3 of 8 cases.

| Budget | q | CYL model | IND model | CYL − IND, `F_B`, test | CYL − GMM4, `F_B`, test (post hoc) |
|---|---|---|---|---|---|
| B1 | 71 | CYL-4 | IND-6 | +0.0191 [0.0162, 0.0219] | −0.0092 [−0.0123, −0.0062] |
| B2 | 143 | CYL-8 | IND-12 | +0.0094 [0.0073, 0.0116] | −0.0313 [−0.0346, −0.0281] |
| B3 | 287 | CYL-16 | IND-24 | +0.0375 [0.0352, 0.0399] | −0.0077 [−0.0099, −0.0056] |
| B4 | 575 | CYL-32 | IND-48 | +0.0260 [0.0241, 0.0278] | +0.0033 [0.0016, 0.0051] |

Brackets are 95% intervals of a bootstrap over matches (201,434 test passes, 229 matches).
The GMM4 models are GMM4-5, -10, -19 and -38 with q = 74, 149, 284 and 569. "Post hoc"
means: this comparison was fixed after the test results were known.

Limits of this result:

- **The cylindrical form is not needed for the gain.** In the post hoc comparison GMM4 is
  better than CYL at B1 to B3 on test and validation, and at all four budgets on both
  external sets. CYL is ahead only at B4 on test, and not on validation
  (+0.0016 [−0.0003, 0.0035]). In the score of the whole pass, `J_B`, the two are level at
  B4 on test (−0.0005 [−0.0023, 0.0014]) and GMM4 is ahead on validation
  (−0.0022 [−0.0042, −0.0002]).
- **The external sets agree only in part.** The interval of CYL − IND contains 0 at B1 and
  B2 on the Bundesliga (34 matches) and at B2 on the World Cup 2018 (64 matches). The five
  other cases are above 0.
- **The gain at B1 depends on the IND-6 solution.** A second fit of IND-6
  from another seed has a higher `F_B` on validation. Against it the validation gain of CYL-4
  falls from +0.0179 to +0.0039 (no interval, not scored on test). At B2 to B4 the validation gain moves by at most
  0.0024 between the fits.
- **The gain is small.** +0.0375 nats means a forecast density that is 1.038 times higher
  (geometric mean).

For decisions there is no single verdict. The gain of CYL over IND shows in the forecast of
the end zone. It shows in part in pass completion. It does not show in the predicted
endpoint value, in team scouting or in player retrieval. The sections below give the
numbers. The external sets were not used for the decision metrics.

Source files: `h1_verdict.txt`, `table1_budgets.csv` and `table3_external.csv` in
`results/tables/main/test/`, `results/tables/posthoc/{val,test}/phase5_cyl_minus_gmm4.csv`
and `results/controls/seed_replicate.json`.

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
results/models/    fitted parameters and fit reports (JSON)
results/tables/    tables (CSV, LaTeX)
results/figures/   figures (PDF, PNG)
results/           also score summaries, controls and the run records of each analysis
data/              raw data, processed data and per-pass files (not in the repository)
```

## What can be run again

**The committed test tables are the record.** The test split and the external sets are
locked. Each analysis read them only in its own final stage, after a commit of the code, and
each final stage was run once:

| Analysis | Final stage |
|---|---|
| Main experiment (test and external) | `scripts/run_main_experiment.py final` |
| Destination forecast | `scripts/06a_destination.py <stage> --split test --final` |
| Pass completion | `scripts/06b_xpass.py final` |
| Team scouting, player retrieval | `scripts/06c_scouting.py final`, `scripts/06c_retrieval.py final` |
| Post hoc analyses (test and external) | `scripts/06d_posthoc.py final`, `scripts/06d_xpass.py final` |

`results/test_access_log.csv` has one row for each read of a locked split. The final stages
are not meant to run again. They cannot run a second time in a fresh copy of the repository:
this log and the records of the finished runs are part of it, and the stages refuse a read
that is in them. The per-pass
files behind the test tables are not in the repository, because the data licence does not
allow it. So there is no command that builds everything again.

What a reader can do:

1. Download the data and build the table of passes (section "Data").
2. Fit the models (stage `fit`). The fitted models are in `results/models/`, so this stage
   skips them if the table of passes is the same. To fit one again, give
   `scripts/03_fit.py` another output folder, and score the new model file with
   `scripts/score_model.py <model file> --split val --name <new name>`.
3. Score the models on the validation split (stage `score-val` with `--overwrite-stale`).
   The option is needed in a fresh copy: the score summaries are in the repository and the
   per-pass scores are not, so each scoring is reported as `stale`. The same holds for the
   stage `controls`.
4. Build the validation tables and figures of every analysis with the commands below.

These steps write to `results/`, so `git diff` shows the difference to the committed files.
Records with a date, a run time or a commit will differ.

## Data

<img src="paper/logos/statsbomb_logo.png" alt="StatsBomb logo" width="240">

Data source: **StatsBomb**. This project uses
[StatsBomb Open Data](https://github.com/statsbomb/open-data): the 2015/16 season of the
Premier League, La Liga, Serie A and Ligue 1 for fitting and testing, and the Bundesliga
2015/16 and the FIFA World Cup 2018 as external test sets.

The data are not included in this repository and are not redistributed. Their use is
subject to the StatsBomb Public Data User Agreement (`LICENSE.pdf` in the data
repository), which does not allow redistribution or commercial use of the data. No file
here has one row per pass or action. Only aggregated counts, tables, fitted parameters and
figures are stored (see `results/data_card.md`).

```
uv run python scripts/01_download.py        # about 470 MB on disk, into data/raw/
uv run python scripts/02_build_dataset.py   # writes data/processed/ and the data card
```

The download reads one fixed commit of the data repository (`configs/experiment.yaml`). The
build writes `passes.parquet` (one row per open-play pass, in metres), `actions.parquet`
(passes, carries and shots) and `splits.json` (the split of each match). A second run gives
the same files byte for byte. `results/data_card.md` describes the filters and the split.

## Simulation study

Before the real experiment, the full pipeline runs on synthetic passes with a known
truth. Three generators are built from fits on the training split: samples of the fitted
IND-8 (no link of the direction), samples of the fitted CYL-8 (a link), and samples of the
fitted IND-8 kept only when the pass is on the pitch (a link from the pitch boundary
only). Each has 5 seeds, 200,000 training passes and 50,000 held-out passes.

```
uv run python scripts/04_simulate.py            # 15 synthetic sets into data/sim/
uv run python scripts/04_fit_and_score_sim.py   # 75 fits and 90 scorings, about 20 minutes
uv run python scripts/05_make_tables.py --config configs/simulation.yaml
```

The fits behind the generators are in `results/models/sim/generators/`. The settings are in
`configs/simulation.yaml`. The study used an earlier start rule, which is kept in
`configs/numerics_simulation.yaml`. The tables are `results/tables/sim_*.csv` and the
figure is `results/figures/sim_paired_difference.pdf`.

Result, CYL-8 − IND-8 in `F_B`, mean of 5 seeds: −0.00007 without a link (no interval above
0) and +0.0795 with a link (all 5 intervals above 0). With the boundary alone, the score
`F`, which ignores the pitch, shows a false gain (+0.0115) and `F_B` does not (−0.0027).
This is why `F_B` is the main score.

## Main experiment: fits, scores and controls

One script runs the main experiment in stages. The record of the last run is
`results/main_run_summary.json` (stage `final`: `results/main_final_summary.json`).

```
uv run python scripts/run_main_experiment.py fit                           # 24 models, training split
uv run python scripts/run_main_experiment.py score-val --overwrite-stale   # every model, validation split
uv run python scripts/run_main_experiment.py controls --overwrite-stale    # floor, direction shuffle, second fits
uv run python scripts/run_main_experiment.py final                         # test and external, done once (locked)
```

**How a model is fitted.** All families use one start rule (`configs/numerics.yaml`):
30 seeds are run with EM to convergence on a random subsample of 100,000 training
passes, the 3 seeds with the highest subsample log-likelihood are continued on all
training passes, and the one with the highest training log-likelihood is kept. EM stops
when the mean log-likelihood changes by less than 1e-8 (relative). The fit report
`results/models/<name>.fit.json` records all of these runs.

**A stage can be started again.** A task is skipped when its outputs exist and belong to the
present inputs. An output made with other controls, or a score summary without its per-pass
file, is reported as `stale` and is neither used nor replaced, unless `--overwrite-stale` is
given.

**Controls** (`results/controls/`, validation split only):

| File | Content |
|---|---|
| `floor.json` | every fitted model minus the one-component model IND-1 |
| `nc1.json` | direction shuffle: the direction is permuted across passes, inside the training split and inside the validation split; the interval of CYL-8 minus IND-8 on the score `J` must contain 0 |
| `seed_replicate.json` | the IND and CYL models of the four budgets fitted a second time with other seeds; per budget CYL minus IND on `F_B` for all four pairs of fits |

Their models are in `results/models/controls/` and `results/models/replicate/`.

## Main experiment: tables and figures

The main experiment has 24 models (`configs/budgets.yaml`): the five families at four
budgets, and IND-K for the comparison at equal K. When the models are scored, one command
builds every table and figure of the split:

```
uv run python scripts/05_make_tables.py --config configs/main_experiment.yaml --split val
```

The test tables were built by the same command with `--split test`, from the per-pass
scores of the stage `final`. Outputs are in `results/tables/main/<split>/` and
`results/figures/main/<split>/`:

| File | Content |
|---|---|
| `table1_budgets` | per budget and family: mean `J_B`, `A_B`, `D_B`, `L_B`, `F_B` and the difference to IND of the same budget |
| `tableS1_budgets_raw` | the same for the raw scores `J`, `A`, `D`, `L`, `F` |
| `table2_equal_k` | CYL-K minus IND-K for K = 4, 8, 16, 32 |
| `table3_external` | `F_B` and `J_B` for the Bundesliga and the World Cup 2018 (split `test` only) |
| `table4_leak` | the probability that a model puts outside the pitch |
| `table5_fits` | fit report per model: status, iterations, safeguards, final runs and their range, time |
| `tableS2_competitions` | Table 1 for each of the four leagues |
| `paired_differences.csv` | every paired difference of the tables, one row each |
| `h1_validation_preview` (`val`), `h1_verdict` (`test`) | the decision rule of H1 with the numbers of each budget (JSON and text) |
| `figure1_forecast_vs_parameters` | `F_B` against the number of free parameters, all models |
| `figure2_difference_by_budget` | CYL minus IND per budget, one panel per score |
| `metadata.json` | seeds, config, git commit, SHA-256 of all inputs, results of the checks |

Each table is a CSV file with unrounded numbers and a LaTeX file with rounded ones. Each
figure is a PDF, a PNG and a CSV file with the plotted numbers. Differences are "model
minus IND" on the same passes. The interval is the 95% percentile interval of a bootstrap
over whole matches, drawn inside each competition, with 5,000 resamples. Every comparison
on the same passes uses the same resampled matches (seed keys in
`configs/main_experiment.yaml`).

The hierarchical families forecast better than IND only at B1 and worse at B2 to B4, on test
and validation; the external sets agree except for two Bundesliga cells whose interval
contains 0 (HIERF at B3, HIERI at B1). HIERI is not a copy of SoccerMix.

## Destination forecast

**Question.** A pass starts here. In which zone does it end, and how valuable is that zone?
The pitch is cut into 192 zones (16 x 12). Each model gives a probability for each end
zone. The main reference is the **transition matrix**: for each start zone, the smoothed
shares of the end zones in the training passes. The measure is the log-loss, the mean of
−log(probability of what happened); lower is better. The **predicted endpoint value** is
the sum over the zones of the zone probability times the value of the zone. The value of a
zone is its expected threat (xT), computed from the training passes, carries and shots.

```
uv run python scripts/06a_xt.py                               # zone values and references
uv run python scripts/06a_destination.py sample --split val   # 200 passes per match
uv run python scripts/06a_destination.py convergence          # accuracy of the zone integral
uv run python scripts/06a_destination.py zones --split val
uv run python scripts/06a_destination.py metrics --split val
uv run python scripts/06a_destination.py tables --split val
uv run python scripts/06a_destination.py figures --split val
```

**Where.** Tables in `results/tables/destination/<split>/`: `metrics_by_budget` (levels),
`paired_vs_reference` (family minus IND), `paired_vs_transition` (model minus matrix),
`endpoint_value_power` (predicted endpoint value, post hoc). Figures in
`results/figures/destination/<split>/`. Zone values in `results/xt/xt_surface.csv`.
Settings in `configs/destination.yaml`.

**Result.** CYL has a lower zone log-loss than IND at all four budgets, by 0.0088 to 0.0323
nats on test, and also on validation; the level is about 4.1, so the gain is small. CYL-32
(575 parameters) is level with the transition matrix (36,672 free cells): −0.0044
[−0.0084, −0.0006] on test and −0.0012 [−0.0051, 0.0027] on validation. GMM4-38 is level
with it too. Every other mixture, IND-48 included, stays behind it. In the predicted endpoint
value the models are close to equal: on test IND has a slightly lower squared error at B1
and B2 (0.6% and 0.7%) and the intervals at B3 and B4 contain 0, while on validation B1 and
B4 contain 0, IND is ahead at B2 and CYL at B3.

## Pass completion

**Question.** How likely is it that a pass is completed? For each family one mixture is
fitted on the completed and one on the failed training passes. Bayes' rule turns the two
densities into a probability. There are three inputs:

| Input | Uses | Name in files | Known before the pass |
|---|---|---|---|
| full | start, length, direction | `full` | no |
| start + direction | start, direction | `prepass` | no, in spite of the file name: the direction comes from the recorded end point |
| start only (post hoc) | start | `start` | yes |

The reference classifiers are logistic regression, gradient boosting and a constant
forecast. IND, CYL and HIERF have classifiers at all budgets and GMM4 at B1 to B3. GMM4-38
was not fitted because of its compute time, and HIERI was not fitted. The fits are in
`results/models/xpass/`.

```
uv run python scripts/06b_fit_classes.py prepare              # completed and failed passes
uv run python scripts/06b_fit_classes.py plan                 # list of the fits and their state
uv run python scripts/06b_fit_classes.py fit --only CYL-16    # one model, both classes
uv run python scripts/06b_xpass.py references
uv run python scripts/06b_xpass.py predict --split val
uv run python scripts/06b_xpass.py metrics --split val
uv run python scripts/06b_xpass.py nc2                        # control: shuffled labels
uv run python scripts/06b_xpass.py figures --split val
```

**Where.** Tables in `results/tables/xpass/<split>/`: `metrics_full`, `metrics_prepass` and
`metrics_start` (levels, and sizes added post hoc), `paired_within_budget` (family minus IND),
`paired_vs_references`. `results/tables/xpass/inputs.csv` describes the inputs. Figures in
`results/figures/xpass/<split>/`. Settings in `configs/xpass.yaml`.

**Result.** With the full input CYL has a lower log-loss than IND at B1, B3 and B4 and a
higher one at B2 (−0.0176, +0.0033, −0.0034, −0.0090 on test; same signs on validation).
With less input CYL is better at B1 and B4 and IND at B2, and the interval at B3 contains
0, except with the start only on validation, where IND is ahead at B3. Gradient boosting is
the best classifier with every input. On test it is ahead of CYL-32 by 0.0096 (full),
0.0022 (start + direction) and 0.0011 (start only, post hoc), but it uses 6,644 to 105,834
numbers and CYL-32 uses 1,151.

**Completion above model expectation** is the completion rate of a group of passes minus
the mean forecast. It depends on the playing position: per 100 passes it is +6.7 for
goalkeepers, +3.2 for defenders, +1.2 for midfielders and −2.8 for forwards (CYL-16, test;
on validation the interval for midfielders contains 0). So a list of players by this number
partly ranks positions. It does not measure how well a player passes. The check is post hoc.

**Control.** With shuffled labels a classifier must lose its skill (area under the ROC curve
near 0.5). The first form of this control failed (one shuffle, up to 0.546). A second form
with 11 shuffles, written after that, passed. Both use the validation split and are in
`results/xpass/nc2.json`.

## Post hoc analyses

These analyses were added after the first test results were known. They are not part of H1
and have no decision rule. Settings are in `configs/posthoc.yaml`, `configs/xpass.yaml` and
`configs/xpass_seeds.yaml`.

```
uv run python scripts/06b_fit_classes.py fit --seeds configs/xpass_seeds.yaml   # seed replicates
uv run python scripts/06d_posthoc.py val   # CYL - GMM4, predicted endpoint value
uv run python scripts/06d_xpass.py val     # start only, sizes, seed spread, player tables
```

- **CYL − GMM4** (`results/tables/posthoc/<split>/`: `phase5_cyl_minus_gmm4`,
  `destination_cyl_minus_gmm4`, `xpass_cyl_minus_gmm4`). The forecast score is in "Main
  result". GMM4 has the lower zone log-loss at B2 and B3 on test and validation, and the
  two are level at B1 and B4. CYL has the higher top-1 rate (the most likely zone is the
  true one) at every budget, by 0.002 to 0.005. In completion GMM4 is better in 8 of 9
  cases (budget and input) on test and in 7 of 9 on validation; at B1 with the full input
  CYL is better on both.
- **Start-only input** (`results/tables/xpass/<split>/metrics_start`). The start alone says
  little about completion. The best classifier, gradient boosting, takes 0.0242 nats (4.7%)
  off the log-loss of a constant forecast on test, against 0.1779 with the full input.
- **Seed replicates** (`results/tables/xpass/<split>/seed_spread`). The IND and CYL
  classifiers were fitted two more times with new seeds. The sign of CYL − IND is the same
  in all 9 pairs of fits in 11 of 12 cases (budget and input), on test and on validation.
  The case that changes sign is B3 with the start only.
- **Player tables** (`results/tables/xpass/<split>/`: `players_calibration`,
  `players_reliability`, `players_top10`). Completion above model expectation is noisy for
  single players. For the 83 players with at least 300 test passes, two halves of the
  passes of a player correlate at 0.30. The tables are a check and not a ranking of players.
- **Predicted endpoint value by outcome**
  (`results/tables/destination/<split>/endpoint_value_by_outcome`). Failed passes are 21.1%
  of the test sample and carry 69.5% to 76.7% of the squared error. So this metric mostly
  measures where failed passes stop. It does not measure threat created.

## Team scouting

**Question.** We have n matches of the next opponent. How well can we forecast where they
play the ball? The fitted models stay frozen. Only the K mixing weights are learned for a
team, from the passes of its n latest training matches (n = 1, 2, 5, 10, 20):

```
N_k  = sum of the responsibilities of component k over these passes
pi_T = (N + tau * pi) / (n_passes + tau)
```

The zone forecast of the team then uses `pi_T` in place of the weights `pi` of the model;
n = 0 is the model as fitted. The baseline is the transition matrix of the team, shrunk by
row to the global matrix in the same way. The models are IND, CYL, HIERF and GMM4 at B3
(primary) and B4. For each forecaster and n, `tau` is the value of {100, 300, 1000, 3000}
with the lowest validation log-loss; a longer grid is reported next to it. The scored
passes are those of the destination forecast.

```
uv run python scripts/06c_scouting.py adapt                  # soft counts; checks the match dates
uv run python scripts/06c_scouting.py forecast --split val   # zone log-loss per pass
uv run python scripts/06c_scouting.py choose-tau             # tau and team weights
uv run python scripts/06c_scouting.py metrics --split val    # levels and paired differences
uv run python scripts/06c_scouting.py replicate              # second-seed fits, validation only
uv run python scripts/06c_scouting.py mechanism              # sanity check, not a result
uv run python scripts/06c_scouting.py figures --split val
```

**Where.** Tables in `results/tables/scouting/<split>/` (`levels`, `paired`, the same for
the longer grid, `iterated`), figures in `results/figures/scouting/<split>/`, records in
`results/scouting/`. Settings in `configs/scouting.yaml`.

**Result.** Team weights lower the zone log-loss of every mixture, but by less than 0.01
nats (at most 0.0081 with 20 matches, IND-48, test). They do not widen the lead of CYL over
IND: at B3 on test CYL − IND is −0.0323 without team data and −0.0307 with 20 matches (no
interval for the change). With two or more matches CYL-32 and GMM4-38 are ahead of the team
matrix on test and validation, by only 0.005 to 0.010 nats; every other
mixture of this analysis stays behind it.

## Player retrieval

**Question.** Can we recognise a player from the style of his passes? The 24 fitted models
stay frozen. The style vector of a player in a split is the mean responsibility of his
passes: K numbers for IND, CYL and GMM4, and 3K numbers for HIERF and HIERI. The gallery
holds the training vectors; the queries are the vectors of the same players in a later
split. For each query the gallery is ranked by L1 distance, and a tie counts against the
player. The protocol is the one of Table 1 of SoccerMix, inside one season.

```
uv run python scripts/06c_retrieval.py vectors                # style vectors, train and val
uv run python scripts/06c_retrieval.py retrieve --split val   # tables and checks
uv run python scripts/06c_retrieval.py report                 # example report of one team
```

A player is in the pool when he has at least 300 passes in the training split and at
least 100 in the query split. Two reference rows stand next to the models: a heat map (the
share of the passes of a player that start in each of the 192 zones) and random vectors
(mean of 200 draws). The intervals are 95% intervals of a bootstrap over the query players.

**Where.** Tables in `results/tables/scouting/retrieval/<split>/`: `retrieval` (top-1, -3,
-5, -10 and mean reciprocal rank), `paired` (family minus IND, CYL minus GMM4, model minus
heat map, CYL-K minus IND-K), `by_league`, and `seed_sensitivity` (validation only). The
rank of each player is in `results/scouting/retrieval/<split>/ranks.csv`. The example
report, the components that one team uses more or less than the league, is
`results/figures/scouting/team_report_CYL-16.pdf`. Settings in `configs/retrieval.yaml`.

**Result.** At an equal budget the style vectors of CYL are worse than those of IND: the
top-1 rate is lower at B2, B3 and B4 on test (14.1% against 20.5% at B3) and at B2 and B3
on validation, and the other intervals contain 0. CYL has fewer components at an equal
budget, so its vectors are shorter; at equal K the interval contains 0, except at K = 32 on
test, where CYL is worse. The highest top-1 rate on test is 26.5% (HIERF and HIERI at B4),
and the heat map has 13.4%.

## Labels in the code

Comments, docstrings and some file names point to a design document ("SPEC") that was
written before the code and later changed by numbered amendments. A copy of its last
version is in `docs/analysis_plan.md`. This key is enough to follow the comments.

| Label | Meaning |
|---|---|
| SPEC section 1, 2, 4, 5, 6 | 1: question and rule of H1. 2: data, split, test lock. 4: model families and budgets. 5: fitting. 6: scores, conditioning on the pitch, bootstrap |
| SPEC section 7.1 to 7.5 | 7.1: zone forecast. 7.2: zone values and endpoint value. 7.3: pass completion. 7.4: (a) team scouting, (b) player retrieval. 7.5: post hoc analyses |
| SPEC section 8, 9, 11 | 8: controls. 9: simulation study. 11: output files and model names |
| amendment 2 to 12 | A numbered, dated change of the design. 2, 3, 4: numerical rules of the pitch integrals. 5: start and stop rule of the fits. 6: rules of the zone metrics and zone values. 7, 8, 9: rules of the completion models, second form of the label shuffle, no GMM4-38 classifier. 10, 11: rules of scouting and retrieval. 12: post hoc analyses. None changed H1, the budgets or the split |
| SPEC version 1.2, 1.3 | The design before and after amendment 5. The simulation study keeps the fitting rule of 1.2 (`configs/numerics_simulation.yaml`) |
| thesis | J. E. Garay Vergara, "Geometry-Aware Latent Variable Models for Cylindrical Data", M.S. thesis, NYU Tandon School of Engineering, 2026. Section, equation and algorithm numbers in comments point to it |
| Phase 4, 5, 6A, 6B, 6D | Work steps in time order. 4: simulation. 5: main experiment (`phase5_` in file names). 6A: destination forecast. 6B: pass completion. 6D: post hoc analyses. The scripts `06a` to `06d` follow the same letters; `06c` is scouting and retrieval |
| gate, G3.10, G6D.3 | A check with a pass or fail rule. G3.10: a second scorer without shared code gives the same scores (`tests/independent/`). G6D.3: the density of the start alone agrees with a numerical integral |
| H1, B1 to B4 | H1: the main claim, CYL has a higher `F_B` than IND at equal budget. B1 to B4: the four parameter budgets (`configs/budgets.yaml`) |
| NC1, NC2, floor | Controls. NC1: shuffled directions. NC2: shuffled completion labels. Floor: every model against one component |
| G-IND, G-CYL, G-BND | The three generators of the simulation study: no link of the direction, link, boundary only |
| `J`, `A`, `D`, `L`, `F` | Log scores: whole pass, start location, direction, length; `J = A + D + L` and `F = D + L`. The ending `_B` means "conditioned on the pitch" |
| `xt`, `xpass`, `prepass` | Short names in code and files: zone value and endpoint value, pass completion, the input "start + direction" |

## License

The code in this repository is released under the MIT License (see `LICENSE`). The
license covers the code only. It does not cover the StatsBomb data.
