# Data card

<img src="../paper/logos/statsbomb_logo.png" alt="StatsBomb logo" width="240">

Data source: **StatsBomb** ([StatsBomb Open Data](https://github.com/statsbomb/open-data)).

## Licence

The data are provided under the StatsBomb Public Data User Agreement (`LICENSE.pdf` in the
data repository). Its obligations for this project:

- The data must not be distributed, reproduced or passed to a third party. So the raw
  files and the tables with one row per pass or action are not in this repository. Only
  aggregated counts and figures are.
- No commercial use of the data or of an analysis made from them.
- A publication of an analysis made from the data must name StatsBomb as the source and
  show the StatsBomb logo.

## Source and versions

| Item | Value |
|---|---|
| Data repository | `hudl/open-data` (github.com/statsbomb/open-data redirects to it) |
| Pinned commit | `4b73468fc5b0f1950f9f66fada70ad3a4f9327cb` |
| Raw files | 1,621 (6 match lists, 1,615 event files) |
| Master seed | 20261115 |
| Config | `configs/experiment.yaml`, SHA-256 `f7043089545b5d734c78c4e01fb9f91bb42bc25af9222592cf8ad184320bdc0c` |
| Code version | `3ad37572e8aac346667c574979cf769e97f6c05a` |
| `passes.parquet` SHA-256 | `46e07f4211d8b176a51dfafa6f459e797ce0b38ee8f18e7aece508a16d1d974e` |
| `actions.parquet` SHA-256 | `be3b1ebc49e94014540cbca9c4c0b392f1b249938176cd0d25e4b12b471829f6` |
| Split mapping SHA-256 | `5e896e152fea5b35cde206a5baf8919aa09d3192c1d6c95a15aadbf26d08207d` |

The split hash is the SHA-256 of the canonical JSON of the mapping match_id → split
(sorted keys, separators `,` and `:`). It is stored in `splits.json` next to the mapping.

## Matches by competition and split

Split by match, in time order, inside each core competition: sort by (match_date,
kick_off, match_id), then the first floor(0.70 n) matches are `train`, the next
floor(0.15 n) are `val` and the rest are `test`. The two external competitions are never
used for fitting and have the split `external`.

| Competition | train | val | test | external | total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Premier League | 266 | 57 | 57 | 0 | 380 |
| La Liga | 266 | 57 | 57 | 0 | 380 |
| Serie A | 266 | 57 | 57 | 0 | 380 |
| Ligue 1 | 263 | 56 | 58 | 0 | 377 |
| Bundesliga | 0 | 0 | 0 | 34 | 34 |
| FIFA World Cup 2018 | 0 | 0 | 0 | 64 | 64 |
| Total | 1,061 | 227 | 229 | 98 | 1,615 |

## Open-play passes by competition and split

| Competition | train | val | test | external | total |
| --- | ---: | ---: | ---: | ---: | ---: |
| Premier League | 229,910 | 48,479 | 49,093 | 0 | 327,482 |
| La Liga | 223,327 | 48,091 | 50,035 | 0 | 321,453 |
| Serie A | 228,096 | 50,012 | 50,643 | 0 | 328,751 |
| Ligue 1 | 229,771 | 49,271 | 51,663 | 0 | 330,705 |
| Bundesliga | 0 | 0 | 0 | 26,735 | 26,735 |
| FIFA World Cup 2018 | 0 | 0 | 0 | 57,369 | 57,369 |
| Total | 911,104 | 195,853 | 201,434 | 84,104 | 1,392,495 |

## Filters

The filters are applied in this order. Each row gives the number of passes removed.

| Step | Premier League | La Liga | Serie A | Ligue 1 | Bundesliga | FIFA World Cup 2018 | total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| all events of type Pass | 368,619 | 365,288 | 373,667 | 374,239 | 30,934 | 62,881 | 1,575,628 |
| removed by A: set-piece pass (Corner, Free Kick, Goal Kick, Throw-in, Kick Off) | 38,934 | 41,016 | 41,824 | 40,883 | 3,885 | 4,914 | 171,456 |
| removed by B: outcome Unknown or Injury Clearance | 1,757 | 2,399 | 2,706 | 2,278 | 262 | 425 | 9,827 |
| removed by C: length below 1.0 m after dequantization | 446 | 420 | 386 | 373 | 52 | 173 | 1,850 |
| open-play passes kept | 327,482 | 321,453 | 328,751 | 330,705 | 26,735 | 57,369 | 1,392,495 |

`completed` is 1 if `pass.outcome` is absent and 0 for Incomplete, Out and Pass Offside.

## Observed values of `pass.type`

All events of type Pass, before any filter. `(absent)`, Recovery and Interception are
open play. The other five values are set pieces. The league columns count the training
matches only. The last column counts all matches of the six competitions, so it is the
full list of observed values.

| pass.type | Premier League (train) | La Liga (train) | Serie A (train) | Ligue 1 (train) | all 1,615 matches |
| --- | ---: | ---: | ---: | ---: | ---: |
| (absent) | 200,892 | 194,974 | 202,916 | 203,772 | 1,229,353 |
| Recovery | 28,852 | 26,326 | 25,697 | 26,076 | 160,597 |
| Throw-in | 12,351 | 12,450 | 11,775 | 12,805 | 74,200 |
| Free Kick | 6,439 | 8,344 | 9,015 | 7,813 | 47,038 |
| Goal Kick | 4,430 | 4,359 | 4,756 | 4,299 | 26,464 |
| Corner | 2,847 | 2,688 | 2,715 | 2,507 | 16,409 |
| Interception | 1,708 | 3,974 | 1,637 | 1,707 | 14,222 |
| Kick Off | 1,224 | 1,237 | 1,205 | 1,158 | 7,345 |

## Observed values of `pass.outcome`

All events of type Pass, before any filter. Same columns as in the table above.

| pass.outcome | Premier League (train) | La Liga (train) | Serie A (train) | Ligue 1 (train) | all 1,615 matches |
| --- | ---: | ---: | ---: | ---: | ---: |
| (absent) | 198,149 | 191,818 | 200,427 | 200,484 | 1,209,096 |
| Incomplete | 52,636 | 53,821 | 50,829 | 51,467 | 315,924 |
| Out | 5,339 | 5,394 | 4,788 | 5,011 | 31,155 |
| Unknown | 1,392 | 1,740 | 1,910 | 1,731 | 10,372 |
| Pass Offside | 972 | 1,214 | 1,211 | 1,005 | 6,551 |
| Injury Clearance | 255 | 365 | 551 | 439 | 2,530 |

## Coordinates and dequantization

StatsBomb records x in [0, 120] and y in [0, 80], and the acting team attacks toward
x = 120. Metres: `X = x · 105/120`, `Y = (80 − y) · 68/80`. Length `r = ‖e − s‖`,
`ell = log r`, direction `theta = atan2(e_y − s_y, e_x − s_x)` in (−π, π]. `theta = 0`
points at the opponent goal and `theta = +π/2` points to the left of the attacking team.

The coordinates are recorded on a grid with step h (StatsBomb units). h is the largest
tested step for which at least 99.9% of the coordinates are multiples of the step. For a
core competition it is measured on the training matches only. Start x, start y, end x and
end y gave the same step in each competition and in each match that was used.

| Competition | h | measured on | matches used | share on the grid |
| --- | ---: | ---: | ---: | ---: |
| Premier League | 0.1 | training matches | 266 | 1.0000 |
| La Liga | 0.1 | training matches | 266 | 1.0000 |
| Serie A | 0.1 | training matches | 266 | 1.0000 |
| Ligue 1 | 0.1 | training matches | 263 | 1.0000 |
| Bundesliga | 0.1 | own matches | 34 | 1.0000 |
| FIFA World Cup 2018 | 1 | own matches | 64 | 1.0000 |

Uniform noise U(−h/2, +h/2) is added to each of the 4 recorded coordinates of a pass.
Then the point is clipped to [0, 120] × [0, 80] and converted to metres. Passes with
r < 1.0 m after this step are dropped (filter C). The recorded values without noise are
kept in the `sb_*` columns.

Seed scheme: `numpy.random.SeedSequence(entropy=master_seed, spawn_key=(crc32('dequantization'), match_id)); one generator (numpy default_rng, PCG64) per match; one call uniform(-0.5, 0.5, size=(n, 4)) for the n open-play passes of the match that remain after filters A and B, in event index order, columns (start x, start y, end x, end y); noise = h * draw`. The noise of a match does not depend on the
other matches in the build or on their order.

## Known properties of the raw data

These points do not change the build. They are listed because a model can pick them up.
Counts of passes use the training split, apart from the row count in point 2.

**1. Recorded values start at one grid step, not at 0.** Range of the recorded pass
coordinates, on the matches that were used to measure h:

| Competition | smallest x | largest x | smallest y | largest y |
| --- | ---: | ---: | ---: | ---: |
| Premier League | 0.1 | 120 | 0.1 | 80 |
| La Liga | 0.1 | 120.9 | 0.1 | 80.4 |
| Serie A | 0.1 | 120 | 0.1 | 80 |
| Ligue 1 | 0.1 | 120 | 0.1 | 80 |
| Bundesliga | 0.1 | 120 | 0.1 | 80 |
| FIFA World Cup 2018 | 1 | 120 | 1 | 80 |

For FIFA World Cup 2018 (h = 1) the noise is
±0.5 unit, which is 0.44 m along X and
0.42 m along Y. A range that starts at one step and ends at
the pitch size suggests that a recorded value may be the label of a grid cell and not a
rounded position. The noise is centred on the recorded value, as the design says.

**2. Passes recorded outside the pitch.** Open-play passes with a recorded coordinate
outside the pitch, all splits: 11 in La Liga. Recorded values:
x = 120.2 to 120.9 (pitch: 0 to 120); y = 80.4 (pitch: 0 to 80). These points are clipped to the border, so they move by more
than half a grid step.

**3. Points exactly on a border.** A value recorded on a border leaves the pitch for half
of the noise draws and is then clipped back. 3,712 training passes
(0.41%) have a start or an end exactly on a border:

| Border | start on it | end on it |
| --- | ---: | ---: |
| X = 0, own goal line | 0 | 0 |
| X = 105, opponent goal line | 20 | 1,844 |
| Y = 0, right touch line | 68 | 1,785 |
| Y = 68, left touch line | 0 | 0 |

**4. Ripple along x.** The number of training passes per 1-unit bin of the recorded start
x is not smooth. Bins that are higher than their three neighbours on each side, between
x = 30 and x = 90: 35, 42, 49, 56, 63, 70, 77, 84.
Counts around the halfway line (x = 60), four leagues pooled:

| recorded x | pass starts | carry starts |
| --- | ---: | ---: |
| 50 to 51 | 14,705 | 11,953 |
| 51 to 52 | 13,313 | 10,705 |
| 52 to 53 | 12,330 | 9,886 |
| 53 to 54 | 11,976 | 9,676 |
| 54 to 55 | 13,637 | 10,748 |
| 55 to 56 | 18,083 | 14,202 |
| 56 to 57 | 20,041 | 16,352 |
| 57 to 58 | 15,756 | 13,229 |
| 58 to 59 | 9,088 | 7,695 |
| 59 to 60 | 6,091 | 5,035 |
| 60 to 61 | 5,854 | 4,827 |
| 61 to 62 | 8,591 | 7,162 |
| 62 to 63 | 15,597 | 12,736 |
| 63 to 64 | 19,133 | 15,546 |
| 64 to 65 | 17,354 | 14,276 |
| 65 to 66 | 13,038 | 10,875 |
| 66 to 67 | 10,188 | 8,573 |
| 67 to 68 | 10,509 | 8,826 |
| 68 to 69 | 11,942 | 10,206 |
| 69 to 70 | 12,801 | 10,793 |

Lowest bin in this range and its count divided by the count of the highest bin:

| Competition | lowest bin (passes) | lowest / highest | lowest bin (carries) | lowest / highest |
| --- | ---: | ---: | ---: | ---: |
| Premier League | 59 | 0.27 | 60 | 0.28 |
| La Liga | 60 | 0.31 | 60 | 0.31 |
| Serie A | 60 | 0.29 | 60 | 0.30 |
| Ligue 1 | 60 | 0.29 | 60 | 0.30 |
| All four leagues | 60 | 0.29 | 60 | 0.30 |

The pattern is in the recorded values, before any noise, and it shows as stripes in the
heat map below.

**5. Neighbouring grid cells differ in frequency.** Count the training passes per 0.1-cell
of the recorded start x. For two cells next to each other, the median difference of the
two counts is 26% of their mean. Counting noise alone would give
about 4%. The dequantization noise spreads each value over its own cell
only, so this pattern stays in the data at the scale of 0.1 unit (about 9 cm).

## Action table

`actions.parquet` holds all passes (also set pieces), carries and shots, without noise,
for the expected-threat surface. `success`: pass, outcome absent; carry, always true;
shot, goal. Rows by competition:

| Action | Premier League | La Liga | Serie A | Ligue 1 | Bundesliga | FIFA World Cup 2018 | total |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Carry | 276,949 | 276,171 | 280,820 | 283,256 | 21,991 | 50,521 | 1,189,708 |
| Pass | 368,619 | 365,288 | 373,667 | 374,239 | 30,934 | 62,881 | 1,575,628 |
| Shot | 9,908 | 9,168 | 9,998 | 8,814 | 840 | 1,706 | 40,434 |

## Training split only

All numbers and figures below use the training split of the four core competitions.
No statistic of the validation, test or external rows is shown in this card, apart from
the counts above.

Completion rate:

| Competition | passes | completion rate |
| --- | ---: | ---: |
| Premier League | 229,910 | 0.7796 |
| La Liga | 223,327 | 0.7659 |
| Serie A | 228,096 | 0.7829 |
| Ligue 1 | 229,771 | 0.7854 |
| All core competitions | 911,104 | 0.7785 |

Open-play passes per match:

| Competition | matches | min | median | mean | max |
| --- | ---: | ---: | ---: | ---: | ---: |
| Premier League | 266 | 657 | 862 | 864.3 | 1,108 |
| La Liga | 266 | 584 | 832 | 839.6 | 1,137 |
| Serie A | 266 | 579 | 854 | 857.5 | 1,180 |
| Ligue 1 | 263 | 591 | 863 | 873.7 | 1,287 |
| All core competitions | 1,061 | 579 | 854 | 858.7 | 1,287 |

![Start positions](figures/data_start_heatmap.png)

![Directions](figures/data_direction_rose.png)

![Lengths](figures/data_length_hist.png)
