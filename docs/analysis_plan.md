# Analysis plan (SPEC): frozen technical specification

This is the analysis plan of the paper, at its last version (1.10). Code comments cite it as
"SPEC". Paths to working files that are not in this repository were removed and a few
sentences were reworded without a change of meaning; the design rules, the version history
and the content of the amendments are unchanged.

Version 1.10 (2026-12-06; version 1.9 and version 1.8 were 2026-12-03; version 1.0 was 2026-11-15, version 1.1 was 2026-11-23, version 1.2 was 2026-11-24, version 1.3 was 2026-11-30, version 1.4, version 1.5, version 1.6 and version 1.7 were 2026-12-01). This document is the single source of truth for the design.
Every phase follows it. To change it, use the amendment rule in section 12.

Notation follows the thesis (Garay 2026, chapter 3).

---

## 1. Research question

**Does a link between the position, the length and the direction of a pass, placed inside
the mixture components, give a better tool for decisions than models that keep them
independent inside components, when all models have the same number of parameters?**

Pre-specified claims to test (the answer can be "no"):

- **H1 (forecast).** At equal parameter budget, the cylindrical mixture (CYL) has a higher
  held-out forecast score `F_B` (section 6) than the independent mixture (IND).
- **H2 (decisions).** The gain of H1 also shows in the decision metrics of section 7.

Decision rule for H1, fixed before any result exists. Let Δ = `F_B`(CYL) − `F_B`(IND) on the
test set, with its 95% match-bootstrap interval, at each of the 4 budgets:

- "helps": the interval is above 0 at 3 or 4 budgets.
- "does not help": the interval contains 0 or is below 0 at 3 or 4 budgets.
- "mixed": all other cases. Then report at which budgets each model is better.

All 4 budgets are always reported. No budget is dropped after results are seen.

## 2. Data

**Source.** StatsBomb Open Data (github.com/statsbomb/open-data). Phase 1 pins one commit
SHA and records it. Phase 1 also reads the data licence and records its obligations.

**Core set (verified from the match lists on 2026-11-15): 1,517 matches, season 2015/16.**

| Competition | competition_id | season_id | Matches |
|---|---|---|---|
| Premier League | 2 | 27 | 380 |
| La Liga | 11 | 27 | 380 |
| Serie A | 12 | 27 | 380 |
| Ligue 1 | 7 | 27 | 377 |

**External test sets** (models stay frozen, scored one time, never used for fitting):
1. Bundesliga 2015/16 (9 / 27): 34 matches are listed. A league not used in training.
2. FIFA World Cup 2018 (43 / 3): 64 matches. Other teams and another year.

**Unit of analysis: one open-play pass.**
- Keep events with `type.name == "Pass"` and `pass.type` absent, `"Recovery"` or `"Interception"`.
- Drop `pass.type` in {Corner, Free Kick, Goal Kick, Throw-in, Kick Off}.
- Drop `pass.outcome` in {Unknown, Injury Clearance}.
- `completed = 1` if `pass.outcome` is absent, else 0 (Incomplete, Out, Pass Offside).
- Phase 1 must list all observed values of `pass.type` and `pass.outcome` with counts. If a
  value is not in this list, stop and record a decision.

**Second table for xT (training matches only are used for xT):** all passes (also set
pieces), carries and shots, with start, end, success flag and goal flag.

**Coordinates.** StatsBomb uses x ∈ [0,120], y ∈ [0,80], with the acting team attacking
from left to right (Phase 1 verifies this with data). Convert to metres:

- `X = x · 105/120`, `Y = (80 − y) · 68/80`. Pitch = [0,105] × [0,68].
- Start `s = (s_x, s_y)`, end `e = (e_x, e_y)`.
- Length `r = ‖e − s‖` in metres. Log-length `ℓ = log r`.
- Direction `θ = atan2(e_y − s_y, e_x − s_x)` ∈ (−π, π]. θ = 0 points at the opponent goal.
  θ = +π/2 points to the left of the attacking team.
- Unit vector `u(θ) = (cos θ, sin θ)`.

**Dequantization.** The sample match records coordinates on a 0.1-unit grid. Phase 1
measures the grid for each competition. Before conversion, add independent uniform noise
U(−h/2, +h/2) to each start and end coordinate, with h = the measured grid step. Then clip
to the pitch. One fixed seed. This makes a continuous density well defined.

**Filter.** After dequantization, drop passes with r < 1.0 m. Report the count.

**Split by match, in time order, inside each competition.** Sort matches by
(match_date, kick_off, match_id). With n matches: `n_train = floor(0.70 n)`,
`n_val = floor(0.15 n)`, `n_test = n − n_train − n_val`. Expected: 1,061 / 227 / 229 matches.
All passes of one match are in one split. Save a manifest (match_id → split) with SHA-256.

**Test lock.** Development uses train and validation only. The test set and the external
sets are scored only by the final scoring scripts of phases 5 to 7, after the code is
frozen in a commit. Each access is written in the project log. No design choice changes after
a test result is seen. A bug fix after test scoring is logged as "post-test fix".

**Master seed:** 20261115. Derive all other seeds with `numpy.random.SeedSequence` and
named child streams. Record the seeds in each result file.

## 3. Representation

One pass is `x = (z, θ)` with `z = (s_x, s_y, ℓ) ∈ R³` and `θ ∈ S¹`.
So d = 3 and m = 2, the same shape as the ocean case of the thesis (R³ × S¹).
Models are fitted in natural units (m, m, log m, rad). No standardization.

## 4. Model families

von Mises density: `vM(θ; μ, κ) = exp(κ cos(θ − μ)) / (2π I₀(κ))`.

| Name | Density p(z, θ) | Link between z and θ |
|---|---|---|
| **IND-K** | Σ_j π_j · N(z; m_j, S_j) · vM(θ; μ_j, κ_j) | only the shared label j |
| **CYL-K** | Σ_j π_j · N(z; α_j + B_j u(θ), S_j) · vM(θ; μ_j, κ_j), B_j ∈ R^{3×2} | direct, inside each component (thesis 3.1 to 3.3) |
| **HIERF-K** | Σ_j π_j · N(z; m_j, S_j) · Σ_{k=1..3} π_jk vM(θ; μ_jk, κ_jk), full joint EM | through 3 local direction components (thesis 3.4) |
| **HIERI-K** | same density as HIERF, isolated two-stage fit (thesis eq. 3.21) | same. This is the SoccerMix fitting recipe. |
| **GMM4-K** | Gaussian mixture on (s_x, s_y, e_x, e_y), full covariance | reference without circular geometry |

- IND is CYL with B_j = 0. HIER with L = 1 is the IND family (thesis eq. 4.24).
- In CYL, row 1 and 2 of B_j link the start position to the direction. Row 3 links the
  length to the direction.
- GMM4 in the common measure: `p(z, θ) = p₄(s, e) · r²` (because de = r² dℓ dθ).
- HIERI is "the SoccerMix recipe in our representation". It is not a full copy of the
  SoccerMix pipeline (no 23 action types, no outlier removal, no BIC search).

**Free parameters** `q = (K − 1) + K·c`:
c(IND) = 3 + 6 + 2 = 11. c(CYL) = 11 + 6 = 17. c(HIER, L=3) = 3 + 6 + 2 + 3·2 = 17.
c(GMM4) = 4 + 10 = 14.

**Parameter budgets (central comparison).**

| Budget | q | IND K | CYL K | HIERF / HIERI K (L=3) | GMM4 K (q) |
|---|---|---|---|---|---|
| B1 | 71 | 6 | 4 | 4 | 5 (74) |
| B2 | 143 | 12 | 8 | 8 | 10 (149) |
| B3 | 287 | 24 | 16 | 16 | 19 (284) |
| B4 | 575 | 48 | 32 | 32 | 38 (569) |

IND, CYL and HIER match exactly. GMM4 matches within 5%.

**Equal-K ablation (secondary, as in the thesis ocean study):** CYL-K against IND-K for
K ∈ {4, 8, 16, 32}. So IND is fitted for K ∈ {4, 6, 8, 12, 16, 24, 32, 48}.

## 5. Estimation

EM with exact M-steps. Per component j with responsibilities r_nj and N_j = Σ_n r_nj:

- Weights: π_j = N_j / N.
- von Mises part (IND, CYL, and each child in HIER): μ = direction of Σ_n r_nj u_n.
  κ solves `I₁(κ)/I₀(κ) = ‖Σ_n r_nj u_n‖ / N_j`. Use the exact numerical inverse (Newton
  steps with `scipy.special.ive`, start from the Best-Fisher value, thesis eq. 3.23).
- Gaussian part of IND / HIER: weighted mean and covariance.
- Gaussian part of CYL: weighted least squares of z on [1, u(θ)] (thesis Algorithm 4):
  `B = s₁₂ (s₂₂ + ε₂₂ I)⁻¹`, `α = z̄ − B ū`, `S = (1/N_j) Σ_n r_nj (z_n − α − B u_n)(…)ᵀ`.
- HIERF: thesis Algorithm 6. HIERI: stage 1 = Gaussian mixture on z. Stage 2 = weighted
  von Mises mixtures with the stage-1 responsibilities frozen.
- GMM4: `sklearn.mixture.GaussianMixture`, full covariance, k-means++ start, tolerance
  as close to the stop rule below as the library allows, and the same start rule as the
  other families (30 starts to convergence on the subsample, the best 3 continued on the
  full training set; amendment 5. Versions up to 1.2: 3 starts on the full training set).

**Numerical controls** (thesis Table 4.1 unless marked):

| Control | Value |
|---|---|
| Max EM iterations | 5,000 (amendment 5; versions up to 1.2: 1,000) |
| Stop rule | \|Δ mean log-lik\| ≤ 1e-8 · (1 + \|mean log-lik\|) (project choice, thesis uses 1e-4; amendment 5; versions up to 1.2: 1e-6) |
| Weight floor ε_π | 1e-9 |
| Covariance eigenvalue floor ε_S | 1e-6 |
| Ridge ε₂₂ | 1e-6 |
| κ range | [1e-6, 1e3] |
| Min effective size per component | 200 passes (project choice) |
| Max component re-initializations | 100 |

Each fit records: status (converged / max-iterations / numerical-failure), iterations,
number of re-initializations, and which safeguards were active. A final fit where a floor,
a clip or a re-initialization was active is flagged in the report. Failures are never
dropped silently.

**Initialization (stable start).**
1. k-means++ seeding with the cylindrical distance of thesis eq. 3.13 (λ = 1), then at most
   10 Lloyd steps (thesis Algorithm 5), on a random 100,000-pass training subsample.
2. Search on the subsample (amendment 5): 30 seeds, each run with EM to convergence on
   the subsample (the stop rule and the iteration limit of the table above). Keep the
   best 3 by converged subsample log-likelihood. (Versions up to 1.2: 10 seeds × 20 EM
   iterations, best 3.)
3. Continue these 3 to convergence on the full training set. Keep the one with the highest
   training log-likelihood. The test set and the validation set play no role here.
4. Record the training log-likelihood of all 3 final runs and the converged subsample
   log-likelihood of all 30 seeds (the spread shows the risk of the start).
5. The simulation rehearsal (Phase 4) was run with the rule of version 1.2 and keeps it.
For HIER: parents by k-means++ on z, children by k-means++ on θ inside each parent.

**Compute rule.** Measure the time of one EM iteration first and estimate the total. If
the total for a phase is above 8 hours, fit on a fixed random sample of 500,000 training
passes drawn by match, and log this as a deviation.

## 6. Scores (all in nats per pass, higher is better)

For a held-out pass n and a model:

| Symbol | Definition | Meaning |
|---|---|---|
| `J` | log p(s, ℓ, θ) | joint score |
| `A` | log p(s) | location part: where passes start |
| `D` | log p(θ \| s) = log p(s, θ) − log p(s) | direction part |
| `L` | log p(ℓ \| s, θ) = J − log p(s, θ) | length part |
| `F` | D + L = log p(ℓ, θ \| s) | forecast: where the pass goes, given its start |

`J = A + D + L` exactly. This identity is a unit test.

**How to compute the parts.** Split z into s (2 values) and ℓ (1 value) in each component:
- `p_j(s, θ)`: drop ℓ from the Gaussian. CYL: `vM_j(θ) · N(s; α_s + B_s u(θ), S_ss)`.
  IND: B = 0. HIER: `N(s; m_s, S_ss) · Σ_k π_jk vM_jk(θ)`.
- `p_j(ℓ | s, θ)`: Gaussian with mean `α_ℓ + B_ℓ u + S_ℓs S_ss⁻¹ (s − α_s − B_s u)` and
  variance `S_ℓℓ − S_ℓs S_ss⁻¹ S_sℓ`.
- `p(s, θ) = Σ_j π_j p_j(s, θ)`. `p(ℓ | s, θ) = Σ_j w_j p_j(ℓ | s, θ)` with
  `w_j = π_j p_j(s, θ) / p(s, θ)`.
- `p(s)`: closed form for IND, HIER and GMM4. For CYL: `Σ_j π_j ∫ p_j(s, θ) dθ` with the
  periodic trapezoid rule on 720 nodes (the test doubles the nodes and needs a change
  below 1e-9).
- GMM4: report `J`, `A` and `F` only (no split of F into D and L).
- Angle nodes of `p(s)` of CYL (`G(s)` has its own rule below, amendment 4):
  `θ_k = −π + (k + ½)·2π/n`, `k = 0..n−1`, equal weights `2π/n`, `n = 720`. This is the
  periodic trapezoid rule shifted by half a step, so that no node points exactly along a
  pitch edge (amendment 2).
  For CYL the same node sum gives `p(s)` in `A`, in `D` and in the divisor of `G(s)`.
  `u(θ) = (cos θ, sin θ)`; the end point is `e = s + r·u(θ)` with `r = exp(ℓ)`.
- All scoring functions accept a weight override: a vector (K) or a matrix (N × K) in
  place of π. Phases 6C and 7 need this.

**Pitch boundaries.** Feasible set 𝔽: start on the pitch, end on the pitch, r ≥ 1 m.
The boundary-respecting model is the model conditioned on 𝔽: `p_B(x) = p(x)·1[x ∈ 𝔽] / P(𝔽)`.
It gives zero probability to a pass that starts or ends off the pitch.

- `R_max(s, θ)` = distance from s to the pitch edge along θ. `ℓ_max = log R_max`. `ℓ_min = 0`.
  `R_max = sup{t ≥ 0 : s + t·u(θ) on the pitch}` (the border is on the pitch), so it is 0
  for a start on a border that points outward, and `H = 0` when `R_max ≤ 1` (amendment 2).
- `H(s, θ)` = feasible length mass in direction θ
  `= Σ_j w_j(s, θ) · [Φ_j(ℓ_max) − Φ_j(ℓ_min)]₊`, where Φ_j is the CDF of `p_j(ℓ | s, θ)`
  and `w_j` is the weight defined above.
- `G(s) = P(feasible end | s) = ∫ p(θ | s) · H(s, θ) dθ`, by the **edge-panel rule**
  (amendment 4; version 1.0 used the trapezoid rule on 720 nodes, which is too coarse
  for a start near a border). The circle of directions is cut into 8 panels: for each
  of the 4 pitch edges E (outward normal direction `θ_E` = 0 for x = 105, π/2 for y = 68,
  π for x = 0, −π/2 for y = 0; `d` = distance from s to the edge) and each side
  `σ = ±1`, the directions `θ = θ_E + σ·ψ`, `ψ ∈ [0, atan(a/d)]`, where `a` is the
  distance along the edge from the foot of s to the corner on that side (σ = +1 is the
  side of increasing θ). On a panel the ray ends on edge E, so `R_max = d / cos ψ`.
  Substitute `ψ = atan(sinh w)`: then `R_max = d·cosh w` and `dψ = dw / cosh w`, and the
  panel is `w ∈ [w_lo, w_hi]` with `w_hi = asinh(a/d)`, and `w_lo = 0` if `d ≥ 1`, else
  `w_lo = acosh(1/d)` (below it `R_max < 1` and `H = 0`). A panel with `d = 0` or
  `w_lo ≥ w_hi` gives 0. Each panel uses the Gauss-Legendre rule with 180 nodes on
  `[w_lo, w_hi]`: `G(s) = Σ_panels Σ_i ω_i / cosh(w_i) · p(θ_i | s) · H(s, θ_i)` with
  `R_max = d·cosh(w_i)` in `H` (1,440 nodes per start). `p(s)` of CYL keeps the 720
  equally spaced nodes above; `p(θ_i | s) = p(s, θ_i) / p(s)` with that `p(s)`.
- `P(𝔽)`: Monte Carlo with 5,000,000 samples from the model (report the standard error).
  A grid quadrature over s on a subsample is the cross-check in the tests.
- Parts of the conditioned model (exact):
  `A_B = A + log G(s) − log P(𝔽)`, `D_B = D + log H(s, θ) − log G(s)`, `L_B = L − log H(s, θ)`.
- **`F_B = D_B + L_B = F − log G(s)`**: forecast score among feasible destinations.
  **Primary metric.**
- `J_B = J − log P(𝔽) = A_B + D_B + L_B`. This identity is a unit test.
- The formulas of the conditioned parts hold for a pass in 𝔽. A pass outside 𝔽 has
  `J_B = −∞` (zero probability), and `F_B = −∞` when its start is on the pitch. For a
  start off the pitch `G(s) = 0` and the forecast given s is not defined (amendment 4).
- GMM4: `G(s) = ∫ [∫_0^{ℓ_max} p(ℓ, θ | s) dℓ] dθ` with `p(ℓ, θ | s) = p₄(e | s) · r²`. The
  inner integral is exact (each component is a Gaussian along the ray `e = s + r u(θ)`,
  so `∫_1^{R_max} N(s + r u; m_j(s), C_j) r dr` has a closed form). The outer integral uses
  the same nodes as the other families (the edge-panel rule above). A 2-D Cartesian quadrature of `p(e | s)` over
  the pitch (r ≥ 1 m) is the cross-check in the tests (amendment 3). Report `J_B`, `A_B`,
  `F_B` only.
  Here GMM4 has the coordinate order `(s_x, s_y, e_x, e_y)`; for component j with mean
  `(μ_s, μ_e)` and covariance blocks `Σ_ss, Σ_se, Σ_ee`: `m_j(s) = μ_e + Σ_es Σ_ss⁻¹ (s − μ_s)`,
  `C_j = Σ_ee − Σ_es Σ_ss⁻¹ Σ_se`, and `p₄(e | s) = Σ_j w_j(s) N(e; m_j(s), C_j)` with
  `w_j(s) ∝ π_j N(s; μ_s, Σ_ss)`.
- Leak metrics (realism): `1 − P(𝔽)` and the mean of `1 − G(s)` over held-out passes.
- Main tables use the conditioned parts (`A_B`, `D_B`, `L_B`). The raw parts (`A`, `D`, `L`)
  go in a supplement table.
- The models are fitted without truncation and conditioned after the fit. This is stated
  in the paper as a limitation. All families get the same treatment.

**Uncertainty.** Paired differences between two models on the same passes. Statistic =
(sum of per-pass differences) / (number of passes). Bootstrap: resample whole matches with
replacement inside each competition, B = 5,000, percentile 95% interval, fixed seed.

## 7. Decision metrics

**7.1 Where will the ball go? (opponent preparation).** Zones: 16 × 12 grid (192 zones).
The 16 cells are along the pitch length (x, 105 m, cell 6.5625 m) and the 12 cells along
the width (y, 68 m, cell 5.6667 m). `i_x = min(floor(16·x/105), 15)`,
`i_y = min(floor(12·y/68), 11)`, zone index `= 12·i_x + i_y` (0 to 191). A point on the
far border belongs to the last cell (amendment 1).
`P(zone | s)` = integral of the end-point density `p(e | s) = p(ℓ, θ | s) / r²` over the
zone (r ≥ 1 m), then divide by the sum over the 192 zones. Choose the quadrature resolution
by a convergence test (total variation change below 1e-3 on 500 passes) and record it.
The test uses the mean change over the 500 passes; the largest change is recorded too.
The resolution is the number of nodes per panel of the edge-panel rule of section 6
(amendment 4): the zone probabilities use the same directions as `G(s)`, and the mass of a
ray segment inside a zone is exact.
Cross-check: the sum before normalization equals `G(s)` within 1e-3.
Metrics: zone log-loss, multi-class Brier score, ECE (15 equal-mass bins over all pass-zone
pairs), reliability diagram.
Baselines: (a) uniform, (b) marginal end-zone frequency, (c) the practitioner tool: the
192 × 192 empirical transition matrix from training passes with add-α smoothing, α chosen
on validation from {0.01, 0.1, 1}.
Rules of the metrics (amendment 6; the same for every model and every baseline):
- **Zero rule.** Before any metric, each forecast row is floored and normalized again:
  `p_z ← max(p_z, 1e-12)`, then `p ← p / Σ_z p_z`. A zone probability can be exactly 0 in
  floating point, and then the log-loss is infinite. The number of realized end zones
  that sat below the floor is reported for each model.
- **End zone of a pass:** the zone of the end point `(e_x, e_y)` of the pass table.
  **Start zone** (baselines): the zone of `(s_x, s_y)`.
- **Zone log-loss:** mean of `−log p(realized zone)`. **Brier:** mean over passes of
  `Σ_z (p_z − y_z)²` (y is the one-hot realized zone; range 0 to 2).
- **Top-k hit rate (k = 1, 5):** with `g` = number of zones with a probability above
  that of the realized zone and `t` = number of zones with a probability equal to it
  (the realized zone counts), the credit of the pass is `min(1, max(0, (k − g) / t))`.
  This is the expected hit under a random order of tied zones (uniform gives k/192).
- **ECE:** take all N·192 pairs (forecast probability, 0/1 outcome) in row-major order
  (pass, then zone index), sort them by probability with a stable sort, cut the sorted
  list into 15 consecutive groups as `numpy.array_split` does, and
  `ECE = Σ_b (n_b / (192 N)) · |mean probability − mean outcome|`. Most pairs have a
  probability near 0, so a second number is reported as a supplement: the top-label ECE
  (the largest probability of each pass against "the realized zone is that zone", 15
  equal-mass bins by the same rule, ties of the top zone to the lowest index).
- **Baselines:** uniform = 1/192. Marginal = share of each end zone in the training
  passes. Transition matrix: `P(z' | z) = (N_zz' + α) / (N_z + 192 α)` with the counts of
  the training passes; α = the value with the lowest validation log-loss.
- **Intervals:** paired match bootstrap of section 6 on per-pass values: log-loss, Brier
  sum, top-1 and top-5 credit, squared xT error. ECE and RMSE are reported as levels.

**7.2 How much threat does it create? (xT).** Grid xT (16 × 12) from the training-match
actions with the standard value iteration (shot probability, goal probability, move
probability, move transition matrix). Forecast `E[xT(end) | s] = Σ_z P(z | s) · xT(z)`.
Compare with the realized `xT(end zone)`: RMSE and calibration by start zone.
Rules of the xT surface (amendment 6):
- Rows: `actions.parquet`, training split. Recorded coordinates in metres (no noise),
  zones by the rule of 7.1. Moves = all passes (set pieces too) and all carries. Shots =
  all shots of the table (it has no shot type, so penalties and free-kick shots count).
- For a zone z with `n_shot` shots and `n_move` moves that start in it, `n = n_shot + n_move`:
  `s_z = n_shot / n`, `m_z = n_move / n`, `g_z = goals / n_shot` (0 when `n_shot = 0`),
  `T[z, z'] = (successful moves from z that end in z') / n_move` (0 when `n_move = 0`).
  A failed move has value 0, so a row of T sums to the success rate of the moves of z.
  A move whose start or end is off the pitch is dropped and counted.
- Iteration: `xT⁰ = 0`, `xT^{t+1} = s∘g + m∘(T · xT^t)`, stop at the first t with
  `max_z |xT^{t+1} − xT^t| < 1e-8`; the surface is `xT^{t+1}`.
- The xT forecast of a pass uses the floored zone probabilities of 7.1. RMSE is over
  passes; "calibration by start zone" compares the mean forecast and the mean realized
  `xT(end zone)` of the passes of each start zone.

**7.3 Will the pass be completed? (xPass).** Fit each family two times: on completed
training passes and on failed training passes, with the K of the budget for both.
`P(complete | x) = π₁ p₁(x) / (π₁ p₁(x) + π₀ p₀(x))`, π₁ = training completion rate.
Three inputs (the third, "start only", by amendment 12; see 7.5): "full" x = (s, ℓ, θ) and "pre-pass" x = (s, θ) (no length, because the recorded
length of a failed pass is cut by the interception).
References: logistic regression (s_x, s_y, ℓ, cos θ, sin θ and pairwise products) and
`HistGradientBoostingClassifier` (same raw inputs, early stopping on validation).
Metrics: log-loss, Brier, AUC, ECE (15 equal-mass bins).
Rules of xPass (amendment 7; the same for every model and every reference):
- **Families:** IND, CYL and HIERF at the budgets B1 to B4 and GMM4 at B1 to B3
  (amendment 9: GMM4-38 is not fitted), the K of the budget for both classes (the
  classifier has 2q + 1 numbers). HIERI is not fitted here.
- **Classes:** the training passes with `completed` true (class 1) and false (class 0).
  Each class fit follows section 5 (the subsample of 100,000 rows is drawn from the rows
  of the class). The seeds use the stream keys `xpass` and the class name.
- **Prior:** `π₁ = n₁ / (n₁ + n₀)` over the training passes, `π₀ = 1 − π₁`, both inputs.
- **Log-odds:** `d(x) = log π₁ + log p₁(x) − log π₀ − log p₀(x)`, `P = 1 / (1 + e^{−d})`.
  The densities are the fitted ones in the common measure, with no pitch conditioning.
- **Pre-pass density:** `p(s, θ) = ∫ p(s, ℓ, θ) dℓ` over all ℓ, from the same class fits
  (IND, CYL, HIER: closed form; GMM4: the closed-form integral `∫₀^∞ N(s, s + r·u_θ) r dr`
  along the ray). No step of the pre-pass path reads ℓ, r or the end point.
- **Clip:** before any metric, `P ← min(max(P, 1e-12), 1 − 1e-12)`. The number of clipped
  passes is reported for each forecaster.
- **Metrics:** log-loss `= −mean(y log P + (1 − y) log(1 − P))`; Brier `= mean (P − y)²`;
  AUC with a tie counted as 1/2; ECE: sort the pairs (P, y) by P with a stable sort (rows
  in the order of the pass table), cut into 15 consecutive groups as `numpy.array_split`
  does, `ECE = Σ_b (n_b / N) · |mean P − mean y|`. All passes of the split are scored.
- **Floor:** the constant forecast `P = π₁` is reported in each table.
- **Logistic regression:** columns = the raw inputs (full: `s_x, s_y, ℓ, cos θ, sin θ`;
  pre-pass: `s_x, s_y, cos θ, sin θ`) and all pairwise products of them (15 and 10
  columns), each column standardized with its training mean and standard deviation. L2
  penalty, `C` from {0.01, 0.1, 1, 10, 100} by the validation log-loss.
- **Gradient boosting:** `HistGradientBoostingClassifier` on the raw inputs (no
  products), log-loss, at most 2,000 iterations, early stopping on the log-loss of the
  validation passes (given as `X_val`, 20 iterations without a gain), learning rate from
  {0.05, 0.1} and `max_leaf_nodes` from {15, 31, 63} by the validation log-loss. Other
  settings are the scikit-learn defaults. Both references are fitted on the training
  passes only. They see the validation labels for tuning, so their validation metrics
  are optimistic; the test metrics are the fair ones.
- **Intervals:** paired match bootstrap of section 6 on the per-pass log-loss and squared
  error. AUC difference: the same drawn matches, the AUC of both forecasters computed
  again in each resample, percentile interval. ECE is reported as a level.
- **NC2 (amendment 8):** permutation r of the `completed` column of the training passes
  (stream `xpass-nc2`; r = 0 has no further key, r = 1..10 have the key r), class fits of
  IND-8 and CYL-8 on the permuted classes, both inputs, validation passes. Two checks:
  (a) for r = 0, the AUC against one permutation of the validation labels (stream
  `xpass-nc2`, key `val`) is in [0.49, 0.51]; this is the gate of section 8, "train and
  validation separately" as in NC1. (b) against the TRUE validation labels, over the 11
  permutations r = 0..10: the mean AUC, its standard deviation s and the range are
  reported, and the 95% t interval `mean ± 2.228 · s / √11` must contain 0.5; the mean of
  "log-loss minus log-loss of the constant π₁" is reported with the same interval. One
  permutation alone is not a test against the true labels: the AUC has no scale, so a
  log-odds function that differs from 0 only by fit noise gets an AUC far from 0.5 when
  the noise happens to point along a strong predictor (the length).

**7.4 Can we learn a team or a player quickly? (scouting).**
(a) Team forecast with few matches. Components stay frozen. Team weights from the n most
recent training matches of the team, n ∈ {1, 2, 5, 10, 20}:
`π^T = (N^T + τ π) / (n^T + τ)`, τ chosen on validation from {100, 300, 1000, 3000}.
Score: zone log-loss on the test matches of the team. Baseline: team transition matrix
shrunk to the global matrix in the same way. Budget B3 (primary) and B4 (sensitivity).
(b) Player retrieval (SoccerMix Table 1 protocol inside one season). Players with ≥ 300
open-play passes in train and ≥ 100 in test. Style vector = mean responsibility of the
passes of the player (for HIER: over the K·3 leaves). Rank train vectors by L1 distance to
each test vector. Report top-1, top-3, top-5, top-10 and MRR. Bootstrap over players.
Rules of scouting (amendment 10; the same for every model and every baseline):
- **Teams and matches.** The 80 teams of the core set. The passes of a team are the rows
  with its `team_id`. The adaptation matches `A(T, n)` are the n training matches of
  team T with the latest `(match_date, match_id)`. The same `A(T, n)` serves the
  validation and the test scoring. `n = 0` is the frozen model with its own weights π.
- **Families of (a).** IND, CYL, HIERF and GMM4 at B3 (primary) and B4 (sensitivity).
  HIERI is not run in (a).
- **Soft counts.** `N^T_k = Σ_i r_ik` over the passes i of T in `A(T, n)`, with `r_ik` the
  responsibility of component k for the full pass `(s, ℓ, θ)` under the frozen model
  with the weights π (fitted density, no pitch conditioning). `n^T` = number of these
  passes, so `Σ_k N^T_k = n^T`. One step, no iteration. For HIER the K weights are those
  of the parents (the responsibility of a parent is the sum over its leaves; the child
  weights stay frozen). `π^T = (N^T + τ π) / (n^T + τ)`.
- **Forecast and score.** `P(zone | s)` by the rule of 7.1 with the weight override
  `π^T` of the team of the pass, then the zero rule and the zone log-loss of 7.1.
  Scored passes: the Phase 6A samples (200 passes per match) of the validation and the
  test split, so `n = 0` gives the Phase 6A numbers again.
- **Team transition matrix.** `C^T` = counts (start zone, end zone) of the passes of T
  in `A(T, n)`. `P^T(z' | z) = (C^T_zz' + τ P(z' | z)) / (C^T_z + τ)`, with `P` the global
  matrix of 7.1 (α = 0.1) and `C^T_z` the row sum. The row count takes the place of
  `n^T`, because the forecast is conditional on the start zone.
- **τ.** For each forecaster and each n: the value of {100, 300, 1000, 3000} with the
  lowest validation log-loss (ties: the larger τ). Supplement: the same choice on the
  longer grid {10, 30, 100, 300, 1000, 3000, 10000, 30000}, reported next to the primary
  result, so that a choice on the edge of the grid can be read.
- **Supplement, iterated weights (B3 only).** Repeat `r_ik ∝ π^T_k p_k(x_i)`,
  `π^T = (Σ_i r_ik + τ π) / (n^T + τ)`, from `π^T = π`, until the largest change of a
  weight is below 1e-10 (at most 500 rounds). τ is chosen in the same way.
- **Intervals of (a).** Paired match bootstrap of section 6 on the per-pass log-loss,
  the same drawn matches for all differences: CYL minus IND, GMM4 minus IND, HIERF
  minus IND at each n and budget; each mixture minus the team matrix at the same n;
  each forecaster at n minus itself at n = 0; each forecaster minus the global matrix.
- **Seed sensitivity (validation only).** The n-curve of the second-seed fits of
  IND-24, CYL-16, IND-48 and CYL-32 (`results/models/replicate/`). Report CYL minus IND
  for the 4 pairings of fits at each n and budget, and the range.
- **Mechanism test (validation only, never a result).** Weights and team matrices
  learned from the scored validation matches of the team themselves, τ = 100, against
  the honest run with n = 5 and τ = 100.
- **Players of (b).** A player is a `player_id`. Eligible: at least 300 open-play passes
  in the training split and at least 100 in the test split. Development uses the
  validation split in place of the test split (its own eligible set). One pool of all
  eligible players of the four leagues (primary); one pool per league as a supplement
  (the league of a player = the league of most of his training passes).
- **Style vector.** Mean over the passes of the player in the split of the
  responsibilities under the frozen model with the weights π, full pass; K numbers for
  IND, CYL and GMM4, 3K (the leaves) for HIERF and HIERI. All 24 models. Reference
  rows: the share of the passes of the player in each of the 192 start zones (the heat
  map of an analyst), and random vectors (control).
- **Retrieval.** Gallery = the training vectors of all eligible players. For each test
  vector, the L1 distance to each gallery vector. Rank of the player = 1 + the number
  of other gallery players with a distance smaller than or equal to that of his own
  training vector. Top-k = share of players with rank ≤ k; MRR = mean of 1 / rank.
- **Intervals of (b).** Resample the eligible players (queries) with replacement, the
  gallery stays whole, B = 5,000, percentile 95%, stream `scouting-retrieval`. Paired
  differences with the same draws: each family minus IND at the same budget, CYL minus
  GMM4, each model minus the zone heat map.
  Supplement (amendment 11): CYL-K minus IND-K at equal K (K = 4, 8, 16, 32). The
  row of the random vectors is the mean over 200 draws (one draw is too noisy to read).
- **Example report.** Model CYL-16. Team = the one with the largest total variation
  `½ Σ_k |π^T_k − π_k|` at n = 20 with the τ chosen for CYL-16 at n = 20. The 5
  components with the largest `|π^T_k − π_k|`. Training passes only.

**7.5 Post hoc additions (amendment 12, Phase 6D).** Added after the advisor's review of
Phases 5, 6A and 6B. Nothing here changes a number that exists; it adds numbers and fixes
the words a reader sees. Every table of this section is labelled "post hoc, not part of
H1".
- **Limits (not work).** No new model family. No GMM4 without the link. No new "threat
  created" metric.
- **Words.** Internal keys and file names stay (`prepass`, `xt_squared_error`,
  `face_validity`). The words a reader sees (table headers, `.tex` captions, figure
  labels, README, docstrings) change: "start + direction" (was "pre-pass"), "predicted
  endpoint value" (was "xT forecast" or "threat"), "completion above model expectation"
  (was "above expected" or "passing skill").
- **Post hoc CYL − GMM4.** Paired intervals at equal budget, from the saved per-pass
  files only (no model is scored again): Phase 5 `F_B` and `J_B` on validation, test,
  Bundesliga and World Cup, 4 budgets, with q of both models; 6A zone log-loss and
  top-1 hit rate, 4 budgets; 6B log-loss at B1 to B3 (GMM4-38 has no class fit), all
  three inputs.
- **Predicted endpoint value (7.2).** The forecast `Σ_z P(z | s) xT(z)` is named the
  "predicted endpoint value". Two new tables on validation and test. (a) By outcome: for
  each 6A forecaster, RMSE and share of the squared error on completed and on failed
  passes; paired ΔMSE with intervals on each subset for CYL − IND at each budget and
  CYL-32 − transition matrix. (b) Power: for the same pairs, ΔMSE with interval as a
  percent of the reference MSE; the mean squared difference of the two forecasts as a
  percent of the MSE; the MSE of the constant split mean; the "start-zone bound" = MSE
  of the mean outcome of each start zone on the same split (in-sample, optimistic; a
  bound, not a model). xT(start) is the same for every forecaster, so the error of
  "value added" equals the error of the endpoint value. Limit: a failed pass is valued
  at its end zone, while the xT surface gives a failed move 0.
- **xPass input "start only".** x = s. Mixtures: `p_c(s)` of the same class fits, no
  refit, no pitch conditioning. IND and HIERF: closed form (the Gaussian start block of
  each component). GMM4: the marginal Gaussian of (s_x, s_y) of each component. CYL:
  `p(s) = Σ_j π_j ∫ N(s; α_j[1:2] + B_j[1:2] u(θ), S_j[1:2,1:2]) vM(θ; μ_j, κ_j) dθ`
  with the 720-node angle rule of section 6. No step reads θ, ℓ, r or the end point.
  References: logistic regression on (s_x, s_y, s_x·s_y) and boosting on (s_x, s_y),
  same tuning rules as 7.3. Metrics, clip, floor and intervals as 7.3. Table of inputs:
  quantities used, known before the pass, derived from the recorded end point. The
  population filter r ≥ 1 m uses the end point for every input.
- **Size of a classifier.** Mixtures 2q + 1; logistic regression = coefficients +
  intercept; boosting = 2 × (split nodes) + leaves + 1 (a split stores a feature and a
  threshold, a leaf a value, plus the baseline). Shown in every xPass table and in a
  figure of log-loss against size.
- **Seed replicates of xPass.** IND and CYL at B1 to B4, both classes, the original
  labels, 2 new seeds r = 1, 2: a class fit of replicate r has the stream keys
  (`xpass-seed`, class name, r); everything else as the main fits. Rule fixed before any
  result: at a budget and input the CYL − IND gap is "stable across seeds" when all 9
  pairs (3 CYL fits × 3 IND fits) have the same sign. Match uncertainty (the bootstrap
  interval of the main pair) and fit uncertainty (the range over the 9 pairs) are
  reported side by side, never combined.
- **Player table ("completion above model expectation").** Score of a player = mean of
  (y − P) × 100 over the player's passes of the split. Players with at least 300 passes
  in the split (test as before; the same rule on validation). Position groups per pass
  from the column `position`: "Goalkeeper" → GK; a name with "Back" (also "Wing Back")
  → DEF; a name with "Midfield" → MID; all others → FWD. A player's group = the most
  frequent group of the player's passes in the split. Calibration by group and by
  competition (n, mean P, mean y, gap × 100 with a match-bootstrap interval) for CYL-16,
  IND-24 and boosting, full input. Split-half: sort each player's matches by date and
  alternate them into two halves; Pearson, Spearman and Spearman-Brown. Spearman of
  CYL-16 against boosting over all eligible players. Rank intervals: 1,000
  match-bootstrap resamples (the resampler of section 6, the 6B stream key), 90%
  interval of the rank, for the top 10. Position-adjusted score = the player's score
  minus the mean of (y − P) × 100 over all passes of the player's group in the split;
  its top 10 and the overlap with the old top 10. The shift = split completion rate − π₁.
- **Intervals.** Every new interval uses `cylmix.stats.paired_bootstrap` (or its
  resampler) with the stream key and the number of resamples of the phase whose numbers
  it extends (Phase 5: `configs/main_experiment.yaml`; 6A: `configs/destination.yaml`;
  6B: `configs/xpass.yaml`). Each result file records them.
- **Test step.** One final test run of each new `final` stage, after a freeze commit,
  with the lock of `cylmix.decision.destination` and the access log; a second run is
  refused.

## 8. Controls that must behave as expected

- **Oracle check (simulation):** on data sampled from a known model, no fitted model has a
  higher mean test score than the true density, beyond noise.
- **NC1, direction shuffle:** permute θ across passes (train and validation separately).
  Then CYL-K minus IND-K must have an interval that contains 0.
- **NC2, label shuffle:** permute the completion labels. xPass AUC must be in [0.49, 0.51].
  The exact procedure is in section 7.3 (amendments 7 and 8).
- **Nesting:** CYL with B forced to 0 gives the same log-likelihood as IND with the same
  other parameters. HIER with L = 1 equals IND.
- **Floor:** every fitted model beats IND-1 on validation.

## 9. Simulation rehearsal (Phase 4)

Three generators built from real-data fits (train split), N_train = 200,000,
N_test = 50,000, 5 seeds each:
- **G-IND:** samples from the fitted IND-8. No dependence inside components.
- **G-CYL:** samples from the fitted CYL-8. Dependence inside components.
- **G-BND:** samples from the fitted IND-8, keep only samples in 𝔽. Dependence comes only
  from the pitch boundary.
Fit IND-8, IND-12, CYL-8, HIERF-8, HIERI-8 on each. Expected: under G-IND, CYL-8 minus
IND-8 is about 0. Under G-CYL, CYL-8 is clearly better than IND-8. G-BND measures how much
of the gain the boundary alone can explain (no expected value, report it).
Also: parameter recovery of CYL-8 on G-CYL after component alignment.

## 10. Sequence extension (Phase 7, optional)

Consecutive open-play passes of the same team in the same possession and period.
Transition matrix `A_ij ∝ Σ r_{n−1,i} r_{n,j} + 1e-3` from training passes. Weights for pass
n: `π_j(n) = Σ_i r_{n−1,i} A_ij`. The first pass of a possession uses π. Score all section 6
quantities with these weights. Report the gain over the static model for IND and CYL at
budget B3. Extra parameters: K(K − 1), reported next to the result.

## 11. Outputs and layout

```
src/cylmix/        library (distributions, models, em, init, conditionals, pitch, scoring, stats, data, decision)
scripts/           numbered entry points, one per phase step
configs/           YAML: budgets, seeds, numerical controls
tests/             unit tests and known-answer tests
results/models/    fitted parameters as JSON (small, committed)
results/tables/    CSV (+ LaTeX) tables
results/figures/   PDF and PNG figures
data/              raw and processed data (not committed)
```

Model names: `IND-K`, `CYL-K`, `HIERF-K`, `HIERI-K`, `GMM4-K`. Differences are always
"model minus reference". Each table states its reference.

## 12. Amendment rule

A phase can find that a rule here is wrong or cannot work. Then:
1. Stop the affected work. Do not change the rule silently.
2. Write the problem, the options and the chosen fix in the project log under "Amendment".
3. Edit this document, raise the version, and add one line below.
4. A change that affects H1, the budgets, the split or the test lock needs the author's approval.

Amendments:
- 1 (2026-11-23, Phase 3, version 1.1): section 7.1 now names the axes of the 16 × 12 zone
  grid (16 along the length) and fixes the zone index. Version 1.0 did not say which axis
  has 16 cells. No effect on H1, the budgets, the split or the test lock.
- 2 (2026-11-23, Phase 3, version 1.1): section 6 now fixes the angle nodes of the 720-node
  rule (shifted by half a step). Version 1.0 did not place the nodes. Two independent
  scorers can agree to 1e-8 only with the same nodes, and a node exactly along a pitch
  edge is a degenerate direction for a start on that edge. No effect on H1.
- 3 (2026-11-23, Phase 3, version 1.1): section 6, `G(s)` of GMM4. Version 1.0 said "a
  Cartesian quadrature" with no rule and no resolution, so the number was not
  reproducible to 1e-8 and a grid is slow and inexact at the r ≥ 1 m hole. Now GMM4 uses
  the same polar rule as the other families (exact along the ray, 720 angle nodes). The
  Cartesian quadrature stays as the test. Same quantity, same treatment of all families.
  No effect on H1, the budgets, the split or the test lock.
- 4 (2026-11-24, Phase 3, version 1.2): section 6, quadrature of `G(s)`. Gate G3.6 failed
  with the 720-node rule: for a start within about 1 m of a border the feasible mass
  changes with the direction faster than the nodes can follow (error of `G` up to 1.2%
  for a start 0.2 m from the border, and it goes straight into `F_B`). The new edge-panel
  rule cuts the directions at the four corners and uses a variable in which the ray
  length grows smoothly, also for a start on the border. Same quantity, new numerical
  rule, same for all families (GMM4: same panels, exact along the ray as in
  amendment 3). The zone probabilities of 7.1 use the same nodes. No effect on H1, the
  budgets, the split or the test lock.
- 5 (2026-11-30, Phase 5, version 1.3): section 5, start rule and stop rule. A pilot on
  the training passes (no validation or test score was read) showed that the rule of
  version 1.2 does not find comparable optima on the real passes. (a) The value of a
  20-iteration short run does not rank the starts: rank correlation with the final value
  between −0.58 and +0.43 for five models, so "best 3 of 10" is a random choice. (b) The
  stop tolerance 1e-6 ends runs on plateaus: single runs rise by up to 0.020 nats per
  pass after it and the order of the runs changes. (c) The stored CYL-8 fit is 0.016
  nats below the best value found, and the size of this error (0.002 to 0.016) is the
  size of the difference between CYL and IND at equal budget (about 0.015 on the
  training passes). New rule, the same for all families: 30 starts run to convergence on
  the 100,000-pass subsample, the best 3 continued on the full training set, stop
  tolerance 1e-8, at most 5,000 iterations. In the pilot the kept value was equal to the
  best of all 30 starts continued on the full data (IND-12, CYL-8; HIERF-8 with 10
  continued), rank correlation subsample against final value +0.84 to +0.98, range of
  the 3 final runs at most 0.0022. GMM4 gets the same rule. Estimated fitting time 6 to
  7 hours, below the limit of the compute rule, so the full training set is used. The
  change was fixed before any validation or test score of a model of Table 1 existed.
  It changes how well every family is optimized. It does not change H1, its decision
  rule, the budgets, the split or the test lock. The pilot is recorded in the project log.
  Accepted by the author on 2026-11-30.
- 6 (2026-12-01, Phase 6A, version 1.4): sections 7.1 and 7.2 now fix the rules that
  version 1.3 left open: the floor for a zone probability of 0, the treatment of ties in
  the hit rates, the order and the bins of the ECE, the formula of the transition
  matrix, which metrics get an interval, and the xT conventions (which actions, the
  value of a failed move, the start value and the stop rule). Without them two
  independent implementations cannot agree to 1e-8, and the log-loss is infinite for a
  probability of 0. The rules were fixed before any zone metric of a fitted model
  existed. No effect on H1, the budgets, the split or the test lock.
- 7 (2026-12-01, Phase 6B, version 1.5): section 7.3 now fixes the rules that version 1.4
  left open: which families are fitted per class (IND, CYL, HIERF, GMM4; HIERI is left
  out), the prior, the log-odds, the pre-pass density, the clip of a probability, the
  order and the bins of the ECE, the settings of the two reference classifiers, which
  metrics get an interval, and the NC2 procedure. The rules were fixed before any code
  of the phase and before any completion metric existed. No effect on H1, the budgets,
  the split or the test lock.
- 8 (2026-12-01, Phase 6B, version 1.6): section 7.3, NC2. In the form of amendment 7
  (one permutation of the training labels, AUC against the true validation labels in
  [0.49, 0.51]) gate G6B.2 failed: AUC 0.546 (IND-8) and 0.543 (CYL-8) for the full
  input, 0.514 and 0.507 for the pre-pass input, while the forecasts stay within about
  0.02 of the prior and the AUC against permuted validation labels is 0.496 to 0.502.
  A fixed band of ±0.01 around 0.5 is not a valid test for one permutation against the
  true labels (the AUC has no scale). New form, fixed before any further permutation
  was fitted: (a) the gate of section 8 with the validation labels permuted too, as NC1
  does; (b) 11 permutations against the true labels, with a t interval for the mean
  AUC. The failed first form stays in the record. No effect on H1, the budgets, the
  split or the test lock. Accepted by the author on 2026-12-01.
- 9 (2026-12-01, Phase 6B, version 1.7): section 7.3, families. GMM4 has class fits at
  B1 to B3 only. The compute rule of section 5 applied: the estimate for all class fits
  was above 8 hours, and GMM4-38 alone was more than half of it. Rule fixed before the
  fit queue started and before any metric existed: all fits use all training rows of
  the class (the 500,000-pass sample of section 5 would save little, because the 30
  searches on 100,000 rows dominate, and it would cost data for every model); GMM4-38
  runs last and only if the measured time of the 34 other fits plus its estimate from
  the two GMM4-19 fits is at most 480 minutes. Measured: 257.2 + 324.4 = 581.6 minutes,
  so GMM4-38 was not fitted. The 24 class fits of IND, CYL and HIERF are complete. No
  effect on H1, the budgets, the split or the test lock.
- 10 (2026-12-03, Phase 6C, version 1.8): section 7.4 now fixes the rules that version
  1.7 left open: which matches adapt a team, how the soft counts are made (one step,
  parent weights for HIER), which passes are scored (the Phase 6A samples), the form of
  the shrunk team matrix (by row), how τ is chosen (per forecaster and n) with a longer
  grid as a supplement, the intervals, a seed-sensitivity run with the second-seed fits,
  the mechanism test of gate G6C.3, who is an eligible player, the tie rule of the rank,
  the bootstrap over players, two reference rows for the retrieval (zone heat map,
  random vectors) and the rule that picks the team of the example report. GMM4 is added
  to part (a) (Phase 5 and 6A found it as good as CYL). The rules were fixed before any
  code of the phase and before any scouting number existed. No effect on H1, the
  budgets, the split or the test lock.
- 11 (2026-12-03, Phase 6C, version 1.9): section 7.4 (b). Two additions after the
  validation retrieval table existed and before any test number: (1) paired rows CYL-K
  minus IND-K at equal K in the supplement, because at an equal budget the CYL vector
  has fewer entries than the IND vector (16 against 24 at B3) and the reader must be
  able to tell the two effects apart; (2) the control row of random vectors is the mean
  over 200 draws, because the single draw that was printed had 5 hits by chance (0.69%
  against a chance of 0.14%) and read as a failed control. No number of a model
  changes. No effect on H1, the budgets, the split or the test lock.
- 12 (2026-12-06, Phase 6D, version 1.10): new section 7.5 and the third xPass input of
  7.3. The advisor's review of Phases 5, 6A and 6B found claims stronger than the
  evidence and missing analyses: no table of CYL − GMM4, no view of the "xT forecast"
  by outcome and by power, no xPass input known before the pass, no classifier sizes,
  no estimate of the fit noise of the true-label class fits, no check of the player
  table by position. The additions, the new words a reader sees, the seed rule and the
  rule "stable across seeds" were fixed by the author before any code of the phase and
  before any new number existed. One final test step of Phase 6D, after a commit, with
  the lock and the access log of the earlier phases; the author approved this step when
  the phase started. No existing number changes. No effect on H1, its decision rule, the
  budgets or the split.
