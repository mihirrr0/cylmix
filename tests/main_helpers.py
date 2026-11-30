"""Synthetic result files of the main experiment, small and with known means.

``write_results`` makes, for each of the 24 models, a model file, a fit report, and for
each split a per-pass score table and its summary, in the layout that the fitting and
scoring scripts use. The scores are built so that the answers are known:

- every model has the same location and length scores per pass;
- the direction score of a model is the common one plus the offset of its family
  (``OFFSETS``) plus noise with a mean of exactly zero over the passes of the split.

So, on all passes of a split, ``D``, ``F`` and ``J`` of a model minus the IND model of
the same budget is the offset of its family, and ``A`` and ``L`` do not differ.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
import pandas as pd

from cylmix.config import load_config
from cylmix.main_tables import MainControls, ModelSpec

ROOT = Path(__file__).resolve().parents[1]
CORE = {2: "Premier League", 11: "La Liga", 12: "Serie A", 7: "Ligue 1"}
EXTERNAL = {9: "Bundesliga", 43: "FIFA World Cup 2018"}
COMPETITIONS = {"core": CORE, "external": EXTERNAL}
# Offset of the direction score of each family, in nats per pass.
OFFSETS = {"IND": 0.0, "CYL": 0.3, "HIERF": 0.1, "HIERI": 0.05, "GMM4": -0.2}
NOISE = 0.05
# Families whose fit reports hold 10 final runs; the others hold 3.
TEN_RUNS = ("IND", "HIERF")
MASTER_SEED = 20261115


def controls() -> MainControls:
    """The controls of the real configs."""
    return MainControls.from_mappings(
        load_config(ROOT / "configs" / "main_experiment.yaml"),
        load_config(ROOT / "configs" / "budgets.yaml"),
    )


def passes(split: str, matches: int, per_match: int, n_infeasible: int = 0) -> pd.DataFrame:
    """Identity columns of the passes of a split, and the feasible flag."""
    competitions = EXTERNAL if split == "external" else CORE
    rows = [
        (f"{split}-{competition}-{match}-{i}", 1000 * competition + match, competition)
        for competition in competitions
        for match in range(matches)
        for i in range(per_match)
    ]
    frame = pd.DataFrame(rows, columns=["event_id", "match_id", "competition_id"])
    frame["feasible"] = True
    # The infeasible passes are spread over the table, not all in one match.
    step = max(len(frame) // (n_infeasible + 1), 1)
    frame.loc[[step * (i + 1) - 1 for i in range(n_infeasible)], "feasible"] = False
    return frame


def score_table(spec: ModelSpec, split: str, ids: pd.DataFrame, seed: int) -> pd.DataFrame:
    """The per-pass score table of one model: the columns of the scoring script."""
    n = len(ids)
    common = np.random.default_rng([seed, sum(map(ord, split))])
    A = -8.5 + 0.4 * common.standard_normal(n)
    D = -1.6 + 0.3 * common.standard_normal(n)
    L = -0.8 + 0.2 * common.standard_normal(n)
    log_h = -0.05 * common.random(n)
    own = np.random.default_rng([seed, sum(map(ord, split)), sum(map(ord, spec.name)), spec.K])
    noise = NOISE * own.standard_normal(n)
    D = D + OFFSETS[spec.family] + (noise - noise.mean())
    log_g = -0.06 * own.random(n)
    log_p = np.log(p_feasible(spec))
    feasible = ids["feasible"].to_numpy()
    with np.errstate(invalid="ignore"):
        table = {
            "J": A + D + L,
            "A": A,
            "D": D,
            "L": L,
            "F": D + L,
            "log_H": log_h,
            "log_G": log_g,
            "J_B": np.where(feasible, A + D + L - log_p, -np.inf),
            "A_B": A + log_g - log_p,
            "D_B": np.where(feasible, D + log_h - log_g, -np.inf),
            "L_B": L - log_h,
            "F_B": np.where(feasible, D + L - log_g, -np.inf),
        }
    if spec.family == "GMM4":
        table = {key: table[key] for key in ("J", "A", "F", "log_G", "J_B", "A_B", "F_B")}
    frame = pd.concat(
        [ids[["event_id", "match_id", "competition_id"]], pd.DataFrame(table)], axis=1
    )
    frame["feasible"] = feasible
    return frame


def p_feasible(spec: ModelSpec) -> float:
    """The feasible mass that the synthetic summary of a model reports."""
    return 0.94 + 0.001 * spec.K / 48


def final_runs(spec: ModelSpec) -> list[float]:
    """Training log-likelihoods of the final runs of a model: 10 or 3, known by hand."""
    best = -11.0 + 0.001 * spec.K
    if spec.family in TEN_RUNS:
        return [best - 0.01 * i for i in (4, 0, 9, 2, 1, 3, 5, 6, 7, 8)]
    return [best - 0.02, best, best - 0.005]


def fit_report(spec: ModelSpec, model_sha256: str) -> dict:
    """A fit report with the fields that the fit table reads."""
    runs = final_runs(spec)
    return {
        "model": spec.name,
        "family": "HIER" if spec.family.startswith("HIER") else spec.family,
        "n_components": spec.K,
        "n_params": spec.q,
        "status": "converged",
        "flagged": False,
        "iterations": 100 + spec.K,
        "n_reinitializations": 0,
        "n_prior_reinitializations": 0,
        "safeguards": [],
        "safeguards_final": ["kappa_max"] if spec.name == "CYL-32" else [],
        "prior_safeguards": [],
        "error": None,
        "log_likelihood": max(runs),
        "final_log_likelihoods": runs,
        "final_log_likelihood_range": max(runs) - min(runs),
        "n_final_runs_failed": 0,
        "wall_seconds": 10.0 + spec.K,
        "model_sha256": model_sha256,
    }


def summary(spec: ModelSpec, split: str, table: pd.DataFrame, model_sha256: str) -> dict:
    """A score summary with the fields that the tables read."""
    with np.errstate(invalid="ignore"):
        given_start = float(np.mean(-np.expm1(table["log_G"].to_numpy())))
    scores = table.drop(columns=["event_id", "match_id", "competition_id"])
    p = p_feasible(spec)
    return {
        "model": spec.name,
        "n_params": spec.q,
        "model_sha256": model_sha256,
        "split": split,
        "n_passes": len(table),
        "n_infeasible": int((~table["feasible"]).sum()),
        "git_commit": "0" * 40,
        "p_feasible": {
            "estimate": p,
            "standard_error": float(np.sqrt(p * (1 - p) / 5_000_000)),
            "n_samples": 5_000_000,
        },
        "leak": {"leak_total": 1.0 - p, "leak_given_start": given_start},
        "quadrature_check": {"ok": True},
        "non_finite": {
            column: int((~np.isfinite(scores[column].to_numpy(dtype=float))).sum())
            for column in scores.columns
        },
    }


def write_results(
    root: Path,
    splits: dict[str, tuple[int, int]],
    *,
    seed: int = 1,
    n_infeasible: int = 0,
) -> dict[str, dict[str, pd.DataFrame]]:
    """Write all input files under ``root``; the score tables by split and model.

    ``splits`` maps a split to ``(matches per competition, passes per match)``.
    ``n_infeasible`` passes of every split but the external one are not feasible.
    """
    models_dir = root / "results" / "models"
    scores_dir = root / "data" / "scores"
    summaries_dir = root / "results" / "scores"
    for folder in (models_dir, scores_dir, summaries_dir):
        folder.mkdir(parents=True, exist_ok=True)
    tables: dict[str, dict[str, pd.DataFrame]] = {split: {} for split in splits}
    for spec in controls().models:
        model_text = json.dumps({"name": spec.name})
        (models_dir / f"{spec.name}.json").write_text(model_text)
        sha = hashlib.sha256(model_text.encode()).hexdigest()
        (models_dir / f"{spec.name}.fit.json").write_text(json.dumps(fit_report(spec, sha)))
        for split, (matches, per_match) in splits.items():
            ids = passes(split, matches, per_match, 0 if split == "external" else n_infeasible)
            table = score_table(spec, split, ids, seed)
            table.to_parquet(scores_dir / f"{spec.name}__{split}.parquet", index=False)
            (summaries_dir / f"{spec.name}__{split}.json").write_text(
                json.dumps(summary(spec, split, table, sha))
            )
            tables[split][spec.name] = table
    return tables
