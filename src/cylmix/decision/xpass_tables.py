"""Tables of the completion forecasts (SPEC section 7.3).

From the saved forecasts of one split:

- ``metrics_full``, ``metrics_prepass``: one row per forecaster for each input: the
  floor, the references, then the mixtures of each budget, with log-loss, Brier, AUC,
  ECE and the number of clipped passes;
- ``paired_within_budget``: each other family minus the reference family of the same
  budget, both inputs;
- ``paired_vs_references``: every mixture minus each reference, and the boosting minus
  the logistic regression, both inputs;
- ``face_validity`` (stage ``final`` only): the players with the most and the fewest
  completions above expected. A sanity look, not a result. The names come from the raw
  event files of a few matches of the split; on a locked split each of these reads is a
  row of the access log, and only the names of the listed players are kept.

From the record of the label shuffle (stage ``nc2``): the table ``nc2``, one row per
model and input, with the AUC of the first permutation against permuted and against
true validation labels and the summary over the replicates.

A paired difference is "model minus reference". Log-loss and Brier: the mean over the
passes of the difference of the per-pass values, with the match bootstrap of SPEC
section 6 (``cylmix.stats.paired_bootstrap``). AUC: the difference of the two AUC, both
computed again on the same drawn matches in each resample, percentile interval
(``cylmix.decision.xpass_metrics``). All comparisons of one split share the resampled
matches. Log-loss and Brier are losses (a negative difference favours the model); the
AUC is higher for the better forecaster. The ECE is reported as a level only.
"""

import logging
from collections.abc import Callable, Collection, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cylmix.data.download import events_source, local_path
from cylmix.data.load import LOCKED_SPLITS, check_splits
from cylmix.data.parse import read_json_gz
from cylmix.decision import xpass_metrics
from cylmix.decision.destination import DONE, StageError, write_json
from cylmix.decision.xpass import INPUT_KINDS
from cylmix.decision.xpass_eval import Job, Scored, log_access
from cylmix.decision.xpass_references import BOOSTING, LOGISTIC, REFERENCES
from cylmix.main_report import tex_count, tex_number, tex_small, tex_tabular, tex_text
from cylmix.main_tables import ABOVE, BELOW, interval_position
from cylmix.stats import paired_bootstrap

logger = logging.getLogger(__name__)

LOWER = "lower is better"
HIGHER = "higher is better"
DIRECTION: dict[str, str] = {"log_loss": LOWER, "brier": LOWER, "auc": HIGHER}
PAIRED_METRICS: tuple[str, ...] = tuple(DIRECTION)
LEVEL_COLUMNS: list[str] = ["log_loss", "brier", "auc", "ece"]
METRIC_COLUMNS: list[str] = [
    "input",
    "budget",
    "q_budget",
    "kind",
    "family",
    "forecaster",
    "K",
    "q",
    "q_classifier",
    "n",
    "n_matches",
    *LEVEL_COLUMNS,
    "n_clipped",
    "n_nonfinite",
    "min_probability",
    "max_probability",
    "fit_notes",
]
PAIRED_COLUMNS: list[str] = [
    "comparison",
    "input",
    "budget",
    "model",
    "reference",
    "metric",
    "direction",
    "model_value",
    "reference_value",
    "difference",
    "lower",
    "upper",
    "interval",
    "favours",
    "n",
    "n_matches",
]
FACE_COLUMNS: list[str] = [
    "group",
    "rank",
    "player_id",
    "player",
    "n_passes",
    "completion_rate",
    "above_expected_per_100",
    "reference_above_expected_per_100",
]
WITHIN_BUDGET = "family minus the reference family of the same budget"
VS_REFERENCES = "forecaster minus a reference classifier"
MODEL_WINS, REFERENCE_WINS, NEITHER = "model", "reference", "neither"
NC2_COLUMNS: list[str] = [
    "model",
    "input",
    "auc_permuted_validation_r0",
    "auc_true_r0",
    "n_replicates",
    "auc_mean",
    "auc_sd",
    "auc_min",
    "auc_max",
    "n_auc_above_half",
    "t_quantile",
    "auc_lower",
    "auc_upper",
    "interval_contains_half",
    "log_loss_difference_mean",
    "log_loss_difference_sd",
    "log_loss_difference_lower",
    "log_loss_difference_upper",
    "missing_replicates",
]
HIGHEST, LOWEST = "highest", "lowest"
TEX_NAMES: dict[str, str] = {"log_loss": "log-loss", "brier": "Brier", "auc": "AUC", "ece": "ECE"}
FACE_CAPTION = (
    "Sanity look, not a result: completions above expected per 100 passes "
    "= 100 x mean(completed - P(complete)) over the passes of a player."
)


def favours(metric: str, lower: float, upper: float) -> str:
    """Who the interval of "model minus reference" favours, by the direction of the metric."""
    position = interval_position(lower, upper)
    if position not in (ABOVE, BELOW):
        return NEITHER
    model_is_lower = position == BELOW
    return MODEL_WINS if model_is_lower == (DIRECTION[metric] == LOWER) else REFERENCE_WINS


# ----- levels --------------------------------------------------------------------------


def metrics_table(job: Job, scored: Scored, input: str) -> pd.DataFrame:
    """One row per forecaster that has a forecast of ``input``, in the order of the job.

    ``q`` is the number of free parameters of one class density and ``q_classifier`` =
    2 q + 1 the number of the classifier (two densities and the prior).
    """
    rows = []
    for forecaster in job.forecasters():
        summary = scored.summaries.get((forecaster.name, input))
        if summary is None:
            continue
        rows.append(
            {
                **summary,
                "K": forecaster.K,
                "q_classifier": None if forecaster.q is None else 2 * forecaster.q + 1,
                "fit_notes": "; ".join(summary["fit_notes"]),
            }
        )
    table = pd.DataFrame(rows, columns=METRIC_COLUMNS)
    return table.astype({column: "Int64" for column in ("q_budget", "K", "q", "q_classifier")})


def metrics_latex(table: pd.DataFrame, decimals: int, notes: Sequence[str]) -> str:
    """The metric levels as a ``booktabs`` tabular: floor and references, then the budgets."""
    header = ["Budget", "Forecaster", "$K$", "$q$"]
    header += [TEX_NAMES[column] for column in LEVEL_COLUMNS] + ["clipped"]
    groups = []
    keys = table["budget"].map(lambda budget: "" if pd.isna(budget) else str(budget))
    for _, rows in table.groupby(keys, sort=False):
        group = []
        for _, row in rows.iterrows():
            cells = ["" if pd.isna(row["budget"]) else tex_text(row["budget"])]
            cells += [tex_text(row["forecaster"]), tex_count(row["K"]), tex_count(row["q"])]
            cells += [
                tex_small(row[c]) if c == "ece" else tex_number(row[c], decimals)
                for c in LEVEL_COLUMNS
            ]
            cells += [tex_count(row["n_clipped"])]
            group.append(cells)
        groups.append(group)
    return tex_tabular("ll" + "r" * (len(header) - 2), header, groups, notes)


# ----- paired differences --------------------------------------------------------------


def within_budget_pairs(job: Job, scored: Scored) -> list[tuple[str, str, str, str]]:
    """(input, budget, model, reference): the other families against the reference family."""
    reference_family = job.controls.reference_family
    mixtures = job.mixtures()
    pairs = []
    for input in INPUT_KINDS:
        for budget in job.budget_names():
            members = [m for m in mixtures if m.budget == budget]
            reference = next((m for m in members if m.family == reference_family), None)
            if reference is None or (reference.name, input) not in scored.probability:
                continue
            pairs += [
                (input, budget, m.name, reference.name)
                for m in members
                if m.family != reference_family and (m.name, input) in scored.probability
            ]
    return pairs


def reference_pairs(job: Job, scored: Scored) -> list[tuple[str, str, str, str]]:
    """(input, budget, model, reference): mixtures against both references, and the two."""
    pairs = []
    for input in INPUT_KINDS:
        for reference in REFERENCES:
            if (reference, input) not in scored.probability:
                continue
            pairs += [
                (input, m.budget or "", m.name, reference)
                for m in job.mixtures()
                if (m.name, input) in scored.probability
            ]
        if all((name, input) in scored.probability for name in REFERENCES):
            pairs.append((input, "", BOOSTING, LOGISTIC))
    return pairs


class PairedValues:
    """Per-pass values and AUC replicates of the forecasts, computed when first asked."""

    def __init__(self, scored: Scored, draws: xpass_metrics.MatchDraws) -> None:
        self.scored = scored
        self.draws = draws
        self.y = scored.y
        self._auc: dict[tuple[str, str], tuple[float, np.ndarray]] = {}

    def values(self, key: tuple[str, str], metric: str) -> np.ndarray:
        p = self.scored.probability[key]
        if metric == "log_loss":
            return xpass_metrics.log_loss_values(p, self.y)
        return xpass_metrics.squared_error_values(p, self.y)

    def auc(self, key: tuple[str, str]) -> tuple[float, np.ndarray]:
        if key not in self._auc:
            self._auc[key] = xpass_metrics.bootstrap_auc(
                self.scored.probability[key], self.y, self.draws
            )
        return self._auc[key]


def paired_table(
    scored: Scored,
    pairs: Sequence[tuple[str, str, str, str]],
    comparison: str,
    values: PairedValues,
    *,
    master_seed: int,
    seed_keys: Sequence[int],
    n_resamples: int,
    level: float,
) -> pd.DataFrame:
    """Paired differences with match-bootstrap intervals, one row per pair and metric."""
    ids = scored.ids
    match_ids, competition_ids = ids["match_id"].to_numpy(), ids["competition_id"].to_numpy()
    rows = []
    for input, budget, model, reference in pairs:
        ours, theirs = (model, input), (reference, input)
        for metric in PAIRED_METRICS:
            if metric == "auc":
                (auc_ours, replicates_ours), (auc_theirs, replicates_theirs) = (
                    values.auc(ours),
                    values.auc(theirs),
                )
                model_value, reference_value = auc_ours, auc_theirs
                difference = auc_ours - auc_theirs
                lower, upper = xpass_metrics.percentile_interval(
                    replicates_ours - replicates_theirs, level
                )
            else:
                a, b = values.values(ours, metric), values.values(theirs, metric)
                interval = paired_bootstrap(
                    a,
                    b,
                    match_ids,
                    competition_ids,
                    master_seed=master_seed,
                    seed_keys=seed_keys,
                    n_resamples=n_resamples,
                    level=level,
                )
                model_value, reference_value = float(a.mean()), float(b.mean())
                difference, lower, upper = interval.mean_difference, interval.lower, interval.upper
            rows.append(
                {
                    "comparison": comparison,
                    "input": input,
                    "budget": budget,
                    "model": model,
                    "reference": reference,
                    "metric": metric,
                    "direction": DIRECTION[metric],
                    "model_value": model_value,
                    "reference_value": reference_value,
                    "difference": difference,
                    "lower": lower,
                    "upper": upper,
                    "interval": interval_position(lower, upper),
                    "favours": favours(metric, lower, upper),
                    "n": int(len(ids)),
                    "n_matches": values.draws.n_matches,
                }
            )
    return pd.DataFrame(rows, columns=PAIRED_COLUMNS)


def paired_latex(table: pd.DataFrame, decimals: int, notes: Sequence[str]) -> str:
    """Paired differences as ``difference [lower, upper]`` cells, one column per metric."""
    header = ["Input", "Budget", "Model", "Reference"]
    header += [f"$\\Delta$ {TEX_NAMES[metric]}" for metric in PAIRED_METRICS]
    groups = []
    for _, rows in table.groupby(["input", "reference"], sort=False):
        group = []
        for (input, budget, model, reference), cells in rows.groupby(
            ["input", "budget", "model", "reference"], sort=False
        ):
            by_metric = cells.set_index("metric")
            line = [tex_text(input), tex_text(budget), tex_text(model), tex_text(reference)]
            for metric in PAIRED_METRICS:
                numbers = [
                    tex_number(by_metric.loc[metric, column], decimals)
                    for column in ("difference", "lower", "upper")
                ]
                line.append(f"{numbers[0]} [{numbers[1]}, {numbers[2]}]")
            group.append(line)
        groups.append(group)
    return tex_tabular("llll" + "r" * len(PAIRED_METRICS), header, groups, notes)


# ----- the tables of a split -----------------------------------------------------------


def write_tables(job: Job, split: str, scored: Scored) -> list[Path]:
    """Write the level tables and the paired tables of ``split`` (CSV and LaTeX)."""
    if not scored.probability:
        raise StageError(f"no forecast of the split {split}: run the stage 'predict' first")
    ids = scored.ids
    seed_keys = (job.controls.seed_keys[split],)
    bootstrap = {
        "master_seed": job.master_seed,
        "seed_keys": seed_keys,
        "n_resamples": int(job.bootstrap["n_resamples"]),
        "level": float(job.bootstrap["interval_level"]),
    }
    draws = xpass_metrics.draw_matches(
        ids["match_id"].to_numpy(),
        ids["competition_id"].to_numpy(),
        master_seed=bootstrap["master_seed"],
        seed_keys=seed_keys,
        n_resamples=bootstrap["n_resamples"],
    )
    values = PairedValues(scored, draws)
    within, against = within_budget_pairs(job, scored), reference_pairs(job, scored)
    tables = {
        **{f"metrics_{input}": metrics_table(job, scored, input) for input in INPUT_KINDS},
        "paired_within_budget": paired_table(scored, within, WITHIN_BUDGET, values, **bootstrap),
        "paired_vs_references": paired_table(scored, against, VS_REFERENCES, values, **bootstrap),
    }

    n, n_matches = int(len(ids)), int(ids["match_id"].nunique())
    smoke = "SMOKE RUN on a subsample of the rows: a test of the code, not a result. "
    passes_note = (
        smoke if job.smoke else ""
    ) + f"Split {split}: {n} passes of {n_matches} matches."
    level_notes = [
        "Completion forecasts P(complete | x) (SPEC 7.3). " + passes_note,
        "Lower is better: log-loss, Brier, ECE (15 equal-mass bins). Higher is better: AUC.",
        "prior: the constant forecast P = training completion rate (the floor). "
        "logistic, boosting: reference classifiers; they are tuned on the validation "
        "passes, so their validation metrics are optimistic.",
        "q: free parameters of one class density; the classifier has 2 q + 1. "
        "clipped: passes whose probability was outside [1e-12, 1 - 1e-12].",
    ]
    level_text = f"{100 * bootstrap['level']:g}%"
    paired_notes = [
        passes_note,
        "Cells: difference [lower, upper], "
        f"{level_text} match-bootstrap interval, B = {bootstrap['n_resamples']}, "
        f"seed keys {list(seed_keys)}. AUC: both AUC computed again in each resample.",
        "Lower is better for log-loss and Brier: a negative difference favours the model. "
        "Higher is better for AUC: a positive difference favours the model.",
    ]
    decimals, small = job.controls.mean_decimals, job.controls.difference_decimals
    input_text = {"full": "full input (s, ell, theta)", "prepass": "pre-pass input (s, theta)"}
    latex = {
        **{
            f"metrics_{input}": metrics_latex(
                tables[f"metrics_{input}"], decimals, [f"Input: {input_text[input]}.", *level_notes]
            )
            for input in INPUT_KINDS
        },
        "paired_within_budget": paired_latex(
            tables["paired_within_budget"],
            small,
            [f"Differences: {WITHIN_BUDGET} ({job.controls.reference_family}).", *paired_notes],
        ),
        "paired_vs_references": paired_latex(
            tables["paired_vs_references"],
            small,
            [f"Differences: {VS_REFERENCES}.", *paired_notes],
        ),
    }

    out = job.path("tables") / split
    out.mkdir(parents=True, exist_ok=True)
    files = []
    for stem, table in tables.items():
        table.to_csv(out / f"{stem}.csv", index=False)
        (out / f"{stem}.tex").write_text(latex[stem])
        files += [out / f"{stem}.csv", out / f"{stem}.tex"]
    scored_names = sorted({name for name, _ in scored.probability})
    record = {
        "split": split,
        "n": n,
        "n_matches": n_matches,
        "forecasters": scored_names,
        "states": scored.states,
        "not_scored": {label: state for label, state in scored.states.items() if state != DONE},
        "allowed_missing": sorted(job.allowed_missing),
        "reference_family": job.controls.reference_family,
        "bootstrap": {
            **bootstrap,
            "seed_keys": list(seed_keys),
            "stream": "bootstrap",
            "seed_entropy": draws.seed_entropy,
            "seed_spawn_key": list(draws.seed_spawn_key),
        },
        "direction": DIRECTION,
        "difference": "model minus reference",
        "ece_bins": job.controls.ece_bins,
        "tables": [job.shown(file) for file in files],
        **job.provenance(),
    }
    write_json(out / "metadata.json", record)
    return [*files, out / "metadata.json"]


# ----- players -------------------------------------------------------------------------


def face_validity_table(
    ids: pd.DataFrame,
    probability: np.ndarray,
    reference_probability: np.ndarray,
    min_passes: int,
    n_listed: int,
) -> pd.DataFrame:
    """Completions above expected per 100 passes: the highest and the lowest players.

    For a player with n passes: ``100 * mean(completed - P)``, with the forecast of the
    model and with the one of the reference. Players with at least ``min_passes``
    passes, sorted by the value of the model; the ``n_listed`` highest and the
    ``n_listed`` lowest (fewer if there are not enough players; no player is in both).
    """
    frame = pd.DataFrame(
        {
            "player_id": ids["player_id"].to_numpy(),
            "completed": ids["completed"].to_numpy(dtype=float),
            "above": ids["completed"].to_numpy(dtype=float) - probability,
            "reference_above": ids["completed"].to_numpy(dtype=float) - reference_probability,
        }
    ).dropna(subset=["player_id"])
    players = frame.groupby("player_id").agg(
        n_passes=("completed", "size"),
        completion_rate=("completed", "mean"),
        above_expected_per_100=("above", "mean"),
        reference_above_expected_per_100=("reference_above", "mean"),
    )
    players = players[players["n_passes"] >= min_passes].reset_index()
    for column in ("above_expected_per_100", "reference_above_expected_per_100"):
        players[column] = 100.0 * players[column]
    # The player id breaks a tie, so the order does not depend on the row order.
    players = players.sort_values(
        ["above_expected_per_100", "player_id"], ascending=[False, True], kind="stable"
    ).reset_index(drop=True)
    n_high = min(n_listed, -(-len(players) // 2))
    n_low = min(n_listed, len(players) - n_high)
    high = players.iloc[:n_high].assign(group=HIGHEST, rank=np.arange(1, n_high + 1))
    low = players.iloc[len(players) - n_low :].iloc[::-1]
    low = low.assign(group=LOWEST, rank=np.arange(1, n_low + 1))
    table = pd.concat([high, low], ignore_index=True)
    table["player"] = None
    table["player_id"] = table["player_id"].astype("int64")
    return table[FACE_COLUMNS]


def name_matches(ids: pd.DataFrame, listed: Collection[int]) -> dict[int, int]:
    """One match of the split for each listed player, in as few matches as a greedy choice gives.

    Each step takes the match in which the most players that have no match yet made a
    pass (the smaller match id on a tie). So the event files of these matches, and of
    no other match, are read for the names.
    """
    wanted = {int(player_id) for player_id in listed}
    rows = ids[ids["player_id"].isin(wanted)]
    played: dict[int, set[int]] = {}
    for match_id, player_id in zip(rows["match_id"], rows["player_id"], strict=True):
        played.setdefault(int(match_id), set()).add(int(player_id))
    left = wanted & set().union(*played.values())
    chosen: dict[int, int] = {}
    while left:
        match_id = min(played, key=lambda match: (-len(played[match] & left), match))
        for player_id in played[match_id] & left:
            chosen[player_id] = match_id
        left -= played[match_id]
    return chosen


def player_names(
    raw_dir: Path,
    matches: Mapping[int, int],
    before_read: Callable[[Path, set[int]], None] | None = None,
) -> dict[int, str]:
    """Names of the players of ``matches`` (player id -> one match id of the player).

    Read from the stored event file of that match; no other file is opened, and only
    the names of these players are kept. A player whose file or name is not found is
    left out. ``before_read`` is called with the file and the players that are looked
    up in it before each file is opened.
    """
    by_match: dict[int, set[int]] = {}
    for player_id, match_id in matches.items():
        by_match.setdefault(int(match_id), set()).add(int(player_id))
    names: dict[int, str] = {}
    for match_id, wanted in sorted(by_match.items()):
        path = raw_dir / local_path(events_source(match_id))
        if not path.exists():
            continue
        if before_read is not None:
            before_read(path, wanted)
        for event in read_json_gz(path):
            player = event.get("player")
            if player is not None and player["id"] in wanted:
                names[int(player["id"])] = str(player["name"])
                if wanted <= names.keys():
                    break
    return names


def face_validity_latex(
    table: pd.DataFrame, notes: Sequence[str], model: str, reference: str
) -> str:
    header = ["", "Player", "Passes", "Completion rate", tex_text(model), tex_text(reference)]
    groups = []
    for _, rows in table.groupby("group", sort=False):
        group = []
        for _, row in rows.iterrows():
            name = row["player"] if isinstance(row["player"], str) else f"player {row['player_id']}"
            group.append(
                [
                    f"{tex_text(row['group'])} {int(row['rank'])}",
                    tex_text(name),
                    tex_count(row["n_passes"]),
                    tex_number(row["completion_rate"], 3),
                    tex_number(row["above_expected_per_100"], 2),
                    tex_number(row["reference_above_expected_per_100"], 2),
                ]
            )
        groups.append(group)
    return tex_tabular("llrrrr", header, groups, notes)


def write_face_validity(job: Job, split: str, scored: Scored) -> list[Path]:
    """Write the table of the players of ``split`` (CSV, LaTeX and a record).

    The names of the listed players are read from the raw event files of the matches of
    ``name_matches``. A locked split needs the final stage, and each read gets a row in
    the access log before the file is opened (SPEC section 2).
    """
    check_splits([split], allow_locked=job.final)
    locked = split in LOCKED_SPLITS
    settings = job.controls.face_validity
    input = str(settings["input"])
    model = next(
        (
            m.name
            for m in job.mixtures()
            if m.family == settings["family"] and m.budget == settings["budget"]
        ),
        None,
    )
    reference = str(settings["reference"])
    for name in (model, reference):
        if name is None or (name, input) not in scored.probability:
            raise StageError(f"the table of the players needs the forecast of {name} ({input})")
    ids = scored.ids
    table = face_validity_table(
        ids,
        scored.probability[(model, input)],
        scored.probability[(reference, input)],
        int(settings["min_passes"]),
        int(settings["n_listed"]),
    )
    out = job.path("tables") / split
    files = [out / "face_validity.csv", out / "face_validity.tex", out / "face_validity.json"]
    event_files: list[str] = []

    def before_read(path: Path, wanted: set[int]) -> None:
        event_files.append(job.shown(path))
        if locked:
            # No pass of the event file is kept, so the row counts no passes.
            note = f"names of {len(wanted)} listed players only, from {job.shown(path)}"
            log_access(job, split, 0, files[0], [], note)

    names = player_names(job.path("raw"), name_matches(ids, set(table["player_id"])), before_read)
    table["player"] = table["player_id"].map(names).astype(object)
    table["player"] = table["player"].where(table["player"].notna(), None)
    n_named = int(table["player"].notna().sum())
    n_eligible = int((ids.groupby("player_id").size() >= int(settings["min_passes"])).sum())
    notes = [
        f"Caption: {FACE_CAPTION}",
        f"Split {split}, {input} input. Players with at least {settings['min_passes']} passes "
        f"of the split ({n_eligible} players); the {settings['n_listed']} highest and lowest "
        f"by {model}. Columns {model} and {reference}: completions above expected per 100 "
        "passes with the forecast of each.",
        "Names from the event files of the source."
        if n_named == len(table)
        else f"Names from the event files of the source; {len(table) - n_named} players "
        "without a name are shown by their id.",
    ]
    out.mkdir(parents=True, exist_ok=True)
    table.to_csv(files[0], index=False)
    files[1].write_text(face_validity_latex(table, notes, model, reference))
    write_json(
        files[2],
        {
            "caption": FACE_CAPTION,
            "split": split,
            "input": input,
            "model": model,
            "reference": reference,
            "min_passes": int(settings["min_passes"]),
            "n_listed": int(settings["n_listed"]),
            "n_players_eligible": n_eligible,
            "n_passes_without_player": int(ids["player_id"].isna().sum()),
            "n_players_named": n_named,
            "names_from": job.shown(job.path("raw")),
            "names_rule": "one event file per match of name_matches; only the names of the "
            "listed players are kept; on a locked split each read is a row of the access log",
            "event_files_read": event_files,
            "tables": [job.shown(file) for file in files[:2]],
            **job.provenance(),
        },
    )
    return files


# ----- label shuffle -------------------------------------------------------------------


def nc2_table(record: Mapping[str, Any]) -> pd.DataFrame:
    """One row per model and input of the record of the label shuffle (``nc2.json``).

    ``auc_permuted_validation_r0``: check (a). ``auc_true_r0``: the first permutation
    against the true labels. The other columns summarize the replicates against the
    true labels: mean, standard deviation (divisor n - 1), range, the number of
    replicates with an AUC above 0.5 and the t interval of the mean; the same for
    "log-loss minus the log-loss of the constant forecast".
    """
    rows = []
    for entry in record["models"]:
        true = entry["true_labels"]
        auc, loss = true["auc"], true["log_loss_minus_prior"]
        rows.append(
            {
                "model": entry["model"],
                "input": entry["input"],
                "auc_permuted_validation_r0": entry["permuted_validation"]["auc"],
                "auc_true_r0": entry["first_form"]["auc"],
                "n_replicates": true["n_replicates"],
                "auc_mean": auc["mean"],
                "auc_sd": auc["sd"],
                "auc_min": auc["min"],
                "auc_max": auc["max"],
                "n_auc_above_half": auc["n_above"],
                "t_quantile": auc["t_quantile"],
                "auc_lower": auc["lower"],
                "auc_upper": auc["upper"],
                "interval_contains_half": auc["contains_centre"],
                "log_loss_difference_mean": loss["mean"],
                "log_loss_difference_sd": loss["sd"],
                "log_loss_difference_lower": loss["lower"],
                "log_loss_difference_upper": loss["upper"],
                "missing_replicates": " ".join(str(r) for r in true["missing_replicates"]),
            }
        )
    return pd.DataFrame(rows, columns=NC2_COLUMNS)


def nc2_latex(table: pd.DataFrame, decimals: int, notes: Sequence[str]) -> str:
    """The table of the label shuffle as a ``booktabs`` tabular, one group per model."""
    header = ["Model", "Input", "AUC perm.", "AUC true", "mean", "$s$", "min", "max"]
    header += ["$>0.5$", "$t$ interval", "$\\Delta$ log-loss"]
    groups = []
    for _, rows in table.groupby("model", sort=False):
        group = []
        for _, row in rows.iterrows():
            cells = [tex_text(row["model"]), tex_text(row["input"])]
            cells += [
                tex_number(row[column], decimals)
                for column in (
                    "auc_permuted_validation_r0",
                    "auc_true_r0",
                    "auc_mean",
                    "auc_sd",
                    "auc_min",
                    "auc_max",
                )
            ]
            cells += [f"{tex_count(row['n_auc_above_half'])}/{tex_count(row['n_replicates'])}"]
            lower, upper = (tex_number(row[c], decimals) for c in ("auc_lower", "auc_upper"))
            cells += [f"[{lower}, {upper}]", tex_small(row["log_loss_difference_mean"])]
            group.append(cells)
        groups.append(group)
    return tex_tabular("ll" + "r" * (len(header) - 2), header, groups, notes)


def write_nc2_table(job: Job, record: Mapping[str, Any]) -> list[Path]:
    """Write the table of the label shuffle (CSV and LaTeX) from its record."""
    table = nc2_table(record)
    low, high = record["auc_range"]
    planned = int(record["replicates"]["planned"])
    smoke = "SMOKE RUN on a subsample of the rows: a test of the code, not a result. "
    notes = [
        (smoke if job.smoke else "")
        + "Label shuffle NC2 (SPEC 7.3 and 8): class fits on permuted training labels, "
        f"scored on the {record['n']} passes of the split {record['split']}.",
        "AUC perm.: first permutation, AUC against one permutation of the validation "
        f"labels; the gate is the range [{low:g}, {high:g}]. AUC true: the same forecast "
        "against the true labels.",
        f"mean, s, min, max: AUC against the true labels over {planned} permutations of "
        "the training labels (s with the divisor n - 1). >0.5: permutations with an AUC "
        f"above 0.5. t interval: mean +- t s / sqrt(n), level {record['interval_level']:g}; "
        "it must contain 0.5.",
        "Delta log-loss: mean over the permutations of the log-loss minus the log-loss of "
        "the constant forecast (training completion rate).",
    ]
    if record["check_b"]["missing"]:
        notes.append(f"Replicates without a forecast: {record['check_b']['missing']}.")
    out = job.path("tables")
    out.mkdir(parents=True, exist_ok=True)
    files = [out / "nc2.csv", out / "nc2.tex"]
    table.to_csv(files[0], index=False)
    files[1].write_text(nc2_latex(table, job.controls.mean_decimals, notes))
    return files
