"""Example report of one team: the pass patterns it uses more or less than the league.

SPEC 7.4, "Example report" (amendment 10). The components of one model stay frozen. The
league weights pi are the weights of the model; the team weights pi^T are the shrunk
weights of the team forecast at n adaptation matches (training passes only), read from
the weights file of that phase.

    team        = argmax_T  1/2 sum_k |pi^T_k - pi_k|      (total variation)
    components  = the n_components largest |pi^T_k - pi_k| of that team

Each component is drawn on the pitch (attack to the right):

- an ellipse, the 1-standard-deviation contour of the start point under the component.
  In a component, ``z | theta ~ N(alpha + B u(theta), S)`` with ``u = (cos, sin)`` and
  ``theta ~ vM(mu, kappa)``. With ``A_p = I_p(kappa) / I_0(kappa)``:

      E[u]   = A_1 u(mu)
      Cov[u] = R(mu) diag((1 + A_2) / 2 - A_1^2, (1 - A_2) / 2) R(mu)^T
      E[s]   = alpha_s + A_1 B_s u(mu)
      Cov[s] = S_ss + B_s Cov[u] B_s^T

  where ``s`` is the first two entries of z and R(mu) the rotation by mu. The ellipse
  is ``(x - E[s])^T Cov[s]^-1 (x - E[s]) = 1``. (For IND, B = 0 and this is the Gaussian
  of the component.)
- an arrow from E[s] along the mean direction mu, with the typical length
  ``exp(E[ell | theta = mu]) = exp(alpha_ell + B_ell u(mu))``: the median length of a
  pass of the component in its mean direction.

The colour of a component is ``pi^T_k - pi_k``. The name of the team is read from the
match lists of the source, from entries of training matches only.
"""

import logging
import re
from collections.abc import Collection, Mapping
from pathlib import Path
from typing import Any

import matplotlib

matplotlib.use("Agg")

import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib import patheffects  # noqa: E402
from matplotlib.cm import ScalarMappable  # noqa: E402
from matplotlib.colors import TwoSlopeNorm  # noqa: E402
from matplotlib.patches import Ellipse, FancyArrowPatch  # noqa: E402
from scipy.special import ive  # noqa: E402

from cylmix.config import competitions, load_config  # noqa: E402
from cylmix.data.download import local_path, matches_source  # noqa: E402
from cylmix.data.parse import read_json_gz  # noqa: E402
from cylmix.decision.destination import (  # noqa: E402
    MISSING,
    StageError,
    read_json,
    write_json,
)
from cylmix.decision.destination_figures import _draw_pitch  # noqa: E402
from cylmix.decision.retrieval_run import WRITTEN, Job, _plain  # noqa: E402
from cylmix.main_figures import INK, SURFACE, _save  # noqa: E402
from cylmix.models import GaussianVonMisesMixture, model_from_json  # noqa: E402
from cylmix.provenance import file_sha256  # noqa: E402

logger = logging.getLogger(__name__)

WEIGHT_PREFIX = "w"
WEIGHT_COLUMN = re.compile(rf"{WEIGHT_PREFIX}\d+")
ID_COLUMNS: list[str] = ["team_id", "n_passes", "tau"]
DIFFERENCE_COLOURS = "RdBu_r"
REPORT = "example report"
NUMBER_COLUMNS: list[str] = [
    "team_id",
    "team",
    "rank",
    "component",
    "weight_league",
    "weight_team",
    "difference",
    "start_x",
    "start_y",
    "cov_xx",
    "cov_xy",
    "cov_yy",
    "semi_major_m",
    "semi_minor_m",
    "ellipse_angle_deg",
    "direction_rad",
    "direction_deg",
    "kappa",
    "typical_length_m",
    "end_x",
    "end_y",
]


# ----- the components ------------------------------------------------------------------


def direction_moments(mu: np.ndarray, kappa: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean (K, 2) and covariance (K, 2, 2) of ``u(theta)`` for ``theta ~ vM(mu, kappa)``.

    ``E[u] = A_1 u(mu)`` and ``Cov[u] = R diag((1 + A_2) / 2 - A_1^2, (1 - A_2) / 2) R^T``
    with ``A_p = I_p(kappa) / I_0(kappa)`` and R the rotation by mu.
    """
    mu, kappa = np.asarray(mu, dtype=float), np.asarray(kappa, dtype=float)
    # The scaled Bessel functions keep the ratios finite for a large kappa.
    a1, a2 = ive(1, kappa) / ive(0, kappa), ive(2, kappa) / ive(0, kappa)
    cos, sin = np.cos(mu), np.sin(mu)
    rotation = np.stack([np.stack([cos, -sin], axis=-1), np.stack([sin, cos], axis=-1)], axis=-2)
    spread = np.zeros((*mu.shape, 2, 2))
    spread[..., 0, 0] = 0.5 * (1.0 + a2) - a1**2
    spread[..., 1, 1] = 0.5 * (1.0 - a2)
    mean = a1[..., None] * np.stack([cos, sin], axis=-1)
    return mean, rotation @ spread @ np.swapaxes(rotation, -1, -2)


def start_moments(model: GaussianVonMisesMixture) -> tuple[np.ndarray, np.ndarray]:
    """Mean (K, 2) and covariance (K, 2, 2) of the start point under each component.

    ``E[s] = alpha_s + B_s E[u]`` and ``Cov[s] = S_ss + B_s Cov[u] B_s^T`` (the law of
    total covariance over theta).
    """
    mean_u, cov_u = direction_moments(model.mu, model.kappa)
    b_s = model.B[:, :2, :]
    mean = model.alpha[:, :2] + np.einsum("kij,kj->ki", b_s, mean_u)
    return mean, model.cov[:, :2, :2] + b_s @ cov_u @ np.swapaxes(b_s, 1, 2)


def typical_length(model: GaussianVonMisesMixture) -> np.ndarray:
    """``exp(alpha_ell + B_ell u(mu))`` in metres, shape (K,).

    ``alpha_ell + B_ell u(theta)`` is the mean of ell given theta in the component (the
    start integrated out), so this is the median length of a pass in the mean direction.
    """
    direction = np.column_stack([np.cos(model.mu), np.sin(model.mu)])
    return np.exp(model.alpha[:, 2] + np.einsum("kj,kj->k", model.B[:, 2, :], direction))


def ellipse_axes(cov: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Semi-major axis, semi-minor axis and angle of the major axis of ``x^T cov^-1 x = 1``.

    The axes are the roots of the eigenvalues of ``cov``; the angle is in degrees.
    """
    values, vectors = np.linalg.eigh(cov)
    major = vectors[..., :, 1]
    angle = np.degrees(np.arctan2(major[..., 1], major[..., 0]))
    return np.sqrt(values[..., 1]), np.sqrt(values[..., 0]), angle


# ----- the team ------------------------------------------------------------------------


def read_team_weights(path: Path, n_components: int, tolerance: float) -> pd.DataFrame:
    """The weights file: one row per team with ``team_id, n_passes, tau, w0, w1, ...``.

    Sorted by team id. The weights of each team must be non-negative and sum to 1.
    """
    table = pd.read_csv(path)
    columns = [*ID_COLUMNS, *(f"{WEIGHT_PREFIX}{k}" for k in range(n_components))]
    missing = [column for column in columns if column not in table.columns]
    extra = [c for c in table.columns if WEIGHT_COLUMN.fullmatch(c) and c not in columns]
    if missing or extra:
        raise StageError(
            f"{path} needs the columns {columns[:3]} and one weight per component "
            f"(missing {missing}, not expected {extra})"
        )
    if table.empty or table["team_id"].duplicated().any():
        raise StageError(f"{path} needs one row per team")
    weights = table[columns[3:]].to_numpy(dtype=float)
    if not np.isfinite(weights).all() or np.any(weights < 0.0):
        raise StageError(f"{path} holds a weight that is not a finite, non-negative number")
    if np.abs(weights.sum(axis=1) - 1.0).max() > tolerance:
        raise StageError(f"the weights of a team in {path} do not sum to 1")
    return table.sort_values("team_id", kind="stable").reset_index(drop=True)


def total_variation(team_weights: np.ndarray, league_weights: np.ndarray) -> np.ndarray:
    """``1/2 sum_k |pi^T_k - pi_k|`` of each team, shape (T,)."""
    return 0.5 * np.abs(np.asarray(team_weights) - np.asarray(league_weights)).sum(axis=-1)


def largest_differences(difference: np.ndarray, n: int) -> np.ndarray:
    """Indices of the ``n`` largest ``|difference|``, largest first (the smaller index on a tie)."""
    order = np.argsort(-np.abs(np.asarray(difference, dtype=float)), kind="stable")
    return order[:n]


def team_names(
    raw_dir: Path,
    experiment: Mapping[str, Any],
    splits: Mapping[str, str],
    split: str,
    wanted: Collection[int],
) -> dict[int, str]:
    """Names of the teams of ``wanted``, from the match lists of the core competitions.

    Only the entries of matches of ``split`` are looked at. A team without such a match,
    or a match list that is not there, gives no name.
    """
    names: dict[int, str] = {}
    wanted = {int(team_id) for team_id in wanted}
    for competition in competitions(dict(experiment)):
        if competition["group"] != "core":
            continue
        source = matches_source(competition["competition_id"], competition["season_id"])
        path = raw_dir / local_path(source)
        if not path.exists():
            continue
        for match in read_json_gz(path):
            if splits.get(str(match["match_id"])) != split:
                continue
            for side in ("home", "away"):
                team = match[f"{side}_team"]
                if int(team[f"{side}_team_id"]) in wanted:
                    names[int(team[f"{side}_team_id"])] = str(team[f"{side}_team_name"])
    return names


def report_numbers(
    model: GaussianVonMisesMixture,
    team_weights: np.ndarray,
    n_components: int,
    team_id: int,
    team: str,
) -> pd.DataFrame:
    """One row per shown component: the weights, the start ellipse and the arrow."""
    league = model.weights
    difference = np.asarray(team_weights, dtype=float) - league
    shown = largest_differences(difference, n_components)
    mean, cov = start_moments(model)
    major, minor, angle = ellipse_axes(cov)
    length = typical_length(model)
    direction = np.column_stack([np.cos(model.mu), np.sin(model.mu)])
    end = mean + length[:, None] * direction
    table = pd.DataFrame(
        {
            "team_id": int(team_id),
            "team": team,
            "rank": np.arange(1, shown.shape[0] + 1),
            "component": shown,
            "weight_league": league[shown],
            "weight_team": np.asarray(team_weights, dtype=float)[shown],
            "difference": difference[shown],
            "start_x": mean[shown, 0],
            "start_y": mean[shown, 1],
            "cov_xx": cov[shown, 0, 0],
            "cov_xy": cov[shown, 0, 1],
            "cov_yy": cov[shown, 1, 1],
            "semi_major_m": major[shown],
            "semi_minor_m": minor[shown],
            "ellipse_angle_deg": angle[shown],
            "direction_rad": model.mu[shown],
            "direction_deg": np.degrees(model.mu[shown]),
            "kappa": model.kappa[shown],
            "typical_length_m": length[shown],
            "end_x": end[shown, 0],
            "end_y": end[shown, 1],
        }
    )
    return table[NUMBER_COLUMNS]


# ----- the figure ----------------------------------------------------------------------


def report_figure(numbers: pd.DataFrame, title: str, note: str, stem: Path) -> list[Path]:
    """The components of ``numbers`` on the pitch; PDF, PNG and the numbers as CSV."""
    figure, axis = plt.subplots(figsize=(7.2, 5.9), facecolor=SURFACE, layout="constrained")
    _draw_pitch(axis)
    percent = 100.0 * numbers["difference"].to_numpy()
    limit = float(np.abs(percent).max()) if percent.size and np.abs(percent).max() > 0 else 1.0
    norm = TwoSlopeNorm(vmin=-limit, vcenter=0.0, vmax=limit)
    colours = plt.get_cmap(DIFFERENCE_COLOURS)
    halo = [patheffects.withStroke(linewidth=2.0, foreground=SURFACE)]
    for row, value in zip(numbers.itertuples(index=False), percent, strict=True):
        colour = colours(norm(value))
        axis.add_patch(
            Ellipse(
                (row.start_x, row.start_y),
                2.0 * row.semi_major_m,
                2.0 * row.semi_minor_m,
                angle=row.ellipse_angle_deg,
                facecolor=colour,
                edgecolor=INK,
                linewidth=0.6,
                alpha=0.6,
                zorder=2,
            )
        )
        axis.add_patch(
            FancyArrowPatch(
                (row.start_x, row.start_y),
                (row.end_x, row.end_y),
                arrowstyle="-|>",
                mutation_scale=11,
                linewidth=1.3,
                color=INK,
                zorder=5,
            )
        )
        axis.text(
            row.start_x - 1.5,
            row.start_y,
            f"{row.rank}: {value:+.1f}",
            ha="right",
            va="center",
            fontsize=7.5,
            color=INK,
            path_effects=halo,
            zorder=6,
        )
    bar = figure.colorbar(
        ScalarMappable(norm=norm, cmap=colours),
        ax=axis,
        orientation="horizontal",
        shrink=0.6,
        aspect=40,
        pad=0.02,
    )
    bar.set_label("Team weight minus league weight (percentage points)", fontsize=8, color=INK)
    bar.ax.tick_params(labelsize=7.5, colors=INK, length=2.5)
    bar.outline.set_visible(False)
    axis.set_title(title, fontsize=10, color=INK, loc="left")
    # The note is the label of the x axis, so the layout keeps it clear of the colour bar.
    axis.set_xlabel(note, fontsize=6.5, color=INK, loc="left")
    return _save(figure, stem, numbers)


# ----- the stage -----------------------------------------------------------------------


def weights_file(job: Job) -> Path:
    report = job.controls.report
    return job.path("team_weights") / f"{report['model']}__n{int(report['n_matches'])}.csv"


def stage_report(job: Job) -> dict[str, str]:
    """Write the report figure of the team that differs most from the league.

    Reads the frozen model, the weights file of the team forecast, the split manifest
    and the match lists; no pass. Without the weights file the stage reports a missing
    input.
    """
    report = job.controls.report
    name, n_shown = str(report["model"]), int(report["n_components"])
    source, model_file = weights_file(job), job.path("models") / f"{name}.json"
    for file in (source, model_file):
        if not file.exists():
            logger.warning("%s: %s (no file %s)", REPORT, MISSING, file)
            return {REPORT: MISSING}
    model = model_from_json(model_file.read_text())
    if not isinstance(model, GaussianVonMisesMixture):
        raise StageError(f"the report needs a model with one direction per component, not {name}")
    weights = read_team_weights(source, model.K, float(report["weight_sum_tolerance"]))
    tau = weights["tau"].unique()
    if tau.shape[0] != 1:
        raise StageError(f"{source} holds more than one tau: {sorted(tau.tolist())}")
    columns = [f"{WEIGHT_PREFIX}{k}" for k in range(model.K)]
    distance = total_variation(weights[columns].to_numpy(dtype=float), model.weights)
    # The rows are sorted by team id, so the smaller id wins a tie.
    chosen = int(np.argmax(distance))
    team_id = int(weights.loc[chosen, "team_id"])
    train = job.controls.gallery_split
    names = team_names(
        job.path("raw"),
        load_config(job.path("experiment")),
        read_json(job.path("splits"))["splits"],
        train,
        {team_id},
    )
    team = names.get(team_id, f"team {team_id}")
    numbers = report_numbers(
        model, weights.loc[chosen, columns].to_numpy(dtype=float), n_shown, team_id, team
    )
    n_matches = int(report["n_matches"])
    title = f"{team}: the {len(numbers)} pass patterns that differ most from the league"
    note = (
        f"{name}, team weights from its {n_matches} most recent training matches "
        f"(tau = {float(tau[0]):g}); total variation to the league {distance[chosen]:.3f}. "
        "Attack to the right.\nEllipse: 1-sd region of the start point. Arrow: mean direction "
        "and typical length. Label: rank and weight difference."
    )
    stem = job.path("figures") / f"team_report_{name}"
    files = report_figure(numbers, title, note, stem)
    ranking = pd.DataFrame(
        {"team_id": weights["team_id"].to_numpy(), "total_variation": distance}
    ).sort_values(["total_variation", "team_id"], ascending=[False, True], kind="stable")
    record = {
        "rule": "team with the largest total variation 1/2 sum_k |pi^T_k - pi_k| between its "
        "shrunk weights and the weights of the model (the smaller team id on a tie); its "
        "components with the largest |pi^T_k - pi_k|",
        "model": name,
        "model_file": job.shown(model_file),
        "model_sha256": file_sha256(model_file),
        "weights_file": job.shown(source),
        "weights_sha256": file_sha256(source),
        "n_matches": n_matches,
        "tau": float(tau[0]),
        "n_teams": int(len(weights)),
        "team_id": team_id,
        "team": team,
        "team_named": team_id in names,
        "name_from": f"match lists under {job.shown(job.path('raw'))}, entries of {train} "
        "matches only",
        "n_passes": int(weights.loc[chosen, "n_passes"]),
        "total_variation": float(distance[chosen]),
        "total_variation_of_the_next_teams": ranking.head(5).to_dict(orient="records"),
        "n_components": int(len(numbers)),
        "components": numbers["component"].astype(int).tolist(),
        "ellipse": "1-standard-deviation contour of the start point: mean alpha_s + A_1 B_s "
        "u(mu), covariance S_ss + B_s Cov[u] B_s^T",
        "arrow": "from the start mean along mu, length exp(alpha_ell + B_ell u(mu)) metres",
        "files": [job.shown(file) for file in files],
        **job.provenance(),
    }
    write_json(stem.with_suffix(".json"), _plain(record))
    return {str(file): WRITTEN for file in [*files, stem.with_suffix(".json")]}
