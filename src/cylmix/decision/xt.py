"""Grid xT surface of SPEC section 7.2: the zone values behind the predicted endpoint value.

The value xT(z) of a zone is the probability that the team scores from a ball in z when
it either shoots or moves the ball (pass or carry) and then goes on from the new zone:

    xT = s∘g + m∘(T · xT)

with, for a zone z with ``n_shot`` shots and ``n_move`` moves that start in it,
``n = n_shot + n_move``:

    s_z = n_shot / n                    share of actions that are shots
    g_z = goals / n_shot                goal rate of the shots (0 when n_shot = 0)
    m_z = n_move / n                    share of actions that are moves
    T[z, z'] = (successful moves from z that end in z') / n_move   (0 when n_move = 0)

A failed move has the value 0, so a row of T sums to the success rate of the moves of z
and not to 1. The equation is solved by value iteration from xT⁰ = 0.

Zones are the 16 x 12 grid of ``cylmix.pitch.zone_index`` (section 7.1), on the recorded
coordinates in metres.
"""

import json
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from cylmix.pitch import N_ZONES, PITCH_LENGTH, PITCH_WIDTH, ZONES_X, ZONES_Y, zone_index

MOVE_TYPES: tuple[str, ...] = ("Pass", "Carry")
SHOT_TYPE = "Shot"
ACTION_COLUMNS: tuple[str, ...] = (
    "action_type",
    "start_x_m",
    "start_y_m",
    "end_x_m",
    "end_y_m",
    "success",
    "goal",
)
DEFAULT_TOLERANCE = 1.0e-8
DEFAULT_MAX_ITERATIONS = 10_000
TABLE_COLUMNS: list[str] = [
    "zone",
    "i_x",
    "i_y",
    "xT",
    "shot_prob",
    "goal_prob",
    "move_prob",
    "move_success_rate",
    "n_shots",
    "n_goals",
    "n_moves",
]
_VECTORS: tuple[str, ...] = (
    "values",
    "shot_prob",
    "goal_prob",
    "move_prob",
    "n_shots",
    "n_moves",
    "n_goals",
)


@dataclass(frozen=True)
class XTSurface:
    """The xT surface and the numbers it is built from. Index = zone, 0 to 191.

    ``values`` (192,): xT of each zone. ``shot_prob``, ``goal_prob``, ``move_prob``
    (192,): s, g and m of the module text. ``transition`` (192, 192): T, row = start zone.
    ``n_shots``, ``n_moves``, ``n_goals`` (192,): counts by start zone, after the drop.
    ``iterations``: number of updates that were made; ``values`` is the result of the
    last one. ``max_change``: largest absolute change of a zone value in the last update.
    ``converged``: ``max_change`` is below the tolerance. ``n_dropped``: actions that are
    not in the counts because a point they need is off the pitch (a move: start or end;
    a shot: start).
    """

    values: np.ndarray
    shot_prob: np.ndarray
    goal_prob: np.ndarray
    move_prob: np.ndarray
    transition: np.ndarray
    n_shots: np.ndarray
    n_moves: np.ndarray
    n_goals: np.ndarray
    iterations: int
    max_change: float
    converged: bool
    n_dropped: int

    def grid(self) -> np.ndarray:
        """``values`` as a (16, 12) array indexed [i_x, i_y] (zone = 12 i_x + i_y)."""
        return self.values.reshape(ZONES_X, ZONES_Y)

    def to_json(self, provenance: Mapping[str, Any] | None = None) -> str:
        """The surface as JSON text. ``provenance`` is stored under its own key.

        Floats are written with ``repr``, so ``from_json`` gives back the same doubles.
        """
        record: dict[str, Any] = {
            "kind": "xt_surface",
            "zones_x": ZONES_X,
            "zones_y": ZONES_Y,
            "iterations": int(self.iterations),
            "max_change": float(self.max_change),
            "converged": bool(self.converged),
            "n_dropped": int(self.n_dropped),
        }
        for name in _VECTORS:
            record[name] = getattr(self, name).tolist()
        record["transition"] = self.transition.tolist()
        if provenance is not None:
            record["provenance"] = dict(provenance)
        return json.dumps(record, allow_nan=False) + "\n"

    @classmethod
    def from_json(cls, text: str) -> "XTSurface":
        """Read the text of ``to_json``. Keys that are not part of the surface are ignored."""
        record = json.loads(text)
        if record.get("kind") != "xt_surface":
            raise ValueError("not the JSON text of an xT surface")
        if (record["zones_x"], record["zones_y"]) != (ZONES_X, ZONES_Y):
            raise ValueError("the surface was made on a different zone grid")
        counts = {"n_shots", "n_moves", "n_goals"}
        vectors = {
            name: np.asarray(record[name], dtype=np.int64 if name in counts else float)
            for name in _VECTORS
        }
        surface = cls(
            **vectors,
            transition=np.asarray(record["transition"], dtype=float),
            iterations=int(record["iterations"]),
            max_change=float(record["max_change"]),
            converged=bool(record["converged"]),
            n_dropped=int(record["n_dropped"]),
        )
        _check_shapes(surface)
        return surface


def _check_shapes(surface: XTSurface) -> None:
    for name in _VECTORS:
        if getattr(surface, name).shape != (N_ZONES,):
            raise ValueError(f"{name} must have the shape ({N_ZONES},)")
    if surface.transition.shape != (N_ZONES, N_ZONES):
        raise ValueError(f"transition must have the shape ({N_ZONES}, {N_ZONES})")


def load_xt(path: str | Path) -> XTSurface:
    """Read a surface from a file written with ``XTSurface.to_json``."""
    return XTSurface.from_json(Path(path).read_text())


def _ratio(numerator: np.ndarray, denominator: np.ndarray) -> np.ndarray:
    """``numerator / denominator``, and 0 where the denominator is 0."""
    out = np.zeros(np.broadcast_shapes(numerator.shape, denominator.shape))
    np.divide(numerator, denominator, out=out, where=denominator > 0)
    return out


def value_iteration(
    shot_prob: np.ndarray,
    goal_prob: np.ndarray,
    move_prob: np.ndarray,
    transition: np.ndarray,
    tolerance: float = DEFAULT_TOLERANCE,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
) -> tuple[np.ndarray, int, float, bool]:
    """Solve xT = s∘g + m∘(T · xT) by iteration (SPEC section 7.2).

    xT⁰ = 0 and xT^{t+1} = s∘g + m∘(T · xT^t). The iteration stops at the first t with
    max_z |xT^{t+1} − xT^t| < ``tolerance`` and returns xT^{t+1}, the number of updates
    t + 1, that largest change, and True. After ``max_iterations`` updates without this
    it returns the last surface and False.
    """
    if max_iterations < 1:
        raise ValueError("max_iterations must be at least 1")
    direct = shot_prob * goal_prob
    values = np.zeros_like(direct)
    change = np.inf
    for iteration in range(1, max_iterations + 1):
        updated = direct + move_prob * (transition @ values)
        change = float(np.max(np.abs(updated - values)))
        values = updated
        if change < tolerance:
            return values, iteration, change, True
    return values, max_iterations, change, False


def fit_xt(
    actions: pd.DataFrame,
    tolerance: float = DEFAULT_TOLERANCE,
    max_iterations: int = DEFAULT_MAX_ITERATIONS,
) -> XTSurface:
    """The xT surface of the actions (SPEC section 7.2).

    ``actions`` has the columns ``action_type`` (``Pass``, ``Carry`` or ``Shot``),
    ``start_x_m, start_y_m, end_x_m, end_y_m`` (metres), ``success`` and ``goal``.
    Passes and carries are moves. A move whose start or end is off the pitch is dropped
    and counted. A shot needs its start only (its end is the goal mouth or a block, not
    a zone of the surface) and is dropped and counted if the start is off the pitch.
    """
    missing = [column for column in ACTION_COLUMNS if column not in actions.columns]
    if missing:
        raise ValueError(f"the action table has no column {missing}")
    kind = actions["action_type"].to_numpy(dtype=object)
    is_shot = kind == SHOT_TYPE
    is_move = np.isin(kind, MOVE_TYPES)
    unknown = ~(is_shot | is_move)
    if unknown.any():
        raise ValueError(f"unknown action types: {sorted(set(kind[unknown].tolist()))}")

    start = zone_index(actions[["start_x_m", "start_y_m"]].to_numpy(dtype=float))
    end = zone_index(actions[["end_x_m", "end_y_m"]].to_numpy(dtype=float))
    success = actions["success"].to_numpy(dtype=bool)
    goal = actions["goal"].to_numpy(dtype=bool)

    shot = is_shot & (start >= 0)
    move = is_move & (start >= 0) & (end >= 0)
    n_dropped = int(len(actions) - shot.sum() - move.sum())

    n_shots = np.bincount(start[shot], minlength=N_ZONES)
    n_goals = np.bincount(start[shot & goal], minlength=N_ZONES)
    n_moves = np.bincount(start[move], minlength=N_ZONES)
    completed = move & success
    pairs = np.bincount(N_ZONES * start[completed] + end[completed], minlength=N_ZONES**2)
    n_completed = pairs.reshape(N_ZONES, N_ZONES)

    n_actions = n_shots + n_moves
    shot_prob = _ratio(n_shots, n_actions)
    move_prob = _ratio(n_moves, n_actions)
    goal_prob = _ratio(n_goals, n_shots)
    transition = _ratio(n_completed, n_moves[:, None])

    values, iterations, change, converged = value_iteration(
        shot_prob, goal_prob, move_prob, transition, tolerance, max_iterations
    )
    return XTSurface(
        values=values,
        shot_prob=shot_prob,
        goal_prob=goal_prob,
        move_prob=move_prob,
        transition=transition,
        n_shots=n_shots.astype(np.int64),
        n_moves=n_moves.astype(np.int64),
        n_goals=n_goals.astype(np.int64),
        iterations=iterations,
        max_change=change,
        converged=converged,
        n_dropped=n_dropped,
    )


def surface_table(surface: XTSurface) -> pd.DataFrame:
    """One row per zone: indices, xT, the three probabilities, the success rate, counts.

    ``move_success_rate`` is the row sum of T: the share of the moves of the zone that
    were completed.
    """
    zone = np.arange(N_ZONES)
    table = pd.DataFrame(
        {
            "zone": zone,
            "i_x": zone // ZONES_Y,
            "i_y": zone % ZONES_Y,
            "xT": surface.values,
            "shot_prob": surface.shot_prob,
            "goal_prob": surface.goal_prob,
            "move_prob": surface.move_prob,
            "move_success_rate": surface.transition.sum(axis=1),
            "n_shots": surface.n_shots,
            "n_goals": surface.n_goals,
            "n_moves": surface.n_moves,
        }
    )
    return table[TABLE_COLUMNS]


def xt_figure(surface: XTSurface, stem: Path, title: str | None = None) -> list[Path]:
    """Heat map of the surface on the pitch, written as ``<stem>.pdf`` and ``<stem>.png``.

    The team attacks from left to right. Each cell shows its value in percent, because
    the values near the own goal are too close to each other for the colour to show.
    """
    # Imported here: a module that only needs the surface must not load a plot backend.
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    ink, muted, surface_colour = "#222222", "#8a8a8a", "#ffffff"
    grid = surface.grid()
    figure, axis = plt.subplots(figsize=(7.0, 4.5), constrained_layout=True)
    image = axis.imshow(
        100.0 * grid.T,
        origin="lower",
        extent=(0, PITCH_LENGTH, 0, PITCH_WIDTH),
        cmap="Blues",
        vmin=0.0,
        interpolation="nearest",
        aspect="equal",
    )
    # Faint lines: they run through the numbers of some cells.
    line = {"color": ink, "linewidth": 0.6, "alpha": 0.35}
    axis.add_patch(plt.Rectangle((0, 0), PITCH_LENGTH, PITCH_WIDTH, fill=False, **line))
    axis.plot([PITCH_LENGTH / 2] * 2, [0, PITCH_WIDTH], **line)
    for x in (0.0, PITCH_LENGTH - 16.5):
        axis.add_patch(
            plt.Rectangle((x, (PITCH_WIDTH - 40.32) / 2), 16.5, 40.32, fill=False, **line)
        )
    cell_x, cell_y = PITCH_LENGTH / ZONES_X, PITCH_WIDTH / ZONES_Y
    dark = 0.55 * float(grid.max())
    for i_x in range(ZONES_X):
        for i_y in range(ZONES_Y):
            value = float(grid[i_x, i_y])
            axis.text(
                (i_x + 0.5) * cell_x,
                (i_y + 0.5) * cell_y,
                f"{100.0 * value:.1f}",
                ha="center",
                va="center",
                fontsize=5.5,
                color=surface_colour if value > dark else ink,
            )
    axis.set_xlim(0, PITCH_LENGTH)
    axis.set_ylim(0, PITCH_WIDTH)
    axis.set_xlabel("X (m), the team attacks toward X = 105", fontsize=7.5, color=ink)
    axis.set_ylabel("Y (m), left side of the attacking team is up", fontsize=7.5, color=ink)
    axis.tick_params(labelsize=7.5, colors=ink, length=2.5)
    for side in ("top", "right", "left", "bottom"):
        axis.spines[side].set_color(muted)
    if title:
        axis.set_title(title, fontsize=8.5, color=ink)
    bar = figure.colorbar(image, ax=axis, shrink=0.85, pad=0.02)
    bar.set_label("xT: probability of a goal from the zone (%)", fontsize=7.5, color=ink)
    bar.ax.tick_params(labelsize=7.5, colors=ink, length=2.5)
    bar.outline.set_visible(False)

    stem.parent.mkdir(parents=True, exist_ok=True)
    files = [stem.with_suffix(".pdf"), stem.with_suffix(".png")]
    # No creation date in the PDF, so the same numbers give the same file.
    figure.savefig(files[0], metadata={"CreationDate": None})
    figure.savefig(files[1], dpi=300)
    plt.close(figure)
    return files
