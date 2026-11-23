"""Pitch coordinates of SPEC section 2.

StatsBomb records x in [0, 120] and y in [0, 80]. The team that acts always attacks from
left to right (toward x = 120), and y grows toward the right-hand side of that team.
The model uses metres, with Y flipped so that it grows toward the left-hand side of the
attacking team. Then the usual mathematical angle has theta = 0 toward the opponent goal
and theta = +pi/2 toward the left of the attacking team.
"""

from dataclasses import dataclass
from typing import Any

import numpy as np
from numpy.typing import ArrayLike, NDArray

FloatArray = NDArray[np.float64]


@dataclass(frozen=True)
class Pitch:
    """Size of the pitch in metres and the StatsBomb range it is converted from."""

    length_m: float = 105.0
    width_m: float = 68.0
    statsbomb_x_max: float = 120.0
    statsbomb_y_max: float = 80.0

    @classmethod
    def from_config(cls, config: dict[str, Any]) -> "Pitch":
        return cls(**{key: float(value) for key, value in config["pitch"].items()})


def clip_to_pitch(x: ArrayLike, y: ArrayLike, pitch: Pitch = Pitch()) -> tuple[FloatArray, ...]:
    """Clip StatsBomb coordinates to [0, 120] x [0, 80]."""
    x_clipped = np.clip(np.asarray(x, dtype=float), 0.0, pitch.statsbomb_x_max)
    y_clipped = np.clip(np.asarray(y, dtype=float), 0.0, pitch.statsbomb_y_max)
    return x_clipped, y_clipped


def to_metres(x: ArrayLike, y: ArrayLike, pitch: Pitch = Pitch()) -> tuple[FloatArray, ...]:
    """StatsBomb units to metres: X = x * 105/120, Y = (80 - y) * 68/80 (SPEC section 2)."""
    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    x_m = x * (pitch.length_m / pitch.statsbomb_x_max)
    y_m = (pitch.statsbomb_y_max - y) * (pitch.width_m / pitch.statsbomb_y_max)
    return x_m, y_m


def length_and_direction(
    s_x: ArrayLike, s_y: ArrayLike, e_x: ArrayLike, e_y: ArrayLike
) -> tuple[FloatArray, ...]:
    """Length r, log-length ell and direction theta of the vector from s to e.

    r = ||e - s||, ell = log r, theta = atan2(e_y - s_y, e_x - s_x) in (-pi, pi]
    (SPEC section 2). ``atan2`` returns -pi for a vector along the negative x axis with a
    negative zero in y. That value is mapped to +pi so that the interval is half open.
    A pass of length zero has ell = -inf and theta = 0.
    """
    d_x = np.asarray(e_x, dtype=float) - np.asarray(s_x, dtype=float)
    d_y = np.asarray(e_y, dtype=float) - np.asarray(s_y, dtype=float)
    r = np.hypot(d_x, d_y)
    with np.errstate(divide="ignore"):
        ell = np.log(r)
    theta = np.arctan2(d_y, d_x)
    theta = np.where(theta == -np.pi, np.pi, theta)
    return r, ell, theta
