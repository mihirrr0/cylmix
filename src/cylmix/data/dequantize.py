"""Dequantization of the recorded coordinates (SPEC section 2).

StatsBomb records coordinates on a grid, for example in steps of 0.1 units. Many passes
then share the same start or end point, and a continuous density is not well defined.
Uniform noise of one grid step, U(-h/2, +h/2), added to each coordinate, spreads each
recorded value over its own grid cell.
"""

import numpy as np
from numpy.typing import ArrayLike, NDArray

from cylmix.seeds import stream

FloatArray = NDArray[np.float64]

STREAM_NAME = "dequantization"
# Steps that are tested, from coarse to fine, in StatsBomb units.
CANDIDATE_STEPS: tuple[float, ...] = (1.0, 0.5, 0.25, 0.2, 0.1, 0.05, 0.025, 0.02, 0.01, 0.001)
# A value counts as "on the grid" if it is this close to a multiple of the step.
GRID_TOLERANCE = 1e-6
# "Essentially all": a few stray values must not hide the grid of the other values.
MIN_SHARE_ON_GRID = 0.999


def share_on_grid(values: ArrayLike, step: float) -> float:
    """Share of the values that are integer multiples of ``step`` (NaN for no values)."""
    values = np.asarray(values, dtype=float).ravel()
    if values.size == 0:
        return float("nan")
    distance = np.abs(values - step * np.round(values / step))
    return float(np.mean(distance < GRID_TOLERANCE))


def measure_grid_step(values: ArrayLike) -> tuple[float, float]:
    """Grid step h of recorded coordinates, and the share of values on that grid.

    h is the largest candidate step for which at least 99.9% of the values are integer
    multiples of the step. Returns (NaN, NaN) if no candidate step fits or there are no
    values.
    """
    for step in CANDIDATE_STEPS:
        share = share_on_grid(values, step)
        if share >= MIN_SHARE_ON_GRID:
            return step, share
    return float("nan"), float("nan")


def match_noise(master_seed: int, match_id: int, n_rows: int) -> FloatArray:
    """Noise of one match in units of the grid step: shape (n_rows, 4), uniform on [-1/2, 1/2).

    The generator is seeded by the stream ("dequantization", match_id) of the master seed.
    So the noise of a match depends only on the master seed, the match id and the number
    of rows, and not on the other matches in the build or on their order.
    """
    rng = np.random.default_rng(stream(master_seed, STREAM_NAME, match_id))
    return rng.uniform(-0.5, 0.5, size=(n_rows, 4))


def dequantize(
    coordinates: ArrayLike, match_ids: ArrayLike, step: ArrayLike, master_seed: int
) -> FloatArray:
    """Add U(-h/2, +h/2) noise to each of the 4 coordinates of each row.

    ``coordinates`` has shape (n, 4): start x, start y, end x, end y in StatsBomb units.
    ``step`` is h, one value or one value per row. Row i of a match gets the i-th draw of
    that match, so the rows of a match must come in a fixed order (the build uses the
    event index). The result is not clipped.
    """
    coordinates = np.asarray(coordinates, dtype=float)
    match_ids = np.asarray(match_ids)
    if coordinates.ndim != 2 or coordinates.shape[1] != 4:
        raise ValueError(f"coordinates must have shape (n, 4), got {coordinates.shape}")
    if match_ids.shape != (coordinates.shape[0],):
        raise ValueError("one match id per row is needed")
    step = np.broadcast_to(np.asarray(step, dtype=float), (coordinates.shape[0],))

    noise = np.empty_like(coordinates)
    for match_id in np.unique(match_ids):
        rows = np.flatnonzero(match_ids == match_id)
        noise[rows] = match_noise(master_seed, int(match_id), rows.size)
    return coordinates + step[:, None] * noise
