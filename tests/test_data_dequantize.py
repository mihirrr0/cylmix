"""Grid measurement and dequantization noise of SPEC section 2."""

import numpy as np
import pytest

from cylmix.data.coordinates import clip_to_pitch
from cylmix.data.dequantize import (
    dequantize,
    match_noise,
    measure_grid_step,
    share_on_grid,
)
from cylmix.seeds import stream

SEED = 20261115


def _grid_values(step: float, n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    return np.round(rng.integers(0, int(120 / step) + 1, n) * step, 6)


@pytest.mark.parametrize("step", [1.0, 0.5, 0.1, 0.05, 0.01])
def test_measure_grid_step_recovers_the_step(step):
    measured, share = measure_grid_step(_grid_values(step, 5000))
    assert measured == step
    assert share == 1.0


def test_measure_grid_step_ignores_a_few_stray_values():
    values = _grid_values(0.1, 100_000)
    values[:50] += 0.033
    measured, share = measure_grid_step(values)
    assert measured == 0.1
    assert share == pytest.approx(1 - 50 / 100_000)


def test_measure_grid_step_of_a_mixture_is_the_finer_step():
    values = np.concatenate([_grid_values(1.0, 5000), _grid_values(0.1, 5000, seed=1)])
    assert measure_grid_step(values)[0] == 0.1
    assert share_on_grid(values, 1.0) < 0.999


def test_measure_grid_step_without_a_grid():
    rng = np.random.default_rng(0)
    step, share = measure_grid_step(rng.uniform(0, 120, 5000))
    assert np.isnan(step) and np.isnan(share)
    assert np.isnan(measure_grid_step(np.array([]))[0])


def test_stream_depends_on_name_and_keys_only():
    a = np.random.default_rng(stream(SEED, "dequantization", 7)).random(4)
    b = np.random.default_rng(stream(SEED, "dequantization", 7)).random(4)
    np.testing.assert_array_equal(a, b)
    for other in (
        stream(SEED, "dequantization", 8),
        stream(SEED, "init", 7),
        stream(1, "dequantization", 7),
    ):
        assert not np.array_equal(a, np.random.default_rng(other).random(4))


def test_noise_is_bounded_by_half_a_step():
    rng = np.random.default_rng(0)
    coordinates = np.round(rng.uniform(0, 80, (20_000, 4)), 1)
    match_ids = np.repeat(np.arange(20), 1000)
    for step in (0.1, 1.0):
        moved = dequantize(coordinates, match_ids, step, SEED) - coordinates
        assert np.all(np.abs(moved) <= step / 2)
        # Uniform on the cell: mean 0 and variance h^2 / 12.
        assert abs(moved.mean()) < 0.01 * step
        assert moved.var() == pytest.approx(step**2 / 12, rel=0.02)
        # The 4 coordinates get independent noise.
        correlation = np.corrcoef(moved, rowvar=False)
        assert np.all(np.abs(correlation[~np.eye(4, dtype=bool)]) < 0.03)


def test_noise_is_deterministic():
    coordinates = np.full((500, 4), 40.0)
    match_ids = np.repeat([11, 12], 250)
    first = dequantize(coordinates, match_ids, 0.1, SEED)
    second = dequantize(coordinates, match_ids, 0.1, SEED)
    np.testing.assert_array_equal(first, second)
    assert not np.array_equal(first, dequantize(coordinates, match_ids, 0.1, SEED + 1))
    assert not np.array_equal(first[:250], first[250:])


def test_noise_of_a_match_is_independent_of_the_other_matches():
    rng = np.random.default_rng(0)
    coordinates = np.round(rng.uniform(0, 80, (900, 4)), 1)
    match_ids = np.repeat([30, 10, 20], 300)
    together = dequantize(coordinates, match_ids, 0.1, SEED)

    # Each match alone gives the same values as in the joint call.
    for match_id in (10, 20, 30):
        rows = match_ids == match_id
        alone = dequantize(coordinates[rows], match_ids[rows], 0.1, SEED)
        np.testing.assert_array_equal(alone, together[rows])
        expected = coordinates[rows] + 0.1 * match_noise(SEED, match_id, 300)
        np.testing.assert_array_equal(alone, expected)

    # Another order of the matches, and interleaved rows, change nothing for a match
    # as long as its own rows keep their order.
    order = np.argsort(match_ids, kind="stable")
    np.testing.assert_array_equal(
        dequantize(coordinates[order], match_ids[order], 0.1, SEED), together[order]
    )
    interleaved = np.concatenate([np.arange(0, 900, 2), np.arange(1, 900, 2)])
    interleaved.sort()
    mixed = rng.permutation(3)
    blocks = np.concatenate([np.flatnonzero(match_ids == m) for m in np.array([30, 10, 20])[mixed]])
    np.testing.assert_array_equal(
        dequantize(coordinates[blocks], match_ids[blocks], 0.1, SEED), together[blocks]
    )


def test_step_per_row():
    coordinates = np.full((400, 4), 40.0)
    match_ids = np.repeat([1, 2], 200)
    step = np.repeat([0.1, 1.0], 200)
    moved = dequantize(coordinates, match_ids, step, SEED) - coordinates
    assert np.abs(moved[:200]).max() <= 0.05
    assert 0.05 < np.abs(moved[200:]).max() <= 0.5


def test_clipping_after_noise_keeps_points_on_the_pitch():
    # Values on the touch lines and goal lines can leave the pitch by up to h / 2.
    coordinates = np.tile([0.0, 80.0, 120.0, 0.0], (2000, 1))
    noisy = dequantize(coordinates, np.zeros(2000, dtype=int), 0.1, SEED)
    assert noisy[:, 0].min() < 0 and noisy[:, 1].max() > 80 and noisy[:, 2].max() > 120
    s_x, s_y = clip_to_pitch(noisy[:, 0], noisy[:, 1])
    e_x, e_y = clip_to_pitch(noisy[:, 2], noisy[:, 3])
    for x in (s_x, e_x):
        assert x.min() >= 0 and x.max() <= 120
    for y in (s_y, e_y):
        assert y.min() >= 0 and y.max() <= 80
    # Points inside the pitch are not changed by the clip.
    inside = (noisy[:, 0] >= 0) & (noisy[:, 0] <= 120)
    np.testing.assert_array_equal(s_x[inside], noisy[inside, 0])


def test_dequantize_checks_shapes():
    with pytest.raises(ValueError, match="shape"):
        dequantize(np.zeros((3, 2)), np.zeros(3), 0.1, SEED)
    with pytest.raises(ValueError, match="match id"):
        dequantize(np.zeros((3, 4)), np.zeros(2), 0.1, SEED)
