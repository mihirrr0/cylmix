"""Coordinate conversion and the direction convention of SPEC section 2."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from cylmix.data.coordinates import Pitch, clip_to_pitch, length_and_direction, to_metres

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "experiment.yaml"


def test_default_pitch_equals_config():
    with CONFIG.open() as f:
        config = yaml.safe_load(f)
    assert Pitch.from_config(config) == Pitch()
    assert Pitch() == Pitch(105.0, 68.0, 120.0, 80.0)


@pytest.mark.parametrize(
    ("x", "y", "x_m", "y_m"),
    [
        (0.0, 0.0, 0.0, 68.0),
        (120.0, 80.0, 105.0, 0.0),
        (60.0, 40.0, 52.5, 34.0),
        (120.0, 0.0, 105.0, 68.0),
        # Penalty spot of the attacked goal: 12 yards from the goal line.
        (108.0, 40.0, 94.5, 34.0),
        (61.0, 40.1, 53.375, 33.915),
    ],
)
def test_to_metres_known_points(x, y, x_m, y_m):
    got_x, got_y = to_metres(x, y)
    assert got_x == pytest.approx(x_m, abs=1e-12)
    assert got_y == pytest.approx(y_m, abs=1e-12)


def test_to_metres_is_vectorized_and_keeps_the_range():
    rng = np.random.default_rng(0)
    x = rng.uniform(0, 120, 1000)
    y = rng.uniform(0, 80, 1000)
    x_m, y_m = to_metres(x, y)
    assert x_m.shape == y_m.shape == (1000,)
    assert x_m.min() >= 0 and x_m.max() <= 105
    assert y_m.min() >= 0 and y_m.max() <= 68
    np.testing.assert_allclose(x_m / x, 0.875)
    np.testing.assert_allclose((68 - y_m) / y, 0.85)


def test_clip_to_pitch():
    x, y = clip_to_pitch([-0.04, 60.0, 120.05], [80.03, 40.0, -0.01])
    np.testing.assert_array_equal(x, [0.0, 60.0, 120.0])
    np.testing.assert_array_equal(y, [80.0, 40.0, 0.0])


def _direction_of_statsbomb_pass(start, end):
    """theta of a pass given in StatsBomb units, through the full conversion."""
    s_x, s_y = to_metres(start[0], start[1])
    e_x, e_y = to_metres(end[0], end[1])
    return length_and_direction(s_x, s_y, e_x, e_y)


def test_theta_zero_points_at_the_opponent_goal():
    # The acting team attacks toward x = 120.
    r, ell, theta = _direction_of_statsbomb_pass((60.0, 40.0), (80.0, 40.0))
    assert theta == pytest.approx(0.0, abs=1e-12)
    assert r == pytest.approx(17.5)
    assert ell == pytest.approx(np.log(17.5))


def test_theta_plus_half_pi_points_to_the_left_of_the_attacking_team():
    # Facing x = 120, the left-hand side is the side of smaller StatsBomb y.
    r, _, theta = _direction_of_statsbomb_pass((60.0, 40.0), (60.0, 20.0))
    assert theta == pytest.approx(np.pi / 2)
    assert r == pytest.approx(17.0)
    _, _, theta_right = _direction_of_statsbomb_pass((60.0, 40.0), (60.0, 60.0))
    assert theta_right == pytest.approx(-np.pi / 2)


def test_theta_has_the_opposite_sign_of_the_statsbomb_angle():
    # StatsBomb measures the angle with y pointing down the screen, so a pass toward
    # larger y has a positive StatsBomb angle and a negative theta.
    start, end = (50.0, 30.0), (60.0, 40.0)
    statsbomb_angle = np.arctan2(end[1] - start[1], end[0] - start[0])
    _, _, theta = _direction_of_statsbomb_pass(start, end)
    assert statsbomb_angle > 0
    assert theta < 0


def test_backward_pass_has_theta_plus_pi():
    # atan2 gives -pi for (negative zero, negative). The interval is (-pi, pi].
    for d_y in (0.0, -0.0):
        _, _, theta = length_and_direction(50.0, 30.0, 40.0, 30.0 + d_y)
        assert theta == np.pi
    _, _, theta = length_and_direction(
        np.array([50.0, 50.0]),
        np.array([30.0, 30.0]),
        np.array([40.0, 40.0]),
        np.array([30.0, 30.0]),
    )
    assert np.all(theta == np.pi)


def test_theta_range_and_reconstruction_of_the_end_point():
    rng = np.random.default_rng(1)
    s_x, e_x = rng.uniform(0, 105, (2, 5000))
    s_y, e_y = rng.uniform(0, 68, (2, 5000))
    r, ell, theta = length_and_direction(s_x, s_y, e_x, e_y)
    assert np.all(theta > -np.pi) and np.all(theta <= np.pi)
    np.testing.assert_allclose(ell, np.log(r))
    # e = s + r u(theta) with u(theta) = (cos theta, sin theta)
    np.testing.assert_allclose(s_x + r * np.cos(theta), e_x, atol=1e-9)
    np.testing.assert_allclose(s_y + r * np.sin(theta), e_y, atol=1e-9)
