"""Pitch geometry: R_max, the feasible set, the zone grid and the angle nodes."""

from pathlib import Path

import numpy as np
import pytest
import yaml

from cylmix import pitch
from cylmix.data.coordinates import Pitch
from cylmix.pitch import (
    PITCH_LENGTH,
    PITCH_WIDTH,
    edge_panel_nodes,
    is_feasible,
    on_pitch,
    r_max,
    theta_nodes,
    zone_edges,
    zone_index,
)

EXPERIMENT = Path(__file__).resolve().parents[1] / "configs" / "experiment.yaml"


def _unit(theta):
    return np.stack([np.cos(theta), np.sin(theta)], axis=-1)


def _edge_distance(points):
    """Distance to the nearest of the four border lines, for points on the pitch."""
    x, y = points[..., 0], points[..., 1]
    return np.minimum.reduce([x, PITCH_LENGTH - x, y, PITCH_WIDTH - y])


def _random_starts(rng, n):
    return np.column_stack([rng.uniform(0, PITCH_LENGTH, n), rng.uniform(0, PITCH_WIDTH, n)])


# ----- constants ---------------------------------------------------------------------------


def test_constants_match_the_config():
    with EXPERIMENT.open() as f:
        config = yaml.safe_load(f)
    assert config["pitch"]["length_m"] == pitch.PITCH_LENGTH == Pitch().length_m
    assert config["pitch"]["width_m"] == pitch.PITCH_WIDTH == Pitch().width_m
    assert config["min_pass_length_m"] == pitch.MIN_PASS_LENGTH
    assert config["zone_grid"] == [pitch.ZONES_X, pitch.ZONES_Y]
    assert pitch.N_ZONES == pitch.ZONES_X * pitch.ZONES_Y == 192


# ----- on_pitch ----------------------------------------------------------------------------


def test_on_pitch_includes_the_border():
    inside = np.array([[0.0, 0.0], [105.0, 68.0], [0.0, 68.0], [105.0, 0.0], [52.5, 34.0]])
    outside = np.array([[-1e-12, 10.0], [105.0 + 1e-9, 10.0], [10.0, -1e-12], [10.0, 68.0 + 1e-9]])
    assert on_pitch(inside).all()
    assert not on_pitch(outside).any()
    assert not on_pitch(np.array([np.nan, 1.0]))
    assert on_pitch(np.zeros((4, 3, 2))).shape == (4, 3)


# ----- r_max -------------------------------------------------------------------------------


def test_r_max_ends_on_the_edge_and_shorter_rays_end_inside():
    rng = np.random.default_rng(0)
    s = _random_starts(rng, 5000)
    theta = rng.uniform(-np.pi, np.pi, 5000)
    r = r_max(s, theta)
    assert r.shape == (5000,) and np.all(r > 0.0) and np.all(np.isfinite(r))
    end = s + r[:, None] * _unit(theta)
    # The end point is on a border line, and not beyond another one.
    np.testing.assert_allclose(_edge_distance(end), 0.0, atol=1e-10)
    assert np.all(end >= -1e-10) and np.all(end <= np.array([105.0, 68.0]) + 1e-10)
    for fraction in (0.0, 0.3, 0.999999):
        assert on_pitch(s + (fraction * r)[:, None] * _unit(theta)).all()
    # A longer ray is off the pitch: R_max is the supremum.
    assert not on_pitch(s + (r + 1e-6)[:, None] * _unit(theta)).any()


def test_r_max_known_values():
    s = np.array([50.0, 30.0])
    np.testing.assert_allclose(r_max(s, 0.0), 55.0)
    np.testing.assert_allclose(r_max(s, np.pi), 50.0)
    np.testing.assert_allclose(r_max(s, np.pi / 2), 38.0)
    np.testing.assert_allclose(r_max(s, -np.pi / 2), 30.0)
    # Toward the corner (105, 68) both exits are at the same distance.
    corner = np.arctan2(38.0, 55.0)
    np.testing.assert_allclose(r_max(s, corner), np.hypot(55.0, 38.0))
    np.testing.assert_allclose(r_max(s, np.pi / 4), 38.0 * np.sqrt(2.0))
    np.testing.assert_allclose(r_max(s, -np.pi / 4), 30.0 * np.sqrt(2.0))


def test_r_max_axis_aligned_directions_are_finite():
    rng = np.random.default_rng(1)
    s = _random_starts(rng, 200)
    for theta, expected in (
        (0.0, 105.0 - s[:, 0]),
        (np.pi, s[:, 0]),
        (-np.pi, s[:, 0]),
        (np.pi / 2, 68.0 - s[:, 1]),
        (-np.pi / 2, s[:, 1]),
    ):
        np.testing.assert_allclose(r_max(s, theta), expected, rtol=1e-12)
    # A direction whose sine is exactly zero has no exit along y.
    assert np.sin(0.0) == 0.0
    np.testing.assert_array_equal(r_max(np.array([10.0, 68.0]), 0.0), 95.0)


def test_r_max_border_and_corner_starts():
    # Outward from a border: no admissible length.
    assert r_max(np.array([105.0, 20.0]), 0.3) == 0.0
    assert r_max(np.array([0.0, 20.0]), 2.5) == 0.0
    assert r_max(np.array([40.0, 68.0]), 1.0) == 0.0
    assert r_max(np.array([40.0, 0.0]), -1.0) == 0.0
    # Inward from a border.
    np.testing.assert_allclose(r_max(np.array([105.0, 20.0]), np.pi), 105.0)
    np.testing.assert_allclose(r_max(np.array([40.0, 0.0]), np.pi / 2), 68.0)
    # Along a border the ray stays on the pitch until the corner.
    np.testing.assert_allclose(r_max(np.array([40.0, 0.0]), 0.0), 65.0)
    # The double next to pi has a sine of 1.2e-16, and the one next to pi / 2 a cosine of
    # 6e-17. A pass along a touchline in these directions must keep its length.
    assert np.sin(np.pi) > 0.0 and np.cos(np.pi / 2) > 0.0
    np.testing.assert_allclose(r_max(np.array([40.0, 68.0]), np.pi), 40.0, rtol=1e-12)
    np.testing.assert_allclose(r_max(np.array([40.0, 0.0]), -np.pi), 40.0, rtol=1e-12)
    np.testing.assert_allclose(r_max(np.array([105.0, 20.0]), np.pi / 2), 48.0, rtol=1e-12)
    np.testing.assert_allclose(r_max(np.array([105.0, 20.0]), -np.pi / 2), 20.0, rtol=1e-12)
    np.testing.assert_allclose(r_max(np.array([0.0, 20.0]), np.pi / 2), 48.0, rtol=1e-12)
    # A direction that leaves the border by a visible angle still gives 0.
    assert r_max(np.array([40.0, 68.0]), np.pi - 1e-12) == 0.0
    # A corner: only the quarter plane toward the pitch has a positive length.
    corner = np.array([0.0, 0.0])
    np.testing.assert_allclose(r_max(corner, np.arctan2(68.0, 105.0)), np.hypot(105.0, 68.0))
    assert r_max(corner, 3.0) == 0.0 and r_max(corner, -0.5) == 0.0 and r_max(corner, -2.0) == 0.0
    far = np.array([105.0, 68.0])
    np.testing.assert_allclose(r_max(far, -3 * np.pi / 4), 68.0 * np.sqrt(2.0))
    assert r_max(far, 0.5) == 0.0


def test_r_max_off_pitch_start_is_zero_and_shapes_broadcast():
    assert r_max(np.array([-1.0, 30.0]), 0.0) == 0.0
    assert r_max(np.array([50.0, 70.0]), -1.0) == 0.0
    rng = np.random.default_rng(2)
    s = _random_starts(rng, 7)
    theta, _ = theta_nodes(720)
    grid = r_max(s[:, None, :], theta[None, :])
    assert grid.shape == (7, 720)
    np.testing.assert_array_equal(grid[3], r_max(s[3], theta))
    assert np.all(np.isfinite(grid)) and np.all(grid > 0.0)


# ----- feasible set ------------------------------------------------------------------------


def test_is_feasible_matches_r_max():
    rng = np.random.default_rng(3)
    s = _random_starts(rng, 4000)
    theta = rng.uniform(-np.pi, np.pi, 4000)
    r = np.exp(rng.normal(2.0, 1.5, 4000))
    limit = r_max(s, theta)
    # Leave out the lengths within rounding of a limit.
    clear = (np.abs(r - limit) > 1e-9) & (np.abs(r - 1.0) > 1e-9)
    expected = (r >= 1.0) & (r <= limit)
    np.testing.assert_array_equal(is_feasible(s, np.log(r), theta)[clear], expected[clear])
    assert 0.2 < expected.mean() < 0.9


def test_is_feasible_edge_cases():
    s = np.array([50.0, 30.0])
    assert is_feasible(s, 0.0, 0.0)  # r = 1 m exactly
    assert not is_feasible(s, -1e-9, 0.0)
    assert is_feasible(s, np.log(54.999999), 0.0)
    assert not is_feasible(s, np.log(55.0 + 1e-6), 0.0)
    # exp(log(55)) is 55 + 7e-15: the rebuilt end point of a pass that ends on the border
    # can be off the pitch by rounding. The exact test says so, the tolerance admits it.
    assert np.exp(np.log(55.0)) > 55.0
    assert not is_feasible(s, np.log(55.0), 0.0)
    assert is_feasible(s, np.log(55.0), 0.0, tolerance=1e-9)
    assert not is_feasible(np.array([-0.1, 30.0]), 1.0, 0.0)  # start off the pitch
    assert not is_feasible(np.array([105.0, 30.0]), 1.0, 0.0)  # border start, outward
    assert is_feasible(np.array([105.0, 30.0]), 1.0, np.pi)
    # The tolerance admits an end point that is off by rounding.
    assert is_feasible(s, np.log(55.0 + 1e-10), 0.0, tolerance=1e-9)
    assert not is_feasible(s, np.log(55.0 + 1e-6), 0.0, tolerance=1e-9)
    assert is_feasible(s, -1e-10, 0.0, tolerance=1e-9)


# ----- zones -------------------------------------------------------------------------------


def test_zone_edges():
    x_edges, y_edges = zone_edges()
    assert x_edges.shape == (17,) and y_edges.shape == (13,)
    assert x_edges[0] == 0.0 and x_edges[-1] == 105.0
    assert y_edges[0] == 0.0 and y_edges[-1] == 68.0
    np.testing.assert_allclose(np.diff(x_edges), 6.5625, rtol=1e-14)
    np.testing.assert_allclose(np.diff(y_edges), 68.0 / 12.0, rtol=1e-14)


def test_zone_index_formula_and_cell_centres():
    x_edges, y_edges = zone_edges()
    cx = 0.5 * (x_edges[:-1] + x_edges[1:])
    cy = 0.5 * (y_edges[:-1] + y_edges[1:])
    centres = np.stack(np.meshgrid(cx, cy, indexing="ij"), axis=-1)
    index = zone_index(centres)
    assert index.shape == (16, 12)
    # 16 cells along x, index 12 i_x + i_y: the cells are numbered column by column.
    np.testing.assert_array_equal(index.ravel(), np.arange(192))
    rng = np.random.default_rng(4)
    points = _random_starts(rng, 3000)
    i_x = np.minimum(np.floor(16 * points[:, 0] / 105.0), 15)
    i_y = np.minimum(np.floor(12 * points[:, 1] / 68.0), 11)
    np.testing.assert_array_equal(zone_index(points), (12 * i_x + i_y).astype(int))
    # The same cells as a search in the edges.
    np.testing.assert_array_equal(
        zone_index(points),
        12 * (np.searchsorted(x_edges, points[:, 0], side="right") - 1)
        + np.searchsorted(y_edges, points[:, 1], side="right")
        - 1,
    )


def test_zone_index_of_border_points():
    assert zone_index(np.array([0.0, 0.0])) == 0
    assert zone_index(np.array([0.0, 68.0])) == 11
    assert zone_index(np.array([105.0, 0.0])) == 180
    assert zone_index(np.array([105.0, 68.0])) == 191
    # The far border belongs to the last cell, along each axis.
    y = np.linspace(0.0, 68.0, 50)
    far_x = zone_index(np.column_stack([np.full(50, 105.0), y]))
    assert np.all(far_x // 12 == 15)
    x = np.linspace(0.0, 105.0, 50)
    far_y = zone_index(np.column_stack([x, np.full(50, 68.0)]))
    assert np.all(far_y % 12 == 11)
    # An inner edge along x belongs to the cell on its upper side.
    x_edges, _ = zone_edges()
    on_edges = zone_index(np.column_stack([x_edges[:-1], np.full(16, 1.0)]))
    np.testing.assert_array_equal(on_edges, 12 * np.arange(16))
    # Off the pitch there is no zone.
    off = np.array([[-0.1, 5.0], [105.1, 5.0], [5.0, -0.1], [5.0, 68.1], [np.nan, 5.0]])
    np.testing.assert_array_equal(zone_index(off), -1)


# ----- angle nodes -------------------------------------------------------------------------


def test_theta_nodes():
    nodes, weight = theta_nodes(720)
    assert nodes.shape == (720,)
    assert weight == pytest.approx(2.0 * np.pi / 720.0, rel=1e-15)
    np.testing.assert_allclose(nodes[0], -np.pi + np.pi / 720.0, rtol=1e-14)
    expected = -np.pi + (np.arange(720) + 0.5) * 2 * np.pi / 720
    np.testing.assert_allclose(nodes, expected, rtol=0, atol=1e-14)
    np.testing.assert_allclose(np.diff(nodes), weight, rtol=1e-12)
    assert nodes[0] > -np.pi and nodes[-1] < np.pi
    # No node points along a pitch edge.
    assert np.abs(np.sin(nodes)).min() > 1e-3 and np.abs(np.cos(nodes)).min() > 1e-3
    # The rule integrates a trigonometric polynomial exactly.
    np.testing.assert_allclose(weight * np.sum(1.0 + np.cos(3 * nodes) ** 2), 3.0 * np.pi)
    with pytest.raises(ValueError, match="at least 1"):
        theta_nodes(0)


# ----- edge-panel nodes --------------------------------------------------------------------

# Corner that ends each panel, in the order of the columns: edge x = 105 side +, side -,
# edge y = 68 side +, side -, edge x = 0, edge y = 0.
PANEL_CORNERS = np.array(
    [[105, 68], [105, 0], [0, 68], [105, 68], [0, 0], [0, 68], [105, 0], [0, 0]], dtype=float
)
PANEL_NORMALS = np.repeat([0.0, np.pi / 2, np.pi, -np.pi / 2], 2)
PANEL_SIDES = np.tile([1.0, -1.0], 4)


def _angle_between(first, second):
    """Smallest absolute angle between two directions."""
    return np.abs(np.angle(np.exp(1j * (first - second))))


def test_panel_nodes_shapes_and_constants():
    assert pitch.PANEL_NODES == 180 and pitch.N_PANELS == 8
    s = _random_starts(np.random.default_rng(5), 9)
    theta, radius, weights = edge_panel_nodes(s)
    assert theta.shape == radius.shape == weights.shape == (9, 1440)
    theta, radius, weights = edge_panel_nodes(s, 7)
    assert theta.shape == radius.shape == weights.shape == (9, 56)
    assert np.all(weights > 0.0) and np.all(radius > 0.0)
    assert theta.min() >= -np.pi and theta.max() <= 1.5 * np.pi
    with pytest.raises(ValueError, match="expected s"):
        edge_panel_nodes(np.zeros(2))
    with pytest.raises(ValueError, match="at least 1"):
        edge_panel_nodes(s, 0)


def test_panels_tile_the_circle():
    # At least 1 m from every border all directions have R_max >= 1: the weights of a
    # constant integrand sum to the full circle.
    rng = np.random.default_rng(6)
    s = np.column_stack([rng.uniform(1.0, 104.0, 300), rng.uniform(1.0, 67.0, 300)])
    s = np.vstack([s, [[1.0, 1.0], [104.0, 67.0], [1.0, 34.0], [52.5, 34.0]]])
    theta, radius, weights = edge_panel_nodes(s)
    np.testing.assert_allclose(weights.sum(axis=1), 2.0 * np.pi, rtol=1e-13)
    assert np.all(radius >= 1.0 - 1e-12)
    # The panel ends meet at the directions of the corners: each panel lies between the
    # normal of its edge and the corner on its side, and fills that range.
    panels = theta.reshape(len(s), 8, 180)
    span = panels - PANEL_NORMALS[:, None]
    assert np.all(span * PANEL_SIDES[:, None] > 0.0)
    corner = np.arctan2(PANEL_CORNERS[:, 1] - s[:, None, 1], PANEL_CORNERS[:, 0] - s[:, None, 0])
    width = _angle_between(corner, PANEL_NORMALS)
    assert np.all(np.abs(span) < width[:, :, None])
    last = np.abs(span).max(axis=2)
    assert np.all(width - last < 2e-4 * np.maximum(width, 1.0))
    np.testing.assert_allclose(width.sum(axis=1), 2.0 * np.pi, rtol=1e-13)
    # The rule integrates a smooth function of the direction over the circle.
    np.testing.assert_allclose(
        (weights * (1.0 + np.cos(3.0 * theta - 0.4) ** 2)).sum(axis=1), 3.0 * np.pi, rtol=1e-12
    )


def test_panel_radius_is_r_max():
    rng = np.random.default_rng(7)
    s = np.vstack(
        [
            _random_starts(rng, 200),
            [[0.3, 20.0], [104.999, 3.0], [50.0, 0.5], [0.2, 67.9], [0.0, 30.0], [105.0, 68.0]],
        ]
    )
    theta, radius, weights = edge_panel_nodes(s)
    used = weights > 0.0
    general = r_max(s[:, None, :], theta)
    np.testing.assert_allclose(radius[used], general[used], rtol=1e-9)
    # Only rays that can hold a pass of 1 m have a weight, and every node is on the pitch.
    assert np.all(radius[used] >= 1.0 - 1e-12)
    end = s[:, None, :] + radius[:, :, None] * _unit(theta)
    np.testing.assert_allclose(_edge_distance(end)[used], 0.0, atol=1e-9)
    np.testing.assert_array_equal(radius[~used], 0.0)


def test_panel_weights_near_and_on_a_border():
    def measure(points):
        return edge_panel_nodes(np.array(points, dtype=float))[2].sum(axis=1)

    # On a border (not in a corner) the half circle toward the pitch is left, in a
    # corner a quarter circle. The panels of the edges with d = 0 or a = 0 are empty.
    np.testing.assert_allclose(measure([[0.0, 30.0], [50.0, 68.0], [105.0, 5.0]]), np.pi)
    np.testing.assert_allclose(measure([[0.0, 0.0], [105.0, 68.0], [0.0, 68.0]]), np.pi / 2)
    # At the distance d < 1 from one edge the directions with R_max < 1 are left out:
    # an arc of 2 acos(d) around the outward normal.
    for d in (1e-6, 0.01, 0.5, 0.999):
        expected = 2.0 * np.pi - 2.0 * np.arccos(d)
        np.testing.assert_allclose(measure([[d, 30.0], [40.0, 68.0 - d]]), expected, rtol=1e-12)
    # Just below 1 m the arc is 2 sqrt(2 (1 - d)): acos(d) itself loses its digits there.
    gap = 2.0**-40
    np.testing.assert_allclose(
        2.0 * np.pi - measure([[1.0 - gap, 30.0]]), 2.0 * np.sqrt(2.0 * gap), rtol=1e-6
    )
    np.testing.assert_allclose(measure([[1.0, 30.0], [1.001, 30.0], [20.0, 30.0]]), 2.0 * np.pi)
    # Near a corner, closer than 1 m to both edges: only the directions that reach a
    # border at 1 m or more are left.
    theta, radius, weights = edge_panel_nodes(np.array([[0.3, 0.4]]))
    used = weights > 0.0
    assert np.all(radius[used] >= 1.0 - 1e-12)
    directions = np.linspace(-np.pi, np.pi, 2_000_001)
    arc = (r_max(np.array([0.3, 0.4]), directions) >= 1.0).mean() * 2.0 * np.pi
    assert weights.sum() == pytest.approx(arc, abs=1e-5)


def test_panel_nodes_of_extreme_starts_are_finite():
    s = np.array(
        [
            [1e-300, 30.0],
            [5e-324, 30.0],
            [105.0 - 1e-13, 68.0 - 1e-13],
            [1e-9, 1e-9],
            [-0.1, 30.0],
            [50.0, 68.5],
            [np.nan, 3.0],
        ]
    )
    theta, radius, weights = edge_panel_nodes(s)
    for values in (theta, radius, weights):
        assert np.all(np.isfinite(values))
    assert np.all(weights >= 0.0)
    # A start off the pitch has no feasible direction.
    np.testing.assert_array_equal(weights[4:], 0.0)
    np.testing.assert_array_equal(radius[4:], 0.0)
    # A start at 1e-300 m from a border is like a start on it.
    np.testing.assert_allclose(weights[:2].sum(axis=1), np.pi, rtol=1e-12)
    assert radius.max() <= np.hypot(105.0, 68.0) * (1.0 + 1e-9)
