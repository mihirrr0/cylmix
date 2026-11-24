"""The second scorer against ``cylmix.scoring.score_passes`` (gate G3.10).

``second_scorer`` is written from the specification and shares no code with the package.
Each score must agree within 1e-8 on a small random model of each family.
"""

import ast
import functools
import math
from pathlib import Path

import numpy as np
import pytest

from cylmix.scoring import score_passes
from independent import second_scorer
from model_helpers import random_cyl, random_gmm4, random_hier, random_ind

TOLERANCE = 1e-8
P_FEASIBLE = 0.7
N_SAMPLED = 34

BUILDERS = {
    "IND": lambda rng: random_ind(rng, 3),
    "CYL": lambda rng: random_cyl(rng, 3),
    "HIER": lambda rng: random_hier(rng, 2),
    "GMM4": lambda rng: random_gmm4(rng, 3),
}

# Feasible passes that start on a border, in a corner or very close to a border:
# (s_x, s_y, ell), theta.
EDGE_Z = np.array(
    [
        [0.0, 30.0, 2.0],  # on the border x = 0
        [105.0, 68.0, 1.5],  # corner
        [50.0, 0.0, 2.5],  # on the border y = 0
        [0.0, 0.0, 3.0],  # corner
        [1e-6, 20.0, 2.0],  # 1e-6 m from x = 0
        [104.7, 0.2, 1.0],  # closer than 1 m to two borders
        [60.0, 67.999, 2.2],  # 1 mm from y = 68
        [103.8, 40.0, 0.1],  # a little more than 1 m from x = 105, pass along the reach
    ]
)
EDGE_THETA = np.array([0.3, -2.5, 1.2, 0.6, -0.4, 2.4, -1.9, 0.05])


def _on_pitch(point: np.ndarray) -> np.ndarray:
    return (
        (point[:, 0] >= 0.0) & (point[:, 0] <= 105.0) & (point[:, 1] >= 0.0) & (point[:, 1] <= 68.0)
    )


def _feasible(z: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Start on the pitch, end on the pitch, pass length at least 1 m."""
    r = np.exp(z[:, 2])
    end = z[:, :2] + r[:, None] * np.column_stack([np.cos(theta), np.sin(theta)])
    return _on_pitch(z[:, :2]) & _on_pitch(end) & (r >= 1.0)


@functools.cache
def _case(family: str) -> tuple:
    """A random model of the family, about 40 feasible passes and both sets of scores."""
    rng = np.random.default_rng([310, sorted(BUILDERS).index(family)])
    model = BUILDERS[family](rng)
    z, theta, _ = model.sample(4000, rng)
    keep = np.flatnonzero(_feasible(z, theta))[:N_SAMPLED]
    assert keep.size == N_SAMPLED
    z = np.vstack([z[keep], EDGE_Z])
    theta = np.concatenate([theta[keep], EDGE_THETA])
    assert _feasible(z, theta).all()
    second = second_scorer.score(second_scorer.parse_model(model.to_json()), z, theta, P_FEASIBLE)
    library = score_passes(model, z, theta, p_feasible=P_FEASIBLE)
    return second, library


@pytest.mark.parametrize("family", sorted(BUILDERS))
def test_second_scorer_agrees_with_library(family):
    second, library = _case(family)
    second = dict(second)
    # The library stores log G and log H, the second scorer G and H.
    for name in ("G", "H"):
        if name in second:
            second[f"log_{name}"] = np.log(second[name])
    expected = second_scorer.GMM4_COLUMNS if family == "GMM4" else second_scorer.CYLINDER_COLUMNS
    assert set(expected) <= set(second)
    compared = 0
    for name, values in library.items():
        if name == "feasible":
            # All passes of the case are feasible by the end-point test of this file.
            assert np.asarray(values).all(), f"{family}: library calls a feasible pass infeasible"
            continue
        assert name in second, f"{family}: column {name} is missing in the second scorer"
        assert np.isfinite(values).all(), f"{family} {name}: library value is not finite"
        np.testing.assert_allclose(
            second[name], values, rtol=0.0, atol=TOLERANCE, err_msg=f"{family} {name}"
        )
        compared += 1
    assert compared >= (7 if family == "GMM4" else 12)


@pytest.mark.parametrize("family", ["CYL", "HIER", "IND"])
def test_second_scorer_identities(family):
    """J = A + D + L and J_B = A_B + D_B + L_B, with J and L from separate formulas."""
    second, _ = _case(family)
    np.testing.assert_allclose(
        second["J"], second["A"] + second["D"] + second["L"], rtol=0.0, atol=1e-9
    )
    np.testing.assert_allclose(
        second["J_B"], second["A_B"] + second["D_B"] + second["L_B"], rtol=0.0, atol=1e-9
    )
    np.testing.assert_allclose(
        second["F_B"], second["F"] - np.log(second["G"]), rtol=0.0, atol=1e-9
    )
    assert ((second["G"] > 0.0) & (second["G"] <= 1.0)).all()
    assert ((second["H"] > 0.0) & (second["H"] <= 1.0)).all()


def test_angle_nodes_and_edge_distance():
    nodes = second_scorer.angle_nodes(720)
    assert nodes[0] == pytest.approx(-math.pi + math.pi / 720)
    assert nodes[-1] == pytest.approx(math.pi - math.pi / 720)
    assert second_scorer.distance_to_edge(100.0, 30.0, 0.0) == pytest.approx(5.0)
    assert second_scorer.distance_to_edge(100.0, 30.0, math.pi / 2) == pytest.approx(38.0)
    assert second_scorer.distance_to_edge(3.0, 4.0, math.atan2(-4.0, -3.0)) == pytest.approx(5.0)
    assert second_scorer.distance_to_edge(0.0, 30.0, math.pi) == 0.0


def _reach_at_nodes(sx: float, sy: float, theta: np.ndarray) -> np.ndarray:
    return np.array([second_scorer.distance_to_edge(sx, sy, angle) for angle in theta])


def test_edge_panel_nodes_inside_the_pitch():
    """8 panels of 180 nodes cover the circle, and each node carries the reach of its ray."""
    theta, reach, weight = second_scorer.edge_panel_nodes(30.0, 20.0)
    assert theta.size == 8 * 180
    assert weight.sum() == pytest.approx(2.0 * math.pi, abs=1e-13)
    np.testing.assert_allclose(reach, _reach_at_nodes(30.0, 20.0, theta), rtol=1e-12)
    # int cos^2(theta) dtheta = pi, with a kink of the reach in each of the 4 corner directions
    assert np.sum(weight * np.cos(theta) ** 2) == pytest.approx(math.pi, abs=1e-13)


def test_edge_panel_nodes_near_and_on_the_border():
    # 0.5 m from x = 105: the directions with a reach below 1 m are cut out, which is the
    # cone of half-angle acos(0.5) around the outward normal.
    theta, reach, weight = second_scorer.edge_panel_nodes(104.5, 30.0)
    assert theta.size == 8 * 180
    assert reach.min() >= 1.0
    assert weight.sum() == pytest.approx(2.0 * math.pi - 2.0 * math.acos(0.5), abs=1e-13)
    np.testing.assert_allclose(reach, _reach_at_nodes(104.5, 30.0, theta), rtol=1e-9)
    # On a border the outward half of the circle is cut out and 4 panels are left.
    theta, reach, weight = second_scorer.edge_panel_nodes(105.0, 30.0)
    assert theta.size == 4 * 180
    assert weight.sum() == pytest.approx(math.pi, abs=1e-13)
    # In a corner a quarter of the circle is left, in 2 panels.
    theta, reach, weight = second_scorer.edge_panel_nodes(0.0, 0.0)
    assert theta.size == 2 * 180
    assert weight.sum() == pytest.approx(0.5 * math.pi, abs=1e-13)
    assert (np.cos(theta) > 0.0).all() and (np.sin(theta) > 0.0).all()
    # A start off the pitch has no feasible end.
    assert second_scorer.edge_panel_nodes(-0.1, 30.0)[0].size == 0


def test_second_scorer_does_not_import_the_package():
    tree = ast.parse(Path(second_scorer.__file__).read_text())
    roots = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            roots.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom):
            roots.add((node.module or "").split(".")[0])
    assert roots <= {"json", "math", "numpy", "scipy"}
