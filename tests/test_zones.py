"""Zone probabilities of SPEC section 7.1 against independent Cartesian references."""

from functools import lru_cache
from itertools import pairwise
from pathlib import Path

import numpy as np
import pytest
from scipy.special import ndtr

from cylmix.decision import zones as zones_module
from cylmix.decision.zones import (
    ZoneControls,
    ray_segments,
    total_variation,
    zone_convergence,
    zone_probabilities,
)
from cylmix.models import CYL, GMM4, HIER, IND
from cylmix.pitch import (
    N_ZONES,
    edge_panel_nodes,
    r_max,
    theta_nodes,
    zone_edges,
    zone_index,
)
from cylmix.scoring import log_G, log_prob_s, ray_mass
from model_helpers import random_cyl, random_gmm4, random_hier, random_ind

NUMERICS = Path(__file__).resolve().parents[1] / "configs" / "numerics.yaml"
FAMILIES = ("IND", "CYL", "HIER", "GMM4")
X_EDGES, Y_EDGES = zone_edges()


def _model(family, seed=0):
    """Small random model with its components on the pitch."""
    rng = np.random.default_rng([seed, FAMILIES.index(family)])
    if family == "IND":
        return random_ind(rng, 5, spread=1.5)
    if family == "CYL":
        return random_cyl(rng, 4, spread=1.5)
    if family == "HIER":
        return random_hier(rng, 4, 3, spread=1.5)
    return random_gmm4(rng, 4, spread=12.0)


def _with_weights(model, weights):
    """The same components with other mixture weights."""
    if isinstance(model, GMM4):
        return GMM4(weights, model.means, model.cov)
    if isinstance(model, HIER):
        return HIER(weights, model.mean, model.cov, model.child_weights, model.mu, model.kappa)
    if isinstance(model, IND):
        return IND(weights, model.mean, model.cov, model.mu, model.kappa)
    return CYL(weights, model.alpha, model.B, model.cov, model.mu, model.kappa)


def _starts(rng, n):
    return np.column_stack([rng.uniform(0.0, 105.0, n), rng.uniform(0.0, 68.0, n)])


def _raw(result):
    """Zone masses before the division by their sum."""
    return result.probabilities * result.feasible[:, None]


def _zone_box(zone):
    i_x, i_y = divmod(zone, 12)
    return X_EDGES[i_x], X_EDGES[i_x + 1], Y_EDGES[i_y], Y_EDGES[i_y + 1]


# ----- reference: Cartesian quadrature of p(e | s) ------------------------------------------


def _log_start(model, s):
    """log p(s) from the model's own densities, not from the scoring module."""
    if isinstance(model, GMM4):
        return float(model.log_prob_s(s[None, :])[0])
    theta = -np.pi + 2.0 * np.pi * np.arange(4096) / 4096
    log_p = model.log_prob_s_theta(np.broadcast_to(s, (4096, 2)), theta)
    top = log_p.max()
    return float(top + np.log(2.0 * np.pi * np.exp(log_p - top).mean()))


def _end_density(model, s):
    """e -> p(e | s) = p(ell, theta | s) / r^2 for end points e (m, 2)."""
    log_start = _log_start(model, s)

    def density(e):
        d = e - s
        r = np.hypot(d[:, 0], d[:, 1])
        z = np.column_stack([np.broadcast_to(s, e.shape), np.log(r)])
        log_joint = model.log_prob(z, np.arctan2(d[:, 1], d[:, 0]))
        return np.exp(log_joint - log_start - 2.0 * np.log(r))

    return density


@lru_cache
def _legendre(order):
    return np.polynomial.legendre.leggauss(order)


def _gauss(a, b, order=64):
    """Gauss-Legendre nodes and weights on [a, b]; a and b may be arrays."""
    x, w = _legendre(order)
    a, b = np.asarray(a, dtype=float), np.asarray(b, dtype=float)
    half = 0.5 * (b - a)
    return a[..., None] + half[..., None] * (x + 1.0), half[..., None] * w


def _cartesian_mass(density, s, x0, x1, y0, y1):
    """Integral of ``density`` over the rectangle without the open disc |e - s| < 1.

    Columns x that do not meet the disc: a tensor Gauss-Legendre rule. Columns that meet
    it: x = s_x - cos t, so the half chord sin t is smooth in t, and for each t the two
    y pieces below and above the disc. The t range is cut where a chord end meets y0 or
    y1, so the integrand is smooth on every panel.
    """
    total = 0.0
    cuts = sorted({x0, x1, *[c for c in (s[0] - 1.0, s[0] + 1.0) if x0 < c < x1]})
    for a, b in pairwise(cuts):
        if abs(0.5 * (a + b) - s[0]) >= 1.0:
            x, w_x = _gauss(a, b)
            y, w_y = _gauss(y0, y1)
            grid_x, grid_y = np.meshgrid(x, y, indexing="ij")
            values = density(np.column_stack([grid_x.ravel(), grid_y.ravel()]))
            total += w_x @ values.reshape(grid_x.shape) @ w_y
            continue
        t0 = np.arccos(np.clip(s[0] - a, -1.0, 1.0))
        t1 = np.arccos(np.clip(s[0] - b, -1.0, 1.0))
        breaks = [t0, t1]
        for edge in (y0, y1):
            d = abs(edge - s[1])
            if d < 1.0:
                breaks += [t for t in (np.arcsin(d), np.pi - np.arcsin(d)) if t0 < t < t1]
        for t_a, t_b in pairwise(sorted(breaks)):
            t, w_t = _gauss(t_a, t_b)
            x, half_chord = s[0] - np.cos(t), np.sin(t)
            below = (np.full_like(t, y0), np.minimum(y1, s[1] - half_chord))
            above = (np.maximum(y0, s[1] + half_chord), np.full_like(t, y1))
            for lo, hi in (below, above):
                y, w_y = _gauss(lo, np.maximum(hi, lo))
                grid_x = np.broadcast_to(x[:, None], y.shape)
                values = density(np.column_stack([grid_x.ravel(), y.ravel()]))
                total += (w_t * half_chord) @ (values.reshape(y.shape) * w_y).sum(axis=1)
    return float(total)


def _zones_to_check(raw, s):
    """The zone of the start, its neighbours and the three zones with the most mass."""
    i_x, i_y = divmod(int(zone_index(s)), 12)
    near = {
        12 * a + b
        for a in (i_x - 1, i_x, i_x + 1)
        for b in (i_y - 1, i_y, i_y + 1)
        if 0 <= a < 16 and 0 <= b < 12
    }
    return sorted(near | set(np.argsort(raw)[-3:].tolist()))


# Start points: inside a zone, 30 to 40 cm from a zone corner (the 1 m disc lies in four
# zones), on a zone corner, on a border, in two pitch corners.
CARTESIAN_STARTS = np.array(
    [
        [40.3, 25.9],
        [X_EDGES[5] + 0.3, Y_EDGES[4] - 0.4],
        [X_EDGES[7], Y_EDGES[6]],
        [0.0, 30.0],
        [105.0, 68.0],
        [0.0, 0.0],
    ]
)


@pytest.mark.parametrize("family", FAMILIES)
def test_zone_mass_equals_the_cartesian_integral_of_the_end_point_density(family):
    model = _model(family)
    raw = _raw(zone_probabilities(model, CARTESIAN_STARTS, n_panel=1440))
    checked = 0
    for s, row in zip(CARTESIAN_STARTS, raw, strict=True):
        density = _end_density(model, s)
        for zone in _zones_to_check(row, s):
            expected = _cartesian_mass(density, s, *_zone_box(zone))
            # The error is that of the direction rule: about 1e-7 with 1,440 nodes per
            # panel, and up to 5e-6 for GMM4 from a pitch corner.
            assert row[zone] == pytest.approx(expected, abs=2e-5), (s, zone)
            checked += 1
    assert checked >= 30
    assert raw.max() > 0.05


# Distances in metres from a border: on it, next to it, and on both sides of the 1 m
# limit below which some rays to the border are shorter than a pass.
BORDER_DISTANCES = (0.0, 1e-6, 0.01, 0.1, 0.5, 0.999, 1.001)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("place", ["border", "corner"])
def test_start_near_a_border_or_in_a_corner_equals_the_cartesian_integral(family, place):
    model = _model(family)
    if place == "border":
        starts = np.array([[105.0 - d, 22.0] for d in BORDER_DISTANCES])
    else:
        starts = np.array([[d, 68.0 - d] for d in BORDER_DISTANCES])
    default = zone_probabilities(model, starts)
    fine = zone_probabilities(model, starts, n_panel=1440)
    for i, s in enumerate(starts):
        density = _end_density(model, s)
        zones = _zones_to_check(_raw(fine)[i], s)
        expected = np.array([_cartesian_mass(density, s, *_zone_box(zone)) for zone in zones])
        # Largest errors seen: 4e-5 with the 180 nodes per panel of the config and 6e-7
        # with 1,440, at every distance alike.
        assert np.max(np.abs(_raw(default)[i][zones] - expected)) < 1e-4, s
        assert np.max(np.abs(_raw(fine)[i][zones] - expected)) < 5e-6, s
    # The sum of the default rule against G on the much finer rule.
    reference = log_G(model, starts, n_panel=1440)
    assert np.max(np.abs(np.log(default.feasible) - reference)) < 1e-4
    np.testing.assert_allclose(default.probabilities.sum(axis=1), 1.0, rtol=0, atol=1e-13)
    assert np.max(total_variation(default.probabilities, fine.probabilities)) < 1e-3


def _gmm4_conditional(model, s):
    """Weights, means and covariances of e | s from the textbook conditioning formulas."""
    log_w, means, covs = [], [], []
    for j in range(model.K):
        mean, cov = model.means[j], model.cov[j]
        inv_ss = np.linalg.inv(cov[:2, :2])
        d = s - mean[:2]
        log_w.append(
            np.log(model.weights[j])
            - 0.5 * d @ inv_ss @ d
            - 0.5 * np.log(np.linalg.det(cov[:2, :2]))
        )
        means.append(mean[2:] + cov[2:, :2] @ inv_ss @ d)
        covs.append(cov[2:, 2:] - cov[2:, :2] @ inv_ss @ cov[:2, 2:])
    log_w = np.array(log_w)
    w = np.exp(log_w - log_w.max())
    return w / w.sum(), np.array(means), np.array(covs)


def _rectangle_probability(mean, cov, x0, x1, y0, y1):
    """P(x0 < X < x1, y0 < Y < y1) of a bivariate Gaussian: one integral over x of the
    density of X times the probability of the y interval given X = x."""
    x, w_x = _gauss(x0, x1)
    sd_x = np.sqrt(cov[0, 0])
    slope = cov[0, 1] / cov[0, 0]
    sd_y = np.sqrt(cov[1, 1] - slope * cov[0, 1])
    mean_y = mean[1] + slope * (x - mean[0])
    pdf_x = np.exp(-0.5 * ((x - mean[0]) / sd_x) ** 2) / (sd_x * np.sqrt(2.0 * np.pi))
    inner = ndtr((y1 - mean_y) / sd_y) - ndtr((y0 - mean_y) / sd_y)
    return float(w_x @ (pdf_x * inner))


def _disc_probability(w, means, covs, s, theta_lo, theta_hi):
    """Mass of the mixture on the sector |e - s| < 1, theta_lo < theta < theta_hi."""
    r, w_r = _gauss(0.0, 1.0)
    theta, w_theta = _gauss(theta_lo, theta_hi)
    grid_r, grid_theta = np.meshgrid(r, theta, indexing="ij")
    e = s + np.stack([grid_r * np.cos(grid_theta), grid_r * np.sin(grid_theta)], axis=-1)
    total = 0.0
    for weight, mean, cov in zip(w, means, covs, strict=True):
        d = e - mean
        quad = np.einsum("...i,ij,...j->...", d, np.linalg.inv(cov), d)
        pdf = np.exp(-0.5 * quad) / (2.0 * np.pi * np.sqrt(np.linalg.det(cov)))
        total += weight * (w_r * r) @ pdf @ w_theta
    return float(total)


@pytest.mark.parametrize(
    ("s", "sector"),
    [
        ((42.5, 31.0), (-np.pi, np.pi)),
        ((0.0, 31.0), (-0.5 * np.pi, 0.5 * np.pi)),
        ((105.0, 68.0), (-np.pi, -0.5 * np.pi)),
    ],
)
def test_gmm4_zone_masses_are_rectangle_probabilities_minus_the_disc(s, sector):
    # The starts are more than 1 m from every inner zone line, so the part of the 1 m
    # disc that is on the pitch lies in the zone of the start.
    model = _model("GMM4")
    s = np.array(s)
    w, means, covs = _gmm4_conditional(model, s)
    expected = np.zeros(N_ZONES)
    for zone in range(N_ZONES):
        box = _zone_box(zone)
        expected[zone] = sum(
            w[j] * _rectangle_probability(means[j], covs[j], *box) for j in range(model.K)
        )
    expected[int(zone_index(s))] -= _disc_probability(w, means, covs, s, *sector)
    result = zone_probabilities(model, s[None, :], n_panel=1440)
    np.testing.assert_allclose(_raw(result)[0], expected, rtol=0, atol=2e-5)
    assert result.feasible[0] == pytest.approx(expected.sum(), abs=5e-5)
    np.testing.assert_allclose(
        result.probabilities[0], expected / expected.sum(), rtol=0, atol=3e-5
    )


# ----- reference: the recipe with the public ray mass, one ray at a time --------------------


def _plain_loop_raw(model, s, n_panel, weights=None):
    """P_raw(zone | s) for one start: a loop over the rays with the public ``ray_mass``."""
    nodes, lengths, node_weights = edge_panel_nodes(s[None, :], n_panel)
    raw = np.zeros(N_ZONES)
    for theta, far, node_weight in zip(nodes[0], lengths[0], node_weights[0], strict=True):
        if node_weight == 0.0 or far <= 1.0:
            continue
        u = np.array([np.cos(theta), np.sin(theta)])
        lines = [(edge - s[0]) / u[0] for edge in X_EDGES[1:-1]]
        lines += [(edge - s[1]) / u[1] for edge in Y_EDGES[1:-1]]
        radii = np.array([1.0, *sorted(r for r in lines if 1.0 < r < far), far])
        mass = ray_mass(model, s[None, :], np.array([theta]), radii[None, None, :], weights)
        for m in range(radii.size - 1):
            middle = np.clip(s + 0.5 * (radii[m] + radii[m + 1]) * u, 0.0, [105.0, 68.0])
            raw[int(zone_index(middle))] += node_weight * (mass[0, 0, m + 1] - mass[0, 0, m])
    return raw / np.exp(log_prob_s(model, s[None, :], weights)[0])


@pytest.mark.parametrize("family", FAMILIES)
def test_equals_a_plain_loop_over_the_rays_with_the_public_ray_mass(family):
    model = _model(family)
    rng = np.random.default_rng(3)
    starts = np.vstack(
        [_starts(rng, 2), [[0.0, 0.0], [105.0, 20.0], [X_EDGES[3], 11.0], [30.0, 0.4]]]
    )
    result = zone_probabilities(model, starts, n_panel=24)
    for s, row, feasible in zip(starts, _raw(result), result.feasible, strict=True):
        expected = _plain_loop_raw(model, s, 24)
        np.testing.assert_allclose(row, expected, rtol=1e-10, atol=1e-15)
        assert feasible == pytest.approx(expected.sum(), rel=1e-11)


# ----- geometry ------------------------------------------------------------------------------


def test_ray_pieces_run_from_one_metre_to_the_border_and_lie_in_their_zone():
    rng = np.random.default_rng(4)
    s = np.vstack(
        [
            _starts(rng, 40),
            [[0.0, 0.0], [105.0, 68.0], [0.0, 68.0], [105.0, 0.0]],
            [[0.0, 20.0], [50.0, 68.0], [105.0, 34.0], [X_EDGES[4], Y_EDGES[9]]],
            [[X_EDGES[11], 40.0], [0.3, 0.2], [104.9, 67.5]],
        ]
    )
    nodes, _ = theta_nodes(720)
    radii, zones = ray_segments(s, nodes)
    far = r_max(s[:, None, :], nodes[None, :])
    assert radii.shape[:2] == (s.shape[0], 720)
    assert zones.shape == (s.shape[0], 720, radii.shape[2] - 1)
    assert 2 <= radii.shape[2] <= 28
    assert (np.diff(radii, axis=2) >= 0.0).all()
    np.testing.assert_array_equal(radii[:, :, 0], 1.0)
    np.testing.assert_array_equal(radii[:, :, -1], np.maximum(far, 1.0))
    assert ((zones >= 0) & (zones < N_ZONES)).all()

    # Points at random places inside every piece of positive length are in its zone.
    lo, hi = radii[:, :, :-1], radii[:, :, 1:]
    long_enough = hi - lo > 1e-9
    assert long_enough.sum() > 100_000
    u = np.stack([np.cos(nodes), np.sin(nodes)], axis=-1)
    for fraction in (0.01, 0.37, 0.99):
        r = lo + fraction * (hi - lo)
        points = s[:, None, None, :] + r[..., None] * u[None, :, None, :]
        np.testing.assert_array_equal(zone_index(points)[long_enough], zones[long_enough])

    # Two pieces of one ray that follow each other are in different zones, so every
    # break point is a real zone line.
    both = long_enough[:, :, :-1] & long_enough[:, :, 1:]
    assert (zones[:, :, :-1][both] != zones[:, :, 1:][both]).all()


def test_ray_pieces_on_the_nodes_of_the_edge_panel_rule():
    rng = np.random.default_rng(12)
    s = np.vstack(
        [
            _starts(rng, 20),
            [[0.0, 0.0], [105.0, 68.0], [0.0, 20.0], [50.0, 1e-6], [50.0, 0.3], [104.5, 67.2]],
        ]
    )
    theta, far, node_weights = edge_panel_nodes(s, 60)
    radii, zones = ray_segments(s, theta, far)
    assert radii.shape[:2] == theta.shape == (26, 480)
    assert (np.diff(radii, axis=2) >= 0.0).all()
    np.testing.assert_array_equal(radii[:, :, 0], 1.0)
    np.testing.assert_array_equal(radii[:, :, -1], np.maximum(far, 1.0))
    # The length of the rule is the distance to the border of the pitch.
    used = node_weights > 0.0
    np.testing.assert_allclose(far[used], r_max(s[:, None, :], theta)[used], rtol=1e-6, atol=0)
    lo, hi = radii[:, :, :-1], radii[:, :, 1:]
    long_enough = (hi - lo > 1e-9) & used[:, :, None]
    assert long_enough.sum() > 20_000
    u = np.stack([np.cos(theta), np.sin(theta)], axis=-1)
    for fraction in (0.02, 0.5, 0.98):
        r = lo + fraction * (hi - lo)
        points = s[:, None, None, :] + r[..., None] * u[:, :, None, :]
        np.testing.assert_array_equal(zone_index(points)[long_enough], zones[long_enough])
    # A node of an empty panel has the weight 0 and one piece of length 0.
    assert (radii[~used] == 1.0).all()


def test_ray_from_the_centre_through_the_zone_corners_has_the_expected_break_points():
    # The centre of the pitch is a zone corner. In the direction of the zone diagonal the
    # ray goes from corner to corner: it meets one x line and one y line at each multiple
    # of the diagonal, and it leaves the pitch at the far touchline after six zones.
    s = np.array([[52.5, 34.0]])
    step = np.hypot(X_EDGES[1], Y_EDGES[1])
    radii, zones = ray_segments(s, np.array([np.arctan2(Y_EDGES[1], X_EDGES[1])]))
    assert radii.shape == (1, 1, 12)
    assert radii[0, 0, 0] == 1.0
    assert radii[0, 0, -1] == pytest.approx(6.0 * step, abs=1e-9)
    np.testing.assert_allclose(
        radii[0, 0, 1:-1], np.repeat(step * np.arange(1, 6), 2), rtol=0, atol=1e-9
    )
    # Pieces of positive length: zones (8, 6), (9, 7), ..., (13, 11).
    assert zones[0, 0, ::2].tolist() == [12 * (8 + i) + 6 + i for i in range(6)]


# ----- probabilities and G -------------------------------------------------------------------


@pytest.mark.parametrize("family", FAMILIES)
def test_probabilities_are_non_negative_and_sum_to_one(family):
    model = _model(family)
    rng = np.random.default_rng(5)
    s = np.vstack([_starts(rng, 60), [[0.0, 0.0], [105.0, 68.0], [0.0, 41.0], [77.0, 68.0]]])
    result = zone_probabilities(model, s)
    assert result.probabilities.shape == (64, N_ZONES)
    assert result.feasible.shape == (64,)
    assert result.n_panel == zones_module.DEFAULT_ZONE_PANEL_NODES == 180
    assert np.isfinite(result.probabilities).all()
    assert (result.probabilities >= 0.0).all()
    np.testing.assert_allclose(result.probabilities.sum(axis=1), 1.0, rtol=0, atol=1e-13)
    assert ((result.feasible > 0.0) & (result.feasible <= 1.0 + 1e-9)).all()


@pytest.mark.parametrize("family", FAMILIES)
def test_sum_before_the_division_is_g(family):
    model = _model(family)
    rng = np.random.default_rng(6)
    s = np.vstack([_starts(rng, 28), [[0.0, 0.0], [105.0, 68.0], [0.0, 41.0], [77.0, 68.0]]])
    # The same nodes: the pieces of a ray add up to the mass of the whole ray. The
    # default is the rule of the scores.
    default = zone_probabilities(model, s)
    np.testing.assert_allclose(np.log(default.feasible), log_G(model, s), rtol=0, atol=1e-11)
    coarse = zone_probabilities(model, s, n_panel=50)
    np.testing.assert_allclose(
        np.log(coarse.feasible), log_G(model, s, n_panel=50), rtol=0, atol=1e-11
    )
    # G on many more nodes: far inside the limit 1e-3 of SPEC section 7.1.
    assert np.max(np.abs(default.feasible - np.exp(log_G(model, s, n_panel=1440)))) < 1e-4

    # The angle nodes of p(s) of CYL scale the sum as they scale G, and they have no
    # effect on the probabilities.
    other = zone_probabilities(model, s, n_nodes=6)
    np.testing.assert_allclose(
        np.log(other.feasible), log_G(model, s, n_nodes=6), rtol=0, atol=1e-11
    )
    np.testing.assert_allclose(other.probabilities, default.probabilities, rtol=0, atol=1e-14)
    assert (np.max(np.abs(other.feasible - default.feasible)) > 1e-9) == (family == "CYL")


@pytest.mark.parametrize("family", FAMILIES)
def test_start_on_a_border_and_in_a_corner(family):
    model = _model(family)
    s = np.array([[0.0, 0.0], [105.0, 0.0], [105.0, 68.0], [0.0, 68.0], [0.0, 30.0], [60.0, 68.0]])
    result = zone_probabilities(model, s, n_panel=360)
    np.testing.assert_allclose(result.probabilities.sum(axis=1), 1.0, rtol=0, atol=1e-13)
    np.testing.assert_allclose(
        np.log(result.feasible), log_G(model, s, n_panel=360), rtol=0, atol=1e-11
    )
    assert (result.feasible < 1.0).all()
    # A point on the far border is in the last cell, and its own zone gets mass.
    own = zone_index(s)
    assert own.tolist() == [0, 180, 191, 11, 5, 12 * 9 + 11]
    assert (result.probabilities[np.arange(6), own] > 0.0).all()


def test_mass_goes_to_the_zones_in_the_direction_of_a_sharp_component():
    # One component: passes of about 20 m (sd 5 percent) towards theta = 0.6. Its mode is
    # at s + 20 u(0.6), and nearly all of the mass is in the zones around that point.
    cov = np.diag([400.0, 400.0, 0.05**2])
    model = IND(
        np.array([1.0]),
        np.array([[50.0, 30.0, np.log(20.0)]]),
        cov[None],
        np.array([0.6]),
        np.array([400.0]),
    )
    s = np.array([[50.0, 30.0]])
    result = zone_probabilities(model, s)
    target = s[0] + 20.0 * np.array([np.cos(0.6), np.sin(0.6)])
    i_x, i_y = divmod(int(zone_index(target)), 12)
    around = [12 * a + b for a in (i_x - 1, i_x, i_x + 1) for b in (i_y - 1, i_y, i_y + 1)]
    assert int(np.argmax(result.probabilities[0])) in around
    assert result.probabilities[0, around].sum() > 0.999
    assert result.feasible[0] == pytest.approx(1.0, abs=1e-9)


# ----- weights, chunks, threads --------------------------------------------------------------


@pytest.mark.parametrize("family", FAMILIES)
def test_weight_override_vector_and_matrix(family):
    model = _model(family)
    rng = np.random.default_rng(7)
    s = _starts(rng, 24)
    vector = rng.dirichlet(np.ones(model.K))
    expected = zone_probabilities(_with_weights(model, vector), s, n_panel=45)
    got = zone_probabilities(model, s, weights=vector, n_panel=45)
    np.testing.assert_allclose(got.probabilities, expected.probabilities, rtol=0, atol=1e-12)
    np.testing.assert_allclose(got.feasible, expected.feasible, rtol=0, atol=1e-12)
    base = zone_probabilities(model, s, n_panel=45)
    assert np.max(np.abs(got.probabilities - base.probabilities)) > 1e-4

    # One row of weights per start. A zero weight is allowed.
    matrix = rng.dirichlet(np.ones(model.K), size=24)
    matrix[0] = np.eye(model.K)[1]
    got = zone_probabilities(model, s, weights=matrix, n_panel=45, chunk_rows=5)
    for i in (0, 9, 23):
        row = zone_probabilities(model, s[i : i + 1], weights=matrix[i], n_panel=45)
        np.testing.assert_allclose(got.probabilities[i], row.probabilities[0], rtol=0, atol=1e-12)
        assert got.feasible[i] == pytest.approx(row.feasible[0], abs=1e-12)

    for bad in (vector * 1.01, -vector, vector[:-1], matrix[:5]):
        with pytest.raises(ValueError, match="weights"):
            zone_probabilities(model, s, weights=bad)


@pytest.mark.parametrize("family", FAMILIES)
def test_chunk_size_and_thread_count_do_not_change_the_values(family):
    model = _model(family)
    rng = np.random.default_rng(8)
    s = np.vstack([_starts(rng, 70), [[0.0, 0.0], [105.0, 33.0]]])
    weights = rng.dirichlet(np.ones(model.K), size=72)
    base = zone_probabilities(model, s, weights=weights, n_panel=45)
    for rows, n_jobs in ((1, 1), (7, 1), (72, 1), (1000, 1), (16, 3)):
        other = zone_probabilities(
            model, s, weights=weights, n_panel=45, chunk_rows=rows, n_jobs=n_jobs
        )
        np.testing.assert_allclose(other.probabilities, base.probabilities, rtol=0, atol=1e-13)
        np.testing.assert_allclose(other.feasible, base.feasible, rtol=0, atol=1e-13)


# ----- convergence test ----------------------------------------------------------------------


def test_convergence_test_doubles_the_nodes_until_the_mean_change_is_small():
    model = _model("IND")
    s = _starts(np.random.default_rng(9), 20)
    result = zone_convergence(model, s, tolerance=2e-3, first_panel=6)
    assert result.converged
    assert result.tolerance == 2e-3
    assert result.n_starts == 20
    assert len(result.steps) >= 2
    assert [step.n_panel for step in result.steps] == [6 * 2**i for i in range(len(result.steps))]
    assert all(step.doubled_panel == 2 * step.n_panel for step in result.steps)
    # Every step before the last one is above the limit, the last one is below it, and
    # the chosen number is the smaller number of the last step.
    assert all(step.mean_tv >= 2e-3 for step in result.steps[:-1])
    assert result.steps[-1].mean_tv < 2e-3
    assert result.n_panel == result.steps[-1].n_panel
    assert all(step.max_tv >= step.mean_tv for step in result.steps)

    last = result.steps[-1]
    coarse = zone_probabilities(model, s, n_panel=last.n_panel).probabilities
    fine = zone_probabilities(model, s, n_panel=last.doubled_panel).probabilities
    distance = total_variation(coarse, fine)
    assert last.mean_tv == pytest.approx(distance.mean(), rel=1e-12)
    assert last.max_tv == pytest.approx(distance.max(), rel=1e-12)
    np.testing.assert_allclose(distance, 0.5 * np.abs(coarse - fine).sum(axis=1))


def test_convergence_test_says_if_the_largest_change_is_below_the_limit_too():
    model = _model("IND")
    s = _starts(np.random.default_rng(9), 20)
    first = zone_convergence(model, s, tolerance=1.0, first_panel=6).steps[0]
    assert first.mean_tv < first.max_tv
    # A limit between the mean and the largest change: converged by the mean only.
    between = 0.5 * (first.mean_tv + first.max_tv)
    result = zone_convergence(model, s, tolerance=between, first_panel=6)
    assert result.converged and not result.max_below_tolerance
    assert result.n_panel == 6 and len(result.steps) == 1
    # A limit above the largest change: both.
    result = zone_convergence(model, s, tolerance=2.0 * first.max_tv, first_panel=6)
    assert result.converged and result.max_below_tolerance
    assert result.n_panel == 6


def test_convergence_test_reports_when_the_limit_is_not_reached():
    model = _model("CYL")
    s = _starts(np.random.default_rng(10), 10)
    result = zone_convergence(model, s, tolerance=1e-12, first_panel=5, max_panel=25)
    assert not result.converged
    assert not result.max_below_tolerance
    assert [(step.n_panel, step.doubled_panel) for step in result.steps] == [(5, 10), (10, 20)]
    assert result.n_panel == 20
    with pytest.raises(ValueError, match="max_panel"):
        zone_convergence(model, s, first_panel=180, max_panel=300)


def test_default_of_the_convergence_test_starts_at_the_nodes_of_g():
    model = _model("HIER")
    s = _starts(np.random.default_rng(11), 6)
    result = zone_convergence(model, s, tolerance=1.0)
    assert (result.steps[0].n_panel, result.steps[0].doubled_panel) == (180, 360)
    assert result.n_panel == 180


def test_total_variation_of_two_zone_vectors():
    p = np.array([[0.5, 0.5, 0.0], [0.2, 0.3, 0.5]])
    q = np.array([[0.0, 0.5, 0.5], [0.2, 0.3, 0.5]])
    np.testing.assert_allclose(total_variation(p, q), [0.5, 0.0])


# ----- controls ------------------------------------------------------------------------------


def test_controls_come_from_the_config():
    controls = ZoneControls.from_yaml(NUMERICS)
    assert controls == ZoneControls()
    assert controls.panel_nodes == zones_module.DEFAULT_ZONE_PANEL_NODES == 180
    assert controls.convergence_tolerance == 1e-3
    assert controls.convergence_starts == 500
    assert controls.chunk_rows == zones_module.DEFAULT_CHUNK_ROWS


# ----- small p(s), no feasible mass, bad input -----------------------------------------------


def _far_models():
    """One-component models whose start density underflows at the start (90, 60)."""
    cov3 = np.diag([0.25, 0.25, 0.3**2])
    ind = IND(
        np.array([1.0]),
        np.array([[10.0, 10.0, np.log(15.0)]]),
        cov3[None],
        np.array([-2.4]),
        np.array([2.0]),
    )
    hier = HIER(
        np.array([1.0]),
        np.array([[10.0, 10.0, np.log(15.0)]]),
        cov3[None],
        np.array([[0.6, 0.4]]),
        np.array([[-2.4, 2.0]]),
        np.array([[2.0, 5.0]]),
    )
    cyl = CYL(
        np.array([1.0]),
        np.array([[10.0, 10.0, np.log(15.0)]]),
        np.zeros((1, 3, 2)),
        cov3[None],
        np.array([-2.4]),
        np.array([2.0]),
    )
    cov4 = np.diag([1.0, 1.0, 60.0, 60.0])
    gmm4 = GMM4(np.array([1.0]), np.array([[10.0, 10.0, 75.0, 50.0]]), cov4[None])
    return {"IND": ind, "CYL": cyl, "HIER": hier, "GMM4": gmm4}


@pytest.mark.parametrize("family", FAMILIES)
def test_start_where_the_start_density_underflows_still_gets_its_forecast(family):
    model = _far_models()[family]
    s = np.array([90.0, 60.0])
    assert log_prob_s(model, s[None, :])[0] < -1000.0
    # The plain densities of the public ray mass are all 0 here.
    assert ray_mass(model, s[None, :], np.array([-2.4]), np.full((1, 1, 1), 30.0))[0, 0, 0] == 0.0

    result = zone_probabilities(model, s[None, :], n_panel=360)
    assert np.isfinite(result.probabilities).all()
    assert result.probabilities.sum() == pytest.approx(1.0, abs=1e-13)
    assert 0.3 < result.feasible[0] <= 1.0
    density = _end_density(model, s)
    raw = _raw(result)[0]
    for zone in np.argsort(raw)[-3:]:
        assert raw[zone] == pytest.approx(_cartesian_mass(density, s, *_zone_box(zone)), abs=2e-5)


def test_exact_zeros_are_kept_and_counted():
    # A narrow Gaussian of the end point: zones far from it have a mass below the
    # smallest double, and the function returns them as exact zeros.
    model = _far_models()["GMM4"]
    s = np.array([[90.0, 60.0], [100.0, 66.0]])
    result = zone_probabilities(model, s)
    zero = result.probabilities == 0.0
    assert zero.any()
    assert result.n_zero == int(zero.sum())
    np.testing.assert_allclose(result.probabilities.sum(axis=1), 1.0, rtol=0, atol=1e-13)
    top = np.argmax(result.probabilities, axis=1)
    lowest = np.argmin(result.probabilities, axis=1)
    assert result.zero_at(top).tolist() == [False, False]
    assert result.zero_at(lowest).tolist() == [True, True]
    assert result.zero_at(np.array([top[0], lowest[1]])).tolist() == [False, True]
    with np.errstate(divide="ignore"):
        loss = -np.log(result.probabilities[np.arange(2), lowest])
    assert np.isinf(loss).all()

    for bad in (np.array([0]), np.array([0.0, 1.0]), np.array([0, N_ZONES]), np.array([-1, 0])):
        with pytest.raises(ValueError, match="zones"):
            result.zero_at(bad)

    broad = zone_probabilities(_model("IND"), s)
    assert broad.n_zero == 0
    assert not broad.zero_at(np.array([0, 191])).any()


def test_start_with_no_feasible_mass_raises():
    # Passes of about exp(20) m: no mass between 1 m and the border from any start.
    cov = np.diag([400.0, 400.0, 0.01])
    model = IND(
        np.array([1.0]),
        np.array([[50.0, 30.0, 20.0]]),
        cov[None],
        np.array([0.0]),
        np.array([1.0]),
    )
    s = np.array([[50.0, 30.0], [20.0, 20.0]])
    with pytest.raises(ValueError, match="feasible mass of 2 start points is 0"):
        zone_probabilities(model, s)


def test_bad_input_raises():
    model = _model("IND")
    with pytest.raises(ValueError, match="1 start points are off the pitch.*row 1"):
        zone_probabilities(model, np.array([[10.0, 10.0], [105.01, 10.0]]))
    with pytest.raises(ValueError, match="off the pitch"):
        zone_probabilities(model, np.array([[np.nan, 10.0]]))
    with pytest.raises(ValueError, match=r"expected s \(N, 2\)"):
        zone_probabilities(model, np.array([10.0, 10.0]))
    with pytest.raises(TypeError, match="no scores for a model"):
        zone_probabilities(object(), np.array([[10.0, 10.0]]))
    empty = zone_probabilities(model, np.empty((0, 2)))
    assert empty.probabilities.shape == (0, N_ZONES)
    assert empty.feasible.shape == (0,)
