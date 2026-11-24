"""Scores of SPEC section 6: the parts of the joint score and the conditioned model."""

import warnings
from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest
from scipy import integrate, stats

from cylmix import scoring
from cylmix.models import CYL, GMM4, HIER, IND
from cylmix.pitch import edge_panel_nodes, is_feasible, on_pitch, r_max, theta_nodes
from cylmix.scoring import (
    GMM4_SCORE_COLUMNS,
    SCORE_COLUMNS,
    ScoringControls,
    leak_metrics,
    log_G,
    log_H,
    log_prob_s,
    p_feasible_grid,
    p_feasible_mc,
    quadrature_check,
    ray_mass,
    score_passes,
    summarize_scores,
)
from model_helpers import random_cyl, random_gmm4, random_hier, random_ind, random_parts

NUMERICS = Path(__file__).resolve().parents[1] / "configs" / "numerics.yaml"
LENGTH_FAMILIES = ("IND", "CYL", "HIER")
FAMILIES = (*LENGTH_FAMILIES, "GMM4")


def _model(family, seed=0):
    """Small random model with its components on the pitch."""
    rng = np.random.default_rng([seed, FAMILIES.index(family)])
    if family == "IND":
        return random_ind(rng, 5, spread=1.5)
    if family == "CYL":
        return random_cyl(rng, 4, spread=1.5)
    if family == "HIER":
        return random_hier(rng, 4, 3, spread=1.5)
    return random_gmm4(rng, 4, spread=12.0, pass_scale=25.0, cov_scale=40.0)


def _starts(rng, n, margin=0.0):
    return np.column_stack(
        [rng.uniform(margin, 105.0 - margin, n), rng.uniform(margin, 68.0 - margin, n)]
    )


def _passes(rng, n):
    """Feasible passes: a start on the pitch and a length between 1 m and R_max."""
    s = _starts(rng, n)
    theta = rng.uniform(-np.pi, np.pi, n)
    for _ in range(100):
        short = r_max(s, theta) < 2.0
        if not short.any():
            break
        theta[short] = rng.uniform(-np.pi, np.pi, short.sum())
    ell = rng.uniform(0.0, 1.0, n) * np.log(r_max(s, theta))
    return np.column_stack([s, ell]), theta


def _one(model, s, ell, theta, column):
    """One column of the score table for a single pass."""
    z = np.array([[s[0], s[1], ell]])
    return score_passes(model, z, np.array([theta]))[column][0]


def _with_weights(model, weights):
    """The same components with other mixture weights."""
    if isinstance(model, GMM4):
        return GMM4(weights, model.means, model.cov)
    if isinstance(model, HIER):
        return HIER(weights, model.mean, model.cov, model.child_weights, model.mu, model.kappa)
    if isinstance(model, IND):
        return IND(weights, model.mean, model.cov, model.mu, model.kappa)
    return CYL(weights, model.alpha, model.B, model.cov, model.mu, model.kappa)


# ----- controls ----------------------------------------------------------------------------


def test_controls_come_from_the_config():
    controls = ScoringControls.from_yaml(NUMERICS)
    assert controls == ScoringControls()
    assert controls.theta_nodes == scoring.DEFAULT_THETA_NODES == 720
    assert controls.panel_nodes == scoring.DEFAULT_PANEL_NODES == 180
    assert controls.feasible_mc_samples == 5_000_000
    assert controls.chunk_rows == scoring.DEFAULT_CHUNK_ROWS
    assert controls.quadrature_check_passes == 2000


# ----- identities --------------------------------------------------------------------------


@pytest.mark.parametrize("family", LENGTH_FAMILIES)
def test_parts_add_up_to_the_joint_score(family):
    model = _model(family)
    z, theta = _passes(np.random.default_rng(1), 400)
    table = score_passes(model, z, theta, p_feasible=0.73)
    assert tuple(table) == SCORE_COLUMNS
    for name, values in table.items():
        assert values.shape == (400,) and np.all(np.isfinite(values)), name
    assert table["feasible"].dtype == bool and table["feasible"].all()
    np.testing.assert_allclose(table["J"], model.log_prob(z, theta), rtol=0, atol=1e-12)
    np.testing.assert_allclose(table["A"] + table["D"] + table["L"], table["J"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(table["D"] + table["L"], table["F"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        table["A_B"] + table["D_B"] + table["L_B"], table["J_B"], rtol=0, atol=1e-9
    )
    np.testing.assert_allclose(table["J_B"], table["J"] - np.log(0.73), rtol=0, atol=1e-12)
    np.testing.assert_allclose(table["D_B"] + table["L_B"], table["F_B"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(table["F_B"], table["F"] - table["log_G"], rtol=0, atol=1e-12)
    np.testing.assert_allclose(
        table["A_B"], table["A"] + table["log_G"] - np.log(0.73), rtol=0, atol=1e-12
    )
    # H and G are probabilities.
    assert np.all(table["log_H"] <= 1e-12) and np.all(table["log_G"] <= 1e-12)


def test_gmm4_reports_joint_start_and_forecast_only():
    model = _model("GMM4")
    z, theta = _passes(np.random.default_rng(2), 300)
    table = score_passes(model, z, theta, p_feasible=0.6)
    assert tuple(table) == GMM4_SCORE_COLUMNS
    for name, values in table.items():
        assert values.shape == (300,) and np.all(np.isfinite(values)), name
    assert table["feasible"].dtype == bool and table["feasible"].all()
    np.testing.assert_allclose(table["J"], model.log_prob(z, theta), rtol=0, atol=1e-12)
    np.testing.assert_allclose(table["A"], model.log_prob_s(z[:, :2]), rtol=0, atol=1e-12)
    np.testing.assert_allclose(table["A"] + table["F"], table["J"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(table["A_B"] + table["F_B"], table["J_B"], rtol=0, atol=1e-9)
    np.testing.assert_allclose(table["J_B"], table["J"] - np.log(0.6), rtol=0, atol=1e-12)
    with pytest.raises(NotImplementedError, match="GMM4"):
        log_H(model, z[:, :2], theta)


@pytest.mark.parametrize("family", FAMILIES)
def test_without_p_feasible_only_the_two_columns_that_need_it_are_nan(family):
    model = _model(family)
    z, theta = _passes(np.random.default_rng(3), 50)
    table = score_passes(model, z, theta)
    for name, values in table.items():
        if name in ("J_B", "A_B"):
            assert np.all(np.isnan(values)), name
        else:
            assert np.all(np.isfinite(values)), name
    with_p = score_passes(model, z, theta, p_feasible=1.0)
    for name in table:
        if name not in ("J_B", "A_B"):
            np.testing.assert_array_equal(table[name], with_p[name])


def test_argument_checks():
    model = _model("IND")
    z, theta = _passes(np.random.default_rng(4), 10)
    with pytest.raises(ValueError, match="expected z"):
        score_passes(model, z[:, :2], theta)
    with pytest.raises(ValueError, match="expected z"):
        score_passes(model, z, theta[:5])
    for bad in (0.0, -0.1, 1.5, np.nan):
        with pytest.raises(ValueError, match="p_feasible"):
            score_passes(model, z, theta, p_feasible=bad)
    with pytest.raises(TypeError, match="no scores"):
        score_passes(object(), z, theta)
    # A NaN or an infinite input is an error, not a NaN score.
    for row, column, value in ((3, 0, np.nan), (0, 2, -np.inf), (9, 1, np.inf)):
        broken = z.copy()
        broken[row, column] = value
        with pytest.raises(ValueError, match=f"first at row {row}"):
            score_passes(model, broken, theta)
    broken = theta.copy()
    broken[[2, 6]] = np.nan
    with pytest.raises(ValueError, match="2 passes .* have a NaN"):
        score_passes(model, z, broken)
    with pytest.raises(ValueError, match="expected s"):
        log_G(model, z)
    with pytest.raises(ValueError, match="expected radii"):
        ray_mass(model, z[:, :2], theta, np.ones((10, 3, 1)))
    with pytest.raises(ValueError, match="expected theta"):
        ray_mass(model, z[:, :2], np.zeros((4, 3)), np.ones((10, 3, 1)))
    with pytest.raises(ValueError, match="chunk_rows"):
        log_G(model, z[:, :2], chunk_rows=0)
    for cell in (0.0, -1.0, np.nan, np.inf):
        with pytest.raises(ValueError, match="cell must be finite and positive"):
            p_feasible_grid(model, cell=cell)


@pytest.mark.parametrize("family", FAMILIES)
@pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf])
def test_starts_that_are_not_finite_raise(family, value):
    model = _model(family)
    s = _starts(np.random.default_rng(22), 6)
    theta = np.linspace(-3.0, 3.0, 6)
    s[4, 1] = value
    message = "1 start points have a NaN or an infinite value, the first at row 4"
    with pytest.raises(ValueError, match=message):
        log_prob_s(model, s)
    with pytest.raises(ValueError, match=message):
        log_G(model, s)
    with pytest.raises(ValueError, match=message):
        ray_mass(model, s, theta[:2], np.full((6, 2, 1), 5.0))
    with pytest.raises(ValueError, match=message):
        quadrature_check(model, s)
    if family != "GMM4":
        with pytest.raises(ValueError, match=message):
            log_H(model, s, theta)
    # The same rows without the bad one are scored.
    assert np.all(np.isfinite(log_prob_s(model, np.delete(s, 4, axis=0))))
    empty = score_passes(model, np.empty((0, 3)), np.empty(0))
    assert all(values.shape == (0,) for values in empty.values())


# ----- the parts are normalized densities --------------------------------------------------


@pytest.mark.parametrize("family", LENGTH_FAMILIES)
def test_direction_and_length_parts_integrate_to_one(family):
    model = _model(family)
    rng = np.random.default_rng(5)
    s = _starts(rng, 2, margin=5.0)
    theta = rng.uniform(-np.pi, np.pi, 2)
    for i in range(2):
        # integral of p(theta | s) d theta over the circle.
        direction, _ = integrate.quad(
            lambda t, i=i: np.exp(_one(model, s[i], 2.0, t, "D")),
            -np.pi,
            np.pi,
            epsabs=1e-11,
            epsrel=1e-11,
            limit=200,
        )
        assert abs(direction - 1.0) < 1e-8
        # integral of p(ell | s, theta) d ell over the line. The mass outside the range
        # is below 1e-12 for these models (the length components have sd below 1.5).
        length, _ = integrate.quad(
            lambda ell, i=i: np.exp(_one(model, s[i], ell, theta[i], "L")),
            -12.0,
            16.0,
            epsabs=1e-11,
            epsrel=1e-11,
            limit=200,
        )
        assert abs(length - 1.0) < 1e-8


def test_gmm4_forecast_integrates_to_one_in_the_common_measure():
    # integral of p(ell, theta | s) d ell d theta = 1, with p = p4(e | s) r^2: a tensor
    # rule, Gauss-Legendre panels in ell and the periodic rule in theta.
    model = _model("GMM4")
    s = np.array([[40.0, 25.0]])
    nodes, weight = theta_nodes(1440)
    x, w = np.polynomial.legendre.leggauss(40)
    edges = np.linspace(-14.0, np.log(400.0), 81)
    half = 0.5 * np.diff(edges)
    ell = (edges[:-1, None] + half[:, None] * (x + 1.0)).ravel()
    ell_weight = (half[:, None] * w).ravel()
    grid_ell, grid_theta = np.meshgrid(ell, nodes, indexing="ij")
    z = np.column_stack([np.broadcast_to(s, (grid_ell.size, 2)), grid_ell.ravel()])
    forecast = model.log_prob(z, grid_theta.ravel()) - log_prob_s(model, s)[0]
    total = weight * (np.exp(forecast).reshape(grid_ell.shape).sum(axis=1) @ ell_weight)
    assert abs(total - 1.0) < 1e-8


def test_gmm4_forecast_equals_the_cartesian_conditional_mixture():
    # F = log p4(e | s) + 2 ell, with p4(e | s) the Gaussian mixture of the end point
    # given the start, built here from the textbook conditioning formulas.
    model = _model("GMM4")
    z, theta = _passes(np.random.default_rng(6), 60)
    table = score_passes(model, z, theta)
    s = z[:, :2]
    e = s + np.exp(z[:, 2, None]) * np.column_stack([np.cos(theta), np.sin(theta)])
    log_terms = np.empty((60, model.K))
    log_start = np.empty((60, model.K))
    for j in range(model.K):
        mean, cov = model.means[j], model.cov[j]
        inv_ss = np.linalg.inv(cov[:2, :2])
        cond_mean = mean[2:] + (s - mean[:2]) @ (cov[2:, :2] @ inv_ss).T
        cond_cov = cov[2:, 2:] - cov[2:, :2] @ inv_ss @ cov[:2, 2:]
        log_start[:, j] = stats.multivariate_normal(mean[:2], cov[:2, :2]).logpdf(s)
        log_terms[:, j] = stats.multivariate_normal(np.zeros(2), cond_cov).logpdf(e - cond_mean)
    weighted = np.log(model.weights) + log_start
    posterior = weighted - np.logaddexp.reduce(weighted, axis=1)[:, None]
    expected = np.logaddexp.reduce(posterior + log_terms, axis=1) + 2.0 * z[:, 2]
    np.testing.assert_allclose(table["F"], expected, rtol=0, atol=1e-9)


# ----- p(s) --------------------------------------------------------------------------------


def test_cyl_start_density_converges_in_the_nodes_and_matches_quad():
    model = _model("CYL")
    rng = np.random.default_rng(7)
    s = _starts(rng, 200)
    coarse = log_prob_s(model, s)
    fine = log_prob_s(model, s, n_nodes=1440)
    # A change of the log below 1e-9 is a relative change of p(s) below 1e-9.
    assert np.max(np.abs(coarse - fine)) < 1e-9
    for i in range(4):
        reference, _ = integrate.quad(
            lambda t, i=i: np.exp(model.log_prob_s_theta(s[i : i + 1], np.array([t]))[0]),
            -np.pi,
            np.pi,
            epsabs=0.0,
            epsrel=1e-12,
            limit=200,
        )
        assert abs(np.exp(coarse[i]) / reference - 1.0) < 1e-8
    np.testing.assert_allclose(score_passes(model, *_passes(rng, 5))["A"].shape, (5,))


@pytest.mark.parametrize("family", ["IND", "HIER", "GMM4"])
def test_closed_form_start_density(family):
    model = _model(family)
    rng = np.random.default_rng(8)
    s = _starts(rng, 50)
    mean = model.means[:, :2] if family == "GMM4" else (model.mean[:, :2])
    expected = np.zeros(50)
    for j in range(model.K):
        expected += model.weights[j] * stats.multivariate_normal(mean[j], model.cov[j][:2, :2]).pdf(
            s
        )
    np.testing.assert_allclose(log_prob_s(model, s), np.log(expected), rtol=0, atol=1e-11)
    if family != "GMM4":
        # The same number as the integral of p(s, theta) over the direction.
        reference, _ = integrate.quad(
            lambda t: np.exp(model.log_prob_s_theta(s[:1], np.array([t]))[0]),
            -np.pi,
            np.pi,
            epsabs=0.0,
            epsrel=1e-12,
            limit=200,
        )
        assert abs(np.exp(log_prob_s(model, s[:1])[0]) / reference - 1.0) < 1e-8


# ----- ray mass, H -------------------------------------------------------------------------


@pytest.mark.parametrize("family", FAMILIES)
def test_ray_mass_matches_quad(family):
    model = _model(family)
    rng = np.random.default_rng(9)
    s = _starts(rng, 3)
    theta = rng.uniform(-np.pi, np.pi, (3, 2))
    radii = np.exp(rng.uniform(0.3, 4.0, (3, 2, 3)))
    radii[:, :, 2] = [0.4, 1.0]  # no length of at least 1 m on these rays
    mass = ray_mass(model, s, theta, radii)
    assert mass.shape == (3, 2, 3)
    np.testing.assert_array_equal(mass[:, :, 2], 0.0)
    scale = np.exp(log_prob_s(model, s))
    for n in range(3):
        for t in range(2):
            for m in range(2):

                def density(ell, n=n, t=t):
                    z = np.array([[s[n, 0], s[n, 1], ell]])
                    return np.exp(model.log_prob(z, theta[n, t : t + 1])[0])

                reference, _ = integrate.quad(
                    density, 0.0, np.log(radii[n, t, m]), epsabs=0.0, epsrel=1e-12, limit=200
                )
                assert mass[n, t, m] == pytest.approx(reference, rel=1e-8, abs=1e-12 * scale[n])
    # One list of directions for all starts gives the same values as one row per start.
    shared = ray_mass(model, s, theta[0], np.broadcast_to(radii[:1], radii.shape))
    np.testing.assert_allclose(
        shared[0], ray_mass(model, s[:1], theta[:1], radii[:1])[0], rtol=1e-12, atol=0
    )
    np.testing.assert_allclose(
        shared,
        ray_mass(
            model, s, np.broadcast_to(theta[0], (3, 2)), np.broadcast_to(radii[:1], (3, 2, 3))
        ),
        rtol=1e-12,
        atol=0,
    )


def test_gmm4_ray_mass_matches_the_cartesian_integral():
    # integral_1^R p4(s, s + r u) r dr with scipy's 4-D Gaussian density.
    model = _model("GMM4")
    parts = [stats.multivariate_normal(model.means[j], model.cov[j]) for j in range(model.K)]
    s = np.array([[30.0, 20.0], [70.0, 50.0]])
    theta = np.array([0.4, -2.2, 2.9])
    radii = np.array([5.0, 20.0, 60.0])
    mass = ray_mass(model, s, theta, np.broadcast_to(radii, (2, 3, 3)))
    for n in range(2):
        for t in range(3):
            u = np.array([np.cos(theta[t]), np.sin(theta[t])])

            def integrand(r, n=n, u=u):
                y = np.concatenate([s[n], s[n] + r * u])
                return r * sum(
                    w * part.pdf(y) for w, part in zip(model.weights, parts, strict=True)
                )

            for m in range(3):
                reference, _ = integrate.quad(
                    integrand, 1.0, radii[m], epsabs=0.0, epsrel=1e-12, limit=200
                )
                assert mass[n, t, m] == pytest.approx(reference, rel=1e-8)


@pytest.mark.parametrize("family", LENGTH_FAMILIES)
def test_log_h_matches_the_ray_mass_and_quad(family):
    model = _model(family)
    z, theta = _passes(np.random.default_rng(10), 200)
    s = z[:, :2]
    limit = r_max(s, theta)
    got = log_H(model, s, theta)
    assert np.all(np.isfinite(got)) and np.all(got <= 1e-12)
    # H = Q(s, theta, R_max) / p(s, theta), with the density of the model class.
    mass = ray_mass(model, s, theta[:, None], limit[:, None, None])[:, 0, 0]
    np.testing.assert_allclose(
        got, np.log(mass) - model.log_prob_s_theta(s, theta), rtol=0, atol=1e-10
    )
    # H = integral_0^{log R_max} p(ell | s, theta) d ell.
    for i in range(3):
        reference, _ = integrate.quad(
            lambda ell, i=i: np.exp(_one(model, s[i], ell, theta[i], "L")),
            0.0,
            np.log(limit[i]),
            epsabs=0.0,
            epsrel=1e-11,
            limit=200,
        )
        assert abs(np.exp(got[i]) / reference - 1.0) < 1e-8


@pytest.mark.parametrize("family", LENGTH_FAMILIES)
def test_h_at_the_border(family):
    model = _model(family)
    rng = np.random.default_rng(11)
    # Passes that end exactly on the border: r = R_max up to rounding, H stays positive.
    z, theta = _passes(rng, 300)
    z[:, 2] = np.log(r_max(z[:, :2], theta))
    table = score_passes(model, z, theta, p_feasible=0.8)
    assert table["feasible"].all()
    assert all(np.all(np.isfinite(values)) for values in table.values())
    # A pass along a touchline in the directions 0 and pi (the double next to pi does
    # not point exactly along the line).
    s = np.array([[40.0, 68.0], [40.0, 68.0], [40.0, 0.0], [105.0, 30.0], [0.0, 30.0]])
    along = np.array([np.pi, 0.0, np.pi, np.pi / 2, -np.pi / 2])
    assert np.all(np.isfinite(log_H(model, s, along)))
    # A ray of at most 1 m has no feasible length: H = 0, with no warning.
    near = np.array([[104.5, 30.0], [50.0, 0.2], [105.0, 30.0], [104.0, 30.0]])
    outward = np.array([0.0, -np.pi / 2, 0.3, 0.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        np.testing.assert_array_equal(log_H(model, near, outward), -np.inf)


def test_log_h_stays_finite_where_the_linear_sum_underflows():
    # One tight length component far above the admissible lengths: Phi underflows in
    # double precision (below about 1e-308), the logarithm does not.
    model = IND(
        np.array([1.0]),
        np.array([[50.0, 34.0, 4.0]]),
        np.diag([60.0, 40.0, 1e-4])[None],
        np.array([0.0]),
        np.array([1.0]),
    )
    s = np.array([[104.0, 34.0]])
    theta = np.array([0.0])
    limit = r_max(s, theta)
    assert ray_mass(model, s, theta, limit[:, None, None])[0, 0, 0] == 0.0
    got = log_H(model, s, theta)[0]
    # H = Phi((log R_max - 4) / 0.01) - Phi(-4 / 0.01) with R_max = 1 m exactly: 0.
    assert limit[0] == 1.0 and got == -np.inf
    s = np.array([[103.5, 34.0]])
    got = log_H(model, s, theta)[0]
    expected = stats.norm.logcdf((np.log(1.5) - 4.0) / 0.01)
    assert np.isfinite(got) and got < -700.0
    assert got == pytest.approx(expected, rel=1e-10)


# ----- G -----------------------------------------------------------------------------------


def _conditional_end_is_feasible(model, s, n, rng):
    """Feasibility of n draws of (ell, theta) given the start s, from the model itself."""
    start = np.broadcast_to(s, (n, 2))
    if isinstance(model, GMM4):
        log_post = np.log(model.weights) + model.component_log_prob_s(s[None, :])[0]
        post = np.exp(log_post - log_post.max())
        labels = rng.choice(model.K, size=n, p=post / post.sum())
        end = np.empty((n, 2))
        for j in range(model.K):
            rows = labels == j
            mean, cov = model.means[j], model.cov[j]
            gain = cov[2:, :2] @ np.linalg.inv(cov[:2, :2])
            cond_cov = cov[2:, 2:] - gain @ cov[:2, 2:]
            end[rows] = rng.multivariate_normal(
                mean[2:] + gain @ (s - mean[:2]), cond_cov, rows.sum()
            )
        return on_pitch(end) & (np.hypot(*(end - s).T) >= 1.0)
    if isinstance(model, CYL):
        # (j, theta) given s from a fine grid of directions, then a uniform shift inside
        # the cell. The grid error is far below the Monte Carlo error.
        n_grid = 20_000
        grid, step = theta_nodes(n_grid)
        log_joint = np.log(model.weights) + model.component_log_prob_s_theta(
            np.broadcast_to(s, (n_grid, 2)), grid
        )
        joint = np.exp(log_joint - log_joint.max()).ravel()
        cells = rng.choice(joint.size, size=n, p=joint / joint.sum())
        labels = cells % model.K
        theta = grid[cells // model.K] + rng.uniform(-0.5, 0.5, n) * step
    else:
        mean_s = model.mean[:, :2]
        log_post = np.log(model.weights) + np.array(
            [
                stats.multivariate_normal(mean_s[j], model.cov[j][:2, :2]).logpdf(s)
                for j in range(model.K)
            ]
        )
        post = np.exp(log_post - log_post.max())
        labels = rng.choice(model.K, size=n, p=post / post.sum())
        if isinstance(model, HIER):
            cumulative = np.cumsum(model.child_weights, axis=1)[labels]
            child = np.minimum((rng.random(n)[:, None] >= cumulative).sum(axis=1), model.L - 1)
            theta = rng.vonmises(model.mu[labels, child], model.kappa[labels, child])
        else:
            theta = rng.vonmises(model.mu[labels], model.kappa[labels])
    mean, variance = model.cond_ell_params(start, theta)
    rows = np.arange(n)
    ell = mean[rows, labels] + np.sqrt(variance[labels]) * rng.standard_normal(n)
    return is_feasible(start, ell, theta)


@pytest.mark.parametrize("family", FAMILIES)
def test_g_matches_monte_carlo_from_the_conditional_forecast(family):
    model = _model(family)
    rng = np.random.default_rng(12)
    starts = np.array([[4.0, 20.0], [80.0, 64.0], [52.0, 8.0]])
    got = np.exp(log_G(model, starts))
    n = 200_000
    for i, s in enumerate(starts):
        fraction = _conditional_end_is_feasible(model, s, n, rng).mean()
        # A fraction of 0 or 1 has an estimated error of 0: use the error of one count.
        bounded = np.clip(fraction, 1.0 / n, 1.0 - 1.0 / n)
        error = np.sqrt(bounded * (1.0 - bounded) / n)
        assert abs(got[i] - fraction) < 3.0 * error, (i, got[i], fraction, error)


def _cell_centres(x_edges, y_edges):
    x = 0.5 * (x_edges[:-1] + x_edges[1:])
    y = 0.5 * (y_edges[:-1] + y_edges[1:])
    return np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1).reshape(-1, 2)


@pytest.mark.parametrize("start", [(61.3, 22.7), (104.8, 67.9), (0.4, 30.0)])
@pytest.mark.parametrize("family", FAMILIES)
def test_conditioned_forecast_integrates_to_one_over_the_pitch(family, start):
    # integral of p_B(e | s) de = 1 over the pitch without the disc r < 1 m, with
    # p_B(e | s) = p(ell, theta | s) / (r^2 G(s)), by a Cartesian midpoint rule: cells of
    # 0.1 m, and cells of 0.01 m in a block around the start, where the density is cut
    # by the circle r = 1 m.
    model = _model(family)
    s = np.array([start])
    # The block is a set of whole coarse cells: columns i0..i1 and rows j0..j1.
    i0, i1 = max(int(start[0] * 10) - 25, 0), min(int(start[0] * 10) + 26, 1050)
    j0, j1 = max(int(start[1] * 10) - 25, 0), min(int(start[1] * 10) + 26, 680)
    coarse = _cell_centres(np.arange(1051) * 0.1, np.arange(681) * 0.1)
    column, row = np.divmod(np.arange(1050 * 680), 680)
    outside_block = ~((column >= i0) & (column < i1) & (row >= j0) & (row < j1))
    fine = _cell_centres(
        np.linspace(i0 * 0.1, i1 * 0.1, (i1 - i0) * 10 + 1),
        np.linspace(j0 * 0.1, j1 * 0.1, (j1 - j0) * 10 + 1),
    )
    total = 0.0
    for end, area in ((coarse[outside_block], 0.1**2), (fine, 0.01**2)):
        delta = end - s
        r = np.hypot(delta[:, 0], delta[:, 1])
        keep = r >= 1.0
        z = np.column_stack([np.broadcast_to(s, (keep.sum(), 2)), np.log(r[keep])])
        theta = np.arctan2(delta[keep, 1], delta[keep, 0])
        forecast = model.log_prob(z, theta) - log_prob_s(model, s)[0]
        total += area * (np.exp(forecast - log_G(model, s)[0]) / r[keep] ** 2).sum()
    assert abs(total - 1.0) < 1e-3, total


def _kinks(s):
    """Directions in [-pi, pi) where the integrand of G(s) has a kink, sorted.

    The directions of the four corners, and the directions with R_max = 1 next to an
    edge that is closer than 1 m.
    """
    points = []
    for corner in ((105.0, 68.0), (0.0, 68.0), (0.0, 0.0), (105.0, 0.0)):
        delta = np.array(corner) - s
        if np.hypot(*delta) > 0.0:
            points.append(np.arctan2(delta[1], delta[0]))
    distances = (105.0 - s[0], 68.0 - s[1], s[0], s[1])
    for normal, d in zip((0.0, np.pi / 2, np.pi, -np.pi / 2), distances, strict=True):
        if d < 1.0:
            points += [normal + np.arccos(d), normal - np.arccos(d)]
    return np.unique(np.mod(np.array(points) + np.pi, 2.0 * np.pi) - np.pi)


def _adaptive_log_g(model, starts):
    """log G(s) by an adaptive integral over the direction, split at the kinks.

    G(s) = integral of Q(s, theta, R_max(s, theta)) d theta / p(s), with the public ray
    mass and the general R_max of the pitch module (not the formula of the panels).
    All pieces of all starts are integrated in one call of the tanh-sinh rule.
    """
    index, lower, upper = [], [], []
    for i, s in enumerate(starts):
        points = _kinks(s)
        index += [i] * len(points)
        lower += list(points)
        upper += [*points[1:], points[0] + 2.0 * np.pi]
    index = np.array(index)
    rows = starts[index]

    def integrand(theta, piece):
        # The rule drops the pieces that have converged: ``piece`` names the rows left.
        active = np.asarray(piece).reshape(theta.shape[0], -1)[:, 0].astype(int)
        flat = theta.reshape(theta.shape[0], -1)
        radii = r_max(rows[active][:, None, :], flat)[:, :, None]
        return ray_mass(model, rows[active], flat, radii)[:, :, 0].reshape(theta.shape)

    result = integrate.tanhsinh(
        integrand,
        np.array(lower),
        np.array(upper),
        args=(np.arange(len(index), dtype=float),),
        rtol=1e-12,
        atol=0.0,
        # From a low level the error estimate of the rule can stop too early on a piece
        # with a narrow peak.
        minlevel=7,
        maxlevel=12,
    )
    total = np.bincount(index, weights=result.integral, minlength=len(starts))
    return np.log(total) - log_prob_s(model, starts)


def _border_starts():
    """Starts at chosen distances from a border, and in and near the corners."""
    distances = [0.0, 1e-6, 0.01, 0.1, 0.5, 0.999, 1.0, 1.001, 2.0, 20.0]
    starts = []
    for i, d in enumerate(distances):
        along = 11.0 + 9.0 * i
        # One start next to each of the four edges.
        starts += [
            [d, along * 0.6],
            [105.0 - d, 60.0 - along * 0.5],
            [along, d],
            [100.0 - along, 68.0 - d],
        ]
    corners = [[0.0, 0.0], [105.0, 68.0], [0.0, 68.0], [105.0, 0.0]]
    near = [[1e-6, 1e-6], [104.99, 67.5], [0.3, 67.9], [104.8, 67.9], [0.999, 0.999], [1.0, 1.0]]
    on_one_edge = [[0.0, 0.4], [104.5, 0.0], [1e-6, 68.0]]
    return np.array(starts + corners + near + on_one_edge)


@pytest.mark.parametrize("family", FAMILIES)
def test_g_matches_an_adaptive_integral_near_the_border(family):
    model = _model(family)
    starts = _border_starts()
    got = log_G(model, starts)
    expected = _adaptive_log_g(model, starts)
    assert np.all(np.isfinite(got)) and np.all(got < 1e-9)
    # A relative error of G below 1e-8.
    np.testing.assert_allclose(got, expected, rtol=0, atol=1e-8)
    # The values cover the range of G, so the test is not about G = 1 alone.
    assert np.exp(got).min() < 0.5 and np.exp(got).max() > 0.5


def test_the_adaptive_reference_equals_quad():
    # The reference of the test above against scipy's QUADPACK rule on the same pieces.
    model = _model("CYL")
    starts = np.array([[0.3, 67.9], [50.0, 0.01], [61.3, 22.7]])
    expected = _adaptive_log_g(model, starts)
    for i, s in enumerate(starts):
        points = _kinks(s)
        ends = [*points[1:], points[0] + 2.0 * np.pi]

        def integrand(theta, s=s):
            radii = np.full((1, 1, 1), r_max(s, theta))
            return ray_mass(model, s[None, :], np.array([theta]), radii)[0, 0, 0]

        total = sum(
            integrate.quad(integrand, a, b, epsabs=0.0, epsrel=1e-12, limit=400)[0]
            for a, b in zip(points, ends, strict=True)
        )
        reference = np.log(total) - log_prob_s(model, s[None, :])[0]
        assert abs(reference - expected[i]) < 1e-9


@pytest.mark.parametrize("family", LENGTH_FAMILIES)
def test_conditioned_direction_density_integrates_to_one(family):
    # integral of p_B(theta | s) d theta = 1 with p_B(theta | s) = p(theta | s) H / G,
    # by QUADPACK on the pieces between the kinks.
    model = _model(family)
    for s in np.array([[61.3, 22.7], [0.3, 30.0], [104.8, 67.9], [50.0, 68.0]]):
        start = s[None, :]
        log_start = log_prob_s(model, start)[0]
        log_g = log_G(model, start)[0]
        points = _kinks(s)
        ends = [*points[1:], points[0] + 2.0 * np.pi]

        def density(theta, start=start, log_start=log_start, log_g=log_g):
            angle = np.array([theta])
            direction = model.log_prob_s_theta(start, angle)[0] - log_start
            return np.exp(direction + log_H(model, start, angle)[0] - log_g)

        total = sum(
            integrate.quad(density, a, b, epsabs=0.0, epsrel=1e-10, limit=400)[0]
            for a, b in zip(points, ends, strict=True)
        )
        assert abs(total - 1.0) < 1e-6


@pytest.mark.parametrize("family", FAMILIES)
def test_g_is_the_panel_sum_of_the_ray_mass(family):
    # G(s) = sum_i weights_i Q(s, theta_i, r_max_i) / p(s), from the public pieces.
    model = _model(family)
    s = np.vstack(
        [_starts(np.random.default_rng(18), 40), [[0.0, 0.0], [105.0, 30.0], [0.2, 67.5]]]
    )
    theta, radii, weights = edge_panel_nodes(s)
    total = (weights * ray_mass(model, s, theta, radii[:, :, None])[:, :, 0]).sum(axis=1)
    np.testing.assert_allclose(
        log_G(model, s), np.log(total) - log_prob_s(model, s), rtol=0, atol=1e-11
    )
    theta, radii, weights = edge_panel_nodes(s, 40)
    total = (weights * ray_mass(model, s, theta, radii[:, :, None])[:, :, 0]).sum(axis=1)
    np.testing.assert_allclose(
        log_G(model, s, n_panel=40), np.log(total) - log_prob_s(model, s), rtol=0, atol=1e-11
    )


@pytest.mark.parametrize("family", FAMILIES)
def test_g_edge_cases(family):
    model = _model(family)
    starts = np.array([[-0.5, 30.0], [50.0, 68.5], [0.0, 0.0], [105.0, 34.0], [52.5, 34.0]])
    got = log_G(model, starts)
    # No feasible end from a start off the pitch.
    np.testing.assert_array_equal(got[:2], -np.inf)
    assert np.all(np.isfinite(got[2:])) and np.all(got[2:] < 0.0)
    # From a corner at most a quarter of the directions stay on the pitch.
    assert got[2] < got[4]


# ----- P(F) --------------------------------------------------------------------------------


@pytest.mark.parametrize("family", FAMILIES)
def test_p_feasible_monte_carlo_matches_the_grid(family):
    model = _model(family)
    estimate, error = p_feasible_mc(model, 400_000, seed=20261115, block=100_000)
    assert 0.05 < estimate < 0.999
    assert error == pytest.approx(np.sqrt(estimate * (1.0 - estimate) / 400_000))
    grid = p_feasible_grid(model, cell=1.0)
    assert abs(estimate - grid) < 3.0 * error, (estimate, grid, error)
    # The grid has converged far below the Monte Carlo error.
    assert abs(p_feasible_grid(model, cell=2.0) - grid) < 0.5 * error


def test_p_feasible_monte_carlo_is_reproducible():
    model = _model("HIER")
    first = p_feasible_mc(model, 50_000, seed=1, block=20_000)
    assert first == p_feasible_mc(model, 50_000, seed=1, block=20_000)
    assert first == p_feasible_mc(model, 50_000, seed=1, block=20_000, n_jobs=3)
    assert first != p_feasible_mc(model, 50_000, seed=2, block=20_000)
    with pytest.raises(ValueError, match="at least 1"):
        p_feasible_mc(model, 0, seed=1)


def test_leak_metrics_and_summary():
    log_g = np.log(np.array([0.5, 0.8, 1.0]))
    leak = leak_metrics(0.9, log_g)
    assert leak["leak_total"] == pytest.approx(0.1)
    assert leak["leak_given_start"] == pytest.approx((0.5 + 0.2 + 0.0) / 3.0)
    table = {"J": np.array([1.0, 2.0, 3.0]), "L_B": np.array([np.inf, np.nan, 1.0])}
    summary = summarize_scores(table)
    assert summary["mean"]["J"] == 2.0 and np.isnan(summary["mean"]["L_B"])
    assert summary["non_finite"] == {"J": 0, "L_B": 2}


# ----- weight override ---------------------------------------------------------------------


@pytest.mark.parametrize("family", FAMILIES)
def test_weight_override_vector_and_matrix(family):
    model = _model(family)
    rng = np.random.default_rng(13)
    z, theta = _passes(rng, 40)
    s = z[:, :2]
    vector = rng.dirichlet(np.ones(model.K))
    other = _with_weights(model, vector)
    expected = score_passes(other, z, theta, p_feasible=0.7)
    got = score_passes(model, z, theta, p_feasible=0.7, weights=vector)
    for name in expected:
        np.testing.assert_allclose(got[name], expected[name], rtol=0, atol=1e-11, err_msg=name)
    np.testing.assert_allclose(
        log_prob_s(model, s, weights=vector), log_prob_s(other, s), rtol=0, atol=1e-11
    )
    np.testing.assert_allclose(log_G(model, s, weights=vector), log_G(other, s), rtol=0, atol=1e-11)
    radii = np.full((40, 1, 1), 15.0)
    np.testing.assert_allclose(
        ray_mass(model, s, theta[:, None], radii, weights=vector),
        ray_mass(other, s, theta[:, None], radii),
        rtol=1e-11,
        atol=0,
    )

    # One row of weights per pass: each pass is scored with its own row. A zero weight
    # is allowed.
    matrix = rng.dirichlet(np.ones(model.K), size=40)
    matrix[0] = np.eye(model.K)[1]
    got = score_passes(model, z, theta, p_feasible=0.7, weights=matrix)
    for i in (0, 7, 39):
        row = score_passes(model, z[i : i + 1], theta[i : i + 1], p_feasible=0.7, weights=matrix[i])
        for name in got:
            np.testing.assert_allclose(got[name][i], row[name][0], rtol=0, atol=1e-11, err_msg=name)
    assert all(np.all(np.isfinite(values)) for values in got.values())

    for bad in (vector * 1.01, -vector, vector[:-1], matrix[:5]):
        with pytest.raises(ValueError, match="weights"):
            score_passes(model, z, theta, weights=bad)
        with pytest.raises(ValueError, match="weights"):
            log_G(model, s, weights=bad)


# ----- chunks and threads ------------------------------------------------------------------


@pytest.mark.parametrize("family", FAMILIES)
def test_chunk_size_and_thread_count_do_not_change_the_scores(family):
    model = _model(family)
    rng = np.random.default_rng(14)
    z, theta = _passes(rng, 150)
    weights = rng.dirichlet(np.ones(model.K), size=150)
    base = score_passes(model, z, theta, p_feasible=0.7, weights=weights)
    for rows, n_jobs in ((1, 1), (7, 1), (150, 1), (1000, 1), (16, 3)):
        controls = replace(ScoringControls(), chunk_rows=rows)
        other = score_passes(
            model, z, theta, p_feasible=0.7, weights=weights, controls=controls, n_jobs=n_jobs
        )
        for name in base:
            np.testing.assert_allclose(other[name], base[name], rtol=0, atol=1e-12, err_msg=name)
    # The public ray mass works in blocks of rows too.
    s = z[:, :2]
    radii = np.full((150, 1, 1), 12.0)
    whole = ray_mass(model, s, theta[:, None], radii)
    by_row = np.concatenate(
        [
            ray_mass(model, s[i : i + 1], theta[i : i + 1, None], radii[i : i + 1])
            for i in range(150)
        ]
    )
    np.testing.assert_allclose(whole, by_row, rtol=1e-12, atol=0)


def test_node_counts_are_read_from_the_controls():
    model = _model("CYL")
    z, theta = _passes(np.random.default_rng(15), 30)
    s = z[:, :2]
    controls = replace(ScoringControls(), theta_nodes=64, panel_nodes=6)
    coarse = score_passes(model, z, theta, controls=controls)
    np.testing.assert_allclose(
        coarse["log_G"], log_G(model, s, n_panel=6, n_nodes=64), rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(coarse["A"], log_prob_s(model, s, n_nodes=64), rtol=0, atol=1e-12)
    assert np.max(np.abs(coarse["log_G"] - log_G(model, s))) > 1e-6
    # For CYL the divisor of G is the node sum p(s): with the same panels, the two node
    # counts of p(s) change log G by the change of log p(s).
    np.testing.assert_allclose(
        log_G(model, s, n_nodes=64) - log_G(model, s),
        log_prob_s(model, s) - log_prob_s(model, s, n_nodes=64),
        rtol=0,
        atol=1e-12,
    )


# ----- quadrature check --------------------------------------------------------------------


def test_quadrature_check_of_ordinary_models():
    s = _starts(np.random.default_rng(19), 60)
    for family in FAMILIES:
        model = _model(family)
        check = quadrature_check(model, s)
        assert check["n_starts"] == 60
        # The verdict: both rules have converged and no G is above 1.
        assert check["tolerance"] == 1e-6 and check["n_log_G_above_tolerance"] == 0
        assert check["log_p_s_converged"] is True and check["log_G_converged"] is True
        assert check["log_G_at_most_zero"] is True and check["ok"] is True
        assert 0.0 <= check["log_G_mean_change"] <= check["log_G_max_change"] < 1e-9
        if family == "CYL":
            assert 0.0 <= check["log_p_s_mean_change"] <= check["log_p_s_max_change"] < 1e-9
        else:
            # A closed form has no nodes to double.
            assert check["log_p_s_max_change"] is None and check["log_p_s_mean_change"] is None
    # The numbers are the changes of the public functions.
    model = _model("CYL")
    change = np.abs(log_prob_s(model, s, n_nodes=1440) - log_prob_s(model, s))
    check = quadrature_check(model, s)
    assert check["log_p_s_max_change"] == pytest.approx(change.max(), abs=1e-15)
    change = np.abs(log_G(model, s, n_panel=360) - log_G(model, s))
    assert check["log_G_max_change"] == pytest.approx(change.max(), abs=1e-15)
    assert check["log_G_mean_change"] == pytest.approx(change.mean(), abs=1e-15)


def test_quadrature_check_flags_rules_that_have_not_converged():
    rng = np.random.default_rng(20)
    s = _starts(rng, 40)
    # Few nodes: the check reports the size of the error.
    coarse = replace(ScoringControls(), theta_nodes=8, panel_nodes=3)
    check = quadrature_check(_model("CYL"), s, controls=coarse)
    assert check["log_p_s_max_change"] > 1e-4 and check["log_G_max_change"] > 1e-4
    assert check["log_p_s_converged"] is False and check["log_G_converged"] is False
    assert check["ok"] is False
    # The tolerance of the controls decides.
    loose = replace(coarse, quadrature_check_tolerance=10.0)
    check = quadrature_check(_model("CYL"), s, controls=loose)
    assert check["tolerance"] == 10.0 and check["log_p_s_converged"] and check["log_G_converged"]
    # A CYL model whose start depends on the direction far more strongly than the
    # equally spaced nodes can follow: p(s) from the nodes is wrong, and the check says so.
    extreme = CYL(
        np.array([1.0]),
        np.array([[52.0, 34.0, 2.6]]),
        np.array([[[40.0, 0.0], [0.0, 30.0], [0.0, 0.0]]]),
        np.diag([0.01, 0.01, 0.3])[None],
        np.array([0.3]),
        np.array([2.0]),
    )
    ring = np.array([52.0, 34.0]) + np.array([40.0, 30.0]) * np.column_stack(
        [np.cos(np.linspace(0.1, 1.2, 8)), np.sin(np.linspace(0.1, 1.2, 8))]
    )
    check = quadrature_check(extreme, ring)
    assert check["log_p_s_max_change"] > 0.01
    assert check["log_p_s_converged"] is False and check["ok"] is False
    # A GMM4 component that puts the end point within 2 cm of start + (12, 5): from
    # 13 m away this is a peak of 0.002 rad, far narrower than the node spacing. G comes
    # out above 1 for some starts, and the check reports a large change.
    cov = np.empty((1, 4, 4))
    cov[0, :2, :2] = cov[0, :2, 2:] = cov[0, 2:, :2] = np.diag([300.0, 200.0])
    cov[0, 2:, 2:] = cov[0, :2, :2] + 0.02**2 * np.eye(2)
    tight = GMM4(np.array([1.0]), np.array([[50.0, 34.0, 62.0, 39.0]]), cov)
    inner = np.column_stack([rng.uniform(20.0, 80.0, 30), rng.uniform(10.0, 58.0, 30)])
    check = quadrature_check(tight, inner)
    assert check["log_p_s_max_change"] is None and check["log_G_max_change"] > 0.1
    above = int((log_G(tight, inner) > 1e-9).sum())
    assert above > 0 and check["n_log_G_above_tolerance"] == above
    # A closed form of p(s) passes its test; the other two fail.
    assert check["log_p_s_converged"] is True and check["log_G_converged"] is False
    assert check["log_G_at_most_zero"] is False and check["ok"] is False
    # Lengths known to 1 mm (sd 0.001 of the log length): the feasible length mass
    # H(s, theta) is a step in the direction where R_max crosses that length.
    sharp = IND(
        np.array([1.0]),
        np.array([[50.0, 34.0, 3.0]]),
        np.diag([300.0, 200.0, 1e-6])[None],
        np.array([0.5]),
        np.array([1.0]),
    )
    check = quadrature_check(sharp, inner)
    assert check["log_G_max_change"] > 1e-6
    assert check["log_G_converged"] is False and check["ok"] is False


def test_quadrature_check_judges_the_values_of_log_g_that_it_is_given():
    model = _model("HIER")
    s = _starts(np.random.default_rng(23), 30)
    fine = quadrature_check(model, s, log_g=np.array([-0.5, -1e-3, 0.0, 5e-10]))
    assert fine["ok"] is True and fine["n_log_G_above_tolerance"] == 0
    # Two of these values say G > 1: the rules have converged on the sample, the
    # verdict is still no.
    check = quadrature_check(model, s, log_g=np.array([-0.5, 2e-9, 0.3, -np.inf]))
    assert check["n_log_G_above_tolerance"] == 2
    assert check["log_G_converged"] is True and check["log_p_s_converged"] is True
    assert check["log_G_at_most_zero"] is False and check["ok"] is False
    assert check["log_G_max_change"] == fine["log_G_max_change"]


# ----- passes outside the feasible set -----------------------------------------------------


@pytest.mark.parametrize("family", FAMILIES)
def test_columns_of_passes_outside_the_feasible_set(family):
    model = _model(family)
    is_gmm4 = family == "GMM4"
    log_p = np.log(0.8)
    # Row 0: feasible. Row 1: start off the pitch. Row 2: shorter than 1 m. Row 3: ends
    # off the pitch, in a direction with feasible lengths. Row 4: no feasible length in
    # this direction (the border is 0.5 m away). Row 5: start on the border, outward.
    z = np.array(
        [
            [50.0, 30.0, np.log(12.0)],
            [-0.5, 30.0, np.log(5.0)],
            [50.0, 30.0, np.log(0.5)],
            [50.0, 30.0, np.log(80.0)],
            [104.5, 30.0, np.log(3.0)],
            [60.0, 68.0, np.log(2.0)],
        ]
    )
    theta = np.array([0.5, 0.0, 0.5, 0.0, 0.0, 1.0])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        table = score_passes(model, z, theta, p_feasible=0.8)
    np.testing.assert_array_equal(table["feasible"], [True, False, False, False, False, False])

    # The raw columns are never changed.
    s = z[:, :2]
    np.testing.assert_allclose(table["J"], model.log_prob(z, theta), rtol=0, atol=1e-12)
    np.testing.assert_allclose(table["A"], log_prob_s(model, s), rtol=0, atol=1e-12)
    np.testing.assert_array_equal(table["log_G"], log_G(model, s))
    assert table["log_G"][1] == -np.inf and np.all(np.isfinite(table["log_G"][[0, 2, 3, 4, 5]]))

    # Feasible row: the formulas.
    assert table["J_B"][0] == pytest.approx(table["J"][0] - log_p, abs=1e-12)
    assert table["F_B"][0] == pytest.approx(table["F"][0] - table["log_G"][0], abs=1e-12)
    # Start off the pitch: no such start, and no forecast from it.
    assert table["A_B"][1] == -np.inf and table["J_B"][1] == -np.inf
    assert np.isnan(table["F_B"][1])
    # Start on the pitch, pass not feasible: the start part by the formula, and the
    # forecast gives the pass probability 0.
    rows = [2, 3, 4, 5]
    np.testing.assert_allclose(
        table["A_B"][rows], (table["A"] + table["log_G"] - log_p)[rows], rtol=0, atol=1e-12
    )
    np.testing.assert_array_equal(table["J_B"][rows], -np.inf)
    np.testing.assert_array_equal(table["F_B"][rows], -np.inf)
    if is_gmm4:
        return
    assert np.isnan(table["D_B"][1]) and np.isnan(table["L_B"][1])
    assert np.all(np.isfinite(table["log_H"][[0, 2, 3]]))
    np.testing.assert_array_equal(table["log_H"][[4, 5]], -np.inf)
    # A direction with feasible lengths: the direction part by the formula, the length
    # part has probability 0.
    with np.errstate(invalid="ignore"):
        formula = table["D"] + table["log_H"] - table["log_G"]
    np.testing.assert_allclose(table["D_B"][[0, 2, 3]], formula[[0, 2, 3]], rtol=0, atol=1e-12)
    np.testing.assert_array_equal(table["L_B"][[2, 3]], -np.inf)
    # A direction without feasible lengths has probability 0, and no length part.
    np.testing.assert_array_equal(table["D_B"][[4, 5]], -np.inf)
    assert np.all(np.isnan(table["L_B"][[4, 5]]))
    # The non-finite values are counted, not hidden.
    counts = summarize_scores(table)["non_finite"]
    assert counts["J"] == 0 and counts["feasible"] == 0
    assert counts["J_B"] == 5 and counts["F_B"] == 5 and counts["A_B"] == 1
    assert counts["D_B"] == 3 and counts["L_B"] == 5
    assert summarize_scores(table)["mean"]["feasible"] == pytest.approx(1.0 / 6.0)


@pytest.mark.parametrize("family", FAMILIES)
def test_the_tolerance_decides_at_the_border_and_feasible_rows_keep_the_formulas(family):
    model = _model(family)
    # exp(log(55)) is 55 + 7e-15: this pass ends on the border x = 105 up to rounding.
    z = np.array([[50.0, 30.0, np.log(55.0)]])
    theta = np.array([0.0])
    assert not is_feasible(z[:, :2], z[:, 2], theta)[0]
    table = score_passes(model, z, theta, p_feasible=0.8)
    assert table["feasible"][0]
    assert all(np.isfinite(values[0]) for values in table.values())
    strict = replace(ScoringControls(), feasible_tolerance_m=0.0)
    table = score_passes(model, z, theta, p_feasible=0.8, controls=strict)
    assert not table["feasible"][0] and table["F_B"][0] == -np.inf and table["J_B"][0] == -np.inf
    # Without P(F) the two columns that need it are NaN in every row.
    table = score_passes(model, np.array([[-1.0, 5.0, 1.0]]), np.array([0.0]))
    assert np.isnan(table["J_B"][0]) and np.isnan(table["A_B"][0])


# ----- the kernel as a public interface ----------------------------------------------------


@pytest.mark.parametrize("family", FAMILIES)
def test_public_ray_kernel(family):
    model = _model(family)
    rng = np.random.default_rng(21)
    s = scoring.check_starts(_starts(rng, 9).tolist())
    theta = rng.uniform(-np.pi, np.pi, (9, 4))
    radii = np.exp(rng.uniform(0.2, 4.0, (9, 4, 3)))
    matrix = rng.dirichlet(np.ones(model.K), size=9)
    kernel = scoring.ray_kernel(model)
    assert isinstance(kernel, scoring.EndPointRays if family == "GMM4" else scoring.LengthRays)
    assert kernel.K == model.K and kernel.closed_form_start == (family != "CYL")
    for weights in (None, matrix):
        log_w = scoring.log_mixture_weights(model, weights, 9)
        assert log_w.shape == ((model.K,) if weights is None else (9, model.K))
        rows = scoring.weight_rows(log_w, 2, 7)
        log_scale, density, mass = kernel.block(s[2:7], theta[2:7], radii[2:7], rows)
        # Q = exp(log_scale) mass, and p(s, theta) = exp(log_scale) density.
        np.testing.assert_allclose(
            np.exp(log_scale)[:, None, None] * mass,
            ray_mass(model, s, theta, radii, weights)[2:7],
            rtol=1e-12,
            atol=0,
        )
        if family == "GMM4":
            assert density is None
        else:
            used = None if weights is None else weights[2:7]
            expected = np.column_stack(
                [model.log_prob_s_theta(s[2:7], theta[2:7, t], used) for t in range(4)]
            )
            np.testing.assert_allclose(
                log_scale[:, None] + np.log(density), expected, rtol=0, atol=1e-11
            )
        if kernel.closed_form_start:
            np.testing.assert_allclose(
                kernel.log_start(s[2:7], rows),
                log_prob_s(model, s, weights)[2:7],
                rtol=0,
                atol=1e-12,
            )
            np.testing.assert_array_equal(log_scale, kernel.log_start(s[2:7], rows))
    with pytest.raises(ValueError, match="weights"):
        scoring.log_mixture_weights(model, matrix[:4], 9)
    with pytest.raises(ValueError, match="expected s"):
        scoring.check_starts(np.zeros((3, 3)))


def test_map_chunks_and_first_names():
    calls = scoring.map_chunks(lambda a, b: (a, b), 10, 4, 1)
    assert calls == [(0, 4), (4, 8), (8, 10)]
    assert scoring.map_chunks(lambda a, b: (a, b), 10, 4, 3) == calls
    assert scoring.map_chunks(lambda a, b: (a, b), 0, 4, 2) == []
    # The first, private names of this interface still work.
    assert scoring._rays is scoring.ray_kernel and scoring._map_chunks is scoring.map_chunks
    assert scoring._log_weights is scoring.log_mixture_weights
    assert scoring._rows is scoring.weight_rows and scoring._starts is scoring.check_starts
    assert scoring._LengthRays is scoring.LengthRays
    assert scoring._EndPointRays is scoring.EndPointRays
    kernel = scoring.ray_kernel(_model("IND"))
    s = np.array([[50.0, 30.0]])
    log_w = scoring.log_mixture_weights(_model("IND"), None, 1)
    theta = np.array([[0.3, 1.0]])
    radii = np.full((1, 2, 1), 9.0)
    direction = kernel.direction_terms(theta)
    old_call = kernel.block(s, theta, radii, log_w, direction)
    new_call = kernel.block(s, theta, radii, log_w)
    for first, second in zip(old_call, new_call, strict=True):
        np.testing.assert_array_equal(first, second)


# ----- nested families ---------------------------------------------------------------------


def test_hier_with_one_child_equals_ind():
    rng = np.random.default_rng(16)
    parts = random_parts(rng, 5, spread=1.5)
    ind = IND(parts["weights"], parts["alpha"], parts["cov"], parts["mu"], parts["kappa"])
    hier = HIER(
        parts["weights"],
        parts["alpha"],
        parts["cov"],
        np.ones((5, 1)),
        parts["mu"][:, None],
        parts["kappa"][:, None],
    )
    z, theta = _passes(rng, 200)
    expected = score_passes(ind, z, theta, p_feasible=0.7)
    got = score_passes(hier, z, theta, p_feasible=0.7)
    for name in expected:
        np.testing.assert_allclose(got[name], expected[name], rtol=0, atol=1e-10, err_msg=name)


def test_cyl_without_regression_equals_ind():
    rng = np.random.default_rng(17)
    parts = random_parts(rng, 5, spread=1.5)
    ind = IND(parts["weights"], parts["alpha"], parts["cov"], parts["mu"], parts["kappa"])
    cyl = CYL(**{**parts, "B": np.zeros((5, 3, 2))})
    z, theta = _passes(rng, 200)
    # CYL takes p(s) from the angle nodes and IND from the closed form.
    expected = score_passes(ind, z, theta, p_feasible=0.7)
    got = score_passes(cyl, z, theta, p_feasible=0.7)
    for name in expected:
        np.testing.assert_allclose(got[name], expected[name], rtol=0, atol=1e-10, err_msg=name)
    np.testing.assert_allclose(p_feasible_grid(cyl, cell=4.0), p_feasible_grid(ind, cell=4.0))
