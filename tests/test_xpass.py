"""Tests of the completion probability by Bayes' rule (SPEC 7.3) and of p(s, theta)."""

import inspect
import warnings

import numpy as np
import pytest

from cylmix.decision import xpass
from cylmix.models import GMM4, IND
from cylmix.models.gmm4 import _log_ray_moment
from model_helpers import random_cyl, random_gmm4, random_hier, random_ind, random_parts

# Overlapping classes: the completed and the failed model of a pair lie on the same area.
MAKERS = {
    "IND": lambda rng, k: random_ind(rng, k, spread=0.6),
    "CYL": lambda rng, k: random_cyl(rng, k, spread=0.6),
    "HIER": lambda rng, k: random_hier(rng, k, spread=0.6),
    "GMM4": lambda rng, k: random_gmm4(rng, k, spread=6.0, pass_scale=5.0),
}
FAMILIES = sorted(MAKERS)
PRIOR = 0.7
# Range of ell for the numerical integrals: r from 2e-9 m to 7e10 m. Below it the mass is
# of the order r^2, above it every model here has a density of 0.
ELL_RANGE = (-20.0, 25.0)


def ell_rule(width: float = 0.02, nodes: int = 16) -> tuple[np.ndarray, np.ndarray]:
    """Composite Gauss-Legendre rule on ``ELL_RANGE``: nodes and weights.

    Panels of 0.02 are narrower than the length law of every model in this file: a GMM4
    pass of 300 m with a spread of 2 m along the ray has a spread of 0.007 in ell.
    """
    x, w = np.polynomial.legendre.leggauss(nodes)
    edges = np.linspace(*ELL_RANGE, round((ELL_RANGE[1] - ELL_RANGE[0]) / width) + 1)
    half = 0.5 * np.diff(edges)[:, None]
    return (edges[:-1, None] + half * (x + 1.0)).ravel(), (half * w).ravel()


def on_all_lengths(s: np.ndarray, theta: np.ndarray, ell: np.ndarray) -> tuple[np.ndarray, ...]:
    """Every start and direction with every length: z (P M, 3) and theta (P M,)."""
    z = np.column_stack([np.repeat(s, ell.size, axis=0), np.tile(ell, s.shape[0])])
    return z, np.repeat(theta, ell.size)


def sample_points(model, rng: np.random.Generator, n: int = 10) -> tuple[np.ndarray, np.ndarray]:
    """Starts and directions: draws of the model, uniform pitch points, border points and
    one start off the pitch."""
    z, theta, _ = model.sample(n, rng)
    border = np.array(
        [
            [0.0, 0.0],
            [105.0, 68.0],
            [1e-9, 34.0],
            [52.5, 68.0 - 1e-7],
            [104.999, 0.001],
            [0.0, 67.5],
            [105.0, 20.0],
            [60.0, 0.0],
            [130.0, -20.0],
        ]
    )
    s = np.vstack([z[:, :2], rng.uniform([0.0, 0.0], [105.0, 68.0], size=(n, 2)), border])
    theta = np.concatenate([theta, rng.uniform(-np.pi, np.pi, size=n + border.shape[0])])
    return s, theta


# ----- p(s, theta) is the integral of p(s, ell, theta) over ell ----------------------------


@pytest.mark.parametrize("family", FAMILIES)
def test_start_direction_density_is_the_integral_over_the_length(family):
    rng = np.random.default_rng(601)
    ell, weights = ell_rule()
    worst = 0.0
    for k in (1, 4):
        model = MAKERS[family](rng, k)
        s, theta = sample_points(model, rng)
        z, angle = on_all_lengths(s, theta, ell)
        log_joint = model.log_prob(z, angle).reshape(s.shape[0], ell.size)
        top = log_joint.max(axis=1)
        integral = top + np.log(np.exp(log_joint - top[:, None]) @ weights)
        closed = model.log_prob_s_theta(s, theta)
        assert np.all(np.isfinite(closed))
        worst = max(worst, float(np.abs(closed - integral).max()))
    # A gap of 1e-8 in the logarithm is a relative gap of 1e-8 in the density.
    assert worst < 1e-8


def test_gmm4_ray_moment_matches_its_integral_on_both_sides_of_the_switch():
    # g(beta) = integral_0^inf y exp(-(y - beta)^2 / 2) dy. For beta <= 0 the factor
    # exp(-beta^2 / 2) is taken out of both sides, so the test also holds where g underflows.
    # The two forms for beta < 0 change at beta = -4.
    x, w = np.polynomial.legendre.leggauss(40)
    for beta in (-1e3, -60.0, -9.0, -4.0 - 1e-9, -4.0, -3.0, -0.5, -1e-9, 0.0, 0.7, 6.0, 30.0):
        upper = beta + 40.0 if beta > 0.0 else min(40.0, 45.0 / max(-beta, 1e-300))
        edges = np.linspace(0.0, upper, 401)
        half = 0.5 * np.diff(edges)[:, None]
        y = edges[:-1, None] + half * (x + 1.0)
        got = _log_ray_moment(np.array([beta]))[0]
        if beta > 0.0:
            log_term = -0.5 * (y - beta) ** 2
        else:
            log_term = -0.5 * y * y + beta * y
            got += 0.5 * beta * beta
        reference = np.log((half * w * y * np.exp(log_term)).sum())
        # Adding beta^2 / 2 back costs the rounding of a number of that size.
        tolerance = 5e-13 + 4.0 * np.finfo(float).eps * 0.5 * beta * beta
        assert got == pytest.approx(reference, abs=tolerance), beta


def test_gmm4_start_direction_density_has_no_nan_in_the_far_tail():
    model = random_gmm4(np.random.default_rng(602), 3)
    s = np.array([[1e3, 1e3], [1e6, -1e6], [1e150, 0.0], [1e200, 1e200], [1e308, -1e308]])
    theta = np.array([0.3, 1.0, -2.0, 3.0, 0.1])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        far = model.log_prob_s_theta(s, theta)
        # A direction that points away from every component: the mass on the ray is the
        # tail of a Gaussian in r, about exp(-t^2 / 2) / t^2.
        away = model.log_prob_s_theta(np.array([[400.0, 300.0]]), np.array([0.6]))
        broken = model.log_prob_s_theta(
            np.array([[np.nan, 1.0], [1.0, np.inf], [50.0, 30.0]]), np.array([0.3, 1.0, np.inf])
        )
    assert not np.isnan(far).any()
    assert np.all(far[:2] < -1e4) and np.isfinite(far[:2]).all()
    assert np.all(np.isneginf(far[3:]))
    assert np.isfinite(away[0]) and away[0] < -100.0
    assert np.isnan(broken).all()


def test_gmm4_start_direction_density_takes_a_weight_override_and_checks_shapes():
    rng = np.random.default_rng(603)
    model = random_gmm4(rng, 3)
    z, theta, _ = model.sample(5000, rng)
    s = z[:, :2]
    one = GMM4(np.ones(1), model.means[1:2], model.cov[1:2])
    np.testing.assert_allclose(
        model.log_prob_s_theta(s, theta, weights=np.array([0.0, 1.0, 0.0])),
        one.log_prob_s_theta(s, theta),
        rtol=0,
        atol=1e-12,
    )
    # The rows are computed in blocks of 4096: a row gives the same value on its own, up to
    # the rounding of a matrix product of another size.
    np.testing.assert_allclose(
        model.log_prob_s_theta(s, theta)[4090:4100],
        model.log_prob_s_theta(s[4090:4100], theta[4090:4100]),
        rtol=0,
        atol=1e-12,
    )
    with pytest.raises(ValueError, match="expected s"):
        model.log_prob_s_theta(z, theta)
    with pytest.raises(ValueError, match="expected s"):
        model.log_prob_s_theta(s, theta[:-1])


# ----- Bayes' rule -------------------------------------------------------------------------


def class_pair(family: str, seed: int, k: int = 3):
    rng = np.random.default_rng(seed)
    return MAKERS[family](rng, k), MAKERS[family](rng, k), rng


def draws(completed, failed, rng: np.random.Generator, n: int, prior: float = PRIOR):
    """n passes: a pass is completed with probability ``prior`` and comes from its class model."""
    y = rng.random(n) < prior
    z1, theta1, _ = completed.sample(n, rng)
    z0, theta0, _ = failed.sample(n, rng)
    return np.where(y[:, None], z1, z0), np.where(y, theta1, theta0), y


@pytest.mark.parametrize("family", FAMILIES)
def test_probability_is_the_ratio_of_bayes_rule(family):
    completed, failed, rng = class_pair(family, 611)
    z, theta, _ = draws(completed, failed, rng, 400)
    s = z[:, :2]
    densities = {
        "full": (np.exp(completed.log_prob(z, theta)), np.exp(failed.log_prob(z, theta)), z),
        "prepass": (
            np.exp(completed.log_prob_s_theta(s, theta)),
            np.exp(failed.log_prob_s_theta(s, theta)),
            s,
        ),
    }
    for kind, (p1, p0, x) in densities.items():
        assert p1.min() > 0.0 and p0.min() > 0.0
        ratio = PRIOR * p1 / (PRIOR * p1 + (1.0 - PRIOR) * p0)
        outside = (ratio < xpass.P_FLOOR) | (ratio > xpass.P_CEILING)
        clipped = np.clip(ratio, xpass.P_FLOOR, xpass.P_CEILING)
        forecast = xpass.completion_probability(completed, failed, PRIOR, x, theta, input=kind)
        np.testing.assert_allclose(forecast.probability, clipped, rtol=1e-11, atol=1e-13)
        np.testing.assert_allclose(
            forecast.log_odds, np.log(PRIOR * p1) - np.log((1.0 - PRIOR) * p0), rtol=0, atol=1e-10
        )
        assert forecast.n_clipped == outside.sum() and forecast.n_nonfinite == 0
        np.testing.assert_array_equal(
            forecast.log_odds, xpass.log_odds(completed, failed, PRIOR, x, theta, input=kind)
        )
        # The classes change places: the prior and the densities swap, and P becomes 1 - P.
        swapped = xpass.completion_probability(failed, completed, 1.0 - PRIOR, x, theta, input=kind)
        np.testing.assert_allclose(swapped.probability, 1.0 - clipped, rtol=1e-11, atol=1e-13)
        np.testing.assert_allclose(swapped.log_odds, -forecast.log_odds, rtol=0, atol=1e-12)
        # The same density for both classes: the pass says nothing, P is the prior.
        same = xpass.completion_probability(completed, completed, PRIOR, x, theta, input=kind)
        np.testing.assert_allclose(same.probability, PRIOR, rtol=0, atol=1e-15)


def test_named_functions_agree_with_the_switch_and_bad_arguments_raise():
    completed, failed, rng = class_pair("CYL", 612)
    z, theta, _ = draws(completed, failed, rng, 50)
    s = z[:, :2]
    np.testing.assert_array_equal(
        xpass.log_odds_full(completed, failed, PRIOR, z, theta),
        xpass.log_odds(completed, failed, PRIOR, z, theta, input="full"),
    )
    np.testing.assert_array_equal(
        xpass.log_odds_prepass(completed, failed, PRIOR, s, theta),
        xpass.log_odds(completed, failed, PRIOR, s, theta, input="prepass"),
    )
    assert xpass.log_prior_odds(PRIOR) == pytest.approx(np.log(PRIOR / (1.0 - PRIOR)), abs=1e-15)
    with pytest.raises(ValueError, match="unknown input"):
        xpass.log_odds(completed, failed, PRIOR, z, theta, input="start")
    with pytest.raises(ValueError, match="expected z"):
        xpass.log_odds(completed, failed, PRIOR, s, theta, input="full")
    with pytest.raises(ValueError, match="theta"):
        xpass.log_odds_full(completed, failed, PRIOR, z, theta[:-1])
    for prior in (0.0, 1.0, -0.2, 1.5, float("nan")):
        with pytest.raises(ValueError, match="prior"):
            xpass.log_odds_full(completed, failed, prior, z, theta)


@pytest.mark.parametrize("family", ["IND", "GMM4"])
def test_true_class_models_give_a_calibrated_forecast(family):
    completed, failed, rng = class_pair(family, 613)
    n, n_bins = 40_000, 10
    z, theta, y = draws(completed, failed, rng, n)
    for kind, x in (("full", z), ("prepass", z[:, :2])):
        p = xpass.completion_probability(completed, failed, PRIOR, x, theta, input=kind).probability
        # The forecast must use the pass: a constant P = prior would pass the checks below.
        assert p.std() > 0.1
        # E[P] = pi_1, and the standard error of the mean is at most 0.5 / sqrt(n) = 0.0025.
        assert abs(p.mean() - PRIOR) < 0.01
        assert abs(y.mean() - PRIOR) < 0.01
        # Reliability: in a group of passes with a similar P, the completed share is P.
        order = np.argsort(p, kind="stable")
        for rows in np.array_split(order, n_bins):
            share, mean_p = y[rows].mean(), p[rows].mean()
            standard_error = np.sqrt(max(mean_p * (1.0 - mean_p), 1e-4) / rows.size)
            assert abs(share - mean_p) < 4.5 * standard_error, (kind, mean_p, share)


# ----- clip --------------------------------------------------------------------------------


def test_extreme_log_odds_give_finite_clipped_probabilities():
    d = np.array([-800.0, 800.0, 0.0, -27.6, 27.6, -30.0, 30.0, -np.inf, np.inf, np.nan])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        forecast = xpass.probability_from_log_odds(d)
    p = forecast.probability
    assert np.isfinite(p[:9]).all() and np.isnan(p[9])
    # log(1e-12) = -27.63: the odds of 27.6 are inside the clip range, those of 30 are not.
    np.testing.assert_array_equal(p[[0, 5, 7]], 1e-12)
    np.testing.assert_array_equal(p[[1, 6, 8]], 1.0 - 1e-12)
    assert p[2] == 0.5
    assert 1e-12 < p[3] < 1.1e-12 and 1.0 - 1.1e-12 < p[4] < 1.0 - 1e-12
    assert forecast.n_clipped == 6
    assert forecast.n_nonfinite == 3
    assert np.all((p[:9] >= xpass.P_FLOOR) & (p[:9] <= xpass.P_CEILING))
    np.testing.assert_array_equal(forecast.log_odds, d)
    # The logarithms of the log-loss are finite for every clipped probability.
    assert np.isfinite(np.log(p[:9])).all() and np.isfinite(np.log1p(-p[:9])).all()


def test_separated_classes_are_clipped_and_counted():
    rng = np.random.default_rng(621)
    completed = random_ind(rng, 2, spread=0.2)
    parts = random_parts(rng, 2, spread=0.2)
    # The failed class lies 3 km away: each pass is certain, with log-odds far beyond 800.
    far_centers = parts["alpha"] + np.array([3000.0, 0.0, 0.0])
    failed = IND(parts["weights"], far_centers, parts["cov"], parts["mu"], parts["kappa"])
    z1, theta1, _ = completed.sample(30, rng)
    z0, theta0, _ = failed.sample(20, rng)
    z, theta = np.vstack([z1, z0]), np.concatenate([theta1, theta0])
    for kind, x in (("full", z), ("prepass", z[:, :2])):
        forecast = xpass.completion_probability(completed, failed, 0.5, x, theta, input=kind)
        assert np.all(np.abs(forecast.log_odds) > 800.0)
        np.testing.assert_array_equal(forecast.probability[:30], 1.0 - 1e-12)
        np.testing.assert_array_equal(forecast.probability[30:], 1e-12)
        assert forecast.n_clipped == 50
    # A pass where both class densities are 0 has no log-odds: NaN, counted, not clipped.
    nowhere = np.array([[1e200, 1e200, 2.0]])
    lost = xpass.completion_probability(completed, failed, 0.5, nowhere, np.zeros(1), input="full")
    assert np.isnan(lost.probability[0]) and lost.n_nonfinite == 1 and lost.n_clipped == 0


# ----- the pre-pass input ------------------------------------------------------------------


def test_prepass_function_has_no_argument_for_the_length():
    names = list(inspect.signature(xpass.log_odds_prepass).parameters)
    assert names == ["model_completed", "model_failed", "prior_completed", "s", "theta"]
    completed, failed, rng = class_pair("HIER", 631)
    z, theta, _ = draws(completed, failed, rng, 20)
    # An array that still holds the length is refused, by the function and by the switch.
    with pytest.raises(ValueError, match=r"expected s \(N, 2\)"):
        xpass.log_odds_prepass(completed, failed, PRIOR, z, theta)
    with pytest.raises(ValueError, match=r"expected s \(N, 2\)"):
        xpass.completion_probability(completed, failed, PRIOR, z, theta, input="prepass")


@pytest.mark.parametrize("family", FAMILIES)
def test_prepass_forecast_does_not_depend_on_the_length(family):
    completed, failed, rng = class_pair(family, 632)
    z, theta, _ = draws(completed, failed, rng, 200)
    other = z.copy()
    other[:, 2] = rng.normal(2.0, 1.5, size=z.shape[0])
    first = xpass.completion_probability(completed, failed, PRIOR, z[:, :2], theta, input="prepass")
    second = xpass.completion_probability(
        completed, failed, PRIOR, other[:, :2], theta, input="prepass"
    )
    np.testing.assert_array_equal(first.probability, second.probability)
    # The full input does read the length.
    full = xpass.log_odds_full(completed, failed, PRIOR, z, theta)
    assert np.abs(full - xpass.log_odds_full(completed, failed, PRIOR, other, theta)).max() > 0.1


@pytest.mark.parametrize("family", FAMILIES)
def test_prepass_forecast_is_the_full_forecast_averaged_over_the_length(family):
    # P(complete | s, theta) = E[P(complete | s, ell, theta) | s, theta], and the law of
    # ell given (s, theta) is the mixture of the two classes:
    # integral P_full(s, ell, theta) p(s, ell, theta) d ell / p(s, theta),
    # p = pi_1 p_1 + pi_0 p_0.
    completed, failed, rng = class_pair(family, 633, k=2)
    z, theta, _ = draws(completed, failed, rng, 12)
    s = z[:, :2]
    ell, weights = ell_rule()
    grid, angle = on_all_lengths(s, theta, ell)
    p_full = xpass.completion_probability(
        completed, failed, PRIOR, grid, angle, input="full"
    ).probability.reshape(s.shape[0], ell.size)
    joint = PRIOR * np.exp(completed.log_prob(grid, angle)) + (1.0 - PRIOR) * np.exp(
        failed.log_prob(grid, angle)
    )
    joint = joint.reshape(s.shape[0], ell.size)
    averaged = ((p_full * joint) @ weights) / (joint @ weights)
    prepass = xpass.completion_probability(completed, failed, PRIOR, s, theta, input="prepass")
    np.testing.assert_allclose(prepass.probability, averaged, rtol=1e-8, atol=0)


# ----- files -------------------------------------------------------------------------------


def test_class_models_are_read_from_their_two_files(tmp_path):
    completed, failed, rng = class_pair("CYL", 641)
    completed_file, failed_file = xpass.class_model_paths("CYL-3", tmp_path)
    assert completed_file.name == "CYL-3__completed.json"
    assert failed_file.name == "CYL-3__failed.json"
    completed_file.write_text(completed.to_json())
    failed_file.write_text(failed.to_json())
    pair = xpass.load_class_models("CYL-3", tmp_path)
    assert pair.name == "CYL-3"
    z, theta, _ = draws(completed, failed, rng, 30)
    np.testing.assert_array_equal(
        xpass.log_odds_full(pair.completed, pair.failed, PRIOR, z, theta),
        xpass.log_odds_full(completed, failed, PRIOR, z, theta),
    )
    # SPEC 7.3: the two classes have the same family and the same K.
    failed_file.write_text(random_cyl(rng, 4).to_json())
    with pytest.raises(ValueError, match="differ"):
        xpass.load_class_models("CYL-3", tmp_path)
    failed_file.write_text(random_ind(rng, 3).to_json())
    with pytest.raises(ValueError, match="differ"):
        xpass.load_class_models("CYL-3", tmp_path)
    with pytest.raises(FileNotFoundError):
        xpass.load_class_models("IND-6", tmp_path)
