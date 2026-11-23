"""Log-densities and the von Mises concentration functions against independent references."""

import warnings

import numpy as np
import pytest
from scipy import integrate, special, stats

import cylmix.distributions as distributions
from cylmix.distributions import (
    best_fisher,
    cholesky_whitening,
    gaussian_logpdf,
    inverse_mean_resultant_length,
    log_i0,
    log_ive0,
    mean_resultant_length,
    vonmises_logpdf,
)


def test_vonmises_logpdf_matches_scipy_over_the_kappa_range():
    kappa = np.logspace(-6, 3, 46)[:, None, None]
    mu = np.array([-3.0, -0.4, 0.0, 1.3, 3.1])[None, :, None]
    theta = np.linspace(-np.pi, np.pi, 181)[None, None, :]
    ours = vonmises_logpdf(theta, mu, kappa)
    reference = stats.vonmises.logpdf(theta, kappa, loc=mu)
    assert ours.shape == (46, 5, 181)
    np.testing.assert_allclose(ours, reference, rtol=0, atol=1e-10)


def test_vonmises_logpdf_is_periodic_for_any_real_angle():
    kappa = np.array([1e-6, 0.5, 30.0, 1e3])[:, None]
    theta = np.linspace(-np.pi, np.pi, 41)[None, :]
    base = vonmises_logpdf(theta, 0.7, kappa)
    for turns in (-3, 1, 5):
        shifted = vonmises_logpdf(theta + 2.0 * np.pi * turns, 0.7, kappa)
        np.testing.assert_allclose(shifted, base, rtol=0, atol=1e-10)


@pytest.mark.parametrize("kappa", [1e-6, 0.3, 4.0, 60.0, 1e3])
def test_vonmises_density_integrates_to_one(kappa):
    total, _ = integrate.quad(
        lambda t: np.exp(vonmises_logpdf(t, 0.4, kappa)), 0.4 - np.pi, 0.4 + np.pi, points=[0.4]
    )
    assert total == pytest.approx(1.0, abs=1e-9)


def test_log_i0_matches_the_unscaled_bessel_function_and_stays_finite():
    kappa = np.logspace(-6, 2.5, 60)
    np.testing.assert_allclose(log_i0(kappa), np.log(special.i0(kappa)), rtol=0, atol=1e-12)
    assert np.isfinite(log_i0(1e3))
    assert log_i0(0.0) == 0.0


def test_log_i0_and_the_density_stay_finite_and_accurate_for_a_very_large_kappa():
    # scipy's scaled Bessel function is NaN from about 1e9, so the expansion takes over.
    assert np.isnan(special.ive(0, 2e9))
    kappa = np.array([1.5e8, 1e9, 2e9, 1e12, 1e15, 1e300])
    scaled = log_ive0(kappa)
    assert np.all(np.isfinite(scaled))
    # Leading terms: I0(k) exp(-k) = (1 + 1 / (8 k)) / sqrt(2 pi k), next term 9 / (128 k^2).
    leading = -0.5 * np.log(2.0 * np.pi * kappa) + np.log1p(1.0 / (8.0 * kappa))
    np.testing.assert_allclose(scaled, leading, rtol=1e-15, atol=1e-14)
    np.testing.assert_allclose(log_i0(kappa), kappa + leading, rtol=1e-15, atol=0)
    # Where scipy still works, both sides of the switch point agree with it.
    around = np.array([5e7, 9.9e7, 1.01e8, 5e8, 1e9])
    np.testing.assert_allclose(log_ive0(around), np.log(special.ive(0, around)), rtol=0, atol=1e-14)
    assert np.all(np.diff(log_ive0(np.array([9.9e7, 1e8, 1.01e8, 1.1e8]))) < 0.0)

    # The density at its mode is sqrt(kappa / (2 pi)) (1 - 1 / (8 kappa)), and far from the
    # mode it is tiny but finite.
    mode = vonmises_logpdf(0.3, 0.3, kappa)
    np.testing.assert_allclose(
        mode,
        0.5 * np.log(kappa / (2.0 * np.pi)) - np.log1p(1.0 / (8.0 * kappa)),
        rtol=1e-15,
        atol=1e-13,
    )
    assert np.all(np.isfinite(vonmises_logpdf(2.0, 0.3, kappa)))
    # A von Mises law with a huge kappa is a normal law with variance 1 / kappa.
    for k in (2e9, 1e12):
        offset = np.array([0.5, 1.0, 3.0]) / np.sqrt(k)
        normal = stats.norm.logpdf(offset, scale=1.0 / np.sqrt(k))
        np.testing.assert_allclose(vonmises_logpdf(offset, 0.0, k), normal, atol=1e-8)
        width = 12.0 / np.sqrt(k)
        total, _ = integrate.quad(
            lambda t, k=k: np.exp(vonmises_logpdf(t, 0.0, k)), -width, width, points=[0.0]
        )
        assert total == pytest.approx(1.0, abs=1e-9)


def test_small_kappa_values_of_log_i0_are_those_of_the_bessel_routine():
    # Below the switch point nothing changes: the same bits as log(ive) + kappa.
    kappa = np.logspace(-6, 7.9, 300)
    np.testing.assert_array_equal(log_i0(kappa), np.log(special.ive(0, kappa)) + kappa)
    np.testing.assert_array_equal(
        vonmises_logpdf(0.0, 0.0, kappa), -np.log(2.0 * np.pi) - np.log(special.ive(0, kappa))
    )


def test_mean_resultant_length_matches_the_bessel_ratio():
    kappa = np.logspace(-3, 2.5, 80)
    reference = special.i1(kappa) / special.i0(kappa)
    np.testing.assert_allclose(mean_resultant_length(kappa), reference, rtol=0, atol=1e-14)


def test_mean_resultant_length_matches_a_direct_integral():
    for kappa in (0.2, 1.0, 7.0, 40.0):
        top, _ = integrate.quad(
            lambda t, k=kappa: np.cos(t) * np.exp(k * (np.cos(t) - 1)), -np.pi, np.pi
        )
        bottom, _ = integrate.quad(lambda t, k=kappa: np.exp(k * (np.cos(t) - 1)), -np.pi, np.pi)
        assert mean_resultant_length(kappa) == pytest.approx(top / bottom, abs=1e-10)


def test_mean_resultant_length_small_and_large_kappa():
    small = np.logspace(-12, -3, 30)
    series = small / 2.0 - small**3 / 16.0
    np.testing.assert_allclose(mean_resultant_length(small), series, rtol=1e-12, atol=0)
    assert mean_resultant_length(0.0) == 0.0

    # The Bessel ratio and the expansion must join without a jump, and A stays below 1.
    around = np.array([9_999.0, 10_000.0, 10_001.0, 1e6, 1e9, 1e12])
    values = mean_resultant_length(around)
    assert np.all(np.diff(values) > 0.0)
    assert np.all(values < 1.0)
    expansion = 1.0 - 1.0 / (2.0 * around) - 1.0 / (8.0 * around**2) - 1.0 / (8.0 * around**3)
    np.testing.assert_allclose(values, expansion, rtol=0, atol=1e-15)


def test_best_fisher_values():
    # Hand values of the three branches: r = 0.2, 0.7 and 0.9.
    expected = [
        2 * 0.2 + 0.2**3 + 5 * 0.2**5 / 6,
        -0.4 + 1.39 * 0.7 + 0.43 / 0.3,
        1.0 / (0.9**3 - 4 * 0.9**2 + 3 * 0.9),
    ]
    np.testing.assert_allclose(best_fisher(np.array([0.2, 0.7, 0.9])), expected, rtol=1e-14)
    # It is only a start value: a few percent from the exact inverse.
    r = np.linspace(0.01, 0.99, 99)
    exact = inverse_mean_resultant_length(r)
    assert np.max(np.abs(best_fisher(r) / exact - 1.0)) < 0.05


def test_inverse_mean_resultant_length_residual_on_a_grid():
    r = np.unique(
        np.concatenate(
            [
                np.logspace(-12, -2, 60),
                np.linspace(0.01, 0.99, 981),
                1.0 - np.logspace(-2, -12, 60),
            ]
        )
    )
    kappa = inverse_mean_resultant_length(r)
    assert np.all(np.isfinite(kappa)) and np.all(kappa > 0.0)
    assert np.max(np.abs(mean_resultant_length(kappa) - r)) < 1e-10
    assert np.all(np.diff(kappa) > 0.0)


def test_inverse_mean_resultant_length_recovers_kappa_over_the_range():
    kappa = np.logspace(-6, 3, 400)
    back = inverse_mean_resultant_length(mean_resultant_length(kappa))
    np.testing.assert_allclose(back, kappa, rtol=1e-9, atol=0)


def test_inverse_mean_resultant_length_shapes_and_edges():
    out = inverse_mean_resultant_length(np.array([[0.0, 0.5], [1.0, 0.25]]))
    assert out.shape == (2, 2)
    assert out[0, 0] == 0.0
    assert np.isinf(out[1, 0])
    assert float(inverse_mean_resultant_length(0.5)) == pytest.approx(out[0, 1], rel=1e-15)
    assert mean_resultant_length(out[1, 1]) == pytest.approx(0.25, abs=1e-12)


def test_inverse_mean_resultant_length_next_to_one_is_finite_and_silent():
    below_one = np.nextafter(1.0, 0.0)
    r = np.array([below_one, 1.0 - 3e-16, 1.0 - 1e-15, 1.0 - 1e-13, 1.0 - 1e-10])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        kappa = inverse_mean_resultant_length(r)
        edges = inverse_mean_resultant_length(np.array([0.0, 1.0, 1.5, -0.2, np.nan, 5e-324]))
    # For every double below 1 the root is finite. At the largest one it is 1 / (2 (1 - r)).
    assert np.all(np.isfinite(kappa)) and np.all(kappa > 0.0)
    assert kappa[0] == pytest.approx(0.5 / (1.0 - below_one), rel=1e-12)
    assert kappa[0] == pytest.approx(4.5e15, rel=0.01)
    assert np.all(np.abs(mean_resultant_length(kappa) - r) <= 8.0 * np.finfo(float).eps)
    np.testing.assert_allclose(kappa[3:], 0.5 / (1.0 - r[3:]), rtol=0.02)
    assert edges[0] == 0.0 and np.isinf(edges[1]) and np.isinf(edges[2])
    assert np.isnan(edges[3]) and np.isnan(edges[4])
    assert np.isfinite(edges[5]) and edges[5] > 0.0


def test_inverse_mean_resultant_length_checks_convergence(monkeypatch):
    # Every entry of the result has passed the residual test of the function.
    rng = np.random.default_rng(5)
    r = np.concatenate([rng.uniform(0.0, 1.0, 5000), np.logspace(-9, -1, 200)])
    kappa = inverse_mean_resultant_length(r)
    tolerance = 8.0 * np.finfo(float).eps
    assert np.max(np.abs(mean_resultant_length(kappa) - r)) <= tolerance
    newton = inverse_mean_resultant_length(mean_resultant_length(np.logspace(-6, 3, 500)))
    half = float(inverse_mean_resultant_length(0.5))

    # Without any Newton step the start value fails that test for most entries, and the
    # bracketing method must finish them. It finds the same roots.
    finished = []
    bracketed = distributions._bracketed_inverse

    def spy(target, guess):
        finished.append(target.size)
        return bracketed(target, guess)

    monkeypatch.setattr(distributions, "_MAX_NEWTON_STEPS", 0)
    monkeypatch.setattr(distributions, "_bracketed_inverse", spy)
    grid = np.logspace(-6, 3, 500)
    target = mean_resultant_length(grid)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        slow = inverse_mean_resultant_length(target)
        wide = np.concatenate([np.logspace(-200, -1, 300), 1.0 - np.logspace(-1, -15.9, 300)])
        far = inverse_mean_resultant_length(wide)
    assert finished and finished[0] > 200
    np.testing.assert_allclose(slow, grid, rtol=1e-9)
    np.testing.assert_allclose(slow, newton, rtol=1e-9)
    assert np.max(np.abs(mean_resultant_length(slow) - target)) <= tolerance
    assert np.all(np.isfinite(far)) and np.all(far > 0.0)
    assert np.max(np.abs(mean_resultant_length(far) - wide)) <= tolerance

    # A start value far from the root, on either side, is bracketed as well.
    for guess in (1e-300, 1e-3, 1e6, 1e300):
        root = bracketed(np.array([0.5]), np.array([guess]))
        assert root[0] == pytest.approx(half, rel=1e-12)
        assert abs(mean_resultant_length(root[0]) - 0.5) <= tolerance


def _random_covariances(rng, k, d):
    factor = rng.normal(size=(k, d, d))
    scale = rng.uniform(0.3, 9.0, size=d)
    return (factor @ factor.transpose(0, 2, 1) / d + np.eye(d)) * np.outer(scale, scale)


def test_cholesky_whitening():
    rng = np.random.default_rng(11)
    cov = _random_covariances(rng, 5, 3)
    chol, inverse = cholesky_whitening(cov)
    np.testing.assert_allclose(chol @ chol.transpose(0, 2, 1), cov, rtol=1e-12)
    np.testing.assert_allclose(inverse @ chol, np.broadcast_to(np.eye(3), (5, 3, 3)), atol=1e-12)
    upper = np.triu_indices(3, k=1)
    assert np.all(inverse[:, upper[0], upper[1]] == 0.0)


@pytest.mark.parametrize("d", [2, 3, 4])
def test_gaussian_logpdf_matches_scipy(d):
    rng = np.random.default_rng(100 + d)
    k, n = 6, 300
    mean = rng.normal(size=(k, d)) * 20.0 + 40.0
    cov = _random_covariances(rng, k, d)
    x = mean[rng.integers(k, size=n)] + rng.normal(size=(n, d)) * 6.0
    ours = gaussian_logpdf(x, mean, cov)
    assert ours.shape == (n, k)
    for j in range(k):
        reference = stats.multivariate_normal.logpdf(x, mean[j], cov[j])
        np.testing.assert_allclose(ours[:, j], reference, rtol=0, atol=1e-10)
    single = gaussian_logpdf(x, mean[2], cov[2])
    assert single.shape == (n,)
    np.testing.assert_allclose(single, ours[:, 2], rtol=0, atol=1e-12)


def test_gaussian_logpdf_rejects_a_covariance_that_is_not_positive_definite():
    cov = np.array([[1.0, 2.0], [2.0, 1.0]])
    with pytest.raises(np.linalg.LinAlgError):
        gaussian_logpdf(np.zeros((3, 2)), np.zeros(2), cov)
