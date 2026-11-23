"""The IND and CYL mixture classes: densities, marginals, sampling, storage."""

import json

import numpy as np
import pytest
from scipy import integrate, special, stats

from cylmix.distributions import gaussian_logpdf, mean_resultant_length, vonmises_logpdf
from cylmix.em import CHUNK_ROWS
from cylmix.models import CYL, IND, model_from_json
from cylmix.params import n_params
from model_helpers import random_cyl, random_ind, random_parts, unit


def _points(model, n, seed):
    """Sampled points, widened so that low-density regions are tested too."""
    rng = np.random.default_rng(seed)
    z, theta, _ = model.sample(n, rng)
    z = z + rng.normal(size=z.shape) * np.array([6.0, 5.0, 0.4])
    theta = theta + rng.normal(size=n) * 0.5
    return z, theta


def _reference_component_log_prob(model, z, theta):
    """log N(z; alpha_j + B_j u, S_j) + log vM(theta; mu_j, kappa_j) with scipy, row by row."""
    u = unit(theta)
    out = np.empty((z.shape[0], model.K))
    for j in range(model.K):
        mean = model.alpha[j] + u @ model.B[j].T
        gauss = stats.multivariate_normal(np.zeros(3), model.cov[j]).logpdf(z - mean)
        out[:, j] = gauss + stats.vonmises.logpdf(theta, model.kappa[j], loc=model.mu[j])
    return out


@pytest.mark.parametrize("make", [random_cyl, random_ind])
def test_component_log_prob_matches_scipy(make):
    model = make(np.random.default_rng(1), 5)
    z, theta = _points(model, 400, seed=2)
    ours = model.component_log_prob(z, theta)
    assert ours.shape == (400, 5)
    np.testing.assert_allclose(ours, _reference_component_log_prob(model, z, theta), atol=1e-10)


def test_component_log_prob_matches_the_distribution_functions():
    model = random_ind(np.random.default_rng(3), 4)
    z, theta = _points(model, 300, seed=4)
    reference = gaussian_logpdf(z, model.mean, model.cov) + vonmises_logpdf(
        theta[:, None], model.mu, model.kappa
    )
    np.testing.assert_allclose(model.component_log_prob(z, theta), reference, rtol=0, atol=1e-10)


def test_log_prob_and_responsibilities():
    model = random_cyl(np.random.default_rng(5), 4)
    z, theta = _points(model, 500, seed=6)
    weighted = np.log(model.weights) + _reference_component_log_prob(model, z, theta)
    log_prob = model.log_prob(z, theta)
    assert log_prob.shape == (500,)
    np.testing.assert_allclose(log_prob, special.logsumexp(weighted, axis=1), rtol=0, atol=1e-10)
    resp = model.responsibilities(z, theta)
    assert resp.shape == (500, 4)
    np.testing.assert_allclose(resp.sum(axis=1), 1.0, rtol=0, atol=1e-12)
    np.testing.assert_allclose(resp, special.softmax(weighted, axis=1), rtol=0, atol=1e-10)


def test_cyl_with_zero_regression_equals_ind():
    rng = np.random.default_rng(7)
    parts = random_parts(rng, 6)
    cyl = CYL(**{**parts, "B": np.zeros((6, 3, 2))})
    ind = IND(parts["weights"], parts["alpha"], parts["cov"], parts["mu"], parts["kappa"])
    z, theta = _points(cyl, 600, seed=8)
    s = z[:, :2]
    pairs = [
        (cyl.component_log_prob(z, theta), ind.component_log_prob(z, theta)),
        (cyl.log_prob(z, theta), ind.log_prob(z, theta)),
        (cyl.responsibilities(z, theta), ind.responsibilities(z, theta)),
        (cyl.component_log_prob_s_theta(s, theta), ind.component_log_prob_s_theta(s, theta)),
        (cyl.log_prob_s_theta(s, theta), ind.log_prob_s_theta(s, theta)),
        (cyl.cond_ell_params(s, theta)[0], ind.cond_ell_params(s, theta)[0]),
        (cyl.cond_ell_params(s, theta)[1], ind.cond_ell_params(s, theta)[1]),
    ]
    for ours, theirs in pairs:
        np.testing.assert_allclose(ours, theirs, rtol=0, atol=1e-10)
    np.testing.assert_array_equal(ind.B, 0.0)
    np.testing.assert_array_equal(ind.mean, parts["alpha"])


@pytest.mark.parametrize("make", [random_cyl, random_ind])
def test_joint_equals_s_theta_part_times_conditional_of_ell(make):
    # log p_j(z, theta) = log p_j(s, theta) + log N(ell; conditional mean, conditional variance)
    model = make(np.random.default_rng(9), 5)
    z, theta = _points(model, 500, seed=10)
    s, ell = z[:, :2], z[:, 2]
    mean, variance = model.cond_ell_params(s, theta)
    assert mean.shape == (500, 5) and variance.shape == (5,)
    conditional = stats.norm.logpdf(ell[:, None], loc=mean, scale=np.sqrt(variance))
    np.testing.assert_allclose(
        model.component_log_prob(z, theta),
        model.component_log_prob_s_theta(s, theta) + conditional,
        rtol=0,
        atol=1e-10,
    )


def test_s_theta_part_and_conditional_of_ell_match_direct_formulas():
    model = random_cyl(np.random.default_rng(11), 4)
    z, theta = _points(model, 200, seed=12)
    s, u = z[:, :2], unit(theta)
    ours = model.component_log_prob_s_theta(s, theta)
    mean, variance = model.cond_ell_params(s, theta)
    for j in range(model.K):
        cov = model.cov[j]
        mean_s = model.alpha[j, :2] + u @ model.B[j, :2].T
        reference = stats.multivariate_normal(np.zeros(2), cov[:2, :2]).logpdf(
            s - mean_s
        ) + stats.vonmises.logpdf(theta, model.kappa[j], loc=model.mu[j])
        np.testing.assert_allclose(ours[:, j], reference, rtol=0, atol=1e-10)
        gain = cov[2, :2] @ np.linalg.inv(cov[:2, :2])
        mean_ell = model.alpha[j, 2] + u @ model.B[j, 2] + (s - mean_s) @ gain
        np.testing.assert_allclose(mean[:, j], mean_ell, rtol=0, atol=1e-10)
        assert variance[j] == pytest.approx(cov[2, 2] - gain @ cov[:2, 2], rel=1e-12)


def test_s_theta_density_is_the_integral_of_the_joint_over_ell():
    model = random_cyl(np.random.default_rng(13), 3)
    z, theta = _points(model, 4, seed=14)
    for n in range(4):
        s_n, theta_n = z[n : n + 1, :2], theta[n : n + 1]

        def joint(ell, s_n=s_n, theta_n=theta_n):
            point = np.concatenate([s_n, [[ell]]], axis=1)
            return float(np.exp(model.log_prob(point, theta_n)[0]))

        total, _ = integrate.quad(joint, -30.0, 35.0, points=list(model.alpha[:, 2]), limit=400)
        assert np.log(total) == pytest.approx(model.log_prob_s_theta(s_n, theta_n)[0], abs=1e-7)


def test_weight_override_vector_and_matrix():
    model = random_cyl(np.random.default_rng(15), 4)
    z, theta = _points(model, 300, seed=16)
    s = z[:, :2]
    rng = np.random.default_rng(17)
    vector = rng.dirichlet(np.ones(4))
    matrix = rng.dirichlet(np.ones(4), size=300)
    matrix[:, 1] = 0.0  # a zero weight switches a component off
    matrix /= matrix.sum(axis=1, keepdims=True)
    joint = model.component_log_prob(z, theta)
    marginal = model.component_log_prob_s_theta(s, theta)

    for weights in (vector, matrix):
        with np.errstate(divide="ignore"):
            log_w = np.log(weights)
        np.testing.assert_allclose(
            model.log_prob(z, theta, weights=weights),
            special.logsumexp(joint + log_w, axis=1),
            rtol=0,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            model.log_prob_s_theta(s, theta, weights=weights),
            special.logsumexp(marginal + log_w, axis=1),
            rtol=0,
            atol=1e-10,
        )
        np.testing.assert_allclose(
            model.responsibilities(z, theta, weights=weights),
            special.softmax(joint + log_w, axis=1),
            rtol=0,
            atol=1e-10,
        )
    assert np.all(model.responsibilities(z, theta, weights=matrix)[:, 1] == 0.0)

    # pi given as an override changes nothing.
    default = model.log_prob(z, theta)
    np.testing.assert_allclose(model.log_prob(z, theta, weights=model.weights), default, atol=1e-12)
    tiled = np.tile(model.weights, (300, 1))
    np.testing.assert_allclose(model.log_prob(z, theta, weights=tiled), default, atol=1e-12)


def test_weight_override_rejects_bad_input():
    model = random_ind(np.random.default_rng(18), 3)
    z, theta = _points(model, 10, seed=19)
    with pytest.raises(ValueError, match="shape"):
        model.log_prob(z, theta, weights=np.ones(4) / 4)
    with pytest.raises(ValueError, match="shape"):
        model.log_prob(z, theta, weights=np.ones((9, 3)) / 3)
    with pytest.raises(ValueError, match="non-negative"):
        model.log_prob(z, theta, weights=np.array([0.7, 0.5, -0.2]))
    with pytest.raises(ValueError, match="non-negative"):
        model.log_prob(z, theta, weights=np.array([0.5, 0.5, np.inf]))


@pytest.mark.parametrize("make", [random_cyl, random_ind])
def test_weight_override_must_sum_to_one(make):
    model = make(np.random.default_rng(18), 3)
    z, theta = _points(model, 10, seed=19)
    rng = np.random.default_rng(20)
    vector = rng.dirichlet(np.ones(3))
    matrix = rng.dirichlet(np.ones(3), size=10)
    one_bad_row = matrix.copy()
    one_bad_row[4] *= 1.0 + 1e-6
    # A vector that is not normalized would shift log_prob by the log of its sum.
    for bad in (5.0 * model.weights, 0.999 * vector, np.zeros(3), 2.0 * matrix, one_bad_row):
        for method in (model.log_prob, model.responsibilities):
            with pytest.raises(ValueError, match="sum to 1"):
                method(z, theta, weights=bad)
        with pytest.raises(ValueError, match="sum to 1"):
            model.log_prob_s_theta(z[:, :2], theta, weights=bad)
    # Rounding of the sum is accepted, up to 1e-8.
    close = vector * (1.0 + 5e-9)
    np.testing.assert_allclose(
        model.log_prob(z, theta, weights=close), model.log_prob(z, theta, weights=vector)
    )
    np.testing.assert_allclose(model.log_prob(z, theta, weights=matrix).shape, (10,))


def test_a_point_outside_all_components_has_log_prob_minus_infinity_not_nan():
    model = random_ind(np.random.default_rng(20), 2)
    z = np.array([[1e200, 0.0, 0.0]])
    assert model.log_prob(z, np.array([0.0]))[0] == -np.inf


def test_results_do_not_depend_on_the_row_blocks():
    model = random_cyl(np.random.default_rng(21), 3)
    n = 2 * CHUNK_ROWS + 77
    z, theta = _points(model, n, seed=22)
    whole = model.log_prob(z, theta)
    assert whole.shape == (n,)
    cut = CHUNK_ROWS - 500
    parts = np.concatenate(
        [model.log_prob(z[:cut], theta[:cut]), model.log_prob(z[cut:], theta[cut:])]
    )
    np.testing.assert_allclose(whole, parts, rtol=0, atol=1e-11)
    assert model.component_log_prob(z, theta).shape == (n, 3)


@pytest.mark.parametrize("make", [random_cyl, random_ind])
def test_json_round_trip(make):
    model = make(np.random.default_rng(23), 4)
    text = model.to_json()
    payload = json.loads(text)
    assert payload["family"] == model.family
    assert payload["n_components"] == 4
    again = type(model).from_json(text)
    assert type(again) is type(model)
    for name in ("weights", "alpha", "B", "cov", "mu", "kappa"):
        np.testing.assert_array_equal(getattr(again, name), getattr(model, name))
    z, theta = _points(model, 300, seed=24)
    np.testing.assert_allclose(
        again.log_prob(z, theta), model.log_prob(z, theta), rtol=0, atol=1e-12
    )
    np.testing.assert_allclose(
        again.component_log_prob_s_theta(z[:, :2], theta),
        model.component_log_prob_s_theta(z[:, :2], theta),
        rtol=0,
        atol=1e-12,
    )
    assert again.to_json() == text
    assert type(model_from_json(text)) is type(model)


def test_json_names_the_family():
    cyl = random_cyl(np.random.default_rng(25), 2)
    ind = random_ind(np.random.default_rng(25), 2)
    assert set(json.loads(ind.to_json())["parameters"]) == {"weights", "mean", "cov", "mu", "kappa"}
    assert "B" in json.loads(cyl.to_json())["parameters"]
    with pytest.raises(ValueError, match="family"):
        IND.from_json(cyl.to_json())
    with pytest.raises(ValueError, match="unknown family"):
        model_from_json(json.dumps({"family": "XYZ"}))


@pytest.mark.parametrize("make", [random_cyl, random_ind])
def test_sampling_moments(make):
    model = make(np.random.default_rng(26), 4)
    n = 200_000
    z, theta, labels = model.sample(n, np.random.default_rng(27))
    assert z.shape == (n, 3) and theta.shape == (n,) and labels.shape == (n,)
    assert np.all(np.abs(theta) <= np.pi)

    # Component frequencies against pi.
    frequency = np.bincount(labels, minlength=model.K) / n
    standard_error = np.sqrt(model.weights * (1.0 - model.weights) / n)
    assert np.all(np.abs(frequency - model.weights) < 4.5 * standard_error)

    # E[u] = sum_j pi_j A(kappa_j) u(mu_j) and E[z] = sum_j pi_j (alpha_j + B_j E_j[u]).
    u = unit(theta)
    mean_u_j = mean_resultant_length(model.kappa)[:, None] * unit(model.mu)
    mean_z_j = model.alpha + np.einsum("kij,kj->ki", model.B, mean_u_j)
    assert np.all(
        np.abs(u.mean(axis=0) - model.weights @ mean_u_j) < 4.5 * u.std(axis=0) / np.sqrt(n)
    )
    assert np.all(
        np.abs(z.mean(axis=0) - model.weights @ mean_z_j) < 4.5 * z.std(axis=0) / np.sqrt(n)
    )

    # Inside one component: residual covariance S_j and direction parameters.
    j = int(np.argmax(model.weights))
    inside = labels == j
    residual = z[inside] - model.alpha[j] - u[inside] @ model.B[j].T
    np.testing.assert_allclose(np.cov(residual.T), model.cov[j], rtol=0.05, atol=0.05)
    np.testing.assert_allclose(u[inside].mean(axis=0), mean_u_j[j], atol=0.02)


def test_sampling_is_fixed_by_the_generator_seed():
    model = random_cyl(np.random.default_rng(28), 3)
    first = model.sample(50, np.random.default_rng(5))
    second = model.sample(50, np.random.default_rng(5))
    other = model.sample(50, np.random.default_rng(6))
    for a, b in zip(first, second, strict=True):
        np.testing.assert_array_equal(a, b)
    assert not np.array_equal(first[0], other[0])


def test_samples_follow_the_density():
    # Mean log-density of own samples = minus the entropy; a shifted model must score lower.
    model = random_cyl(np.random.default_rng(29), 3)
    z, theta, _ = model.sample(20_000, np.random.default_rng(30))
    other = random_cyl(np.random.default_rng(31), 3)
    assert model.log_prob(z, theta).mean() > other.log_prob(z, theta).mean() + 0.1


@pytest.mark.parametrize(
    ("cls", "k", "q"),
    [(IND, 6, 71), (IND, 12, 143), (IND, 24, 287), (IND, 48, 575)]
    + [(CYL, 4, 71), (CYL, 8, 143), (CYL, 16, 287), (CYL, 32, 575)],
)
def test_n_params(cls, k, q):
    rng = np.random.default_rng(k)
    model = random_cyl(rng, k) if cls is CYL else random_ind(rng, k)
    per_component = 17 if cls is CYL else 11
    assert model.weights.shape == (k,)
    assert model.n_params == q == (k - 1) + k * per_component
    assert model.n_params == n_params(cls.family, k)


def test_constructor_checks_its_input():
    parts = random_parts(np.random.default_rng(32), 3)
    with pytest.raises(ValueError, match="alpha has shape"):
        CYL(**{**parts, "alpha": parts["alpha"][:2]})
    with pytest.raises(ValueError, match="sum to 1"):
        CYL(**{**parts, "weights": parts["weights"] * 1.1})
    with pytest.raises(ValueError, match="kappa"):
        CYL(**{**parts, "kappa": -parts["kappa"]})
    with pytest.raises(ValueError, match="not finite"):
        CYL(**{**parts, "mu": np.array([0.0, np.nan, 1.0])})
    with pytest.raises(np.linalg.LinAlgError):
        CYL(**{**parts, "cov": -parts["cov"]})


def test_parameters_are_read_only_copies():
    parts = random_parts(np.random.default_rng(33), 2)
    model = CYL(**parts)
    with pytest.raises(ValueError, match="read-only"):
        model.alpha[0, 0] = 1.0
    parts["alpha"][0, 0] += 100.0
    assert model.alpha[0, 0] != parts["alpha"][0, 0]


def test_wrong_number_of_linear_columns_is_rejected():
    model = random_ind(np.random.default_rng(34), 2)
    z, theta = _points(model, 5, seed=35)
    with pytest.raises(ValueError, match="linear columns"):
        model.log_prob(z[:, :2], theta)
    with pytest.raises(ValueError, match="linear columns"):
        model.log_prob_s_theta(z, theta)
