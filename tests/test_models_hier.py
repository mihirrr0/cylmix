"""The hierarchical family: the density class HIER and its two fits, HIERF and HIERI."""

import json
import warnings
from pathlib import Path

import numpy as np
import pytest
import yaml
from scipy import integrate, special, stats
from sklearn.mixture import GaussianMixture

import cylmix.models.hierarchical as hierarchical
from cylmix.distributions import mean_resultant_length
from cylmix.em import (
    CHILD_REINITIALIZATION,
    CHILD_WEIGHT_FLOOR,
    CONVERGED,
    KAPPA_CLIP,
    MAX_ITERATIONS,
    NUMERICAL_FAILURE,
    REINITIALIZATION,
    MStepContext,
    NumericalFailure,
    global_covariance,
    run_em,
    run_fit,
    von_mises_update,
)
from cylmix.init import first_model, fit, hierarchical_kmeans
from cylmix.models import (
    DEFAULT_CHILDREN,
    HIER,
    HIERF_FAMILY,
    HIERI_FAMILY,
    IND,
    IND_FAMILY,
    HierFamily,
    IsolatedHierFamily,
    get_family,
    hier_family,
    model_from_json,
)
from cylmix.models.hierarchical import JOINT, STAGE_1, STAGE_2, reseeded_child_kappa
from cylmix.params import n_params
from model_helpers import (
    em_controls,
    init_controls,
    random_hier,
    random_ind,
    random_parts,
    unit,
)

BUDGETS = Path(__file__).resolve().parents[1] / "configs" / "budgets.yaml"

# Corners of a tetrahedron: centers in general position for well-separated parents.
CORNERS = np.array([[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]])


def _points(model, n, seed):
    """Sampled points, widened so that low-density regions are tested too."""
    rng = np.random.default_rng(seed)
    z, theta, _ = model.sample(n, rng)
    z = z + rng.normal(size=z.shape) * np.array([6.0, 5.0, 0.4])
    theta = theta + rng.normal(size=n) * 0.5
    return z, theta


def _reference_parts(model, z, theta):
    """log N_j(z) (N, K) and log(pi_jk vM_jk(theta)) (N, K, L) with scipy, one by one."""
    gauss = np.empty((z.shape[0], model.K))
    leaf = np.empty((z.shape[0], model.K, model.L))
    for j in range(model.K):
        gauss[:, j] = stats.multivariate_normal(model.mean[j], model.cov[j]).logpdf(z)
        for k in range(model.L):
            leaf[:, j, k] = np.log(model.child_weights[j, k]) + stats.vonmises.logpdf(
                theta, model.kappa[j, k], loc=model.mu[j, k]
            )
    return gauss, leaf


def _separated_hier(rng, k=3, n_children=3):
    """Parents far apart in z, each with children far apart in direction."""
    parts = random_parts(rng, k, spread=0.0)
    mean = parts["alpha"] + CORNERS[:k] * np.array([60.0, 45.0, 4.0])
    centers = -np.pi + 2.0 * np.pi * (np.arange(n_children) + 0.5) / n_children
    mu = centers + rng.normal(size=(k, n_children)) * 0.2
    return HIER(
        np.full(k, 1.0 / k),
        mean,
        parts["cov"],
        np.full((k, n_children), 1.0 / n_children),
        mu,
        np.full((k, n_children), 10.0),
    )


def _perturbed_start(truth, rng):
    """A start near the truth, so that no parent and no child dies on small data."""
    mean = truth.mean + rng.normal(size=truth.mean.shape) * np.array([3.0, 3.0, 0.2])
    mu = truth.mu + rng.normal(size=truth.mu.shape) * 0.3
    weights = np.full(truth.K, 1.0 / truth.K)
    child_weights = np.full((truth.K, truth.L), 1.0 / truth.L)
    return HIER(weights, mean, truth.cov * 1.5, child_weights, mu, truth.kappa * 0.7)


def _context(controls, z, worst=None):
    def worst_points(m):
        if worst is None:
            raise AssertionError("nothing should be re-seeded in this test")
        return worst[0][:m], worst[1][:m]

    return MStepContext(
        controls=controls,
        n_points=z.shape[0],
        global_cov=global_covariance(z, controls.covariance_eigenvalue_floor),
        worst_points=worst_points,
    )


def _m_step(family, z, theta, leaf, controls, previous=None, worst=None):
    """M-step for leaf responsibilities ``leaf`` (N, K, L)."""
    stats_ = family.statistics(family.prepare(z, theta), leaf.reshape(leaf.shape[0], -1))
    return family.m_step(stats_, _context(controls, z, worst), previous)


# ----- density -----------------------------------------------------------------------------


@pytest.mark.parametrize("n_children", [1, 2, 3, 5])
def test_density_matches_a_loop_over_parents_and_children(n_children):
    model = random_hier(np.random.default_rng(1), 4, n_children)
    z, theta = _points(model, 400, seed=2)
    gauss, leaf = _reference_parts(model, z, theta)
    component = gauss + special.logsumexp(leaf, axis=2)
    ours = model.component_log_prob(z, theta)
    assert ours.shape == (400, 4)
    np.testing.assert_allclose(ours, component, rtol=0, atol=1e-10)
    mixture = special.logsumexp(np.log(model.weights) + component, axis=1)
    log_prob = model.log_prob(z, theta)
    assert log_prob.shape == (400,)
    np.testing.assert_allclose(log_prob, mixture, rtol=0, atol=1e-10)

    # The same number from the flat form sum_jk pi_j pi_jk N_j vM_jk (thesis eq. 3.15).
    flat = np.log(model.weights)[None, :, None] + gauss[:, :, None] + leaf
    np.testing.assert_allclose(
        log_prob, special.logsumexp(flat.reshape(400, -1), axis=1), rtol=0, atol=1e-10
    )


def test_one_child_per_parent_is_the_independent_family():
    rng = np.random.default_rng(3)
    ind = random_ind(rng, 5)
    hier = HIER(
        ind.weights, ind.mean, ind.cov, np.ones((5, 1)), ind.mu[:, None], ind.kappa[:, None]
    )
    z, theta = _points(ind, 500, seed=4)
    s = z[:, :2]
    pairs = [
        (hier.component_log_prob(z, theta), ind.component_log_prob(z, theta)),
        (hier.log_prob(z, theta), ind.log_prob(z, theta)),
        (hier.responsibilities(z, theta), ind.responsibilities(z, theta)),
        (hier.component_log_prob_s_theta(s, theta), ind.component_log_prob_s_theta(s, theta)),
        (hier.log_prob_s_theta(s, theta), ind.log_prob_s_theta(s, theta)),
        (hier.cond_ell_params(s, theta)[0], ind.cond_ell_params(s, theta)[0]),
        (hier.cond_ell_params(s, theta)[1], ind.cond_ell_params(s, theta)[1]),
    ]
    for ours, reference in pairs:
        np.testing.assert_allclose(ours, reference, rtol=0, atol=1e-10)
    assert hier.n_params == ind.n_params == n_params("IND", 5)


def test_one_child_per_parent_is_fitted_like_the_independent_family():
    rng = np.random.default_rng(5)
    truth = random_ind(rng, 3)
    z, theta, _ = truth.sample(3000, rng)
    mean = truth.mean + rng.normal(size=(3, 3)) * np.array([3.0, 3.0, 0.2])
    start_ind = IND(np.full(3, 1 / 3), mean, truth.cov * 1.5, truth.mu + 0.2, truth.kappa * 0.7)
    start_hier = HIER(
        start_ind.weights,
        mean,
        start_ind.cov,
        np.ones((3, 1)),
        start_ind.mu[:, None],
        start_ind.kappa[:, None],
    )
    controls = em_controls(min_effective_size=20)
    ind, ind_report = run_em(IND_FAMILY, start_ind, z, theta, controls)
    hier, hier_report = run_em(hier_family("HIERF", 1), start_hier, z, theta, controls)
    assert hier_report.iterations == ind_report.iterations
    np.testing.assert_allclose(hier_report.trace, ind_report.trace, rtol=0, atol=1e-10)
    np.testing.assert_allclose(hier.mean, ind.mean, rtol=1e-9)
    np.testing.assert_allclose(hier.cov, ind.cov, rtol=1e-8)
    np.testing.assert_allclose(hier.mu[:, 0], ind.mu, atol=1e-9)
    np.testing.assert_allclose(hier.kappa[:, 0], ind.kappa, rtol=1e-8)


def test_responsibilities_of_parents_and_leaves():
    model = random_hier(np.random.default_rng(6), 4, 3)
    z, theta = _points(model, 300, seed=7)
    gauss, leaf = _reference_parts(model, z, theta)
    flat = np.log(model.weights)[None, :, None] + gauss[:, :, None] + leaf
    tau = np.exp(flat - special.logsumexp(flat.reshape(300, -1), axis=1)[:, None, None])
    ours = model.leaf_responsibilities(z, theta)
    assert ours.shape == (300, 4, 3)
    np.testing.assert_allclose(ours, tau, rtol=0, atol=1e-12)
    np.testing.assert_allclose(ours.sum(axis=(1, 2)), 1.0, atol=1e-12)
    resp = model.responsibilities(z, theta)
    np.testing.assert_allclose(resp, tau.sum(axis=2), rtol=0, atol=1e-12)
    np.testing.assert_allclose(ours.sum(axis=2), resp, rtol=0, atol=1e-12)


@pytest.mark.parametrize("n_children", [1, 3])
def test_joint_equals_s_theta_part_times_conditional_of_ell(n_children):
    # log p_j(z, theta) = log p_j(s, theta) + log N(ell; conditional mean, conditional variance)
    model = random_hier(np.random.default_rng(8), 4, n_children)
    z, theta = _points(model, 400, seed=9)
    s, ell = z[:, :2], z[:, 2]
    mean, variance = model.cond_ell_params(s, theta)
    assert mean.shape == (400, 4) and variance.shape == (4,)
    conditional = stats.norm.logpdf(ell[:, None], loc=mean, scale=np.sqrt(variance))
    np.testing.assert_allclose(
        model.component_log_prob_s_theta(s, theta) + conditional,
        model.component_log_prob(z, theta),
        rtol=0,
        atol=1e-10,
    )


def test_s_theta_part_and_conditional_of_ell_match_direct_formulas():
    model = random_hier(np.random.default_rng(10), 3, 3)
    z, theta = _points(model, 300, seed=11)
    s = z[:, :2]
    _, leaf = _reference_parts(model, z, theta)
    mean, variance = model.cond_ell_params(s, theta)
    ours = model.component_log_prob_s_theta(s, theta)
    for j in range(3):
        m, cov = model.mean[j], model.cov[j]
        gauss = stats.multivariate_normal(m[:2], cov[:2, :2]).logpdf(s)
        np.testing.assert_allclose(
            ours[:, j], gauss + special.logsumexp(leaf[:, j], axis=1), rtol=0, atol=1e-10
        )
        gain = cov[2, :2] @ np.linalg.inv(cov[:2, :2])
        np.testing.assert_allclose(mean[:, j], m[2] + (s - m[:2]) @ gain, rtol=0, atol=1e-10)
        assert variance[j] == pytest.approx(cov[2, 2] - gain @ cov[:2, 2], rel=1e-12)
    mixed = special.logsumexp(np.log(model.weights) + ours, axis=1)
    np.testing.assert_allclose(model.log_prob_s_theta(s, theta), mixed, rtol=0, atol=1e-10)


def test_s_theta_density_is_the_integral_of_the_joint_over_ell():
    model = random_hier(np.random.default_rng(12), 3, 3)
    z, theta = _points(model, 4, seed=13)
    for n in range(4):
        s_n, theta_n = z[n : n + 1, :2], theta[n : n + 1]

        def joint(ell, s_n=s_n, theta_n=theta_n):
            point = np.concatenate([s_n, [[ell]]], axis=1)
            return float(np.exp(model.log_prob(point, theta_n))[0])

        value, _ = integrate.quad(joint, -8.0, 14.0, points=list(model.mean[:, 2]), limit=200)
        assert np.log(value) == pytest.approx(model.log_prob_s_theta(s_n, theta_n)[0], abs=1e-8)


def test_density_integrates_to_one_over_the_direction():
    # For a fixed z the integral over theta is the Gaussian mixture of z alone.
    model = random_hier(np.random.default_rng(14), 3, 3)
    z, _ = _points(model, 5, seed=15)
    nodes = -np.pi + 2.0 * np.pi * np.arange(2000) / 2000
    for n in range(5):
        density = np.exp(model.log_prob(np.repeat(z[n : n + 1], 2000, axis=0), nodes))
        gauss = sum(
            model.weights[j] * stats.multivariate_normal(model.mean[j], model.cov[j]).pdf(z[n])
            for j in range(3)
        )
        assert density.mean() * 2.0 * np.pi == pytest.approx(gauss, rel=1e-10)


def test_weight_override_vector_and_matrix():
    model = random_hier(np.random.default_rng(16), 4, 3)
    z, theta = _points(model, 300, seed=17)
    s = z[:, :2]
    rng = np.random.default_rng(18)
    vector = rng.dirichlet(np.ones(4))
    matrix = rng.dirichlet(np.ones(4), size=300)
    matrix[:, 0] = 0.0  # a zero weight removes the parent
    matrix /= matrix.sum(axis=1, keepdims=True)
    component = model.component_log_prob(z, theta)
    component_s = model.component_log_prob_s_theta(s, theta)

    with np.errstate(divide="ignore"):
        for w in (vector, matrix):
            joint = special.logsumexp(np.log(w) + component, axis=1)
            np.testing.assert_allclose(model.log_prob(z, theta, weights=w), joint, atol=1e-10)
            part = special.logsumexp(np.log(w) + component_s, axis=1)
            np.testing.assert_allclose(
                model.log_prob_s_theta(s, theta, weights=w), part, atol=1e-10
            )
            resp = model.responsibilities(z, theta, weights=w)
            np.testing.assert_allclose(resp, np.exp(np.log(w) + component - joint[:, None]))
            leaf = model.leaf_responsibilities(z, theta, weights=w)
            np.testing.assert_allclose(leaf.sum(axis=2), resp, atol=1e-12)
    assert np.all(model.responsibilities(z, theta, weights=matrix)[:, 0] == 0.0)
    np.testing.assert_allclose(
        model.log_prob(z, theta, weights=model.weights), model.log_prob(z, theta), atol=1e-12
    )
    for bad in (np.ones(3), np.ones((299, 4)), -np.ones(4), np.full(4, np.nan)):
        with pytest.raises(ValueError, match="weights"):
            model.log_prob(z, theta, weights=bad)


def test_weight_override_must_sum_to_one():
    model = random_hier(np.random.default_rng(16), 4, 3)
    z, theta = _points(model, 300, seed=17)
    rng = np.random.default_rng(18)
    vector = rng.dirichlet(np.ones(4))
    matrix = rng.dirichlet(np.ones(4), size=300)
    one_bad_row = matrix.copy()
    one_bad_row[123] *= 1.0 + 1e-6
    for bad in (5.0 * vector, 0.999 * vector, np.zeros(4), 2.0 * matrix, one_bad_row):
        for method in (model.log_prob, model.responsibilities, model.leaf_responsibilities):
            with pytest.raises(ValueError, match="sum to 1"):
                method(z, theta, weights=bad)
        with pytest.raises(ValueError, match="sum to 1"):
            model.log_prob_s_theta(z[:, :2], theta, weights=bad)
    # Rounding of the sum is accepted, up to 1e-8.
    close = vector * (1.0 + 5e-9)
    np.testing.assert_allclose(
        model.log_prob(z, theta, weights=close), model.log_prob(z, theta, weights=vector)
    )


def test_fit_method_does_not_change_the_density():
    model = random_hier(np.random.default_rng(19), 3, 3)
    z, theta = _points(model, 200, seed=20)
    full, isolated = model.with_fit_method("HIERF"), model.with_fit_method("HIERI")
    assert (model.fit_method, full.fit_method, isolated.fit_method) == (None, "HIERF", "HIERI")
    np.testing.assert_array_equal(full.log_prob(z, theta), isolated.log_prob(z, theta))
    np.testing.assert_array_equal(full.log_prob(z, theta), model.log_prob(z, theta))
    np.testing.assert_array_equal(
        full.component_log_prob_s_theta(z[:, :2], theta),
        isolated.component_log_prob_s_theta(z[:, :2], theta),
    )
    assert full.n_params == isolated.n_params


# ----- storage, sampling, counts -----------------------------------------------------------


@pytest.mark.parametrize("fit_method", [None, "HIERF", "HIERI"])
def test_json_round_trip(fit_method):
    model = random_hier(np.random.default_rng(21), 4, 3).with_fit_method(fit_method)
    z, theta = _points(model, 200, seed=22)
    text = model.to_json()
    payload = json.loads(text)
    assert payload["family"] == "HIER" and payload["fit_method"] == fit_method
    assert payload["n_components"] == 4 and payload["n_children"] == 3
    assert set(payload["parameters"]) == {"weights", "mean", "cov", "child_weights", "mu", "kappa"}
    for restored in (HIER.from_json(text), model_from_json(text)):
        assert isinstance(restored, HIER) and restored.fit_method == fit_method
        for name in payload["parameters"]:
            np.testing.assert_array_equal(getattr(restored, name), getattr(model, name))
        np.testing.assert_allclose(
            restored.log_prob(z, theta), model.log_prob(z, theta), rtol=0, atol=1e-12
        )
        assert restored.to_json() == text


@pytest.mark.parametrize("name", ["HIERF", "HIERI"])
def test_both_fit_names_lead_to_the_one_class(name):
    model = random_hier(np.random.default_rng(23), 2, 3)
    payload = json.loads(model.to_json())
    payload["family"] = name
    del payload["fit_method"]
    restored = model_from_json(json.dumps(payload))
    assert isinstance(restored, HIER) and restored.fit_method == name
    np.testing.assert_array_equal(restored.kappa, model.kappa)
    assert get_family(name).name == name and get_family(name).n_children == DEFAULT_CHILDREN
    payload["family"] = "IND"
    with pytest.raises(ValueError, match="family"):
        HIER.from_json(json.dumps(payload))


def test_default_number_of_children_is_the_config_value():
    with BUDGETS.open() as f:
        assert yaml.safe_load(f)["hier_children"] == DEFAULT_CHILDREN
    assert HierFamily("HIERF", DEFAULT_CHILDREN, JOINT) == HIERF_FAMILY
    assert IsolatedHierFamily(DEFAULT_CHILDREN) == HIERI_FAMILY
    assert hier_family("HIERF", 5).n_children == 5 and hier_family("HIERI", 2).n_children == 2
    with pytest.raises(ValueError, match="unknown fit method"):
        hier_family("HIER")
    with pytest.raises(ValueError, match="n_children"):
        hier_family("HIERF", 0)


@pytest.mark.parametrize(
    ("family", "k", "q"),
    [("IND", 6, 71), ("CYL", 4, 71), ("HIERF", 4, 71), ("HIERI", 4, 71), ("GMM4", 5, 74)],
)
def test_n_params_of_all_family_names(family, k, q):
    assert n_params(family, k) == q


@pytest.mark.parametrize(
    ("k", "n_children", "q"), [(4, 3, 71), (32, 3, 575), (6, 1, 71), (2, 5, 47)]
)
def test_n_params_of_the_model(k, n_children, q):
    model = random_hier(np.random.default_rng(24), k, n_children)
    assert model.n_params == q == n_params("HIERI", k, n_children)
    assert (k, n_children) == (model.K, model.L)


def test_sampling_moments():
    rng = np.random.default_rng(25)
    model = random_hier(rng, 3, 3)
    n = 200_000
    z, theta, labels, children = model.sample(n, rng, return_children=True)
    assert z.shape == (n, 3) and theta.shape == (n,)
    assert np.all(np.abs(theta) <= np.pi)
    np.testing.assert_allclose(np.bincount(labels, minlength=3) / n, model.weights, atol=0.005)
    u = unit(theta)
    for j in range(3):
        rows = labels == j
        np.testing.assert_allclose(
            np.bincount(children[rows], minlength=3) / rows.sum(), model.child_weights[j], atol=0.01
        )
        scale = np.sqrt(np.diag(model.cov[j]))
        np.testing.assert_allclose(z[rows].mean(axis=0), model.mean[j], atol=0.02 * scale.max())
        np.testing.assert_allclose(
            np.cov(z[rows].T) / np.outer(scale, scale),
            model.cov[j] / np.outer(scale, scale),
            atol=0.03,
        )
        for k in range(3):
            leaf = rows & (children == k)
            expected = mean_resultant_length(model.kappa[j, k]) * unit(model.mu[j, k])
            np.testing.assert_allclose(u[leaf].mean(axis=0), expected, atol=0.02)
            # z and theta are independent inside a parent.
            assert np.abs(np.corrcoef(z[leaf, 0], u[leaf, 0])[0, 1]) < 0.03


def test_sampling_is_fixed_by_the_generator_seed():
    model = random_hier(np.random.default_rng(26), 3, 3)
    first = model.sample(50, np.random.default_rng(1), return_children=True)
    again = model.sample(50, np.random.default_rng(1), return_children=True)
    other = model.sample(50, np.random.default_rng(2))
    for a, b in zip(first, again, strict=True):
        np.testing.assert_array_equal(a, b)
    assert len(other) == 3 and not np.array_equal(first[0], other[0])
    # Without the child labels the same points are drawn.
    np.testing.assert_array_equal(model.sample(50, np.random.default_rng(1))[1], first[1])


def test_samples_follow_the_density():
    # The mean log-density of own samples is higher than under another model of the family.
    rng = np.random.default_rng(27)
    model, other = random_hier(rng, 3, 3), random_hier(rng, 3, 3)
    z, theta, _ = model.sample(20_000, rng)
    assert model.log_prob(z, theta).mean() > other.log_prob(z, theta).mean() + 0.1


def test_constructor_checks_its_input():
    model = random_hier(np.random.default_rng(28), 3, 2)
    fields = model._fields()
    bad = {
        "weights": np.array([0.5, 0.5, 0.5]),
        "mean": np.zeros((3, 2)),
        "cov": np.zeros((2, 3, 3)),
        "child_weights": np.full((3, 2), 0.6),
        "mu": np.zeros((3, 3)),
        "kappa": -np.ones((3, 2)),
    }
    for name, value in bad.items():
        with pytest.raises(ValueError):
            HIER(**{**fields, name: value})
    with pytest.raises(ValueError, match="fit_method"):
        HIER(**fields, fit_method="EM")
    with pytest.raises(ValueError, match="read-only"):
        model.kappa[0, 0] = 1.0
    with pytest.raises(ValueError, match="linear columns"):
        model.log_prob(np.zeros((5, 2)), np.zeros(5))


# ----- M-steps -----------------------------------------------------------------------------


def test_joint_m_step_matches_the_weighted_formulas():
    rng = np.random.default_rng(29)
    truth = random_hier(rng, 3, 3)
    n = 800
    z, theta, _ = truth.sample(n, rng)
    leaf = rng.dirichlet(np.ones(9), size=n).reshape(n, 3, 3)
    controls = em_controls(min_effective_size=10)
    result = _m_step(HIERF_FAMILY, z, theta, leaf, controls)
    model = result.model
    assert isinstance(model, HIER) and model.fit_method == "HIERF"
    assert result.safeguards == frozenset() and result.n_reinitialized == 0
    resp = leaf.sum(axis=2)
    n_j = resp.sum(axis=0)
    np.testing.assert_allclose(model.weights, n_j / n, rtol=1e-12)
    u = unit(theta)
    for j in range(3):
        mean = resp[:, j] @ z / n_j[j]
        centered = z - mean
        np.testing.assert_allclose(model.mean[j], mean, rtol=1e-11)
        np.testing.assert_allclose(
            model.cov[j], (resp[:, j, None] * centered).T @ centered / n_j[j], rtol=1e-9
        )
        for k in range(3):
            n_jk = leaf[:, j, k].sum()
            resultant = leaf[:, j, k] @ u
            assert model.child_weights[j, k] == pytest.approx(n_jk / n_j[j], rel=1e-12)
            assert model.mu[j, k] == pytest.approx(
                np.arctan2(resultant[1], resultant[0]), abs=1e-12
            )
            assert mean_resultant_length(model.kappa[j, k]) == pytest.approx(
                np.hypot(*resultant) / n_jk, abs=1e-10
            )


def test_statistics_of_the_e_step_are_those_of_its_responsibilities():
    rng = np.random.default_rng(30)
    model = random_hier(rng, 3, 3)
    z, theta = _points(model, 500, seed=31)
    x = HIERF_FAMILY.prepare(z, theta)
    objective, stats_ = HIERF_FAMILY.e_step(model, x)
    np.testing.assert_allclose(objective, model.log_prob(z, theta), rtol=0, atol=1e-11)
    leaf = model.leaf_responsibilities(z, theta)
    direct = HIERF_FAMILY.statistics(x, leaf.reshape(500, 9))
    assert stats_["parent"].shape == (3, 10) and stats_["child"].shape == (9, 3)
    for key in ("parent", "child"):
        np.testing.assert_allclose(stats_[key], direct[key], rtol=1e-9, atol=1e-9)
    # N_jk, sum tau cos, sum tau sin, parent by parent.
    np.testing.assert_allclose(stats_["child"][:, 0], leaf.sum(axis=0).ravel(), rtol=1e-10)
    np.testing.assert_allclose(
        stats_["child"][:, 1:], np.einsum("njk,nc->jkc", leaf, unit(theta)).reshape(9, 2), atol=1e-9
    )


# ----- HIERF: full joint EM ----------------------------------------------------------------


@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4, 5])
def test_joint_em_never_decreases_the_log_likelihood(seed):
    rng = np.random.default_rng(200 + seed)
    truth = random_hier(rng, 3, 2 + seed % 2)
    z, theta, _ = truth.sample(3000, rng)
    controls = em_controls(min_effective_size=20)
    family = hier_family("HIERF", truth.L)
    model, report = run_em(family, _perturbed_start(truth, rng), z, theta, controls)
    assert report.status == CONVERGED and report.family == "HIERF"
    assert report.safeguards == () and not report.flagged
    assert report.n_reinitializations == 0
    assert report.iterations >= 3
    steps = np.diff(report.trace)
    assert steps.min() >= -1e-9
    assert steps[0] > 1e-4
    assert report.best_iteration == report.iterations == len(report.trace) - 1
    assert model.log_prob(z, theta).mean() == pytest.approx(report.log_likelihood, abs=1e-11)
    assert model.fit_method == "HIERF" and report.stages == ()


def test_joint_em_is_the_same_for_any_number_of_threads():
    rng = np.random.default_rng(32)
    truth = random_hier(rng, 3, 3)
    z, theta, _ = truth.sample(6000, rng)
    start = _perturbed_start(truth, rng)
    controls = em_controls(min_effective_size=20, max_iterations=12)
    for family in (HIERF_FAMILY, HIERI_FAMILY):
        runs = [
            run_fit(family, start, z, theta, controls, n_jobs=n_jobs, chunk_rows=1000)
            for n_jobs in (1, 2, 5)
        ]
        for model, report in runs[1:]:
            assert report == runs[0][1]
            assert model.to_json() == runs[0][0].to_json()


# ----- HIERI: isolated two-stage fit -------------------------------------------------------


@pytest.fixture(scope="module")
def isolated_fit():
    rng = np.random.default_rng(33)
    truth = random_hier(rng, 3, 3)
    z, theta, _ = truth.sample(4000, rng)
    start = _perturbed_start(truth, rng)
    controls = em_controls(min_effective_size=20)
    seed = {"master_seed": 1, "stream": "test", "keys": [3, 0]}
    model, report = HIERI_FAMILY.run(start, z, theta, controls, seed=seed)
    return truth, z, theta, start, controls, model, report


def test_isolated_fit_reports_both_stages(isolated_fit):
    _, z, theta, _, _, model, report = isolated_fit
    first, second = report.stages
    assert (first.family, second.family) == ("HIERI-stage1", "HIERI-stage2")
    assert report.family == "HIERI" and model.fit_method == "HIERI"
    assert first.status == second.status == report.status == CONVERGED
    assert report.iterations == first.iterations + second.iterations
    assert first.iterations >= 3 and second.iterations >= 3
    # The number of updates on the way to the returned model, not an index in the trace.
    assert report.best_iteration == first.best_iteration + second.best_iteration
    assert report.best_iteration == report.iterations and len(report.trace) == 1
    assert report.n_reinitializations == 0 and report.safeguards == () and not report.flagged
    assert second.n_prior_reinitializations == 0 and second.prior_safeguards == ()
    assert report.n_points == 4000 and report.seed == first.seed == second.seed
    # The reported value is the joint log-likelihood of the final model.
    joint = model.log_prob(z, theta).mean()
    assert report.log_likelihood == pytest.approx(joint, abs=1e-11)
    assert report.trace == (report.log_likelihood,)
    record = json.loads(json.dumps(report.to_dict()))
    assert [stage["family"] for stage in record["stages"]] == ["HIERI-stage1", "HIERI-stage2"]
    assert record["stages"][1]["trace"] == list(second.trace)
    assert record["flagged"] is False and record["stages"][0]["flagged"] is False


def test_stage_one_is_em_for_the_gaussian_mixture_of_z(isolated_fit):
    _, z, theta, start, controls, model, report = isolated_fit
    first = report.stages[0]
    assert np.diff(first.trace).min() >= -1e-9
    # Its objective is the log-likelihood of z alone, and the final parents reach it.
    gauss = np.stack(
        [stats.multivariate_normal(model.mean[j], model.cov[j]).logpdf(z) for j in range(3)], axis=1
    )
    marginal = special.logsumexp(np.log(model.weights) + gauss, axis=1).mean()
    assert first.log_likelihood == pytest.approx(marginal, abs=1e-10)

    # scikit-learn from the same start, for the same number of updates.
    few = 5
    stage = HierFamily("HIERI", 3, STAGE_1)
    ours, _ = run_em(stage, start, z, theta, em_controls(max_iterations=few, stop_tolerance=0.0))
    reference = GaussianMixture(
        n_components=3,
        covariance_type="full",
        tol=0.0,
        reg_covar=0.0,
        max_iter=few,
        weights_init=start.weights,
        means_init=start.mean,
        precisions_init=np.linalg.inv(start.cov),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reference.fit(z)
    np.testing.assert_allclose(ours.weights, reference.weights_, rtol=1e-8)
    np.testing.assert_allclose(ours.mean, reference.means_, rtol=1e-8)
    np.testing.assert_allclose(ours.cov, reference.covariances_, rtol=1e-7, atol=1e-9)
    # Stage 1 does not touch the children.
    for name in ("child_weights", "mu", "kappa"):
        np.testing.assert_array_equal(getattr(ours, name), getattr(start, name))


def test_stage_two_never_decreases_its_objective(isolated_fit):
    _, z, theta, start, controls, model, report = isolated_fit
    second = report.stages[1]
    steps = np.diff(second.trace)
    assert steps.min() >= -1e-9 and steps[0] > 1e-5

    # The objective: (1 / N) sum_n sum_j a_nj log sum_k pi_jk vM_jk(theta_n), with the
    # responsibilities a_nj of the Gaussian mixture of z alone (thesis eq. 3.21).
    gauss, leaf = _reference_parts(model, z, theta)
    weighted = np.log(model.weights) + gauss
    a = np.exp(weighted - special.logsumexp(weighted, axis=1)[:, None])
    objective = (a * special.logsumexp(leaf, axis=2)).sum(axis=1).mean()
    assert second.log_likelihood == pytest.approx(objective, abs=1e-10)

    # Stage 2 does not touch the parents.
    stage_one = run_em(HierFamily("HIERI", 3, STAGE_1), start, z, theta, controls)[0]
    for name in ("weights", "mean", "cov"):
        np.testing.assert_array_equal(getattr(model, name), getattr(stage_one, name))

    # Each local mixture has its own objective, and none of them decreases.
    stage = HierFamily("HIERI", 3, STAGE_2)
    current = stage_one
    previous = (a * special.logsumexp(_reference_parts(current, z, theta)[1], axis=2)).sum(axis=0)
    one_update = em_controls(min_effective_size=20, max_iterations=1, stop_tolerance=0.0)
    for _ in range(6):
        current, _ = run_em(stage, current, z, theta, one_update)
        local = (a * special.logsumexp(_reference_parts(current, z, theta)[1], axis=2)).sum(axis=0)
        assert np.all(local >= previous - 1e-9)
        previous = local


def test_stage_two_is_weighted_von_mises_em_inside_each_parent(isolated_fit):
    _, z, theta, start, _, _, _ = isolated_fit
    gauss, leaf = _reference_parts(start, z, theta)
    weighted = np.log(start.weights) + gauss
    a = np.exp(weighted - special.logsumexp(weighted, axis=1)[:, None])
    within = np.exp(leaf - special.logsumexp(leaf, axis=2)[:, :, None])
    tau = a[:, :, None] * within
    n_jk = tau.sum(axis=0)
    resultant = np.einsum("njk,nc->jkc", tau, unit(theta))

    one_update = em_controls(min_effective_size=20, max_iterations=1, stop_tolerance=0.0)
    ours, _ = run_em(HierFamily("HIERI", 3, STAGE_2), start, z, theta, one_update)
    np.testing.assert_allclose(ours.child_weights, n_jk / a.sum(axis=0)[:, None], rtol=1e-10)
    np.testing.assert_allclose(
        ours.mu, np.arctan2(resultant[:, :, 1], resultant[:, :, 0]), atol=1e-10
    )
    np.testing.assert_allclose(
        mean_resultant_length(ours.kappa), np.linalg.norm(resultant, axis=2) / n_jk, atol=1e-10
    )


def test_isolated_plug_in_cannot_be_used_as_one_em_run(isolated_fit):
    _, z, theta, start, controls, _, _ = isolated_fit
    with pytest.raises(TypeError, match="two stages"):
        run_em(HIERI_FAMILY, start, z, theta, controls)
    with pytest.raises(ValueError, match="needs a model"):
        HierFamily("HIERI", 3, STAGE_2).m_step({}, _context(controls, z), None)
    with pytest.raises(ValueError, match="children"):
        run_em(hier_family("HIERF", 2), start, z, theta, controls)


def test_iteration_limit_applies_to_each_stage(isolated_fit):
    _, z, theta, start, _, _, _ = isolated_fit
    controls = em_controls(min_effective_size=20, max_iterations=4, stop_tolerance=0.0)
    model, report = HIERI_FAMILY.run(start, z, theta, controls)
    assert report.status == MAX_ITERATIONS
    assert [stage.iterations for stage in report.stages] == [4, 4]
    assert report.iterations == 8
    assert report.log_likelihood == pytest.approx(model.log_prob(z, theta).mean(), abs=1e-11)


def test_full_fit_started_at_the_isolated_solution_is_at_least_as_good(isolated_fit):
    _, z, theta, _, controls, model, report = isolated_fit
    full, full_report = run_em(HIERF_FAMILY, model, z, theta, controls)
    assert full_report.trace[0] == pytest.approx(report.log_likelihood, abs=1e-11)
    assert np.diff(full_report.trace).min() >= -1e-9
    assert full_report.log_likelihood >= report.log_likelihood
    assert full.fit_method == "HIERF"


# ----- initialization and the multi-start fit ----------------------------------------------


def test_hierarchical_kmeans_recovers_parents_and_children():
    rng = np.random.default_rng(34)
    truth = _separated_hier(rng)
    z, theta, labels, children = truth.sample(3000, rng, return_children=True)
    parents, found = hierarchical_kmeans(
        z, theta, 3, 3, np.random.default_rng(2), init_controls(), 1e-6
    )
    pairs = {(int(a), int(b)) for a, b in zip(parents.labels, labels, strict=True)}
    assert len(pairs) == 3
    for j in range(3):
        rows = labels == j
        inside = {(int(a), int(b)) for a, b in zip(found[rows], children[rows], strict=True)}
        # A few points of one direction cluster may fall nearer to its neighbour.
        counts = np.array(
            [
                [np.sum((found[rows] == a) & (children[rows] == b)) for b in range(3)]
                for a in range(3)
            ]
        )
        assert len(inside) >= 3 and counts.max(axis=1).sum() >= 0.99 * rows.sum()
    assert found.min() == 0 and found.max() == 2

    # One child per parent: nothing to split. A parent smaller than L is not split either.
    _, single = hierarchical_kmeans(z, theta, 3, 1, np.random.default_rng(1), init_controls(), 1e-6)
    assert np.all(single == 0)
    tiny_z = np.concatenate([z[labels == 0][:300], z[labels == 1][:2]])
    tiny_theta = np.concatenate([theta[labels == 0][:300], theta[labels == 1][:2]])
    tiny_parents, tiny = hierarchical_kmeans(
        tiny_z, tiny_theta, 2, 3, np.random.default_rng(1), init_controls(), 1e-6
    )
    small = tiny_parents.labels == tiny_parents.labels[-1]
    assert small.sum() == 2 and np.all(tiny[small] == 0)


def test_both_fits_start_from_the_same_model():
    rng = np.random.default_rng(35)
    truth = _separated_hier(rng)
    z, theta, _ = truth.sample(3000, rng)
    controls = em_controls(min_effective_size=20)
    starts = [
        first_model(family, 3, z, theta, np.random.default_rng(4), controls, init_controls())
        for family in (HIERF_FAMILY, HIERI_FAMILY)
    ]
    for name in ("weights", "mean", "cov", "child_weights", "mu", "kappa"):
        np.testing.assert_array_equal(
            getattr(starts[0].model, name), getattr(starts[1].model, name)
        )
    assert [start.model.fit_method for start in starts] == ["HIERF", "HIERI"]
    assert starts[0].safeguards == frozenset() and starts[0].n_reinitialized == 0
    # With the true partition the first model is close to the truth.
    gap = truth.log_prob(z, theta).mean() - starts[0].model.log_prob(z, theta).mean()
    assert abs(gap) < 0.05


@pytest.fixture(scope="module")
def recovered():
    rng = np.random.default_rng(36)
    truth = _separated_hier(rng)
    z, theta, _ = truth.sample(9000, rng)
    held_out = truth.sample(9000, rng)
    controls = em_controls(min_effective_size=20)
    start = init_controls(
        subsample_size=3000, n_short_runs=4, short_run_iterations=5, n_full_runs=2
    )
    results = {
        name: fit(name, 3, z, theta, controls, 20261115, init_controls=start)
        for name in ("HIERF", "HIERI")
    }
    return truth, z, theta, held_out, controls, start, results


@pytest.mark.parametrize("name", ["HIERF", "HIERI"])
def test_fit_recovers_a_well_separated_model(recovered, name):
    truth, z, theta, (z_new, theta_new, _), _, _, results = recovered
    result = results[name]
    model = result.model
    assert isinstance(model, HIER) and model.fit_method == name
    assert (model.K, model.L) == (3, 3)
    assert result.report.status == CONVERGED and result.report.family == name
    assert result.report.log_likelihood >= truth.log_prob(z, theta).mean() - 1e-3
    gap = truth.log_prob(z_new, theta_new).mean() - model.log_prob(z_new, theta_new).mean()
    assert 0.0 <= gap < 0.03
    # Parameters, after matching the parents by their mean and the children by direction.
    order = np.argmin(
        np.linalg.norm(truth.mean[:, None, :2] - model.mean[None, :, :2], axis=2), axis=1
    )
    assert sorted(order.tolist()) == [0, 1, 2]
    np.testing.assert_allclose(model.weights[order], truth.weights, atol=0.02)
    np.testing.assert_allclose(model.mean[order], truth.mean, atol=1.0)
    for j, i in enumerate(order):
        children = np.argsort(model.mu[i])
        np.testing.assert_allclose(model.mu[i, children], np.sort(truth.mu[j]), atol=0.1)
        np.testing.assert_allclose(model.kappa[i, children], 10.0, rtol=0.25)
        np.testing.assert_allclose(model.child_weights[i, children], 1 / 3, atol=0.04)


def test_fit_runs_the_short_and_full_stages_for_both_fits(recovered):
    _, z, theta, _, _, start, results = recovered
    for name, result in results.items():
        assert len(result.short_reports) == 4 and len(result.full_reports) == 2
        for run, report in enumerate(result.short_reports):
            assert report.n_points == 3000 and report.seed["keys"] == [3, run]
            limit = start.short_run_iterations * (2 if name == "HIERI" else 1)
            assert report.iterations <= limit
        short = np.array([report.log_likelihood for report in result.short_reports])
        best = np.argsort(-short, kind="stable")[:2]
        assert [report.seed["keys"][1] for report in result.full_reports] == best.tolist()
        assert result.report.log_likelihood == max(r.log_likelihood for r in result.full_reports)
        # Runs are ranked by the joint log-likelihood for both fits.
        assert result.model.log_prob(z, theta).mean() == pytest.approx(
            result.report.log_likelihood, abs=1e-11
        )
    for report in results["HIERI"].short_reports + results["HIERI"].full_reports:
        assert len(report.stages) == 2
        assert all(stage.iterations <= 1000 for stage in report.stages)
    for report in results["HIERI"].short_reports:
        assert all(stage.iterations <= start.short_run_iterations for stage in report.stages)
    # Both fits use the same seeds, so their short runs start from the same models.
    assert [r.seed for r in results["HIERF"].short_reports] == [
        r.seed for r in results["HIERI"].short_reports
    ]


def test_full_fit_is_at_least_as_good_from_the_isolated_solution(recovered):
    _, z, theta, _, controls, _, results = recovered
    isolated = results["HIERI"]
    _, report = run_em(HIERF_FAMILY, isolated.model, z, theta, controls)
    assert report.log_likelihood >= isolated.report.log_likelihood
    assert report.status == CONVERGED
    assert np.all(np.diff(report.trace) >= -1e-9)


@pytest.mark.parametrize("name", ["HIERF", "HIERI"])
def test_fit_is_fixed_by_the_master_seed(recovered, name):
    _, z, theta, _, controls, start, results = recovered
    again = fit(name, 3, z, theta, controls, 20261115, init_controls=start, n_jobs=3)
    assert again.model.to_json() == results[name].model.to_json()
    assert again.full_reports == results[name].full_reports
    assert again.short_reports == results[name].short_reports
    other = fit(name, 3, z, theta, controls, 7, init_controls=start)
    short = [report.log_likelihood for report in results[name].short_reports]
    assert [report.log_likelihood for report in other.short_reports] != short


# Log-likelihoods of the fits of ``recovered`` with the streams (master seed, name, K, run),
# recorded before the stream keys were added. Order: kept run, full runs, short runs.
RECORDED = {
    "HIERF": (
        -10.470205807659898,
        [-10.470205807659898, -10.470205807659898],
        [-10.446521547600103, -10.446521175118166, -10.446521547600103, -10.446521175118166],
        [2, 2],
    ),
    "HIERI": (
        -10.470205397645186,
        [-10.470205397645186, -10.470205397645186],
        [-10.446521191143102, -10.446521175118166, -10.446521191143102, -10.446521175118166],
        [5, 5],
    ),
}


@pytest.mark.parametrize("name", ["HIERF", "HIERI"])
def test_fit_without_stream_keys_is_the_recorded_fit(recovered, name):
    _, z, theta, _, controls, start, results = recovered
    result = results[name]
    kept, full, short, iterations = RECORDED[name]
    assert result.report.log_likelihood == pytest.approx(kept, abs=1e-12)
    assert result.report.seed["keys"] == [3, 1] and "stream_keys" not in result.report.seed
    assert [r.log_likelihood for r in result.full_reports] == pytest.approx(full, abs=1e-12)
    assert [r.log_likelihood for r in result.short_reports] == pytest.approx(short, abs=1e-12)
    assert [r.iterations for r in result.full_reports] == iterations
    empty = fit(name, 3, z, theta, controls, 20261115, init_controls=start, stream_keys=())
    assert empty.model.to_json() == result.model.to_json()
    assert empty.full_reports == result.full_reports
    assert empty.short_reports == result.short_reports

    keyed = fit(name, 3, z, theta, controls, 20261115, init_controls=start, stream_keys=(7,))
    assert [r.seed["keys"] for r in keyed.short_reports] == [[3, run, 7] for run in range(4)]
    assert all(r.seed["stream_keys"] == [7] for r in keyed.short_reports + keyed.full_reports)
    assert all(stage.seed["stream_keys"] == [7] for stage in keyed.report.stages)
    assert [r.log_likelihood for r in keyed.short_reports] != [
        r.log_likelihood for r in result.short_reports
    ]


# ----- safeguards --------------------------------------------------------------------------


def test_reseeded_child_concentration():
    # L equal arcs of a uniform circle: R = sin(pi / L) / (pi / L).
    for n_children in (2, 3, 6):
        kappa = reseeded_child_kappa(n_children, 1e-6, 1e3)
        half = np.pi / n_children
        assert mean_resultant_length(kappa) == pytest.approx(np.sin(half) / half, abs=1e-12)
    # One child: the uniform law, as for the independent family.
    assert reseeded_child_kappa(1, 1e-6, 1e3) == 1e-6
    assert reseeded_child_kappa(3, 1e-6, 2.0) == 2.0


def test_failed_parent_is_reseeded_with_all_its_children():
    rng = np.random.default_rng(37)
    truth = random_hier(rng, 3, 3)
    z, theta, _ = truth.sample(900, rng)
    leaf = np.zeros((900, 3, 3))
    leaf[np.arange(900), rng.integers(2, size=900) * 2, rng.integers(3, size=900)] = 1.0
    leaf[:5] = 0.0
    leaf[:5, 1, 0] = 1.0  # parent 1 has 5 points, below the minimum of 20
    controls = em_controls(min_effective_size=20)
    worst = (rng.normal(size=(4, 3)), np.array([7.0, 0.5, -0.5, 1.0]))
    previous = truth
    result = _m_step(HIERF_FAMILY, z, theta, leaf, controls, previous=previous, worst=worst)
    model = result.model
    assert result.n_reinitialized == 1
    assert result.safeguards == frozenset({REINITIALIZATION})
    np.testing.assert_array_equal(model.mean[1], worst[0][0])
    np.testing.assert_array_equal(model.cov[1], global_covariance(z, 1e-6))
    # Mass of an average parent before the weights are rescaled.
    mass = leaf.sum(axis=(0, 2)) / 900
    mass[1] = 1.0 / 3.0
    np.testing.assert_allclose(model.weights, mass / mass.sum(), rtol=1e-12)
    # Children: equal weights, directions spread evenly from the seed direction.
    np.testing.assert_array_equal(model.child_weights[1], np.full(3, 1 / 3))
    seed_direction = 7.0 - 2.0 * np.pi
    expected = seed_direction + 2.0 * np.pi * np.arange(3) / 3
    np.testing.assert_allclose(np.exp(1j * model.mu[1]), np.exp(1j * expected), atol=1e-12)
    assert np.all(np.abs(model.mu[1]) <= np.pi)
    np.testing.assert_array_equal(model.kappa[1], reseeded_child_kappa(3, 1e-6, 1e3))
    # The other parents are fitted as usual.
    healthy = _m_step(HIERF_FAMILY, z[5:], theta[5:], leaf[5:][:, [0, 2]], controls).model
    np.testing.assert_allclose(model.mean[[0, 2]], healthy.mean, rtol=1e-10)
    np.testing.assert_allclose(model.kappa[[0, 2]], healthy.kappa, rtol=1e-9)

    # Stage 1 of the isolated fit re-seeds the children with their parent as well, and
    # keeps the children of the other parents.
    stage = HierFamily("HIERI", 3, STAGE_1)
    first = _m_step(stage, z, theta, leaf, controls, previous=previous, worst=worst).model
    np.testing.assert_array_equal(first.mu[1], model.mu[1])
    np.testing.assert_array_equal(first.kappa[1], model.kappa[1])
    np.testing.assert_array_equal(first.kappa[[0, 2]], previous.kappa[[0, 2]])
    np.testing.assert_array_equal(first.mean, model.mean)


@pytest.mark.parametrize("family", [HIERF_FAMILY, HIERI_FAMILY])
def test_dead_parent_in_a_run_comes_back_with_distinct_children(family):
    # Parent 2 of the start is 5 km from all data. It is re-seeded at the cluster that no
    # parent covers, and its three children must separate again.
    rng = np.random.default_rng(38)
    truth = _separated_hier(rng)
    z, theta, _ = truth.sample(9000, rng)
    far = truth.mean.copy()
    far[2] += np.array([5000.0, 0.0, 0.0])
    start = HIER(truth.weights, far, truth.cov, truth.child_weights, truth.mu, truth.kappa)
    controls = em_controls(min_effective_size=20)
    model, report = run_fit(family, start, z, theta, controls)
    assert report.status == CONVERGED
    assert report.n_reinitializations == 1
    assert REINITIALIZATION in report.safeguards
    # The last update was clean, but a fit with a re-seeding is flagged.
    assert report.safeguards_final == () and report.flagged
    if family is HIERI_FAMILY:
        # Stage 1 made the re-seeding. Stage 2 counts from zero and shows it as history.
        first, second = report.stages
        assert first.n_reinitializations == 1 and first.flagged
        assert second.n_reinitializations == 0 and second.safeguards == ()
        assert second.n_prior_reinitializations == 1
        assert second.prior_safeguards == (REINITIALIZATION,) and second.flagged
        assert report.n_prior_reinitializations == 0 and report.prior_safeguards == ()
    assert report.log_likelihood >= truth.log_prob(z, theta).mean() - 1e-3
    np.testing.assert_allclose(model.mean[2], truth.mean[2], atol=1.0)
    np.testing.assert_allclose(np.sort(model.mu[2]), np.sort(truth.mu[2]), atol=0.1)
    np.testing.assert_allclose(model.kappa[2], 10.0, rtol=0.25)


def test_empty_child_is_reseeded_inside_its_parent():
    rng = np.random.default_rng(39)
    truth = random_hier(rng, 2, 3)
    z, theta, _ = truth.sample(600, rng)
    leaf = np.zeros((600, 2, 3))
    leaf[np.arange(600), rng.integers(2, size=600), rng.integers(2, size=600)] = 1.0
    # Child 2 is empty in both parents.
    controls = em_controls(min_effective_size=20)
    worst = (rng.normal(size=(3, 3)), np.array([4.0, -1.0, 0.25]))
    result = _m_step(HIERF_FAMILY, z, theta, leaf, controls, previous=truth, worst=worst)
    model = result.model
    assert result.n_reinitialized == 2
    assert result.safeguards == frozenset({CHILD_REINITIALIZATION})
    # Seeds in parent order: the direction of the next worst observation, kappa_min.
    np.testing.assert_allclose(model.mu[:, 2], [4.0 - 2.0 * np.pi, -1.0], atol=1e-12)
    np.testing.assert_array_equal(model.kappa[:, 2], controls.kappa_min)
    # Mass 1 / L before the child weights of the parent are rescaled.
    n_jk = leaf.sum(axis=0)
    expected = n_jk / n_jk.sum(axis=1, keepdims=True)
    expected[:, 2] = 1.0 / 3.0
    expected /= expected.sum(axis=1, keepdims=True)
    np.testing.assert_allclose(model.child_weights, expected, rtol=1e-12)
    assert model.child_weights[0, 2] == pytest.approx(0.25, rel=1e-12)
    # The parents and the other children are fitted as usual.
    np.testing.assert_allclose(model.weights, leaf.sum(axis=(0, 2)) / 600, rtol=1e-12)
    for j in range(2):
        rows = leaf[:, j].sum(axis=1) > 0
        np.testing.assert_allclose(model.mean[j], z[rows].mean(axis=0), rtol=1e-10)


def test_empty_child_in_a_run_is_reseeded_and_counted():
    # One child of the start is so concentrated and so far from all directions that its
    # density underflows to zero: it gets no mass at all.
    rng = np.random.default_rng(40)
    centers = np.array([[-1.0, 0.0, 1.0]])
    truth = HIER(
        np.ones(1),
        np.array([[50.0, 30.0, 2.5]]),
        np.diag([60.0, 40.0, 0.3])[None],
        np.full((1, 3), 1 / 3),
        centers,
        np.full((1, 3), 12.0),
    )
    z, theta, _ = truth.sample(3000, rng)
    keep = np.abs(theta) < 1.7
    z, theta = z[keep], theta[keep]
    start = HIER(
        np.ones(1),
        truth.mean,
        truth.cov,
        np.full((1, 3), 1 / 3),
        np.array([[-1.0, 0.0, np.pi]]),
        np.array([[12.0, 12.0, 1000.0]]),
    )
    assert np.all(start.leaf_responsibilities(z, theta)[:, 0, 2] == 0.0)
    controls = em_controls(min_effective_size=20)
    model, report = run_em(HIERF_FAMILY, start, z, theta, controls)
    assert report.status == CONVERGED
    assert report.n_reinitializations == 1
    assert CHILD_REINITIALIZATION in report.safeguards
    assert REINITIALIZATION not in report.safeguards
    assert report.safeguards_final == () and report.flagged
    # The re-seeded child took the third direction cluster.
    np.testing.assert_allclose(np.sort(model.mu[0]), centers[0], atol=0.1)
    assert model.log_prob(z, theta).mean() == pytest.approx(report.log_likelihood, abs=1e-11)

    # With a budget of zero the same re-seeding ends the run as a numerical failure.
    none = em_controls(min_effective_size=20, max_reinitializations=0)
    _, failed = run_em(HIERF_FAMILY, start, z, theta, none)
    assert failed.status == NUMERICAL_FAILURE and failed.n_reinitializations == 1


def test_children_have_no_minimum_size_and_their_weight_floor_is_flagged():
    rng = np.random.default_rng(41)
    truth = random_hier(rng, 2, 3)
    z, theta, _ = truth.sample(800, rng)
    leaf = np.zeros((800, 2, 3))
    leaf[np.arange(800), rng.integers(2, size=800), rng.integers(2, size=800)] = 1.0
    # Child 2 of parent 0: three points only (far below the parent minimum of 20), and
    # child 2 of parent 1: almost no mass.
    rows = np.flatnonzero(leaf[:, 0].sum(axis=1) > 0)[:3]
    leaf[rows] = 0.0
    leaf[rows, 0, 2] = 1.0
    rows = np.flatnonzero(leaf[:, 1].sum(axis=1) > 0)[:40]
    leaf[rows, 1, 2] = 1e-12
    leaf[rows, 1, 0] -= 1e-12
    controls = em_controls(min_effective_size=20)
    result = _m_step(HIERF_FAMILY, z, theta, leaf, controls, previous=truth)
    assert result.n_reinitialized == 0
    assert result.safeguards == frozenset({CHILD_WEIGHT_FLOOR})
    model = result.model
    n_0 = leaf[:, 0].sum()
    assert model.child_weights[0, 2] == pytest.approx(3.0 / n_0, rel=1e-12)
    assert model.child_weights[1, 2] == pytest.approx(controls.weight_floor)
    np.testing.assert_allclose(model.child_weights.sum(axis=1), 1.0, atol=1e-15)


def test_kappa_bound_and_zero_resultant_of_a_child_are_flagged():
    rng = np.random.default_rng(42)
    truth = random_hier(rng, 1, 2)
    z, _, _ = truth.sample(600, rng)
    # Child 0 sees one direction only (R = 1). Child 1 sees ordinary directions.
    theta = np.where(np.arange(600) < 300, 0.75, rng.uniform(-np.pi, np.pi, size=600))
    leaf = np.zeros((600, 1, 2))
    leaf[:300, 0, 0] = 1.0
    leaf[300:, 0, 1] = 1.0
    controls = em_controls(min_effective_size=20)
    result = _m_step(hier_family("HIERF", 2), z, theta, leaf, controls, previous=truth)
    assert result.safeguards == frozenset({KAPPA_CLIP}) and result.n_reinitialized == 0
    assert result.model.kappa[0, 0] == controls.kappa_max
    assert result.model.mu[0, 0] == pytest.approx(0.75)

    # A resultant of exactly zero: the previous mean direction is kept, with kappa_min.
    family = hier_family("HIERF", 2)
    stats_ = family.statistics(family.prepare(z, theta), leaf.reshape(600, 2))
    stats_["child"][1, 1:] = 0.0
    zero = family.m_step(stats_, _context(controls, z), truth)
    assert zero.safeguards == frozenset({KAPPA_CLIP}) and zero.n_reinitialized == 0
    assert zero.model.mu[0, 1] == truth.mu[0, 1]
    assert zero.model.kappa[0, 1] == controls.kappa_min
    assert zero.model.child_weights[0, 1] == pytest.approx(0.5)


def test_stage_two_with_a_parent_without_mass_is_a_numerical_failure():
    rng = np.random.default_rng(43)
    truth = random_hier(rng, 2, 3)
    z, theta, _ = truth.sample(500, rng)
    far = truth.mean + np.array([[0.0, 0.0, 0.0], [5000.0, 0.0, 0.0]])
    dead = HIER(truth.weights, far, truth.cov, truth.child_weights, truth.mu, truth.kappa)
    controls = em_controls(min_effective_size=20)
    model, report = run_em(HierFamily("HIERI", 3, STAGE_2), dead, z, theta, controls)
    assert report.status == NUMERICAL_FAILURE
    assert model is dead and len(report.trace) == 1


def test_isolated_fit_with_bad_data_raises():
    rng = np.random.default_rng(44)
    truth = random_hier(rng, 2, 3)
    z, theta, _ = truth.sample(500, rng)
    theta[17] = np.nan
    controls = em_controls(min_effective_size=20)
    for family in (HIERI_FAMILY, HIERF_FAMILY):
        with pytest.raises(ValueError, match="theta holds 1 non-finite"):
            run_fit(family, truth, z, theta, controls)


def test_isolated_fit_without_a_finite_start_fails_in_stage_one():
    rng = np.random.default_rng(44)
    truth = random_hier(rng, 2, 3)
    z, theta, _ = truth.sample(500, rng)
    far = HIER(
        truth.weights, truth.mean + 1e200, truth.cov, truth.child_weights, truth.mu, truth.kappa
    )
    model, report = HIERI_FAMILY.run(far, z, theta, em_controls(min_effective_size=20))
    assert report.status == NUMERICAL_FAILURE and report.flagged
    assert len(report.stages) == 1 and report.stages[0].status == NUMERICAL_FAILURE
    assert not np.isfinite(report.log_likelihood)
    assert "iterate 0" in report.error and "joint log-likelihood" in report.error


def test_isolated_fit_reports_the_counts_of_both_stages_and_its_history():
    # Stage 1 re-seeds the dead parent 2. Each stage has its own budget of one re-seeding.
    rng = np.random.default_rng(38)
    truth = _separated_hier(rng)
    z, theta, _ = truth.sample(9000, rng)
    far = truth.mean.copy()
    far[2] += np.array([5000.0, 0.0, 0.0])
    start = HIER(truth.weights, far, truth.cov, truth.child_weights, truth.mu, truth.kappa)
    controls = em_controls(min_effective_size=20, max_reinitializations=1)
    model, report = HIERI_FAMILY.run(
        start,
        z,
        theta,
        controls,
        prior_safeguards=[KAPPA_CLIP],
        prior_reinitializations=3,
    )
    first, second = report.stages
    assert report.status == CONVERGED
    assert (first.n_reinitializations, second.n_reinitializations) == (1, 0)
    assert report.n_reinitializations == 1 and report.safeguards == (REINITIALIZATION,)
    # History before the fit, and for stage 2 also stage 1.
    assert report.n_prior_reinitializations == first.n_prior_reinitializations == 3
    assert report.prior_safeguards == first.prior_safeguards == (KAPPA_CLIP,)
    assert second.n_prior_reinitializations == 4
    assert second.prior_safeguards == (KAPPA_CLIP, REINITIALIZATION)
    assert report.flagged and first.flagged and second.flagged
    record = json.loads(json.dumps(report.to_dict()))
    assert record["n_reinitializations"] == 1 and record["n_prior_reinitializations"] == 3
    assert record["stages"][1]["n_prior_reinitializations"] == 4
    assert record["stages"][1]["prior_safeguards"] == [KAPPA_CLIP, REINITIALIZATION]
    assert record["stages"][1]["flagged"] is True

    # Re-seedings of the update that built the start count for the budget of stage 1.
    _, counted = HIERI_FAMILY.run(start, z, theta, controls, initial_reinitializations=1)
    assert counted.status == NUMERICAL_FAILURE and len(counted.stages) == 1
    assert counted.n_reinitializations == 2 and "budget" in counted.error


@pytest.mark.parametrize("family", [HIERF_FAMILY, HIERI_FAMILY])
def test_model_that_cannot_be_built_ends_the_fit_as_a_numerical_failure(family, monkeypatch):
    # From the third child update on, the concentrations are NaN. The constructor of the
    # model rejects them, and the fit must end with the best iterate so far.
    rng = np.random.default_rng(45)
    truth = random_hier(rng, 2, 3)
    z, theta, _ = truth.sample(3000, rng)
    start = _perturbed_start(truth, rng)
    controls = em_controls(min_effective_size=20, stop_tolerance=0.0, max_iterations=6)
    calls = []

    def broken(*args, **kwargs):
        mu, kappa, clipped = von_mises_update(*args, **kwargs)
        calls.append(1)
        if len(calls) >= 3:
            kappa = np.full_like(kappa, np.nan)
        return mu, kappa, clipped

    monkeypatch.setattr(hierarchical, "von_mises_update", broken)
    model, report = run_fit(family, start, z, theta, controls)
    assert report.status == NUMERICAL_FAILURE and report.flagged
    assert "kappa is not finite" in report.error
    last = report.stages[-1] if report.stages else report
    assert last.iterations == 2 and last.best_iteration == 2
    assert np.all(np.isfinite(model.kappa))
    assert np.isfinite(report.log_likelihood)
    assert model.log_prob(z, theta).mean() == pytest.approx(report.log_likelihood, abs=1e-11)
    with pytest.raises(NumericalFailure, match="kappa is not finite"):
        _m_step(HIERF_FAMILY, z, theta, truth.leaf_responsibilities(z, theta), controls, truth)


def test_stage_names():
    assert HierFamily("HIERF", 3, JOINT).name == "HIERF"
    assert HierFamily("HIERI", 3, STAGE_1).name == "HIERI-stage1"
    assert HierFamily("HIERI", 3, STAGE_2).name == "HIERI-stage2"
    with pytest.raises(ValueError, match="unknown stage"):
        HierFamily("HIERI", 3, "stage3")
    with pytest.raises(ValueError, match="unknown fit method"):
        HierFamily("HIER", 3, JOINT)
