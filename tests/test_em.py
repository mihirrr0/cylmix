"""The EM loop, its M-step building blocks and its safeguards."""

import json
from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from scipy import optimize, stats

import cylmix.models.cylindrical as cylindrical
from cylmix.distributions import inverse_mean_resultant_length, mean_resultant_length
from cylmix.em import (
    CHILD_REINITIALIZATION,
    CHILD_WEIGHT_FLOOR,
    CONVERGED,
    COVARIANCE_FLOOR,
    KAPPA_CLIP,
    MAX_ITERATIONS,
    NUMERICAL_FAILURE,
    REINITIALIZATION,
    WEIGHT_FLOOR,
    EMControls,
    FitReport,
    MStepContext,
    NumericalFailure,
    add_stats,
    check_finite_data,
    chunk_bounds,
    component_mass,
    floor_eigenvalues,
    global_covariance,
    project_weights,
    run_em,
    von_mises_update,
)
from cylmix.models import CYL, CYL_FAMILY, IND, IND_FAMILY
from model_helpers import NUMERICS, em_controls, random_cyl, random_ind, random_parts, unit

FAMILIES = {"IND": IND_FAMILY, "CYL": CYL_FAMILY}


def _context(controls, z, worst=None):
    def worst_points(m):
        if worst is None:
            raise AssertionError("no component should fail in this test")
        return worst[0][:m], worst[1][:m]

    return MStepContext(
        controls=controls,
        n_points=z.shape[0],
        global_cov=global_covariance(z, controls.covariance_eigenvalue_floor),
        worst_points=worst_points,
    )


def _m_step(family, z, theta, resp, controls, previous=None, worst=None):
    stats_ = family.statistics(family.prepare(z, theta), resp)
    return family.m_step(stats_, _context(controls, z, worst), previous)


def _perturbed_start(truth, rng, family):
    """A start near the truth, so that no component dies on small data."""
    alpha = truth.alpha + rng.normal(size=truth.alpha.shape) * np.array([3.0, 3.0, 0.2])
    mu = truth.mu + rng.normal(size=truth.K) * 0.3
    weights = np.full(truth.K, 1.0 / truth.K)
    if family == "CYL":
        return CYL(weights, alpha, np.zeros_like(truth.B), truth.cov * 1.5, mu, truth.kappa * 0.7)
    return IND(weights, alpha, truth.cov * 1.5, mu, truth.kappa * 0.7)


# ----- controls ----------------------------------------------------------------------------


def test_controls_come_from_the_config_file():
    controls = EMControls.from_yaml(NUMERICS)
    assert controls == EMControls(
        max_iterations=1000,
        stop_tolerance=1e-6,
        weight_floor=1e-9,
        covariance_eigenvalue_floor=1e-6,
        ridge=1e-6,
        kappa_min=1e-6,
        kappa_max=1e3,
        min_effective_size=200,
        max_reinitializations=100,
    )
    with pytest.raises(FrozenInstanceError):
        controls.ridge = 0.0
    assert em_controls(min_effective_size=5).min_effective_size == 5


# ----- building blocks ---------------------------------------------------------------------


def test_chunk_bounds_and_add_stats():
    assert chunk_bounds(10, 4) == [(0, 4), (4, 8), (8, 10)]
    assert chunk_bounds(8, 4) == [(0, 4), (4, 8)]
    assert chunk_bounds(0, 4) == []
    first = {"a": np.array([1.0, 2.0])}
    total = add_stats([first, {"a": np.array([10.0, 20.0])}])
    np.testing.assert_array_equal(total["a"], [11.0, 22.0])
    np.testing.assert_array_equal(first["a"], [1.0, 2.0])


def test_project_weights_keeps_an_admissible_vector():
    mass = np.array([0.2, 0.5, 0.3])
    weights, active = project_weights(mass, 1e-9)
    assert not active
    np.testing.assert_allclose(weights, mass, rtol=1e-15)


def test_project_weights_is_the_euclidean_projection():
    weights, active = project_weights(np.array([0.5, 0.5, 0.0]), 0.1)
    assert active
    np.testing.assert_allclose(weights, [0.45, 0.45, 0.1], atol=1e-15)

    rng = np.random.default_rng(1)
    floor = 0.05
    for _ in range(20):
        mass = rng.dirichlet(np.full(6, 0.3))
        weights, active = project_weights(mass, floor)
        assert active == bool((mass < floor).any())
        assert weights.sum() == pytest.approx(1.0, abs=1e-12)
        assert np.all(weights >= floor - 1e-15)
        result = optimize.minimize(
            lambda w, m=mass: np.sum((w - m) ** 2),
            np.full(6, 1 / 6),
            jac=lambda w, m=mass: 2 * (w - m),
            bounds=[(floor, 1.0)] * 6,
            constraints={"type": "eq", "fun": lambda w: w.sum() - 1.0, "jac": lambda w: np.ones(6)},
            method="SLSQP",
            options={"ftol": 1e-15, "maxiter": 500},
        )
        np.testing.assert_allclose(weights, result.x, atol=1e-6)


def test_project_weights_rejects_impossible_input():
    with pytest.raises(NumericalFailure):
        project_weights(np.array([0.5, 0.5]), 0.5)
    with pytest.raises(NumericalFailure):
        project_weights(np.array([0.5, np.nan]), 1e-9)


def test_floor_eigenvalues():
    rng = np.random.default_rng(2)
    q, _ = np.linalg.qr(rng.normal(size=(3, 3)))
    low = q @ np.diag([4.0, 1e-9, -1e-3]) @ q.T
    fine = q @ np.diag([4.0, 2.0, 1.0]) @ q.T
    out, active = floor_eigenvalues(np.stack([low, fine]), 1e-6)
    np.testing.assert_array_equal(active, [True, False])
    np.testing.assert_allclose(np.linalg.eigvalsh(out[0]), [1e-6, 1e-6, 4.0], rtol=1e-9)
    np.testing.assert_allclose(out[0], q @ np.diag([4.0, 1e-6, 1e-6]) @ q.T, atol=1e-12)
    np.testing.assert_array_equal(out[1], 0.5 * (fine + fine.T))
    np.testing.assert_array_equal(out, out.transpose(0, 2, 1))


def test_von_mises_update():
    controls = em_controls()
    kappa_true = np.array([0.5, 3.0, 40.0])
    mu_true = np.array([-2.0, 0.3, 3.0])
    n = np.array([50.0, 120.0, 900.0])
    resultant = (n * mean_resultant_length(kappa_true))[:, None] * unit(mu_true)
    mu, kappa, clipped = von_mises_update(
        resultant, n, None, controls.kappa_min, controls.kappa_max
    )
    np.testing.assert_allclose(mu, mu_true, atol=1e-12)
    np.testing.assert_allclose(kappa, kappa_true, rtol=1e-9)
    assert not clipped.any()


def test_von_mises_update_bounds_and_zero_resultant():
    controls = em_controls()
    n = np.array([10.0, 10.0, 10.0, 10.0])
    resultant = np.array([[10.0, 0.0], [0.0, 0.0], [0.0, 1e-9], [0.0, 9.9999]])
    previous = np.array([0.1, 0.2, 0.3, 0.4])
    mu, kappa, clipped = von_mises_update(
        resultant, n, previous, controls.kappa_min, controls.kappa_max
    )
    # R = 1: upper bound. R = 0: lower bound and the previous direction. Tiny R: lower bound.
    np.testing.assert_array_equal(
        kappa[:3], [controls.kappa_max, controls.kappa_min, controls.kappa_min]
    )
    np.testing.assert_array_equal(clipped, [True, True, True, True])
    assert mu[1] == 0.2
    assert mu[2] == pytest.approx(np.pi / 2)
    assert kappa[3] == controls.kappa_max
    mu_none, _, _ = von_mises_update(resultant, n, None, controls.kappa_min, controls.kappa_max)
    assert mu_none[1] == 0.0


def test_global_covariance_is_the_floored_sample_covariance():
    rng = np.random.default_rng(3)
    z = rng.normal(size=(500, 3)) * np.array([5.0, 2.0, 0.0])
    cov = global_covariance(z, 1e-6)
    np.testing.assert_allclose(cov[:2, :2], np.cov(z[:, :2].T, bias=True), rtol=1e-10)
    assert cov[2, 2] == pytest.approx(1e-6)


# ----- exact M-steps -----------------------------------------------------------------------


def test_ind_m_step_is_the_weighted_mean_and_covariance():
    rng = np.random.default_rng(4)
    truth = random_ind(rng, 3)
    z, theta, _ = truth.sample(600, rng)
    resp = rng.dirichlet(np.ones(3), size=600)
    controls = em_controls(min_effective_size=10)
    result = _m_step(IND_FAMILY, z, theta, resp, controls)
    model = result.model
    assert isinstance(model, IND)
    assert result.safeguards == frozenset() and result.n_reinitialized == 0
    n_j = resp.sum(axis=0)
    np.testing.assert_allclose(model.weights, n_j / 600, rtol=1e-12)
    for j in range(3):
        mean = resp[:, j] @ z / n_j[j]
        centered = z - mean
        cov = (resp[:, j, None] * centered).T @ centered / n_j[j]
        np.testing.assert_allclose(model.mean[j], mean, rtol=1e-11)
        np.testing.assert_allclose(model.cov[j], cov, rtol=1e-9, atol=1e-11)
        resultant = resp[:, j] @ unit(theta)
        assert model.mu[j] == pytest.approx(np.arctan2(resultant[1], resultant[0]), abs=1e-12)
        r = np.hypot(*resultant) / n_j[j]
        assert mean_resultant_length(model.kappa[j]) == pytest.approx(r, abs=1e-10)


def test_cyl_m_step_is_weighted_least_squares():
    rng = np.random.default_rng(5)
    truth = random_cyl(rng, 3)
    z, theta, _ = truth.sample(600, rng)
    resp = rng.dirichlet(np.ones(3), size=600)
    controls = em_controls(min_effective_size=10, ridge=0.0)
    model = _m_step(CYL_FAMILY, z, theta, resp, controls).model
    assert isinstance(model, CYL)
    design = np.column_stack([np.ones(600), unit(theta)])
    n_j = resp.sum(axis=0)
    for j in range(3):
        root = np.sqrt(resp[:, j])[:, None]
        coef, *_ = np.linalg.lstsq(root * design, root * z, rcond=None)
        np.testing.assert_allclose(model.alpha[j], coef[0], rtol=1e-8, atol=1e-9)
        np.testing.assert_allclose(model.B[j], coef[1:].T, rtol=1e-8, atol=1e-9)
        residual = z - design @ coef
        cov = (resp[:, j, None] * residual).T @ residual / n_j[j]
        np.testing.assert_allclose(model.cov[j], cov, rtol=1e-8, atol=1e-10)

    # The ridge of the config is small: it moves B only a little.
    ridged = _m_step(CYL_FAMILY, z, theta, resp, em_controls(min_effective_size=10)).model
    np.testing.assert_allclose(ridged.B, model.B, rtol=1e-6, atol=1e-7)
    assert not np.array_equal(ridged.B, model.B)


def _negative_log_likelihood(params, z, theta):
    """Minus the log-likelihood of one cylindrical component, written with scipy only.

    params = alpha (3), B (6), entries of the Cholesky factor of S (6, log diagonal),
    mu (1), log kappa (1).
    """
    alpha, B = params[:3], params[3:9].reshape(3, 2)
    chol = np.zeros((3, 3))
    chol[np.tril_indices(3)] = params[9:15]
    chol[np.diag_indices(3)] = np.exp(np.diag(chol))
    mu, kappa = params[15], np.exp(params[16])
    residual = z - alpha - unit(theta) @ B.T
    gauss = stats.multivariate_normal(np.zeros(3), chol @ chol.T).logpdf(residual)
    return -np.sum(gauss + stats.vonmises.logpdf(theta, kappa, loc=mu))


def test_one_component_closed_form_against_a_numeric_optimizer():
    # Thesis Theorem 3.2.1: B = s12 s22^-1, alpha = zbar - B ubar, S = (s11 - s12 s22^-1 s12^T) / N,
    # mu = r / |r|, kappa = A^-1(|r| / N).
    rng = np.random.default_rng(6)
    parts = random_parts(rng, 1)
    truth = CYL(**parts)
    n = 500
    z, theta, _ = truth.sample(n, rng)
    controls = em_controls(min_effective_size=10, ridge=0.0)
    fitted = _m_step(CYL_FAMILY, z, theta, np.ones((n, 1)), controls).model

    # The formulas of the theorem, written out with centered sums.
    u = unit(theta)
    zc, uc = z - z.mean(axis=0), u - u.mean(axis=0)
    s11, s12, s22 = zc.T @ zc, zc.T @ uc, uc.T @ uc
    B = s12 @ np.linalg.inv(s22)
    resultant = u.sum(axis=0)
    np.testing.assert_allclose(fitted.B[0], B, rtol=1e-9, atol=1e-10)
    np.testing.assert_allclose(fitted.alpha[0], z.mean(axis=0) - B @ u.mean(axis=0), rtol=1e-10)
    np.testing.assert_allclose(fitted.cov[0], (s11 - B @ s12.T) / n, rtol=1e-8, atol=1e-10)
    assert fitted.mu[0] == pytest.approx(np.arctan2(resultant[1], resultant[0]), abs=1e-12)
    assert fitted.kappa[0] == pytest.approx(
        float(inverse_mean_resultant_length(np.hypot(*resultant) / n)), rel=1e-12
    )

    closed_form = fitted.log_prob(z, theta).sum()

    def pack(model):
        chol = np.linalg.cholesky(model.cov[0])
        chol[np.diag_indices(3)] = np.log(np.diag(chol))
        return np.concatenate(
            [
                model.alpha[0],
                model.B[0].ravel(),
                chol[np.tril_indices(3)],
                model.mu,
                np.log(model.kappa),
            ]
        )

    assert -_negative_log_likelihood(pack(fitted), z, theta) == pytest.approx(
        closed_form, rel=1e-12
    )

    start = pack(truth) + rng.normal(size=17) * 0.05
    result = optimize.minimize(
        _negative_log_likelihood, start, args=(z, theta), method="BFGS", options={"gtol": 1e-6}
    )
    numeric = -result.fun
    # The closed form is the maximum: the optimizer cannot beat it and must come close.
    assert numeric <= closed_form + 1e-7 * abs(closed_form)
    assert abs(numeric - closed_form) <= 1e-6 * abs(closed_form)
    np.testing.assert_allclose(result.x, pack(fitted), atol=5e-3)


# ----- the loop ----------------------------------------------------------------------------


@pytest.mark.parametrize("family", ["IND", "CYL"])
@pytest.mark.parametrize("seed", [0, 1, 2, 3, 4])
def test_em_never_decreases_the_log_likelihood(family, seed):
    rng = np.random.default_rng(100 + seed)
    truth = random_cyl(rng, 3)
    z, theta, _ = truth.sample(3000, rng)
    start = _perturbed_start(truth, rng, family)
    controls = em_controls(min_effective_size=20)
    model, report = run_em(FAMILIES[family], start, z, theta, controls)
    assert report.status == CONVERGED
    assert report.safeguards == () and not report.flagged
    assert report.n_reinitializations == 0
    assert report.iterations >= 3
    steps = np.diff(report.trace)
    assert steps.min() >= -1e-9
    assert steps[0] > 1e-4
    # The returned model is the last iterate and the report holds its log-likelihood.
    assert report.best_iteration == report.iterations == len(report.trace) - 1
    assert model.log_prob(z, theta).mean() == pytest.approx(report.log_likelihood, abs=1e-11)
    assert type(model).family == family == report.family
    assert report.n_points == 3000


def test_stop_rule():
    rng = np.random.default_rng(7)
    truth = random_cyl(rng, 2)
    z, theta, _ = truth.sample(2000, rng)
    start = _perturbed_start(truth, rng, "CYL")
    controls = em_controls(min_effective_size=20)
    _, report = run_em(CYL_FAMILY, start, z, theta, controls)
    trace = np.array(report.trace)
    change = np.abs(np.diff(trace))
    limit = controls.stop_tolerance * (1.0 + np.abs(trace[:-1]))
    assert report.status == CONVERGED
    assert change[-1] <= limit[-1]
    assert np.all(change[:-1] > limit[:-1])

    loose = em_controls(min_effective_size=20, stop_tolerance=1e-3)
    _, early = run_em(CYL_FAMILY, start, z, theta, loose)
    assert early.status == CONVERGED and early.iterations < report.iterations
    assert early.trace == report.trace[: len(early.trace)]


def test_iteration_limit():
    rng = np.random.default_rng(8)
    truth = random_cyl(rng, 3)
    z, theta, _ = truth.sample(2000, rng)
    start = _perturbed_start(truth, rng, "IND")
    controls = em_controls(min_effective_size=20, max_iterations=3, stop_tolerance=0.0)
    model, report = run_em(IND_FAMILY, start, z, theta, controls)
    assert report.status == MAX_ITERATIONS
    assert report.iterations == 3 and len(report.trace) == 4
    assert model.log_prob(z, theta).mean() == pytest.approx(report.trace[-1], abs=1e-11)
    # A run that did not converge is flagged, also without any safeguard.
    assert report.safeguards == () and report.flagged

    _, none = run_em(
        IND_FAMILY, start, z, theta, em_controls(min_effective_size=20, max_iterations=0)
    )
    assert none.status == MAX_ITERATIONS and none.iterations == 0 and len(none.trace) == 1


@pytest.mark.parametrize("family", ["IND", "CYL"])
def test_fit_is_the_same_for_any_number_of_threads(family):
    rng = np.random.default_rng(9)
    truth = random_cyl(rng, 3)
    z, theta, _ = truth.sample(6000, rng)
    start = _perturbed_start(truth, rng, family)
    controls = em_controls(min_effective_size=20, max_iterations=15)
    runs = [
        run_em(FAMILIES[family], start, z, theta, controls, n_jobs=n_jobs, chunk_rows=1000)
        for n_jobs in (1, 1, 2, 5)
    ]
    for model, report in runs[1:]:
        assert report.trace == runs[0][1].trace
        assert model.to_json() == runs[0][0].to_json()


def test_report_is_plain_data():
    rng = np.random.default_rng(10)
    truth = random_ind(rng, 2)
    z, theta, _ = truth.sample(1500, rng)
    start = _perturbed_start(truth, rng, "IND")
    seed = {"master_seed": 1, "stream": "test", "keys": [2, 0]}
    _, report = run_em(IND_FAMILY, start, z, theta, em_controls(min_effective_size=20), seed=seed)
    record = json.loads(json.dumps(report.to_dict()))
    assert record["status"] == CONVERGED
    assert record["seed"] == seed
    assert record["flagged"] is False
    assert record["trace"] == list(report.trace)
    assert record["safeguards"] == [] and record["safeguards_final"] == []
    assert record["iterations"] == report.iterations
    assert record["n_prior_reinitializations"] == 0 and record["prior_safeguards"] == []
    assert record["error"] is None


def _report(**changes):
    """A clean converged report, with optional changes."""
    fields = {
        "family": "IND",
        "status": CONVERGED,
        "iterations": 7,
        "n_reinitializations": 0,
        "safeguards": (),
        "safeguards_final": (),
        "log_likelihood": -10.0,
        "best_iteration": 7,
        "n_points": 100,
        "trace": (-10.0,),
    }
    return FitReport(**{**fields, **changes})


def test_flag_rule():
    assert not _report().flagged
    # Any status but converged.
    assert _report(status=MAX_ITERATIONS).flagged
    assert _report(status=NUMERICAL_FAILURE).flagged
    # Any safeguard in any update of the run, also if the last update was clean.
    every = (
        WEIGHT_FLOOR,
        COVARIANCE_FLOOR,
        KAPPA_CLIP,
        REINITIALIZATION,
        CHILD_WEIGHT_FLOOR,
        CHILD_REINITIALIZATION,
    )
    for safeguard in every:
        early = _report(safeguards=(safeguard,))
        assert early.safeguards_final == () and early.flagged
        assert _report(safeguards=(safeguard,), safeguards_final=(safeguard,)).flagged
    assert _report(n_reinitializations=1).flagged
    # The same in an earlier run of the chain that gave the starting model.
    for safeguard in every:
        assert _report(prior_safeguards=(safeguard,)).flagged
    assert _report(n_prior_reinitializations=1).flagged

    record = _report(n_prior_reinitializations=4, prior_safeguards=(REINITIALIZATION,)).to_dict()
    assert record["flagged"] is True
    assert record["n_prior_reinitializations"] == 4
    assert record["prior_safeguards"] == [REINITIALIZATION]
    assert record["n_reinitializations"] == 0 and record["safeguards"] == []


# ----- safeguards --------------------------------------------------------------------------


def test_failed_component_is_reseeded_at_the_worst_points():
    rng = np.random.default_rng(11)
    truth = random_cyl(rng, 3)
    z, theta, _ = truth.sample(900, rng)
    resp = np.zeros((900, 3))
    resp[np.arange(900), rng.integers(2, size=900) * 2] = 1.0  # component 1 gets nothing
    resp[:5] = [0.0, 1.0, 0.0]  # ... except 5 points, below the minimum of 20
    controls = em_controls(min_effective_size=20)
    worst = (rng.normal(size=(4, 3)), np.array([7.0, 0.5, -0.5, 1.0]))
    result = _m_step(CYL_FAMILY, z, theta, resp, controls, worst=worst)
    model = result.model
    assert result.n_reinitialized == 1
    assert REINITIALIZATION in result.safeguards
    np.testing.assert_array_equal(model.alpha[1], worst[0][0])
    np.testing.assert_array_equal(model.B[1], 0.0)
    np.testing.assert_array_equal(model.cov[1], global_covariance(z, 1e-6))
    assert model.kappa[1] == controls.kappa_min
    assert model.mu[1] == pytest.approx(7.0 - 2.0 * np.pi)
    # The re-seeded component gets the mass of an average component, 1 / K. The others
    # keep their N_j / N, and the weights are rescaled to sum 1.
    mass = resp.sum(axis=0) / 900
    mass[1] = 1.0 / 3.0
    np.testing.assert_allclose(model.weights, mass / mass.sum(), rtol=1e-12)
    assert model.weights[1] == pytest.approx((1 / 3) / (895 / 900 + 1 / 3), rel=1e-12)
    assert WEIGHT_FLOOR not in result.safeguards
    healthy = _m_step(CYL_FAMILY, z[5:], theta[5:], resp[5:][:, [0, 2]], controls).model
    np.testing.assert_allclose(model.alpha[[0, 2]], healthy.alpha, rtol=1e-10)


def _start_with_a_dead_component(truth):
    """A two-component start whose second component is 5 km from all data."""
    far = truth.mean[[0, 0]] + np.array([[0.0, 0.0, 0.0], [5000.0, 0.0, 0.0]])
    two = [0, 0]
    return IND(np.array([0.5, 0.5]), far, truth.cov[two], truth.mu[two], truth.kappa[two])


def test_component_mass():
    n_j = np.array([600.0, 5.0, 395.0, 0.0])
    none = np.zeros(4, dtype=bool)
    np.testing.assert_array_equal(component_mass(n_j, none, 1000.0), n_j / 1000.0)
    reseeded = np.array([False, True, False, True])
    mass = component_mass(n_j, reseeded, 1000.0)
    # 0.6 and 0.395 for the fitted components, 1 / 4 for each re-seeded one, then rescaled.
    np.testing.assert_allclose(mass, np.array([0.6, 0.25, 0.395, 0.25]) / 1.495, rtol=1e-15)
    assert mass.sum() == pytest.approx(1.0, abs=1e-15)
    # A non-finite or negative N_j of a re-seeded component does not spread.
    broken = component_mass(np.array([600.0, np.nan, 400.0]), np.array([False, True, False]), 1e3)
    np.testing.assert_allclose(broken, np.array([0.6, 1 / 3, 0.4]) / (1.0 + 1 / 3), rtol=1e-15)


def test_dead_component_in_a_run_is_reseeded_and_reported():
    # One component covers the main cluster. The other is dead. A small far cluster is
    # the worst represented part of the data, so the dead component is re-seeded there.
    rng = np.random.default_rng(12)
    truth = random_ind(rng, 1)
    z, theta, _ = truth.sample(3000, rng)
    z[:150] += np.array([400.0, 300.0, 0.0])
    controls = em_controls(min_effective_size=20)
    model, report = run_em(IND_FAMILY, _start_with_a_dead_component(truth), z, theta, controls)
    # The re-seeded component starts with the weight 1 / 2, so one re-seeding is enough.
    assert report.n_reinitializations == 1
    assert report.safeguards == (REINITIALIZATION,)
    assert report.status == CONVERGED
    assert model.log_prob(z, theta).mean() == pytest.approx(report.log_likelihood, abs=1e-11)
    # The run recovered: the re-seeded component holds the far cluster, and no safeguard
    # was active in the last update. The early re-seeding still flags the fit.
    np.testing.assert_allclose(np.sort(model.weights), [0.05, 0.95], atol=1e-6)
    assert report.safeguards_final == () and report.flagged
    assert report.to_dict()["flagged"] is True


def test_starved_component_is_reseeded_and_the_run_converges():
    # The second component sits on 8 stray points: it has mass, but less than the minimum
    # of 20. It is re-seeded at the far cluster of 150 points, which no component covers.
    rng = np.random.default_rng(18)
    truth = random_ind(rng, 1)
    z, theta, _ = truth.sample(3000, rng)
    z[:150] += np.array([400.0, 300.0, 0.0])
    stray = truth.mean[0] + np.array([-300.0, 250.0, 0.0])
    z[150:158] = stray + rng.normal(size=(8, 3)) * np.array([2.0, 2.0, 0.1])
    start = IND(
        np.array([0.9, 0.1]),
        np.stack([truth.mean[0], stray]),
        np.stack([truth.cov[0], np.diag([4.0, 4.0, 0.01])]),
        truth.mu[[0, 0]],
        truth.kappa[[0, 0]],
    )
    controls = em_controls(min_effective_size=20)
    first = start.responsibilities(z, theta).sum(axis=0)
    assert 7.0 < first[1] < 9.0  # starved, not empty

    model, report = run_em(IND_FAMILY, start, z, theta, controls)
    assert report.status == CONVERGED
    assert 1 <= report.n_reinitializations <= 3
    assert REINITIALIZATION in report.safeguards
    assert report.safeguards_final == () and report.flagged
    # The re-seeded component now holds the far cluster (and may hold the stray points).
    small = int(np.argmin(model.weights))
    assert 150 / 3000 - 1e-6 <= model.weights[small] <= 158 / 3000 + 1e-6
    np.testing.assert_allclose(model.responsibilities(z[:150], theta[:150])[:, small], 1.0)
    # The iterates after the re-seeding do not decrease the log-likelihood.
    assert np.diff(report.trace[report.n_reinitializations :]).min() >= -1e-9


def test_reinitialization_budget_ends_the_run_as_a_numerical_failure():
    # Three components on 1000 points cannot all hold the minimum of 400 points. At least
    # one fails in every update, until the budget is used up.
    rng = np.random.default_rng(13)
    truth = random_ind(rng, 3)
    z, theta, _ = truth.sample(1000, rng)
    controls = em_controls(min_effective_size=400, max_reinitializations=3)
    model, report = run_em(IND_FAMILY, truth, z, theta, controls)
    assert report.status == NUMERICAL_FAILURE
    assert report.n_reinitializations > 3
    assert REINITIALIZATION in report.safeguards
    assert report.flagged and "budget" in report.error
    # The best admissible iterate is still returned, with its log-likelihood.
    assert np.isfinite(report.log_likelihood) and len(report.trace) >= 1
    assert model.log_prob(z, theta).mean() == pytest.approx(report.log_likelihood, abs=1e-11)

    # A budget of zero: the first re-seeding ends the run.
    none = em_controls(min_effective_size=20, max_reinitializations=0)
    one = random_ind(rng, 1)
    _, zero = run_em(IND_FAMILY, _start_with_a_dead_component(one), z, theta, none)
    assert zero.status == NUMERICAL_FAILURE and zero.n_reinitializations == 1

    counted = run_em(
        IND_FAMILY,
        IND(np.ones(1), truth.mean[:1] + 1.0, truth.cov[:1], truth.mu[:1], truth.kappa[:1]),
        z,
        theta,
        em_controls(min_effective_size=20, max_iterations=2, stop_tolerance=0.0),
        initial_safeguards=[REINITIALIZATION],
        initial_reinitializations=3,
    )[1]
    assert counted.n_reinitializations == 3
    assert counted.safeguards == (REINITIALIZATION,)
    assert counted.safeguards_final == ()


def test_history_of_earlier_runs_is_reported_outside_the_budget():
    # The same dead component as above, with a budget of exactly one re-seeding. Five
    # re-seedings of earlier runs are reported and flagged, but they use no budget.
    rng = np.random.default_rng(12)
    truth = random_ind(rng, 1)
    z, theta, _ = truth.sample(3000, rng)
    z[:150] += np.array([400.0, 300.0, 0.0])
    controls = em_controls(min_effective_size=20, max_reinitializations=1)
    start = _start_with_a_dead_component(truth)
    _, plain = run_em(IND_FAMILY, start, z, theta, controls)
    model, report = run_em(
        IND_FAMILY,
        start,
        z,
        theta,
        controls,
        prior_safeguards=[KAPPA_CLIP, REINITIALIZATION, KAPPA_CLIP],
        prior_reinitializations=5,
    )
    assert report.status == plain.status == CONVERGED
    assert report.n_reinitializations == plain.n_reinitializations == 1
    assert report.n_prior_reinitializations == 5
    assert report.prior_safeguards == (KAPPA_CLIP, REINITIALIZATION)
    assert report.safeguards == plain.safeguards == (REINITIALIZATION,)
    assert report.trace == plain.trace
    assert plain.n_prior_reinitializations == 0 and plain.prior_safeguards == ()
    # The same count given as part of this run is above the budget.
    _, own = run_em(IND_FAMILY, start, z, theta, controls, initial_reinitializations=5)
    assert own.status == NUMERICAL_FAILURE and own.n_reinitializations == 6

    # A clean run after a run with safeguards is flagged by its history alone.
    one = IND(np.ones(1), truth.mean, truth.cov, truth.mu, truth.kappa)
    clean = em_controls(min_effective_size=20)
    _, after = run_em(IND_FAMILY, one, z, theta, clean, prior_reinitializations=2)
    _, alone = run_em(IND_FAMILY, one, z, theta, clean)
    assert after.status == CONVERGED and after.safeguards == () and after.flagged
    assert after.n_reinitializations == 0 and not alone.flagged
    _, clipped = run_em(IND_FAMILY, one, z, theta, clean, prior_safeguards=[KAPPA_CLIP])
    assert clipped.flagged and clipped.safeguards == ()


def test_non_finite_data_raises_before_the_first_e_step():
    rng = np.random.default_rng(14)
    truth = random_ind(rng, 2)
    z, theta, _ = truth.sample(500, rng)
    controls = em_controls(min_effective_size=20)
    check_finite_data(z, theta)
    for name, row, value in (("theta", 17, np.nan), ("theta", 3, np.inf), ("z", 40, np.nan)):
        bad_z, bad_theta = z.copy(), theta.copy()
        if name == "theta":
            bad_theta[row] = value
        else:
            bad_z[row, 1] = value
            bad_z[row + 1, 2] = -np.inf
        with pytest.raises(ValueError, match=f"{name} holds . non-finite"):
            check_finite_data(bad_z, bad_theta)
        with pytest.raises(ValueError, match=f"{name} holds . non-finite"):
            run_em(IND_FAMILY, truth, bad_z, bad_theta, controls)


def test_start_without_a_finite_log_likelihood_is_a_numerical_failure():
    # Finite data, but the start is so far away that every density underflows to zero.
    rng = np.random.default_rng(14)
    truth = random_ind(rng, 2)
    z, theta, _ = truth.sample(500, rng)
    far = IND(truth.weights, truth.mean + 1e200, truth.cov, truth.mu, truth.kappa)
    model, report = run_em(IND_FAMILY, far, z, theta, em_controls(min_effective_size=20))
    assert report.status == NUMERICAL_FAILURE and report.flagged
    assert report.trace == () and report.iterations == 0
    assert np.isnan(report.log_likelihood)
    assert "iterate 0" in report.error
    assert model is far


@pytest.mark.parametrize("family", ["IND", "CYL"])
def test_model_that_cannot_be_built_ends_the_run_as_a_numerical_failure(family, monkeypatch):
    # From the third M-step on, the concentration update returns NaN. The constructor of
    # the model rejects it, and the run must end with the best iterate so far.
    rng = np.random.default_rng(19)
    truth = random_cyl(rng, 2)
    z, theta, _ = truth.sample(2000, rng)
    start = _perturbed_start(truth, rng, family)
    controls = em_controls(min_effective_size=20, stop_tolerance=0.0)
    _, healthy = run_em(FAMILIES[family], start, z, theta, controls)
    assert healthy.iterations > 5

    calls = []

    def broken(*args, **kwargs):
        mu, kappa, clipped = von_mises_update(*args, **kwargs)
        calls.append(1)
        if len(calls) >= 3:
            kappa = np.full_like(kappa, np.nan)
        return mu, kappa, clipped

    monkeypatch.setattr(cylindrical, "von_mises_update", broken)
    resp = truth.responsibilities(z, theta)
    for _ in range(2):
        _m_step(FAMILIES[family], z, theta, resp, controls)
    with pytest.raises(NumericalFailure, match="kappa is not finite"):
        _m_step(FAMILIES[family], z, theta, resp, controls)
    calls.clear()
    model, report = run_em(FAMILIES[family], start, z, theta, controls)
    assert report.status == NUMERICAL_FAILURE and report.flagged
    assert "kappa is not finite" in report.error
    # Two updates were made. The iterate after them is returned with its log-likelihood.
    assert report.iterations == 2 and report.best_iteration == 2
    assert report.trace == healthy.trace[:3]
    assert model.log_prob(z, theta).mean() == pytest.approx(report.log_likelihood, abs=1e-11)


def test_kappa_bound_is_flagged():
    rng = np.random.default_rng(15)
    truth = random_ind(rng, 1)
    z, _, _ = truth.sample(800, rng)
    theta = np.full(800, 0.75)  # all directions coincide: R = 1
    controls = em_controls(min_effective_size=20)
    model, report = run_em(IND_FAMILY, truth, z, theta, controls)
    assert model.kappa[0] == controls.kappa_max
    assert model.mu[0] == pytest.approx(0.75)
    assert KAPPA_CLIP in report.safeguards and KAPPA_CLIP in report.safeguards_final
    assert report.flagged
    assert report.status == CONVERGED


def test_covariance_floor_is_flagged():
    rng = np.random.default_rng(16)
    truth = random_cyl(rng, 1)
    z, theta, _ = truth.sample(800, rng)
    z[:, 2] = 2.5  # no spread in ell: the smallest eigenvalue of S is 0
    controls = em_controls(min_effective_size=20)
    model, report = run_em(CYL_FAMILY, truth, z, theta, controls)
    floor = controls.covariance_eigenvalue_floor
    assert np.linalg.eigvalsh(model.cov[0])[0] == pytest.approx(floor, rel=1e-6)
    assert COVARIANCE_FLOOR in report.safeguards_final
    assert report.flagged


def test_weight_floor_is_flagged():
    rng = np.random.default_rng(17)
    truth = random_ind(rng, 2)
    z, theta, _ = truth.sample(400, rng)
    resp = np.zeros((400, 2))
    resp[:, 0] = 1.0
    resp[:40, 1] = 1e-12  # a healthy shape, but almost no mass
    resp[:40, 0] -= 1e-12
    controls = em_controls(min_effective_size=0.0)
    result = _m_step(IND_FAMILY, z, theta, resp, controls)
    assert WEIGHT_FLOOR in result.safeguards
    assert result.n_reinitialized == 0
    assert result.model.weights[1] == pytest.approx(controls.weight_floor)
    assert result.model.weights.sum() == pytest.approx(1.0, abs=1e-15)
