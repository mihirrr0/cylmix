"""GMM4: the Gaussian mixture on start and end point, its common-measure density and its fit."""

import json
import warnings
from dataclasses import FrozenInstanceError

import numpy as np
import pytest
from scipy import special, stats
from sklearn.mixture import GaussianMixture

import cylmix.models.gmm4 as gmm4_module
from cylmix.em import CONVERGED, MAX_ITERATIONS, NUMERICAL_FAILURE, NumericalFailure
from cylmix.models import GMM4, GMM4Controls, fit_gmm4, model_from_json
from cylmix.models.gmm4 import GMM4_STREAM, pass_coordinates, start_end_points
from cylmix.params import n_params
from cylmix.seeds import SUBSAMPLE_STREAM, stream, subsample_rows
from model_helpers import NUMERICS, em_controls, init_controls, random_hier


def random_gmm4(rng, k, spread=20.0):
    """Random mixture on (s, e) in metres: starts on a pitch-like area, passes of some metres."""
    factor = rng.normal(size=(k, 4, 4))
    cov = factor @ factor.transpose(0, 2, 1) * 6.0 + 4.0 * np.eye(4)
    start = np.array([52.0, 34.0]) + spread * rng.normal(size=(k, 2))
    means = np.hstack([start, start + 12.0 * rng.normal(size=(k, 2))])
    return GMM4(rng.dirichlet(np.full(k, 5.0)), means, cov)


def _points(model, n, seed):
    """Sampled passes, widened so that low-density regions are tested too."""
    rng = np.random.default_rng(seed)
    z, theta, _ = model.sample(n, rng)
    z = z + rng.normal(size=z.shape) * np.array([4.0, 4.0, 0.3])
    theta = theta + rng.normal(size=n) * 0.4
    return z, theta


def _reference_component_log_prob(model, z, theta):
    """log N4((s, e); m_j, C_j) + 2 ell with scipy, one component at a time."""
    r = np.exp(z[:, 2])
    y = np.column_stack(
        [z[:, 0], z[:, 1], z[:, 0] + r * np.cos(theta), z[:, 1] + r * np.sin(theta)]
    )
    out = np.empty((z.shape[0], model.K))
    for j in range(model.K):
        out[:, j] = stats.multivariate_normal(model.means[j], model.cov[j]).logpdf(y)
    return out + 2.0 * z[:, 2, None]


# ----- coordinates -------------------------------------------------------------------------


def test_start_end_points_and_back():
    rng = np.random.default_rng(1)
    z = np.column_stack([rng.uniform(0, 105, 50), rng.uniform(0, 68, 50), rng.normal(2.5, 0.8, 50)])
    theta = rng.uniform(-np.pi, np.pi, 50)
    y = start_end_points(z, theta)
    assert y.shape == (50, 4)
    np.testing.assert_array_equal(y[:, :2], z[:, :2])
    np.testing.assert_allclose(np.hypot(y[:, 2] - y[:, 0], y[:, 3] - y[:, 1]), np.exp(z[:, 2]))
    z_back, theta_back = pass_coordinates(y)
    np.testing.assert_allclose(z_back, z, atol=1e-12)
    np.testing.assert_allclose(theta_back, theta, atol=1e-12)
    # A pass of 10 m along +y from (50, 30) ends at (50, 40).
    np.testing.assert_allclose(
        start_end_points(np.array([[50.0, 30.0, np.log(10.0)]]), np.array([np.pi / 2])),
        [[50.0, 30.0, 50.0, 40.0]],
        atol=1e-12,
    )
    with pytest.raises(ValueError, match="expected z"):
        start_end_points(z[:, :2], theta)


# ----- density -----------------------------------------------------------------------------


def test_component_log_prob_matches_scipy():
    model = random_gmm4(np.random.default_rng(2), 5)
    z, theta = _points(model, 400, seed=3)
    ours = model.component_log_prob(z, theta)
    assert ours.shape == (400, 5)
    reference = _reference_component_log_prob(model, z, theta)
    np.testing.assert_allclose(ours, reference, rtol=0, atol=1e-10)
    mixture = special.logsumexp(np.log(model.weights) + reference, axis=1)
    np.testing.assert_allclose(model.log_prob(z, theta), mixture, rtol=0, atol=1e-10)
    resp = model.responsibilities(z, theta)
    np.testing.assert_allclose(resp, np.exp(np.log(model.weights) + reference - mixture[:, None]))
    np.testing.assert_allclose(resp.sum(axis=1), 1.0, atol=1e-12)


def test_log_prob_is_the_sklearn_score_plus_twice_the_log_length():
    model = random_gmm4(np.random.default_rng(4), 4)
    z, theta = _points(model, 500, seed=5)
    reference = GaussianMixture(n_components=4, covariance_type="full")
    reference.weights_ = model.weights
    reference.means_ = model.means
    reference.covariances_ = model.cov
    reference.precisions_cholesky_ = np.linalg.inv(np.linalg.cholesky(model.cov)).transpose(0, 2, 1)
    y = start_end_points(z, theta)
    np.testing.assert_allclose(
        model.log_prob(z, theta), reference.score_samples(y) + 2.0 * z[:, 2], rtol=0, atol=1e-9
    )
    np.testing.assert_allclose(
        model.responsibilities(z, theta), reference.predict_proba(y), rtol=0, atol=1e-9
    )


def test_common_measure_density_integrates_to_the_start_density():
    # For a fixed start s: the integral of p(s, ell, theta) over ell and theta is p(s).
    # This holds only with the factor r^2 of the change of variables e -> (ell, theta).
    model = random_gmm4(np.random.default_rng(6), 3)
    starts = model.sample(4, np.random.default_rng(7))[0][:, :2]
    ell = np.linspace(-9.0, 6.5, 1241)
    theta = -np.pi + 2.0 * np.pi * np.arange(720) / 720
    grid_ell, grid_theta = (grid.ravel() for grid in np.meshgrid(ell, theta, indexing="ij"))
    for s in starts:
        z = np.column_stack(
            [np.full(grid_ell.shape, s[0]), np.full(grid_ell.shape, s[1]), grid_ell]
        )
        density = np.exp(model.log_prob(z, grid_theta)).reshape(ell.shape[0], theta.shape[0])
        over_theta = density.mean(axis=1) * 2.0 * np.pi
        step = ell[1] - ell[0]
        total = step * (over_theta.sum() - 0.5 * (over_theta[0] + over_theta[-1]))
        assert np.log(total) == pytest.approx(model.log_prob_s(s[None, :])[0], abs=1e-7)
        # Without the factor r^2 the integral is a different number.
        plain = density * np.exp(-2.0 * ell)[:, None]
        wrong = step * (plain.mean(axis=1).sum() * 2.0 * np.pi)
        assert abs(np.log(wrong) - model.log_prob_s(s[None, :])[0]) > 0.5


def test_common_measure_density_by_monte_carlo():
    # E_p[q / p] = 1 for two densities of the same measure: the mean of
    # exp(log q - log p) over samples of p estimates the total mass of q.
    rng = np.random.default_rng(8)
    model = random_gmm4(rng, 2, spread=3.0)
    other = GMM4(model.weights[::-1], model.means + 0.6, model.cov * 0.9)
    z, theta, _ = model.sample(200_000, rng)
    ratio = np.exp(other.log_prob(z, theta) - model.log_prob(z, theta))
    error = ratio.std() / np.sqrt(ratio.shape[0])
    assert abs(ratio.mean() - 1.0) < 5.0 * error
    assert error < 0.01


def test_start_density_is_the_gaussian_marginal():
    model = random_gmm4(np.random.default_rng(9), 4)
    s = _points(model, 300, seed=10)[0][:, :2]
    component = model.component_log_prob_s(s)
    assert component.shape == (300, 4)
    for j in range(4):
        reference = stats.multivariate_normal(model.means[j, :2], model.cov[j, :2, :2]).logpdf(s)
        np.testing.assert_allclose(component[:, j], reference, rtol=0, atol=1e-10)
    mixture = special.logsumexp(np.log(model.weights) + component, axis=1)
    np.testing.assert_allclose(model.log_prob_s(s), mixture, rtol=0, atol=1e-10)
    with pytest.raises(ValueError, match="expected s"):
        model.log_prob_s(np.zeros((5, 3)))


def test_weight_override_vector_and_matrix():
    model = random_gmm4(np.random.default_rng(11), 4)
    z, theta = _points(model, 300, seed=12)
    s = z[:, :2]
    rng = np.random.default_rng(13)
    vector = rng.dirichlet(np.ones(4))
    matrix = rng.dirichlet(np.ones(4), size=300)
    matrix[:, 0] = 0.0  # a zero weight removes the component
    matrix /= matrix.sum(axis=1, keepdims=True)
    component = model.component_log_prob(z, theta)
    component_s = model.component_log_prob_s(s)
    with np.errstate(divide="ignore"):
        for w in (vector, matrix):
            joint = special.logsumexp(np.log(w) + component, axis=1)
            np.testing.assert_allclose(model.log_prob(z, theta, weights=w), joint, atol=1e-10)
            start = special.logsumexp(np.log(w) + component_s, axis=1)
            np.testing.assert_allclose(model.log_prob_s(s, weights=w), start, atol=1e-10)
            resp = model.responsibilities(z, theta, weights=w)
            np.testing.assert_allclose(resp, np.exp(np.log(w) + component - joint[:, None]))
    assert np.all(model.responsibilities(z, theta, weights=matrix)[:, 0] == 0.0)
    for bad in (np.ones(3), np.ones((299, 4)), -np.ones(4), np.full(4, np.nan)):
        with pytest.raises(ValueError, match="weights"):
            model.log_prob(z, theta, weights=bad)
        with pytest.raises(ValueError, match="weights"):
            model.log_prob_s(s, weights=bad)


def test_weight_override_must_sum_to_one():
    model = random_gmm4(np.random.default_rng(11), 4)
    z, theta = _points(model, 300, seed=12)
    rng = np.random.default_rng(13)
    vector = rng.dirichlet(np.ones(4))
    matrix = rng.dirichlet(np.ones(4), size=300)
    one_bad_row = matrix.copy()
    one_bad_row[123] *= 1.0 + 1e-6
    for bad in (5.0 * vector, 0.999 * vector, np.zeros(4), 2.0 * matrix, one_bad_row):
        for method in (model.log_prob, model.responsibilities):
            with pytest.raises(ValueError, match="sum to 1"):
                method(z, theta, weights=bad)
        with pytest.raises(ValueError, match="sum to 1"):
            model.log_prob_s(z[:, :2], weights=bad)
    # Rounding of the sum is accepted, up to 1e-8.
    close = vector * (1.0 + 5e-9)
    np.testing.assert_allclose(
        model.log_prob(z, theta, weights=close), model.log_prob(z, theta, weights=vector)
    )


def test_a_pass_of_absurd_length_has_log_prob_minus_infinity_not_nan():
    model = random_gmm4(np.random.default_rng(11), 3)
    # exp(800) overflows. exp(400) is finite but its square is not. For exp(350) the
    # log-density is still a double, and it must not be replaced. The last row is an
    # ordinary pass.
    z = np.array([[50.0, 30.0, 800.0], [50.0, 30.0, 400.0], [50.0, 30.0, 350.0], [50.0, 30.0, 2.5]])
    theta = np.array([0.0, 2.0, -1.0, 0.3])
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        component = model.component_log_prob(z, theta)
        joint = model.log_prob(z, theta)
    assert np.all(component[:2] == -np.inf)
    assert np.all(np.isfinite(component[2:])) and np.all(component[2] < -1e300)
    np.testing.assert_array_equal(joint[:2], -np.inf)
    assert np.isfinite(joint[2])
    reference = _reference_component_log_prob(model, z[3:], theta[3:])[0]
    assert joint[3] == pytest.approx(
        special.logsumexp(np.log(model.weights) + reference), abs=1e-10
    )
    # A far point changes nothing for the other rows, and a row with a NaN stays NaN.
    np.testing.assert_allclose(model.log_prob(z[3:], theta[3:]), joint[3:], rtol=0, atol=1e-11)
    z[0, 2] = np.nan
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        assert np.isnan(model.log_prob(z, theta)[0])


def test_parts_without_a_closed_form_are_not_offered():
    model = random_gmm4(np.random.default_rng(14), 2)
    s, theta = np.zeros((3, 2)), np.zeros(3)
    with pytest.raises(NotImplementedError, match="no closed form"):
        model.component_log_prob_s_theta(s, theta)
    with pytest.raises(NotImplementedError, match="no closed form"):
        model.log_prob_s_theta(s, theta)
    with pytest.raises(NotImplementedError, match="no Gaussian law"):
        model.cond_ell_params(s, theta)


def test_results_do_not_depend_on_the_row_blocks():
    model = random_gmm4(np.random.default_rng(15), 3)
    z, theta = _points(model, 9000, seed=16)
    whole = model.log_prob(z, theta)
    np.testing.assert_allclose(whole[4000:4200], model.log_prob(z[4000:4200], theta[4000:4200]))
    np.testing.assert_allclose(
        model.log_prob_s(z[:, :2])[4090:4100], model.log_prob_s(z[4090:4100, :2])
    )


# ----- storage, sampling, counts -----------------------------------------------------------


def test_json_round_trip():
    model = random_gmm4(np.random.default_rng(17), 5)
    z, theta = _points(model, 200, seed=18)
    text = model.to_json()
    payload = json.loads(text)
    assert payload["family"] == "GMM4" and payload["n_components"] == 5
    assert set(payload["parameters"]) == {"weights", "means", "cov"}
    for restored in (GMM4.from_json(text), model_from_json(text)):
        assert isinstance(restored, GMM4)
        for name in ("weights", "means", "cov"):
            np.testing.assert_array_equal(getattr(restored, name), getattr(model, name))
        np.testing.assert_allclose(
            restored.log_prob(z, theta), model.log_prob(z, theta), rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(
            restored.log_prob_s(z[:, :2]), model.log_prob_s(z[:, :2]), rtol=0, atol=1e-12
        )
        assert restored.to_json() == text
    payload["family"] = "IND"
    with pytest.raises(ValueError, match="family"):
        GMM4.from_json(json.dumps(payload))


@pytest.mark.parametrize(("k", "q"), [(5, 74), (10, 149), (19, 284), (38, 569)])
def test_n_params(k, q):
    model = random_gmm4(np.random.default_rng(19), k)
    assert model.n_params == q == n_params("GMM4", k)
    assert k == model.K


def test_sampling_moments():
    rng = np.random.default_rng(20)
    model = random_gmm4(rng, 3)
    n = 200_000
    z, theta, labels = model.sample(n, rng)
    assert z.shape == (n, 3) and theta.shape == (n,)
    assert np.all(np.abs(theta) <= np.pi)
    np.testing.assert_allclose(np.bincount(labels, minlength=3) / n, model.weights, atol=0.005)
    y = start_end_points(z, theta)
    for j in range(3):
        rows = labels == j
        scale = np.sqrt(np.diag(model.cov[j]))
        np.testing.assert_allclose(y[rows].mean(axis=0), model.means[j], atol=0.03 * scale.max())
        np.testing.assert_allclose(
            np.cov(y[rows].T) / np.outer(scale, scale),
            model.cov[j] / np.outer(scale, scale),
            atol=0.03,
        )


def test_sampling_is_fixed_by_the_generator_seed():
    model = random_gmm4(np.random.default_rng(21), 3)
    first = model.sample(50, np.random.default_rng(1))
    again = model.sample(50, np.random.default_rng(1))
    other = model.sample(50, np.random.default_rng(2))
    for a, b in zip(first, again, strict=True):
        np.testing.assert_array_equal(a, b)
    assert not np.array_equal(first[0], other[0])


def test_constructor_checks_its_input():
    model = random_gmm4(np.random.default_rng(22), 3)
    with pytest.raises(ValueError, match="weights"):
        GMM4(np.array([0.5, 0.5, 0.5]), model.means, model.cov)
    with pytest.raises(ValueError, match="means"):
        GMM4(model.weights, model.means[:, :3], model.cov)
    with pytest.raises(ValueError, match="cov"):
        GMM4(model.weights, model.means, model.cov[:2])
    with pytest.raises(np.linalg.LinAlgError):
        GMM4(model.weights, model.means, -model.cov)
    with pytest.raises(ValueError, match="read-only"):
        model.means[0, 0] = 1.0


# ----- fit ---------------------------------------------------------------------------------


def test_controls_come_from_the_config_file():
    controls = GMM4Controls.from_yaml(NUMERICS)
    assert controls == GMM4Controls(covariance_type="full", init="k-means++")
    with pytest.raises(FrozenInstanceError):
        controls.init = "random"


GMM4_CONTROLS = GMM4Controls("full", "k-means++")
N_SMALL, SUBSAMPLE = 6000, 1500


def start_rule(**changes):
    """Start rule of the tests: 4 search runs to convergence on 1,500 rows, 2 final runs."""
    values = {
        "subsample_size": SUBSAMPLE,
        "n_short_runs": 4,
        "short_run_iterations": 1000,
        "n_full_runs": 2,
    }
    return init_controls(**{**values, **changes})


def _hier_passes(n, seed=24):
    """Passes that are not Gaussian in (s, e): EM needs many updates and the starts differ."""
    rng = np.random.default_rng(seed)
    z, theta, _ = random_hier(rng, 4, 3).sample(n, rng)
    return z, theta


@pytest.fixture(scope="module")
def small_fit():
    rng = np.random.default_rng(23)
    truth = random_gmm4(rng, 3, spread=25.0)
    z, theta, _ = truth.sample(N_SMALL, rng)
    held_out = truth.sample(N_SMALL, rng)
    controls = em_controls()
    start = start_rule()
    result = fit_gmm4(
        3, z, theta, controls, 20261115, gmm4_controls=GMM4_CONTROLS, init_controls=start
    )
    return truth, z, theta, held_out, controls, start, result


def _fit(z, theta, controls, start, k=3, seed=20261115, **options):
    return fit_gmm4(
        k, z, theta, controls, seed, gmm4_controls=GMM4_CONTROLS, init_controls=start, **options
    )


def test_fit_reports_every_run(small_fit):
    _, z, theta, _, _, start, result = small_fit
    assert isinstance(result.model, GMM4) and result.model.K == 3
    assert len(result.short_reports) == 4 and len(result.full_reports) == 2
    for run, report in enumerate(result.short_reports):
        assert report.family == "GMM4" and report.status == CONVERGED
        assert report.n_points == SUBSAMPLE and 1 <= report.iterations < 1000
        assert report.n_reinitializations == 0 and report.safeguards == ()
        assert report.seed == {
            "master_seed": 20261115,
            "stream": GMM4_STREAM,
            "keys": [3, run],
            "subsample_stream": SUBSAMPLE_STREAM,
            "stage": "short",
        }
    for report in (*result.short_reports, *result.full_reports):
        # One value per iterate: trace[i] is the mean log-likelihood after i updates.
        assert len(report.trace) == report.iterations + 1
        assert report.trace[-1] == report.log_likelihood
        assert report.best_iteration == report.iterations
        assert np.all(np.diff(report.trace) >= -1e-9)
    # The final runs continue the search runs with the highest subsample values, best first.
    values = [report.log_likelihood for report in result.short_reports]
    order = np.argsort(-np.array(values), kind="stable")[:2]
    assert [report.seed["keys"][1] for report in result.full_reports] == order.tolist()
    for report in result.full_reports:
        assert report.status == CONVERGED and report.n_points == N_SMALL
        assert report.seed["stage"] == "full" and not report.flagged
    # The kept run has the highest training log-likelihood, in the common measure.
    assert result.report in result.full_reports
    assert result.report.log_likelihood == max(r.log_likelihood for r in result.full_reports)
    assert result.model.log_prob(z, theta).mean() == pytest.approx(
        result.report.log_likelihood, abs=1e-11
    )
    json.dumps(result.report.to_dict())


def test_search_runs_use_the_subsample_of_the_other_families(small_fit):
    _, z, theta, _, controls, start, result = small_fit
    rows = subsample_rows(N_SMALL, SUBSAMPLE, stream(20261115, SUBSAMPLE_STREAM))
    assert rows.shape == (SUBSAMPLE,) and np.all(np.diff(rows) > 0)
    # A search run is one plain scikit-learn run on these rows from the seed of the run.
    report = result.short_reports[1]
    random_state = int(stream(20261115, GMM4_STREAM, 3, 1).generate_state(1)[0])
    reference = GaussianMixture(
        n_components=3,
        init_params="k-means++",
        tol=0.0,
        max_iter=report.iterations,
        reg_covar=controls.covariance_eigenvalue_floor,
        random_state=random_state,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reference.fit(start_end_points(z[rows], theta[rows]))
    shift = 2.0 * z[rows, 2].mean()
    np.testing.assert_allclose(
        report.trace[:-1], np.array(reference.lower_bounds_) + shift, atol=1e-9
    )
    assert report.log_likelihood == pytest.approx(
        reference.score(start_end_points(z[rows], theta[rows])) + shift, abs=1e-9
    )


def test_final_runs_start_at_the_parameters_of_their_search_runs():
    # The search stops after 3 updates, far from convergence, so the final run has work to
    # do and its first value shows where it started.
    z, theta = _hier_passes(4000)
    controls = em_controls()
    start = start_rule(n_short_runs=3, short_run_iterations=3, n_full_runs=2)
    result = _fit(z, theta, controls, start, k=5)
    rows = subsample_rows(4000, SUBSAMPLE, stream(20261115, SUBSAMPLE_STREAM))
    y_sub = start_end_points(z[rows], theta[rows])
    for report in result.full_reports:
        run = report.seed["keys"][1]
        search = result.short_reports[run]
        assert search.status == MAX_ITERATIONS and search.iterations == 3
        # The model of the search run, built again with scikit-learn alone.
        random_state = int(stream(20261115, GMM4_STREAM, 5, run).generate_state(1)[0])
        again = GaussianMixture(
            n_components=5,
            init_params="k-means++",
            tol=0.0,
            max_iter=3,
            reg_covar=controls.covariance_eigenvalue_floor,
            random_state=random_state,
        )
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            again.fit(y_sub)
        model = GMM4(again.weights_, again.means_, again.covariances_)
        assert model.log_prob(z[rows], theta[rows]).mean() == pytest.approx(
            search.log_likelihood, abs=1e-9
        )
        # First value of the final run: this model on all rows, before any update.
        assert report.trace[0] == pytest.approx(model.log_prob(z, theta).mean(), abs=1e-9)
        assert report.iterations > 5 and report.trace[-1] > report.trace[0] + 1e-3
        assert np.all(np.diff(report.trace) >= -1e-9)
        assert report.status == CONVERGED and report.n_points == 4000


def test_fit_recovers_the_model(small_fit):
    truth, z, theta, (z_new, theta_new, _), _, _, result = small_fit
    assert result.report.log_likelihood >= truth.log_prob(z, theta).mean() - 1e-3
    gap = truth.log_prob(z_new, theta_new).mean() - result.model.log_prob(z_new, theta_new).mean()
    assert 0.0 <= gap < 0.02
    order = np.argmin(
        np.linalg.norm(truth.means[:, None, :] - result.model.means[None, :, :], axis=2), axis=1
    )
    assert sorted(order.tolist()) == [0, 1, 2]
    np.testing.assert_allclose(result.model.weights[order], truth.weights, atol=0.02)
    np.testing.assert_allclose(result.model.means[order], truth.means, atol=0.6)


def test_runs_stop_by_the_project_stop_rule():
    z, theta = _hier_passes(4000)
    controls = em_controls()
    # All rows in the subsample: the search run is a run on the data set itself.
    start = start_rule(subsample_size=4000, n_short_runs=1, n_full_runs=1)
    result = _fit(z, theta, controls, start, k=5)
    report = result.short_reports[0]
    assert report.status == CONVERGED and 20 < report.iterations < 1000

    # The stop rule on the trace: met by the last two iterates that scikit-learn
    # evaluated, and by no pair before them. The returned parameters are one update
    # further, and the last value of the trace is theirs.
    trace = np.array(report.trace)
    change = np.abs(np.diff(trace[:-1]))
    limit = controls.stop_tolerance * (1.0 + np.abs(trace[:-2]))
    assert change[-1] <= limit[-1]
    assert np.all(change[:-1] > limit[:-1])

    # scikit-learn with its own absolute rule and the same tolerance runs longer.
    plain = GaussianMixture(
        n_components=5,
        init_params="k-means++",
        tol=controls.stop_tolerance,
        max_iter=controls.max_iterations,
        reg_covar=controls.covariance_eigenvalue_floor,
        random_state=int(stream(20261115, GMM4_STREAM, 5, 0).generate_state(1)[0]),
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        plain.fit(start_end_points(z, theta))
    assert plain.n_iter_ > report.iterations
    # The final run starts at a converged model of the same rows and stops at once.
    assert result.report.status == CONVERGED and result.report.iterations <= 3


def test_fit_is_fixed_by_the_master_seed(small_fit):
    _, z, theta, _, controls, start, result = small_fit
    again = _fit(z, theta, controls, start)
    assert again.model.to_json() == result.model.to_json()
    assert again.short_reports == result.short_reports
    assert again.full_reports == result.full_reports
    # Another master seed: another subsample and other starts.
    z2, theta2 = _hier_passes(4000)
    one = _fit(z2, theta2, controls, start, k=5)
    other = _fit(z2, theta2, controls, start, k=5, seed=7)
    assert [r.trace for r in other.short_reports] != [r.trace for r in one.short_reports]
    assert other.model.to_json() != one.model.to_json()


def test_iteration_limits_are_reported(small_fit):
    _, z, theta, _, _, _, _ = small_fit
    z2, theta2 = _hier_passes(4000)
    controls = em_controls(max_iterations=2)
    with warnings.catch_warnings():
        warnings.simplefilter("error")  # the fit must not leak a convergence warning
        result = _fit(z2, theta2, controls, start_rule(short_run_iterations=4), k=5)
    # The search runs have their own limit, the final runs the limit of the EM controls.
    assert all(report.status == MAX_ITERATIONS for report in result.short_reports)
    assert all(report.iterations == 4 for report in result.short_reports)
    assert all(report.status == MAX_ITERATIONS for report in result.full_reports)
    assert all(report.iterations == 2 for report in result.full_reports)
    assert result.report.flagged and np.isfinite(result.report.log_likelihood)


def test_stream_keys_give_other_streams_and_are_recorded():
    z, theta = _hier_passes(3000)
    controls = em_controls(max_iterations=8)
    start = start_rule(n_short_runs=2, short_run_iterations=8, n_full_runs=2)
    plain = _fit(z, theta, controls, start, k=5)
    keyed = _fit(z, theta, controls, start, k=5, stream_keys=(4, 1))
    again = _fit(z, theta, controls, start, k=5, stream_keys=[4, 1])
    empty = _fit(z, theta, controls, start, k=5, stream_keys=())
    assert again.model.to_json() == keyed.model.to_json()
    assert again.short_reports == keyed.short_reports
    assert empty.model.to_json() == plain.model.to_json()
    for run, report in enumerate(keyed.short_reports):
        assert report.seed == {
            "master_seed": 20261115,
            "stream": GMM4_STREAM,
            "keys": [5, run, 4, 1],
            "subsample_stream": SUBSAMPLE_STREAM,
            "stage": "short",
            "stream_keys": [4, 1],
        }
    assert [r.trace for r in keyed.short_reports] != [r.trace for r in plain.short_reports]

    # The keys move the subsample too, and the seed of a run is the first word of its stream.
    rows = subsample_rows(3000, SUBSAMPLE, stream(20261115, SUBSAMPLE_STREAM, 4, 1))
    assert not np.array_equal(
        rows, subsample_rows(3000, SUBSAMPLE, stream(20261115, SUBSAMPLE_STREAM))
    )
    random_state = int(stream(20261115, GMM4_STREAM, 5, 0, 4, 1).generate_state(1)[0])
    reference = GaussianMixture(
        n_components=5,
        init_params="k-means++",
        tol=0.0,
        max_iter=8,
        reg_covar=controls.covariance_eigenvalue_floor,
        random_state=random_state,
    )
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        reference.fit(start_end_points(z[rows], theta[rows]))
    shift = 2.0 * z[rows, 2].mean()
    np.testing.assert_allclose(
        keyed.short_reports[0].trace[:-1], np.array(reference.lower_bounds_) + shift, atol=1e-9
    )


# ----- failures and bad input --------------------------------------------------------------


def test_fit_rejects_bad_arguments_before_any_run(small_fit):
    _, z, theta, _, controls, start, _ = small_fit

    def run(K=3, z=z, theta=theta, controls=controls, gmm4_controls=GMM4_CONTROLS, start=start):
        return fit_gmm4(
            K, z, theta, controls, 20261115, gmm4_controls=gmm4_controls, init_controls=start
        )

    bad_theta = theta.copy()
    bad_theta[5] = np.nan
    with pytest.raises(ValueError, match="theta holds 1 non-finite"):
        run(theta=bad_theta)
    bad_z = z.copy()
    bad_z[7, 0] = np.inf
    with pytest.raises(ValueError, match="z holds 1 non-finite"):
        run(z=bad_z)
    long = z.copy()
    long[3, 2] = 800.0
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with pytest.raises(ValueError, match="end point"):
            run(z=long)
    with pytest.raises(ValueError, match="expected z"):
        run(theta=theta[:-1])
    with pytest.raises(ValueError, match="too few"):
        run(K=7, z=z[:6], theta=theta[:6])
    with pytest.raises(ValueError, match="too few"):
        run(K=7, start=start_rule(subsample_size=6))
    with pytest.raises(ValueError, match="at least 1"):
        run(K=0)
    with pytest.raises(ValueError, match="at least one iteration"):
        run(controls=em_controls(max_iterations=0))
    with pytest.raises(ValueError, match="at least one iteration"):
        run(start=start_rule(short_run_iterations=0))
    with pytest.raises(ValueError, match="stop_tolerance"):
        run(controls=em_controls(stop_tolerance=np.nan))
    with pytest.raises(ValueError, match="full covariances"):
        run(gmm4_controls=GMM4Controls("diag", "k-means++"))
    with pytest.raises(ValueError, match="unknown init"):
        run(gmm4_controls=GMM4Controls("full", "farthest"))
    with pytest.raises(ValueError, match="n_short_runs"):
        run(start=start_rule(n_short_runs=0))
    with pytest.raises(ValueError, match="n_full_runs"):
        run(start=start_rule(n_full_runs=0))


def test_failed_search_run_is_reported_with_the_error_text(small_fit, monkeypatch):
    _, z, theta, _, controls, start, result = small_fit
    run_start = gmm4_module._run_start
    calls = []

    def first_run_fails(estimator, y, shift, controls):
        calls.append(1)
        if len(calls) == 1:
            raise ValueError("ill-defined empirical covariance")
        return run_start(estimator, y, shift, controls)

    monkeypatch.setattr(gmm4_module, "_run_start", first_run_fails)
    partial = _fit(z, theta, controls, start)
    failed = partial.short_reports[0]
    assert failed.status == NUMERICAL_FAILURE and failed.flagged
    assert failed.error == "ValueError: ill-defined empirical covariance"
    assert failed.trace == () and np.isnan(failed.log_likelihood)
    assert json.loads(json.dumps(failed.to_dict()))["error"] == failed.error
    # The other search runs are the same as without the failure, the failed one is not
    # continued, and a good run is kept.
    assert partial.short_reports[1:] == result.short_reports[1:]
    assert 0 not in [report.seed["keys"][1] for report in partial.full_reports]
    assert partial.report.status == CONVERGED and partial.report.error is None
    assert not partial.report.flagged

    # An error that is not a failure of the numbers is not turned into a status.
    def broken(estimator, y, shift, controls):
        raise TypeError("a bug")

    monkeypatch.setattr(gmm4_module, "_run_start", broken)
    with pytest.raises(TypeError, match="a bug"):
        _fit(z, theta, controls, start)


def test_all_runs_failed(small_fit, monkeypatch):
    _, z, theta, _, controls, start, result = small_fit
    run_start = gmm4_module._run_start

    # No search run returns parameters: nothing can be continued.
    def no_parameters(estimator, y, shift, controls):
        raise np.linalg.LinAlgError("singular")

    monkeypatch.setattr(gmm4_module, "_run_start", no_parameters)
    with pytest.raises(NumericalFailure, match="all 4 search runs of GMM4-3 failed"):
        _fit(z, theta, controls, start)

    # Every final run has a non-finite value in its trace but returns usable parameters:
    # the best failed final run is kept, as a numerical failure.
    def gap_on_all_rows(estimator, y, shift, controls):
        converged, trace = run_start(estimator, y, shift, controls)
        if y.shape[0] == N_SMALL:
            trace[0] = np.nan
        return converged, trace

    monkeypatch.setattr(gmm4_module, "_run_start", gap_on_all_rows)
    kept = _fit(z, theta, controls, start)
    assert kept.short_reports == result.short_reports
    assert all(report.status == NUMERICAL_FAILURE for report in kept.full_reports)
    assert kept.report.status == NUMERICAL_FAILURE and kept.report.flagged
    assert "not finite" in kept.report.error
    values = [report.log_likelihood for report in kept.full_reports]
    assert kept.report.log_likelihood == max(values)
    assert kept.report is kept.full_reports[int(np.argmax(values))]
    assert kept.model.to_json() == result.model.to_json()

    # No final run returns parameters: nothing can be kept.
    def fails_on_all_rows(estimator, y, shift, controls):
        if y.shape[0] == N_SMALL:
            raise np.linalg.LinAlgError("singular")
        return run_start(estimator, y, shift, controls)

    monkeypatch.setattr(gmm4_module, "_run_start", fails_on_all_rows)
    with pytest.raises(NumericalFailure, match="all 2 final runs of GMM4-3 failed"):
        _fit(z, theta, controls, start)
