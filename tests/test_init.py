"""Cylindrical k-means seeding, the start from a partition and the multi-start fit."""

from dataclasses import FrozenInstanceError, replace

import numpy as np
import pytest

import cylmix.init as init_module
from cylmix.em import (
    CONVERGED,
    MAX_ITERATIONS,
    NUMERICAL_FAILURE,
    REINITIALIZATION,
    FitReport,
    NumericalFailure,
    global_covariance,
    run_em,
)
from cylmix.init import (
    InitControls,
    cylindrical_kmeans,
    embed_cylindrical,
    embed_direction,
    embed_linear,
    first_model,
    fit,
    kmeanspp_seeds,
    lloyd,
    start_from_partition,
    subsample_rows,
)
from cylmix.models import CYL, CYL_FAMILY, IND, IND_FAMILY
from cylmix.seeds import stream
from model_helpers import (
    NUMERICS,
    em_controls,
    init_controls,
    random_cyl,
    random_ind,
    random_parts,
    unit,
)

# Corners of a tetrahedron: four centers in general position, so that every direction of
# the linear block separates clusters (the distance scales z by its full-sample covariance).
CORNERS = np.array([[1.0, 1.0, 1.0], [1.0, -1.0, -1.0], [-1.0, 1.0, -1.0], [-1.0, -1.0, 1.0]])


def _separated_cyl(rng, k):
    """A cylindrical mixture with up to four components that are far apart in z and theta."""
    parts = random_parts(rng, k, spread=0.0)
    parts["alpha"] = parts["alpha"] + CORNERS[:k] * np.array([60.0, 45.0, 4.0])
    parts["weights"] = np.full(k, 1.0 / k)
    parts["mu"] = -np.pi + 2.0 * np.pi * (np.arange(k) + 0.5) / k
    parts["kappa"] = np.full(k, 8.0)
    return CYL(**parts)


def _same_partition(a, b):
    """True if two label vectors describe the same partition."""
    pairs = {(int(i), int(j)) for i, j in zip(a, b, strict=True)}
    return len(pairs) == len(set(a.tolist())) == len(set(b.tolist()))


# ----- controls ----------------------------------------------------------------------------


def test_init_controls_come_from_the_config_file():
    controls = InitControls.from_yaml(NUMERICS)
    assert controls == InitControls(
        subsample_size=100_000,
        kmeanspp_lambda=1,
        max_lloyd_steps=10,
        n_short_runs=30,
        short_run_iterations=5000,
        n_full_runs=3,
        resultant_floor=1e-6,
    )
    with pytest.raises(FrozenInstanceError):
        controls.n_full_runs = 1


# ----- distance ----------------------------------------------------------------------------


def test_embedding_distance_is_the_cylindrical_distance():
    # D[x : y] = (z_x - z_y)^T S^-1 (z_x - z_y) / (2 d) + lam (1 - u_x^T u_y) / max(1 - R^2, eps)
    rng = np.random.default_rng(1)
    truth = random_cyl(rng, 3)
    z, theta, _ = truth.sample(400, rng)
    lam = 0.7
    e = embed_cylindrical(z, theta, lam, 1e-6, 1e-6)
    assert e.shape == (400, 5)
    cov = np.cov(z.T, bias=True)
    u = unit(theta)
    resultant = np.linalg.norm(u.mean(axis=0))
    i, j = rng.integers(400, size=(2, 300))
    diff = z[i] - z[j]
    linear = np.einsum("ni,ij,nj->n", diff, np.linalg.inv(cov), diff) / 6.0
    circular = lam * (1.0 - np.sum(u[i] * u[j], axis=1)) / (1.0 - resultant**2)
    np.testing.assert_allclose(np.sum((e[i] - e[j]) ** 2, axis=1), linear + circular, atol=1e-10)
    np.testing.assert_allclose(
        np.sum((embed_linear(z, cov)[i] - embed_linear(z, cov)[j]) ** 2, axis=1), linear, atol=1e-10
    )


def test_expected_distance_between_two_random_observations_is_one_per_block():
    rng = np.random.default_rng(2)
    truth = random_cyl(rng, 3)
    z, theta, _ = truth.sample(1500, rng)
    linear = embed_linear(z, global_covariance(z, 1e-6))
    circular = embed_direction(theta, 1.0, 1e-6)
    for e in (linear, circular):
        gram = e @ e.T
        squared = np.diag(gram)[:, None] + np.diag(gram)[None, :] - 2.0 * gram
        assert squared.mean() == pytest.approx(1.0, abs=1e-9)


def test_resultant_floor_guards_a_sample_with_one_direction():
    e = embed_direction(np.full(10, 0.3), 1.0, 1e-6)
    np.testing.assert_allclose(np.linalg.norm(e, axis=1), np.sqrt(1.0 / 2e-6))


# ----- seeding and Lloyd steps -------------------------------------------------------------


def test_kmeanspp_seeds_are_distinct_and_fixed_by_the_seed():
    rng = np.random.default_rng(3)
    e = rng.normal(size=(500, 5))
    first = kmeanspp_seeds(e, 12, np.random.default_rng(7))
    again = kmeanspp_seeds(e, 12, np.random.default_rng(7))
    other = kmeanspp_seeds(e, 12, np.random.default_rng(8))
    np.testing.assert_array_equal(first, again)
    assert not np.array_equal(first, other)
    assert len(set(first.tolist())) == 12
    assert first.min() >= 0 and first.max() < 500


def test_kmeanspp_seeds_spread_over_separated_clusters():
    rng = np.random.default_rng(4)
    centers = np.array([[0.0, 0.0], [50.0, 0.0], [0.0, 50.0], [50.0, 50.0]])
    cluster = rng.integers(4, size=800)
    e = centers[cluster] + rng.normal(size=(800, 2))
    for seed in range(10):
        seeds = kmeanspp_seeds(e, 4, np.random.default_rng(seed))
        assert sorted(cluster[seeds].tolist()) == [0, 1, 2, 3]


def test_kmeanspp_seeds_with_repeated_points():
    e = np.zeros((6, 2))
    seeds = kmeanspp_seeds(e, 4, np.random.default_rng(0))
    assert len(set(seeds.tolist())) == 4
    with pytest.raises(ValueError, match="distinct seeds"):
        kmeanspp_seeds(e, 7, np.random.default_rng(0))


def test_cylindrical_kmeans_recovers_separated_components():
    rng = np.random.default_rng(5)
    truth = _separated_cyl(rng, 4)
    z, theta, labels = truth.sample(2000, rng)
    result = cylindrical_kmeans(z, theta, 4, np.random.default_rng(1), init_controls(), 1e-6)
    assert _same_partition(result.labels, labels)
    assert result.status == CONVERGED
    assert 1 <= result.steps <= 10
    assert result.n_reseeded == 0
    # Labels are the nearest centroid, and the direction block of a centroid has the
    # common length of the data rows.
    e = embed_cylindrical(z, theta, 1.0, 1e-6, 1e-6)
    squared = ((e[:, None, :] - result.centroids[None, :, :]) ** 2).sum(axis=2)
    np.testing.assert_array_equal(result.labels, squared.argmin(axis=1))
    np.testing.assert_allclose(result.distance, squared.min(axis=1), atol=1e-9)
    np.testing.assert_allclose(
        np.linalg.norm(result.centroids[:, 3:], axis=1), np.linalg.norm(e[0, 3:]), rtol=1e-12
    )
    for j in range(4):
        np.testing.assert_allclose(result.centroids[j, :3], e[result.labels == j, :3].mean(axis=0))


def test_lloyd_step_limit():
    rng = np.random.default_rng(6)
    truth = random_cyl(rng, 6, spread=1.0)
    z, theta, _ = truth.sample(3000, rng)
    e = embed_cylindrical(z, theta, 1.0, 1e-6, 1e-6)
    seeds = kmeanspp_seeds(e, 6, np.random.default_rng(2))
    one = lloyd(e, seeds, 1, n_direction=2)
    assert one.status == MAX_ITERATIONS and one.steps == 1
    squared = ((e[:, None, :] - one.centroids[None, :, :]) ** 2).sum(axis=2)
    np.testing.assert_array_equal(one.labels, squared.argmin(axis=1))
    # More steps never increase the within-cluster distance.
    many = lloyd(e, seeds, 10, n_direction=2)
    assert many.steps <= 10
    assert many.distance.sum() <= one.distance.sum()


def test_lloyd_reseeds_an_empty_cluster_at_the_farthest_point():
    rng = np.random.default_rng(7)
    e = np.concatenate([rng.normal(size=(50, 2)), rng.normal(size=(50, 2)) + [30.0, 0.0]])
    e = np.concatenate([e[:1], e])  # rows 0 and 1 are the same point
    far = np.array([[1000.0, 0.0]])
    e = np.concatenate([e, far])
    # Seeds 0 and 1 coincide: ties go to the smaller index, so cluster 1 starts empty.
    result = lloyd(e, np.array([0, 1]), 10)
    assert result.n_reseeded >= 1
    assert result.status == CONVERGED
    assert np.bincount(result.labels, minlength=2).min() >= 1
    assert result.labels[-1] != result.labels[0]


def test_kmeans_pieces_work_on_one_block_alone():
    rng = np.random.default_rng(8)
    # Directions alone: two groups around 0 and around pi.
    group = rng.integers(2, size=600)
    theta = np.pi * group + rng.vonmises(0.0, 20.0, size=600)
    e = embed_direction(theta, 1.0, 1e-6)
    result = lloyd(e, kmeanspp_seeds(e, 2, rng), 10, n_direction=2)
    assert _same_partition(result.labels, group)
    mean_direction = np.arctan2(result.centroids[:, 1], result.centroids[:, 0])
    np.testing.assert_allclose(np.sort(np.abs(mean_direction)), [0.0, np.pi], atol=0.1)
    # The linear block alone.
    group = rng.integers(4, size=600)
    z = 40.0 * CORNERS[group] + rng.normal(size=(600, 3))
    e = embed_linear(z, global_covariance(z, 1e-6))
    result = lloyd(e, kmeanspp_seeds(e, 4, rng), 10)
    assert _same_partition(result.labels, group)


# ----- from a partition to a model ---------------------------------------------------------


@pytest.mark.parametrize("family", [CYL_FAMILY, IND_FAMILY])
def test_start_from_partition_fits_each_cluster(family):
    rng = np.random.default_rng(9)
    truth = _separated_cyl(rng, 3)
    z, theta, labels = truth.sample(6000, rng)
    controls = em_controls()
    result = start_from_partition(family, labels, 3, z, theta, controls)
    model = result.model
    assert type(model).family == family.name
    assert result.safeguards == frozenset() and result.n_reinitialized == 0
    np.testing.assert_allclose(model.weights, np.bincount(labels) / 6000, rtol=1e-12)
    np.testing.assert_allclose(model.mu, truth.mu, atol=0.05)
    np.testing.assert_allclose(model.kappa, truth.kappa, rtol=0.15)
    if family.name == "CYL":
        # With the true labels this is the maximum-likelihood fit of each component.
        gain = model.log_prob(z, theta).mean() - truth.log_prob(z, theta).mean()
        assert 0.0 <= gain < 0.02
        np.testing.assert_allclose(model.cov, truth.cov, rtol=0.2, atol=2.0)
    else:
        for j in range(3):
            np.testing.assert_allclose(model.mean[j], z[labels == j].mean(axis=0), rtol=1e-10)
            np.testing.assert_allclose(
                model.cov[j], np.cov(z[labels == j].T, bias=True), rtol=1e-8, atol=1e-10
            )


def test_start_from_partition_reseeds_a_small_cluster():
    rng = np.random.default_rng(10)
    truth = _separated_cyl(rng, 2)
    z, theta, labels = truth.sample(1000, rng)
    labels = np.where(np.arange(1000) < 7, 2, labels)  # cluster 2 has 7 rows
    controls = em_controls(min_effective_size=50)
    worst_first = np.array([123, 5, 77])
    result = start_from_partition(CYL_FAMILY, labels, 3, z, theta, controls, worst_first)
    assert result.n_reinitialized == 1
    assert REINITIALIZATION in result.safeguards
    np.testing.assert_array_equal(result.model.alpha[2], z[123])
    # The re-seeded cluster gets the mass 1 / 3 before the weights are rescaled.
    assert result.model.weights[2] == pytest.approx((1 / 3) / (993 / 1000 + 1 / 3), rel=1e-12)
    with pytest.raises(NumericalFailure, match="minimum size"):
        start_from_partition(CYL_FAMILY, labels, 3, z, theta, controls)


# ----- multi-start fit ---------------------------------------------------------------------


def test_subsample_rows():
    seed = stream(20261115, "init-subsample")
    rows = subsample_rows(1000, 100, seed)
    assert rows.shape == (100,)
    assert np.all(np.diff(rows) > 0) and rows.min() >= 0 and rows.max() < 1000
    np.testing.assert_array_equal(
        rows, subsample_rows(1000, 100, stream(20261115, "init-subsample"))
    )
    assert not np.array_equal(rows, subsample_rows(1000, 100, stream(1, "init-subsample")))
    np.testing.assert_array_equal(subsample_rows(80, 100, seed), np.arange(80))


@pytest.fixture(scope="module")
def small_fit():
    rng = np.random.default_rng(11)
    truth = random_cyl(rng, 3, spread=2.0)
    z, theta, _ = truth.sample(6000, rng)
    held_out = truth.sample(6000, rng)
    controls = em_controls(min_effective_size=20)
    start = init_controls(
        subsample_size=2500, n_short_runs=4, short_run_iterations=5, n_full_runs=2
    )
    result = fit("CYL", 3, z, theta, controls, 20261115, init_controls=start)
    return truth, z, theta, held_out, controls, start, result


def test_fit_runs_the_short_and_full_stages(small_fit):
    _, z, theta, _, _, start, result = small_fit
    assert isinstance(result.model, CYL) and result.model.K == 3
    assert len(result.short_reports) == 4 and len(result.full_reports) == 2
    for run, report in enumerate(result.short_reports):
        assert report.n_points == 2500
        assert report.iterations <= start.short_run_iterations
        assert report.seed == {
            "master_seed": 20261115,
            "stream": "init-kmeanspp",
            "keys": [3, run],
            "subsample_stream": "init-subsample",
            "stage": "short",
        }
    # The full runs continue the short runs with the highest subsample log-likelihood.
    short = np.array([report.log_likelihood for report in result.short_reports])
    best = np.argsort(-short, kind="stable")[:2]
    assert [report.seed["keys"][1] for report in result.full_reports] == best.tolist()
    for report in result.full_reports:
        assert report.n_points == 6000 and report.seed["stage"] == "full"
        assert report.status == CONVERGED
    # The kept run has the highest training log-likelihood, and the model reproduces it.
    assert result.report in result.full_reports
    assert result.report.log_likelihood == max(r.log_likelihood for r in result.full_reports)
    assert result.model.log_prob(z, theta).mean() == pytest.approx(
        result.report.log_likelihood, abs=1e-11
    )


def test_fit_recovers_the_model(small_fit):
    truth, z, theta, (z_new, theta_new, _), _, _, result = small_fit
    assert result.report.log_likelihood >= truth.log_prob(z, theta).mean() - 1e-3
    gap = truth.log_prob(z_new, theta_new).mean() - result.model.log_prob(z_new, theta_new).mean()
    assert 0.0 <= gap < 0.03


def test_fit_is_fixed_by_the_master_seed(small_fit):
    _, z, theta, _, controls, start, result = small_fit
    again = fit(CYL_FAMILY, 3, z, theta, controls, 20261115, init_controls=start, n_jobs=3)
    assert again.model.to_json() == result.model.to_json()
    assert again.full_reports == result.full_reports
    assert again.short_reports == result.short_reports
    other = fit("CYL", 3, z, theta, controls, 7, init_controls=start)
    short = [report.log_likelihood for report in result.short_reports]
    assert [report.log_likelihood for report in other.short_reports] != short


def test_fit_of_the_independent_family(small_fit):
    _, z, theta, _, controls, start, result = small_fit
    ind = fit("IND", 3, z, theta, controls, 20261115, init_controls=start)
    assert isinstance(ind.model, IND)
    assert ind.model.n_params == 35 and result.model.n_params == 53
    # The data have direct dependence, so the cylindrical family must fit better.
    assert ind.report.log_likelihood < result.report.log_likelihood
    with pytest.raises(ValueError, match="unknown family"):
        fit("XYZ", 3, z, theta, controls, 20261115, init_controls=start)


def test_fit_uses_all_rows_when_the_data_are_smaller_than_the_subsample(small_fit):
    _, z, theta, _, controls, start, _ = small_fit
    few = init_controls(
        subsample_size=10_000, n_short_runs=2, short_run_iterations=3, n_full_runs=3
    )
    result = fit("IND", 2, z[:1500], theta[:1500], controls, 20261115, init_controls=few)
    assert all(report.n_points == 1500 for report in result.short_reports)
    # Only two short runs exist, so only two full runs are made.
    assert len(result.full_reports) == 2


# ----- seed streams ------------------------------------------------------------------------

# Log-likelihoods of the fits below with the streams (master seed, name, K, run), recorded
# before the stream keys were added. Order: kept run, full runs, short runs.
RECORDED = {
    "CYL": (
        -10.072102472637638,
        [-10.072125848909925, -10.072102472637638],
        [-10.100145351545788, -10.100749642042382, -10.107173071404192, -10.111619389068276],
        [34, 28],
    ),
    "IND": (
        -10.106570731934692,
        [-10.106668192171966, -10.106570731934692],
        [-10.142087404818403, -10.143043603090096, -10.143963318193416, -10.144651113060798],
        [25, 13],
    ),
}


@pytest.mark.parametrize("family", ["CYL", "IND"])
def test_fit_without_stream_keys_is_the_recorded_fit(small_fit, family):
    _, z, theta, _, controls, start, cyl = small_fit
    result = (
        cyl
        if family == "CYL"
        else fit(family, 3, z, theta, controls, 20261115, init_controls=start)
    )
    kept, full, short, iterations = RECORDED[family]
    assert result.report.log_likelihood == pytest.approx(kept, abs=1e-12)
    assert result.report.seed["keys"] == [3, 1]
    assert [r.log_likelihood for r in result.full_reports] == pytest.approx(full, abs=1e-12)
    assert [r.log_likelihood for r in result.short_reports] == pytest.approx(short, abs=1e-12)
    assert [r.iterations for r in result.full_reports] == iterations
    # No keys: the seed of a report has the same entries as before.
    assert "stream_keys" not in result.report.seed
    empty = fit(family, 3, z, theta, controls, 20261115, init_controls=start, stream_keys=())
    assert empty.model.to_json() == result.model.to_json()
    assert empty.full_reports == result.full_reports
    assert empty.short_reports == result.short_reports


def test_stream_keys_give_other_streams_and_are_recorded(small_fit):
    _, z, theta, _, controls, start, result = small_fit
    keyed = fit("CYL", 3, z, theta, controls, 20261115, init_controls=start, stream_keys=(4, 1))
    again = fit("CYL", 3, z, theta, controls, 20261115, init_controls=start, stream_keys=[4, 1])
    other = fit("CYL", 3, z, theta, controls, 20261115, init_controls=start, stream_keys=(4, 2))
    assert again.model.to_json() == keyed.model.to_json()
    assert again.full_reports == keyed.full_reports and again.short_reports == keyed.short_reports
    for run, report in enumerate(keyed.short_reports):
        assert report.seed == {
            "master_seed": 20261115,
            "stream": "init-kmeanspp",
            "keys": [3, run, 4, 1],
            "subsample_stream": "init-subsample",
            "stage": "short",
            "stream_keys": [4, 1],
        }
    assert keyed.report.seed["stream_keys"] == [4, 1] and keyed.report.seed["stage"] == "full"
    assert keyed.report.seed["keys"][2:] == [4, 1]
    short = [[r.log_likelihood for r in fitted.short_reports] for fitted in (result, keyed, other)]
    assert short[0] != short[1] and short[1] != short[2] and short[0] != short[2]

    # Both streams take the keys: the subsample rows and the seeding of each run.
    rows = subsample_rows(6000, 2500, stream(20261115, "init-subsample", 4, 1))
    assert not np.array_equal(rows, subsample_rows(6000, 2500, stream(20261115, "init-subsample")))
    rng = np.random.default_rng(stream(20261115, "init-kmeanspp", 3, 0, 4, 1))
    first = first_model(CYL_FAMILY, 3, z[rows], theta[rows], rng, controls, start)
    short_controls = replace(controls, max_iterations=start.short_run_iterations)
    _, by_hand = run_em(CYL_FAMILY, first.model, z[rows], theta[rows], short_controls)
    assert by_hand.trace == keyed.short_reports[0].trace
    with pytest.raises(TypeError):
        fit("CYL", 3, z, theta, controls, 20261115, init_controls=start, stream_keys=(1.5,))


# ----- history, failures and bad input -----------------------------------------------------


def test_full_run_reports_the_reinitializations_of_its_short_run():
    # Three clusters of 2000 rows, but a subsample of 300 rows: about 100 rows per cluster,
    # below the minimum size of 150. So every short run re-seeds in every update. On all
    # rows the clusters are large enough.
    rng = np.random.default_rng(31)
    truth = _separated_cyl(rng, 3)
    z, theta, _ = truth.sample(6000, rng)
    controls = em_controls(min_effective_size=150, max_reinitializations=12)
    start = init_controls(subsample_size=300, n_short_runs=3, short_run_iterations=4, n_full_runs=2)
    result = fit("CYL", 3, z, theta, controls, 20261115, init_controls=start)
    report = result.report
    short = result.short_reports[report.seed["keys"][1]]
    assert short.n_reinitializations > 0 and REINITIALIZATION in short.safeguards
    assert short.n_prior_reinitializations == 0 and short.flagged

    # The full run counts from zero and has its own budget: the chain as a whole made more
    # re-seedings than one budget, and the run still converged.
    assert report.status == CONVERGED
    assert report.n_reinitializations <= controls.max_reinitializations
    assert report.n_prior_reinitializations == short.n_reinitializations
    assert report.n_reinitializations + report.n_prior_reinitializations > 12
    assert report.prior_safeguards == short.safeguards
    # The last update was clean, and the fit is flagged because of its history.
    assert report.safeguards_final == () and report.flagged
    record = report.to_dict()
    assert record["n_prior_reinitializations"] == short.n_reinitializations
    assert record["prior_safeguards"] == [REINITIALIZATION] and record["flagged"] is True
    for full in result.full_reports:
        before = result.short_reports[full.seed["keys"][1]]
        assert full.n_prior_reinitializations == before.n_reinitializations


def test_fit_keeps_the_best_failed_run_when_all_full_runs_failed():
    # Three components on 1000 rows cannot all hold the minimum of 400 rows. One update is
    # within the budget of 5 re-seedings, a run to convergence is not.
    rng = np.random.default_rng(13)
    truth = random_ind(rng, 3)
    z, theta, _ = truth.sample(1000, rng)
    controls = em_controls(min_effective_size=400, max_reinitializations=5)
    start = init_controls(
        subsample_size=10_000, n_short_runs=4, short_run_iterations=1, n_full_runs=3
    )
    result = fit("IND", 3, z, theta, controls, 20261115, init_controls=start)
    assert all(report.status == NUMERICAL_FAILURE for report in result.full_reports)
    values = [report.log_likelihood for report in result.full_reports]
    assert np.all(np.isfinite(values))
    # Not the first run: the one whose best admissible iterate has the highest value.
    best = int(np.argmax(values))
    assert best != 0 and result.report is result.full_reports[best]
    assert result.report.status == NUMERICAL_FAILURE and result.report.flagged
    assert "budget" in result.report.error
    assert result.model.log_prob(z, theta).mean() == pytest.approx(max(values), abs=1e-11)


def _fake_runs(monkeypatch, short_values, full_values):
    """Replace the EM runs of ``fit`` by reports with the given log-likelihood per run."""

    def fake(family, model, z, theta, controls, *, seed, **options):
        run = seed["keys"][1]
        full = seed["stage"] == "full"
        report = FitReport(
            family=family.name,
            status=NUMERICAL_FAILURE if full else CONVERGED,
            iterations=1,
            n_reinitializations=0,
            safeguards=(),
            safeguards_final=(),
            log_likelihood=(full_values if full else short_values)[run],
            best_iteration=1,
            n_points=z.shape[0],
            trace=(),
            seed=dict(seed),
        )
        return f"model of run {run}", report

    monkeypatch.setattr(init_module, "run_fit", fake)


def test_equal_failed_runs_are_kept_in_seed_order(small_fit, monkeypatch):
    _, z, theta, _, controls, start, _ = small_fit
    # Rank order of the short runs: 2, 0, 3. All full runs fail.
    short = [-10.2, -10.9, -10.1, -10.3]
    start = replace(start, n_full_runs=3)

    _fake_runs(monkeypatch, short, [-11.0, np.nan, -11.0, -11.0])
    result = fit("CYL", 3, z, theta, controls, 20261115, init_controls=start)
    assert [report.seed["keys"][1] for report in result.full_reports] == [2, 0, 3]
    assert result.report.seed["keys"][1] == 0 and result.model == "model of run 0"
    assert result.report.status == NUMERICAL_FAILURE and result.report.flagged

    _fake_runs(monkeypatch, short, [-11.0, np.nan, -11.0, -10.5])
    result = fit("CYL", 3, z, theta, controls, 20261115, init_controls=start)
    assert result.report.seed["keys"][1] == 3 and result.model == "model of run 3"

    # A run without an admissible iterate has no log-likelihood and is never kept.
    _fake_runs(monkeypatch, short, [np.nan, -10.0, -11.0, np.nan])
    result = fit("CYL", 3, z, theta, controls, 20261115, init_controls=start)
    assert result.report.seed["keys"][1] == 2
    _fake_runs(monkeypatch, short, [np.nan, np.nan, np.nan, np.nan])
    with pytest.raises(NumericalFailure, match="without an admissible iterate"):
        fit("CYL", 3, z, theta, controls, 20261115, init_controls=start)


def test_fit_rejects_non_finite_data(small_fit):
    _, z, theta, _, controls, start, _ = small_fit
    bad_theta = theta.copy()
    bad_theta[5] = np.nan
    with pytest.raises(ValueError, match="theta holds 1 non-finite"):
        fit("CYL", 3, z, bad_theta, controls, 20261115, init_controls=start)
    bad_z = z.copy()
    bad_z[7, 2] = -np.inf
    with pytest.raises(ValueError, match="z holds 1 non-finite"):
        fit("IND", 3, bad_z, theta, controls, 20261115, init_controls=start)
