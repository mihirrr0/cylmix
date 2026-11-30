"""Stable start of a mixture fit.

1. k-means++ seeding and a few Lloyd steps with the cylindrical distance of thesis
   eq. 3.13 (thesis Algorithm 5), on a random subsample. A hierarchical family is seeded
   block by block: parents on the linear block, children on the direction inside each
   parent.
2. Search: EM runs from several seedings on the subsample. Keep the best few.
3. Run these to convergence on all data. Keep the one with the highest log-likelihood.

The search runs are called short runs in the code. With the controls of the main
experiment each of them runs until the stop rule holds on the subsample, and
``short_run_iterations`` is only its iteration limit. A run of 20 iterations, the first
rule of this project, does not rank the seeds on the real passes.

The seeding and Lloyd steps work on a Euclidean embedding of the data, so they can be
used with the linear block alone, the direction alone, or both.
"""

import operator
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

import numpy as np

from cylmix.config import load_config
from cylmix.distributions import cholesky_whitening
from cylmix.em import (
    CHUNK_ROWS,
    CONVERGED,
    MAX_ITERATIONS,
    NUMERICAL_FAILURE,
    EMControls,
    Family,
    FitReport,
    MStepContext,
    MStepResult,
    NumericalFailure,
    add_stats,
    check_finite_data,
    chunk_bounds,
    global_covariance,
    run_fit,
)
from cylmix.models import get_family
from cylmix.seeds import SUBSAMPLE_STREAM, stream, subsample_rows

SEEDING_STREAM = "init-kmeanspp"


@dataclass(frozen=True)
class InitControls:
    """Controls of the stable start, read from the config file.

    ``resultant_floor`` is the guard epsilon_R of thesis eq. 3.13 against a sample whose
    directions all coincide.
    """

    subsample_size: int
    kmeanspp_lambda: float
    max_lloyd_steps: int
    n_short_runs: int
    short_run_iterations: int
    n_full_runs: int
    resultant_floor: float

    @classmethod
    def from_mapping(cls, initialization: Mapping[str, Any]) -> "InitControls":
        """Build the controls from the ``initialization`` block of the numerics config."""
        return cls(**dict(initialization))

    @classmethod
    def from_yaml(cls, path: str | Path) -> "InitControls":
        """Read the ``initialization`` block of a numerics config file."""
        return cls.from_mapping(load_config(path)["initialization"])


@dataclass(frozen=True)
class KMeansResult:
    """Hard partition of a k-means run.

    ``distance`` is the squared embedding distance of each observation to its centroid.
    ``status`` is ``converged`` or ``max-iterations``.
    """

    labels: np.ndarray
    centroids: np.ndarray
    distance: np.ndarray
    steps: int
    status: str
    n_reseeded: int


@dataclass(frozen=True)
class FitResult:
    """Result of ``fit``: the kept model, its report, and the reports of all runs.

    ``full_reports`` holds the runs to convergence on all data, in the rank order of their
    short runs. ``report`` is the one of them with the highest log-likelihood.
    ``short_reports`` holds the short runs on the subsample, in seed order.

    If all full runs failed, ``report`` is the failed run with the best admissible
    iterate and ``model`` is that iterate. Its status is ``numerical-failure`` and it is
    flagged, so read ``report.status`` or ``report.flagged`` before the model is used.
    """

    model: Any
    report: FitReport
    full_reports: tuple[FitReport, ...]
    short_reports: tuple[FitReport, ...]


# ----- embeddings ----------------------------------------------------------------------


def embed_linear(z: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """Embedding e of the linear block: |e_n - e_m|^2 = (z_n - z_m)^T cov^-1 (z_n - z_m) / (2 d).

    This is the first term of thesis eq. 3.13. ``cov`` is the floored full-sample
    covariance. For two random observations the expected squared distance is 1.
    """
    z = np.asarray(z, dtype=float)
    _, inverse = cholesky_whitening(cov)
    return (z - z.mean(axis=0)) @ inverse.T / np.sqrt(2.0 * z.shape[1])


def embed_direction(theta: np.ndarray, lam: float, resultant_floor: float) -> np.ndarray:
    """Embedding e of the direction with |e_n - e_m|^2 = lam (1 - cos(theta_n - theta_m)) / c.

    c = max(1 - R^2, resultant_floor) with R the mean resultant length of the sample. This
    is the second term of thesis eq. 3.13, because 1 - u^T v = |u - v|^2 / 2 for unit
    vectors. All rows have the same length sqrt(lam / (2 c)).
    """
    theta = np.asarray(theta, dtype=float)
    u = np.stack([np.cos(theta), np.sin(theta)], axis=1)
    resultant = float(np.hypot(*u.mean(axis=0)))
    scale = max(1.0 - resultant**2, resultant_floor)
    return u * np.sqrt(lam / (2.0 * scale))


def embed_cylindrical(
    z: np.ndarray, theta: np.ndarray, lam: float, covariance_floor: float, resultant_floor: float
) -> np.ndarray:
    """Embedding whose squared Euclidean distance is the cylindrical distance, thesis eq. 3.13.

    D[x : y] = (z_x - z_y)^T S_global^-1 (z_x - z_y) / (2 d)
               + lam (1 - u_x^T u_y) / max(1 - R^2, resultant_floor).
    The last two columns hold the direction.
    """
    cov = global_covariance(np.asarray(z, dtype=float), covariance_floor)
    return np.hstack([embed_linear(z, cov), embed_direction(theta, lam, resultant_floor)])


# ----- k-means -------------------------------------------------------------------------


def _squared_distances(e: np.ndarray, centroids: np.ndarray) -> np.ndarray:
    """|e_n - c_j|^2 for all pairs, shape (N, K)."""
    d2 = (
        (e * e).sum(axis=1)[:, None] - 2.0 * (e @ centroids.T) + (centroids * centroids).sum(axis=1)
    )
    return np.maximum(d2, 0.0, out=d2)


def kmeanspp_seeds(e: np.ndarray, k: int, rng: np.random.Generator) -> np.ndarray:
    """Row indices of k distinct k-means++ seeds for the embedded data ``e`` (N, p).

    The first seed is uniform. Each next seed is drawn with probability proportional to
    the squared distance to the nearest seed chosen so far.
    """
    n = e.shape[0]
    if k > n:
        raise ValueError(f"cannot draw {k} distinct seeds from {n} observations")
    seeds = np.empty(k, dtype=np.int64)
    seeds[0] = rng.integers(n)
    nearest = _squared_distances(e, e[seeds[:1]])[:, 0]
    nearest[seeds[0]] = 0.0
    for j in range(1, k):
        cumulative = np.cumsum(nearest)
        total = cumulative[-1]
        if total > 0.0:
            # side="right" lands on a row with positive distance, so never on a seed.
            pick = int(np.searchsorted(cumulative, rng.random() * total, side="right"))
            pick = min(pick, n - 1)
        else:
            # All remaining observations coincide with a seed: draw among the unused rows.
            unused = np.setdiff1d(np.arange(n), seeds[:j])
            pick = int(unused[rng.integers(unused.shape[0])])
        seeds[j] = pick
        np.minimum(nearest, _squared_distances(e, e[pick : pick + 1])[:, 0], out=nearest)
        nearest[seeds[: j + 1]] = 0.0
    return seeds


def _assign(e: np.ndarray, centroids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Nearest centroid of each row (ties go to the smallest index) and its squared distance."""
    d2 = _squared_distances(e, centroids)
    labels = d2.argmin(axis=1)
    return labels, d2[np.arange(e.shape[0]), labels]


def lloyd(e: np.ndarray, seeds: np.ndarray, max_steps: int, n_direction: int = 0) -> KMeansResult:
    """Lloyd steps of thesis Algorithm 5 on the embedded data ``e``, started at rows ``seeds``.

    One step assigns each row to its nearest centroid and then moves each centroid to the
    mean of its rows. If the last ``n_direction`` columns hold a scaled unit vector, that
    block of a centroid is the mean direction, scaled back to the common length. A cluster
    that is empty or has a zero resultant is re-seeded at the row that is farthest from
    its nearest valid centroid (ties by row index, distinct rows for distinct clusters).

    The steps stop when no label changes and no centroid is re-seeded, or after
    ``max_steps``. In the second case the rows are assigned once more, so the labels
    always belong to the returned centroids.
    """
    e = np.asarray(e, dtype=float)
    n, p = e.shape
    k = seeds.shape[0]
    radius = float(np.linalg.norm(e[0, p - n_direction :])) if n_direction else 0.0
    centroids = e[seeds].copy()
    labels = np.full(n, -1)
    distance = np.zeros(n)
    n_reseeded = 0
    steps = 0
    status = MAX_ITERATIONS
    for _ in range(max_steps):
        new_labels, distance = _assign(e, centroids)
        changed = not np.array_equal(new_labels, labels)
        labels = new_labels
        steps += 1

        counts = np.bincount(labels, minlength=k)
        sums = np.stack(
            [np.bincount(labels, weights=e[:, c], minlength=k) for c in range(p)], axis=1
        )
        centroids = sums / np.maximum(counts, 1)[:, None]
        failed = counts == 0
        if n_direction:
            length = np.linalg.norm(centroids[:, p - n_direction :], axis=1)
            failed |= ~(length > 0.0)
            centroids[:, p - n_direction :] *= (radius / np.where(failed, 1.0, length))[:, None]
        n_failed = int(failed.sum())
        if n_failed:
            if n_failed == k or n_failed > n:
                raise NumericalFailure("k-means has no valid centroid to re-seed from")
            to_valid = _squared_distances(e, centroids[~failed]).min(axis=1)
            centroids[failed] = e[np.argsort(-to_valid, kind="stable")[:n_failed]]
            n_reseeded += n_failed
        if not changed and not n_failed:
            status = CONVERGED
            break
    if status != CONVERGED:
        labels, distance = _assign(e, centroids)
    return KMeansResult(labels, centroids, distance, steps, status, n_reseeded)


def cylindrical_kmeans(
    z: np.ndarray,
    theta: np.ndarray,
    k: int,
    rng: np.random.Generator,
    controls: InitControls,
    covariance_floor: float,
) -> KMeansResult:
    """k-means++ seeding and Lloyd steps with the cylindrical distance (thesis Algorithm 5)."""
    e = embed_cylindrical(
        z, theta, controls.kmeanspp_lambda, covariance_floor, controls.resultant_floor
    )
    seeds = kmeanspp_seeds(e, k, rng)
    return lloyd(e, seeds, controls.max_lloyd_steps, n_direction=2)


def hierarchical_kmeans(
    z: np.ndarray,
    theta: np.ndarray,
    k: int,
    n_children: int,
    rng: np.random.Generator,
    controls: InitControls,
    covariance_floor: float,
) -> tuple[KMeansResult, np.ndarray]:
    """Two-level partition for a hierarchical mixture.

    Parents: k-means++ seeding and Lloyd steps on the linear block, with the first term of
    the distance of thesis eq. 3.13. Children: inside each parent, in index order,
    k-means++ seeding and Lloyd steps on the direction, with the second term.

    Returns the parent partition and the child label of each row inside its parent
    (0 .. n_children - 1). A parent with fewer rows than children is not split: all its
    rows get the child label 0.
    """
    z = np.asarray(z, dtype=float)
    theta = np.asarray(theta, dtype=float)
    e = embed_linear(z, global_covariance(z, covariance_floor))
    parents = lloyd(e, kmeanspp_seeds(e, k, rng), controls.max_lloyd_steps)
    children = np.zeros(theta.shape[0], dtype=np.int64)
    if n_children == 1:
        return parents, children
    for j in range(k):
        rows = np.flatnonzero(parents.labels == j)
        if rows.shape[0] < n_children:
            continue
        e_direction = embed_direction(
            theta[rows], controls.kmeanspp_lambda, controls.resultant_floor
        )
        seeds = kmeanspp_seeds(e_direction, n_children, rng)
        local = lloyd(e_direction, seeds, controls.max_lloyd_steps, n_direction=2)
        children[rows] = local.labels
    return parents, children


# ----- from a partition to a model -------------------------------------------------------


def start_from_partition(
    family: Family,
    labels: np.ndarray,
    n_clusters: int,
    z: np.ndarray,
    theta: np.ndarray,
    controls: EMControls,
    worst_first: np.ndarray | None = None,
) -> MStepResult:
    """First model from a hard partition: one M-step with r_nj = 1[label_n = j].

    A cluster below the minimum size is re-seeded by the M-step of the family, at the
    rows listed in ``worst_first`` (row indices, worst represented first; for a k-means
    partition, the rows farthest from their centroid). With hard labels the mass of a
    cluster is its number of rows.
    """
    x = family.prepare(z, theta)
    n = x.shape[0]
    parts = []
    for a, b in chunk_bounds(n):
        resp = np.zeros((b - a, n_clusters))
        resp[np.arange(b - a), labels[a:b]] = 1.0
        parts.append(family.statistics(x[a:b], resp))

    def worst_points(m: int) -> tuple[np.ndarray, np.ndarray]:
        if worst_first is None or m > worst_first.shape[0]:
            raise NumericalFailure("a cluster is below the minimum size and cannot be re-seeded")
        rows = worst_first[:m]
        return z[rows], theta[rows]

    context = MStepContext(
        controls=controls,
        n_points=n,
        global_cov=global_covariance(z, controls.covariance_eigenvalue_floor),
        worst_points=worst_points,
    )
    return family.m_step(add_stats(parts), context, None)


def first_model(
    family: Family,
    K: int,
    z: np.ndarray,
    theta: np.ndarray,
    rng: np.random.Generator,
    controls: EMControls,
    init_controls: InitControls,
) -> MStepResult:
    """Seeding, Lloyd steps and the first model of a K-component mixture of ``family``.

    A family with the attribute ``n_children`` is hierarchical: its hard partition has
    K n_children leaves from ``hierarchical_kmeans`` (leaf j n_children + k is child k of
    parent j). Every other family gets the K clusters of ``cylindrical_kmeans``.

    A cluster below the minimum size is re-seeded at the rows farthest from their own
    centroid, the farthest row first. This is a rule of this project. The seed rule of
    the thesis takes the observations with the lowest mixture log-density, and before the
    first model there is no mixture to give one. For a hierarchical family the distance
    is the one to the parent centroid, on the linear block alone. These re-seeds are
    counted: the caller passes them to the first EM run as its initial re-initializations.
    """
    n_children = getattr(family, "n_children", None)
    floor = controls.covariance_eigenvalue_floor
    if n_children is None:
        partition = cylindrical_kmeans(z, theta, K, rng, init_controls, floor)
        labels, n_clusters = partition.labels, K
    else:
        partition, children = hierarchical_kmeans(
            z, theta, K, n_children, rng, init_controls, floor
        )
        labels, n_clusters = partition.labels * n_children + children, K * n_children
    return start_from_partition(
        family,
        labels,
        n_clusters,
        z,
        theta,
        controls,
        worst_first=np.argsort(-partition.distance, kind="stable"),
    )


# ----- multi-start fit -------------------------------------------------------------------


def _failed_report(family: Family, n: int, seed: Mapping[str, Any], error: str) -> FitReport:
    """Report of a run whose start could not be built, with the reason in ``error``."""
    return FitReport(
        family=family.name,
        status=NUMERICAL_FAILURE,
        iterations=0,
        n_reinitializations=0,
        safeguards=(),
        safeguards_final=(),
        log_likelihood=float("nan"),
        best_iteration=0,
        n_points=n,
        trace=(),
        seed=dict(seed),
        error=error,
    )


def _score(report: FitReport) -> float:
    """Ranking value of a run: its log-likelihood, or -inf for a failed run."""
    if report.status == NUMERICAL_FAILURE or not np.isfinite(report.log_likelihood):
        return -np.inf
    return report.log_likelihood


def fit(
    family: str | Family,
    K: int,
    z: np.ndarray,
    theta: np.ndarray,
    controls: EMControls,
    master_seed: int,
    *,
    init_controls: InitControls,
    n_jobs: int = 1,
    chunk_rows: int = CHUNK_ROWS,
    stream_keys: tuple[int, ...] = (),
) -> FitResult:
    """Fit a K-component mixture of ``family`` with the stable start.

    1. Draw a random subsample of ``subsample_size`` rows (stream ``init-subsample``).
    2. For each of ``n_short_runs`` seeds (stream ``init-kmeanspp`` with keys K and the run
       number): k-means++ and Lloyd steps on the subsample (``first_model``), a first model
       from the partition, then ``short_run_iterations`` EM iterations on the subsample.
    3. Take the ``n_full_runs`` short runs with the highest subsample log-likelihood and
       run each to convergence on all rows.
    4. Return the full run with the highest log-likelihood, and the reports of all runs.

    The subsample depends only on the master seed and N. The seeding depends only on the
    master seed, K and the run number. So IND and CYL with the same K start from the same
    partitions, and HIERF and HIERI with the same K and L start from the same model. EM
    itself uses no random numbers.

    ``stream_keys`` are extra integers that are appended to the keys of both streams. By
    the rule above, two data sets of the same size get the same subsample rows and the
    same seeding draws. Where they must be independent (simulation replicates, a
    shuffled copy of the data), give each data set its own keys. The keys are recorded in
    the seed of every report. Without keys the streams are the ones described above.

    The isolated fit HIERI has two stages, and each run above is both of them: a short run
    is at most ``short_run_iterations`` iterations in each stage. Its runs are ranked by
    the joint log-likelihood of the model after stage 2, as for all families.

    Budget rule for re-initializations. Each EM run has its own budget of
    ``max_reinitializations``: each short run, each full run, and each stage of a HIERI
    run. The re-seeds of a start partition count for its short run. A full run starts its
    count at 0. Its report shows the history of its chain in separate fields:
    ``n_prior_reinitializations`` is the count of its short run (start partition
    included) and ``prior_safeguards`` are the safeguards of that short run. A report
    with such a history is flagged.

    Errors. ``z`` and ``theta`` must be finite: a NaN or an infinite value raises
    ``ValueError`` before anything is fitted. If all short runs failed,
    ``NumericalFailure`` is raised. If all full runs failed, the result is the failed
    run whose best admissible iterate has the highest finite log-likelihood (ties: the
    lower run number), with this iterate as the model. Its status is
    ``numerical-failure`` and it is flagged. If no full run has an admissible iterate,
    ``NumericalFailure`` is raised.
    """
    plug_in = get_family(family) if isinstance(family, str) else family
    keys = tuple(operator.index(key) for key in stream_keys)
    z = np.asarray(z, dtype=float)
    theta = np.asarray(theta, dtype=float)
    check_finite_data(z, theta)
    n = theta.shape[0]

    rows = subsample_rows(
        n, init_controls.subsample_size, stream(master_seed, SUBSAMPLE_STREAM, *keys)
    )
    z_sub, theta_sub = z[rows], theta[rows]
    short_controls = replace(controls, max_iterations=init_controls.short_run_iterations)

    short: list[tuple[Any, FitReport]] = []
    for run in range(init_controls.n_short_runs):
        seed: dict[str, Any] = {
            "master_seed": int(master_seed),
            "stream": SEEDING_STREAM,
            "keys": [int(K), run, *keys],
            "subsample_stream": SUBSAMPLE_STREAM,
            "stage": "short",
        }
        if keys:
            seed["stream_keys"] = list(keys)
        rng = np.random.default_rng(stream(master_seed, SEEDING_STREAM, K, run, *keys))
        try:
            start = first_model(plug_in, K, z_sub, theta_sub, rng, controls, init_controls)
        except (NumericalFailure, np.linalg.LinAlgError) as failure:
            error = f"no first model: {failure}"
            short.append((None, _failed_report(plug_in, rows.shape[0], seed, error)))
            continue
        short.append(
            run_fit(
                plug_in,
                start.model,
                z_sub,
                theta_sub,
                short_controls,
                seed=seed,
                n_jobs=n_jobs,
                chunk_rows=chunk_rows,
                initial_safeguards=start.safeguards,
                initial_reinitializations=start.n_reinitialized,
            )
        )

    short_reports = tuple(report for _, report in short)
    scores = np.array([_score(report) for report in short_reports])
    # Stable sort: equal scores keep the seed order.
    ranked = [int(i) for i in np.argsort(-scores, kind="stable") if np.isfinite(scores[i])]
    ranked = ranked[: init_controls.n_full_runs]
    if not ranked:
        raise NumericalFailure(f"all {len(short)} short runs of {plug_in.name}-{K} failed")

    full: list[tuple[Any, FitReport]] = []
    for run in ranked:
        before = short_reports[run]
        seed = {**before.seed, "stage": "full"}
        full.append(
            run_fit(
                plug_in,
                short[run][0],
                z,
                theta,
                controls,
                seed=seed,
                n_jobs=n_jobs,
                chunk_rows=chunk_rows,
                initial_safeguards=before.safeguards_final,
                # History of the chain: reported and flagged, outside the budget of this run.
                prior_safeguards={*before.safeguards, *before.prior_safeguards},
                prior_reinitializations=(
                    before.n_reinitializations + before.n_prior_reinitializations
                ),
            )
        )
    full_reports = tuple(report for _, report in full)
    full_scores = [_score(report) for report in full_reports]
    kept = int(np.argmax(full_scores))
    if not np.isfinite(full_scores[kept]):
        # All full runs failed. A failed run still returns its best admissible iterate:
        # keep the best of these, and the lower run number among equal values.
        usable = [i for i, report in enumerate(full_reports) if np.isfinite(report.log_likelihood)]
        if not usable:
            raise NumericalFailure(
                f"all {len(full)} full runs of {plug_in.name}-{K} failed without an "
                "admissible iterate"
            )
        kept = min(usable, key=lambda i: (-full_reports[i].log_likelihood, ranked[i]))
    return FitResult(
        model=full[kept][0],
        report=full_reports[kept],
        full_reports=full_reports,
        short_reports=short_reports,
    )
