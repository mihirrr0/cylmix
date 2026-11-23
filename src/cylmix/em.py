"""One EM loop for all mixture families, with stabilized updates after thesis Algorithm 4.

A family plugs in through the small ``Family`` protocol: an E-step that turns a block of
rows into additive sufficient statistics, and an M-step that turns the summed statistics
into a new model. The loop owns everything else: row chunks, the stop rule, the best
iterate, the re-initialization budget and the fit report.

The building blocks of the M-steps that several families need (weight projection,
eigenvalue floor, von Mises update) are here too.

Where the numerical controls come from. Thesis Table 4.1 gives the iteration limit, the
weight floor, the covariance eigenvalue floor, the ridge, the range of kappa and the
re-initialization budget. Two controls are choices of this project: the stop tolerance
1e-6 (the thesis uses 1e-4) and the minimum component size of 200 observations (not in
that table).

Where the safeguards differ from the thesis. The differences are stated in the docstring
of the code that implements each rule:

- a component fails by its mass N_j = sum_n r_nj, not by the effective sample size of
  thesis eq. 3.10 (the M-steps of the families);
- a re-seeded component gets the mass of an average component (``component_mass``);
- the children of a hierarchical mixture have no minimum size, and their re-seed rules
  (the M-step of the hierarchical family);
- a small cluster of the first model is re-seeded at the rows farthest from their own
  centroid (``cylmix.init.first_model``);
- the isolated hierarchical fit stops all parents with one pooled rule (stage 2 of the
  hierarchical family);
- the ridge of the cylindrical regression is always on and is not reported as a safeguard
  (the M-step of the cylindrical family), and the same holds for the covariance
  regularization of the scikit-learn fit (``cylmix.models.gmm4.fit_gmm4``).
"""

from collections.abc import Callable, Iterable, Mapping
from concurrent.futures import ThreadPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Protocol

import numpy as np

from cylmix.config import load_config
from cylmix.distributions import inverse_mean_resultant_length, mean_resultant_length

Stats = dict[str, np.ndarray]

# Rows per E-step block. The blocks are fixed by this number alone, and their statistics
# are added in row order, so a fit does not depend on the number of threads. A block of
# this size keeps all temporaries of one E-step in the CPU cache.
CHUNK_ROWS = 4096

CONVERGED = "converged"
MAX_ITERATIONS = "max-iterations"
NUMERICAL_FAILURE = "numerical-failure"

WEIGHT_FLOOR = "weight-floor"
COVARIANCE_FLOOR = "covariance-floor"
KAPPA_CLIP = "kappa-clip"
REINITIALIZATION = "reinitialization"
# Safeguards of the direction components inside one parent of a hierarchical mixture.
CHILD_WEIGHT_FLOOR = "child-weight-floor"
CHILD_REINITIALIZATION = "child-reinitialization"


class NumericalFailure(RuntimeError):
    """An M-step could not form an admissible model (ends the fit as numerical-failure)."""


@dataclass(frozen=True)
class EMControls:
    """Numerical controls of the EM loop, read from the config file.

    From thesis Table 4.1: ``max_iterations``, ``weight_floor``,
    ``covariance_eigenvalue_floor``, ``ridge``, ``kappa_min``, ``kappa_max`` and
    ``max_reinitializations``. Choices of this project: ``stop_tolerance`` (1e-6, the
    thesis uses 1e-4) and ``min_effective_size`` (200 observations, not in that table).

    ``min_effective_size`` is compared with the mass N_j = sum_n r_nj of a component, not
    with the effective sample size (sum_n r_nj)^2 / sum_n r_nj^2 of thesis eq. 3.10.
    ``max_reinitializations`` is the budget of one run of the EM loop, see ``run_em``.
    """

    max_iterations: int
    stop_tolerance: float
    weight_floor: float
    covariance_eigenvalue_floor: float
    ridge: float
    kappa_min: float
    kappa_max: float
    min_effective_size: float
    max_reinitializations: int

    @classmethod
    def from_mapping(cls, em: Mapping[str, Any]) -> "EMControls":
        """Build the controls from the ``em`` block of the numerics config."""
        return cls(**dict(em))

    @classmethod
    def from_yaml(cls, path: str | Path) -> "EMControls":
        """Read the ``em`` block of a numerics config file."""
        return cls.from_mapping(load_config(path)["em"])


@dataclass(frozen=True)
class FitReport:
    """What happened in one EM run. A failed or flagged run is reported, never dropped.

    ``log_likelihood`` is the mean log-likelihood per point of the returned model and
    ``trace`` holds this value for every iterate (``trace[i]`` after ``i`` updates).
    ``iterations`` is the number of updates and ``best_iteration`` the index in ``trace``
    of the returned model.

    Safeguards. ``safeguards`` lists every safeguard that was active in some update of
    the run, including the update that built its starting model if the caller passed it.
    ``safeguards_final`` lists those active in the update that produced the returned
    model. ``n_reinitializations`` counts the re-seeded components of the run. One run has
    one budget: it ends as a numerical failure when this count is above
    ``max_reinitializations``.

    History. A run can start from the result of earlier runs: a full run of the stable
    start continues a short run, and stage 2 of the isolated hierarchical fit continues
    stage 1. ``prior_safeguards`` and ``n_prior_reinitializations`` hold the safeguards and
    the re-seeded components of all earlier runs of this chain. They do not count for the
    budget of this run.

    ``flagged`` is True unless the run converged with no safeguard and no
    re-initialization, in the run itself and in the earlier runs of its chain.
    ``error`` is the reason of a numerical failure, or None.

    A fit made of several EM runs (the isolated hierarchical fit) keeps the report of each
    run in ``stages``. Each stage has its own objective and trace. The outer report then
    holds the totals over the stages, and ``log_likelihood`` is the joint log-likelihood
    of the returned model, with ``trace`` equal to this one value. For such a fit
    ``iterations`` is the number of updates of all stages together, and ``best_iteration``
    is the number of updates on the way to the returned model: the best iteration of
    stage 1 plus the best iteration of stage 2. It is then not an index in ``trace``.
    """

    family: str
    status: str
    iterations: int
    n_reinitializations: int
    safeguards: tuple[str, ...]
    safeguards_final: tuple[str, ...]
    log_likelihood: float
    best_iteration: int
    n_points: int
    trace: tuple[float, ...]
    seed: Mapping[str, Any] | None = None
    stages: tuple["FitReport", ...] = ()
    n_prior_reinitializations: int = 0
    prior_safeguards: tuple[str, ...] = ()
    error: str | None = None

    @property
    def flagged(self) -> bool:
        """True if the fit needs a look before its numbers are used.

        That is: the status is not ``converged``, or a floor, a clip or a
        re-initialization was active in any update of the run, or in an earlier run of
        its chain. ``safeguards_final`` tells if one was still active in the last update.
        """
        return (
            self.status != CONVERGED
            or bool(self.safeguards)
            or bool(self.prior_safeguards)
            or self.n_reinitializations > 0
            or self.n_prior_reinitializations > 0
        )

    def to_dict(self) -> dict[str, Any]:
        """Plain dictionary for a JSON result file."""
        out = asdict(self)
        out["safeguards"] = list(self.safeguards)
        out["safeguards_final"] = list(self.safeguards_final)
        out["prior_safeguards"] = list(self.prior_safeguards)
        out["trace"] = list(self.trace)
        out["seed"] = None if self.seed is None else dict(self.seed)
        out["stages"] = [stage.to_dict() for stage in self.stages]
        out["flagged"] = self.flagged
        return out


@dataclass(frozen=True)
class MStepContext:
    """What an M-step may use besides the statistics.

    ``worst_points(m)`` returns ``(z, theta)`` of the ``m`` observations that the current
    model represents worst, worst first. Failed components are re-seeded there.
    """

    controls: EMControls
    n_points: int
    global_cov: np.ndarray
    worst_points: Callable[[int], tuple[np.ndarray, np.ndarray]]


@dataclass(frozen=True)
class MStepResult:
    """New model of one M-step, the safeguards that were active, and the re-seed count."""

    model: Any
    safeguards: frozenset[str]
    n_reinitialized: int = 0


class Family(Protocol):
    """What the EM loop needs from a mixture family.

    A family that is not fitted by one EM run (the isolated hierarchical fit has two) also
    has a method ``run`` with the arguments of ``run_em`` after the family. ``run_fit``
    calls it in place of ``run_em``.
    """

    name: str

    def prepare(self, z: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """Row-wise features (N, p) that the E-step reads. Computed once per fit."""
        ...

    def e_step(self, model: Any, x: np.ndarray) -> tuple[np.ndarray, Stats]:
        """Per-row objective (n,) and additive sufficient statistics of one block of rows.

        The objective is the log-likelihood log p(z_n, theta_n) for an ordinary mixture.
        """
        ...

    def statistics(self, x: np.ndarray, resp: np.ndarray) -> Stats:
        """Sufficient statistics of one block of rows for given responsibilities (n, K)."""
        ...

    def m_step(self, stats: Stats, context: MStepContext, previous: Any | None) -> MStepResult:
        """New model from summed statistics. ``previous`` is None at a hard-partition start.

        Raises ``NumericalFailure`` if no admissible model can be formed, for example if a
        parameter is not finite.
        """
        ...


def chunk_bounds(n: int, chunk_rows: int = CHUNK_ROWS) -> list[tuple[int, int]]:
    """Fixed row blocks [a, b) that cover 0..n."""
    return [(a, min(a + chunk_rows, n)) for a in range(0, n, chunk_rows)]


def add_stats(parts: Iterable[Stats]) -> Stats:
    """Sum statistics key by key, in the order given (fixed order, fixed rounding)."""
    total: Stats = {}
    for part in parts:
        for key, value in part.items():
            if key in total:
                total[key] += value
            else:
                total[key] = np.array(value, dtype=float)
    return total


def global_covariance(z: np.ndarray, floor: float) -> np.ndarray:
    """Floored full-sample covariance S_global = Floor((1/N) sum (z - zbar)(z - zbar)^T).

    It scales the seeding distance (thesis eq. 3.13) and is the covariance of a re-seeded
    component.
    """
    centered = z - z.mean(axis=0)
    cov = centered.T @ centered / z.shape[0]
    floored, _ = floor_eigenvalues(cov, floor)
    return floored


def floor_eigenvalues(cov: np.ndarray, floor: float) -> tuple[np.ndarray, np.ndarray]:
    """Eigenvalue floor: Q diag(max(lambda_i, floor)) Q^T of the symmetrized input.

    ``cov`` has shape (..., d, d). Returns the result and a boolean array (...) that is
    True where an eigenvalue was raised. A matrix above the floor is only symmetrized.
    """
    sym = 0.5 * (cov + np.swapaxes(cov, -1, -2))
    values, vectors = np.linalg.eigh(sym)
    active = (values < floor).any(axis=-1)
    if active.any():
        raised = np.maximum(values, floor)
        rebuilt = (vectors * raised[..., None, :]) @ np.swapaxes(vectors, -1, -2)
        rebuilt = 0.5 * (rebuilt + np.swapaxes(rebuilt, -1, -2))
        sym = np.where(active[..., None, None], rebuilt, sym)
    return sym, active


def project_weights(mass: np.ndarray, floor: float) -> tuple[np.ndarray, bool]:
    """Euclidean projection of the mass vector onto {pi_j >= floor, sum pi_j = 1}.

    With v = mass - floor this is ``floor + P(v)``, P the projection onto the simplex of
    total 1 - K floor (sort-based rule). Returns the weights and True if the floor was
    active, i.e. some mass was below it. Needs floor < 1 / K.
    """
    mass = np.asarray(mass, dtype=float)
    k = mass.shape[0]
    total = 1.0 - k * floor
    if total <= 0.0:
        raise NumericalFailure(f"weight floor {floor} is not below 1 / K for K = {k}")
    if not np.all(np.isfinite(mass)):
        raise NumericalFailure("non-finite component mass")
    active = bool((mass < floor).any())
    if not active:
        # Nothing to project besides the rounding of the sum.
        return mass / mass.sum(), False
    v = mass - floor
    ordered = np.sort(v)[::-1]
    shifted = np.cumsum(ordered) - total
    ranks = np.arange(1, k + 1)
    rho = np.flatnonzero(ordered - shifted / ranks > 0.0)[-1]
    shift = shifted[rho] / (rho + 1.0)
    return np.maximum(v - shift, 0.0) + floor, True


def component_mass(n_j: np.ndarray, reseeded: np.ndarray, total: float) -> np.ndarray:
    """Mass vector of K components before the simplex projection, summing to 1.

    A component that keeps its fit has the mass N_j / total. A re-seeded component gets
    1 / K, the mass of an average component. Then all masses, of the fitted and of the
    re-seeded components, are divided by their sum. Example with K = 3 and one re-seeded
    component: (0.8333, 0.1500, 1/3) becomes (0.6329, 0.1139, 0.2532).

    The mass of a re-seeded component is a choice of this project. The rule of the thesis
    keeps its old mass N_j / N. A component that failed for lack of mass then stays below
    the minimum size and fails again in every iteration, until the budget is used up.
    """
    n_j = np.asarray(n_j, dtype=float)
    with np.errstate(invalid="ignore", divide="ignore"):
        mass = np.where(np.isfinite(n_j) & (n_j > 0.0), n_j, 0.0) / total
    if reseeded.any():
        mass = np.where(reseeded, 1.0 / n_j.shape[0], mass)
        mass = mass / mass.sum()
    return mass


def von_mises_update(
    resultant: np.ndarray,
    n: np.ndarray,
    previous_mu: np.ndarray | None,
    kappa_min: float,
    kappa_max: float,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Bounded von Mises M-step from the weighted resultant sum_n r_n u_n and N = sum_n r_n.

    mu = direction of the resultant. kappa solves I1(kappa) / I0(kappa) = R with
    R = |resultant| / N (exact inverse, Newton steps). R below A(kappa_min) gives
    kappa_min and R above A(kappa_max) gives kappa_max. A zero resultant keeps the
    previous mu (0 without one) and takes kappa_min.

    ``resultant`` has shape (..., 2) and ``n`` shape (...). Returns mu, kappa and a boolean
    array that is True where a bound was active.
    """
    resultant = np.asarray(resultant, dtype=float)
    n = np.asarray(n, dtype=float)
    norm = np.hypot(resultant[..., 0], resultant[..., 1])
    with np.errstate(divide="ignore", invalid="ignore"):
        r = np.minimum(norm / n, 1.0)
    low = float(mean_resultant_length(kappa_min))
    high = float(mean_resultant_length(kappa_max))
    inside = (r >= low) & (r <= high)
    kappa = np.where(r > high, kappa_max, kappa_min).astype(float)
    if inside.any():
        root = inverse_mean_resultant_length(r[inside])
        kappa[inside] = np.clip(root, kappa_min, kappa_max)
    mu = np.arctan2(resultant[..., 1], resultant[..., 0])
    zero = ~(norm > 0.0)
    if zero.any():
        fallback = np.zeros(mu.shape) if previous_mu is None else np.asarray(previous_mu)
        mu = np.where(zero, fallback, mu)
    return mu, kappa, ~inside


def check_finite_data(z: np.ndarray, theta: np.ndarray) -> None:
    """Raise ``ValueError`` if ``z`` or ``theta`` holds a NaN or an infinite value.

    One such row makes every log-likelihood NaN, so a fit must not start with it.
    """
    for name, value in (("z", z), ("theta", theta)):
        value = np.asarray(value, dtype=float)
        n_bad = int(value.size - np.count_nonzero(np.isfinite(value)))
        if n_bad:
            raise ValueError(
                f"{name} holds {n_bad} non-finite values (NaN or inf): remove these "
                "observations before the fit"
            )


def _worst_points(
    objective: np.ndarray, z: np.ndarray, theta: np.ndarray, m: int
) -> tuple[np.ndarray, np.ndarray]:
    """The m observations with the lowest log-density, ties broken by the row index."""
    if m > objective.shape[0]:
        raise NumericalFailure("not enough observations to re-seed the failed components")
    order = np.argsort(objective, kind="stable")[:m]
    return z[order], theta[order]


def run_em(
    family: Family,
    model: Any,
    z: np.ndarray,
    theta: np.ndarray,
    controls: EMControls,
    *,
    seed: Mapping[str, Any] | None = None,
    n_jobs: int = 1,
    chunk_rows: int = CHUNK_ROWS,
    initial_safeguards: Iterable[str] = (),
    initial_reinitializations: int = 0,
    prior_safeguards: Iterable[str] = (),
    prior_reinitializations: int = 0,
) -> tuple[Any, FitReport]:
    """Run EM from ``model`` and return the best iterate with its report.

    One iteration is an E-step over all row blocks (it also gives the mean log-likelihood
    l(t) of the current iterate) and one M-step. Stop rule, on an update without
    re-initialization: ``|l(t+1) - l(t)| <= stop_tolerance * (1 + |l(t)|)``. The iterate
    with the largest l is returned. Status is ``converged``, ``max-iterations`` (the limit
    of M-steps was reached) or ``numerical-failure`` (non-finite E-step, no admissible
    M-step, or more re-initializations than the budget). A failed run returns its best
    admissible iterate, and ``report.error`` holds the reason. An M-step fails with
    ``NumericalFailure`` or ``LinAlgError``. The families raise the first one too when a
    parameter of the new model is not finite.

    ``z`` and ``theta`` must be finite: a NaN or an infinite value raises ``ValueError``
    before the first E-step.

    ``n_jobs`` threads share the E-step blocks. The result is the same for any ``n_jobs``.

    Budget rule. One run has one budget: the run fails when it has re-seeded more than
    ``max_reinitializations`` components. ``initial_safeguards`` and
    ``initial_reinitializations`` describe the update that built ``model`` (a start from
    a hard partition): its safeguards and its re-seeded components. They belong to this
    run, so they count for the report and for the budget. ``prior_safeguards`` and
    ``prior_reinitializations`` describe earlier runs that led to ``model``. They are
    copied to the report, where they set ``flagged``, and do not count for the budget.
    """
    check_finite_data(z, theta)
    x = family.prepare(z, theta)
    n = x.shape[0]
    bounds = chunk_bounds(n, chunk_rows)
    global_cov = global_covariance(z, controls.covariance_eigenvalue_floor)

    def block(model_now: Any, rows: tuple[int, int]) -> tuple[np.ndarray, Stats]:
        return family.e_step(model_now, x[rows[0] : rows[1]])

    # safeguards_by_iterate[i] holds the safeguards of the update that made iterate i.
    safeguards_by_iterate: list[frozenset[str]] = [frozenset(initial_safeguards)]
    trace: list[float] = []
    best_model, best_value, best_iteration = model, -np.inf, 0
    n_reinitializations = initial_reinitializations
    reinitialized_last = False
    status = MAX_ITERATIONS
    error: str | None = None

    pool = ThreadPoolExecutor(max_workers=n_jobs) if n_jobs > 1 else None
    try:
        for iteration in range(controls.max_iterations + 1):
            if pool is None:
                parts = [block(model, rows) for rows in bounds]
            else:
                parts = list(pool.map(lambda rows, m=model: block(m, rows), bounds))
            objective = np.concatenate([part[0] for part in parts])
            value = float(objective.sum() / n)
            if not np.isfinite(value):
                status = NUMERICAL_FAILURE
                error = f"the mean log-likelihood of iterate {iteration} is not finite"
                break
            trace.append(value)
            if value > best_value:
                best_model, best_value, best_iteration = model, value, iteration
            if (
                iteration > 0
                and not reinitialized_last
                and abs(value - trace[-2]) <= controls.stop_tolerance * (1.0 + abs(trace[-2]))
            ):
                status = CONVERGED
                break
            if iteration == controls.max_iterations:
                break

            stats = add_stats(part[1] for part in parts)
            context = MStepContext(
                controls=controls,
                n_points=n,
                global_cov=global_cov,
                worst_points=lambda m, obj=objective: _worst_points(obj, z, theta, m),
            )
            try:
                result = family.m_step(stats, context, model)
            except (NumericalFailure, np.linalg.LinAlgError) as failure:
                status = NUMERICAL_FAILURE
                error = f"no admissible M-step after iterate {iteration}: {failure}"
                break
            n_reinitializations += result.n_reinitialized
            safeguards_by_iterate.append(result.safeguards)
            if n_reinitializations > controls.max_reinitializations:
                status = NUMERICAL_FAILURE
                error = (
                    f"{n_reinitializations} re-initializations, the budget of one run is "
                    f"{controls.max_reinitializations}"
                )
                break
            model = result.model
            reinitialized_last = result.n_reinitialized > 0
    finally:
        if pool is not None:
            pool.shutdown()

    used = frozenset().union(*safeguards_by_iterate)
    report = FitReport(
        family=family.name,
        status=status,
        iterations=max(len(trace) - 1, 0),
        n_reinitializations=n_reinitializations,
        safeguards=tuple(sorted(used)),
        safeguards_final=tuple(sorted(safeguards_by_iterate[best_iteration])),
        log_likelihood=best_value if trace else float("nan"),
        best_iteration=best_iteration,
        n_points=n,
        trace=tuple(trace),
        seed=None if seed is None else dict(seed),
        n_prior_reinitializations=int(prior_reinitializations),
        prior_safeguards=tuple(sorted(set(prior_safeguards))),
        error=error,
    )
    return best_model, report


def run_fit(
    family: Family,
    model: Any,
    z: np.ndarray,
    theta: np.ndarray,
    controls: EMControls,
    **options: Any,
) -> tuple[Any, FitReport]:
    """Fit from ``model`` with the procedure of the family.

    This is ``run_em``, unless the family has its own ``run`` method. ``options`` are the
    keyword arguments of ``run_em``.
    """
    run = getattr(family, "run", None)
    if run is None:
        return run_em(family, model, z, theta, controls, **options)
    return run(model, z, theta, controls, **options)
