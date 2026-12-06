"""GMM4: a Gaussian mixture on the start and end point of a pass.

The reference model without circular geometry. With r = exp(ell) and the end point
e = s + r u(theta), the model is a full-covariance Gaussian mixture p4 on
y = (s_x, s_y, e_x, e_y), fitted with scikit-learn.

All families are compared in one measure, Lebesgue measure on z = (s, ell) times arc length
on theta. The map (ell, theta) -> e has the Jacobian de = r^2 d ell d theta, so

    p(z, theta) = p4(s, e) r^2,    log p(z, theta) = log p4(s, e) + 2 ell.

The density of the start and the direction is the integral of p(z, theta) over all ell.
With d ell = dr / r it is the integral of p4 along the ray from s,

    p(s, theta) = integral_0^inf p4(s, s + r u(theta)) r dr,

a closed form with the normal cdf in each component (``GMM4.log_prob_s_theta``).
"""

import json
import operator
import warnings
from collections.abc import Mapping
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any, ClassVar, Self

import numpy as np
from scipy.special import erfcx, ndtr
from sklearn.exceptions import ConvergenceWarning
from sklearn.mixture import GaussianMixture

from cylmix.config import load_config
from cylmix.distributions import (
    LOG_2PI,
    cholesky_whitening,
    gaussian_logpdf,
    log_weight_override,
)
from cylmix.em import (
    CONVERGED,
    MAX_ITERATIONS,
    NUMERICAL_FAILURE,
    EMControls,
    FitReport,
    NumericalFailure,
    check_finite_data,
    chunk_bounds,
)
from cylmix.params import DIM_GMM4, DIM_LINEAR, n_params
from cylmix.seeds import SUBSAMPLE_STREAM, stream, subsample_rows

GMM4_STREAM = "gmm4-start"
# Stages of the start rule in the seed of a report, as in ``cylmix.init.fit``.
_SEARCH, _FINAL = "short", "full"
# Start rules of scikit-learn that ``fit_gmm4`` accepts.
_INIT_RULES: tuple[str, ...] = ("kmeans", "k-means++", "random", "random_from_data")
# Number of leading entries of y that form the start position s.
_DIM_S = 2
_SQRT_2PI = float(np.sqrt(2.0 * np.pi))
_SQRT_HALF_PI = float(np.sqrt(0.5 * np.pi))
_SQRT_HALF = float(np.sqrt(0.5))
# ``_log_ray_moment`` for beta < 0: the form with erfcx up to this |beta|, the continued
# fraction above it. At 4 both are exact to about 2e-15, and the fraction of this depth
# only gets better for a larger |beta|.
_FRACTION_FROM = 4.0
_FRACTION_DEPTH = 40


def start_end_points(z: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """y = (s_x, s_y, e_x, e_y) with e = s + exp(ell) u(theta), shape (N, 4)."""
    z = np.asarray(z, dtype=float)
    theta = np.asarray(theta, dtype=float)
    if z.ndim != 2 or z.shape[1] != DIM_LINEAR or theta.shape != (z.shape[0],):
        raise ValueError(f"expected z (N, 3) and theta (N,), got {z.shape} and {theta.shape}")
    r = np.exp(z[:, 2])
    y = np.empty((z.shape[0], DIM_GMM4))
    y[:, :2] = z[:, :2]
    y[:, 2] = z[:, 0] + r * np.cos(theta)
    y[:, 3] = z[:, 1] + r * np.sin(theta)
    return y


def pass_coordinates(y: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Inverse of ``start_end_points``: z = (s, log |e - s|) and theta = direction of e - s."""
    y = np.asarray(y, dtype=float)
    dx, dy = y[:, 2] - y[:, 0], y[:, 3] - y[:, 1]
    z = np.column_stack([y[:, 0], y[:, 1], np.log(np.hypot(dx, dy))])
    return z, np.arctan2(dy, dx)


def _logsumexp(a: np.ndarray, axis: int) -> np.ndarray:
    """log sum exp(a) along ``axis``. A slice of -inf gives -inf."""
    top = a.max(axis=axis, keepdims=True)
    top = np.where(np.isfinite(top), top, 0.0)
    with np.errstate(divide="ignore"):
        return np.log(np.exp(a - top).sum(axis=axis)) + np.squeeze(top, axis=axis)


def _log_ray_moment(beta: np.ndarray) -> np.ndarray:
    """log g(beta) with g(beta) = integral_{-beta}^inf (x + beta) exp(-x^2 / 2) dx.

    g(beta) = exp(-beta^2 / 2) + beta sqrt(2 pi) Phi(beta). The two terms are positive for
    beta >= 0. For beta < 0 they cancel: with t = -beta and the Mills ratio
    R(t) = Phi(-t) / phi(t), g = exp(-t^2 / 2) (1 - t R(t)) and 1 - t R(t) is about
    1 / t^2. So three forms are used:

    - beta >= 0: the sum itself.
    - 0 < t <= 4: R(t) = sqrt(pi / 2) erfcx(t / sqrt 2), and log1p(-t R(t)).
    - t > 4: the continued fraction R(t) = 1 / (t + K_1), K_n = n / (t + K_{n+1}), which
      gives 1 - t R(t) = K_1 / (t + K_1) = 1 / ((t + K_2) (t + K_1)) with no difference of
      near-equal numbers. It holds for every t, also where exp(-t^2 / 2) is 0.
    """
    beta = np.asarray(beta, dtype=float)
    out = np.empty(beta.shape)
    # A NaN is in none of the first two groups, so it runs through the last form and stays NaN.
    positive = beta >= 0.0
    near = ~positive & (beta >= -_FRACTION_FROM)
    far = ~(positive | near)
    with np.errstate(over="ignore", divide="ignore"):
        b = beta[positive]
        out[positive] = np.log(np.exp(-0.5 * b * b) + _SQRT_2PI * b * ndtr(b))
        t = -beta[near]
        out[near] = np.log1p(-t * _SQRT_HALF_PI * erfcx(t * _SQRT_HALF)) - 0.5 * t * t
        t = -beta[far]
        tail = np.zeros(t.shape)
        for n in range(_FRACTION_DEPTH, 1, -1):
            tail = n / (t + tail)
        out[far] = -np.log(t + tail) - np.log(t + 1.0 / (t + tail)) - 0.5 * t * t
    return out


class GMM4:
    """Mixture sum_j pi_j N4(y; m_j, C_j) on y = (s, e), with densities in the common measure.

    Shapes: ``weights`` (K,), ``means`` (K, 4), ``cov`` (K, 4, 4). The class holds plain
    arrays only and computes all densities itself.
    """

    family: ClassVar[str] = "GMM4"

    def __init__(self, weights: np.ndarray, means: np.ndarray, cov: np.ndarray) -> None:
        self.weights = np.array(weights, dtype=float)
        self.means = np.array(means, dtype=float)
        self.cov = np.array(cov, dtype=float)
        k = self.weights.shape[0] if self.weights.ndim == 1 else 0
        expected = {"weights": (k,), "means": (k, DIM_GMM4), "cov": (k, DIM_GMM4, DIM_GMM4)}
        for name, shape in expected.items():
            value = getattr(self, name)
            if value.shape != shape:
                raise ValueError(f"{name} has shape {value.shape}, expected {shape}")
            if not np.all(np.isfinite(value)):
                raise ValueError(f"{name} is not finite")
            value.setflags(write=False)
        if k < 1 or np.any(self.weights < 0.0) or abs(self.weights.sum() - 1.0) > 1e-9:
            raise ValueError("weights must be non-negative and sum to 1")
        self._chol = np.linalg.cholesky(self.cov)
        with np.errstate(divide="ignore"):
            self._log_weights = np.log(self.weights)

    @property
    def K(self) -> int:
        """Number of components."""
        return self.weights.shape[0]

    @property
    def n_params(self) -> int:
        """Free parameters q = (K - 1) + 14 K."""
        return n_params(self.family, self.K)

    # ----- log-densities -------------------------------------------------------------

    def _log_weight_override(self, weights: np.ndarray | None, n: int) -> np.ndarray:
        """log of the weights used in place of pi: None, a vector (K,) or a matrix (N, K).

        An override must be finite, non-negative and sum to 1 along the last axis within
        1e-8, else ``ValueError``.
        """
        if weights is None:
            return self._log_weights
        return log_weight_override(weights, self.K, n)

    def component_log_prob(self, z: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """log p_j(z, theta) = log N4((s, e); m_j, C_j) + 2 ell, shape (N, K).

        The mixture weight is not included. For a huge ell the end point exp(ell) u(theta)
        overflows. Such a point is absurdly far from every component: its log-density is
        below the most negative double, and the result is -inf, as for the other
        families. A row with a NaN or an infinite input gives NaN.
        """
        z = np.asarray(z, dtype=float)
        theta = np.asarray(theta, dtype=float)
        # The overflow of a far point is expected here and handled below.
        with np.errstate(over="ignore", invalid="ignore"):
            y = start_end_points(z, theta)
            out = np.empty((y.shape[0], self.K))
            # Blocks of rows: the whitened residuals of all components need 4 K values per row.
            for a, b in chunk_bounds(y.shape[0]):
                out[a:b] = gaussian_logpdf(y[a:b], self.means, self.cov)
            out += 2.0 * z[:, 2, None]
        # With finite inputs a NaN can only come from an overflow (inf - inf or inf * 0).
        finite_input = np.isfinite(z).all(axis=1) & np.isfinite(theta)
        out[np.isnan(out) & finite_input[:, None]] = -np.inf
        return out

    def _mix(self, log_components: np.ndarray, weights: np.ndarray | None) -> np.ndarray:
        log_components += self._log_weight_override(weights, log_components.shape[0])
        return _logsumexp(log_components, axis=1)

    def log_prob(
        self, z: np.ndarray, theta: np.ndarray, weights: np.ndarray | None = None
    ) -> np.ndarray:
        """log p(z, theta) = log sum_j w_j p_j(z, theta), shape (N,).

        ``weights`` replaces pi: a vector (K,) or one row per observation (N, K). It must
        be finite, non-negative and sum to 1 along the last axis within 1e-8.
        """
        return self._mix(self.component_log_prob(z, theta), weights)

    def responsibilities(
        self, z: np.ndarray, theta: np.ndarray, weights: np.ndarray | None = None
    ) -> np.ndarray:
        """r_nj = w_j p_j(z_n, theta_n) / sum_i w_i p_i(z_n, theta_n), shape (N, K)."""
        out = self.component_log_prob(z, theta)
        out += self._log_weight_override(weights, out.shape[0])
        out -= _logsumexp(out, axis=1)[:, None]
        return np.exp(out, out=out)

    def component_log_prob_s(self, s: np.ndarray) -> np.ndarray:
        """log p_j(s) = log N(s; m_j,s, C_j,ss), shape (N, K).

        The start position is the first block of y, so its marginal in each component is
        the Gaussian with the s block of the mean and of the covariance.
        """
        s = np.asarray(s, dtype=float)
        if s.ndim != 2 or s.shape[1] != _DIM_S:
            raise ValueError(f"expected s (N, 2), got {s.shape}")
        out = np.empty((s.shape[0], self.K))
        for a, b in chunk_bounds(s.shape[0]):
            out[a:b] = gaussian_logpdf(
                s[a:b], self.means[:, :_DIM_S], self.cov[:, :_DIM_S, :_DIM_S]
            )
        return out

    def log_prob_s(self, s: np.ndarray, weights: np.ndarray | None = None) -> np.ndarray:
        """log p(s) = log sum_j w_j N(s; m_j,s, C_j,ss), shape (N,)."""
        return self._mix(self.component_log_prob_s(s), weights)

    def component_log_prob_s_theta(self, s: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """Not offered: the score parts of the direction and the length need a
        factorization p_j(s) p_j(theta | s) p_j(l | s, theta) that GMM4 does not have."""
        raise NotImplementedError(
            "GMM4 offers no component densities of (s, theta): the score parts of the "
            "direction and the length are not defined for it. Use log_prob_s_theta for the "
            "mixture density p(s, theta), and log_prob and log_prob_s for the forecast score."
        )

    def _ray_log_prob(self, s: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """log integral_0^inf N4((s, s + r u(theta)); m_j, C_j) r dr, shape (N, K).

        With C_j = L L^T and W = L^-1 (lower triangular), the whitened residual of the
        point (s, s + r u) is a + r b with a = W ((s, s) - m_j) and b = W (0, u). The first
        two entries of b are 0, so with a = (a_s, a_e), b = (0, b_e), A = |b_e|^2 and
        beta = -a_e.b_e / sqrt(A):

            |a + r b|^2 = |a_s|^2 + (a_e x b_e)^2 / A + x^2,    x = r sqrt(A) - beta,

        and r dr = (x + beta) dx / A. The integral over r > 0 is

            exp(-(|a_s|^2 + (a_e x b_e)^2 / A) / 2) g(beta) / (A (2 pi)^2 |C_j|^(1/2)),

        with g of ``_log_ray_moment``. A start so far away that a square overflows gives
        -inf, as in ``component_log_prob``. A row with a NaN or an infinite input gives NaN.
        """
        s = np.asarray(s, dtype=float)
        theta = np.asarray(theta, dtype=float)
        if s.ndim != 2 or s.shape[1] != _DIM_S or theta.shape != (s.shape[0],):
            raise ValueError(f"expected s (N, 2) and theta (N,), got {s.shape} and {theta.shape}")
        i, k = _DIM_S, self.K
        chol, whiten = cholesky_whitening(self.cov)
        log_norm = -np.log(np.diagonal(chol, axis1=1, axis2=2)).sum(axis=1) - 2.0 * LOG_2PI
        # a = W (s, s) - W m: the two column blocks of W act on the same s.
        to_a = (whiten[:, :, :i] + whiten[:, :, i:]).reshape(k * DIM_GMM4, i).T
        offset = np.einsum("kij,kj->ki", whiten, self.means).reshape(k * DIM_GMM4)
        to_b = whiten[:, i:, i:].reshape(k * i, i).T
        out = np.empty((s.shape[0], k))
        # The overflow of a far start and the NaN of an infinite input are handled below.
        with np.errstate(over="ignore", invalid="ignore"):
            unit = np.stack([np.cos(theta), np.sin(theta)], axis=1)
            for lo, hi in chunk_bounds(s.shape[0]):
                a = (s[lo:hi] @ to_a - offset).reshape(hi - lo, k, DIM_GMM4)
                b = (unit[lo:hi] @ to_b).reshape(hi - lo, k, i)
                a_e = a[:, :, i:]
                scale = np.square(b).sum(axis=2)
                beta = -(a_e * b).sum(axis=2) / np.sqrt(scale)
                cross = a_e[:, :, 0] * b[:, :, 1] - a_e[:, :, 1] * b[:, :, 0]
                quad = np.square(a[:, :, :i]).sum(axis=2) + cross * cross / scale
                out[lo:hi] = _log_ray_moment(beta) - 0.5 * quad - np.log(scale)
        out += log_norm
        # With finite inputs a NaN can only come from an overflow (inf - inf or inf * 0).
        finite_input = np.isfinite(s).all(axis=1) & np.isfinite(theta)
        out[np.isnan(out) & finite_input[:, None]] = -np.inf
        return out

    def log_prob_s_theta(
        self, s: np.ndarray, theta: np.ndarray, weights: np.ndarray | None = None
    ) -> np.ndarray:
        """log p(s, theta) = log sum_j w_j integral p_j(s, ell, theta) d ell, shape (N,).

        The integral runs over all ell, in the common measure (Lebesgue on s times arc
        length on theta). p_j = N4 r^2 and d ell = dr / r, so it is the integral of
        N4((s, s + r u(theta)); m_j, C_j) r dr over r > 0, see ``_ray_log_prob``
        (SPEC 7.3, the density of the input start + direction). ``weights`` replaces pi
        as in ``log_prob``.
        """
        return self._mix(self._ray_log_prob(s, theta), weights)

    def cond_ell_params(self, s: np.ndarray, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Not available: ell given s and theta is not Gaussian in a GMM4 component."""
        raise NotImplementedError(
            "GMM4 has no Gaussian law of ell given (s, theta): the model is Gaussian in the "
            "end point, not in the log length. Only the joint and the start scores are defined."
        )

    # ----- sampling ------------------------------------------------------------------

    def sample(self, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Draw n points. Returns ``z`` (n, 3), ``theta`` (n,) in [-pi, pi] and the labels.

        label ~ pi, y = m_j + L_j e with e ~ N(0, I) and C_j = L_j L_j^T, then
        ell = log |e - s| and theta = direction of e - s.
        """
        labels = rng.choice(self.K, size=n, p=self.weights)
        noise = rng.standard_normal((n, DIM_GMM4))
        y = self.means[labels] + np.einsum("nij,nj->ni", self._chol[labels], noise)
        z, theta = pass_coordinates(y)
        return z, theta, labels

    # ----- storage -------------------------------------------------------------------

    def to_json(self) -> str:
        """Plain JSON text. Floats are written with their shortest exact representation."""
        parameters = {
            "weights": self.weights.tolist(),
            "means": self.means.tolist(),
            "cov": self.cov.tolist(),
        }
        payload = {"family": self.family, "n_components": self.K, "parameters": parameters}
        return json.dumps(payload, indent=1)

    @classmethod
    def from_json(cls, text: str) -> Self:
        """Rebuild a model from ``to_json`` text. The parameters come back bit for bit."""
        payload = json.loads(text)
        if payload["family"] != cls.family:
            raise ValueError(f"JSON holds family {payload['family']!r}, expected {cls.family!r}")
        return cls(**{name: np.array(value) for name, value in payload["parameters"].items()})


# ----- fit -----------------------------------------------------------------------------


@dataclass(frozen=True)
class GMM4Controls:
    """Controls of the scikit-learn fit, read from the ``gmm4`` block of the config file."""

    covariance_type: str
    init: str

    @classmethod
    def from_mapping(cls, gmm4: Mapping[str, Any]) -> "GMM4Controls":
        """Build the controls from the ``gmm4`` block of the numerics config."""
        return cls(**dict(gmm4))

    @classmethod
    def from_yaml(cls, path: str | Path) -> "GMM4Controls":
        """Read the ``gmm4`` block of a numerics config file."""
        return cls.from_mapping(load_config(path)["gmm4"])


@dataclass(frozen=True)
class GMM4Fit:
    """Result of ``fit_gmm4``: the kept model, its report, and the reports of all runs.

    The layout is the one of ``cylmix.init.FitResult``. ``short_reports`` holds the search
    runs on the subsample, in seed order. ``full_reports`` holds the runs to convergence
    on all rows, in the rank order of their search runs. ``report`` is the one of them
    with the highest log-likelihood.
    """

    model: GMM4
    report: FitReport
    full_reports: tuple[FitReport, ...]
    short_reports: tuple[FitReport, ...]


def _start_report(
    status: str, trace: tuple[float, ...], n: int, seed: dict[str, Any], error: str | None = None
) -> FitReport:
    """Report of one start. ``trace[i]`` is the mean log-likelihood after i updates.

    ``error`` is the reason of a failed start, for example the text of the scikit-learn
    error.
    """
    iterations = max(len(trace) - 1, 0)
    return FitReport(
        family=GMM4.family,
        status=status,
        iterations=iterations,
        n_reinitializations=0,
        safeguards=(),
        safeguards_final=(),
        log_likelihood=trace[-1] if trace else float("nan"),
        best_iteration=iterations,
        n_points=n,
        trace=trace,
        seed=seed,
        error=error,
    )


def _run_start(
    estimator: GaussianMixture, y: np.ndarray, shift: float, controls: EMControls
) -> tuple[bool, list[float]]:
    """Run one scikit-learn start under the stop rule of this project.

    scikit-learn stops when the mean log-likelihood changes by less than ``tol`` in
    absolute value. The rule here is relative: |l(t+1) - l(t)| <= tolerance (1 + |l(t)|).
    So the start runs in rounds with a warm start: each round continues the same EM
    sequence with ``tol = tolerance (1 + |l|)`` for the latest l, and after each round the
    rule is checked on the last two values. The first round is one update, which gives
    the first l. Rounds change only where scikit-learn pauses, not the EM updates.

    ``shift`` = 2 mean(ell) turns the scikit-learn value (measure of y) into the common
    measure. Returns whether the rule was met within the iteration limit, and the mean
    log-likelihood of every iterate that scikit-learn evaluated.
    """
    trace: list[float] = []
    estimator.set_params(tol=controls.stop_tolerance, max_iter=1)
    while len(trace) < controls.max_iterations:
        with warnings.catch_warnings():
            # A round that ends at its iteration limit is not a failure of the start.
            warnings.simplefilter("ignore", ConvergenceWarning)
            estimator.fit(y)
        trace.extend(float(bound) + shift for bound in estimator.lower_bounds_)
        if len(trace) >= 2 and abs(trace[-1] - trace[-2]) <= controls.stop_tolerance * (
            1.0 + abs(trace[-2])
        ):
            return True, trace
        estimator.set_params(
            tol=controls.stop_tolerance * (1.0 + abs(trace[-1])),
            max_iter=max(controls.max_iterations - len(trace), 1),
        )
    return False, trace


def _check_fit_inputs(
    K: int,
    z: np.ndarray,
    theta: np.ndarray,
    controls: EMControls,
    gmm4_controls: GMM4Controls,
    init_controls: Any,
) -> np.ndarray:
    """Check the arguments of ``fit_gmm4`` and return y = (s, e), shape (N, 4).

    A wrong argument raises ``ValueError`` here, before any run starts. So an error that
    scikit-learn raises later, inside a run, is a numerical failure of that run.
    """
    if K < 1:
        raise ValueError(f"K must be at least 1, got {K}")
    if controls.max_iterations < 1 or init_controls.short_run_iterations < 1:
        raise ValueError("a scikit-learn run needs at least one iteration")
    if not (np.isfinite(controls.stop_tolerance) and controls.stop_tolerance >= 0.0):
        raise ValueError(f"stop_tolerance must be finite and >= 0, got {controls.stop_tolerance}")
    floor = controls.covariance_eigenvalue_floor
    if not (np.isfinite(floor) and floor >= 0.0):
        raise ValueError(f"covariance_eigenvalue_floor must be finite and >= 0, got {floor}")
    if gmm4_controls.covariance_type != "full":
        raise ValueError(
            f"GMM4 has full covariances, got covariance_type {gmm4_controls.covariance_type!r}"
        )
    if gmm4_controls.init not in _INIT_RULES:
        raise ValueError(f"unknown init {gmm4_controls.init!r}, expected one of {_INIT_RULES}")
    for name in ("n_short_runs", "n_full_runs", "subsample_size"):
        if getattr(init_controls, name) < 1:
            raise ValueError(f"{name} must be at least 1, got {getattr(init_controls, name)}")
    with np.errstate(over="ignore", invalid="ignore"):
        y = start_end_points(z, theta)
    check_finite_data(z, theta)
    if not np.all(np.isfinite(y)):
        raise ValueError("the end point of a pass is not finite: exp(ell) overflows")
    if min(y.shape[0], init_controls.subsample_size) < max(K, 2):
        raise ValueError(
            f"{min(y.shape[0], init_controls.subsample_size)} observations are too few for "
            f"{K} components"
        )
    return y


def _score(report: FitReport) -> float:
    """Ranking value of a run: its log-likelihood, or -inf for a failed run."""
    if report.status == NUMERICAL_FAILURE or not np.isfinite(report.log_likelihood):
        return -np.inf
    return report.log_likelihood


def _run(
    estimator: GaussianMixture,
    z: np.ndarray,
    theta: np.ndarray,
    y: np.ndarray,
    controls: EMControls,
    seed: dict[str, Any],
) -> tuple[GMM4 | None, FitReport]:
    """One scikit-learn run on the rows (z, theta) with y = (s, e): its model and report.

    An error that scikit-learn raises inside the run (a covariance that is not positive
    definite, a tolerance that is not finite after a non-finite log-likelihood) makes the
    run a ``numerical-failure`` without a model. The arguments were checked before, so
    such an error is a failure of the numbers. A run with a non-finite value in its trace
    is a ``numerical-failure`` too, and keeps its model.
    """
    n = y.shape[0]
    shift = 2.0 * float(z[:, 2].mean())
    try:
        converged, trace = _run_start(estimator, y, shift, controls)
    except (ValueError, np.linalg.LinAlgError) as error:
        failed = _start_report(
            NUMERICAL_FAILURE, (), n, seed, error=f"{type(error).__name__}: {error}"
        )
        return None, failed
    model = GMM4(estimator.weights_, estimator.means_, estimator.covariances_)
    trace.append(float(model.log_prob(z, theta).sum() / n))
    if np.all(np.isfinite(trace)):
        status, error_text = (CONVERGED if converged else MAX_ITERATIONS), None
    else:
        status, error_text = NUMERICAL_FAILURE, "a mean log-likelihood is not finite"
    return model, _start_report(status, tuple(trace), n, seed, error=error_text)


def fit_gmm4(
    K: int,
    z: np.ndarray,
    theta: np.ndarray,
    controls: EMControls,
    master_seed: int,
    *,
    gmm4_controls: GMM4Controls,
    init_controls: Any,
    stream_keys: tuple[int, ...] = (),
) -> GMM4Fit:
    """Fit GMM4-K with ``sklearn.mixture.GaussianMixture`` and the start rule of all families.

    ``init_controls`` are the controls of the stable start (``cylmix.init.InitControls``).
    The rule is the one of ``cylmix.init.fit``:

    1. Draw the random subsample of ``subsample_size`` rows from the stream
       ``init-subsample``. It is the subsample of the other families: the same stream,
       the same keys, so the same rows.
    2. Search: ``n_short_runs`` scikit-learn runs on the subsample, each with its own
       seed (stream ``gmm4-start`` with the keys K, the run number and then
       ``stream_keys``) and the start ``gmm4_controls.init``, until the stop rule holds or
       ``short_run_iterations`` updates are done.
    3. The ``n_full_runs`` search runs with the highest subsample log-likelihood are
       continued on all rows: a new estimator starts at their parameters
       (``weights_init``, ``means_init``, ``precisions_init``) and runs until the stop rule
       holds or ``controls.max_iterations`` updates are done.
    4. The run of step 3 with the highest log-likelihood on all rows is kept.

    ``stream_keys`` are extra integers for both seed streams. Two calls with the same
    master seed and K use the same random numbers, also on different data. Give each data
    set that needs its own random numbers (a simulation replicate, a shuffled copy) its
    own keys. The keys are recorded in the seed of every report.

    How the numerical controls map to scikit-learn:

    - Stop rule: the rule of this project, |change| <= stop_tolerance (1 + |mean log-lik|)
      with the log-likelihood in the common measure, see ``_run_start``. scikit-learn
      evaluates the log-likelihood of an iterate and then updates it once more, so the
      returned parameters are one update past the iterate at which the rule was met.
    - ``reg_covar = covariance_eigenvalue_floor``. scikit-learn adds this value to the
      diagonal of every covariance in every update, whether the covariance is near
      singular or not. So an update is not the exact M-step, and this regularization is
      always on. scikit-learn has no eigenvalue floor, no weight floor, no minimum
      component size and no re-initialization, so the report lists no safeguards, and
      it cannot show the effect of ``reg_covar``.

    Reports. Each run has the status ``converged``, ``max-iterations`` (the limit of
    updates was reached) or ``numerical-failure``, the number of updates and the trace of
    the mean log-likelihood in the common measure on its own rows: the subsample for a
    search run, all rows for a final run. The values before the last one are those of
    scikit-learn plus 2 mean(ell). The last one belongs to the returned parameters and is
    computed by this module. The first value of a final run is the log-likelihood of its
    search model on all rows. It can differ from the exact value in the last digits,
    because scikit-learn starts from the inverse of the covariances.

    Errors. The arguments are checked first: a wrong shape, a NaN or an infinite value in
    ``z`` or ``theta``, fewer observations than components or an unknown control raises
    ``ValueError``. After that, an error that scikit-learn raises inside a run makes this
    run a ``numerical-failure``, with the text of the error in ``report.error``. Failed
    runs stay in the reports. If all search runs failed, ``NumericalFailure`` is raised.
    If all final runs failed, the result is the failed final run with the highest finite
    log-likelihood of its returned parameters (ties: the earlier one). Its status is
    ``numerical-failure`` and it is flagged. If no final run returned such parameters,
    ``NumericalFailure`` is raised.
    """
    K = operator.index(K)
    keys = tuple(operator.index(key) for key in stream_keys)
    z = np.asarray(z, dtype=float)
    theta = np.asarray(theta, dtype=float)
    y = _check_fit_inputs(K, z, theta, controls, gmm4_controls, init_controls)
    rows = subsample_rows(
        y.shape[0], init_controls.subsample_size, stream(master_seed, SUBSAMPLE_STREAM, *keys)
    )
    z_sub, theta_sub, y_sub = z[rows], theta[rows], y[rows]
    search_controls = replace(controls, max_iterations=init_controls.short_run_iterations)

    search: list[tuple[GMM4 | None, FitReport]] = []
    for run in range(init_controls.n_short_runs):
        seed: dict[str, Any] = {
            "master_seed": int(master_seed),
            "stream": GMM4_STREAM,
            "keys": [K, run, *keys],
            "subsample_stream": SUBSAMPLE_STREAM,
            "stage": _SEARCH,
        }
        if keys:
            seed["stream_keys"] = list(keys)
        # scikit-learn takes a 32-bit integer seed.
        random_state = int(stream(master_seed, GMM4_STREAM, K, run, *keys).generate_state(1)[0])
        estimator = GaussianMixture(
            n_components=K,
            covariance_type=gmm4_controls.covariance_type,
            init_params=gmm4_controls.init,
            n_init=1,
            warm_start=True,
            reg_covar=controls.covariance_eigenvalue_floor,
            random_state=random_state,
        )
        search.append(_run(estimator, z_sub, theta_sub, y_sub, search_controls, seed))

    short_reports = tuple(report for _, report in search)
    scores = np.array([_score(report) for report in short_reports])
    # Stable sort: equal scores keep the seed order.
    ranked = [
        int(i)
        for i in np.argsort(-scores, kind="stable")
        if np.isfinite(scores[i]) and search[i][0] is not None
    ]
    ranked = ranked[: init_controls.n_full_runs]
    if not ranked:
        raise NumericalFailure(f"all {len(search)} search runs of GMM4-{K} failed")

    final: list[tuple[GMM4 | None, FitReport]] = []
    for run in ranked:
        start = search[run][0]
        precisions = np.linalg.inv(start.cov)
        estimator = GaussianMixture(
            n_components=K,
            covariance_type=gmm4_controls.covariance_type,
            # No random start: the three initial values below fix the first iterate.
            # scikit-learn still draws its start responsibilities, and "random" is the
            # cheapest rule for that.
            init_params="random",
            weights_init=start.weights,
            means_init=start.means,
            precisions_init=0.5 * (precisions + precisions.transpose(0, 2, 1)),
            n_init=1,
            warm_start=True,
            reg_covar=controls.covariance_eigenvalue_floor,
            random_state=0,
        )
        seed = {**short_reports[run].seed, "stage": _FINAL}
        final.append(_run(estimator, z, theta, y, controls, seed))

    full_reports = tuple(report for _, report in final)
    full_scores = [_score(report) for report in full_reports]
    kept = int(np.argmax(full_scores))
    if not np.isfinite(full_scores[kept]):
        # All final runs failed. Nothing is dropped: keep the best failed run, if one has
        # parameters with a finite log-likelihood. ``max`` keeps the first of equal values.
        usable = [
            i
            for i, (model, report) in enumerate(final)
            if model is not None and np.isfinite(report.log_likelihood)
        ]
        if not usable:
            raise NumericalFailure(
                f"all {len(final)} final runs of GMM4-{K} failed without usable parameters"
            )
        kept = max(usable, key=lambda i: full_reports[i].log_likelihood)
    return GMM4Fit(
        model=final[kept][0],
        report=full_reports[kept],
        full_reports=full_reports,
        short_reports=short_reports,
    )
