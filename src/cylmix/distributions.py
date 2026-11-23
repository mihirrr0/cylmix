"""Log-densities and von Mises concentration functions shared by all mixture families.

Densities are with respect to Lebesgue measure on R^d and arc length on the circle.
"""

import numpy as np
from scipy.special import ive

LOG_2PI = float(np.log(2.0 * np.pi))

# A weight vector given in place of pi must sum to 1 within this value.
WEIGHT_SUM_TOLERANCE = 1.0e-8

# Newton steps of the inverse of A. The start is within a few percent of the root, so the
# quadratic phase starts at once; the limit is only a guard.
_MAX_NEWTON_STEPS = 50
# An entry of the inverse of A has converged when |A(kappa) - r| is at most this value,
# the rounding level of A.
_ROOT_TOLERANCE = 8.0 * float(np.finfo(float).eps)
# Limit of the bracketing steps that finish an entry which Newton left open. Halving a
# bracket of doubles ends long before this.
_MAX_BRACKET_STEPS = 2200
# Above these values of kappa, A and its slope are taken from their large-kappa expansions.
_RATIO_SERIES_FROM = 1.0e4
_SLOPE_SERIES_FROM = 100.0
# Above this value log(I0(kappa) exp(-kappa)) is taken from its large-kappa expansion.
# ``ive`` returns NaN from about 1e9.
_LOG_I0_SERIES_FROM = 1.0e8


def log_ive0(kappa: np.ndarray | float) -> np.ndarray:
    """log(I0(kappa) exp(-kappa)), finite for any finite kappa >= 0.

    Up to 1e8 this is ``log(ive(0, kappa))``, with ``ive`` the exponentially scaled Bessel
    function, so nothing overflows. The Bessel routine returns NaN from about 1e9, so
    above 1e8 the asymptotic expansion
    I0(kappa) exp(-kappa) = (1 + x/8 + 9 x^2/128 + 225 x^3/3072 + ...) / sqrt(2 pi kappa),
    x = 1 / kappa, is used. The first term left out, 11025 x^4 / 98304, is about 1e-33
    at the switch point.
    """
    kappa = np.asarray(kappa, dtype=float)
    large = kappa > _LOG_I0_SERIES_FROM
    bounded = np.where(large, 1.0, kappa)
    x = 1.0 / np.where(large, kappa, 1.0)
    correction = np.log1p(x * (0.125 + x * (9.0 / 128.0 + x * 225.0 / 3072.0)))
    series = correction - 0.5 * (LOG_2PI + np.log(np.where(large, kappa, 1.0)))
    return np.where(large, series, np.log(ive(0, bounded)))[()]


def log_i0(kappa: np.ndarray | float) -> np.ndarray:
    """log I0(kappa) = log(I0(kappa) exp(-kappa)) + kappa, finite for any finite kappa >= 0.

    The first term is ``log_ive0``: the scaled Bessel function, and its asymptotic
    expansion for a very large kappa. So nothing overflows.
    """
    kappa = np.asarray(kappa, dtype=float)
    return log_ive0(kappa) + kappa


def vonmises_logpdf(
    theta: np.ndarray | float, mu: np.ndarray | float, kappa: np.ndarray | float
) -> np.ndarray:
    """log vM(theta; mu, kappa) = kappa cos(theta - mu) - log(2 pi I0(kappa)).

    Computed as ``-2 kappa sin^2((theta - mu) / 2) - log(2 pi) - log_ive0(kappa)``: the
    factor exp(kappa) of I0 cancels against kappa cos(.) exactly, and cos(x) - 1 is
    replaced by -2 sin^2(x / 2) to keep full precision near the mode. Inputs broadcast.
    ``theta`` may be any real number (the density is periodic). The value is finite for
    any finite kappa >= 0, see ``log_ive0``.
    """
    theta = np.asarray(theta, dtype=float)
    mu = np.asarray(mu, dtype=float)
    kappa = np.asarray(kappa, dtype=float)
    half = np.sin(0.5 * (theta - mu))
    return -2.0 * kappa * half * half - LOG_2PI - log_ive0(kappa)


def mean_resultant_length(kappa: np.ndarray | float) -> np.ndarray:
    """A(kappa) = I1(kappa) / I0(kappa), the mean resultant length of a von Mises law.

    The ratio of the scaled functions ``ive(1, .) / ive(0, .)`` has no overflow for a large
    kappa and no cancellation for a small kappa (ive(1, kappa) ~ kappa / 2). The Bessel
    routines lose accuracy for a huge argument, so above 1e4 the expansion
    A = 1 - x/2 - x^2/8 - x^3/8 - 25 x^4/128 - 13 x^5/32, x = 1 / kappa, is used. Its
    error there is below 1e-23.
    """
    kappa = np.asarray(kappa, dtype=float)
    large = kappa > _RATIO_SERIES_FROM
    x = 1.0 / np.where(large, kappa, 1.0)
    series = 1.0 - x * (0.5 + x * (0.125 + x * (0.125 + x * (25.0 / 128.0 + x * 13.0 / 32.0))))
    bounded = np.where(large, 1.0, kappa)
    return np.where(large, series, ive(1, bounded) / ive(0, bounded))


def best_fisher(r: np.ndarray | float) -> np.ndarray:
    """Best-Fisher approximation of the inverse of A (thesis eq. 3.23).

    kappa ~ 2 r + r^3 + 5 r^5 / 6            for r < 0.53
          ~ -0.4 + 1.39 r + 0.43 / (1 - r)   for 0.53 <= r < 0.85
          ~ 1 / (r^3 - 4 r^2 + 3 r)          for r >= 0.85
    """
    r = np.asarray(r, dtype=float)
    # All three branches are evaluated for every r: the unused ones may overflow.
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        low = 2.0 * r + r**3 + 5.0 * r**5 / 6.0
        mid = -0.4 + 1.39 * r + 0.43 / (1.0 - r)
        high = 1.0 / (r**3 - 4.0 * r**2 + 3.0 * r)
    return np.where(r < 0.53, low, np.where(r < 0.85, mid, high))


def _bracketed_inverse(target: np.ndarray, guess: np.ndarray) -> np.ndarray:
    """Root of A(kappa) = target by bisection, for 0 < target < 1 and a positive guess.

    A is increasing, with A(0) = 0 and A = 1 in floating point at the largest double. So
    halving the guess gives a lower end and doubling it gives an upper end. The bracket is
    then halved until its ends are neighbours. The end with the smaller residual is
    returned.
    """
    largest = np.finfo(float).max
    low = guess.copy()
    for _ in range(_MAX_BRACKET_STEPS):
        above = mean_resultant_length(low) > target
        if not above.any():
            break
        low = np.where(above, 0.5 * low, low)
    high = guess.copy()
    for _ in range(_MAX_BRACKET_STEPS):
        below = mean_resultant_length(high) < target
        if not below.any():
            break
        high = np.where(below, 2.0 * np.minimum(high, 0.5 * largest), high)
    for _ in range(_MAX_BRACKET_STEPS):
        middle = low + 0.5 * (high - low)
        open_ = (middle > low) & (middle < high)
        if not open_.any():
            break
        below = mean_resultant_length(middle) < target
        low = np.where(open_ & below, middle, low)
        high = np.where(open_ & ~below, middle, high)
    low_is_closer = np.abs(mean_resultant_length(low) - target) <= np.abs(
        mean_resultant_length(high) - target
    )
    return np.where(low_is_closer, low, high)


def inverse_mean_resultant_length(r: np.ndarray | float) -> np.ndarray:
    """Exact inverse of A: the kappa > 0 with I1(kappa) / I0(kappa) = r, for 0 < r < 1.

    Newton steps on f(kappa) = A(kappa) - r with A'(kappa) = 1 - A^2 - A / kappa, started
    from the Best-Fisher value. A is increasing and concave, so a Newton step from below
    the root does not pass it, and a step from far above the root, which can leave the
    domain kappa > 0, is replaced by a halving. This is not a proof for floating point, so
    convergence is checked after the steps: an entry has converged if
    |A(kappa) - r| <= 8 machine epsilons. An entry that has not is finished by bisection
    on a bracket (``_bracketed_inverse``), which always ends. So every entry of the result
    is a finite kappa > 0 for 0 < r < 1.

    Edges. r = 0 gives 0 and r >= 1 gives inf. For every double r < 1 the root is finite
    and is returned: at the largest double below 1 it is about 4.5e15. Next to 1 the
    function A is flat (A = 1 - 1 / (2 kappa)), so for 1 - r below about 1e-13 the
    tolerance admits a wide range of kappa, and kappa has only a few correct digits.
    A negative or NaN r gives NaN. Vectorized, with no runtime warning.
    """
    r = np.asarray(r, dtype=float)
    out = np.empty(r.shape)
    out[...] = np.nan
    out[r == 0.0] = 0.0
    out[r >= 1.0] = np.inf
    inside = (r > 0.0) & (r < 1.0)
    if not inside.any():
        return out

    target = r[inside]
    start = best_fisher(target)
    # Next to 1 the Best-Fisher value overflows or loses its sign to cancellation. Use the
    # leading term of the large-kappa expansion there: A = 1 - 1 / (2 kappa).
    usable = np.isfinite(start) & (start > 0.0)
    start = np.where(usable, start, 0.5 / (1.0 - target))
    kappa = np.maximum(start, np.finfo(float).tiny)
    eps = np.finfo(float).eps
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        for _ in range(_MAX_NEWTON_STEPS):
            a = mean_resultant_length(kappa)
            residual = a - target
            # The exact slope loses about log10(kappa) digits to cancellation. Above the
            # switch point use its expansion 1 / (2 k^2) + 1 / (4 k^3) + 3 / (8 k^4), which
            # is accurate enough for a Newton step.
            large = kappa > _SLOPE_SERIES_FROM
            x = 1.0 / np.where(large, kappa, 1.0)
            series = x * x * (0.5 + x * (0.25 + 0.375 * x))
            slope = np.where(large, series, 1.0 - a * a - a / kappa)
            new = kappa - residual / slope
            # A step from far above the root can leave the domain: halve instead.
            new = np.where(new > 0.0, new, 0.5 * kappa)
            at_root = np.abs(residual) <= _ROOT_TOLERANCE
            stalled = np.abs(new - kappa) <= 2.0 * eps * kappa
            kappa = np.where(at_root, kappa, new)
            if np.all(at_root | stalled):
                break
        converged = (
            np.isfinite(kappa)
            & (kappa > 0.0)
            & (np.abs(mean_resultant_length(kappa) - target) <= _ROOT_TOLERANCE)
        )
    if not converged.all():
        kappa[~converged] = _bracketed_inverse(target[~converged], start[~converged])
    out[inside] = kappa
    return out


def log_weight_override(weights: np.ndarray, n_components: int, n_rows: int) -> np.ndarray:
    """log of mixture weights that a caller gives in place of pi, after a check.

    ``weights`` is one vector (K,) for all rows or one row per observation (N, K). It must
    be finite and non-negative, and it must sum to 1 along the last axis within 1e-8. A
    vector that is not normalized would shift every log-density by the log of its sum, so
    it raises ``ValueError``. A zero weight is allowed and gives -inf.
    """
    w = np.asarray(weights, dtype=float)
    if w.shape not in ((n_components,), (n_rows, n_components)):
        raise ValueError(
            f"weights has shape {w.shape}, expected ({n_components},) or ({n_rows}, {n_components})"
        )
    if not np.all(np.isfinite(w)) or np.any(w < 0.0):
        raise ValueError("weights must be finite and non-negative")
    worst = float(np.max(np.abs(w.sum(axis=-1) - 1.0))) if w.size else 0.0
    if worst > WEIGHT_SUM_TOLERANCE:
        raise ValueError(
            f"weights must sum to 1 along the last axis (largest error {worst:.3g}, "
            f"allowed {WEIGHT_SUM_TOLERANCE:g})"
        )
    with np.errstate(divide="ignore"):
        return np.log(w)


def cholesky_whitening(cov: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Lower Cholesky factors L (cov = L L^T) of a batch of covariances and their inverses.

    ``cov`` has shape (..., d, d). The inverse is built by forward substitution, row by
    row, so it is exactly lower triangular. With y = L^-1 (x - mean), the Gaussian
    quadratic form is |y|^2 and log det(cov) = 2 sum(log diag L).
    """
    chol = np.linalg.cholesky(cov)
    d = chol.shape[-1]
    inverse = np.zeros_like(chol)
    for i in range(d):
        row = -np.einsum("...j,...jk->...k", chol[..., i, :i], inverse[..., :i, :])
        row[..., i] += 1.0
        inverse[..., i, :] = row / chol[..., i, i, None]
    return chol, inverse


def gaussian_logpdf(x: np.ndarray, mean: np.ndarray, cov: np.ndarray) -> np.ndarray:
    """log N(x; mean_j, cov_j) for a batch of components, by Cholesky.

    log N = -0.5 |L^-1 (x - mean)|^2 - sum(log diag L) - (d / 2) log(2 pi), cov = L L^T.

    ``x`` has shape (N, d). With ``mean`` (K, d) and ``cov`` (K, d, d) the result is
    (N, K). With ``mean`` (d,) and ``cov`` (d, d) the result is (N,). All whitened
    residuals come from one matrix product, y = x W^T - W mean with W the stacked L^-1.
    """
    x = np.asarray(x, dtype=float)
    mean = np.asarray(mean, dtype=float)
    cov = np.asarray(cov, dtype=float)
    single = mean.ndim == 1
    if single:
        mean, cov = mean[None, :], cov[None, :, :]
    n, d = x.shape
    k = mean.shape[0]
    chol, inverse = cholesky_whitening(cov)
    half_log_det = np.log(np.diagonal(chol, axis1=-2, axis2=-1)).sum(axis=-1)
    offset = np.einsum("kij,kj->ki", inverse, mean).reshape(k * d)
    y = x @ inverse.reshape(k * d, d).T - offset
    quad = np.square(y).reshape(n, k, d).sum(axis=2)
    out = -0.5 * quad - half_log_det - 0.5 * d * LOG_2PI
    return out[:, 0] if single else out
