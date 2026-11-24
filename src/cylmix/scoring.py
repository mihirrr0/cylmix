"""Scores of SPEC section 6: the parts of the joint score and the pitch-conditioned model.

For one pass x = (s, ell, theta) and one model:

    J = log p(s, ell, theta)        A = log p(s)
    D = log p(theta | s)            L = log p(ell | s, theta)        F = D + L

and J = A + D + L. The model conditioned on the feasible set (start on the pitch, end on
the pitch, r >= 1 m) has the parts

    A_B = A + log G(s) - log P(F)       D_B = D + log H(s, theta) - log G(s)
    L_B = L - log H(s, theta)           F_B = F - log G(s)        J_B = J - log P(F)

with H(s, theta) the feasible length mass in one direction, G(s) the feasible mass of all
directions and P(F) the feasible mass of the model.

All of H, G and the zone probabilities of the decision metrics come from one kernel, the
mass of the model on a ray from s:

    Q(s, theta, R) = integral_0^{log R} p(s, ell, theta) d ell.

IND, CYL, HIER: Q = sum_j w_j p_j(s, theta) [Phi_j(log R) - Phi_j(0)]_+ with Phi_j the
Gaussian cdf of ell given (s, theta) in component j. GMM4: each component is a Gaussian
of the end point e = s + r u(theta), so Q = integral_1^R p4(s, s + r u) r dr is a closed
form too. Then H = Q(s, theta, R_max) / p(s, theta) and

    G(s) = sum_i weights_i Q(s, theta_i, r_max_i) / p(s)

on the nodes of the edge-panel rule (``pitch.edge_panel_nodes``, 8 panels of 180 nodes).
p(s) is a closed form, except for CYL: there it is the sum of p(s, theta_k) over 720
equally spaced angle nodes.

Conventions: ``z`` (N, 3) = (s_x, s_y, ell), ``s`` (N, 2), ``theta`` in radians. A
``weights`` argument replaces the mixture weights pi: a vector (K,) or one row per pass
(N, K), with the checks of the model classes.

Other modules that integrate over rays (the zone probabilities) use the public kernel:
``ray_kernel``, ``log_mixture_weights``, ``weight_rows``, ``check_starts`` and
``map_chunks``.
"""

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from joblib import Parallel, delayed
from scipy.special import log_ndtr, ndtr

from cylmix.config import load_config
from cylmix.distributions import (
    LOG_2PI,
    cholesky_whitening,
    gaussian_logpdf,
    log_ive0,
    log_weight_override,
)
from cylmix.models.cylindrical import CYL, GaussianVonMisesMixture, _logsumexp
from cylmix.models.gmm4 import GMM4
from cylmix.models.hierarchical import HIER
from cylmix.pitch import (
    PANEL_NODES,
    PITCH_LENGTH,
    PITCH_WIDTH,
    edge_panel_nodes,
    is_feasible,
    on_pitch,
    r_max,
    theta_nodes,
)
from cylmix.seeds import stream

DEFAULT_THETA_NODES = 720
DEFAULT_PANEL_NODES = PANEL_NODES
DEFAULT_CHUNK_ROWS = 16
FEASIBLE_STREAM = "p-feasible-mc"

# Columns of the score table. GMM4 has no split of F into D and L (SPEC section 6).
SCORE_COLUMNS: tuple[str, ...] = (
    "J",
    "A",
    "D",
    "L",
    "F",
    "log_H",
    "log_G",
    "J_B",
    "A_B",
    "D_B",
    "L_B",
    "F_B",
    "feasible",
)
GMM4_SCORE_COLUMNS: tuple[str, ...] = ("J", "A", "F", "log_G", "J_B", "A_B", "F_B", "feasible")

_DIM_S = 2
_SQRT_2PI = math.sqrt(2.0 * math.pi)


@dataclass(frozen=True)
class ScoringControls:
    """Numerical controls of the scores, read from the ``scoring`` block of the config.

    ``theta_nodes``: equally spaced angle nodes of p(s) of CYL. ``panel_nodes``:
    Gauss-Legendre nodes on each of the 8 panels of G(s). ``feasible_mc_samples`` and
    ``feasible_mc_block``: size of the Monte Carlo estimate of P(F) and of its blocks
    (each block has its own random stream, so the block size is part of the estimate).
    ``chunk_rows``: passes per block of the node kernel (memory only, no effect on the
    values). ``feasible_tolerance_m``: slack of the feasibility test of scored passes.
    ``quadrature_check_passes``: size of the sample of the quadrature check.
    ``log_g_tolerance``: a log G above this value is counted as G > 1.
    ``quadrature_check_tolerance``: largest change of log p(s) and of log G under
    doubled nodes that the quadrature check accepts.
    """

    theta_nodes: int = DEFAULT_THETA_NODES
    panel_nodes: int = DEFAULT_PANEL_NODES
    feasible_mc_samples: int = 5_000_000
    feasible_mc_block: int = 250_000
    chunk_rows: int = DEFAULT_CHUNK_ROWS
    feasible_tolerance_m: float = 1.0e-9
    quadrature_check_passes: int = 2000
    log_g_tolerance: float = 1.0e-9
    quadrature_check_tolerance: float = 1.0e-6

    @classmethod
    def from_mapping(cls, scoring: Mapping[str, Any]) -> "ScoringControls":
        """Build the controls from the ``scoring`` block of the numerics config."""
        return cls(**dict(scoring))

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ScoringControls":
        """Read the ``scoring`` block of a numerics config file."""
        return cls.from_mapping(load_config(path)["scoring"])


# ----- Gaussian cdf differences ----------------------------------------------------------


def _lower_tail_sign(lo: np.ndarray) -> np.ndarray:
    """-1 where lo > 0, else +1.

    Phi(hi) - Phi(lo) = Phi(-lo) - Phi(-hi). With this sign both cdf values of an interval
    in the upper tail are taken in the lower tail, where they keep their relative
    precision (1 - 1e-20 is 1 in floating point, 1e-20 is not 0).
    """
    return np.where(lo > 0.0, -1.0, 1.0)


def _log_cdf_difference(lo: np.ndarray, hi: np.ndarray) -> np.ndarray:
    """log(Phi(hi) - Phi(lo)) without underflow, and -inf where hi <= lo."""
    flip = lo > 0.0
    upper = np.where(flip, -lo, hi)
    lower = np.where(flip, -hi, lo)
    with np.errstate(divide="ignore", invalid="ignore"):
        log_upper = log_ndtr(upper)
        # The gap is negative where hi > lo. Elsewhere the result is replaced below, and
        # the bound keeps a large positive gap away from the exponential.
        gap = np.minimum(log_ndtr(lower) - log_upper, 0.0)
        out = log_upper + np.log(-np.expm1(gap))
    return np.where(hi > lo, out, -np.inf)


# ----- ray kernels -----------------------------------------------------------------------


def _features(theta: np.ndarray, quadratic: bool) -> np.ndarray:
    """(1, cos, sin) of each direction, and with ``quadratic`` also (cos^2, cos sin, sin^2).

    Every direction term of the kernels is a linear function of these values, so one
    matrix product gives it for all components.
    """
    cos, sin = np.cos(theta), np.sin(theta)
    parts = [np.ones_like(cos), cos, sin]
    if quadratic:
        parts += [cos * cos, cos * sin, sin * sin]
    return np.stack(parts, axis=-1)


class LengthRays:
    """Ray kernel of IND, CYL and HIER: the length is Gaussian given (s, theta) and j.

    Component j has
        log p_j(s, theta) = log N(s; a_j + B_s u, S_ss) + log v_j(theta),
        ell | s, theta ~ N(l_j + g_j^T s + b_j^T u, sigma_j^2),
    with g_j = S_ss^-1 S_sl, l_j = a_l - g_j^T a_s, b_j = B_l - B_s^T g_j and
    sigma_j^2 = S_ll - S_ls S_ss^-1 S_sl (SPEC section 6). v_j is the von Mises density
    (IND, CYL) or the child mixture (HIER). B = 0 for IND and HIER, and then p(s) has a
    closed form (``closed_form_start``).

    Shapes in the methods: n starts, T directions per start, K components. ``theta`` is
    (1, T) for directions shared by all starts or (n, T). ``log_w`` is the log of the
    mixture weights, (K,) or (n, K).
    """

    def __init__(self, model: GaussianVonMisesMixture | HIER) -> None:
        self.hier = isinstance(model, HIER)
        self.regression = isinstance(model, CYL)
        # p(s) = sum_j w_j N(s; a_s, S_ss) when no component links s to the direction.
        self.closed_form_start = not self.regression
        mean = model.mean if self.hier else model.alpha
        i = _DIM_S
        cov_ss = model.cov[:, :i, :i]
        chol, self.whiten = cholesky_whitening(cov_ss)
        self.mean_s = mean[:, :i]
        self.log_norm = -0.5 * i * LOG_2PI - np.log(np.diagonal(chol, axis1=1, axis2=2)).sum(axis=1)
        gain = np.linalg.solve(cov_ss, model.cov[:, :i, i, None])[:, :, 0]
        variance = model.cov[:, i, i] - np.einsum("kj,kj->k", gain, model.cov[:, :i, i])
        self.gain = gain
        self.ell_offset = mean[:, i] - np.einsum("kj,kj->k", gain, mean[:, :i])
        self.inv_sigma = 1.0 / np.sqrt(variance)
        # log vM(theta; mu, kappa) = kappa cos(theta - mu) - kappa - log(2 pi ive(0, kappa)),
        # linear in (1, cos theta, sin theta). For HIER one column per child, with the log
        # of the child weight in the constant.
        constant = -model.kappa - LOG_2PI - log_ive0(model.kappa)
        if self.hier:
            with np.errstate(divide="ignore"):
                constant = constant + np.log(model.child_weights)
        self.n_children = model.kappa.shape[1] if self.hier else 1
        self.direction_coef = np.stack(
            [
                constant.ravel(),
                (model.kappa * np.cos(model.mu)).ravel(),
                (model.kappa * np.sin(model.mu)).ravel(),
            ]
        )
        if self.regression:
            # With d = L_ss^-1 B_s u: c.d = (B_s^T L_ss^-T c).u and |d|^2 = u^T M u.
            self.whiten_b = self.whiten @ model.B[:, :i, :]
            gram = np.swapaxes(self.whiten_b, 1, 2) @ self.whiten_b
            self.quadratic_coef = np.stack(
                [-0.5 * gram[:, 0, 0], -gram[:, 0, 1], -0.5 * gram[:, 1, 1]]
            )
            self.ell_slope = model.B[:, i, :] - np.einsum("kj,kjm->km", gain, model.B[:, :i, :])

    @property
    def K(self) -> int:
        """Number of components."""
        return self.mean_s.shape[0]

    def direction_terms(self, theta: np.ndarray) -> tuple[np.ndarray, ...]:
        """Kept for callers of the first version of ``block``. Nothing is precomputed now."""
        return ()

    def _start_terms(self, s: np.ndarray, log_w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """c = L_ss^-1 (s - a_s), shape (n, K, 2), and log w_j N(s; a_s, S_ss), shape (n, K)."""
        c = np.einsum("kij,nkj->nki", self.whiten, s[:, None, :] - self.mean_s)
        with np.errstate(over="ignore"):
            start = self.log_norm - 0.5 * np.einsum("nki,nki->nk", c, c)
        return c, start + log_w

    def log_start(self, s: np.ndarray, log_w: np.ndarray) -> np.ndarray:
        """log sum_j w_j N(s; a_s, S_ss), shape (n,). This is log p(s) only for B = 0."""
        return _logsumexp(self._start_terms(s, log_w)[1], axis=1)

    def _direction(self, features: np.ndarray, log: bool) -> np.ndarray:
        """v_j(theta) or its log for IND and HIER, shape (m, T, K)."""
        out = features[..., :3] @ self.direction_coef
        if self.hier:
            shape = (*out.shape[:2], self.K, self.n_children)
            if log:
                return _logsumexp(out.reshape(shape), axis=3)
            np.exp(out, out=out)
            return out.reshape(shape).sum(axis=3)
        return out if log else np.exp(out, out=out)

    def _log_terms(
        self, s: np.ndarray, theta: np.ndarray, log_w: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """``a`` (n, T, K) = log w_j p_j(s, theta) and the mean of ell given (s, theta).

        The mean has shape (n, 1, K) without regression and (n, T, K) with it.
        log N(s; a_s + B_s u, S_ss) = log_norm - |c - d|^2 / 2, and
        |c - d|^2 = |c|^2 - 2 c.d + |d|^2 with |c|^2 in the start term.
        """
        c, start = self._start_terms(s, log_w)
        mean = self.ell_offset + s @ self.gain.T
        features = _features(theta, quadratic=self.regression)
        if not self.regression:
            a = self._direction(features, log=True) + start[:, None, :]
            return a, mean[:, None, :]
        n, k = start.shape
        coef = np.empty((n, 6, k))
        coef[:, :3, :] = self.direction_coef
        coef[:, 1:3, :] += np.einsum("kij,nki->njk", self.whiten_b, c)
        coef[:, 3:, :] = self.quadratic_coef
        a = features @ coef
        a += start[:, None, :]
        coef = np.empty((n, 3, k))
        coef[:, 0, :] = mean
        coef[:, 1:, :] = self.ell_slope.T
        return a, features[..., :3] @ coef

    def block(
        self,
        s: np.ndarray,
        theta: np.ndarray,
        radii: np.ndarray | None,
        log_w: np.ndarray,
        direction: tuple[np.ndarray, ...] | None = None,
        with_density: bool = True,
    ) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
        """Density and ray mass of a block of starts, relative to one log scale per start.

        Returns ``log_scale`` (n,), ``density`` (n, T) and ``mass`` (n, T, M) with
        p(s, theta) = exp(log_scale) density and Q(s, theta, R) = exp(log_scale) mass,
        for ``radii`` (n, T, M) in metres (``mass`` is None without radii, ``density`` is
        None without ``with_density``). The scale is log p(s) when p(s) has a closed
        form, else the largest log term of the start. So every exponential is taken of a
        bounded number, as in a log-sum-exp, and ratios such as H and G do not underflow
        with p(s).

        ``direction`` is not used (see ``direction_terms``).
        """
        if self.regression:
            a, mean = self._log_terms(s, theta, log_w)
            log_scale = a.max(axis=(1, 2))
            with np.errstate(invalid="ignore"):
                a -= log_scale[:, None, None]
            # ``terms`` (n, T, K) = w_j p_j(s, theta) / scale.
            terms = np.exp(a, out=a)
            density = terms.sum(axis=2) if with_density else None
            share = None
        else:
            # Without regression w_j p_j(s, theta) / p(s) = share_nj v_j(theta).
            start = self._start_terms(s, log_w)[1]
            log_scale = _logsumexp(start, axis=1)
            with np.errstate(invalid="ignore"):
                share = np.exp(start - log_scale[:, None])
            terms = self._direction(_features(theta, quadratic=False), log=False)
            density = (terms @ share[:, :, None])[:, :, 0] if with_density else None
            mean = (self.ell_offset + s @ self.gain.T)[:, None, :]
        if radii is None:
            return log_scale, density, None

        # Mass of one component: Phi(hi) - Phi(lo) with lo = (0 - mean) / sigma and
        # hi = (log R - mean) / sigma, both cdf values taken in the lower tail.
        lo = -mean * self.inv_sigma
        sign = _lower_tail_sign(lo)
        base = ndtr(sign * lo)
        scale = sign * self.inv_sigma
        if share is None:
            terms *= sign
        else:
            share = share * sign[:, 0, :]
        with np.errstate(divide="ignore"):
            log_radii = np.log(radii)
        mass = np.empty(radii.shape)
        for m in range(radii.shape[2]):
            x = log_radii[:, :, m, None] - mean
            x *= scale
            ndtr(x, out=x)
            x -= base
            if share is None:
                total = np.einsum("ntk,ntk->nt", terms, x)
            else:
                x *= terms
                total = (x @ share[:, :, None])[:, :, 0]
            # [Phi(log R) - Phi(0)]_+ is 0 for all components at once when R <= 1.
            mass[:, :, m] = np.where(log_radii[:, :, m] > 0.0, np.maximum(total, 0.0), 0.0)
        return log_scale, density, mass

    def log_block(
        self, s: np.ndarray, theta: np.ndarray, radius: np.ndarray, log_w: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """log p(s, theta) and log Q(s, theta, R) for one direction per start, shape (n,).

        The same sums as ``block``, with every term kept as a logarithm. This is for the
        observed direction of a pass: a pass that ends next to the border in a direction
        that few components use can have a very small H, and its logarithm must stay
        finite as long as H is positive in exact arithmetic.
        """
        a, mean = self._log_terms(s, theta[:, None], log_w)
        a, mean = a[:, 0, :], mean[:, 0, :]
        with np.errstate(divide="ignore"):
            hi = (np.log(radius)[:, None] - mean) * self.inv_sigma
        lo = -mean * self.inv_sigma
        return _logsumexp(a, axis=1), _logsumexp(a + _log_cdf_difference(lo, hi), axis=1)


class EndPointRays:
    """Ray kernel of GMM4 (SPEC section 6, amendment 3).

    Component j: s ~ N(m_s, C_ss) and e | s ~ N(m_j(s), C_j) with
    m_j(s) = m_e + C_es C_ss^-1 (s - m_s) and C_j = C_ee - C_es C_ss^-1 C_se. On the ray
    e = s + r u, with C_j = L L^T, p = L^-1 u, d = L^-1 (m_j(s) - s), A = |p|^2 and
    beta = p.d / sqrt(A), the density of e is a Gaussian in r:

        N(s + r u; m_j(s), C_j) = c_j exp(-q_min / 2) exp(-x^2 / 2),
        x = r sqrt(A) - beta,   q_min = (p x d)^2 / A,   c_j = 1 / (2 pi |C_j|^(1/2)).

    The common density is p4 r^2 and d ell = dr / r, so the mass on the ray is

        integral_1^R N(.) r dr = c_j exp(-q_min / 2) / A
            * [exp(-x_1^2 / 2) - exp(-x_R^2 / 2) + beta sqrt(2 pi) (Phi(x_R) - Phi(x_1))],

    because r dr = (x + beta) dx / A.

    Shapes as in ``LengthRays``. p(s) has a closed form (``closed_form_start``).
    """

    closed_form_start = True

    def __init__(self, model: GMM4) -> None:
        i = _DIM_S
        self.mean_s = model.means[:, :i]
        self.cov_ss = model.cov[:, :i, :i]
        # gain = C_es C_ss^-1 (C_ss is symmetric: solve C_ss gain^T = C_se).
        gain = np.swapaxes(np.linalg.solve(self.cov_ss, model.cov[:, :i, i:]), 1, 2)
        cov_e = model.cov[:, i:, i:] - gain @ model.cov[:, :i, i:]
        chol, whiten = cholesky_whitening(cov_e)
        self.log_c = -LOG_2PI - np.log(np.diagonal(chol, axis1=1, axis2=2)).sum(axis=1)
        # d = L^-1 (m_j(s) - s) = offset + slope s.
        shift = model.means[:, i:] - np.einsum("kij,kj->ki", gain, self.mean_s)
        self.offset = np.einsum("kij,kj->ki", whiten, shift)
        self.slope = whiten @ (gain - np.eye(i))
        # A = u^T (L^-T L^-1) u, linear in (cos^2, cos sin, sin^2).
        self.whiten = whiten
        gram = np.swapaxes(whiten, 1, 2) @ whiten
        self.quadratic_coef = np.stack([gram[:, 0, 0], 2.0 * gram[:, 0, 1], gram[:, 1, 1]])

    @property
    def K(self) -> int:
        """Number of components."""
        return self.mean_s.shape[0]

    def direction_terms(self, theta: np.ndarray) -> tuple[np.ndarray, ...]:
        """Kept for callers of the first version of ``block``. Nothing is precomputed now."""
        return ()

    def log_start(self, s: np.ndarray, log_w: np.ndarray) -> np.ndarray:
        """log p(s) = log sum_j w_j N(s; m_s, C_ss), shape (n,)."""
        return _logsumexp(gaussian_logpdf(s, self.mean_s, self.cov_ss) + log_w, axis=1)

    def block(
        self,
        s: np.ndarray,
        theta: np.ndarray,
        radii: np.ndarray | None,
        log_w: np.ndarray,
        direction: tuple[np.ndarray, ...] | None = None,
        with_density: bool = True,
    ) -> tuple[np.ndarray, None, np.ndarray | None]:
        """Ray mass of a block of starts: Q(s, theta, R) = exp(log_scale) mass.

        ``log_scale`` (n,) is log p(s) and ``mass`` is (n, T, M) for ``radii`` (n, T, M).
        The density p(s, theta) of GMM4 is not needed by any score, so the second output
        is None. ``direction`` and ``with_density`` are not used.
        """
        start = gaussian_logpdf(s, self.mean_s, self.cov_ss) + log_w
        log_scale = _logsumexp(start, axis=1)
        if radii is None:
            return log_scale, None, None
        with np.errstate(invalid="ignore"):
            share = np.exp(start - log_scale[:, None] + self.log_c)
        features = _features(theta, quadratic=True)
        unit = features[..., 1:3]
        a = features[..., 3:] @ self.quadratic_coef
        root = np.sqrt(a)
        # p.d = u.(L^-T d) and p x d = u.h with h = (L_00 d_1 - L_10 d_0, -L_11 d_0), for
        # the lower triangular L^-1 with entries L_00, L_10, L_11.
        d = self.offset + np.einsum("kij,nj->nki", self.slope, s)
        beta = unit @ np.einsum("kij,nki->njk", self.whiten, d)
        beta /= root
        h = np.stack(
            [
                self.whiten[:, 0, 0] * d[:, :, 1] - self.whiten[:, 1, 0] * d[:, :, 0],
                -self.whiten[:, 1, 1] * d[:, :, 0],
            ],
            axis=1,
        )
        # ``factor`` = w_j N(s; m_s, C_ss) c_j exp(-q_min / 2) / (A p(s)).
        factor = unit @ h
        with np.errstate(over="ignore"):
            factor *= factor
        factor *= -0.5
        factor /= a
        np.exp(factor, out=factor)
        factor /= a
        factor *= share[:, None, :]
        lo = root - beta
        sign = _lower_tail_sign(lo)
        base = ndtr(sign * lo)
        with np.errstate(over="ignore"):
            edge = np.exp(-0.5 * lo * lo)
        # Factor of the cdf difference when both values are taken in the lower tail.
        tail = beta * sign
        tail *= _SQRT_2PI
        mass = np.empty(radii.shape)
        for m in range(radii.shape[2]):
            hi = radii[:, :, m, None] * root
            hi -= beta
            cdf = sign * hi
            ndtr(cdf, out=cdf)
            cdf -= base
            cdf *= tail
            with np.errstate(over="ignore"):
                hi *= hi
            hi *= -0.5
            np.exp(hi, out=hi)
            cdf += edge
            cdf -= hi
            total = np.einsum("ntk,ntk->nt", factor, cdf)
            # No length of at least 1 m on a ray with R <= 1. For R > 1 the bracket is
            # the integral of a positive function, so a negative sum is rounding.
            mass[:, :, m] = np.where(radii[:, :, m] > 1.0, np.maximum(total, 0.0), 0.0)
        return log_scale, None, mass


def ray_kernel(model: Any) -> LengthRays | EndPointRays:
    """The ray kernel of a model: ``LengthRays`` (IND, CYL, HIER) or ``EndPointRays`` (GMM4).

    Its ``block(s, theta, radii, log_w)`` gives the ray mass Q(s, theta, R) of a block of
    starts relative to one log scale per start, ``log_start(s, log_w)`` gives the closed
    form of log p(s) and ``closed_form_start`` says if that closed form is p(s) (it is
    not for CYL: use ``log_prob_s``). ``log_w`` comes from ``log_mixture_weights``.
    """
    if isinstance(model, GaussianVonMisesMixture | HIER):
        return LengthRays(model)
    if isinstance(model, GMM4):
        return EndPointRays(model)
    raise TypeError(f"no scores for a model of type {type(model).__name__}")


# ----- arguments and chunks --------------------------------------------------------------


def check_starts(s: np.ndarray) -> np.ndarray:
    """``s`` as a float array, after a check of its shape (N, 2)."""
    s = np.asarray(s, dtype=float)
    if s.ndim != 2 or s.shape[1] != _DIM_S:
        raise ValueError(f"expected s (N, 2), got {s.shape}")
    return s


def _require_finite(finite_rows: np.ndarray, what: str) -> None:
    """``ValueError`` if a row has a NaN or an infinite value: it would give a NaN score."""
    if not finite_rows.all():
        bad = np.flatnonzero(~finite_rows)
        raise ValueError(
            f"{bad.size} {what} have a NaN or an infinite value, the first at row {int(bad[0])}"
        )


def check_finite_starts(s: np.ndarray) -> np.ndarray:
    """``check_starts``, and ``ValueError`` for a start with a NaN or an infinite value."""
    s = check_starts(s)
    _require_finite(np.isfinite(s).all(axis=1), "start points")
    return s


def log_mixture_weights(model: Any, weights: np.ndarray | None, n: int) -> np.ndarray:
    """log of the mixture weights in use: log pi (K,), or the checked override.

    An override is a vector (K,) or one row per start (n, K). It must be finite,
    non-negative and sum to 1 along the last axis within 1e-8, else ``ValueError``.
    """
    if weights is None:
        with np.errstate(divide="ignore"):
            return np.log(model.weights)
    return log_weight_override(weights, model.K, n)


def weight_rows(log_w: np.ndarray, a: int, b: int) -> np.ndarray:
    """The log weights of the rows [a, b): a vector (K,) is the same for all rows."""
    return log_w if log_w.ndim == 1 else log_w[a:b]


def map_chunks(
    function: Callable[[int, int], Any], n: int, chunk_rows: int, n_jobs: int
) -> list[Any]:
    """``function(a, b)`` for the row blocks [a, b) that cover 0..n, in order.

    Each block is computed on its own, so the thread count has no effect on the values.
    The kernels spend their time in NumPy loops that release the interpreter lock, so
    ``n_jobs`` threads run side by side.
    """
    if chunk_rows < 1:
        raise ValueError(f"chunk_rows must be at least 1, got {chunk_rows}")
    bounds = [(a, min(a + chunk_rows, n)) for a in range(0, n, chunk_rows)]
    if n_jobs == 1 or len(bounds) < 2:
        return [function(a, b) for a, b in bounds]
    return Parallel(n_jobs=n_jobs, prefer="threads")(delayed(function)(a, b) for a, b in bounds)


# The first names of the public interface above.
_LengthRays = LengthRays
_EndPointRays = EndPointRays
_rays = ray_kernel
_starts = check_starts
_log_weights = log_mixture_weights
_rows = weight_rows
_map_chunks = map_chunks


def _join(parts: list[np.ndarray]) -> np.ndarray:
    return np.concatenate(parts) if parts else np.empty(0)


def _start_pass(
    rays: LengthRays | EndPointRays,
    s: np.ndarray,
    log_w: np.ndarray,
    n_nodes: int,
    chunk_rows: int,
    n_jobs: int,
) -> np.ndarray:
    """log p(s) for all starts: the closed form, or for CYL the sum over the angle nodes.

    CYL: p(s) = sum_k (2 pi / n) p(s, theta_k) on the equally spaced nodes theta_k.
    """
    if rays.closed_form_start:
        return rays.log_start(s, log_w)
    nodes, weight = theta_nodes(n_nodes)

    def run(a: int, b: int) -> np.ndarray:
        log_scale, density, _ = rays.block(s[a:b], nodes[None, :], None, weight_rows(log_w, a, b))
        with np.errstate(divide="ignore", invalid="ignore"):
            return log_scale + np.log(weight * density.sum(axis=1))

    return _join(map_chunks(run, s.shape[0], chunk_rows, n_jobs))


def _feasible_pass(
    rays: LengthRays | EndPointRays,
    s: np.ndarray,
    log_w: np.ndarray,
    log_start: np.ndarray,
    n_panel: int,
    chunk_rows: int,
    n_jobs: int,
) -> np.ndarray:
    """log G(s) for all starts by the edge-panel rule, given log p(s).

    G(s) = sum_i weights_i Q(s, theta_i, r_max_i) / p(s) on the nodes of
    ``pitch.edge_panel_nodes``. The nodes depend on the start, so each block of rows has
    its own.
    """

    def run(a: int, b: int) -> np.ndarray:
        theta, radii, node_weights = edge_panel_nodes(s[a:b], n_panel)
        log_scale, _, mass = rays.block(
            s[a:b], theta, radii[:, :, None], weight_rows(log_w, a, b), with_density=False
        )
        total = np.einsum("nt,nt->n", node_weights, mass[:, :, 0])
        with np.errstate(divide="ignore", invalid="ignore"):
            if rays.closed_form_start:
                # The scale of the kernel is log p(s) itself.
                return np.log(total)
            return np.log(total) + (log_scale - log_start[a:b])

    return _join(map_chunks(run, s.shape[0], chunk_rows, n_jobs))


# ----- public kernels --------------------------------------------------------------------


def log_prob_s(
    model: Any,
    s: np.ndarray,
    weights: np.ndarray | None = None,
    n_nodes: int = DEFAULT_THETA_NODES,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    n_jobs: int = 1,
) -> np.ndarray:
    """A = log p(s), shape (N,) (SPEC section 6).

    IND, HIER: log sum_j w_j N(s; m_s, S_ss). GMM4: the same with the s block of each
    component. CYL: sum_j w_j integral p_j(s, theta) d theta with the periodic rule on
    ``n_nodes`` angle nodes theta_k = -pi + (k + 1/2) 2 pi / n.

    A start with a NaN or an infinite value raises ``ValueError``.
    """
    s = check_finite_starts(s)
    log_w = log_mixture_weights(model, weights, s.shape[0])
    return _start_pass(ray_kernel(model), s, log_w, n_nodes, chunk_rows, n_jobs)


def ray_mass(
    model: Any,
    s: np.ndarray,
    theta: np.ndarray,
    radii: np.ndarray,
    weights: np.ndarray | None = None,
) -> np.ndarray:
    """Q(s, theta, R) = integral_0^{log R} p(s, ell, theta) d ell, shape (N, T, M).

    ``s`` (N, 2), ``theta`` (T,) for all starts or (N, T), ``radii`` (N, T, M) in metres.
    The mass is 0 for R <= 1 (no length of at least 1 m on the ray).

    IND, CYL, HIER: sum_j w_j p_j(s, theta) [Phi_j(log R) - Phi_j(0)]_+.
    GMM4: sum_j w_j N(s; m_s, C_ss) integral_1^R N(s + r u; m_j(s), C_j) r dr, exact
    along the ray.

    The mass of a zone piece between two radii on one ray is the difference of two
    values. The values are densities in s, not divided by p(s): for a start where p(s)
    underflows (log p(s) below about -700) they are 0. ``ray_kernel`` gives the same
    mass relative to a log scale per start, which does not underflow.

    A start with a NaN or an infinite value raises ``ValueError``.
    """
    s = check_finite_starts(s)
    n = s.shape[0]
    theta = np.asarray(theta, dtype=float)
    radii = np.asarray(radii, dtype=float)
    if theta.ndim == 1:
        theta = theta[None, :]
    elif theta.ndim != 2 or theta.shape[0] != n:
        raise ValueError(f"expected theta (T,) or ({n}, T), got {theta.shape}")
    n_theta = theta.shape[1]
    if radii.ndim != 3 or radii.shape[:2] != (n, n_theta):
        raise ValueError(f"expected radii ({n}, {n_theta}, M), got {radii.shape}")
    rays = ray_kernel(model)
    log_w = log_mixture_weights(model, weights, n)
    shared = theta.shape[0] == 1
    out = np.empty(radii.shape)
    for a in range(0, n, DEFAULT_CHUNK_ROWS):
        b = min(a + DEFAULT_CHUNK_ROWS, n)
        rows = theta if shared else theta[a:b]
        log_scale, _, mass = rays.block(
            s[a:b], rows, radii[a:b], weight_rows(log_w, a, b), with_density=False
        )
        with np.errstate(invalid="ignore", over="ignore"):
            out[a:b] = mass * np.exp(log_scale)[:, None, None]
    return out


def log_H(
    model: Any, s: np.ndarray, theta: np.ndarray, weights: np.ndarray | None = None
) -> np.ndarray:
    """log H(s, theta), the log feasible length mass in the direction of each pass, (N,).

    H = Q(s, theta, R_max(s, theta)) / p(s, theta)
      = sum_j w_j(s, theta) [Phi_j(log R_max) - Phi_j(0)]_+ (SPEC section 6),
    with every term kept as a logarithm. R_max <= 1 gives H = 0 and log H = -inf.
    Not defined for GMM4 (its forecast is not split into direction and length).
    A start with a NaN or an infinite value raises ``ValueError``.
    """
    s = check_finite_starts(s)
    theta = np.asarray(theta, dtype=float)
    if theta.shape != (s.shape[0],):
        raise ValueError(f"expected theta ({s.shape[0]},), got {theta.shape}")
    rays = ray_kernel(model)
    if not isinstance(rays, LengthRays):
        raise NotImplementedError("GMM4 has no H(s, theta): only J, A and F are scored")
    log_w = log_mixture_weights(model, weights, s.shape[0])
    log_density, log_mass = rays.log_block(s, theta, r_max(s, theta), log_w)
    with np.errstate(invalid="ignore"):
        return log_mass - log_density


def log_G(
    model: Any,
    s: np.ndarray,
    weights: np.ndarray | None = None,
    n_panel: int = DEFAULT_PANEL_NODES,
    n_nodes: int = DEFAULT_THETA_NODES,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    n_jobs: int = 1,
) -> np.ndarray:
    """log G(s) = log P(feasible end | s), shape (N,) (SPEC section 6).

    G(s) = integral p(theta | s) H(s, theta) d theta
         = sum_i weights_i Q(s, theta_i, r_max_i) / p(s)
    on the nodes of the edge-panel rule with ``n_panel`` nodes on each of the 8 panels
    (``pitch.edge_panel_nodes``). For CYL, p(s) is the sum over ``n_nodes`` equally
    spaced angle nodes, as in ``log_prob_s``. A start off the pitch gives -inf, and a
    start with a NaN or an infinite value raises ``ValueError``.
    """
    s = check_finite_starts(s)
    rays = ray_kernel(model)
    log_w = log_mixture_weights(model, weights, s.shape[0])
    log_start = _start_pass(rays, s, log_w, n_nodes, chunk_rows, n_jobs)
    return _feasible_pass(rays, s, log_w, log_start, n_panel, chunk_rows, n_jobs)


def _changes(first: np.ndarray, second: np.ndarray) -> tuple[float, float]:
    """Largest and mean absolute difference. Two equal infinite values differ by 0."""
    with np.errstate(invalid="ignore"):
        change = np.where(first == second, 0.0, np.abs(first - second))
    if change.size == 0:
        return 0.0, 0.0
    return float(change.max()), float(change.mean())


def quadrature_check(
    model: Any,
    s: np.ndarray,
    weights: np.ndarray | None = None,
    controls: ScoringControls | None = None,
    n_jobs: int = 1,
    log_g: np.ndarray | None = None,
) -> dict[str, float | int | bool | None]:
    """How much the two quadrature rules of the scores change when their nodes double.

    For the starts ``s`` (N, 2) of a sample:
    ``log_p_s_max_change`` and ``log_p_s_mean_change``: largest and mean absolute change
    of log p(s) between ``theta_nodes`` and twice as many angle nodes. Only CYL has a
    node rule for p(s); for the other families both values are None.
    ``log_G_max_change`` and ``log_G_mean_change``: the same for log G(s) between
    ``panel_nodes`` and twice as many nodes per panel (with the same p(s)).

    A large value means that the rule has not converged for this model, for example a
    model with very concentrated directions: then its scores are not to be trusted.
    A change that is not finite (one value finite, the other not) is returned as it is.

    The verdict, with ``tolerance`` = ``quadrature_check_tolerance`` of the controls:
    ``log_p_s_converged``: the largest change of log p(s) is at most the tolerance (True
    for a closed form). ``log_G_converged``: the same for log G.
    ``n_log_G_above_tolerance``: number of values of ``log_g`` above ``log_g_tolerance``
    (G > 1, which no exact G can be); ``log_g`` are the values to judge, for example
    those of all scored passes, and by default the log G of the starts ``s`` of this
    check. ``log_G_at_most_zero``: that number is 0. ``ok``: all three hold. A change
    that is not finite fails its test.
    """
    controls = ScoringControls() if controls is None else controls
    s = check_finite_starts(s)
    rays = ray_kernel(model)
    log_w = log_mixture_weights(model, weights, s.shape[0])
    rows, nodes, panel = controls.chunk_rows, controls.theta_nodes, controls.panel_nodes
    log_start = _start_pass(rays, s, log_w, nodes, rows, n_jobs)
    if rays.closed_form_start:
        start_max, start_mean = None, None
    else:
        start_max, start_mean = _changes(
            log_start, _start_pass(rays, s, log_w, 2 * nodes, rows, n_jobs)
        )
    log_g_sample = _feasible_pass(rays, s, log_w, log_start, panel, rows, n_jobs)
    g_max, g_mean = _changes(
        log_g_sample, _feasible_pass(rays, s, log_w, log_start, 2 * panel, rows, n_jobs)
    )
    tolerance = controls.quadrature_check_tolerance
    judged = log_g_sample if log_g is None else np.asarray(log_g, dtype=float)
    n_above = int((judged > controls.log_g_tolerance).sum())
    # A NaN or an infinite change fails the comparison.
    start_converged = start_max is None or bool(start_max <= tolerance)
    g_converged = bool(g_max <= tolerance)
    return {
        "n_starts": int(s.shape[0]),
        "log_p_s_max_change": start_max,
        "log_p_s_mean_change": start_mean,
        "log_G_max_change": g_max,
        "log_G_mean_change": g_mean,
        "tolerance": tolerance,
        "n_log_G_above_tolerance": n_above,
        "log_p_s_converged": start_converged,
        "log_G_converged": g_converged,
        "log_G_at_most_zero": n_above == 0,
        "ok": start_converged and g_converged and n_above == 0,
    }


# ----- score table -----------------------------------------------------------------------


def score_passes(
    model: Any,
    z: np.ndarray,
    theta: np.ndarray,
    p_feasible: float | None = None,
    weights: np.ndarray | None = None,
    controls: ScoringControls | None = None,
    n_jobs: int = 1,
) -> dict[str, np.ndarray]:
    """Per-pass scores of SPEC section 6, one array (N,) per column.

    IND, CYL, HIER: the columns of ``SCORE_COLUMNS``,
        J, A, D = log p(s, theta) - A, L = J - log p(s, theta), F = D + L,
        log_H, log_G, J_B = J - log P, A_B = A + log_G - log P,
        D_B = D + log_H - log_G, L_B = L - log_H, F_B = F - log_G, feasible.
    GMM4: the columns of ``GMM4_SCORE_COLUMNS`` only (J, A, F = J - A, log_G, J_B, A_B,
    F_B, feasible). The other columns are absent, not filled.

    ``p_feasible`` is P(F) of the model (see ``p_feasible_mc``). Without it the columns
    J_B and A_B are NaN in every row; the other columns do not need it.

    ``feasible`` (boolean) is the feasible set: start on the pitch, end on the pitch,
    r >= 1 m, with the slack ``feasible_tolerance_m`` of the controls for the end point
    and the length (``pitch.is_feasible``). For a feasible pass the conditioned columns
    are the formulas above. The conditioned model gives probability 0 to every other
    pass, and its columns say so:

    - start off the pitch: A_B = J_B = -inf (no start there), and D_B, L_B, F_B = NaN
      (there is no forecast from a start that cannot occur);
    - start on the pitch, pass not feasible (too short, or the end off the pitch):
      A_B by the formula, J_B = F_B = -inf. If no length is feasible in this direction
      (H(s, theta) = 0): D_B = -inf and L_B = NaN. Else D_B by the formula and
      L_B = -inf.

    The raw columns (J, A, D, L, F, log_H, log_G) are never changed.

    One feasible pass has no finite length part: a pass of exactly 1 m in a direction
    with R_max = 1 exactly (ell = ell_max = 0). The feasible lengths are then the single
    point ell = 0, so H = 0, log_H = -inf, and the formulas give D_B = -inf and
    L_B = +inf (F_B stays finite). Such rows are counted in the non-finite values of
    the summary.

    ``z`` and ``theta`` must be finite, else ``ValueError``. The values of a score can
    still be infinite (a start off the pitch has log_G = -inf), and nothing is clipped
    or dropped: the caller counts the non-finite values (``summarize_scores``).
    """
    controls = ScoringControls() if controls is None else controls
    rays = ray_kernel(model)
    z = np.asarray(z, dtype=float)
    theta = np.asarray(theta, dtype=float)
    if z.ndim != 2 or z.shape[1] != 3 or theta.shape != (z.shape[0],):
        raise ValueError(f"expected z (N, 3) and theta (N,), got {z.shape} and {theta.shape}")
    _require_finite(np.isfinite(z).all(axis=1) & np.isfinite(theta), "passes (z, theta)")
    if p_feasible is None:
        log_p_feasible = np.nan
    elif 0.0 < p_feasible <= 1.0:
        log_p_feasible = math.log(p_feasible)
    else:
        raise ValueError(f"p_feasible must be in (0, 1], got {p_feasible}")
    s = np.ascontiguousarray(z[:, :_DIM_S])
    log_w = log_mixture_weights(model, weights, s.shape[0])
    rows = controls.chunk_rows

    joint = model.log_prob(z, theta, weights)
    start = _start_pass(rays, s, log_w, controls.theta_nodes, rows, n_jobs)
    log_g = _feasible_pass(rays, s, log_w, start, controls.panel_nodes, rows, n_jobs)
    feasible = is_feasible(s, z[:, 2], theta, tolerance=controls.feasible_tolerance_m)
    off_pitch = ~on_pitch(s)
    blocked = ~feasible & ~off_pitch
    with np.errstate(invalid="ignore"):
        joint_b = joint - log_p_feasible
        start_b = start + log_g - log_p_feasible
        if p_feasible is not None:
            joint_b[~feasible] = -np.inf
            start_b[off_pitch] = -np.inf
        if isinstance(model, GMM4):
            forecast = joint - start
            forecast_b = forecast - log_g
            forecast_b[off_pitch] = np.nan
            forecast_b[blocked] = -np.inf
            return {
                "J": joint,
                "A": start,
                "F": forecast,
                "log_G": log_g,
                "J_B": joint_b,
                "A_B": start_b,
                "F_B": forecast_b,
                "feasible": feasible,
            }
        start_direction = model.log_prob_s_theta(s, theta, weights)
        direction = start_direction - start
        length = joint - start_direction
        forecast = direction + length
        log_h = log_H(model, s, theta, weights)
        direction_b = direction + log_h - log_g
        length_b = length - log_h
        forecast_b = forecast - log_g
        no_length = blocked & (log_h == -np.inf)
        direction_b[off_pitch] = np.nan
        length_b[off_pitch] = np.nan
        forecast_b[off_pitch] = np.nan
        forecast_b[blocked] = -np.inf
        direction_b[no_length] = -np.inf
        length_b[no_length] = np.nan
        length_b[blocked & ~no_length] = -np.inf
        return {
            "J": joint,
            "A": start,
            "D": direction,
            "L": length,
            "F": forecast,
            "log_H": log_h,
            "log_G": log_g,
            "J_B": joint_b,
            "A_B": start_b,
            "D_B": direction_b,
            "L_B": length_b,
            "F_B": forecast_b,
            "feasible": feasible,
        }


def summarize_scores(table: Mapping[str, np.ndarray]) -> dict[str, dict[str, float | int]]:
    """Mean and number of non-finite values of each column of a score table.

    The mean is over all rows, so one non-finite value makes it non-finite: a problem
    shows in the mean and its size shows in the count. The mean of the boolean column
    ``feasible`` is the share of feasible passes.
    """
    with np.errstate(invalid="ignore"):
        mean = {name: float(np.mean(values)) for name, values in table.items()}
    non_finite = {name: int((~np.isfinite(values)).sum()) for name, values in table.items()}
    return {"mean": mean, "non_finite": non_finite}


# ----- feasible mass of the model --------------------------------------------------------


def p_feasible_mc(
    model: Any,
    n_samples: int,
    seed: int,
    block: int = ScoringControls.feasible_mc_block,
    n_jobs: int = 1,
) -> tuple[float, float]:
    """Monte Carlo estimate of P(F) and its standard error (SPEC section 6).

    Draws ``n_samples`` passes from the model and counts the feasible ones:
    p = count / n, se = sqrt(p (1 - p) / n). ``seed`` is the master seed. Block i of
    ``block`` draws uses the stream ``p-feasible-mc`` with key i, so the estimate depends
    on the seed, on ``n_samples`` and on ``block``, and not on the thread count.
    """
    if n_samples < 1 or block < 1:
        raise ValueError("n_samples and block must be at least 1")

    def run(index: int, size: int) -> int:
        rng = np.random.default_rng(stream(seed, FEASIBLE_STREAM, index))
        z, theta = model.sample(size, rng)[:2]
        return int(is_feasible(z[:, :_DIM_S], z[:, 2], theta).sum())

    sizes = [min(block, n_samples - a) for a in range(0, n_samples, block)]
    if n_jobs == 1 or len(sizes) < 2:
        counts = [run(index, size) for index, size in enumerate(sizes)]
    else:
        counts = Parallel(n_jobs=n_jobs, prefer="threads")(
            delayed(run)(index, size) for index, size in enumerate(sizes)
        )
    p = sum(counts) / n_samples
    return p, math.sqrt(p * (1.0 - p) / n_samples)


def p_feasible_grid(
    model: Any,
    cell: float = 1.0,
    n_panel: int = DEFAULT_PANEL_NODES,
    n_nodes: int = DEFAULT_THETA_NODES,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    n_jobs: int = 1,
) -> float:
    """P(F) = integral over the pitch of p(s) G(s) ds, by the midpoint rule on a grid.

    The grid has cells of about ``cell`` metres (the number of cells per axis is rounded
    up). This is the cross-check of the Monte Carlo estimate. ``cell`` must be finite and
    positive, else ``ValueError``.
    """
    if not (math.isfinite(cell) and cell > 0.0):
        raise ValueError(f"cell must be finite and positive, got {cell}")
    n_x = math.ceil(PITCH_LENGTH / cell)
    n_y = math.ceil(PITCH_WIDTH / cell)
    x = (np.arange(n_x) + 0.5) * (PITCH_LENGTH / n_x)
    y = (np.arange(n_y) + 0.5) * (PITCH_WIDTH / n_y)
    s = check_finite_starts(np.stack(np.meshgrid(x, y, indexing="ij"), axis=-1).reshape(-1, 2))
    rays = ray_kernel(model)
    log_w = log_mixture_weights(model, None, s.shape[0])
    log_start = _start_pass(rays, s, log_w, n_nodes, chunk_rows, n_jobs)
    log_g = _feasible_pass(rays, s, log_w, log_start, n_panel, chunk_rows, n_jobs)
    area = (PITCH_LENGTH / n_x) * (PITCH_WIDTH / n_y)
    return float(area * np.exp(log_start + log_g).sum())


def leak_metrics(p_feasible: float, log_g: np.ndarray) -> dict[str, float]:
    """Leak metrics of SPEC section 6: mass that the model puts outside the feasible set.

    ``leak_total`` = 1 - P(F). ``leak_given_start`` = mean over the passes of 1 - G(s).
    """
    with np.errstate(invalid="ignore"):
        given_start = float(np.mean(-np.expm1(np.asarray(log_g, dtype=float))))
    return {"leak_total": 1.0 - p_feasible, "leak_given_start": given_start}
