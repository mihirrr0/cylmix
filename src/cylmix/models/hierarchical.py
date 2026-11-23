"""The hierarchical mixture family and its two fits, HIERF and HIERI.

One parent j is a Gaussian on z and a local von Mises mixture on the direction
(thesis section 3.4, eq. 3.15):

    p(z, theta) = sum_j pi_j N(z; m_j, S_j) sum_{k=1..L} pi_jk vM(theta; mu_jk, kappa_jk).

z and theta are independent inside a parent, and the L direction components (children)
belong to their parent alone. HIERF and HIERI are two ways to fit this one density:

- HIERF: EM for the joint likelihood (thesis Algorithm 6).
- HIERI: the isolated two-stage fit (thesis eq. 3.21). Stage 1 fits the Gaussian mixture
  on z alone. Stage 2 fits the von Mises mixture of each parent with the stage-1
  responsibilities held fixed.

Conventions as for the other families: ``z`` (N, 3) = (s_x, s_y, ell), ``theta`` (N,) in
radians, densities with respect to Lebesgue measure times arc length. A component is a
parent, and its log-density includes the child mixture but not the parent weight.
"""

import json
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from typing import Any, ClassVar, Self

import numpy as np
from scipy.special import ive

from cylmix.distributions import LOG_2PI, cholesky_whitening, log_weight_override
from cylmix.em import (
    CHILD_REINITIALIZATION,
    CHILD_WEIGHT_FLOOR,
    CHUNK_ROWS,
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
    MStepResult,
    NumericalFailure,
    Stats,
    chunk_bounds,
    component_mass,
    floor_eigenvalues,
    project_weights,
    run_em,
    von_mises_update,
)
from cylmix.models.cylindrical import _DIM_S, _design, _logsumexp
from cylmix.params import DIM_CIRCULAR_EMBEDDING, DIM_LINEAR, n_params

# Direction components per parent. The same value as ``hier_children`` in the budget
# config (a test compares the two).
DEFAULT_CHILDREN = 3

FIT_METHODS: tuple[str, ...] = ("HIERF", "HIERI")

# What one EM run updates: everything (HIERF), the parents alone (stage 1 of HIERI) or the
# children alone (stage 2 of HIERI).
JOINT = "joint"
STAGE_1 = "stage1"
STAGE_2 = "stage2"

# Columns of the design row f = (1, u(theta), z).
_P = 1 + DIM_CIRCULAR_EMBEDDING + DIM_LINEAR
_Z = slice(1 + DIM_CIRCULAR_EMBEDDING, _P)
# Columns (1, u): all that a von Mises log-density reads.
_N_CIRCULAR = 1 + DIM_CIRCULAR_EMBEDDING
# g = (1, z): the Gaussian M-step reads the products g_a g_b, a <= b.
_G = 1 + DIM_LINEAR
_PAIRS_G = np.triu_indices(_G)
_G_COLUMNS = np.array([0, *range(_Z.start, _Z.stop)])
_PRODUCT_A = _G_COLUMNS[_PAIRS_G[0]]
_PRODUCT_B = _G_COLUMNS[_PAIRS_G[1]]


def _wrap(angle: np.ndarray) -> np.ndarray:
    """The same direction in [-pi, pi]."""
    return np.arctan2(np.sin(angle), np.cos(angle))


class HIER:
    """Mixture sum_j pi_j N(z; m_j, S_j) sum_k pi_jk vM(theta; mu_jk, kappa_jk).

    Shapes: ``weights`` (K,), ``mean`` (K, 3), ``cov`` (K, 3, 3), ``child_weights`` (K, L),
    ``mu`` (K, L), ``kappa`` (K, L). Each row of ``child_weights`` sums to 1. Any L >= 1 is
    allowed, and L = 1 is the independent family IND.

    ``fit_method`` records how the parameters were estimated: ``"HIERF"``, ``"HIERI"`` or
    None for a model that was not fitted. It does not change the density.
    """

    family: ClassVar[str] = "HIER"

    def __init__(
        self,
        weights: np.ndarray,
        mean: np.ndarray,
        cov: np.ndarray,
        child_weights: np.ndarray,
        mu: np.ndarray,
        kappa: np.ndarray,
        fit_method: str | None = None,
    ) -> None:
        self.weights = np.array(weights, dtype=float)
        self.mean = np.array(mean, dtype=float)
        self.cov = np.array(cov, dtype=float)
        self.child_weights = np.array(child_weights, dtype=float)
        self.mu = np.array(mu, dtype=float)
        self.kappa = np.array(kappa, dtype=float)
        if fit_method is not None and fit_method not in FIT_METHODS:
            raise ValueError(f"fit_method is {fit_method!r}, expected None or one of {FIT_METHODS}")
        self.fit_method = fit_method
        if self.weights.ndim != 1 or self.child_weights.ndim != 2:
            raise ValueError("weights must have shape (K,) and child_weights shape (K, L)")
        k = self.weights.shape[0]
        n_children = self.child_weights.shape[1]
        d = DIM_LINEAR
        expected = {
            "weights": (k,),
            "mean": (k, d),
            "cov": (k, d, d),
            "child_weights": (k, n_children),
            "mu": (k, n_children),
            "kappa": (k, n_children),
        }
        for name, shape in expected.items():
            value = getattr(self, name)
            if value.shape != shape:
                raise ValueError(f"{name} has shape {value.shape}, expected {shape}")
            if not np.all(np.isfinite(value)):
                raise ValueError(f"{name} is not finite")
            value.setflags(write=False)
        if k < 1 or np.any(self.weights < 0.0) or abs(self.weights.sum() - 1.0) > 1e-9:
            raise ValueError("weights must be non-negative and sum to 1")
        if (
            n_children < 1
            or np.any(self.child_weights < 0.0)
            or np.any(np.abs(self.child_weights.sum(axis=1) - 1.0) > 1e-9)
        ):
            raise ValueError("each row of child_weights must be non-negative and sum to 1")
        if np.any(self.kappa < 0.0):
            raise ValueError("kappa must be non-negative")
        self._build_kernel()

    def _build_kernel(self) -> None:
        """Coefficients that give all log-densities of a block of rows from one product.

        With L_j the Cholesky factor of S_j and the design row f = (1, u, z):
            y_j = L_j^-1 (z - m_j)                                  (linear in f)
            log N_j = -0.5 |y_j|^2 - (d / 2) log(2 pi) - sum_i log L_j,ii
            log(pi_jk vM_jk) = kappa_jk u(mu_jk)^T u - kappa_jk + c_jk,
            c_jk = log pi_jk - log(2 pi) - log ive(0, kappa_jk),
        where ive(0, kappa) = I0(kappa) exp(-kappa).

        L_j^-1 is lower triangular, so the first two entries of y_j are the whitened
        residual of s alone: the same coefficients give log N(s; m_s, S_ss).
        """
        k, n_children, d = self.K, self.L, DIM_LINEAR
        chol, inverse = cholesky_whitening(self.cov)
        self._chol = chol
        whiten = np.zeros((k, d, _P))
        whiten[:, :, 0] = -np.einsum("kij,kj->ki", inverse, self.mean)
        whiten[:, :, _Z] = inverse
        circular = np.empty((k, n_children, _N_CIRCULAR))
        circular[:, :, 0] = -self.kappa
        circular[:, :, 1] = self.kappa * np.cos(self.mu)
        circular[:, :, 2] = self.kappa * np.sin(self.mu)
        log_diag = np.log(np.diagonal(chol, axis1=1, axis2=2))

        # Row i K + j of the Gaussian coefficients gives entry i of y_j. Blocks of K rows
        # keep every later operation on contiguous memory. The child coefficients run
        # parent by parent (row j L + k) and read the columns (1, u) alone.
        by_entry = np.swapaxes(whiten, 0, 1)
        self._coef = by_entry.reshape(d * k, _P).copy()
        self._const = -0.5 * d * LOG_2PI - log_diag.sum(axis=1)
        keep = _N_CIRCULAR + _DIM_S
        self._coef_s = by_entry[:_DIM_S, :, :keep].reshape(_DIM_S * k, keep)
        self._const_s = -0.5 * _DIM_S * LOG_2PI - log_diag[:, :_DIM_S].sum(axis=1)
        self._coef_child = circular.reshape(k * n_children, _N_CIRCULAR)
        with np.errstate(divide="ignore"):
            self._child_const = np.log(self.child_weights) - LOG_2PI - np.log(ive(0, self.kappa))
            self._log_weights = np.log(self.weights)

    @property
    def K(self) -> int:
        """Number of parents."""
        return self.weights.shape[0]

    @property
    def L(self) -> int:
        """Number of direction components per parent."""
        return self.child_weights.shape[1]

    @property
    def n_params(self) -> int:
        """Free parameters q = (K - 1) + K (3 + 6 + (L - 1) + 2 L), the same for both fits."""
        return n_params("HIERF", self.K, self.L)

    # ----- one block of rows ---------------------------------------------------------

    def _block_gauss(self, x: np.ndarray, coef: np.ndarray, const: np.ndarray) -> np.ndarray:
        """log N_j of one block of design rows, shape (K, n) (one row per parent)."""
        k = self.K
        n_white = coef.shape[0]
        white = coef @ x.T
        # A point that is absurdly far from a parent overflows to log N_j = -inf.
        with np.errstate(over="ignore"):
            np.multiply(white, white, out=white)
        quad = white[:k] + white[k : 2 * k]
        for start in range(2 * k, n_white, k):
            quad += white[start : start + k]
        quad *= -0.5
        quad += const[:, None]
        return quad

    def _block_children(self, x: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Child mixtures of one block of design rows.

        Returns ``within`` (K, L, n), the responsibility of child k inside parent j,
        pi_jk vM_jk / sum_k' pi_jk' vM_jk' (thesis eq. 3.18), and ``log_mix`` (K, n), the
        log of the denominator, log sum_k pi_jk vM_jk(theta).
        """
        k, n_children = self.K, self.L
        within = (self._coef_child @ x[:, :_N_CIRCULAR].T).reshape(k, n_children, x.shape[0])
        within += self._child_const[:, :, None]
        top = within.max(axis=1)
        within -= top[:, None, :]
        np.exp(within, out=within)
        total = within.sum(axis=1)
        within /= total[:, None, :]
        np.log(total, out=total)
        total += top
        return within, total

    def _block_log_prob(self, x: np.ndarray, coef: np.ndarray, const: np.ndarray) -> np.ndarray:
        """log p_j = log N_j + log sum_k pi_jk vM_jk of one block of rows, shape (K, n)."""
        out = self._block_gauss(x, coef, const)
        out += self._block_children(x)[1]
        return out

    # ----- log-densities -------------------------------------------------------------

    def _log_weight_override(self, weights: np.ndarray | None, n: int) -> np.ndarray:
        """log of the weights used in place of pi: None, a vector (K,) or a matrix (N, K).

        An override must be finite, non-negative and sum to 1 along the last axis within
        1e-8, else ``ValueError``.
        """
        if weights is None:
            return self._log_weights
        return log_weight_override(weights, self.K, n)

    def _components(self, x: np.ndarray, coef: np.ndarray, const: np.ndarray) -> np.ndarray:
        out = np.empty((x.shape[0], self.K))
        for a, b in chunk_bounds(x.shape[0]):
            out[a:b] = self._block_log_prob(x[a:b], coef, const).T
        return out

    def _mixture(
        self, x: np.ndarray, coef: np.ndarray, const: np.ndarray, weights: np.ndarray | None
    ) -> np.ndarray:
        log_w = self._log_weight_override(weights, x.shape[0])
        out = np.empty(x.shape[0])
        for a, b in chunk_bounds(x.shape[0]):
            block = self._block_log_prob(x[a:b], coef, const)
            block += log_w[:, None] if log_w.ndim == 1 else log_w[a:b].T
            out[a:b] = _logsumexp(block, axis=0)
        return out

    def component_log_prob(self, z: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """log p_j(z, theta) = log N(z; m_j, S_j) + log sum_k pi_jk vM(theta; mu_jk, kappa_jk).

        Shape (N, K). The parent weight is not included.
        """
        return self._components(_design(z, theta, DIM_LINEAR), self._coef, self._const)

    def log_prob(
        self, z: np.ndarray, theta: np.ndarray, weights: np.ndarray | None = None
    ) -> np.ndarray:
        """log p(z, theta) = log sum_j w_j p_j(z, theta), shape (N,).

        ``weights`` replaces the parent weights pi: a vector (K,) or one row per
        observation (N, K). It must be finite, non-negative and sum to 1 along the last
        axis within 1e-8. The child weights are never replaced.
        """
        return self._mixture(_design(z, theta, DIM_LINEAR), self._coef, self._const, weights)

    def responsibilities(
        self, z: np.ndarray, theta: np.ndarray, weights: np.ndarray | None = None
    ) -> np.ndarray:
        """Parent responsibilities r_nj = w_j p_j / sum_i w_i p_i (thesis eq. 3.17), (N, K)."""
        log_w = self._log_weight_override(weights, np.shape(theta)[0])
        out = self.component_log_prob(z, theta)
        out += log_w
        out -= _logsumexp(out, axis=1)[:, None]
        return np.exp(out, out=out)

    def leaf_responsibilities(
        self, z: np.ndarray, theta: np.ndarray, weights: np.ndarray | None = None
    ) -> np.ndarray:
        """Joint responsibilities of parent j and child k, shape (N, K, L).

        tau_njk = r_nj pi_jk vM_jk(theta_n) / sum_k' pi_jk' vM_jk'(theta_n). Summing over k
        gives the parent responsibilities.
        """
        x = _design(z, theta, DIM_LINEAR)
        out = self.responsibilities(z, theta, weights)[:, :, None] * np.ones((1, 1, self.L))
        for a, b in chunk_bounds(x.shape[0]):
            out[a:b] *= self._block_children(x[a:b])[0].transpose(2, 0, 1)
        return out

    def component_log_prob_s_theta(self, s: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """log p_j(s, theta) with ell integrated out, shape (N, K).

        p_j(s, theta) = N(s; m_s, S_ss) sum_k pi_jk vM_jk(theta): the Gaussian of z keeps
        only its s block.
        """
        return self._components(_design(s, theta, _DIM_S), self._coef_s, self._const_s)

    def log_prob_s_theta(
        self, s: np.ndarray, theta: np.ndarray, weights: np.ndarray | None = None
    ) -> np.ndarray:
        """log p(s, theta) = log sum_j w_j p_j(s, theta), shape (N,)."""
        return self._mixture(_design(s, theta, _DIM_S), self._coef_s, self._const_s, weights)

    def cond_ell_params(self, s: np.ndarray, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Mean (N, K) and variance (K,) of ell given s and theta in each parent.

        mean = m_l + S_ls S_ss^-1 (s - m_s), variance = S_ll - S_ls S_ss^-1 S_sl. Inside a
        parent ell does not depend on theta. ``theta`` is an argument so that all families
        share one signature.
        """
        x = _design(s, theta, _DIM_S)
        i = _DIM_S
        # gain_j = S_ls S_ss^-1 (S_ss is symmetric, so one solve per parent is enough).
        gain = np.linalg.solve(self.cov[:, :i, :i], self.cov[:, :i, i, None])[:, :, 0]
        variance = self.cov[:, i, i] - np.einsum("kj,kj->k", gain, self.cov[:, :i, i])
        coef = np.zeros((self.K, x.shape[1]))
        coef[:, 0] = self.mean[:, i] - np.einsum("kj,kj->k", gain, self.mean[:, :i])
        coef[:, _N_CIRCULAR:] = gain
        return x @ coef.T, variance

    # ----- sampling ------------------------------------------------------------------

    def sample(
        self, n: int, rng: np.random.Generator, return_children: bool = False
    ) -> tuple[np.ndarray, ...]:
        """Draw n points. Returns ``z`` (n, 3), ``theta`` (n,) in [-pi, pi] and the parent labels.

        parent j ~ pi, child k ~ pi_j., theta ~ vM(mu_jk, kappa_jk), z = m_j + L_j e with
        e ~ N(0, I) and S_j = L_j L_j^T. With ``return_children`` the child labels are a
        fourth output.
        """
        labels = rng.choice(self.K, size=n, p=self.weights)
        # Inverse-cdf draw of the child inside each parent.
        cumulative = np.cumsum(self.child_weights, axis=1)
        children = (rng.random(n)[:, None] >= cumulative[labels]).sum(axis=1)
        children = np.minimum(children, self.L - 1)
        theta = rng.vonmises(self.mu[labels, children], self.kappa[labels, children])
        noise = rng.standard_normal((n, DIM_LINEAR))
        z = self.mean[labels] + np.einsum("nij,nj->ni", self._chol[labels], noise)
        if return_children:
            return z, theta, labels, children
        return z, theta, labels

    # ----- storage -------------------------------------------------------------------

    def _fields(self) -> dict[str, np.ndarray]:
        names = ("weights", "mean", "cov", "child_weights", "mu", "kappa")
        return {name: getattr(self, name) for name in names}

    def with_fit_method(self, fit_method: str | None) -> Self:
        """The same parameters with another record of how they were estimated."""
        return type(self)(**self._fields(), fit_method=fit_method)

    def to_json(self) -> str:
        """Plain JSON text. Floats are written with their shortest exact representation."""
        payload = {
            "family": self.family,
            "fit_method": self.fit_method,
            "n_components": self.K,
            "n_children": self.L,
            "parameters": {name: value.tolist() for name, value in self._fields().items()},
        }
        return json.dumps(payload, indent=1)

    @classmethod
    def from_json(cls, text: str) -> Self:
        """Rebuild a model from ``to_json`` text. The parameters come back bit for bit.

        A text whose family is ``HIERF`` or ``HIERI`` is read too, with that fit method.
        """
        payload = json.loads(text)
        family = payload["family"]
        if family != cls.family and family not in FIT_METHODS:
            raise ValueError(f"JSON holds family {family!r}, expected {cls.family!r}")
        fit_method = payload.get("fit_method", family if family in FIT_METHODS else None)
        parameters = {name: np.array(value) for name, value in payload["parameters"].items()}
        return cls(**parameters, fit_method=fit_method)


def reseeded_child_kappa(n_children: int, kappa_min: float, kappa_max: float) -> float:
    """Concentration of each child of a re-seeded parent.

    A re-seeded parent has no direction data yet, so its directions are taken as uniform
    and its L children as L equal arcs of the circle, which is what the k-means start of
    the children gives for uniform directions. The von Mises fit of an arc of width
    2 pi / L has the mean resultant length R = sin(pi / L) / (pi / L), so
    kappa = A^-1(R), bounded to [kappa_min, kappa_max].

    For L = 1 this is R = 0 and kappa_min, the seed rule of the thesis. For L > 1 the
    thesis rule would give L identical uniform children. Identical children get identical
    responsibilities and so identical updates: they would stay identical in every later
    EM iteration, and the parent would stay a single von Mises component. So the children
    get spread directions (see the M-step) and this moderate concentration. This is a
    choice of this project.
    """
    half_width = np.pi / n_children
    resultant = np.array([np.sin(half_width) / half_width, 0.0])
    _, kappa, _ = von_mises_update(resultant, np.array(1.0), None, kappa_min, kappa_max)
    return float(kappa)


@dataclass(frozen=True)
class HierFamily:
    """EM plug-in of the hierarchical family: one EM run of a HIERF or HIERI fit.

    ``stage`` says what the run updates:

    - ``joint``: thesis Algorithm 6. Parent responsibilities r_nj from both blocks
      (eq. 3.17), leaf responsibilities tau_njk = r_nj r_njk, all parameters updated. The
      objective is the joint log-likelihood.
    - ``stage1``: EM for the Gaussian mixture sum_j pi_j N(z; m_j, S_j) alone. The
      children are carried along unchanged.
    - ``stage2``: the parents are frozen. With a_nj = pi_j N_j(z_n) / sum_i pi_i N_i(z_n)
      (eq. 3.21), EM for sum_j sum_n a_nj log sum_k pi_jk vM_jk(theta_n), with leaf
      responsibilities a_nj r_njk. The objective is this sum divided by N. The K local
      mixtures share no parameter, so each of them follows its own exact EM, and the
      objective of each never decreases. Difference from the thesis: the thesis stops
      each local mixture on its own. Here one pooled stop rule on the sum over all
      parents ends all of them together, so a parent with little mass can stop before its
      own objective has settled.

    The statistics are ``parent`` (K, 10), the sums of r_nj g_a g_b over the pairs a <= b
    of g = (1, z), and ``child`` (K L, 3), the sums of tau_njk (1, cos theta, sin theta).
    """

    method: str
    n_children: int = DEFAULT_CHILDREN
    stage: str = JOINT

    def __post_init__(self) -> None:
        if self.method not in FIT_METHODS:
            raise ValueError(f"unknown fit method {self.method!r}, expected one of {FIT_METHODS}")
        if self.stage not in (JOINT, STAGE_1, STAGE_2):
            raise ValueError(f"unknown stage {self.stage!r}")
        if self.n_children < 1:
            raise ValueError(f"n_children must be at least 1, got {self.n_children}")

    @property
    def name(self) -> str:
        """Name in the fit report: the fit method, with the stage for a part of a fit."""
        return self.method if self.stage == JOINT else f"{self.method}-{self.stage}"

    def prepare(self, z: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """Design matrix (N, 6) with rows (1, cos theta, sin theta, z)."""
        return _design(z, theta, DIM_LINEAR)

    def _parent_stats(self, x: np.ndarray, resp: np.ndarray) -> np.ndarray:
        """sum_n r_nj g_na g_nb for parent-major responsibilities (K, n)."""
        return resp @ (x[:, _PRODUCT_A] * x[:, _PRODUCT_B])

    def statistics(self, x: np.ndarray, resp: np.ndarray) -> Stats:
        """Statistics for given leaf responsibilities (n, K L), parent by parent.

        Column j L + k holds tau_njk. The parent responsibility is the sum over k.
        """
        leaf = np.ascontiguousarray(resp.T)
        n_parents = leaf.shape[0] // self.n_children
        parent = leaf.reshape(n_parents, self.n_children, x.shape[0]).sum(axis=1)
        return {
            "parent": self._parent_stats(x, parent),
            "child": leaf @ x[:, :_N_CIRCULAR],
        }

    def e_step(self, model: HIER, x: np.ndarray) -> tuple[np.ndarray, Stats]:
        """Objective per row and the statistics of the responsibilities of this stage."""
        if self.n_children != model.L:
            raise ValueError(f"the model has {model.L} children, expected {self.n_children}")
        resp = model._block_gauss(x, model._coef, model._const)
        resp += model._log_weights[:, None]
        if self.stage != STAGE_1:
            within, log_mix = model._block_children(x)
        if self.stage == JOINT:
            resp += log_mix
        # A row without any finite term becomes NaN here. The loop then ends the fit as a
        # numerical failure.
        with np.errstate(invalid="ignore", divide="ignore"):
            top = resp.max(axis=0)
            resp -= top
            np.exp(resp, out=resp)
            total = resp.sum(axis=0)
            resp /= total
            objective = np.log(total) + top
            if self.stage == STAGE_2:
                objective = np.einsum("jn,jn->n", resp, log_mix)
        stats: Stats = {}
        if self.stage != STAGE_2:
            stats["parent"] = self._parent_stats(x, resp)
        if self.stage != STAGE_1:
            within *= resp[:, None, :]
            leaf = within.reshape(model.K * model.L, x.shape[0])
            stats["child"] = leaf @ x[:, :_N_CIRCULAR]
        return objective, stats

    def m_step(self, stats: Stats, context: MStepContext, previous: HIER | None) -> MStepResult:
        """Stabilized exact M-step of the stage.

        Parents (not in stage 2): pi_j = N_j / N projected on the floored simplex,
        m_j = weighted mean, S_j = Floor(weighted covariance), with N_j = sum_n r_nj.
        Children (not in stage 1): with N_jk = sum_n tau_njk, pi_jk = N_jk / sum_k N_jk
        projected on the floored simplex of the parent, and the bounded von Mises update
        from the resultant sum_n tau_njk u_n. A zero resultant keeps the previous mean
        direction and takes kappa_min.

        Safeguards. A parent with non-finite statistics or N_j below the minimum size has
        failed. It is re-seeded at an observation with the lowest objective: m_j = z_n,
        S_j = floored full-sample covariance. All its children are re-seeded with it:
        weights 1 / L, mean directions theta_n + 2 pi k / L, and the concentration of
        ``reseeded_child_kappa``. A child of a healthy parent is re-seeded only if its
        statistics are non-finite or N_jk is not positive (a lost child):
        mu_jk = theta_n of the next such observation, and kappa_min. Every re-seeded
        parent and every lost child counts as one re-initialization.

        Differences from the thesis:

        - Failure test of a parent. Its size is the mass N_j = sum_n r_nj, compared with
          the minimum size of this project. The thesis tests the effective sample size
          (sum_n r_nj)^2 / sum_n r_nj^2 (eq. 3.10). N_j is never larger than that value,
          so this is the stricter test.
        - Children have no minimum size. A child with a small positive mass keeps its
          fit, so it can shrink onto a few points until kappa reaches its upper bound.
          The report then lists the kappa clip.
        - Mass of a re-seeded parent. The thesis keeps the old mass N_j / N. Here the
          parent gets 1 / K, the mass of an average parent, and then all K masses are
          divided by their sum. So the other parents do not keep N_j / N exactly, and
          the re-seeded one ends below 1 / K: with K = 3, the masses
          (0.8333, 0.1500, 1/3) become (0.6329, 0.1139, 0.2532). A lost child gets the
          mass 1 / L in the same way, before the L child masses of its parent are
          divided by their sum.
        - Children of a re-seeded parent. The seed rule of the thesis (the direction of
          the seed, kappa_min) would give L identical children, and identical children
          stay identical in EM. So they get directions spread over the circle and a
          moderate concentration, see ``reseeded_child_kappa``.
        - Seed of a lost child. It is the next worst observation of the whole sample,
          after those used for failed parents. It is not chosen inside its parent.

        A new model with a parameter that is not finite raises ``NumericalFailure``.
        """
        controls = context.controls
        n_children = self.n_children
        safeguards: set[str] = set()
        if previous is None and self.stage != JOINT:
            raise ValueError(f"{self.name} needs a model to start from")

        if self.stage == STAGE_2:
            n_parents = previous.K
            weights, mean, cov = previous.weights, previous.mean, previous.cov
            failed = np.zeros(n_parents, dtype=bool)
        else:
            raw = np.asarray(stats["parent"], dtype=float)
            n_parents = raw.shape[0]
            moments = np.zeros((n_parents, _G, _G))
            moments[:, _PAIRS_G[0], _PAIRS_G[1]] = raw
            moments[:, _PAIRS_G[1], _PAIRS_G[0]] = raw
            n_j = moments[:, 0, 0].copy()
            with np.errstate(invalid="ignore"):
                failed = (
                    ~np.isfinite(raw).all(axis=1)
                    | ~(n_j > 0.0)
                    | (n_j < controls.min_effective_size)
                )
            # Failed parents get harmless statistics here and are overwritten below.
            moments[failed] = np.eye(_G)
            size = moments[:, 0, 0]
            mean = moments[:, 0, 1:] / size[:, None]
            scatter = moments[:, 1:, 1:] - size[:, None, None] * mean[:, :, None] * mean[:, None, :]
            cov, floored = floor_eigenvalues(
                scatter / size[:, None, None], controls.covariance_eigenvalue_floor
            )
            if (floored & ~failed).any():
                safeguards.add(COVARIANCE_FLOOR)

        if self.stage == STAGE_1:
            child_weights = previous.child_weights.copy()
            mu, kappa = previous.mu.copy(), previous.kappa.copy()
            lost = np.zeros((n_parents, n_children), dtype=bool)
        else:
            child = np.asarray(stats["child"], dtype=float).reshape(n_parents, n_children, 3)
            n_jk = child[:, :, 0]
            with np.errstate(invalid="ignore"):
                usable = np.isfinite(child).all(axis=2) & (n_jk > 0.0) & ~failed[:, None]
            # Children of a failed parent are re-seeded with the parent, not one by one.
            lost = ~usable & ~failed[:, None]
            if self.stage == STAGE_2 and not usable.any(axis=1).all():
                raise NumericalFailure("a frozen parent has no mass for its children")
            mu, kappa, clipped = von_mises_update(
                np.where(usable[:, :, None], child[:, :, 1:], 0.0),
                np.where(usable, n_jk, 1.0),
                None if previous is None else previous.mu,
                controls.kappa_min,
                controls.kappa_max,
            )
            if (clipped & usable).any():
                safeguards.add(KAPPA_CLIP)
            child_weights = np.full((n_parents, n_children), 1.0 / n_children)
            for j in np.flatnonzero(~failed):
                mass = component_mass(n_jk[j], lost[j], n_jk[j][usable[j]].sum())
                child_weights[j], active = project_weights(mass, controls.weight_floor)
                if active:
                    safeguards.add(CHILD_WEIGHT_FLOOR)

        n_failed = int(failed.sum())
        n_lost = int(lost.sum())
        if n_failed or n_lost:
            z_seed, theta_seed = context.worst_points(n_failed + n_lost)
            if n_failed:
                mean[failed] = z_seed[:n_failed]
                cov[failed] = context.global_cov
                turn = 2.0 * np.pi * np.arange(n_children) / n_children
                mu[failed] = _wrap(theta_seed[:n_failed, None] + turn)
                kappa[failed] = reseeded_child_kappa(
                    n_children, controls.kappa_min, controls.kappa_max
                )
                child_weights[failed] = 1.0 / n_children
                safeguards.add(REINITIALIZATION)
            if n_lost:
                # Boolean indexing runs parent by parent, the order of the seeds.
                mu[lost] = _wrap(theta_seed[n_failed:])
                kappa[lost] = controls.kappa_min
                safeguards.add(CHILD_REINITIALIZATION)

        if self.stage != STAGE_2:
            mass = component_mass(n_j, failed, context.n_points)
            weights, weight_floor_active = project_weights(mass, controls.weight_floor)
            if weight_floor_active:
                safeguards.add(WEIGHT_FLOOR)

        try:
            model = HIER(weights, mean, cov, child_weights, mu, kappa, fit_method=self.method)
        except ValueError as error:
            # The constructor rejects parameters that are not finite or not admissible.
            raise NumericalFailure(f"the M-step gave no admissible model: {error}") from error
        return MStepResult(
            model=model,
            safeguards=frozenset(safeguards),
            n_reinitialized=n_failed + n_lost,
        )


def _combined_status(reports: Iterable[FitReport]) -> str:
    """Status of a fit made of several runs: the worst status of its runs."""
    statuses = {report.status for report in reports}
    for status in (NUMERICAL_FAILURE, MAX_ITERATIONS):
        if status in statuses:
            return status
    return CONVERGED


@dataclass(frozen=True)
class IsolatedHierFamily:
    """The isolated two-stage fit HIERI (thesis eq. 3.21).

    Stage 1 is EM for the Gaussian mixture on z alone, started at the parents of the
    given model. Stage 2 holds the parents and their responsibilities
    a_nj = pi_j N_j(z_n) / sum_i pi_i N_i(z_n) fixed and runs EM for the K local von Mises
    mixtures, started at the children of the given model (those of a parent that stage 1
    re-seeded are re-seeded with it). Each stage is one run of the EM loop with the same
    controls: its own stop rule, iteration limit and re-initialization budget. So a limit
    of 20 iterations means at most 20 in each stage, and a budget of 100
    re-initializations means at most 100 in each stage.

    Difference from the thesis: stage 2 uses one pooled stop rule for all parents (the
    change of the sum of their objectives). The thesis stops the local mixture of each
    parent on its own.

    The first model from a hard partition is the same as for HIERF, so both fits can start
    from the same model.
    """

    n_children: int = DEFAULT_CHILDREN
    name: ClassVar[str] = "HIERI"

    def _stage(self, stage: str) -> HierFamily:
        return HierFamily(self.name, self.n_children, stage)

    def prepare(self, z: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """Design matrix (N, 6) with rows (1, cos theta, sin theta, z)."""
        return self._stage(JOINT).prepare(z, theta)

    def statistics(self, x: np.ndarray, resp: np.ndarray) -> Stats:
        """Statistics for given leaf responsibilities (n, K L), as for HIERF."""
        return self._stage(JOINT).statistics(x, resp)

    def m_step(self, stats: Stats, context: MStepContext, previous: HIER | None) -> MStepResult:
        """M-step of all parameters for given leaf responsibilities (builds the first model)."""
        return self._stage(JOINT).m_step(stats, context, previous)

    def e_step(self, model: HIER, x: np.ndarray) -> tuple[np.ndarray, Stats]:
        """Not defined: the two stages have different E-steps. Use ``run``."""
        raise TypeError("HIERI is fitted in two stages: call run, not the EM loop")

    def run(
        self,
        model: HIER,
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
    ) -> tuple[HIER, FitReport]:
        """Run stage 1 and stage 2 from ``model`` and return the final model with its report.

        The report holds the worst of the two statuses and the totals of both stages:

        - ``iterations``: the updates of stage 1 plus the updates of stage 2.
        - ``best_iteration``: the best iteration of stage 1 plus the best iteration of
          stage 2. This is the number of updates on the way to the returned model. It is
          not an index in ``trace``, which holds one value.
        - ``n_reinitializations`` and ``safeguards``: the counts and safeguards of both
          stages. ``safeguards_final``: those of the last update of each stage.
        - ``log_likelihood``: the mean joint log-likelihood log p(z, theta) of the
          returned model, so it can be compared with a HIERF fit.

        ``stages`` holds the report of each stage with its own objective: the
        log-likelihood of z alone, then the weighted direction objective. Stage 2 is not
        run if stage 1 ends as a numerical failure.

        Budget rule. Each stage is one run with its own budget of
        ``max_reinitializations``. The initial arguments describe the update that built
        ``model`` and count for stage 1. The count and the safeguards of stage 1 go to
        the report of stage 2 as its history (``n_prior_reinitializations``,
        ``prior_safeguards``), so a stage 2 after a re-seeded stage 1 is flagged. The
        prior arguments describe runs before this fit. They are copied to the report and
        count for no budget.
        """
        common = {"seed": seed, "n_jobs": n_jobs, "chunk_rows": chunk_rows}
        prior_safeguards = frozenset(prior_safeguards)
        model, first = run_em(
            self._stage(STAGE_1),
            model,
            z,
            theta,
            controls,
            initial_safeguards=initial_safeguards,
            initial_reinitializations=initial_reinitializations,
            prior_safeguards=prior_safeguards,
            prior_reinitializations=prior_reinitializations,
            **common,
        )
        stages = [first]
        if first.status != NUMERICAL_FAILURE:
            model, second = run_em(
                self._stage(STAGE_2),
                model,
                z,
                theta,
                controls,
                prior_safeguards=prior_safeguards | frozenset(first.safeguards),
                prior_reinitializations=prior_reinitializations + first.n_reinitializations,
                **common,
            )
            stages.append(second)

        n = np.shape(theta)[0]
        joint = float(model.log_prob(z, theta).sum() / n)
        status = _combined_status(stages)
        errors = [stage.error for stage in stages if stage.error is not None]
        if not np.isfinite(joint):
            status = NUMERICAL_FAILURE
            errors.append("the joint log-likelihood of the final model is not finite")
        report = FitReport(
            family=self.name,
            status=status,
            iterations=sum(stage.iterations for stage in stages),
            n_reinitializations=sum(stage.n_reinitializations for stage in stages),
            safeguards=tuple(sorted({flag for stage in stages for flag in stage.safeguards})),
            safeguards_final=tuple(
                sorted({flag for stage in stages for flag in stage.safeguards_final})
            ),
            log_likelihood=joint,
            best_iteration=sum(stage.best_iteration for stage in stages),
            n_points=n,
            trace=(joint,),
            seed=None if seed is None else dict(seed),
            stages=tuple(stages),
            n_prior_reinitializations=int(prior_reinitializations),
            prior_safeguards=tuple(sorted(prior_safeguards)),
            error="; ".join(errors) if errors else None,
        )
        return model, report


def hier_family(name: str, n_children: int = DEFAULT_CHILDREN) -> HierFamily | IsolatedHierFamily:
    """Fit plug-in of ``HIERF`` or ``HIERI`` with L = ``n_children`` children per parent."""
    if name == "HIERF":
        return HierFamily("HIERF", n_children, JOINT)
    if name == "HIERI":
        return IsolatedHierFamily(n_children)
    raise ValueError(f"unknown fit method {name!r}, expected one of {FIT_METHODS}")


HIERF_FAMILY = hier_family("HIERF")
HIERI_FAMILY = hier_family("HIERI")
