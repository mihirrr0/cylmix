"""The IND and CYL mixture families.

One component is theta ~ vM(mu, kappa) and z | theta ~ N(alpha + B u(theta), S) with
u(theta) = (cos theta, sin theta) (thesis section 3.1). IND is the same model with B = 0,
so both families share one class and one EM plug-in.

Conventions: ``z`` has shape (N, 3) = (s_x, s_y, ell) and ``theta`` shape (N,), in
radians. Densities are with respect to Lebesgue measure on R^3 times arc length on the
circle.
"""

import json
from dataclasses import dataclass
from typing import ClassVar, Self

import numpy as np
from scipy.special import ive

from cylmix.distributions import LOG_2PI, cholesky_whitening, log_weight_override
from cylmix.em import (
    COVARIANCE_FLOOR,
    KAPPA_CLIP,
    REINITIALIZATION,
    WEIGHT_FLOOR,
    MStepContext,
    MStepResult,
    NumericalFailure,
    Stats,
    chunk_bounds,
    component_mass,
    floor_eigenvalues,
    project_weights,
    von_mises_update,
)
from cylmix.params import DIM_CIRCULAR_EMBEDDING, DIM_LINEAR, n_params

# Columns of the design matrix: 1, u(theta), z.
_P = 1 + DIM_CIRCULAR_EMBEDDING + DIM_LINEAR
_U = slice(1, 1 + DIM_CIRCULAR_EMBEDDING)
_Z = slice(1 + DIM_CIRCULAR_EMBEDDING, _P)
# Number of leading entries of z that form the start position s.
_DIM_S = 2


# Index pairs a <= b of the products f_a f_b that the M-steps read. Without the regression
# on u only the products with 1 and the products inside z are needed.
_PAIRS_ALL = np.triu_indices(_P)
_PAIRS_NO_U = tuple(
    index[(_PAIRS_ALL[0] == 0) | (_PAIRS_ALL[0] >= _Z.start)] for index in _PAIRS_ALL
)


def design_matrix(z: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Rows f_n = (1, cos theta_n, sin theta_n, z_n). ``z`` may be (N, 3) or s alone (N, 2).

    Every component log-density is a quadratic function of f_n, and every sufficient
    statistic of the M-steps is a weighted sum of products of its entries.
    """
    z = np.asarray(z, dtype=float)
    theta = np.asarray(theta, dtype=float)
    if z.ndim != 2 or theta.shape != (z.shape[0],):
        raise ValueError(f"expected z (N, d) and theta (N,), got {z.shape} and {theta.shape}")
    x = np.empty((z.shape[0], 1 + DIM_CIRCULAR_EMBEDDING + z.shape[1]))
    x[:, 0] = 1.0
    np.cos(theta, out=x[:, 1])
    np.sin(theta, out=x[:, 2])
    x[:, 3:] = z
    return x


def _logsumexp(a: np.ndarray, axis: int) -> np.ndarray:
    """log sum exp(a) along ``axis``. A slice of -inf gives -inf."""
    top = a.max(axis=axis, keepdims=True)
    top = np.where(np.isfinite(top), top, 0.0)
    with np.errstate(divide="ignore"):
        return np.log(np.exp(a - top).sum(axis=axis)) + np.squeeze(top, axis=axis)


class GaussianVonMisesMixture:
    """Mixture sum_j pi_j N(z; alpha_j + B_j u(theta), S_j) vM(theta; mu_j, kappa_j).

    Shapes: ``weights`` (K,), ``alpha`` (K, 3), ``B`` (K, 3, 2), ``cov`` (K, 3, 3),
    ``mu`` (K,), ``kappa`` (K,). Use the subclasses ``CYL`` and ``IND``.
    """

    family: ClassVar[str] = ""

    def __init__(
        self,
        weights: np.ndarray,
        alpha: np.ndarray,
        B: np.ndarray,
        cov: np.ndarray,
        mu: np.ndarray,
        kappa: np.ndarray,
    ) -> None:
        self.weights = np.array(weights, dtype=float)
        self.alpha = np.array(alpha, dtype=float)
        self.B = np.array(B, dtype=float)
        self.cov = np.array(cov, dtype=float)
        self.mu = np.array(mu, dtype=float)
        self.kappa = np.array(kappa, dtype=float)
        k = self.weights.shape[0]
        d, m = DIM_LINEAR, DIM_CIRCULAR_EMBEDDING
        expected = {
            "weights": (k,),
            "alpha": (k, d),
            "B": (k, d, m),
            "cov": (k, d, d),
            "mu": (k,),
            "kappa": (k,),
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
        if np.any(self.kappa < 0.0):
            raise ValueError("kappa must be non-negative")
        self._build_kernel()

    def _build_kernel(self) -> None:
        """Coefficients that give all component log-densities from one matrix product.

        With L_j the Cholesky factor of S_j and f = (1, u, z):
            y_j = L_j^-1 (z - alpha_j - B_j u)                    (linear in f)
            log p_j = -0.5 |y_j|^2 + kappa_j m_j^T u - kappa_j + c_j,
            c_j = -(d / 2) log(2 pi) - sum_i log L_j,ii - log(2 pi) - log ive(0, kappa_j),
        where m_j = u(mu_j) and ive(0, kappa) = I0(kappa) exp(-kappa).

        L_j^-1 is lower triangular, so the first two entries of y_j are the whitened
        residual of s alone. This gives log p_j(s, theta) with ell integrated out from
        the same coefficients.
        """
        k, d = self.K, DIM_LINEAR
        chol, inverse = cholesky_whitening(self.cov)
        self._chol = chol
        whiten = np.empty((k, d, _P))
        whiten[:, :, 0] = -np.einsum("kij,kj->ki", inverse, self.alpha)
        whiten[:, :, _U] = -inverse @ self.B
        whiten[:, :, _Z] = inverse
        circular = np.zeros((k, _P))
        circular[:, 0] = -self.kappa
        circular[:, 1] = self.kappa * np.cos(self.mu)
        circular[:, 2] = self.kappa * np.sin(self.mu)
        log_diag = np.log(np.diagonal(chol, axis1=1, axis2=2))
        log_vm = -LOG_2PI - np.log(ive(0, self.kappa))

        # Row i K + j of the coefficients gives entry i of y_j. The last K rows give the
        # von Mises term. Blocks of K rows keep every later operation on contiguous memory.
        by_entry = np.swapaxes(whiten, 0, 1)
        self._coef = np.concatenate([by_entry.reshape(d * k, _P), circular])
        self._const = -0.5 * d * LOG_2PI - log_diag.sum(axis=1) + log_vm
        keep = 1 + DIM_CIRCULAR_EMBEDDING + _DIM_S
        self._coef_s = np.concatenate(
            [by_entry[:_DIM_S, :, :keep].reshape(_DIM_S * k, keep), circular[:, :keep]]
        )
        self._const_s = -0.5 * _DIM_S * LOG_2PI - log_diag[:, :_DIM_S].sum(axis=1) + log_vm
        with np.errstate(divide="ignore"):
            self._log_weights = np.log(self.weights)

    @property
    def K(self) -> int:
        """Number of components."""
        return self.weights.shape[0]

    @property
    def n_params(self) -> int:
        """Free parameters q = (K - 1) + K c, with c = 11 for IND and c = 17 for CYL."""
        return n_params(self.family, self.K)

    # ----- log-densities -------------------------------------------------------------

    def _block_log_prob(self, x: np.ndarray, coef: np.ndarray, const: np.ndarray) -> np.ndarray:
        """log p_j of one block of design rows without mixture weights, shape (K, n).

        The block is component-major (one row per component), unlike the public (N, K)
        arrays: each step then runs over contiguous memory.
        """
        k = self.K
        y = coef @ x.T
        n_white = coef.shape[0] - k
        white = y[:n_white]
        # A point that is absurdly far from a component overflows to log p_j = -inf.
        with np.errstate(over="ignore"):
            np.multiply(white, white, out=white)
        quad = white[:k] + white[k : 2 * k]
        for start in range(2 * k, n_white, k):
            quad += white[start : start + k]
        quad *= 0.5
        out = y[n_white:]
        out += const[:, None]
        out -= quad
        return out

    def _block_joint(self, x: np.ndarray) -> np.ndarray:
        """log pi_j + log p_j(z, theta) of one block of design rows, shape (K, n)."""
        out = self._block_log_prob(x, self._coef, self._const)
        out += self._log_weights[:, None]
        return out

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
        """log p_j(z, theta) = log N(z; alpha_j + B_j u, S_j) + log vM(theta; mu_j, kappa_j).

        Shape (N, K). The mixture weight is not included.
        """
        return self._components(_design(z, theta, DIM_LINEAR), self._coef, self._const)

    def log_prob(
        self, z: np.ndarray, theta: np.ndarray, weights: np.ndarray | None = None
    ) -> np.ndarray:
        """log p(z, theta) = log sum_j w_j p_j(z, theta), shape (N,).

        ``weights`` replaces pi: a vector (K,) or one row per observation (N, K). It must
        be finite, non-negative and sum to 1 along the last axis within 1e-8.
        """
        return self._mixture(_design(z, theta, DIM_LINEAR), self._coef, self._const, weights)

    def responsibilities(
        self, z: np.ndarray, theta: np.ndarray, weights: np.ndarray | None = None
    ) -> np.ndarray:
        """r_nj = w_j p_j(z_n, theta_n) / sum_i w_i p_i(z_n, theta_n), shape (N, K)."""
        log_w = self._log_weight_override(weights, np.shape(theta)[0])
        out = self.component_log_prob(z, theta)
        out += log_w
        out -= _logsumexp(out, axis=1)[:, None]
        return np.exp(out, out=out)

    def component_log_prob_s_theta(self, s: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """log p_j(s, theta) with ell integrated out, shape (N, K).

        p_j(s, theta) = vM(theta; mu_j, kappa_j) N(s; alpha_s + B_s u(theta), S_ss): the
        Gaussian of z keeps only its s block.
        """
        return self._components(_design(s, theta, _DIM_S), self._coef_s, self._const_s)

    def log_prob_s_theta(
        self, s: np.ndarray, theta: np.ndarray, weights: np.ndarray | None = None
    ) -> np.ndarray:
        """log p(s, theta) = log sum_j w_j p_j(s, theta), shape (N,)."""
        return self._mixture(_design(s, theta, _DIM_S), self._coef_s, self._const_s, weights)

    def cond_ell_params(self, s: np.ndarray, theta: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Mean (N, K) and variance (K,) of ell given s and theta in each component.

        mean = alpha_l + B_l u + S_ls S_ss^-1 (s - alpha_s - B_s u),
        variance = S_ll - S_ls S_ss^-1 S_sl.
        """
        x = _design(s, theta, _DIM_S)
        i = _DIM_S
        # gain_j = S_ls S_ss^-1 (S_ss is symmetric, so one solve per component is enough).
        gain = np.linalg.solve(self.cov[:, :i, :i], self.cov[:, :i, i, None])[:, :, 0]
        variance = self.cov[:, i, i] - np.einsum("kj,kj->k", gain, self.cov[:, :i, i])
        coef = np.empty((self.K, x.shape[1]))
        coef[:, 0] = self.alpha[:, i] - np.einsum("kj,kj->k", gain, self.alpha[:, :i])
        coef[:, _U] = self.B[:, i, :] - np.einsum("kj,kjm->km", gain, self.B[:, :i, :])
        coef[:, 3:] = gain
        return x @ coef.T, variance

    # ----- sampling ------------------------------------------------------------------

    def sample(self, n: int, rng: np.random.Generator) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Draw n points. Returns ``z`` (n, 3), ``theta`` (n,) in [-pi, pi] and the labels.

        label ~ pi, theta ~ vM(mu_j, kappa_j), z = alpha_j + B_j u(theta) + L_j e with
        e ~ N(0, I) and S_j = L_j L_j^T.
        """
        labels = rng.choice(self.K, size=n, p=self.weights)
        theta = rng.vonmises(self.mu[labels], self.kappa[labels])
        u = np.stack([np.cos(theta), np.sin(theta)], axis=1)
        noise = rng.standard_normal((n, DIM_LINEAR))
        z = (
            self.alpha[labels]
            + np.einsum("nij,nj->ni", self.B[labels], u)
            + np.einsum("nij,nj->ni", self._chol[labels], noise)
        )
        return z, theta, labels

    # ----- storage -------------------------------------------------------------------

    def _fields(self) -> dict[str, np.ndarray]:
        return {
            name: getattr(self, name) for name in ("weights", "alpha", "B", "cov", "mu", "kappa")
        }

    def to_json(self) -> str:
        """Plain JSON text. Floats are written with their shortest exact representation."""
        parameters = {name: value.tolist() for name, value in self._fields().items()}
        payload = {"family": self.family, "n_components": self.K, "parameters": parameters}
        return json.dumps(payload, indent=1)

    @classmethod
    def from_json(cls, text: str) -> Self:
        """Rebuild a model from ``to_json`` text. The parameters come back bit for bit."""
        payload = json.loads(text)
        if payload["family"] != cls.family:
            raise ValueError(f"JSON holds family {payload['family']!r}, expected {cls.family!r}")
        return cls(**{name: np.array(value) for name, value in payload["parameters"].items()})


def _design(z: np.ndarray, theta: np.ndarray, dim: int) -> np.ndarray:
    x = design_matrix(z, theta)
    if x.shape[1] != 1 + DIM_CIRCULAR_EMBEDDING + dim:
        raise ValueError(f"expected {dim} linear columns, got {x.shape[1] - 3}")
    return x


class CYL(GaussianVonMisesMixture):
    """Cylindrical mixture: z depends on the direction inside each component through B_j."""

    family: ClassVar[str] = "CYL"


class IND(GaussianVonMisesMixture):
    """Independent mixture sum_j pi_j N(z; m_j, S_j) vM(theta; mu_j, kappa_j) (CYL with B = 0)."""

    family: ClassVar[str] = "IND"

    def __init__(
        self,
        weights: np.ndarray,
        mean: np.ndarray,
        cov: np.ndarray,
        mu: np.ndarray,
        kappa: np.ndarray,
    ) -> None:
        mean = np.asarray(mean, dtype=float)
        zero = np.zeros((mean.shape[0], DIM_LINEAR, DIM_CIRCULAR_EMBEDDING))
        super().__init__(weights, mean, zero, cov, mu, kappa)

    @property
    def mean(self) -> np.ndarray:
        """Component means m_j of z, shape (K, 3)."""
        return self.alpha

    def _fields(self) -> dict[str, np.ndarray]:
        return {
            "weights": self.weights,
            "mean": self.alpha,
            "cov": self.cov,
            "mu": self.mu,
            "kappa": self.kappa,
        }


@dataclass(frozen=True)
class GaussianVonMisesFamily:
    """EM plug-in of IND and CYL: E-step statistics and the exact M-step.

    The statistics are the weighted sums T_j = sum_n r_nj f_n f_n^T of the design rows
    f = (1, u, z): N_j, sum r u, sum r z, sum r u u^T, sum r z u^T and sum r z z^T in one
    symmetric 6 x 6 matrix per component. Only the distinct entries that the M-step reads
    are accumulated (IND does not need the products with u).
    """

    name: str
    regression: bool

    @property
    def _pairs(self) -> tuple[np.ndarray, np.ndarray]:
        return _PAIRS_ALL if self.regression else _PAIRS_NO_U

    def prepare(self, z: np.ndarray, theta: np.ndarray) -> np.ndarray:
        """Design matrix (N, 6) with rows (1, cos theta, sin theta, z)."""
        return _design(z, theta, DIM_LINEAR)

    def statistics(self, x: np.ndarray, resp: np.ndarray) -> Stats:
        """``moments`` (K, n_pairs): sum_n r_nj f_na f_nb for the index pairs a <= b."""
        return self._moments(x, resp.T)

    def _moments(self, x: np.ndarray, resp: np.ndarray) -> Stats:
        """The statistics for component-major responsibilities (K, n)."""
        rows, cols = self._pairs
        products = x[:, rows] * x[:, cols]
        return {"moments": resp @ products}

    def e_step(self, model: GaussianVonMisesMixture, x: np.ndarray) -> tuple[np.ndarray, Stats]:
        """Log-likelihood per row and the statistics of r_nj = pi_j p_j / sum_i pi_i p_i."""
        resp = model._block_joint(x)
        # A row without any finite term becomes NaN here. The loop then ends the fit as a
        # numerical failure.
        with np.errstate(invalid="ignore", divide="ignore"):
            top = resp.max(axis=0)
            resp -= top
            np.exp(resp, out=resp)
            total = resp.sum(axis=0)
            resp /= total
            log_lik = np.log(total) + top
        return log_lik, self._moments(x, resp)

    def m_step(
        self,
        stats: Stats,
        context: MStepContext,
        previous: GaussianVonMisesMixture | None,
    ) -> MStepResult:
        """Stabilized exact M-step, after thesis Algorithm 4.

        With weighted means ubar, zbar and centered scatters s11, s12, s22 (sums, not means):
            B = s12 (s22 + ridge I)^-1 (CYL; B = 0 for IND),  alpha = zbar - B ubar,
            S = Floor((s11 - B s12^T - s12 B^T + B s22 B^T) / N_j),
        which is the covariance of the residuals of the regression that was fitted.
        mu, kappa: bounded von Mises update. pi: N_j / N projected on the floored simplex.

        A component with non-finite statistics or N_j below the minimum size has failed.
        Failed components, in index order, are re-seeded at the observations with the
        lowest mixture log-density: alpha = z_n, B = 0, mu = theta_n, kappa = kappa_min,
        S = floored full-sample covariance (the seed rule of the thesis).

        Differences from the thesis:

        - Failure test. The size of a component is its mass N_j = sum_n r_nj, compared
          with the minimum size of this project. The thesis tests the effective sample
          size (sum_n r_nj)^2 / sum_n r_nj^2 (eq. 3.10). N_j is never larger than that
          value, so this is the stricter test.
        - Mass of a re-seeded component. The thesis keeps the old mass N_j / N. Here the
          component gets 1 / K, the mass of an average component, so that it can take up
          observations in the next E-step. Then all K masses are divided by their sum.
          So the other components do not keep N_j / N exactly, and the re-seeded one ends
          below 1 / K: with K = 3, the masses (0.8333, 0.1500, 1/3) become
          (0.6329, 0.1139, 0.2532).
        - Ridge. The ridge is added to s22 in every update of CYL, whether s22 is near
          singular or not. It is not listed as a safeguard in the fit report. Its effect
          on B is of relative size ridge / (smallest eigenvalue of s22).

        A new model with a parameter that is not finite raises ``NumericalFailure``.
        """
        controls = context.controls
        rows, cols = self._pairs
        raw = np.asarray(stats["moments"], dtype=float)
        k = raw.shape[0]
        moments = np.zeros((k, _P, _P))
        moments[:, rows, cols] = raw
        moments[:, cols, rows] = raw

        n_j = moments[:, 0, 0].copy()
        with np.errstate(invalid="ignore"):
            failed = (
                ~np.isfinite(raw).all(axis=1) | ~(n_j > 0.0) | (n_j < controls.min_effective_size)
            )
        # Failed components get harmless statistics here and are overwritten below.
        moments[failed] = np.eye(_P)
        size = moments[:, 0, 0]
        u_bar = moments[:, 0, _U] / size[:, None]
        z_bar = moments[:, 0, _Z] / size[:, None]
        s11 = moments[:, _Z, _Z] - size[:, None, None] * z_bar[:, :, None] * z_bar[:, None, :]
        if self.regression:
            s22 = moments[:, _U, _U] - size[:, None, None] * u_bar[:, :, None] * u_bar[:, None, :]
            s12 = moments[:, _Z, _U] - size[:, None, None] * z_bar[:, :, None] * u_bar[:, None, :]
            ridged = s22 + controls.ridge * np.eye(DIM_CIRCULAR_EMBEDDING)
            # B = s12 ridged^-1, and ridged is symmetric: solve ridged B^T = s12^T.
            B = np.swapaxes(np.linalg.solve(ridged, np.swapaxes(s12, 1, 2)), 1, 2)
            cross = B @ np.swapaxes(s12, 1, 2)
            residual = s11 - cross - np.swapaxes(cross, 1, 2) + B @ s22 @ np.swapaxes(B, 1, 2)
        else:
            B = np.zeros((k, DIM_LINEAR, DIM_CIRCULAR_EMBEDDING))
            residual = s11
        alpha = z_bar - np.einsum("kij,kj->ki", B, u_bar)
        cov, floored = floor_eigenvalues(
            residual / size[:, None, None], controls.covariance_eigenvalue_floor
        )
        mu, kappa, clipped = von_mises_update(
            moments[:, 0, _U],
            size,
            None if previous is None else previous.mu,
            controls.kappa_min,
            controls.kappa_max,
        )

        n_failed = int(failed.sum())
        if n_failed:
            z_seed, theta_seed = context.worst_points(n_failed)
            alpha[failed] = z_seed
            B[failed] = 0.0
            cov[failed] = context.global_cov
            mu[failed] = np.arctan2(np.sin(theta_seed), np.cos(theta_seed))
            kappa[failed] = controls.kappa_min

        mass = component_mass(n_j, failed, context.n_points)
        weights, weight_floor_active = project_weights(mass, controls.weight_floor)

        safeguards = set()
        if weight_floor_active:
            safeguards.add(WEIGHT_FLOOR)
        if (floored & ~failed).any():
            safeguards.add(COVARIANCE_FLOOR)
        if (clipped & ~failed).any():
            safeguards.add(KAPPA_CLIP)
        if n_failed:
            safeguards.add(REINITIALIZATION)
        try:
            model = self.build(weights, alpha, B, cov, mu, kappa)
        except ValueError as error:
            # The constructor rejects parameters that are not finite or not admissible.
            raise NumericalFailure(f"the M-step gave no admissible model: {error}") from error
        return MStepResult(
            model=model,
            safeguards=frozenset(safeguards),
            n_reinitialized=n_failed,
        )

    def build(
        self,
        weights: np.ndarray,
        alpha: np.ndarray,
        B: np.ndarray,
        cov: np.ndarray,
        mu: np.ndarray,
        kappa: np.ndarray,
    ) -> GaussianVonMisesMixture:
        """Model of this family from the common parameter arrays."""
        if self.regression:
            return CYL(weights, alpha, B, cov, mu, kappa)
        return IND(weights, alpha, cov, mu, kappa)


IND_FAMILY = GaussianVonMisesFamily(name="IND", regression=False)
CYL_FAMILY = GaussianVonMisesFamily(name="CYL", regression=True)
