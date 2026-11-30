"""Known-answer tests of the densities, the one-component estimate and the EM updates.

Every reference value is computed in this file: with scipy, with a direct formula, or with
a brute-force loop. The package is used only through its public calls, so an error in a
formula of the package cannot hide in a shared helper.

Conventions: ``z`` (N, 3) = (s_x, s_y, ell), ``theta`` (N,) in radians, u(theta) =
(cos theta, sin theta). All densities are with respect to Lebesgue measure on z times arc
length on theta.
"""

from collections.abc import Callable
from dataclasses import replace
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from scipy import linalg, optimize, special, stats
from sklearn.mixture import GaussianMixture

from cylmix.distributions import (
    inverse_mean_resultant_length,
    mean_resultant_length,
    vonmises_logpdf,
)
from cylmix.em import EMControls, MStepContext, run_em, von_mises_update
from cylmix.init import InitControls
from cylmix.models import (
    CYL,
    CYL_FAMILY,
    GMM4,
    HIER,
    HIERF_FAMILY,
    HIERI_FAMILY,
    IND,
    IND_FAMILY,
    GMM4Controls,
    fit_gmm4,
)
from cylmix.models.hierarchical import HierFamily
from cylmix.seeds import stream

ROOT = Path(__file__).resolve().parents[1]
MASTER_SEED = 20261115
# The estimation controls of the simulation study (stop tolerance 1e-6): the sizes of the
# test sets below were chosen for them, and they do not change with the main experiment.
CONTROLS = EMControls.from_yaml(ROOT / "configs" / "numerics_simulation.yaml")
GMM4_CONTROLS = GMM4Controls.from_yaml(ROOT / "configs" / "numerics.yaml")
# Three GMM4 search runs to convergence. The test sets are smaller than the subsample, so
# a search run sees all rows.
GMM4_START = replace(
    InitControls.from_yaml(ROOT / "configs" / "numerics_simulation.yaml"),
    n_short_runs=3,
    short_run_iterations=CONTROLS.max_iterations,
    n_full_runs=3,
)

# Typical size of s_x, s_y (metres) and ell (log metres) in the random models.
UNIT = np.array([6.0, 6.0, 0.45])
CENTER = np.array([55.0, 34.0, 2.7])
DENSITY_FAMILIES = ("IND", "CYL", "HIER", "GMM4")
EM_FAMILIES = ("IND", "CYL", "HIERF", "HIERI")


def make_rng(name: str, *keys: int) -> np.random.Generator:
    """Generator of the named child stream of the master seed."""
    return np.random.default_rng(stream(MASTER_SEED, f"known-answers-{name}", *keys))


def unit_vectors(theta: np.ndarray) -> np.ndarray:
    """u(theta) = (cos theta, sin theta), shape (N, 2)."""
    return np.stack([np.cos(theta), np.sin(theta)], axis=1)


# ----- reference densities (scipy) ---------------------------------------------------------


def ref_gvm_components(
    z: np.ndarray,
    theta: np.ndarray,
    alpha: np.ndarray,
    B: np.ndarray,
    cov: np.ndarray,
    mu: np.ndarray,
    kappa: np.ndarray,
) -> np.ndarray:
    """log N(z; alpha_j + B_j u, S_j) + log vM(theta; mu_j, kappa_j), shape (N, K).

    ``z`` may hold the first columns of (s_x, s_y, ell) only. The parameters are cut to
    the same columns, which is the marginal of the Gaussian.
    """
    d = z.shape[1]
    u = unit_vectors(theta)
    columns = []
    for j in range(mu.shape[0]):
        residual = z - alpha[j, :d] - u @ B[j, :d].T
        gauss = stats.multivariate_normal(np.zeros(d), cov[j, :d, :d]).logpdf(residual)
        columns.append(gauss + stats.vonmises.logpdf(theta, kappa[j], loc=mu[j]))
    return np.stack(columns, axis=1)


def ref_child_mixture(
    theta: np.ndarray, child_weights: np.ndarray, mu: np.ndarray, kappa: np.ndarray
) -> np.ndarray:
    """log sum_k pi_jk vM(theta; mu_jk, kappa_jk), shape (N, K)."""
    terms = stats.vonmises.logpdf(theta[:, None, None], kappa[None], loc=mu[None])
    return special.logsumexp(terms + np.log(child_weights)[None], axis=2)


def ref_hier_components(
    z: np.ndarray,
    theta: np.ndarray,
    mean: np.ndarray,
    cov: np.ndarray,
    child_weights: np.ndarray,
    mu: np.ndarray,
    kappa: np.ndarray,
) -> np.ndarray:
    """log N(z; m_j, S_j) + log sum_k pi_jk vM(theta; mu_jk, kappa_jk), shape (N, K)."""
    d = z.shape[1]
    gauss = np.stack(
        [
            stats.multivariate_normal(mean[j, :d], cov[j, :d, :d]).logpdf(z)
            for j in range(mean.shape[0])
        ],
        axis=1,
    )
    return gauss + ref_child_mixture(theta, child_weights, mu, kappa)


def ref_gmm4_components(
    z: np.ndarray, theta: np.ndarray, means: np.ndarray, cov: np.ndarray
) -> np.ndarray:
    """log N4((s, e); m_j, C_j) + 2 ell with e = s + exp(ell) u(theta), shape (N, K)."""
    end = z[:, :2] + np.exp(z[:, 2, None]) * unit_vectors(theta)
    y = np.concatenate([z[:, :2], end], axis=1)
    gauss = [stats.multivariate_normal(means[j], cov[j]).logpdf(y) for j in range(means.shape[0])]
    return np.stack(gauss, axis=1) + 2.0 * z[:, 2, None]


def ref_components(model: Any, z: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Reference component log-densities of any model, from its parameter arrays."""
    if isinstance(model, GMM4):
        return ref_gmm4_components(z, theta, model.means, model.cov)
    if isinstance(model, HIER):
        return ref_hier_components(
            z, theta, model.mean, model.cov, model.child_weights, model.mu, model.kappa
        )
    return ref_gvm_components(z, theta, model.alpha, model.B, model.cov, model.mu, model.kappa)


def ref_log_prob(model: Any, z: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Reference log p(z, theta) = log sum_j pi_j p_j(z, theta)."""
    return special.logsumexp(ref_components(model, z, theta) + np.log(model.weights), axis=1)


# ----- random generic models -----------------------------------------------------------------


def random_cov(rng: np.random.Generator, scale: np.ndarray) -> np.ndarray:
    """Full covariance D Q diag(lam) Q^T D with a random rotation Q and sd factors 0.7 to 1.6."""
    d = scale.shape[0]
    q, _ = np.linalg.qr(rng.standard_normal((d, d)))
    lam = rng.uniform(0.7, 1.6, d) ** 2
    return (q * lam) @ q.T * np.outer(scale, scale)


def random_weights(rng: np.random.Generator, k: int) -> np.ndarray:
    """Unequal weights proportional to a permutation of j^1.5."""
    w = rng.permutation(np.arange(1, k + 1) ** 1.5)
    return w / w.sum()


def mixed_kappa(rng: np.random.Generator, shape: tuple[int, ...]) -> np.ndarray:
    """Concentrations with small (1e-6 to 1e-2), medium (0.3 to 10) and large (100 to 1000)."""
    n = int(np.prod(shape))
    kind = np.concatenate([[0, 1, 2], rng.integers(0, 3, max(n - 3, 0))])[:n]
    rng.shuffle(kind)
    low = np.array([-6.0, -0.5, 2.0])[kind]
    high = np.array([-2.0, 1.0, 3.0])[kind]
    return (10.0 ** rng.uniform(low, high)).reshape(shape)


def random_model(family: str, rng: np.random.Generator, k: int = 3, spread: float = 2.0) -> Any:
    """Generic model: full covariances, non-zero B, mixed kappa, unequal weights."""
    weights = random_weights(rng, k)
    if family == "GMM4":
        # Built in the coordinates (s, d) with d = e - s, then mapped to (s, e).
        to_end = np.block([[np.eye(2), np.zeros((2, 2))], [np.eye(2), np.eye(2)]])
        means, covs = [], []
        for _ in range(k):
            start = CENTER[:2] + rng.uniform(-8.0, 8.0, 2)
            angle = rng.uniform(-np.pi, np.pi)
            step = rng.uniform(14.0, 24.0) * np.array([np.cos(angle), np.sin(angle)])
            means.append(to_end @ np.concatenate([start, step]))
            covs.append(to_end @ random_cov(rng, np.array([6.0, 6.0, 3.5, 3.5])) @ to_end.T)
        return GMM4(weights, np.array(means), np.array(covs))
    alpha = CENTER + rng.uniform(-spread, spread, (k, 3)) * UNIT
    cov = np.stack([random_cov(rng, UNIT) for _ in range(k)])
    if family == "IND":
        return IND(weights, alpha, cov, rng.uniform(-np.pi, np.pi, k), mixed_kappa(rng, (k,)))
    if family == "CYL":
        B = rng.uniform(-1.0, 1.0, (k, 3, 2)) * UNIT[None, :, None]
        mu = rng.uniform(-np.pi, np.pi, k)
        return CYL(weights, alpha, B, cov, mu, mixed_kappa(rng, (k,)))
    if family == "HIER":
        child_weights = rng.dirichlet(np.full(3, 2.0), k)
        mu = rng.uniform(-np.pi, np.pi, (k, 3))
        return HIER(weights, alpha, cov, child_weights, mu, mixed_kappa(rng, (k, 3)))
    raise ValueError(family)


def random_points(
    rng: np.random.Generator, n: int, width: float = 2.5
) -> tuple[np.ndarray, np.ndarray]:
    """Points around the random models, with directions over two periods."""
    z = CENTER + width * UNIT * rng.standard_normal((n, 3))
    return z, rng.uniform(-2.0 * np.pi, 2.0 * np.pi, n)


# ----- von Mises density and the inverse of A ----------------------------------------------


def test_vonmises_logpdf_equals_scipy() -> None:
    """log vM(theta; mu, kappa) = scipy.stats.vonmises.logpdf for kappa from 1e-6 to 1e3."""
    kappa = np.logspace(-6.0, 3.0, 361)
    theta = np.linspace(-3.0 * np.pi, 3.0 * np.pi, 601)
    worst = 0.0
    for mu in (0.0, 1.3, -2.9, 7.0):
        ours = vonmises_logpdf(theta[:, None], mu, kappa[None, :])
        reference = stats.vonmises.logpdf(theta[:, None], kappa[None, :], loc=mu)
        worst = max(worst, float(np.abs(ours - reference).max()))
    assert worst < 1e-10


def test_vonmises_density_integrates_to_one_on_the_circle() -> None:
    """(2 pi / n) sum_i vM(theta_i) = 1 (periodic trapezoid rule, n much larger than kappa)."""
    theta = -np.pi + 2.0 * np.pi * np.arange(4096) / 4096
    for kappa in (1e-6, 1e-3, 0.5, 3.0, 50.0, 1e3):
        total = np.exp(vonmises_logpdf(theta, 0.7, kappa)).sum() * 2.0 * np.pi / theta.size
        assert abs(total - 1.0) < 1e-12


def bessel_ratio(kappa: np.ndarray) -> np.ndarray:
    """A(kappa) = I1(kappa) / I0(kappa) from the scaled Bessel functions of scipy."""
    return special.ive(1, kappa) / special.ive(0, kappa)


def test_inverse_of_mean_resultant_length_round_trip() -> None:
    """|A(A^-1(R)) - R| < 1e-10 for R on a grid in (0, 1) and at both ends of the kappa range."""
    low, high = bessel_ratio(np.array([CONTROLS.kappa_min, CONTROLS.kappa_max]))
    r = np.concatenate(
        [
            np.linspace(1e-4, 1.0 - 1e-4, 9999),
            np.geomspace(low, 1e-4, 200),
            1.0 - np.geomspace(1.0 - high, 1e-4, 200),
        ]
    )
    kappa = inverse_mean_resultant_length(r)
    assert np.abs(bessel_ratio(kappa) - r).max() < 1e-10
    assert np.abs(mean_resultant_length(kappa) - r).max() < 1e-10
    # The exact ends map back to the bounds of the concentration.
    ends = inverse_mean_resultant_length(np.array([low, high]))
    np.testing.assert_allclose(ends, [CONTROLS.kappa_min, CONTROLS.kappa_max], rtol=1e-9)


def test_inverse_of_mean_resultant_length_outside_the_kappa_range() -> None:
    """The inverse itself is not bounded: R below A(1e-6) or above A(1e3) leaves the range.

    Small R: A(kappa) = kappa / 2 + O(kappa^3). Large R: A(kappa) = 1 - 1 / (2 kappa)
    - 1 / (8 kappa^2) - 1 / (8 kappa^3) + O(kappa^-4). R = 0 gives 0 and R >= 1 gives inf.
    """
    small = np.array([1e-300, 1e-12, 4e-7])
    np.testing.assert_allclose(inverse_mean_resultant_length(small), 2.0 * small, rtol=1e-9)
    large = 1.0 - np.array([4e-4, 1e-6, 1e-9, 1e-12])
    kappa = inverse_mean_resultant_length(large)
    assert np.all(np.isfinite(kappa)) and np.all(kappa > CONTROLS.kappa_max)
    x = 1.0 / kappa
    series = 1.0 - x / 2.0 - x**2 / 8.0 - x**3 / 8.0
    assert np.abs(series - large).max() < 1e-10
    assert inverse_mean_resultant_length(np.array([0.0]))[0] == 0.0
    assert np.all(np.isinf(inverse_mean_resultant_length(np.array([1.0, 1.5]))))


def test_bounded_von_mises_update_clips_and_reports() -> None:
    """The M-step value of kappa is clipped to [kappa_min, kappa_max] and the clip is flagged."""
    r = np.array([1e-9, 0.3, 1.0 - 1e-7])
    resultant = np.stack([r * np.cos(0.4), r * np.sin(0.4)], axis=1)
    mu, kappa, clipped = von_mises_update(
        resultant, np.ones(3), None, CONTROLS.kappa_min, CONTROLS.kappa_max
    )
    np.testing.assert_allclose(mu, 0.4, atol=1e-9)
    assert kappa[0] == CONTROLS.kappa_min and kappa[2] == CONTROLS.kappa_max
    assert abs(bessel_ratio(kappa[1]) - 0.3) < 1e-10
    assert clipped.tolist() == [True, False, True]


# ----- the densities against scipy ---------------------------------------------------------


@pytest.mark.parametrize("family", DENSITY_FAMILIES)
def test_log_prob_equals_the_scipy_reference(family: str) -> None:
    """log p(z, theta) and log p_j(z, theta) equal the mixture built from scipy densities."""
    for rep in range(3):
        rng = make_rng("density", DENSITY_FAMILIES.index(family), rep)
        model = random_model(family, rng)
        # GMM4 is Gaussian in the end point s + exp(ell) u. A wide spread of ell puts points
        # at log-densities near -4e4, where the scipy reference itself is only good to 5e-10.
        z, theta = random_points(rng, 2000, width=1.0 if family == "GMM4" else 2.5)
        components = ref_components(model, z, theta)
        assert np.abs(model.component_log_prob(z, theta) - components).max() < 1e-10
        assert np.abs(model.log_prob(z, theta) - ref_log_prob(model, z, theta)).max() < 1e-10
        resp = special.softmax(components + np.log(model.weights), axis=1)
        assert np.abs(model.responsibilities(z, theta) - resp).max() < 1e-10


# ----- each family integrates to 1 ---------------------------------------------------------


def grid_plan(model: Any, c: float = 1.0) -> tuple[np.ndarray, np.ndarray, np.ndarray, int]:
    """Box (lo, hi) in z, node counts in z and node count in theta, from the parameters.

    Gaussian families: the box is the component centre plus the reach of B u plus 7 sd on
    each axis. The spacing on an axis is c times the smallest sd of that axis: the uniform
    rule then has the relative error 2 exp(-2 pi^2 / c^2) for a Gaussian (5e-9 for c = 1).
    theta gets 8 sqrt(kappa_max) nodes (error about 2 exp(-n^2 / (2 kappa))).

    GMM4: with d = e - s the box in ell runs from log r_lo to log r_hi, where the disc
    |d| < r_lo holds a mass of about 1e-7 and r_hi is |mean of d| plus 7 sd. The spacing in
    s is c times the smallest sd of s given d. The spacing in ell and in theta is c times
    (smallest sd of e given s) / r_hi, the size of the finest feature in polar coordinates.
    """
    if isinstance(model, GMM4):
        m, cov, w = model.means, model.cov, model.weights
        c_ss, c_se, c_ee = cov[:, :2, :2], cov[:, :2, 2:], cov[:, 2:, 2:]
        sd_s = np.sqrt(np.diagonal(c_ss, axis1=1, axis2=2))
        m_d = m[:, 2:] - m[:, :2]
        c_d = c_ee + c_ss - c_se - np.swapaxes(c_se, 1, 2)
        c_sd = c_se - c_ss
        s_given_d = c_ss - c_sd @ np.linalg.solve(c_d, np.swapaxes(c_sd, 1, 2))
        e_given_s = c_ee - np.swapaxes(c_se, 1, 2) @ np.linalg.solve(c_ss, c_se)
        h_s = c * np.sqrt(np.diagonal(s_given_d, axis1=1, axis2=2)).min(axis=0)
        r_hi = (np.linalg.norm(m_d, axis=1) + 7.0 * np.sqrt(np.linalg.eigvalsh(c_d)[:, -1])).max()
        density_at_zero = sum(
            w[j] * stats.multivariate_normal(m_d[j], c_d[j]).pdf(np.zeros(2))
            for j in range(w.shape[0])
        )
        finest = np.sqrt(np.linalg.eigvalsh(e_given_s)[:, 0].min())
        r_lo = min(np.sqrt(1e-7 / (np.pi * density_at_zero)), 0.05 * finest)
        h_polar = c * finest / r_hi
        lo = np.append((m[:, :2] - 7.0 * sd_s).min(axis=0), np.log(r_lo))
        hi = np.append((m[:, :2] + 7.0 * sd_s).max(axis=0), np.log(r_hi))
        n_z = np.ceil((hi - lo) / np.append(h_s, h_polar)).astype(int)
        return lo, hi, n_z, int(np.ceil(2.0 * np.pi / h_polar))
    if isinstance(model, HIER):
        centre, reach = model.mean, np.zeros((model.K, 3))
    else:
        centre, reach = model.alpha, np.linalg.norm(model.B, axis=2)
    sd = np.sqrt(np.diagonal(model.cov, axis1=1, axis2=2))
    lo = (centre - reach - 7.0 * sd).min(axis=0)
    hi = (centre + reach + 7.0 * sd).max(axis=0)
    n_z = np.ceil((hi - lo) / (c * sd.min(axis=0))).astype(int)
    return lo, hi, n_z, max(64, int(np.ceil(8.0 * np.sqrt(model.kappa.max()))))


def integral_of_density(
    model: Any,
    lo: np.ndarray,
    hi: np.ndarray,
    n_z: np.ndarray,
    n_theta: int,
    offset: float = 0.0,
    max_points: int = 4_000_000,
) -> float:
    """Integral of exp(log_prob) over the box times the circle, by a uniform tensor rule.

    Nodes: cell midpoints on each z axis and n_theta equally spaced directions (shifted by
    ``offset``). Every node has the weight of one cell. For a smooth integrand that
    vanishes at the faces of the box this rule converges faster than any power of the
    spacing. ``log_prob`` is called as a black box.
    """
    axes = [lo[i] + (hi[i] - lo[i]) * (np.arange(n_z[i]) + 0.5) / n_z[i] for i in range(3)]
    theta = -np.pi + offset + 2.0 * np.pi * np.arange(n_theta) / n_theta
    cell = float(np.prod((hi - lo) / n_z)) * 2.0 * np.pi / n_theta
    sy, ell, th = (a.ravel() for a in np.meshgrid(axes[1], axes[2], theta, indexing="ij"))
    slab = sy.size
    step = max(1, max_points // slab)
    total = 0.0
    for a in range(0, int(n_z[0]), step):
        sx = axes[0][a : a + step]
        z = np.column_stack([np.repeat(sx, slab), np.tile(sy, sx.size), np.tile(ell, sx.size)])
        total += float(np.exp(model.log_prob(z, np.tile(th, sx.size))).sum())
    return total * cell


@pytest.mark.parametrize("rep", [0, 1, 2])
@pytest.mark.parametrize("family", DENSITY_FAMILIES)
def test_density_integrates_to_one(family: str, rep: int) -> None:
    """The integral of p(z, theta) over R^3 x circle is 1 within 1e-3, for 3 random models."""
    rng = make_rng("integral", DENSITY_FAMILIES.index(family), rep)
    model = random_model(family, rng)
    lo, hi, n_z, n_theta = grid_plan(model)
    assert abs(integral_of_density(model, lo, hi, n_z, n_theta) - 1.0) < 1e-3


@pytest.mark.parametrize("family", DENSITY_FAMILIES)
def test_integral_is_stable_under_grid_refinement(family: str) -> None:
    """1.5 times the nodes on every z axis and twice the directions change the integral < 1e-6."""
    rng = make_rng("integral", DENSITY_FAMILIES.index(family), 0)
    model = random_model(family, rng)
    lo, hi, n_z, n_theta = grid_plan(model)
    coarse = integral_of_density(model, lo, hi, n_z, n_theta)
    finer_z = np.ceil(1.5 * n_z).astype(int)
    fine = integral_of_density(model, lo, hi, finer_z, 2 * n_theta, offset=0.1234567)
    assert abs(fine - coarse) < 1e-6
    assert abs(fine - 1.0) < 1e-3


# ----- one cylindrical component: closed form against a numeric optimizer --------------------


def sample_one_cylinder(
    rng: np.random.Generator, n: int
) -> tuple[np.ndarray, np.ndarray, dict[str, np.ndarray]]:
    """Draws from one component: theta ~ vM(mu, kappa), z = alpha + B u(theta) + noise."""
    truth = {
        "alpha": CENTER + rng.uniform(-1.0, 1.0, 3) * UNIT,
        "B": rng.uniform(-1.0, 1.0, (3, 2)) * UNIT[:, None],
        "cov": random_cov(rng, UNIT),
        "mu": np.array(rng.uniform(-np.pi, np.pi)),
        "kappa": np.array(rng.uniform(1.5, 4.0)),
    }
    theta = rng.vonmises(truth["mu"], truth["kappa"], n)
    noise = rng.multivariate_normal(np.zeros(3), truth["cov"], n)
    z = truth["alpha"] + unit_vectors(theta) @ truth["B"].T + noise
    return z, theta, truth


def unpack_cylinder(p: np.ndarray) -> tuple[np.ndarray, ...]:
    """17 free numbers -> alpha (3), B (3, 2), lower factor L (S = L L^T), mu, kappa.

    The diagonal of L and kappa are stored as logarithms, so every p is admissible.
    """
    alpha, B = p[:3], p[3:9].reshape(3, 2)
    chol = np.zeros((3, 3))
    chol[np.tril_indices(3, -1)] = p[9:12]
    chol[np.diag_indices(3)] = np.exp(p[12:15])
    return alpha, B, chol, p[15], np.exp(p[16])


def cylinder_mean_log_lik(p: np.ndarray, z: np.ndarray, theta: np.ndarray) -> float:
    """(1 / N) sum_n [log N(z_n; alpha + B u_n, L L^T) + log vM(theta_n; mu, kappa)].

    log N = -0.5 |L^-1 (z - alpha - B u)|^2 - sum_i log L_ii - 1.5 log(2 pi).
    log vM = kappa cos(theta - mu) - log(2 pi) - log I0(kappa).
    """
    alpha, B, chol, mu, kappa = unpack_cylinder(p)
    residual = z - alpha - unit_vectors(theta) @ B.T
    white = linalg.solve_triangular(chol, residual.T, lower=True)
    gauss = -0.5 * np.square(white).sum(axis=0) - np.log(np.diag(chol)).sum()
    gauss = gauss - 1.5 * np.log(2.0 * np.pi)
    log_i0 = np.log(special.i0e(kappa)) + kappa
    return float(np.mean(gauss + kappa * np.cos(theta - mu) - np.log(2.0 * np.pi) - log_i0))


def pack_cylinder(alpha: np.ndarray, B: np.ndarray, cov: np.ndarray, mu: float, kappa: float):
    """Inverse of ``unpack_cylinder`` for a covariance S."""
    chol = np.linalg.cholesky(cov)
    return np.concatenate(
        [
            alpha,
            B.ravel(),
            chol[np.tril_indices(3, -1)],
            np.log(np.diag(chol)),
            [float(mu), np.log(float(kappa))],
        ]
    )


def weighted_von_mises(theta: np.ndarray, r: np.ndarray) -> tuple[float, float]:
    """mu = direction of sum_n r_n u_n; kappa solves I1 / I0 = |sum_n r_n u_n| / sum_n r_n."""
    resultant = r @ unit_vectors(theta)
    length = np.linalg.norm(resultant) / r.sum()
    kappa = optimize.brentq(lambda k: bessel_ratio(k) - length, 1e-9, 1e4, xtol=1e-14, rtol=1e-14)
    return float(np.arctan2(resultant[1], resultant[0])), float(kappa)


def weighted_regression(
    z: np.ndarray, theta: np.ndarray, r: np.ndarray, ridge: float | None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Weighted regression of z on [1, u(theta)] with the sums written out.

    With the weighted means zbar and ubar:
        s12 = sum_n r_n (z_n - zbar)(u_n - ubar)^T,  s22 = sum_n r_n (u_n - ubar)(u_n - ubar)^T,
        B = s12 (s22 + ridge I)^-1,  alpha = zbar - B ubar,
        S = sum_n r_n e_n e_n^T / sum_n r_n  with  e_n = z_n - alpha - B u_n.
    ``ridge = None`` is the model without regression (B = 0): weighted mean and covariance.
    """
    u = unit_vectors(theta)
    total = r.sum()
    z_bar, u_bar = r @ z / total, r @ u / total
    B = np.zeros((3, 2))
    if ridge is not None:
        s12 = np.zeros((3, 2))
        s22 = np.zeros((2, 2))
        for a in range(2):
            for i in range(3):
                s12[i, a] = np.sum(r * (z[:, i] - z_bar[i]) * (u[:, a] - u_bar[a]))
            for b in range(2):
                s22[a, b] = np.sum(r * (u[:, a] - u_bar[a]) * (u[:, b] - u_bar[b]))
        B = s12 @ np.linalg.inv(s22 + ridge * np.eye(2))
    alpha = z_bar - B @ u_bar
    residual = z - alpha - u @ B.T
    return alpha, B, (residual * r[:, None]).T @ residual / total


def closed_form_cylinder(z: np.ndarray, theta: np.ndarray) -> dict[str, np.ndarray]:
    """Closed-form estimate of one component, without any regularization.

    Least squares of z on [1, u(theta)] gives alpha and B. S = residual scatter / N.
    mu = direction of r = sum_n u_n. kappa solves I1(kappa) / I0(kappa) = |r| / N (root
    bracketing on the Bessel ratio).
    """
    u = unit_vectors(theta)
    design = np.column_stack([np.ones(theta.shape[0]), u])
    coef, *_ = np.linalg.lstsq(design, z, rcond=None)
    residual = z - design @ coef
    r = u.sum(axis=0)
    length = np.linalg.norm(r) / theta.shape[0]
    kappa = optimize.brentq(lambda k: bessel_ratio(k) - length, 1e-9, 1e4, xtol=1e-14, rtol=1e-14)
    return {
        "alpha": coef[0],
        "B": coef[1:].T,
        "cov": residual.T @ residual / theta.shape[0],
        "mu": np.arctan2(r[1], r[0]),
        "kappa": np.array(kappa),
    }


def no_reseeding(m: int) -> tuple[np.ndarray, np.ndarray]:
    """Stands in for the list of worst points: these tests must never re-seed a component."""
    raise AssertionError(f"the M-step asked for {m} points to re-seed a component")


def step_context(z: np.ndarray) -> MStepContext:
    """What an M-step needs besides the statistics, for a run without re-seeding."""
    return MStepContext(
        controls=CONTROLS,
        n_points=z.shape[0],
        global_cov=np.cov(z.T, bias=True),
        worst_points=no_reseeding,
    )


def angle_gap(a: np.ndarray, b: np.ndarray) -> float:
    """Largest distance on the circle between two arrays of directions."""
    return float(np.abs(np.angle(np.exp(1j * (np.asarray(a) - np.asarray(b))))).max())


def fit_one_cylinder(z: np.ndarray, theta: np.ndarray) -> tuple[CYL, CYL, Any]:
    """Two estimates of the package for K = 1: one M-step, and a full EM run."""
    x = CYL_FAMILY.prepare(z, theta)
    stats_all = CYL_FAMILY.statistics(x, np.ones((theta.shape[0], 1)))
    one_step = CYL_FAMILY.m_step(stats_all, step_context(z), None)
    assert one_step.safeguards == frozenset() and one_step.n_reinitialized == 0
    start = CYL(
        np.ones(1),
        z.mean(axis=0)[None] + UNIT,
        np.zeros((1, 3, 2)),
        2.0 * np.diag(z.var(axis=0))[None],
        np.zeros(1),
        np.ones(1),
    )
    em_model, report = run_em(CYL_FAMILY, start, z, theta, CONTROLS)
    return one_step.model, em_model, report


@pytest.mark.parametrize("rep", [0, 1, 2])
def test_one_cylindrical_component_closed_form_equals_numeric_optimum(rep: int) -> None:
    """The K = 1 estimate maximizes the log-likelihood: same value as scipy.optimize (1e-6).

    The optimizer starts away from the solution and knows nothing of the closed form.
    """
    rng = make_rng("one-component", rep)
    z, theta, _ = sample_one_cylinder(rng, 4000)
    exact = closed_form_cylinder(z, theta)

    start = pack_cylinder(
        z.mean(axis=0) + 0.5 * UNIT,
        0.3 * UNIT[:, None] * np.array([[1.0, -1.0], [-1.0, 1.0], [1.0, 1.0]]),
        1.7 * np.diag(z.var(axis=0)),
        float(exact["mu"]) + 1.0,
        1.0,
    )
    found = optimize.minimize(
        lambda p: -cylinder_mean_log_lik(p, z, theta), start, method="BFGS", options={"gtol": 1e-9}
    )
    best = -float(found.fun)
    assert best > cylinder_mean_log_lik(start, z, theta) + 0.5

    one_step, em_model, report = fit_one_cylinder(z, theta)
    assert report.status == "converged" and report.safeguards == ()
    for model in (one_step, em_model):
        p = pack_cylinder(model.alpha[0], model.B[0], model.cov[0], model.mu[0], model.kappa[0])
        value = cylinder_mean_log_lik(p, z, theta)
        assert abs(value - best) <= 1e-6 * abs(best)
        # The closed form is the maximum, so no optimizer result may be above it.
        assert value >= best - 1e-9
        assert abs(float(model.log_prob(z, theta).mean()) - value) < 1e-10
    assert abs(report.log_likelihood - best) <= 1e-6 * abs(best)

    # Parameters: the package against the exact closed form. The package adds a ridge of
    # 1e-6 to s22, a sum over N points, so its B is not the exact one. The relative size
    # of the change is about 1e-6 / (smallest eigenvalue of s22), far below 1e-7 here.
    ridged = weighted_regression(z, theta, np.ones(theta.shape[0]), CONTROLS.ridge)
    for model in (one_step, em_model):
        np.testing.assert_allclose(model.alpha[0], exact["alpha"], rtol=1e-7)
        np.testing.assert_allclose(model.B[0], exact["B"], rtol=1e-7, atol=1e-9)
        np.testing.assert_allclose(model.cov[0], exact["cov"], rtol=1e-7, atol=1e-10)
        np.testing.assert_allclose(model.kappa[0], exact["kappa"], rtol=1e-9)
        assert angle_gap(model.mu[0], exact["mu"]) < 1e-10
        # With the ridge written into the reference, the agreement is at rounding level.
        np.testing.assert_allclose(model.alpha[0], ridged[0], rtol=1e-11)
        np.testing.assert_allclose(model.B[0], ridged[1], rtol=1e-10, atol=1e-12)
        np.testing.assert_allclose(model.cov[0], ridged[2], rtol=1e-10, atol=1e-13)
    # The optimizer reaches the same parameters, up to its own stopping accuracy.
    alpha, B, chol, mu, kappa = unpack_cylinder(found.x)
    np.testing.assert_allclose(alpha, exact["alpha"], rtol=1e-4)
    np.testing.assert_allclose(B, exact["B"], rtol=1e-3, atol=1e-3)
    np.testing.assert_allclose(chol @ chol.T, exact["cov"], rtol=1e-3, atol=1e-4)
    np.testing.assert_allclose(kappa, exact["kappa"], rtol=1e-4)
    assert angle_gap(mu, exact["mu"]) < 1e-4


# ----- EM never decreases the log-likelihood -----------------------------------------------


def synthetic_set(
    family: str, rng: np.random.Generator, n: int = 3000
) -> tuple[np.ndarray, np.ndarray, Any]:
    """Data drawn here (not with the sampler of the package) from a random model, and a start.

    The start has the centres of the truth moved by half a unit, isotropic covariances,
    B = 0, equal weights and moderate concentrations: far from the optimum, but with every
    component on the data, so that no component falls below the minimum size.
    """
    k = 3
    truth = random_model("HIER" if family.startswith("HIER") else family, rng, k, spread=3.0)
    labels = rng.choice(k, size=n, p=truth.weights)
    noise = np.stack([rng.multivariate_normal(np.zeros(3), truth.cov[j], n) for j in range(k)])
    noise = noise[labels, np.arange(n)]
    kappa = np.clip(truth.kappa, 0.2, 30.0)
    if family.startswith("HIER"):
        # No small child: a child with a handful of points can shrink onto them until its
        # concentration reaches the upper bound, and the run is then no longer unconstrained.
        child_weights = np.stack([rng.permutation([0.2, 0.3, 0.5]) for _ in range(k)])
        children = np.array([rng.choice(3, p=child_weights[j]) for j in labels])
        theta = rng.vonmises(truth.mu[labels, children], kappa[labels, children])
        z = truth.mean[labels] + noise
        centres = truth.mean
    else:
        theta = rng.vonmises(truth.mu[labels], kappa[labels])
        z = truth.alpha[labels] + np.einsum("nij,nj->ni", truth.B[labels], unit_vectors(theta))
        z = z + noise
        centres = truth.alpha
    centres = centres + 0.5 * UNIT * rng.choice([-1.0, 1.0], (k, 3))
    cov = np.tile(np.diag((1.5 * UNIT) ** 2), (k, 1, 1))
    equal = np.full(k, 1.0 / k)
    if family.startswith("HIER"):
        mu = rng.uniform(-np.pi, np.pi, (k, 3))
        start = HIER(equal, centres, cov, np.full((k, 3), 1.0 / 3.0), mu, np.full((k, 3), 2.0))
    elif family == "CYL":
        mu = rng.uniform(-np.pi, np.pi, k)
        start = CYL(equal, centres, np.zeros((k, 3, 2)), cov, mu, np.ones(k))
    else:
        start = IND(equal, centres, cov, rng.uniform(-np.pi, np.pi, k), np.ones(k))
    return z, theta, start


def ref_stage1_objective(model: HIER, z: np.ndarray) -> np.ndarray:
    """Stage 1 of the isolated fit: log sum_j pi_j N(z; m_j, S_j) per row."""
    gauss = np.stack(
        [stats.multivariate_normal(model.mean[j], model.cov[j]).logpdf(z) for j in range(model.K)],
        axis=1,
    )
    return special.logsumexp(gauss + np.log(model.weights), axis=1)


def ref_stage1_responsibilities(model: HIER, z: np.ndarray) -> np.ndarray:
    """a_nj = pi_j N(z_n; m_j, S_j) / sum_i pi_i N(z_n; m_i, S_i), shape (N, K)."""
    gauss = np.stack(
        [stats.multivariate_normal(model.mean[j], model.cov[j]).logpdf(z) for j in range(model.K)],
        axis=1,
    )
    return special.softmax(gauss + np.log(model.weights), axis=1)


def ref_stage2_objective(model: HIER, a: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """Stage 2 of the isolated fit: sum_j a_nj log sum_k pi_jk vM(theta_n; mu_jk, kappa_jk)."""
    return (a * ref_child_mixture(theta, model.child_weights, model.mu, model.kappa)).sum(axis=1)


def stepped_em(
    family: Any,
    start: Any,
    z: np.ndarray,
    theta: np.ndarray,
    n_steps: int,
    objective: Callable[[Any], np.ndarray],
) -> tuple[list[Any], np.ndarray, np.ndarray, set[str]]:
    """Run ``n_steps`` EM updates one by one.

    Returns the iterates, the mean objective of each iterate computed by ``objective``
    (the reference), the mean objective that the E-step of the package reports, and the
    safeguards of all M-steps.
    """
    x = family.prepare(z, theta)
    context = step_context(z)
    models, reference, reported, safeguards = [start], [], [], set()
    for _ in range(n_steps):
        per_row, statistics = family.e_step(models[-1], x)
        reported.append(float(per_row.mean()))
        reference.append(float(objective(models[-1]).mean()))
        result = family.m_step(statistics, context, models[-1])
        assert result.n_reinitialized == 0
        safeguards |= set(result.safeguards)
        models.append(result.model)
    per_row, _ = family.e_step(models[-1], x)
    reported.append(float(per_row.mean()))
    reference.append(float(objective(models[-1]).mean()))
    return models, np.array(reference), np.array(reported), safeguards


def check_monotone_run(
    family: Any,
    start: Any,
    z: np.ndarray,
    theta: np.ndarray,
    objective: Callable[[Any], np.ndarray],
) -> tuple[Any, float]:
    """One EM run of the package against the same run stepped here.

    Checks: no safeguard was active; the trace of the fit report equals the reference
    objective of every iterate; no step decreases the reference objective by more than
    1e-9. Returns the last iterate and the smallest step.
    """
    final, report = run_em(family, start, z, theta, CONTROLS)
    assert report.status == "converged"
    assert report.safeguards == () and report.n_reinitializations == 0
    assert report.iterations >= 3
    models, reference, reported, safeguards = stepped_em(
        family, start, z, theta, report.iterations, objective
    )
    assert safeguards == set()
    assert np.abs(np.array(report.trace) - reference).max() < 1e-10
    assert np.abs(reported - reference).max() < 1e-10
    steps = np.diff(reference)
    assert steps.min() >= -1e-9
    # Without a decrease the best iterate is the last one, and it is the returned model.
    assert report.best_iteration == report.iterations
    assert abs(report.log_likelihood - reference[-1]) < 1e-10
    assert abs(float(objective(final).mean()) - reference[-1]) < 1e-12
    return models[-1], float(steps.min())


@pytest.mark.parametrize("rep", [0, 1, 2, 3, 4])
@pytest.mark.parametrize("family", ["IND", "CYL", "HIERF"])
def test_em_never_decreases_the_log_likelihood(family: str, rep: int) -> None:
    """Mean log-likelihood of every EM iterate, recomputed with scipy: no step below -1e-9."""
    rng = make_rng("monotone", EM_FAMILIES.index(family), rep)
    z, theta, start = synthetic_set(family, rng)
    plug_in = {"IND": IND_FAMILY, "CYL": CYL_FAMILY, "HIERF": HIERF_FAMILY}[family]
    check_monotone_run(plug_in, start, z, theta, lambda model: ref_log_prob(model, z, theta))


@pytest.mark.parametrize("rep", [0, 1, 2, 3, 4])
def test_isolated_fit_never_decreases_the_objective_of_each_stage(rep: int) -> None:
    """HIERI: stage 1 raises the log-likelihood of z, stage 2 the weighted direction objective.

    Stage 1: (1 / N) sum_n log sum_j pi_j N(z_n; m_j, S_j).
    Stage 2: (1 / N) sum_n sum_j a_nj log sum_k pi_jk vM(theta_n; mu_jk, kappa_jk) with the
    stage-1 responsibilities a_nj held fixed.
    """
    rng = make_rng("monotone", EM_FAMILIES.index("HIERI"), rep)
    z, theta, start = synthetic_set("HIERI", rng)
    after_1, _ = check_monotone_run(
        HierFamily("HIERI", 3, "stage1"), start, z, theta, lambda m: ref_stage1_objective(m, z)
    )
    # Stage 1 leaves the direction components as they were.
    np.testing.assert_array_equal(after_1.mu, start.mu)
    np.testing.assert_array_equal(after_1.kappa, start.kappa)
    np.testing.assert_array_equal(after_1.child_weights, start.child_weights)
    a = ref_stage1_responsibilities(after_1, z)
    after_2, _ = check_monotone_run(
        HierFamily("HIERI", 3, "stage2"),
        after_1,
        z,
        theta,
        lambda m: ref_stage2_objective(m, a, theta),
    )
    # Stage 2 leaves the parents as they were.
    np.testing.assert_array_equal(after_2.mean, after_1.mean)
    np.testing.assert_array_equal(after_2.cov, after_1.cov)
    np.testing.assert_array_equal(after_2.weights, after_1.weights)

    # The two-stage fit of the package is these two runs, one after the other.
    model, report = HIERI_FAMILY.run(start, z, theta, CONTROLS)
    assert report.status == "converged" and report.safeguards == ()
    assert len(report.stages) == 2
    for name in ("weights", "mean", "cov", "child_weights", "mu", "kappa"):
        np.testing.assert_array_equal(getattr(model, name), getattr(after_2, name))
    assert abs(report.log_likelihood - float(ref_log_prob(model, z, theta).mean())) < 1e-10
    assert report.iterations == sum(stage.iterations for stage in report.stages)


@pytest.mark.parametrize("rep", [0, 1, 2, 3, 4])
def test_gmm4_fit_trace_never_decreases_and_matches_scipy(rep: int) -> None:
    """GMM4: the reported trace has no step below -1e-9, and its values are true.

    The fit runs inside scikit-learn, so the iterates cannot be stepped from outside.
    Iterate t is rebuilt here by a separate scikit-learn run with the same seed and
    ``max_iter = t``. Its mean log p4(s, e) + 2 ell from scipy must equal ``trace[t]``, for
    the first update, a middle one and the last one of every start.
    """
    rng = make_rng("monotone-gmm4", rep)
    truth = random_model("GMM4", rng, 3)
    labels = rng.choice(3, size=3000, p=truth.weights)
    y = np.stack([rng.multivariate_normal(truth.means[j], truth.cov[j], 3000) for j in range(3)])
    y = y[labels, np.arange(3000)]
    step = y[:, 2:] - y[:, :2]
    z = np.column_stack([y[:, :2], np.log(np.hypot(step[:, 0], step[:, 1]))])
    theta = np.arctan2(step[:, 1], step[:, 0])

    fit = fit_gmm4(
        3,
        z,
        theta,
        CONTROLS,
        MASTER_SEED,
        gmm4_controls=GMM4_CONTROLS,
        init_controls=GMM4_START,
    )
    assert len(fit.short_reports) == len(fit.full_reports) == 3
    assert fit.report.log_likelihood == max(r.log_likelihood for r in fit.full_reports)
    final = float(ref_log_prob(fit.model, z, theta).mean())
    assert abs(fit.report.log_likelihood - final) < 1e-10
    for report in fit.full_reports:
        assert report.status == "converged"
        assert np.diff(report.trace).min() >= -1e-9
    for report in fit.short_reports:
        assert report.status == "converged" and report.safeguards == ()
        trace = np.array(report.trace)
        assert trace.shape[0] == report.iterations + 1
        assert np.diff(trace).min() >= -1e-9
        state = int(
            stream(MASTER_SEED, report.seed["stream"], *report.seed["keys"]).generate_state(1)[0]
        )
        for t in (1, report.iterations // 2, report.iterations):
            # tol = 0 never stops a run early, so the run makes exactly t updates.
            rebuilt = GaussianMixture(
                n_components=3,
                covariance_type="full",
                init_params="k-means++",
                reg_covar=CONTROLS.covariance_eigenvalue_floor,
                random_state=state,
                tol=0.0,
                max_iter=t,
            )
            with pytest.warns(Warning):
                rebuilt.fit(y)
            value = ref_gmm4_components(z, theta, rebuilt.means_, rebuilt.covariances_)
            value = special.logsumexp(value + np.log(rebuilt.weights_), axis=1).mean()
            assert abs(trace[t] - value) < 1e-9


# ----- one EM update against brute-force weighted estimates --------------------------------


@pytest.mark.parametrize("family", ["IND", "CYL"])
def test_one_em_update_equals_weighted_estimates(family: str) -> None:
    """IND and CYL: pi_j = N_j / N, weighted (ridge) regression, weighted von Mises estimate."""
    rng = make_rng("update", EM_FAMILIES.index(family))
    z, theta, start = synthetic_set(family, rng)
    plug_in = IND_FAMILY if family == "IND" else CYL_FAMILY
    models, _, _, safeguards = stepped_em(
        plug_in, start, z, theta, 2, lambda model: ref_log_prob(model, z, theta)
    )
    assert safeguards == set()
    for before, after in zip(models[:-1], models[1:], strict=True):
        resp = special.softmax(ref_components(before, z, theta) + np.log(before.weights), axis=1)
        np.testing.assert_allclose(after.weights, resp.mean(axis=0), rtol=1e-10)
        for j in range(3):
            ridge = CONTROLS.ridge if family == "CYL" else None
            alpha, B, cov = weighted_regression(z, theta, resp[:, j], ridge)
            mu, kappa = weighted_von_mises(theta, resp[:, j])
            np.testing.assert_allclose(after.alpha[j], alpha, rtol=1e-9)
            np.testing.assert_allclose(after.B[j], B, rtol=1e-8, atol=1e-10)
            np.testing.assert_allclose(after.cov[j], cov, rtol=1e-8, atol=1e-11)
            np.testing.assert_allclose(after.kappa[j], kappa, rtol=1e-9)
            assert angle_gap(after.mu[j], mu) < 1e-10


def check_children(after: HIER, theta: np.ndarray, leaf: np.ndarray) -> None:
    """Children from leaf weights tau_njk: pi_jk = N_jk / N_j and weighted von Mises estimates."""
    for j in range(after.K):
        np.testing.assert_allclose(
            after.child_weights[j], leaf[:, j].sum(axis=0) / leaf[:, j].sum(), rtol=1e-10
        )
        for k in range(after.L):
            mu, kappa = weighted_von_mises(theta, leaf[:, j, k])
            np.testing.assert_allclose(after.kappa[j, k], kappa, rtol=1e-9)
            assert angle_gap(after.mu[j, k], mu) < 1e-10


def ref_within(model: HIER, theta: np.ndarray) -> np.ndarray:
    """r_njk = pi_jk vM_jk(theta_n) / sum_k' pi_jk' vM_jk'(theta_n), shape (N, K, L)."""
    terms = stats.vonmises.logpdf(theta[:, None, None], model.kappa[None], loc=model.mu[None])
    return special.softmax(terms + np.log(model.child_weights)[None], axis=2)


def test_one_hierarchical_em_update_equals_weighted_estimates() -> None:
    """HIERF: parents from r_nj (both blocks), children from tau_njk = r_nj r_njk."""
    rng = make_rng("update", EM_FAMILIES.index("HIERF"))
    z, theta, start = synthetic_set("HIERF", rng)
    models, _, _, safeguards = stepped_em(
        HIERF_FAMILY, start, z, theta, 2, lambda model: ref_log_prob(model, z, theta)
    )
    assert safeguards == set()
    for before, after in zip(models[:-1], models[1:], strict=True):
        resp = special.softmax(ref_components(before, z, theta) + np.log(before.weights), axis=1)
        leaf = resp[:, :, None] * ref_within(before, theta)
        np.testing.assert_allclose(before.leaf_responsibilities(z, theta), leaf, atol=1e-10)
        np.testing.assert_allclose(after.weights, resp.mean(axis=0), rtol=1e-10)
        for j in range(3):
            mean, _, cov = weighted_regression(z, theta, resp[:, j], None)
            np.testing.assert_allclose(after.mean[j], mean, rtol=1e-9)
            np.testing.assert_allclose(after.cov[j], cov, rtol=1e-8, atol=1e-11)
        check_children(after, theta, leaf)


def test_one_isolated_update_of_each_stage_equals_weighted_estimates() -> None:
    """HIERI: stage 1 uses a_nj from z alone; stage 2 uses tau_njk = a_nj r_njk, parents fixed."""
    rng = make_rng("update", EM_FAMILIES.index("HIERI"))
    z, theta, start = synthetic_set("HIERI", rng)
    stage_1 = HierFamily("HIERI", 3, "stage1")
    (before, after), _, _, _ = stepped_em(
        stage_1, start, z, theta, 1, lambda model: ref_stage1_objective(model, z)
    )
    a = ref_stage1_responsibilities(before, z)
    np.testing.assert_allclose(after.weights, a.mean(axis=0), rtol=1e-10)
    for j in range(3):
        mean, _, cov = weighted_regression(z, theta, a[:, j], None)
        np.testing.assert_allclose(after.mean[j], mean, rtol=1e-9)
        np.testing.assert_allclose(after.cov[j], cov, rtol=1e-8, atol=1e-11)

    stage_2 = HierFamily("HIERI", 3, "stage2")
    a = ref_stage1_responsibilities(after, z)
    (before, updated), _, _, _ = stepped_em(
        stage_2, after, z, theta, 1, lambda model: ref_stage2_objective(model, a, theta)
    )
    check_children(updated, theta, a[:, :, None] * ref_within(before, theta))


# ----- nesting ------------------------------------------------------------------------------


def test_cyl_with_zero_b_equals_ind() -> None:
    """CYL with B = 0 has the log-density of IND, on random points (1e-10)."""
    for rep in range(3):
        rng = make_rng("nesting", 0, rep)
        ind = random_model("IND", rng)
        cyl = CYL(ind.weights, ind.mean, np.zeros((3, 3, 2)), ind.cov, ind.mu, ind.kappa)
        z, theta = random_points(rng, 3000)
        assert np.abs(cyl.log_prob(z, theta) - ind.log_prob(z, theta)).max() < 1e-10
        gap = cyl.component_log_prob(z, theta) - ind.component_log_prob(z, theta)
        assert np.abs(gap).max() < 1e-10


def test_hier_with_one_child_equals_ind() -> None:
    """HIER with L = 1 has the log-density of IND, on random points (1e-10)."""
    for rep in range(3):
        rng = make_rng("nesting", 1, rep)
        ind = random_model("IND", rng)
        hier = HIER(
            ind.weights, ind.mean, ind.cov, np.ones((3, 1)), ind.mu[:, None], ind.kappa[:, None]
        )
        z, theta = random_points(rng, 3000)
        assert np.abs(hier.log_prob(z, theta) - ind.log_prob(z, theta)).max() < 1e-10
        gap = hier.component_log_prob(z, theta) - ind.component_log_prob(z, theta)
        assert np.abs(gap).max() < 1e-10


def test_hier_with_one_child_has_the_em_update_of_ind() -> None:
    """One EM update of HIERF with L = 1 gives the parameters of one EM update of IND."""
    rng = make_rng("nesting", 2)
    z, theta, start = synthetic_set("IND", rng)
    hier = HIER(
        start.weights,
        start.mean,
        start.cov,
        np.ones((3, 1)),
        start.mu[:, None],
        start.kappa[:, None],
    )
    family = HierFamily("HIERF", 1)
    x = family.prepare(z, theta)
    after_hier = family.m_step(family.e_step(hier, x)[1], step_context(z), hier).model
    after_ind = IND_FAMILY.m_step(IND_FAMILY.e_step(start, x)[1], step_context(z), start).model
    np.testing.assert_allclose(after_hier.weights, after_ind.weights, rtol=1e-12)
    np.testing.assert_allclose(after_hier.mean, after_ind.mean, rtol=1e-12)
    np.testing.assert_allclose(after_hier.cov, after_ind.cov, rtol=1e-9, atol=1e-12)
    np.testing.assert_allclose(after_hier.kappa[:, 0], after_ind.kappa, rtol=1e-10)
    assert angle_gap(after_hier.mu[:, 0], after_ind.mu) < 1e-12


def test_hierf_and_hieri_share_one_density() -> None:
    """The fit method is a label: the same parameters give the same log-density."""
    rng = make_rng("nesting", 3)
    model = random_model("HIER", rng)
    z, theta = random_points(rng, 3000)
    full = model.with_fit_method("HIERF")
    isolated = model.with_fit_method("HIERI")
    np.testing.assert_array_equal(full.log_prob(z, theta), isolated.log_prob(z, theta))
    np.testing.assert_array_equal(full.log_prob(z, theta), model.log_prob(z, theta))
    np.testing.assert_array_equal(
        full.log_prob_s_theta(z[:, :2], theta), isolated.log_prob_s_theta(z[:, :2], theta)
    )


# ----- identities of the score parts -------------------------------------------------------


@pytest.mark.parametrize("family", ["IND", "CYL", "HIER"])
def test_component_density_splits_into_start_direction_and_length(family: str) -> None:
    """log p_j(z, theta) = log p_j(s, theta) + log N(ell; conditional mean, conditional variance).

    p_j(s, theta) keeps the s block of the Gaussian. With the Schur complement:
    mean = a_l + S_ls S_ss^-1 (s - a_s), variance = S_ll - S_ls S_ss^-1 S_sl, where
    a = alpha_j + B_j u(theta) (B = 0 for IND and HIER).
    """
    for rep in range(3):
        rng = make_rng("split", DENSITY_FAMILIES.index(family), rep)
        model = random_model(family, rng)
        z, theta = random_points(rng, 2000)
        s, ell = z[:, :2], z[:, 2]
        if family == "HIER":
            centre = np.broadcast_to(model.mean[None], (theta.shape[0], 3, 3))
        else:
            centre = model.alpha[None] + np.einsum("kij,nj->nki", model.B, unit_vectors(theta))
        log_s_theta = ref_components(model, s, theta)
        cond_mean = np.empty((theta.shape[0], 3))
        cond_var = np.empty(3)
        for j in range(3):
            gain = model.cov[j, 2, :2] @ np.linalg.inv(model.cov[j, :2, :2])
            cond_mean[:, j] = centre[:, j, 2] + (s - centre[:, j, :2]) @ gain
            cond_var[j] = model.cov[j, 2, 2] - gain @ model.cov[j, :2, 2]
        log_ell = stats.norm.logpdf(ell[:, None], cond_mean, np.sqrt(cond_var))

        total = model.component_log_prob(z, theta)
        assert np.abs(total - (log_s_theta + log_ell)).max() < 1e-10
        assert np.abs(model.component_log_prob_s_theta(s, theta) - log_s_theta).max() < 1e-10
        mean, variance = model.cond_ell_params(s, theta)
        assert np.abs(mean - cond_mean).max() < 1e-10
        assert np.abs(variance - cond_var).max() < 1e-12
        mixture = special.logsumexp(log_s_theta + np.log(model.weights), axis=1)
        assert np.abs(model.log_prob_s_theta(s, theta) - mixture).max() < 1e-10


def test_gmm4_log_prob_is_the_gaussian_of_start_and_end_plus_two_ell() -> None:
    """GMM4: log p(z, theta) = log p4(s, e) + 2 ell with e = s + exp(ell) (cos theta, sin theta)."""
    for rep in range(3):
        rng = make_rng("split", DENSITY_FAMILIES.index("GMM4"), rep)
        model = random_model("GMM4", rng)
        z, theta = random_points(rng, 2000, width=1.0)
        end = z[:, :2] + np.exp(z[:, 2, None]) * unit_vectors(theta)
        y = np.concatenate([z[:, :2], end], axis=1)
        p4 = sum(
            model.weights[j] * stats.multivariate_normal(model.means[j], model.cov[j]).pdf(y)
            for j in range(3)
        )
        # Compare only where the plain density does not underflow.
        keep = p4 > 1e-250
        assert keep.mean() > 0.9
        gap = model.log_prob(z, theta)[keep] - (np.log(p4[keep]) + 2.0 * z[keep, 2])
        assert np.abs(gap).max() < 1e-10
        start = sum(
            model.weights[j]
            * stats.multivariate_normal(model.means[j, :2], model.cov[j, :2, :2]).pdf(z[:, :2])
            for j in range(3)
        )
        assert np.abs(model.log_prob_s(z[:, :2]) - np.log(start)).max() < 1e-10


def with_weights(model: Any, weights: np.ndarray) -> Any:
    """A model with the same components and other mixture weights."""
    if isinstance(model, GMM4):
        return GMM4(weights, model.means, model.cov)
    if isinstance(model, HIER):
        return HIER(weights, model.mean, model.cov, model.child_weights, model.mu, model.kappa)
    if isinstance(model, IND):
        return IND(weights, model.mean, model.cov, model.mu, model.kappa)
    return CYL(weights, model.alpha, model.B, model.cov, model.mu, model.kappa)


@pytest.mark.parametrize("family", DENSITY_FAMILIES)
def test_weight_override_equals_a_model_built_with_those_weights(family: str) -> None:
    """A vector (K,) or a matrix (N, K) in place of pi gives the density of the rebuilt model."""
    rng = make_rng("override", DENSITY_FAMILIES.index(family))
    model = random_model(family, rng)
    z, theta = random_points(rng, 300)
    s = z[:, :2]

    vector = rng.dirichlet(np.ones(3))
    rebuilt = with_weights(model, vector)
    assert np.abs(model.log_prob(z, theta, vector) - rebuilt.log_prob(z, theta)).max() < 1e-10
    gap = model.responsibilities(z, theta, vector) - rebuilt.responsibilities(z, theta)
    assert np.abs(gap).max() < 1e-10

    matrix = rng.dirichlet(np.ones(3), 300)
    joint = model.log_prob(z, theta, matrix)
    resp = model.responsibilities(z, theta, matrix)
    for n in range(300):
        row = with_weights(model, matrix[n])
        assert abs(joint[n] - row.log_prob(z[n : n + 1], theta[n : n + 1])[0]) < 1e-10
        gap = resp[n] - row.responsibilities(z[n : n + 1], theta[n : n + 1])[0]
        assert np.abs(gap).max() < 1e-10

    # The same for the scipy reference. Weights that do not sum to 1 are refused, because
    # they would shift every log-density by the log of their sum.
    reference = special.logsumexp(ref_components(model, z, theta) + np.log(matrix), axis=1)
    assert np.abs(joint - reference).max() < 1e-10
    with pytest.raises(ValueError, match="sum to 1"):
        model.log_prob(z, theta, 3.7 * matrix)

    if family == "GMM4":
        marginal = model.log_prob_s(s, matrix)
        rebuilt_marginal = rebuilt.log_prob_s(s)
        assert np.abs(model.log_prob_s(s, vector) - rebuilt_marginal).max() < 1e-10
        for n in range(300):
            row = with_weights(model, matrix[n])
            assert abs(marginal[n] - row.log_prob_s(s[n : n + 1])[0]) < 1e-10
    else:
        partial = model.log_prob_s_theta(s, theta, matrix)
        gap = model.log_prob_s_theta(s, theta, vector) - rebuilt.log_prob_s_theta(s, theta)
        assert np.abs(gap).max() < 1e-10
        for n in range(300):
            row = with_weights(model, matrix[n])
            assert abs(partial[n] - row.log_prob_s_theta(s[n : n + 1], theta[n : n + 1])[0]) < 1e-10
