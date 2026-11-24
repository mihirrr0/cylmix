"""Second scorer, written from the specification only (SPEC sections 4 and 6).

It reads a model from its JSON text and computes the per-pass scores with plain loops over
passes and components and with SciPy densities. It shares no code with the ``cylmix``
package and must not import it: the comparison of the two scorers is the second key of
each score in the paper.

Scores of one pass x = (s, ell, theta), all in nats:

    J = log p(s, ell, theta)          A = log p(s)
    D = log p(theta | s)              L = log p(ell | s, theta)        F = D + L

and the parts of the model conditioned on the feasible set (start and end on the pitch,
pass length r >= 1 m), with H(s, theta) the feasible length mass in direction theta,
G(s) = int p(theta | s) H(s, theta) dtheta and P the probability of the feasible set:

    A_B = A + log G - log P     D_B = D + log H - log G     L_B = L - log H
    F_B = D_B + L_B             J_B = J - log P

GMM4 has no split of F into D and L: it gives J, A, F, G, J_B, A_B and F_B = F - log G.

Two quadratures over the direction are used. p(s) of CYL: 720 equally spaced nodes
(``angle_nodes``). G(s) of all families: the edge-panel rule (``edge_panel_nodes``).
"""

import json
import math

import numpy as np
from scipy.special import i0e, logsumexp, ndtr, roots_legendre
from scipy.stats import multivariate_normal, norm

PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0
MIN_PASS_LENGTH = 1.0
N_NODES = 720
N_PANEL_NODES = 180

# The four pitch edges: direction of the outward normal theta_E, and for a start (sx, sy)
# the distance d to the edge and the distances a along the edge from the foot of the
# start to the corner on the side of increasing theta (plus) and decreasing theta (minus).
EDGES = (
    # x = 105: theta_E = 0. theta grows towards y = 68.
    (0.0, lambda sx, sy: (PITCH_LENGTH - sx, PITCH_WIDTH - sy, sy)),
    # y = 68: theta_E = pi / 2. theta grows towards x = 0.
    (0.5 * math.pi, lambda sx, sy: (PITCH_WIDTH - sy, sx, PITCH_LENGTH - sx)),
    # x = 0: theta_E = pi. theta grows towards y = 0.
    (math.pi, lambda sx, sy: (sx, sy, PITCH_WIDTH - sy)),
    # y = 0: theta_E = -pi / 2. theta grows towards x = 105.
    (-0.5 * math.pi, lambda sx, sy: (sy, PITCH_LENGTH - sx, sx)),
)

CYLINDER_FAMILIES = ("IND", "CYL", "HIER")
CYLINDER_COLUMNS = ("J", "A", "D", "L", "F", "G", "H", "A_B", "D_B", "L_B", "F_B", "J_B")
GMM4_COLUMNS = ("J", "A", "F", "G", "A_B", "F_B", "J_B")


# ----- small numeric pieces --------------------------------------------------------------


def angle_nodes(n: int = N_NODES) -> np.ndarray:
    """theta_k = -pi + (k + 1/2) 2 pi / n, k = 0..n-1 (SPEC section 6, amendment 2)."""
    return -math.pi + (np.arange(n) + 0.5) * (2.0 * math.pi / n)


def unit_vectors(theta: np.ndarray) -> np.ndarray:
    """u(theta) = (cos theta, sin theta), one row per angle."""
    return np.column_stack([np.cos(theta), np.sin(theta)])


def von_mises_pdf(theta: np.ndarray, mu: float, kappa: float) -> np.ndarray:
    """vM(theta; mu, kappa) = exp(kappa cos(theta - mu)) / (2 pi I0(kappa)).

    ``i0e(kappa) = exp(-kappa) I0(kappa)`` keeps a large kappa from overflowing.
    """
    return np.exp(kappa * (np.cos(theta - mu) - 1.0)) / (2.0 * math.pi * i0e(kappa))


def normal_mass(lower: np.ndarray, upper: np.ndarray, mean: np.ndarray, sd: float) -> np.ndarray:
    """[Phi((upper - mean) / sd) - Phi((lower - mean) / sd)]_+ for a normal distribution.

    When both limits are above the mean the difference is taken in the upper tail,
    Phi(-a) - Phi(-b), so that a small mass keeps its digits.
    """
    a = (np.asarray(lower, dtype=float) - mean) / sd
    b = (np.asarray(upper, dtype=float) - mean) / sd
    mass = np.where(a > 0.0, ndtr(-a) - ndtr(-b), ndtr(b) - ndtr(a))
    return np.maximum(mass, 0.0)


def edge_panel_nodes(
    sx: float, sy: float, rule: tuple[np.ndarray, np.ndarray] | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nodes of the edge-panel rule of G(s) (SPEC section 6, amendment 4).

    Returns the directions theta_i, the reach R_max(s, theta_i) and the weights q_i, so
    that int f(theta) dtheta over the directions with R_max >= 1 is sum_i q_i f(theta_i).

    One panel per edge and side (8 panels): theta = theta_E + side * psi with psi in
    [0, atan(a / d)], where the ray ends on that edge and R_max = d / cos psi. With
    psi = atan(sinh w): R_max = d cosh w and d psi = d w / cosh w. The panel is
    w in [w_lo, w_hi], w_hi = asinh(a / d), w_lo = 0 if d >= 1, else acosh(1 / d) (below
    it R_max < 1). Gauss-Legendre rule on [w_lo, w_hi], so q_i = omega_i / cosh(w_i). A
    panel with d = 0 or w_lo >= w_hi has no nodes. A start off the pitch has no nodes at
    all.

    ``rule`` holds the Gauss-Legendre points and weights on [-1, 1]. The default is the
    rule with 180 nodes, which gives 1,440 nodes for a start with 8 panels.
    """
    thetas, reaches, weights = [], [], []
    on_pitch = 0.0 <= sx <= PITCH_LENGTH and 0.0 <= sy <= PITCH_WIDTH
    points, omegas = roots_legendre(N_PANEL_NODES) if rule is None else rule
    for theta_edge, geometry in EDGES:
        d, a_plus, a_minus = geometry(sx, sy)
        if not on_pitch or d <= 0.0:
            continue
        w_lo = 0.0 if d >= MIN_PASS_LENGTH else math.acosh(MIN_PASS_LENGTH / d)
        for side, a in ((1.0, a_plus), (-1.0, a_minus)):
            w_hi = math.asinh(a / d)
            if w_lo >= w_hi:
                continue
            half = 0.5 * (w_hi - w_lo)
            w = 0.5 * (w_hi + w_lo) + half * points
            thetas.append(theta_edge + side * np.arctan(np.sinh(w)))
            reaches.append(d * np.cosh(w))
            weights.append(half * omegas / np.cosh(w))
    if not thetas:
        return np.zeros(0), np.zeros(0), np.zeros(0)
    return np.concatenate(thetas), np.concatenate(reaches), np.concatenate(weights)


def distance_to_edge(sx: float, sy: float, theta: float) -> float:
    """R_max(s, theta): distance from s to the pitch edge along the direction theta.

    The pitch is [0, 105] x [0, 68] and its borders belong to it. A start on a border that
    points out of the pitch gives 0.
    """
    c, sn = math.cos(theta), math.sin(theta)
    reach = math.inf
    if c > 0.0:
        reach = min(reach, (PITCH_LENGTH - sx) / c)
    elif c < 0.0:
        reach = min(reach, (0.0 - sx) / c)
    if sn > 0.0:
        reach = min(reach, (PITCH_WIDTH - sy) / sn)
    elif sn < 0.0:
        reach = min(reach, (0.0 - sy) / sn)
    return max(reach, 0.0)


def log_or_minus_inf(value: float) -> float:
    """log(value), with log(0) = -inf and no warning."""
    return math.log(value) if value > 0.0 else -math.inf


# ----- model text ------------------------------------------------------------------------


def parse_model(text: str) -> dict:
    """Read the JSON text of a model into ``{"family": ..., "components": [...]}``.

    IND, CYL and HIER are brought to one form, the density of one component being

        N(z; alpha + B u(theta), S) * sum_c child_weight_c vM(theta; mu_c, kappa_c)

    with B = 0 for IND and HIER and one child for IND and CYL. A GMM4 component keeps its
    mean (4,) and covariance (4, 4) on (s_x, s_y, e_x, e_y).
    """
    payload = json.loads(text)
    family = payload["family"]
    if family in ("HIERF", "HIERI"):
        family = "HIER"
    par = payload["parameters"]
    components = []
    for j in range(len(par["weights"])):
        weight = float(par["weights"][j])
        cov = np.array(par["cov"][j], dtype=float)
        if family == "GMM4":
            mean = np.array(par["means"][j], dtype=float)
            components.append({"weight": weight, "mean": mean, "cov": cov})
            continue
        if family == "CYL":
            alpha = np.array(par["alpha"][j], dtype=float)
            slope = np.array(par["B"][j], dtype=float)
        elif family in ("IND", "HIER"):
            alpha = np.array(par["mean"][j], dtype=float)
            slope = np.zeros((3, 2))
        else:
            raise ValueError(f"unknown family {family!r}")
        if family == "HIER":
            children = [
                (float(w), float(mu), float(kappa))
                for w, mu, kappa in zip(
                    par["child_weights"][j], par["mu"][j], par["kappa"][j], strict=True
                )
            ]
        else:
            children = [(1.0, float(par["mu"][j]), float(par["kappa"][j]))]
        components.append(
            {"weight": weight, "alpha": alpha, "B": slope, "cov": cov, "children": children}
        )
    return {"family": family, "components": components}


def load_model(path: str) -> dict:
    """Read a model JSON file."""
    with open(path, encoding="utf-8") as handle:
        return parse_model(handle.read())


# ----- IND, CYL, HIER --------------------------------------------------------------------


def _direction_pdf(component: dict, theta: np.ndarray) -> np.ndarray:
    """sum_c child_weight_c vM(theta; mu_c, kappa_c) of one component."""
    total = np.zeros_like(theta, dtype=float)
    for child_weight, mu, kappa in component["children"]:
        total += child_weight * von_mises_pdf(theta, mu, kappa)
    return total


def _log_direction_pdf(component: dict, theta: float) -> float:
    """log of the direction density at one angle, in log space.

    A very concentrated von Mises density underflows to 0 away from its centre, and the
    score of the pass must stay finite there.
    """
    terms = [
        log_or_minus_inf(child_weight)
        + kappa * (math.cos(theta - mu) - 1.0)
        - math.log(2.0 * math.pi * i0e(kappa))
        for child_weight, mu, kappa in component["children"]
    ]
    return float(logsumexp(terms))


def _start_residual(component: dict, s: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """s - alpha_s - B_s u(theta), one row per angle."""
    return s - component["alpha"][:2] - unit_vectors(theta) @ component["B"][:2].T


def _density_s_theta(component: dict, s: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """p_j(s, theta) = N(s; alpha_s + B_s u, S_ss) * direction density (ell dropped)."""
    cov_ss = component["cov"][:2, :2]
    gauss = multivariate_normal.pdf(
        _start_residual(component, s, theta), mean=np.zeros(2), cov=cov_ss
    )
    return np.atleast_1d(gauss) * _direction_pdf(component, theta)


def _length_given_s_theta(
    component: dict, s: np.ndarray, theta: np.ndarray
) -> tuple[np.ndarray, float]:
    """Mean (one per angle) and standard deviation of p_j(ell | s, theta).

    mean = alpha_l + B_l u + S_ls S_ss^-1 (s - alpha_s - B_s u),
    variance = S_ll - S_ls S_ss^-1 S_sl.
    """
    cov = component["cov"]
    gain = np.linalg.solve(cov[:2, :2], cov[:2, 2])
    mean = (
        component["alpha"][2]
        + unit_vectors(theta) @ component["B"][2]
        + _start_residual(component, s, theta) @ gain
    )
    variance = cov[2, 2] - cov[2, :2] @ gain
    return mean, math.sqrt(variance)


def _score_one_cylinder_pass(
    model: dict, z: np.ndarray, theta: float, log_p_feasible: float, nodes: np.ndarray, rule: tuple
) -> dict[str, float]:
    family = model["family"]
    components = model["components"]
    s, ell = z[:2], float(z[2])
    here = np.array([theta])
    ell_max_here = log_or_minus_inf(distance_to_edge(s[0], s[1], theta))

    # At the observed pass.
    log_joint_terms, log_s_theta_terms, log_length_terms, masses_here = [], [], [], []
    for comp in components:
        log_weight = log_or_minus_inf(comp["weight"])
        log_direction = _log_direction_pdf(comp, theta)
        mean_z = comp["alpha"] + comp["B"] @ unit_vectors(here)[0]
        log_joint_terms.append(
            log_weight + log_direction + multivariate_normal.logpdf(z, mean=mean_z, cov=comp["cov"])
        )
        log_s_theta_terms.append(
            log_weight
            + log_direction
            + multivariate_normal.logpdf(s, mean=mean_z[:2], cov=comp["cov"][:2, :2])
        )
        mean_l, sd_l = _length_given_s_theta(comp, s, here)
        log_length_terms.append(norm.logpdf(ell, loc=mean_l[0], scale=sd_l))
        masses_here.append(normal_mass(0.0, ell_max_here, mean_l[0], sd_l))
    score_j = float(logsumexp(log_joint_terms))
    log_p_s_theta = float(logsumexp(log_s_theta_terms))
    # w_j = pi_j p_j(s, theta) / p(s, theta)
    log_w = np.array(log_s_theta_terms) - log_p_s_theta
    score_l = float(logsumexp(log_w + np.array(log_length_terms)))
    h = float(np.sum(np.exp(log_w) * np.array(masses_here)))

    # p(s): a closed form when the start does not depend on the direction (B = 0), and
    # for CYL the sum over the 720 equally spaced nodes.
    if family == "CYL":
        step = 2.0 * math.pi / len(nodes)
        p_s = 0.0
        for comp in components:
            p_s += comp["weight"] * step * float(np.sum(_density_s_theta(comp, s, nodes)))
    else:
        p_s = 0.0
        for comp in components:
            p_s += comp["weight"] * float(
                multivariate_normal.pdf(s, mean=comp["alpha"][:2], cov=comp["cov"][:2, :2])
            )

    # G = int p(theta | s) H(s, theta) dtheta on the edge-panel nodes, and
    # p(theta | s) H = sum_j pi_j p_j(s, theta) [Phi_j(l_max) - Phi_j(0)]_+ / p(s)
    # because w_j p(s, theta) = pi_j p_j(s, theta).
    panel_theta, panel_reach, panel_weight = edge_panel_nodes(s[0], s[1], rule)
    integral_feasible = 0.0
    if panel_theta.size:
        ell_max_panel = np.log(panel_reach)
        for comp in components:
            mean_l, sd_l = _length_given_s_theta(comp, s, panel_theta)
            mass = normal_mass(0.0, ell_max_panel, mean_l, sd_l)
            density = comp["weight"] * _density_s_theta(comp, s, panel_theta)
            integral_feasible += float(np.sum(panel_weight * density * mass))
    g = integral_feasible / p_s

    score_a = log_or_minus_inf(p_s)
    score_d = log_p_s_theta - score_a
    log_g, log_h = log_or_minus_inf(g), log_or_minus_inf(h)
    out = {"J": score_j, "A": score_a, "D": score_d, "L": score_l, "F": score_d + score_l}
    out["G"], out["H"] = g, h
    out["A_B"] = score_a + log_g - log_p_feasible
    out["D_B"] = score_d + log_h - log_g
    out["L_B"] = score_l - log_h
    out["F_B"] = out["D_B"] + out["L_B"]
    out["J_B"] = score_j - log_p_feasible
    return out


# ----- GMM4 ------------------------------------------------------------------------------


def _end_given_start(component: dict, s: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean and covariance of the end point e given the start s in one GMM4 component."""
    mean, cov = component["mean"], component["cov"]
    gain = np.linalg.solve(cov[:2, :2], cov[:2, 2:]).T
    return mean[2:] + gain @ (s - mean[:2]), cov[2:, 2:] - gain @ cov[:2, 2:]


def ray_integral(
    s: np.ndarray, theta: np.ndarray, r_max: np.ndarray, mean: np.ndarray, cov: np.ndarray
) -> np.ndarray:
    """int_1^R N2(s + r u(theta); mean, cov) r dr, one value per angle (0 when R <= 1).

    With P = cov^-1, d = s - mean and u = u(theta), the exponent along the ray is
    (d + r u)' P (d + r u) = a (r - r0)^2 + c - b^2 / a, with a = u'Pu, b = u'Pd, c = d'Pd
    and r0 = -b / a. So the density along the ray is a normal curve in r with centre r0
    and sd = 1 / sqrt(a), times the constant k = exp(-(c - b^2/a) / 2) / (2 pi sqrt|cov|).
    With t = (r - r0) / sd:

        int_1^R r exp(-t^2 / 2) dr
            = sd^2 [exp(-t_1^2 / 2) - exp(-t_R^2 / 2)] + r0 sd sqrt(2 pi) [Phi(t_R) - Phi(t_1)].
    """
    precision = np.linalg.inv(cov)
    u = unit_vectors(theta)
    d = s - mean
    a = np.einsum("ni,ij,nj->n", u, precision, u)
    b = u @ precision @ d
    c = float(d @ precision @ d)
    centre = -b / a
    sd = 1.0 / np.sqrt(a)
    constant = np.exp(-0.5 * (c - b * b / a)) / (2.0 * math.pi * math.sqrt(np.linalg.det(cov)))
    upper = np.maximum(r_max, MIN_PASS_LENGTH)
    t_low = (MIN_PASS_LENGTH - centre) / sd
    t_high = (upper - centre) / sd
    bell = sd * sd * (np.exp(-0.5 * t_low**2) - np.exp(-0.5 * t_high**2))
    area = centre * sd * math.sqrt(2.0 * math.pi) * normal_mass(t_low, t_high, 0.0, 1.0)
    return np.where(r_max > MIN_PASS_LENGTH, constant * (bell + area), 0.0)


def _score_one_gmm4_pass(
    model: dict, z: np.ndarray, theta: float, log_p_feasible: float, nodes: np.ndarray, rule: tuple
) -> dict[str, float]:
    components = model["components"]
    s, ell = z[:2], float(z[2])
    end = s + math.exp(ell) * np.array([math.cos(theta), math.sin(theta)])
    y = np.concatenate([s, end])

    log_joint_terms, log_start_terms = [], []
    for comp in components:
        log_weight = log_or_minus_inf(comp["weight"])
        log_joint_terms.append(
            log_weight + multivariate_normal.logpdf(y, mean=comp["mean"], cov=comp["cov"])
        )
        log_start_terms.append(
            log_weight
            + multivariate_normal.logpdf(s, mean=comp["mean"][:2], cov=comp["cov"][:2, :2])
        )
    # p(z, theta) = p4(s, e) r^2 because de = r^2 d ell d theta.
    score_j = float(logsumexp(log_joint_terms)) + 2.0 * ell
    score_a = float(logsumexp(log_start_terms))
    score_f = score_j - score_a

    # G(s) = int [int_0^{l_max} p(ell, theta | s) d ell] d theta, and with r = exp(ell) the
    # inner integral is int_1^{R_max} p4(s + r u | s) r dr. The outer integral is on the
    # edge-panel nodes. p4(e | s) = sum_j w_j(s) N(e; m_j(s), C_j), w_j(s) = pi_j N(s) / p(s).
    panel_theta, panel_reach, panel_weight = edge_panel_nodes(s[0], s[1], rule)
    g = 0.0
    if panel_theta.size:
        for comp, log_start in zip(components, log_start_terms, strict=True):
            start_weight = math.exp(log_start - score_a)
            mean_e, cov_e = _end_given_start(comp, s)
            along_ray = ray_integral(s, panel_theta, panel_reach, mean_e, cov_e)
            g += start_weight * float(np.sum(panel_weight * along_ray))

    log_g = log_or_minus_inf(g)
    return {
        "J": score_j,
        "A": score_a,
        "F": score_f,
        "G": g,
        "A_B": score_a + log_g - log_p_feasible,
        "F_B": score_f - log_g,
        "J_B": score_j - log_p_feasible,
    }


# ----- entry point -----------------------------------------------------------------------


def score(
    model: dict,
    z: np.ndarray,
    theta: np.ndarray,
    p_feasible: float,
    n_nodes: int = N_NODES,
    n_panel: int = N_PANEL_NODES,
) -> dict[str, np.ndarray]:
    """Scores of N passes under one parsed model, one array (N,) per column.

    ``z`` has shape (N, 3) = (s_x, s_y, ell) and ``theta`` shape (N,). ``p_feasible`` is
    the probability of the feasible set under the model. It is an input here. ``n_nodes``
    is the number of equally spaced nodes of p(s) of CYL and ``n_panel`` the number of
    Gauss-Legendre nodes of each of the 8 panels of G(s).
    """
    z = np.asarray(z, dtype=float)
    theta = np.asarray(theta, dtype=float)
    nodes = angle_nodes(n_nodes)
    rule = roots_legendre(n_panel)
    log_p_feasible = math.log(p_feasible)
    if model["family"] == "GMM4":
        columns, score_one = GMM4_COLUMNS, _score_one_gmm4_pass
    else:
        columns, score_one = CYLINDER_COLUMNS, _score_one_cylinder_pass
    rows = [
        score_one(model, z[n], float(theta[n]), log_p_feasible, nodes, rule)
        for n in range(len(theta))
    ]
    return {name: np.array([row[name] for row in rows]) for name in columns}
