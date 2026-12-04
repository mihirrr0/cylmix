"""Where will the ball go? Zone probabilities P(zone | s) of SPEC section 7.1.

The end point e = s + r u(theta) of a pass from s has the density
p(e | s) = p(ell, theta | s) / r^2, ell = log r. Its integral over one of the 192 zones
(r >= 1 m) is taken in polar coordinates around s:

    P_raw(zone | s) = integral d theta integral_{ray in zone, r >= 1} p(ell, theta | s) d ell.

Along one ray the inner integral is exact. The ray from s in the direction theta crosses
the zone lines at known radii between 1 m and R_max(s, theta), and the mass of the piece
between two crossings is a difference of two values of the ray kernel of the scores,

    Q(s, theta, R) = integral_0^{log R} p(s, ell, theta) d ell     (``cylmix.scoring``).

Each piece belongs to the zone of its mid point. The outer integral uses the nodes and
weights of G(s): the edge-panel rule of SPEC section 6 (``pitch.edge_panel_nodes``),
which has its own directions for every start. The number of nodes per panel is the only
resolution. The pieces of one ray add up to Q(s, theta, R_max), so the sum of P_raw over
the 192 zones is G(s) = P(feasible end | s) on the same nodes. The zone probabilities are
P_raw divided by this sum.
"""

from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from scipy import sparse
from scipy.special import ndtr

from cylmix.config import load_config
from cylmix.distributions import gaussian_logpdf
from cylmix.pitch import (
    MIN_PASS_LENGTH,
    N_ZONES,
    PANEL_NODES,
    PITCH_LENGTH,
    PITCH_WIDTH,
    edge_panel_nodes,
    on_pitch,
    r_max,
    zone_edges,
    zone_index,
)
from cylmix.scoring import (
    DEFAULT_CHUNK_ROWS,
    DEFAULT_THETA_NODES,
    EndPointRays,
    LengthRays,
    check_starts,
    log_mixture_weights,
    log_prob_s,
    map_chunks,
    ray_kernel,
    weight_rows,
)

# Nodes on each of the 8 panels: the value of G(s) in SPEC section 6, which the
# convergence test of section 7.1 confirmed for the zones.
DEFAULT_ZONE_PANEL_NODES = PANEL_NODES
DEFAULT_CONVERGENCE_TOLERANCE = 1.0e-3
DEFAULT_CONVERGENCE_STARTS = 500
# The convergence test stops here if the tolerance is not reached.
DEFAULT_MAX_PANEL_NODES = 2880


@dataclass(frozen=True)
class ZoneControls:
    """Numerical controls of the zone probabilities, the ``zones`` block of the config.

    ``panel_nodes``: Gauss-Legendre nodes on each of the 8 panels of the edge-panel rule,
    the value chosen by the convergence test of SPEC section 7.1.
    ``convergence_tolerance`` and ``convergence_starts``: the limit of the total variation
    change and the number of start points of that test. ``chunk_rows``: starts per block
    (memory only).
    """

    panel_nodes: int = DEFAULT_ZONE_PANEL_NODES
    convergence_tolerance: float = DEFAULT_CONVERGENCE_TOLERANCE
    convergence_starts: int = DEFAULT_CONVERGENCE_STARTS
    chunk_rows: int = DEFAULT_CHUNK_ROWS

    @classmethod
    def from_mapping(cls, zones: Mapping[str, Any]) -> "ZoneControls":
        """Build the controls from the ``zones`` block of the numerics config."""
        return cls(**dict(zones))

    @classmethod
    def from_yaml(cls, path: str | Path) -> "ZoneControls":
        """Read the ``zones`` block of a numerics config file."""
        return cls.from_mapping(load_config(path)["zones"])


@dataclass(frozen=True)
class ZoneProbabilities:
    """Zone forecast of N starts.

    ``probabilities`` (N, 192): P(zone | s), each row sums to 1; the column is the zone
    index of ``cylmix.pitch.zone_index``. ``feasible`` (N,): the sum over the zones before
    the division, which is G(s) = P(feasible end | s) on the same nodes. ``n_panel``: nodes
    per panel of the edge-panel rule.

    A probability can be exactly 0 (see ``zone_probabilities``), and its logarithm is then
    -inf. ``n_zero`` and ``zero_at`` count these cases, so that a zone log-loss can state
    the rule it uses for them.
    """

    probabilities: np.ndarray
    feasible: np.ndarray
    n_panel: int

    @property
    def n_zero(self) -> int:
        """Number of entries of ``probabilities`` that are exactly 0."""
        return int((self.probabilities == 0.0).sum())

    def zero_at(self, zones: np.ndarray) -> np.ndarray:
        """True for each start whose probability of its zone in ``zones`` (N,) is exactly 0.

        With the observed end zone of each pass this marks the passes whose zone log-loss
        is infinite.
        """
        zones = np.asarray(zones)
        n = self.probabilities.shape[0]
        if zones.shape != (n,) or not np.issubdtype(zones.dtype, np.integer):
            raise ValueError(f"expected integer zones ({n},), got {zones.dtype} {zones.shape}")
        if ((zones < 0) | (zones >= N_ZONES)).any():
            raise ValueError(f"zones must be between 0 and {N_ZONES - 1}")
        return self.probabilities[np.arange(n), zones] == 0.0


@dataclass(frozen=True)
class ConvergenceStep:
    """Change of the zone vectors when ``n_panel`` nodes per panel are doubled.

    The total variation distance of one start is half the sum over the zones of the
    absolute change of its probabilities. ``mean_tv`` and ``max_tv`` are over the starts.
    """

    n_panel: int
    doubled_panel: int
    mean_tv: float
    max_tv: float


@dataclass(frozen=True)
class ZoneConvergence:
    """Result of the convergence test of SPEC section 7.1.

    ``n_panel`` is the smallest tested number of nodes per panel whose doubling changes
    the zone vectors by a mean total variation below ``tolerance``; then ``converged`` is
    True. If no tested number does, ``converged`` is False and ``n_panel`` is the largest
    number that was computed. ``max_below_tolerance`` says if the largest total variation
    of one start, in the last step, is below the tolerance too. The SPEC does not say
    which of the two it means, so both are here; ``steps`` has every doubling.
    """

    n_panel: int
    converged: bool
    max_below_tolerance: bool
    tolerance: float
    n_starts: int
    steps: tuple[ConvergenceStep, ...]


def ray_segments(
    s: np.ndarray, theta: np.ndarray, far: np.ndarray | None = None
) -> tuple[np.ndarray, np.ndarray]:
    """Break points of the rays at the zone lines, and the zone of each piece.

    ``s`` (n, 2) on the pitch, ``theta`` (T,) for all starts or (n, T), ``far`` (n, T)
    the length R_max of each ray (default: ``pitch.r_max``). Returns ``radii`` (n, T, M)
    and ``zones`` (n, T, M - 1). Along the last axis the radii go up from 1 m to
    max(R_max, 1): first the crossings of the ray s + r u(theta) with the 15 inner zone
    lines in x and the 11 in y that lie between these two ends, then the upper end,
    repeated. Piece m is [radii[m], radii[m + 1]] and ``zones[m]`` is the zone of its mid
    point. A repeated radius gives a piece of length 0, which carries no mass.

    M is 2 plus the largest number of crossings of one ray in the block, at most 28.
    """
    theta = np.asarray(theta, dtype=float)
    if theta.ndim == 1:
        theta = theta[None, :]
    x_edges, y_edges = zone_edges()
    cos, sin = np.cos(theta)[:, :, None], np.sin(theta)[:, :, None]
    if far is None:
        far = r_max(s[:, None, :], theta)
    upper = np.maximum(far, MIN_PASS_LENGTH)
    # A direction along an axis divides by (almost) zero: the radius is then infinite,
    # or NaN for a start on the line, and both fail the test below.
    with np.errstate(divide="ignore", invalid="ignore"):
        cross_x = (x_edges[1:-1] - s[:, None, None, 0]) / cos
        cross_y = (y_edges[1:-1] - s[:, None, None, 1]) / sin
    cross = np.concatenate([cross_x, cross_y], axis=2)
    between = (cross > MIN_PASS_LENGTH) & (cross < upper[:, :, None])
    n_pieces = int(between.sum(axis=2).max(initial=0)) + 1
    # Crossings that are not on the piece [1, R_max] move to its upper end, so after the
    # sort they are behind the real ones, and no ray has more than ``n_pieces - 1`` real ones.
    cross = np.where(between, cross, upper[:, :, None])
    cross.sort(axis=2)
    radii = np.empty((*upper.shape, n_pieces + 1))
    radii[:, :, 0] = MIN_PASS_LENGTH
    radii[:, :, 1:-1] = cross[:, :, : n_pieces - 1]
    radii[:, :, -1] = upper
    middle = 0.5 * (radii[:, :, :-1] + radii[:, :, 1:])
    # The mid point of a piece of length 0 at the border can miss the pitch by rounding.
    x = np.clip(s[:, None, None, 0] + middle * cos, 0.0, PITCH_LENGTH)
    y = np.clip(s[:, None, None, 1] + middle * sin, 0.0, PITCH_WIDTH)
    return radii, zone_index(np.stack([x, y], axis=-1))


def _zone_block(
    rays: LengthRays | EndPointRays,
    s: np.ndarray,
    log_w: np.ndarray,
    log_start: np.ndarray | None,
    n_panel: int,
) -> np.ndarray:
    """P_raw(zone | s) of a block of starts, shape (n, 192).

    P_raw = sum_i weights_i sum_{pieces of ray i in the zone} [Q(r_out) - Q(r_in)] / p(s)
    on the nodes (theta_i, r_max_i, weights_i) of the edge-panel rule. The kernel returns
    Q relative to one log scale per start, so a very small p(s) does not underflow. For
    IND, HIER and GMM4 the scale is log p(s). For CYL it is not, and ``log_start`` is the
    log p(s) of the scores.
    """
    n = s.shape[0]
    theta, far, node_weights = edge_panel_nodes(s, n_panel)
    radii, zones = ray_segments(s, theta, far)
    log_scale, _, mass = rays.block(s, theta, radii, log_w, with_density=False)
    # Q goes up with R. A negative difference is rounding (GMM4 adds terms of both signs).
    pieces = np.maximum(np.diff(mass, axis=2), 0.0)
    pieces *= node_weights[:, :, None]
    cell = zones + N_ZONES * np.arange(n)[:, None, None]
    raw = np.bincount(cell.ravel(), weights=pieces.ravel(), minlength=n * N_ZONES)
    raw = raw.reshape(n, N_ZONES)
    if log_start is None:
        return raw
    with np.errstate(invalid="ignore", over="ignore"):
        return raw * np.exp(log_scale - log_start)[:, None]


def zone_probabilities(
    model: Any,
    s: np.ndarray,
    weights: np.ndarray | None = None,
    n_panel: int = DEFAULT_ZONE_PANEL_NODES,
    n_nodes: int = DEFAULT_THETA_NODES,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    n_jobs: int = 1,
) -> ZoneProbabilities:
    """P(zone | s) for the 192 zones and the sum before the division (SPEC section 7.1).

    ``s`` (N, 2) are start points on the pitch. ``weights`` replaces the mixture weights:
    a vector (K,) or one row per start (N, K). ``n_panel`` is the number of nodes on each
    of the 8 panels of the edge-panel rule, the only resolution. ``n_nodes`` is the number
    of equally spaced angle nodes of p(s) of CYL, as in ``scoring.log_G``; it scales
    ``feasible`` of CYL and has no effect on the probabilities. ``chunk_rows`` and
    ``n_jobs`` set the memory and the threads, not the values (they agree to rounding).

    P_raw(zone | s) = sum_i weights_i sum_{pieces of ray i in the zone}
                      [Q(s, theta_i, r_out) - Q(s, theta_i, r_in)] / p(s),
    ``feasible`` = sum over the zones of P_raw, ``probabilities`` = P_raw / ``feasible``.
    With the same ``n_panel`` and ``n_nodes``, ``feasible`` is exp(``scoring.log_G``) to
    rounding.

    A start off the pitch has no zone forecast and raises ``ValueError``. So does a start
    whose feasible mass is 0 or not finite in floating point (the model puts no mass on
    the pitch from there): its forecast would be 0 / 0.

    Exact zeros: the piece masses are differences of cumulative values, so a zone whose
    mass is below about 1e-16 of G(s) can come out as exactly 0, and so does a zone whose
    mass is below the smallest double. Nothing is clipped or floored here. The logarithm
    of such a probability is -inf: the caller of a log-loss must choose a rule for it.
    ``ZoneProbabilities.n_zero`` and ``ZoneProbabilities.zero_at`` count the cases.
    """
    s = check_starts(s)
    n = s.shape[0]
    outside = ~on_pitch(s)
    if outside.any():
        raise ValueError(
            f"{int(outside.sum())} start points are off the pitch (or NaN), the first at row "
            f"{int(np.flatnonzero(outside)[0])}: P(zone | s) is defined for a start on the pitch"
        )
    rays = ray_kernel(model)
    log_w = log_mixture_weights(model, weights, n)
    # Only CYL has no closed form of p(s): the scores use its sum over the angle nodes.
    log_start = (
        None
        if rays.closed_form_start
        else log_prob_s(model, s, weights, n_nodes, chunk_rows, n_jobs)
    )

    def run(a: int, b: int) -> np.ndarray:
        rows = None if log_start is None else log_start[a:b]
        return _zone_block(rays, s[a:b], weight_rows(log_w, a, b), rows, n_panel)

    parts = map_chunks(run, n, chunk_rows, n_jobs)
    raw = np.concatenate(parts) if parts else np.empty((0, N_ZONES))
    feasible = raw.sum(axis=1)
    bad = ~(np.isfinite(feasible) & (feasible > 0.0))
    if bad.any():
        raise ValueError(
            f"the feasible mass of {int(bad.sum())} start points is 0 or not finite, the first "
            f"at row {int(np.flatnonzero(bad)[0])}: the model puts no mass on the pitch from "
            "there, so P(zone | s) is not defined"
        )
    return ZoneProbabilities(raw / feasible[:, None], feasible, int(n_panel))


def _length_components(
    rays: LengthRays, s: np.ndarray, theta: np.ndarray, log_radii: np.ndarray
) -> tuple[np.ndarray, Any]:
    """Ray mass of each component of IND, CYL or HIER on a block of starts.

    Returns ``terms`` (n, T, K) and a function ``mass(m)`` -> (n, T, K) with
    Q_k(s, theta, R_m) = exp(c_n) terms mass(m), R_m = exp(``log_radii[:, :, m]``) > 1 and
    c_n one constant per start. ``terms`` is p_k(s, theta) / exp(c_n) times the sign of
    the tail in which the two cdf values are taken (as in ``LengthRays.block``), and
    ``mass`` is the signed difference of these values, so the product is not negative.
    """
    # With weights 1 the log terms are log p_k(s, theta). The largest one is the scale of
    # the start, so every exponential is of a number that is not positive.
    a, mean = rays._log_terms(s, theta, np.zeros(rays.K))
    with np.errstate(invalid="ignore"):
        a -= a.max(axis=(1, 2), keepdims=True)
    terms = np.exp(a, out=a)
    lo = -mean * rays.inv_sigma
    sign = np.where(lo > 0.0, -1.0, 1.0)
    base = ndtr(sign * lo)
    scale = sign * rays.inv_sigma
    terms *= sign

    def mass(m: int) -> np.ndarray:
        x = log_radii[:, :, m, None] - mean
        x *= scale
        ndtr(x, out=x)
        x -= base
        return x

    return terms, mass


def _end_point_components(
    rays: EndPointRays, s: np.ndarray, theta: np.ndarray, radii: np.ndarray
) -> tuple[np.ndarray, Any]:
    """Ray mass of each component of GMM4 on a block of starts.

    As ``_length_components``: Q_k(s, theta, R_m) = exp(c_n) terms mass(m). ``terms`` is
    N(s; m_s, C_ss) c_k exp(-q_min / 2) / A relative to the largest start density, and
    ``mass`` the bracket of the closed form in ``EndPointRays``.
    """
    start = gaussian_logpdf(s, rays.mean_s, rays.cov_ss)
    with np.errstate(invalid="ignore"):
        share = np.exp(start - start.max(axis=1, keepdims=True) + rays.log_c)
    cos, sin = np.cos(theta), np.sin(theta)
    unit = np.stack([cos, sin], axis=-1)
    a = np.stack([cos * cos, cos * sin, sin * sin], axis=-1) @ rays.quadratic_coef
    root = np.sqrt(a)
    d = rays.offset + np.einsum("kij,nj->nki", rays.slope, s)
    beta = unit @ np.einsum("kij,nki->njk", rays.whiten, d)
    beta /= root
    h = np.stack(
        [
            rays.whiten[:, 0, 0] * d[:, :, 1] - rays.whiten[:, 1, 0] * d[:, :, 0],
            -rays.whiten[:, 1, 1] * d[:, :, 0],
        ],
        axis=1,
    )
    terms = unit @ h
    with np.errstate(over="ignore"):
        terms *= terms
    terms *= -0.5
    terms /= a
    np.exp(terms, out=terms)
    terms /= a
    terms *= share[:, None, :]
    lo = root - beta
    sign = np.where(lo > 0.0, -1.0, 1.0)
    base = ndtr(sign * lo)
    with np.errstate(over="ignore"):
        edge = np.exp(-0.5 * lo * lo)
    tail = beta * sign
    tail *= np.sqrt(2.0 * np.pi)

    def mass(m: int) -> np.ndarray:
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
        return cdf

    return terms, mass


def _component_block(rays: LengthRays | EndPointRays, s: np.ndarray, n_panel: int) -> np.ndarray:
    """Zone masses of each component for a block of starts, shape (n, K, 192).

    The pieces of the rays are those of ``_zone_block``. Piece m of ray i adds
    weights_i [Q_k(r_{m+1}) - Q_k(r_m)] to the zone of the piece, for every component k
    at once: a sparse matrix (zone of the piece, ray) times the table (ray, component).
    """
    n, k = s.shape[0], rays.K
    theta, far, node_weights = edge_panel_nodes(s, n_panel)
    radii, zones = ray_segments(s, theta, far)
    if isinstance(rays, EndPointRays):
        terms, mass = _end_point_components(rays, s, theta, radii)
    else:
        with np.errstate(divide="ignore"):
            terms, mass = _length_components(rays, s, theta, np.log(radii))
    n_rays = theta.shape[1]
    ray = np.arange(n * n_rays)
    cell = zones + N_ZONES * np.arange(n)[:, None, None]
    # No length of at least 1 m below the first radius, which is 1 m: Q_k is 0 there.
    inner = np.zeros((n * n_rays, k))
    out = np.zeros((n * N_ZONES, k))
    for m in range(zones.shape[2]):
        outer = mass(m + 1)
        outer *= terms
        outer = outer.reshape(n * n_rays, k)
        # Q_k goes up with R. A negative difference is rounding.
        piece = np.maximum(outer - inner, 0.0)
        # A ray with R_max <= 1 has pieces of length 0 only.
        piece[(radii[:, :, m + 1] <= MIN_PASS_LENGTH).ravel()] = 0.0
        scatter = sparse.csr_array(
            (node_weights.ravel(), (cell[:, :, m].ravel(), ray)),
            shape=(n * N_ZONES, n * n_rays),
        )
        out += scatter @ piece
        inner = outer
    return np.ascontiguousarray(out.reshape(n, N_ZONES, k).transpose(0, 2, 1))


def component_zone_masses(
    model: Any,
    s: np.ndarray,
    n_panel: int = DEFAULT_ZONE_PANEL_NODES,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    n_jobs: int = 1,
) -> np.ndarray:
    """Zone masses M_k(s, zone) of each component alone, shape (N, K, 192).

    P_raw(zone | s) of ``zone_probabilities`` is linear in the mixture weights. With
    Q_k(s, theta, R) the ray mass of component k (weight 1) and c(s) one constant per
    start (the largest component density of the start),

        M_k(s, zone) = sum_i weights_i sum_{pieces of ray i in the zone}
                       [Q_k(s, theta_i, r_out) - Q_k(s, theta_i, r_in)] / c(s),

    on the same nodes and pieces. For any weights w (the K weights of the model; for HIER
    the K parent weights, the child weights stay in the components):

        P(zone | s; w) = sum_k w_k M_k(s, zone) / sum_zone sum_k w_k M_k(s, zone),

    which is ``zone_probabilities(model, s, weights=w).probabilities`` to rounding. The
    constant c(s) leaves the ratio. So the forecasts of many weight settings need one
    pass over the rays. Nothing is clipped, floored or divided here.

    A start off the pitch raises ``ValueError``, as in ``zone_probabilities``.
    """
    s = check_starts(s)
    outside = ~on_pitch(s)
    if outside.any():
        raise ValueError(
            f"{int(outside.sum())} start points are off the pitch (or NaN), the first at row "
            f"{int(np.flatnonzero(outside)[0])}: P(zone | s) is defined for a start on the pitch"
        )
    rays = ray_kernel(model)

    def run(a: int, b: int) -> np.ndarray:
        return _component_block(rays, s[a:b], n_panel)

    parts = map_chunks(run, s.shape[0], chunk_rows, n_jobs)
    return np.concatenate(parts) if parts else np.empty((0, rays.K, N_ZONES))


def total_variation(p: np.ndarray, q: np.ndarray) -> np.ndarray:
    """Total variation distance of the rows of two zone tables: sum_z |p_z - q_z| / 2."""
    return 0.5 * np.abs(np.asarray(p, dtype=float) - np.asarray(q, dtype=float)).sum(axis=-1)


def zone_convergence(
    model: Any,
    s: np.ndarray,
    weights: np.ndarray | None = None,
    tolerance: float = DEFAULT_CONVERGENCE_TOLERANCE,
    first_panel: int = DEFAULT_ZONE_PANEL_NODES,
    max_panel: int = DEFAULT_MAX_PANEL_NODES,
    chunk_rows: int = DEFAULT_CHUNK_ROWS,
    n_jobs: int = 1,
) -> ZoneConvergence:
    """Convergence test of the number of nodes per panel (SPEC section 7.1).

    Starting at ``first_panel`` (the value of G(s) in SPEC section 6), the number of nodes
    per panel n is doubled until the mean over the starts of the total variation distance
    between the zone vectors on n and on 2 n nodes is below ``tolerance``. That n is the
    chosen number. Every doubling is one row of ``steps``, with the mean and the largest
    distance, and ``max_below_tolerance`` says if the largest distance of the last step is
    below the tolerance too. The search stops without success when 2 n would be above
    ``max_panel``.
    """
    if first_panel < 1 or max_panel < 2 * first_panel:
        raise ValueError(
            f"need first_panel >= 1 and max_panel >= 2 first_panel, got {first_panel} "
            f"and {max_panel}"
        )
    s = check_starts(s)

    def table(n_panel: int) -> np.ndarray:
        result = zone_probabilities(
            model, s, weights, n_panel, chunk_rows=chunk_rows, n_jobs=n_jobs
        )
        return result.probabilities

    n_panel = int(first_panel)
    current = table(n_panel)
    steps: list[ConvergenceStep] = []
    converged = False
    while 2 * n_panel <= max_panel:
        doubled = table(2 * n_panel)
        distance = total_variation(current, doubled)
        mean_tv = float(distance.mean()) if distance.size else 0.0
        max_tv = float(distance.max(initial=0.0))
        steps.append(ConvergenceStep(n_panel, 2 * n_panel, mean_tv, max_tv))
        if mean_tv < tolerance:
            converged = True
            break
        n_panel *= 2
        current = doubled
    return ZoneConvergence(
        n_panel=n_panel,
        converged=converged,
        max_below_tolerance=steps[-1].max_tv < tolerance,
        tolerance=float(tolerance),
        n_starts=s.shape[0],
        steps=tuple(steps),
    )
