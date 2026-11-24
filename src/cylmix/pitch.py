"""Pitch geometry: the feasible set of SPEC section 6 and the zone grid of section 7.1.

The pitch is the closed rectangle [0, 105] x [0, 68] in metres. A pass is feasible if it
starts on the pitch, ends on the pitch and is at least 1 m long.

Conventions: a point is an array (..., 2) = (x, y), ``theta`` is in radians and
u(theta) = (cos theta, sin theta).
"""

from functools import lru_cache

import numpy as np

PITCH_LENGTH = 105.0
PITCH_WIDTH = 68.0
MIN_PASS_LENGTH = 1.0
ZONES_X = 16
ZONES_Y = 12
N_ZONES = ZONES_X * ZONES_Y
# Gauss-Legendre nodes on each of the 8 panels of the edge-panel rule (SPEC section 6).
PANEL_NODES = 180
N_PANELS = 8

# A direction component below this value is taken as zero. The doubles next to pi and
# pi / 2 have a sine and a cosine of about 1e-16, not 0, so without this a pass along a
# touchline in the direction theta = pi would point off the pitch by 1e-16 rad.
_AXIS_TOLERANCE = 4.0 * float(np.finfo(float).eps)


def _exit_distance(position: np.ndarray, velocity: np.ndarray, size: float) -> np.ndarray:
    """Largest t >= 0 with 0 <= position + t velocity <= size, for 0 <= position <= size."""
    velocity = np.where(np.abs(velocity) < _AXIS_TOLERANCE, 0.0, velocity)
    safe = np.where(velocity == 0.0, 1.0, velocity)
    forward = (size - position) / safe
    backward = -position / safe
    return np.where(velocity > 0.0, forward, np.where(velocity < 0.0, backward, np.inf))


def on_pitch(points: np.ndarray) -> np.ndarray:
    """True where 0 <= x <= 105 and 0 <= y <= 68. The border belongs to the pitch."""
    points = np.asarray(points, dtype=float)
    x, y = points[..., 0], points[..., 1]
    return (x >= 0.0) & (x <= PITCH_LENGTH) & (y >= 0.0) & (y <= PITCH_WIDTH)


def r_max(s: np.ndarray, theta: np.ndarray) -> np.ndarray:
    """R_max(s, theta) = sup{t >= 0 : s + t u(theta) on the pitch} (SPEC section 6).

    ``s`` (..., 2) broadcasts against ``theta`` (...). The pitch is convex, so the ray
    leaves it one time: R_max is the smaller of the exit distances along x and along y.
    A start on the border that points outward gives 0. A direction along one axis has no
    exit along the other axis (the distance there is infinite). A direction within about
    1e-15 rad of an axis counts as along that axis.

    A start off the pitch gives 0: no pass from there is feasible, and every feasible
    mass that is built on R_max is then 0.
    """
    s = np.asarray(s, dtype=float)
    theta = np.asarray(theta, dtype=float)
    x, y = s[..., 0], s[..., 1]
    along_x = _exit_distance(x, np.cos(theta), PITCH_LENGTH)
    along_y = _exit_distance(y, np.sin(theta), PITCH_WIDTH)
    out = np.minimum(along_x, along_y)
    return np.where(on_pitch(s), out, 0.0)


def is_feasible(
    s: np.ndarray, ell: np.ndarray, theta: np.ndarray, tolerance: float = 0.0
) -> np.ndarray:
    """Membership of the feasible set: start on the pitch, end on the pitch, r >= 1 m.

    r = exp(ell) and the end point is e = s + r u(theta). ``s`` (..., 2) broadcasts
    against ``ell`` and ``theta`` (...).

    ``tolerance`` (metres) widens the tests of the end point and of the length. The end
    point of a recorded pass that ends on the border is rebuilt here from (s, ell, theta)
    and can fall outside by one rounding step. Use a small positive value to count such
    passes as feasible. The default 0 is the exact set.
    """
    s = np.asarray(s, dtype=float)
    theta = np.asarray(theta, dtype=float)
    r = np.exp(np.asarray(ell, dtype=float))
    e_x = s[..., 0] + r * np.cos(theta)
    e_y = s[..., 1] + r * np.sin(theta)
    end_on_pitch = (
        (e_x >= -tolerance)
        & (e_x <= PITCH_LENGTH + tolerance)
        & (e_y >= -tolerance)
        & (e_y <= PITCH_WIDTH + tolerance)
    )
    return on_pitch(s) & end_on_pitch & (r >= MIN_PASS_LENGTH - tolerance)


def zone_edges() -> tuple[np.ndarray, np.ndarray]:
    """Edges of the 16 x 12 zone grid: ``x_edges`` (17,) and ``y_edges`` (13,), in metres."""
    x_edges = PITCH_LENGTH * np.arange(ZONES_X + 1) / ZONES_X
    y_edges = PITCH_WIDTH * np.arange(ZONES_Y + 1) / ZONES_Y
    return x_edges, y_edges


def zone_index(points: np.ndarray) -> np.ndarray:
    """Zone of each point, 0 to 191 (SPEC section 7.1).

    i_x = min(floor(16 x / 105), 15), i_y = min(floor(12 y / 68), 11) and the index is
    12 i_x + i_y. A point on the far border belongs to the last cell. A point off the
    pitch, or one with a NaN coordinate, gets -1.
    """
    points = np.asarray(points, dtype=float)
    inside = on_pitch(points)
    # Points off the pitch are replaced by the origin so that the casts below are defined.
    x = np.where(inside, points[..., 0], 0.0)
    y = np.where(inside, points[..., 1], 0.0)
    i_x = np.minimum(np.floor(ZONES_X * x / PITCH_LENGTH), ZONES_X - 1).astype(np.int64)
    i_y = np.minimum(np.floor(ZONES_Y * y / PITCH_WIDTH), ZONES_Y - 1).astype(np.int64)
    return np.where(inside, ZONES_Y * i_x + i_y, -1)


def theta_nodes(n: int) -> tuple[np.ndarray, float]:
    """Nodes theta_k = -pi + (k + 1/2) 2 pi / n, k = 0..n-1, and their weight 2 pi / n.

    The periodic trapezoid rule shifted by half a step (SPEC section 6). For an n that is
    a multiple of 4 no node points along a pitch edge.
    """
    if n < 1:
        raise ValueError(f"the number of nodes must be at least 1, got {n}")
    weight = 2.0 * np.pi / n
    return -np.pi + (np.arange(n) + 0.5) * weight, weight


@lru_cache(maxsize=8)
def _gauss_legendre(n: int) -> tuple[np.ndarray, np.ndarray]:
    nodes, weights = np.polynomial.legendre.leggauss(n)
    nodes.setflags(write=False)
    weights.setflags(write=False)
    return nodes, weights


def edge_panel_nodes(
    s: np.ndarray, n_per_panel: int = PANEL_NODES
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Nodes of the edge-panel rule for an integral over the direction (SPEC section 6).

    For starts ``s`` (N, 2) returns ``theta`` (N, T), ``r_max`` (N, T) and ``weights``
    (N, T), T = 8 ``n_per_panel``, such that for a function f(theta, R_max(s, theta))
    that is 0 when R_max <= 1 (no pass of at least 1 m on the ray):

        integral over the circle of f d theta = sum_i weights_i f(theta_i, r_max_i).

    The circle is cut at the directions of the four corners. A panel is one pitch edge E
    (outward normal direction theta_E = 0 for x = 105, pi / 2 for y = 68, pi for x = 0,
    -pi / 2 for y = 0, at the distance d from s) and one side sigma = +1 or -1: the
    directions theta = theta_E + sigma psi, 0 <= psi <= atan(a / d), with a the distance
    along the edge from the foot of s to the corner on that side (sigma = +1 is the side
    of increasing theta). On a panel the ray ends on E, so R_max = d / cos psi. With
    psi = atan(sinh w): R_max = d cosh w and d psi = dw / cosh w, on w_lo <= w <= w_hi,
    w_hi = asinh(a / d), and w_lo = 0 for d >= 1, else acosh(1 / d) (below it
    R_max < 1). The Gauss-Legendre rule with nodes x_i and weights g_i on [-1, 1] gives

        w_i = w_lo + (w_hi - w_lo) (x_i + 1) / 2,   theta_i = theta_E + sigma atan(sinh w_i),
        r_max_i = d cosh w_i,   weights_i = (w_hi - w_lo) / 2 * g_i / cosh w_i.

    The columns run panel by panel: edge 0 side +, edge 0 side -, edge 1 side +, ...
    ``theta`` is not wrapped: it lies in [-pi, 3 pi / 2].

    An empty panel has weights 0, r_max 0 and theta = theta_E: d = 0 (start on the
    edge), a = 0 (start on the next edge), w_lo >= w_hi (no ray of 1 m ends on this side
    of the edge), a start off the pitch, and a distance d below about 1e-306 m, where
    a / d overflows (the panel is then smaller than 1e-300 rad).
    """
    s = np.asarray(s, dtype=float)
    if s.ndim != 2 or s.shape[1] != 2:
        raise ValueError(f"expected s (N, 2), got {s.shape}")
    if n_per_panel < 1:
        raise ValueError(f"the number of nodes per panel must be at least 1, got {n_per_panel}")
    x, y = s[:, 0], s[:, 1]
    right, top = PITCH_LENGTH - x, PITCH_WIDTH - y
    # Edges in the order x = 105, y = 68, x = 0, y = 0.
    normal = np.array([0.0, 0.5 * np.pi, np.pi, -0.5 * np.pi])
    d = np.stack([right, top, x, y], axis=1)[:, :, None]
    # Distance to the corner on the side of increasing theta, then on the other side.
    a = np.stack(
        [np.stack([top, x, y, right], axis=1), np.stack([y, right, top, x], axis=1)], axis=2
    )
    side = np.array([1.0, -1.0])
    with np.errstate(divide="ignore", invalid="ignore", over="ignore"):
        w_hi = np.arcsinh(a / d)
        # acosh(1 / d) = log((1 + sqrt(1 - d^2)) / d), in a form that keeps its precision
        # for d next to 1 (there 1 - d is exact and acosh has an infinite slope).
        ratio = d / MIN_PASS_LENGTH
        w_short = np.log1p(np.sqrt((1.0 - ratio) * (1.0 + ratio))) - np.log(ratio)
        w_lo = np.where(d >= MIN_PASS_LENGTH, 0.0, w_short)
        valid = (
            on_pitch(s)[:, None, None]
            & (d > 0.0)
            & np.isfinite(w_hi)
            & np.isfinite(w_lo)
            & (w_lo < w_hi)
        )
    w_lo = np.where(valid, w_lo, 0.0)
    w_hi = np.where(valid, w_hi, 0.0)
    nodes, gauss = _gauss_legendre(n_per_panel)
    half = 0.5 * (w_hi - w_lo)[..., None]
    w = w_lo[..., None] + half * (nodes + 1.0)
    cosh = np.cosh(w)
    theta = normal[:, None, None] + side[:, None] * np.arctan(np.sinh(w))
    radius = np.where(valid[..., None], d[..., None] * cosh, 0.0)
    weights = half * gauss / cosh
    shape = (s.shape[0], N_PANELS * n_per_panel)
    return theta.reshape(shape), radius.reshape(shape), weights.reshape(shape)
