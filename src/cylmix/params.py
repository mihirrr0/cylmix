"""Free-parameter counts of the mixture families.

A pass is x = (z, theta) with z = (s_x, s_y, log r) in R^3 and theta on the circle.
All families are compared at an equal number of free parameters, so the count must
be the same everywhere it is used.
"""

import operator

FAMILIES: tuple[str, ...] = ("IND", "CYL", "HIERF", "HIERI", "GMM4")

# z = (s_x, s_y, log r)
DIM_LINEAR = 3
# u(theta) = (cos theta, sin theta), the regressor of the cylindrical model
DIM_CIRCULAR_EMBEDDING = 2
# (s_x, s_y, e_x, e_y), the input of the Gaussian reference model
DIM_GMM4 = 4
# location mu and concentration kappa
N_VON_MISES = 2


def _n_mean(d: int) -> int:
    """Free entries of a mean vector in R^d."""
    return d


def _n_covariance(d: int) -> int:
    """Free entries of a symmetric d x d covariance matrix: d (d + 1) / 2."""
    return d * (d + 1) // 2


def _n_regression(d: int, m: int) -> int:
    """Free entries of a d x m regression matrix B."""
    return d * m


def n_component_params(family: str, L: int = 3) -> int:
    """Free parameters c of one mixture component.

    IND:   mean (3) + covariance (6) + von Mises (2)               = 11
    CYL:   IND + regression matrix B in R^{3x2} (6)                = 17
    HIER:  mean (3) + covariance (6) + child weights (L - 1)
           + L von Mises (2 L)                                     = 17 for L = 3
    GMM4:  mean (4) + covariance (10)                              = 14

    HIERF and HIERI have the same density and differ only in how they are fitted,
    so they share one count. HIER with L = 1 is the IND family. ``L`` is used only
    by the two HIER families.
    """
    L = operator.index(L)
    if L < 1:
        raise ValueError(f"L must be at least 1, got {L}")

    gaussian = _n_mean(DIM_LINEAR) + _n_covariance(DIM_LINEAR)
    if family == "IND":
        return gaussian + N_VON_MISES
    if family == "CYL":
        return gaussian + _n_regression(DIM_LINEAR, DIM_CIRCULAR_EMBEDDING) + N_VON_MISES
    if family in ("HIERF", "HIERI"):
        child_weights = L - 1
        return gaussian + child_weights + L * N_VON_MISES
    if family == "GMM4":
        return _n_mean(DIM_GMM4) + _n_covariance(DIM_GMM4)
    raise ValueError(f"unknown family {family!r}, expected one of {FAMILIES}")


def n_params(family: str, K: int, L: int = 3) -> int:
    """Free parameters q of a K-component mixture: q = (K - 1) + K * c.

    (K - 1) counts the mixture weights, which sum to 1. c is the per-component
    count of ``n_component_params``: 11 for IND, 17 for CYL, 3 + 6 + (L - 1) + 2 L
    for HIERF and HIERI, 14 for GMM4.

    Raises ``ValueError`` for an unknown family, K < 1 or L < 1.
    """
    K = operator.index(K)
    if K < 1:
        raise ValueError(f"K must be at least 1, got {K}")
    c = n_component_params(family, L)
    return (K - 1) + K * c
