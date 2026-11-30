"""Synthetic models and controls shared by the model tests."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from cylmix.em import EMControls
from cylmix.init import InitControls
from cylmix.models import CYL, GMM4, HIER, IND

NUMERICS = Path(__file__).resolve().parents[1] / "configs" / "numerics.yaml"
# Estimation controls of the model tests: those of the simulation study (stop tolerance
# 1e-6, 10 short runs of 20 iterations). The recorded numbers and the sizes of the small
# test sets belong to these values, and this file does not change with the controls of
# the main experiment. The tests of the main controls are in test_configs.py.
FIT_NUMERICS = NUMERICS.with_name("numerics_simulation.yaml")

# Typical size of (s_x, s_y, ell): metres, metres, log metres.
SCALE = np.array([8.0, 6.0, 0.5])
CENTER = np.array([52.0, 34.0, 2.6])


def em_controls(**changes) -> EMControls:
    """Controls of ``FIT_NUMERICS``, with optional overrides for small test data."""
    return replace(EMControls.from_yaml(FIT_NUMERICS), **changes)


def init_controls(**changes) -> InitControls:
    return replace(InitControls.from_yaml(FIT_NUMERICS), **changes)


def random_parts(rng: np.random.Generator, k: int, spread: float = 2.5) -> dict[str, np.ndarray]:
    """Random parameter arrays of a k-component cylindrical mixture in pass-like units."""
    factor = rng.normal(size=(k, 3, 3))
    cov = (factor @ factor.transpose(0, 2, 1) / 3.0 + np.eye(3)) * np.outer(SCALE, SCALE)
    return {
        "weights": rng.dirichlet(np.full(k, 5.0)),
        "alpha": CENTER + spread * SCALE * rng.normal(size=(k, 3)),
        "B": rng.normal(size=(k, 3, 2)) * (0.4 * SCALE)[None, :, None],
        "cov": cov,
        "mu": rng.uniform(-np.pi, np.pi, size=k),
        "kappa": rng.uniform(0.3, 6.0, size=k),
    }


def random_cyl(rng: np.random.Generator, k: int, spread: float = 2.5) -> CYL:
    return CYL(**random_parts(rng, k, spread))


def random_ind(rng: np.random.Generator, k: int, spread: float = 2.5) -> IND:
    parts = random_parts(rng, k, spread)
    return IND(parts["weights"], parts["alpha"], parts["cov"], parts["mu"], parts["kappa"])


def random_hier(rng: np.random.Generator, k: int, n_children: int = 3, spread: float = 2.5) -> HIER:
    """Random hierarchical mixture: k parents in pass-like units, each with its own children."""
    parts = random_parts(rng, k, spread)
    return HIER(
        parts["weights"],
        parts["alpha"],
        parts["cov"],
        rng.dirichlet(np.full(n_children, 4.0), size=k),
        rng.uniform(-np.pi, np.pi, size=(k, n_children)),
        rng.uniform(0.3, 8.0, size=(k, n_children)),
    )


def random_gmm4(
    rng: np.random.Generator,
    k: int,
    spread: float = 20.0,
    pass_scale: float = 12.0,
    cov_scale: float = 6.0,
) -> GMM4:
    """Random mixture on (s, e) in metres: starts on a pitch-like area, passes of some metres.

    ``pass_scale`` is the typical distance between the mean start and the mean end of a
    component and ``cov_scale`` the size of the random part of its covariance.
    """
    factor = rng.normal(size=(k, 4, 4))
    cov = factor @ factor.transpose(0, 2, 1) * cov_scale + 4.0 * np.eye(4)
    start = np.array([52.0, 34.0]) + spread * rng.normal(size=(k, 2))
    means = np.hstack([start, start + pass_scale * rng.normal(size=(k, 2))])
    return GMM4(rng.dirichlet(np.full(k, 5.0)), means, cov)


def unit(theta: np.ndarray) -> np.ndarray:
    """u(theta) = (cos theta, sin theta), shape (..., 2)."""
    return np.stack([np.cos(theta), np.sin(theta)], axis=-1)
