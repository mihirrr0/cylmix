"""Synthetic models and controls shared by the model tests."""

from dataclasses import replace
from pathlib import Path

import numpy as np

from cylmix.em import EMControls
from cylmix.init import InitControls
from cylmix.models import CYL, HIER, IND

NUMERICS = Path(__file__).resolve().parents[1] / "configs" / "numerics.yaml"

# Typical size of (s_x, s_y, ell): metres, metres, log metres.
SCALE = np.array([8.0, 6.0, 0.5])
CENTER = np.array([52.0, 34.0, 2.6])


def em_controls(**changes) -> EMControls:
    """Controls of the config file, with optional overrides for small test data."""
    return replace(EMControls.from_yaml(NUMERICS), **changes)


def init_controls(**changes) -> InitControls:
    return replace(InitControls.from_yaml(NUMERICS), **changes)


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


def unit(theta: np.ndarray) -> np.ndarray:
    """u(theta) = (cos theta, sin theta), shape (..., 2)."""
    return np.stack([np.cos(theta), np.sin(theta)], axis=-1)
