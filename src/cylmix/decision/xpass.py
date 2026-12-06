"""Completion probability of a pass by Bayes' rule from two class densities (SPEC 7.3).

Each family is fitted two times: ``model_completed`` on the completed training passes
(class 1) and ``model_failed`` on the failed ones (class 0). With the prior pi_1 (the
training completion rate) and pi_0 = 1 - pi_1, the log-odds of a pass x are

    d(x) = log pi_1 + log p_1(x) - log pi_0 - log p_0(x),

and the forecast is

    P(complete | x) = pi_1 p_1(x) / (pi_1 p_1(x) + pi_0 p_0(x)) = 1 / (1 + exp(-d(x))).

Three inputs (the internal key first, then the name a reader sees):

- ``full``, "full": x = (s, ell, theta), with the fitted densities p_c(s, ell, theta);
- ``prepass``, "start + direction": x = (s, theta), with
  p_c(s, theta) = integral of p_c(s, ell, theta) d ell over all ell, from the same two
  fits. The recorded length of a failed pass is cut by the interception, so this input
  leaves the length out. ``log_odds_prepass`` has no argument for ell, r or the end
  point: no step of it can read them.
- ``start``, "start only" (SPEC 7.5, amendment 12): x = s, with
  p_c(s) = integral of p_c(s, ell, theta) d ell d theta, from the same two fits.
  IND and HIERF: the Gaussian start block of each component; GMM4: the marginal
  Gaussian of (s_x, s_y) of each component; CYL:
  sum_j pi_j integral N(s; alpha_j[1:2] + B_j[1:2] u(theta), S_j[1:2, 1:2])
  vM(theta; mu_j, kappa_j) d theta on the 720 angle nodes of SPEC section 6.
  ``log_odds_start`` has no argument for theta, ell, r or the end point.

The two inputs of Phase 6B are ``INPUT_KINDS``; ``ALL_INPUTS`` adds the start-only input.

All densities are the fitted ones in the common measure, with no pitch conditioning.
Before any metric the probability is clipped to [1e-12, 1 - 1e-12], and the number of
clipped passes is kept with the forecast.

Conventions: ``z`` (N, 3) = (s_x, s_y, ell), ``s`` (N, 2), ``theta`` (N,) in radians.
"""

from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal, get_args

import numpy as np
from scipy.special import expit

from cylmix.models import model_from_json
from cylmix.scoring import DEFAULT_THETA_NODES, log_prob_s

InputKind = Literal["full", "prepass", "start"]
ALL_INPUTS: tuple[str, ...] = get_args(InputKind)
# The inputs of Phase 6B (SPEC 7.3); the label shuffle and its table keep these two.
INPUT_KINDS: tuple[str, ...] = ("full", "prepass")
START = "start"
# The names a reader sees (SPEC 7.5, "Words"); the keys stay in files and code.
INPUT_LABELS: dict[str, str] = {
    "full": "full",
    "prepass": "start + direction",
    "start": "start only",
}
# Angle nodes of p(s) of CYL: the shifted periodic rule of SPEC section 6 (amendment 2).
START_THETA_NODES = DEFAULT_THETA_NODES
# Clip of SPEC 7.3: the log-loss of a probability of exactly 0 or 1 is infinite.
P_FLOOR = 1.0e-12
P_CEILING = 1.0 - 1.0e-12
# Class names in the model file names ``<NAME>__<class>.json``.
COMPLETED, FAILED = "completed", "failed"
_DIM_S, _DIM_Z = 2, 3
# Starts per block of the angle sum of CYL (memory only, no effect on the values).
_START_CHUNK_ROWS = 256


@dataclass(frozen=True)
class ClassModels:
    """The two fits of one forecaster: completed passes (class 1) and failed passes (class 0)."""

    name: str
    completed: Any
    failed: Any


@dataclass(frozen=True)
class XPassForecast:
    """Forecast P(complete | x) of N passes.

    ``probability`` (N,) is clipped to [1e-12, 1 - 1e-12] and ``log_odds`` (N,) is d(x)
    before any clip. ``n_clipped`` counts the passes whose probability was outside that
    range. ``n_nonfinite`` counts the passes whose log-odds are not finite: +inf or -inf
    (one class density is 0: the probability is 1 or 0 and is clipped) or NaN (both class
    densities are 0, or an input is not finite: the probability stays NaN and is not
    counted as clipped).
    """

    probability: np.ndarray
    log_odds: np.ndarray
    n_clipped: int
    n_nonfinite: int


def class_model_paths(name: str, folder: str | Path) -> tuple[Path, Path]:
    """Files of the two class fits: ``<name>__completed.json`` and ``<name>__failed.json``."""
    folder = Path(folder)
    return folder / f"{name}__{COMPLETED}.json", folder / f"{name}__{FAILED}.json"


def load_class_models(name: str, folder: str | Path) -> ClassModels:
    """Read the pair of class models of the forecaster ``name`` (for example ``CYL-8``).

    SPEC 7.3 fits both classes with the same family and the same K, so a pair that differs
    in one of them raises ``ValueError``.
    """
    completed_file, failed_file = class_model_paths(name, folder)
    completed = model_from_json(completed_file.read_text())
    failed = model_from_json(failed_file.read_text())
    if type(completed) is not type(failed) or completed.K != failed.K:
        raise ValueError(
            f"the class models of {name!r} differ: {type(completed).__name__}-{completed.K} "
            f"and {type(failed).__name__}-{failed.K}"
        )
    return ClassModels(name=name, completed=completed, failed=failed)


def log_prior_odds(prior_completed: float) -> float:
    """log pi_1 - log pi_0 with pi_0 = 1 - pi_1, for 0 < pi_1 < 1 (SPEC 7.3)."""
    prior = float(prior_completed)
    if not 0.0 < prior < 1.0:
        raise ValueError(f"the prior of a completed pass must be in (0, 1), got {prior_completed}")
    return float(np.log(prior) - np.log1p(-prior))


def _checked(x: np.ndarray, theta: np.ndarray, dim: int, what: str) -> tuple[np.ndarray, ...]:
    x = np.asarray(x, dtype=float)
    theta = np.asarray(theta, dtype=float)
    if x.ndim != 2 or x.shape[1] != dim or theta.shape != (x.shape[0],):
        raise ValueError(f"expected {what} (N, {dim}) and theta (N,), got {x.shape}, {theta.shape}")
    return x, theta


def _odds(log_completed: np.ndarray, log_failed: np.ndarray, prior_completed: float) -> np.ndarray:
    # Both densities 0 give -inf - (-inf): a NaN, counted later as non-finite.
    with np.errstate(invalid="ignore"):
        return log_prior_odds(prior_completed) + (log_completed - log_failed)


def log_odds_full(
    model_completed: Any,
    model_failed: Any,
    prior_completed: float,
    z: np.ndarray,
    theta: np.ndarray,
) -> np.ndarray:
    """d(x) = log pi_1 + log p_1(s, ell, theta) - log pi_0 - log p_0(s, ell, theta), shape (N,).

    The full input of SPEC 7.3: ``z`` (N, 3) = (s_x, s_y, ell) and ``theta`` (N,).
    """
    z, theta = _checked(z, theta, _DIM_Z, "z")
    return _odds(
        model_completed.log_prob(z, theta), model_failed.log_prob(z, theta), prior_completed
    )


def log_odds_prepass(
    model_completed: Any,
    model_failed: Any,
    prior_completed: float,
    s: np.ndarray,
    theta: np.ndarray,
) -> np.ndarray:
    """d(x) = log pi_1 + log p_1(s, theta) - log pi_0 - log p_0(s, theta), shape (N,).

    The start + direction input of SPEC 7.3: ``s`` (N, 2) and ``theta`` (N,) only.
    p_c(s, theta) = integral of p_c(s, ell, theta) d ell over all ell is the closed form
    ``log_prob_s_theta`` of each class model. An array with a length column is refused.
    """
    s, theta = _checked(s, theta, _DIM_S, "s")
    return _odds(
        model_completed.log_prob_s_theta(s, theta),
        model_failed.log_prob_s_theta(s, theta),
        prior_completed,
    )


def log_prob_start(
    model: Any, s: np.ndarray, n_nodes: int = START_THETA_NODES, n_jobs: int = 1
) -> np.ndarray:
    """log p(s), shape (N,), the start density of one class fit (SPEC 7.5, "start only").

    IND, HIERF: log sum_j pi_j N(s; m_j[1:2], S_j[1:2, 1:2]); GMM4: the same with the
    (s_x, s_y) block of each component; CYL: log sum_j pi_j sum_k (2 pi / n)
    N(s; alpha_j[1:2] + B_j[1:2] u(theta_k), S_j[1:2, 1:2]) vM(theta_k; mu_j, kappa_j) on
    the nodes theta_k = -pi + (k + 1/2) 2 pi / n (``cylmix.scoring.log_prob_s``, the
    location part A of SPEC section 6). Only ``s`` enters.
    """
    s = np.asarray(s, dtype=float)
    if s.ndim != 2 or s.shape[1] != _DIM_S:
        raise ValueError(f"expected s (N, {_DIM_S}), got {s.shape}")
    return log_prob_s(model, s, n_nodes=n_nodes, chunk_rows=_START_CHUNK_ROWS, n_jobs=n_jobs)


def log_odds_start(
    model_completed: Any,
    model_failed: Any,
    prior_completed: float,
    s: np.ndarray,
    *,
    n_jobs: int = 1,
) -> np.ndarray:
    """d(x) = log pi_1 + log p_1(s) - log pi_0 - log p_0(s), shape (N,).

    The start-only input of SPEC 7.5: ``s`` (N, 2) only. The function has no argument
    for theta, ell, r or the end point; an array with more than two columns is refused.
    """
    return _odds(
        log_prob_start(model_completed, s, n_jobs=n_jobs),
        log_prob_start(model_failed, s, n_jobs=n_jobs),
        prior_completed,
    )


def log_odds(
    model_completed: Any,
    model_failed: Any,
    prior_completed: float,
    x: np.ndarray,
    theta: np.ndarray | None = None,
    *,
    input: InputKind,
    n_jobs: int = 1,
) -> np.ndarray:
    """Log-odds d(x) of SPEC 7.3 and 7.5 for one of the three inputs, shape (N,).

    ``input="full"`` needs ``x`` = z (N, 3) and theta, ``input="prepass"`` needs
    ``x`` = s (N, 2) and theta, and ``input="start"`` needs ``x`` = s (N, 2) and no theta.
    Nothing is cut from ``x`` here: a z given to the start + direction input raises
    ``ValueError``, so the caller must drop the length before the call. ``n_jobs`` is
    used by the angle sum of the start-only input only.
    """
    if input == START:
        if theta is not None:
            raise ValueError("the start-only input takes no direction (theta must be None)")
        return log_odds_start(model_completed, model_failed, prior_completed, x, n_jobs=n_jobs)
    if input not in INPUT_KINDS:
        raise ValueError(f"unknown input {input!r}, expected one of {ALL_INPUTS}")
    if theta is None:
        raise ValueError(f"the {input} input needs theta")
    if input == "full":
        return log_odds_full(model_completed, model_failed, prior_completed, x, theta)
    return log_odds_prepass(model_completed, model_failed, prior_completed, x, theta)


def probability_from_log_odds(log_odds: np.ndarray) -> XPassForecast:
    """P = 1 / (1 + exp(-d)), clipped to [1e-12, 1 - 1e-12] (SPEC 7.3).

    ``expit`` has no overflow for a large |d|: d = 800 gives 1 and d = -800 gives 0, and
    both are clipped. A NaN stays a NaN.
    """
    d = np.asarray(log_odds, dtype=float)
    raw = expit(d)
    with np.errstate(invalid="ignore"):
        clipped = (raw < P_FLOOR) | (raw > P_CEILING)
    return XPassForecast(
        probability=np.clip(raw, P_FLOOR, P_CEILING),
        log_odds=d,
        n_clipped=int(clipped.sum()),
        n_nonfinite=int((~np.isfinite(d)).sum()),
    )


def completion_probability(
    model_completed: Any,
    model_failed: Any,
    prior_completed: float,
    x: np.ndarray,
    theta: np.ndarray | None = None,
    *,
    input: InputKind,
    n_jobs: int = 1,
) -> XPassForecast:
    """P(complete | x) = pi_1 p_1(x) / (pi_1 p_1(x) + pi_0 p_0(x)) by its log-odds (SPEC 7.3).

    ``x`` is z (N, 3) for ``input="full"`` and s (N, 2) for ``input="prepass"`` and
    ``input="start"`` (the last one without theta), as in ``log_odds``.
    """
    return probability_from_log_odds(
        log_odds(
            model_completed, model_failed, prior_completed, x, theta, input=input, n_jobs=n_jobs
        )
    )
