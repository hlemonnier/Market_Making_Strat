"""Helpers for solving risk-aversion parameters."""
from __future__ import annotations

import logging
import math


LOGGER = logging.getLogger(__name__)

_EPS = 1e-12


def solve_gamma_for_target(
    *,
    delta_target: float,
    sigma_abs: float,
    tau: float,
    k: float,
    initial: float | None = None,
    min_gamma: float = 1e-7,
    max_gamma: float = 1e-3,
    iterations: int = 1,
) -> float:
    """Solve for gamma such that the optimal half-spread matches ``delta_target``.

    Uses a single Newton refinement step by default, falling back to the
    heuristic initial guess when the derivative is ill-defined.
    """

    delta_target = max(delta_target, 0.0)
    sigma_abs = max(sigma_abs, _EPS)
    tau = max(tau, _EPS)
    k = max(k, _EPS)
    min_gamma = max(min_gamma, _EPS)
    max_gamma = max(max_gamma, min_gamma)

    denom = max((sigma_abs ** 2) * tau, _EPS)
    gamma = initial if initial and initial > 0 else (2.0 * delta_target) / denom
    gamma = min(max(gamma, min_gamma), max_gamma)

    for _ in range(max(iterations, 0)):
        if gamma <= min_gamma or gamma >= max_gamma:
            break
        log_term = math.log1p(gamma / k)
        f_val = (log_term / gamma) + 0.5 * gamma * (sigma_abs ** 2) * tau - delta_target
        denom_term = gamma * gamma
        if denom_term <= _EPS:
            break
        derivative = ((gamma / (k + gamma)) - log_term) / denom_term + 0.5 * (sigma_abs ** 2) * tau
        if abs(derivative) <= _EPS:
            break
        gamma_next = gamma - f_val / derivative
        if not math.isfinite(gamma_next):
            LOGGER.debug("Gamma Newton step produced non-finite value; keeping current gamma.")
            break
        if gamma_next <= 0:
            gamma_next = min_gamma
        gamma = min(max(gamma_next, min_gamma), max_gamma)

    return gamma


__all__ = ["solve_gamma_for_target"]
