"""Helpers for solving risk-aversion parameters."""

from __future__ import annotations

_EPS = 1e-12


def gamma_for_inventory_shift(
    *, shift: float, inventory: float, sigma_abs: float, tau: float
) -> float:
    """Return the gamma that moves the reservation price by ``shift`` at ``inventory``.

    Inverts ``shift = inventory * gamma * sigma_abs**2 * tau``, with prices in quote currency
    and ``sigma_abs`` per square root of a second.
    """

    return max(shift, 0.0) / max(inventory * sigma_abs**2 * tau, _EPS)


__all__ = ["gamma_for_inventory_shift"]
