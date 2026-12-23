"""Quote computation helpers for Avellaneda–Stoikov V1."""

from __future__ import annotations

from dataclasses import dataclass
from math import log
from typing import Iterable, Mapping

from core.types import OrderSide
from core.utils import quantize


@dataclass
class QuoteConfig:
    tick_size: float
    lot_size: float
    min_spread_ticks: int
    max_spread_ticks: int
    max_shift_ticks: int
    spread_scale: float = 1.0


@dataclass
class QuoteCandidate:
    side: OrderSide
    price: float
    quantity: float
    delta_ticks: int
    reservation: float | None = None
    half_spread: float | None = None
    metadata: dict[str, float | str] | None = None


def reservation_price(
    *,
    mid: float,
    inventory: float,
    gamma: float,
    sigma_abs: float,
    tau: float,
    config: QuoteConfig,
) -> float:
    """Compute reservation price with inventory skew bounded by max_shift_ticks.

    ``sigma_abs`` is the absolute volatility (price units per sqrt(second)).
    """

    gamma = max(gamma, 1e-8)
    tau = max(tau, 1e-6)
    sigma_abs = max(sigma_abs, 0.0)
    shift = inventory * gamma * (sigma_abs**2) * tau
    max_shift = config.max_shift_ticks * config.tick_size
    if shift > max_shift:
        shift = max_shift
    elif shift < -max_shift:
        shift = -max_shift
    return mid - shift


def optimal_half_spread(
    *,
    gamma: float,
    hazard_k: float,
    sigma_abs: float,
    tau: float,
    config: QuoteConfig,
) -> float:
    """Demi-spread optimal (price units) clampé entre bornes min/max."""

    gamma = max(gamma, 1e-8)
    hazard_k = max(hazard_k, 1e-8)
    tau = max(tau, 1e-6)
    sigma_abs = max(sigma_abs, 0.0)

    intrinsic = (1.0 / gamma) * log(1.0 + gamma / hazard_k)
    diffusion = 0.5 * gamma * (sigma_abs**2) * tau
    half_spread = (intrinsic + diffusion) * max(config.spread_scale, 0.1)

    min_spread = config.min_spread_ticks * config.tick_size
    max_spread = config.max_spread_ticks * config.tick_size
    if half_spread < min_spread:
        half_spread = min_spread
    elif half_spread > max_spread:
        half_spread = max_spread
    return half_spread


def make_quote_candidates(
    *,
    mid: float,
    sizes: dict[OrderSide, float],
    reservation: float,
    half_spread: float,
    config: QuoteConfig,
    custom_prices: Mapping[OrderSide, float] | None = None,
    metadata: Mapping[OrderSide, Mapping[str, float | str]] | None = None,
) -> Iterable[QuoteCandidate]:
    """Build quantised quote candidates for each side."""

    tick = config.tick_size
    lot = config.lot_size
    for side in (OrderSide.BUY, OrderSide.SELL):
        qty = max(0.0, sizes.get(side, 0.0))
        if qty <= 0:
            continue
        qty_q = quantize(qty, lot)
        if qty_q <= 0:
            continue
        if custom_prices and side in custom_prices:
            raw_price = custom_prices[side]
        elif side is OrderSide.BUY:
            raw_price = reservation - half_spread
        else:
            raw_price = reservation + half_spread
        price_q = quantize(raw_price, tick, up=side is OrderSide.SELL)
        if side is OrderSide.BUY:
            delta_raw = (reservation - price_q) / tick
        else:
            delta_raw = (price_q - reservation) / tick
        delta_ticks = max(int(round(delta_raw)), 0)
        meta = metadata.get(side) if metadata else None
        yield QuoteCandidate(
            side=side,
            price=price_q,
            quantity=qty_q,
            delta_ticks=delta_ticks,
            reservation=reservation,
            half_spread=half_spread,
            metadata=dict(meta) if meta is not None else None,
        )


__all__ = [
    "QuoteConfig",
    "QuoteCandidate",
    "reservation_price",
    "optimal_half_spread",
    "make_quote_candidates",
]
