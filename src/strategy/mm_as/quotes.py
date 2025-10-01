"""Quote generation logic."""
from __future__ import annotations

from math import exp

from core.utils import quantize
from strategy.mm_as.params import AvellanedaStoikovParams


def compute_quotes(
    *,
    params: AvellanedaStoikovParams,
    mid_price: float,
    volatility: float,
    inventory: float,
    lot_size: float,
    tick_size: float,
) -> tuple[float, float, float, float]:
    """Return (bid_px, bid_qty, ask_px, ask_qty)."""

    spread = params.base_spread_ticks * tick_size
    skew = params.gamma * inventory
    adjustment = spread / 2 + volatility * params.kappa
    bid_price = quantize(mid_price - adjustment - skew, tick_size)
    ask_price = quantize(mid_price + adjustment - skew, tick_size)
    base_qty = params.inventory_target or 1.0
    bid_qty = quantize(base_qty * exp(-params.gamma * inventory), lot_size)
    ask_qty = quantize(base_qty * exp(params.gamma * inventory), lot_size)
    return bid_price, bid_qty, ask_price, ask_qty


__all__ = ["compute_quotes"]
