"""Unit tests for Avellaneda–Stoikov quote computation helpers."""

from __future__ import annotations

import importlib

from core.types import OrderSide

quoting = importlib.import_module("strategy.as.quoting")
QuoteConfig = quoting.QuoteConfig
reservation_price = quoting.reservation_price
optimal_half_spread = quoting.optimal_half_spread
make_quote_candidates = quoting.make_quote_candidates


def test_reservation_price_clamped_by_max_shift() -> None:
    config = QuoteConfig(
        tick_size=0.01,
        lot_size=0.001,
        min_spread_ticks=1,
        max_spread_ticks=50,
        max_shift_ticks=5,
    )
    mid = 100.0
    reservation = reservation_price(
        mid=mid,
        inventory=2.0,  # large inventory to force clamp
        gamma=0.5,
        sigma_abs=0.2,
        tau=10.0,
        config=config,
    )
    max_shift = config.max_shift_ticks * config.tick_size
    assert abs(mid - reservation) <= max_shift + 1e-9


def test_optimal_half_spread_respects_tick_bounds() -> None:
    config = QuoteConfig(
        tick_size=0.01,
        lot_size=0.001,
        min_spread_ticks=2,
        max_spread_ticks=6,
        max_shift_ticks=10,
    )
    # Choose parameters that would produce a very large spread without clamps
    half_spread = optimal_half_spread(
        gamma=0.1,
        hazard_k=0.01,
        sigma_abs=0.5,
        tau=120.0,
        config=config,
    )
    assert (
        config.min_spread_ticks * config.tick_size
        <= half_spread
        <= config.max_spread_ticks * config.tick_size
    )


def test_quote_candidates_are_quantised() -> None:
    config = QuoteConfig(
        tick_size=0.1,
        lot_size=0.001,
        min_spread_ticks=1,
        max_spread_ticks=10,
        max_shift_ticks=10,
    )
    mid = 50.0
    reservation = 50.0
    half_spread = 0.35
    sizes = {
        OrderSide.BUY: 0.0054,
        OrderSide.SELL: 0.0087,
    }
    candidates = list(
        make_quote_candidates(
            mid=mid,
            sizes=sizes,
            reservation=reservation,
            half_spread=half_spread,
            config=config,
        )
    )
    assert len(candidates) == 2
    for candidate in candidates:
        assert (
            abs(candidate.price / config.tick_size - round(candidate.price / config.tick_size))
            < 1e-9
        )
        assert (
            abs(candidate.quantity / config.lot_size - round(candidate.quantity / config.lot_size))
            < 1e-9
        )
