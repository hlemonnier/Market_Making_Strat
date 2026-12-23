"""Quotes must be derived from the real top of book, in consistent units.

Failure modes covered:
- a depth diff for a deep level replaces the best bid or ask, which moves the mid
- the OFI gate compares a normalised value with a raw quantity
- ask quotes round down, inside the spread the model asked for
- the latency offset tightens quotes when the market falls
"""

from __future__ import annotations

import importlib
from datetime import timedelta
from types import SimpleNamespace
from typing import Any

import pytest

from core.types import EventType, MarketDataEvent, OrderSide
from tests.offline_market import SYMBOL, T0, VENUE, bbo, depth

FeatureExtractor = importlib.import_module("strategy.as.features").FeatureExtractor
controller_mod = importlib.import_module("strategy.as.controller")
quoting = importlib.import_module("strategy.as.quoting")
LatencyConfig = importlib.import_module("strategy.as.config_v15").LatencyConfig


def _features() -> Any:
    return FeatureExtractor(half_life_s=60.0, floor=1e-6, ceil=5e-2, tick_size=0.01)


def test_deep_depth_updates_do_not_move_the_top_of_book() -> None:
    features = _features()
    features.update(
        MarketDataEvent(
            type=EventType.DEPTH_SNAPSHOT,
            symbol=SYMBOL,
            venue=VENUE,
            ts_event=T0,
            ts_ingest=T0,
            payload={"bids": [[100.0, 1.0], [99.0, 9.0]], "asks": [[100.1, 2.0]]},
        )
    )
    assert features.mid == pytest.approx(100.05)
    features.update(bbo(100.0, 100.1, ts=T0 + timedelta(milliseconds=10)))
    features.update(
        depth(1, 2, bids=[(95.0, 5.0)], asks=[(110.0, 0.0)], ts=T0 + timedelta(milliseconds=20))
    )
    snapshot = features.snapshot()
    assert (snapshot.bid, snapshot.ask) == (100.0, 100.1)
    assert snapshot.sigma == pytest.approx(1e-6)


def test_ofi_threshold_does_not_depend_on_the_size_unit() -> None:
    def run(unit: float) -> Any:
        features = _features()
        for i in range(200):
            size = unit * (1.0 + 0.1 * (i % 7))
            other = unit * (1.0 + 0.1 * (i % 5))
            features.update(
                bbo(
                    100.0,
                    100.1,
                    bid_qty=size,
                    ask_qty=other,
                    ts=T0 + timedelta(milliseconds=100 * i),
                )
            )
        return features.snapshot()

    small, large = run(0.01), run(100.0)
    assert small.ofi_0p5 == pytest.approx(large.ofi_0p5)
    assert small.ofi_abs_p95 == pytest.approx(large.ofi_abs_p95)
    assert 0.0 < small.ofi_abs_p95 <= 1.0


def test_quotes_are_never_inside_the_requested_spread() -> None:
    config = quoting.QuoteConfig(
        tick_size=0.01, lot_size=0.0001, min_spread_ticks=1, max_spread_ticks=50, max_shift_ticks=5
    )
    quotes = {
        quote.side: quote.price
        for quote in quoting.make_quote_candidates(
            mid=100.0,
            sizes={OrderSide.BUY: 0.01, OrderSide.SELL: 0.01},
            reservation=100.003,
            half_spread=0.05,
            config=config,
        )
    }
    assert quotes == {OrderSide.BUY: 99.95, OrderSide.SELL: 100.06}


@pytest.mark.parametrize("velocity", [0.05, -0.05])
def test_latency_offset_follows_the_market_on_both_sides(velocity: float) -> None:
    controller = controller_mod.AvellanedaStoikovV1.__new__(controller_mod.AvellanedaStoikovV1)
    controller.tick_size = 0.01
    controller.v15_config = SimpleNamespace(
        latency=LatencyConfig(enable=True, lookback_ms=200, max_shift_ticks=5, place_latency_ms=100)
    )
    offsets = controller._latency_offsets(SimpleNamespace(mid_velocity=velocity))
    assert offsets[OrderSide.BUY] == pytest.approx(velocity * 0.1)
    assert offsets[OrderSide.SELL] == pytest.approx(velocity * 0.1)
