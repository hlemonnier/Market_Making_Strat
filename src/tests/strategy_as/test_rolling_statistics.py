"""Rolling statistics must equal the same statistics computed from the whole window.

Failure modes covered:
- a sample leaves the window but its value still counts in the median or percentile
- a repeated value is removed twice, or not at all
- a market feature uses the wrong length or horizon
- the mean toxicity drifts away from its samples and moves the kill switch
"""

from __future__ import annotations

import importlib
import random
from datetime import datetime, timedelta
from statistics import mean, median

import pytest

from tests.offline_market import T0, bbo

features_mod = importlib.import_module("strategy.as.features")
inventory_mod = importlib.import_module("strategy.as.inventory")

Samples = list[tuple[datetime, float]]


def _recent(samples: Samples, now: datetime, horizon_s: float, maxlen: int) -> list[float]:
    return [value for ts, value in samples[-maxlen:] if (now - ts).total_seconds() <= horizon_s]


def _median(values: list[float]) -> float:
    return median(values) if values else 0.0


def _pause(rng: random.Random, long_s: float) -> timedelta:
    """Mostly short steps, with a few pauses that empty part of the window."""

    return timedelta(seconds=rng.uniform(0, long_s) if rng.random() < 0.01 else rng.random())


def test_window_matches_a_full_sort() -> None:
    rng = random.Random(5)
    window = features_mod.RollingWindow(maxlen=50)
    assert (window.median(), window.percentile(0.95)) == (0.0, 0.0)
    samples: Samples = []
    now = T0
    for _ in range(3_000):
        now += _pause(rng, 60.0)
        samples.append((now, rng.choice([0.0, 0.5, rng.random()])))
        window.append(*samples[-1])
        if rng.random() < 0.5:
            now += _pause(rng, 60.0)
            window.prune(30.0, now)
            samples = [(ts, v) for ts, v in samples if (now - ts).total_seconds() <= 30.0]
        values = sorted(value for _, value in samples[-50:])
        assert window.median() == _median(values)
        for fraction in (0.0, 0.5, 0.95, 1.0):
            expected = values[int(round(fraction * (len(values) - 1)))] if values else 0.0
            assert window.percentile(fraction) == expected


def test_market_features_match_their_definition() -> None:
    rng = random.Random(6)
    features = features_mod.FeatureExtractor(
        half_life_s=60.0, floor=1e-9, ceil=1.0, tick_size=0.01, depth_window_s=300.0
    )
    sigmas: Samples = []
    bids: Samples = []
    asks: Samples = []
    mids: Samples = []
    ofi: Samples = []
    pressure: Samples = []
    now, price, previous = T0, 100.0, None
    for step in range(6_000):
        # Steps are close together at first, so that the windows fill up to their length.
        now += timedelta(seconds=0.05) if step < 4_000 else _pause(rng, 700.0)
        price = round(price + rng.choice([-0.01, 0.0, 0.0, 0.01]), 2)
        # Whole quantities keep the sums below exact.
        bid_qty, ask_qty = float(rng.randint(1, 50)), float(rng.randint(1, 50))
        features.update(bbo(price, price + 0.01, bid_qty=bid_qty, ask_qty=ask_qty, ts=now))
        if previous is not None:
            last_price, last_bid, last_ask = previous
            if price == last_price:
                change = (bid_qty - last_bid) - (ask_qty - last_ask)
            else:
                change = bid_qty + last_ask if price > last_price else -last_bid - ask_qty
            if change:
                ofi.append((now, change))
                pressure.append((now, abs(sum(_recent(ofi, now, 0.5, 20)))))
        previous = price, bid_qty, ask_qty
        sigmas.append((now, features.sigma))
        mids.append((now, features.mid))
        bids.append((now, bid_qty))
        asks.append((now, ask_qty))
        if rng.random() < 0.96:
            continue

        snapshot = features.snapshot()
        assert snapshot.sigma_p50 == _median(_recent(sigmas, now, 600.0, 3_600))
        assert snapshot.depth_median_bid == _median(_recent(bids, now, 300.0, 3_600))
        assert snapshot.depth_median_ask == _median(_recent(asks, now, 300.0, 3_600))
        depth = snapshot.depth_median_bid + snapshot.depth_median_ask
        ranked = sorted(_recent(pressure, now, 30.0, 10_000))
        p95 = ranked[int(round(0.95 * (len(ranked) - 1)))] if ranked else 0.0
        assert snapshot.ofi_abs_p95 == min(p95 / depth, 1.0)

        ts = now - timedelta(seconds=rng.uniform(-1.0, 3.0))
        assert features.mid_at(ts) == next((mid for t, mid in mids if t >= ts), mids[-1][1])


def test_mean_toxicity_matches_its_samples() -> None:
    rng = random.Random(7)
    manager = inventory_mod.InventoryManager(
        qmax=1.0,
        kill_switch=inventory_mod.KillSwitchConfig(
            max_drawdown_usd=1e6, max_sigma_p99=1.0, max_cancels_per_min=1_000
        ),
    )
    samples: Samples = []
    now = T0
    for _ in range(2_000):
        now += _pause(rng, 900.0)
        if rng.random() < 0.5:
            samples.append((now, rng.gauss(0.0, 1.0) * 10.0 ** rng.randint(-9, 6)))
            manager.record_toxicity(*samples[-1])
        recent = _recent(samples, now, 300.0, len(samples))
        expected = mean(recent) if recent else None
        assert manager.metrics_snapshot(now)["toxic_bps_500ms_mean"] == expected
    manager.reset()
    manager.record_toxicity(now, 0.1)
    assert manager.metrics_snapshot(now)["toxic_bps_500ms_mean"] == 0.1


@pytest.mark.parametrize("seconds", [-1, 0, 5, 10, 11])
def test_mid_at_returns_the_first_mid_from_a_time(seconds: int) -> None:
    features = features_mod.FeatureExtractor(half_life_s=60.0, floor=1e-9, ceil=1.0, tick_size=0.01)
    assert features.mid_at(T0) is None
    for i, price in enumerate((100.0, 101.0, 102.0)):
        features.update(bbo(price, price + 2.0, ts=T0 + timedelta(seconds=5 * i)))
    expected = {-1: 101.0, 0: 101.0, 5: 102.0, 10: 103.0, 11: 103.0}
    assert features.mid_at(T0 + timedelta(seconds=seconds)) == expected[seconds]
