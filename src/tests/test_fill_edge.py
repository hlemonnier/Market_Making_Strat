"""Passive fills worked out by hand, and the promises the study rests on."""

from __future__ import annotations

import numpy as np
import pytest

from research.fill_edge import simulator
from research.fill_edge.data import MarketDay
from research.fill_edge.features import Features
from research.fill_edge.model import Ridge
from research.fill_edge.simulator import OFF, QUOTE, REDUCE, TRADES_ONLY, Quoter, gate, simulate

SELL, BUY = -1, 1
START = (0, 100, 5, 101, 5)


def make_day(quotes, trades=()) -> MarketDay:
    """``quotes``: (ms, bid, size, ask, size). ``trades``: (ms, price, size, side that took)."""

    q = np.array(quotes, dtype=float)
    t = np.array(trades, dtype=float).reshape(-1, 4)
    return MarketDay(
        quote_ms=q[:, 0].astype(np.int64),
        bid=q[:, 1].astype(np.int64),
        bid_size=q[:, 2],
        ask=q[:, 3].astype(np.int64),
        ask_size=q[:, 4],
        trade_ms=t[:, 0].astype(np.int64),
        price=t[:, 1].astype(np.int64),
        size=t[:, 2],
        side=t[:, 3].astype(np.int64),
        tick=1.0,
    )


def replay(day, bid, ask=(OFF,), **options):
    """A signal every 100 ms, orders of one unit that arrive 10 ms after they are sent."""

    states = []
    for side in (bid, ask):
        state = np.full(40, side[-1], np.int8)
        state[: len(side)] = side
        states.append(state)
    quoter = Quoter(**{"lot": 1.0, "latency_ms": 10, "step_ms": 100, **options})
    fills = simulate(day, *states, quoter)
    columns = ("ms", "side", "price", "quantity")
    return [tuple(float(fills[name][i]) for name in columns) for i in range(len(fills["ms"]))]


def test_queue_ahead_trades_first():
    trades = [(200, 100, 3, SELL), (300, 100, 2, SELL), (400, 100, 0.4, SELL), (500, 100, 2, SELL)]
    fills = replay(make_day([START], trades), bid=[QUOTE] * 5 + [OFF])
    assert fills == [(400, 1, 100, 0.4), (500, 1, 100, 0.6)]


def test_front_of_queue_fills_with_the_first_trade():
    day = make_day([START], [(200, 100, 0.25, SELL)])
    assert replay(day, bid=[QUOTE], queue_share=0.0) == [(200, 1, 100, 0.25)]


def test_trades_before_arrival_do_not_count():
    assert replay(make_day([START], [(109, 100, 50, SELL)]), bid=[QUOTE]) == []


def test_trade_through_our_price_fills_everything():
    day = make_day([START], [(205, 99, 0.1, SELL)])
    # The cancel sent at 200 arrives at 210.
    assert replay(day, bid=[QUOTE, OFF]) == [(205, 1, 100, 1.0)]
    late = make_day([START], [(211, 99, 0.1, SELL)])
    assert replay(late, bid=[QUOTE, OFF]) == []


@pytest.mark.parametrize(
    ("gap", "reaches", "passes"), [(1, True, True), (0, False, True), (TRADES_ONLY, False, False)]
)
def test_opposite_quote_rules(gap, reaches, passes):
    # The signal at 200 cancels, so the order can fill only at 150.
    for ask, filled in ((100, reaches), (99, passes)):
        day = make_day([START, (150, ask - 1, 5, ask, 5)])
        # Follow the market once: the first repricing leaves at 150 and arrives at 160.
        fills = replay(day, bid=[QUOTE, OFF], opposite_gap=gap)
        assert ((150, 1, 100, 1.0) in fills) is filled


def test_order_that_would_take_is_rejected():
    day = make_day([START, (105, 98, 5, 99, 5)])
    fills = replay(day, bid=[QUOTE, OFF], latency_ms=10, distance_bps=0.0)
    assert fills == []


def test_cancels_of_others():
    # The display falls from 10 to 4 without a trade. Then 3 trade.
    day = make_day([(0, 100, 10, 101, 5), (200, 100, 4, 101, 5)], [(300, 100, 3, SELL)])
    assert replay(day, bid=[QUOTE], queue_share=0.5) == []  # 4 are still ahead
    fills = replay(day, bid=[QUOTE], queue_share=0.5, even_cancels=True)  # 2 are ahead
    assert fills == [(300, 1, 100, 1.0)]


def test_reducing_never_opens_a_position():
    trades = [(150, 100, 0.25, SELL), (300, 101, 9, BUY), (500, 101, 9, BUY)]
    fills = replay(make_day([START], trades), bid=[QUOTE, OFF], ask=[REDUCE], queue_share=0.0)
    assert fills == [(150, 1, 100, 0.25), (300, -1, 101, 0.25)]


def test_a_resting_order_shrinks_when_only_reducing_is_allowed():
    trades = [(150, 100, 0.25, SELL), (230, 101, 1, BUY), (500, 101, 9, BUY)]
    fills = replay(
        make_day([START], trades), bid=[QUOTE, OFF], ask=[QUOTE, REDUCE], queue_share=0.0
    )
    assert fills == [(150, 1, 100, 0.25), (230, -1, 101, 0.25)]


def test_position_limit():
    trades = [(ms, 99, 1, SELL) for ms in range(150, 1900, 100)]
    assert len(replay(make_day([START], trades), bid=[QUOTE], max_lots=2.0)) == 2


def test_pnl_and_markouts():
    day = make_day([START, (1000, 104, 5, 106, 5)], [(200, 100, 0.5, SELL)])
    off = np.zeros(3, np.int8)
    fills = simulate(
        day,
        np.array([QUOTE, QUOTE, OFF], np.int8),
        off,
        Quoter(lot=1.0, latency_ms=10, step_ms=100, queue_share=0.0),
    )
    assert simulator.gross_pnl(day, fills, 1.0) == pytest.approx((0.5 * 5, 0.5 * 100))
    held = simulator.markouts(day, fills)
    assert held[100][0] == pytest.approx(50)  # bought at 100, mid of 100.5
    assert held[1_000][0] == pytest.approx(500)


def test_gate_has_memory():
    values = np.array([0.0, 0.3, 0.15, 0.05, -0.3])
    assert gate(values, 0.2, 0.1, -0.2).tolist() == [REDUCE, QUOTE, QUOTE, REDUCE, OFF]


def random_day(seed: int, tick: float) -> MarketDay:
    rng = np.random.default_rng(seed)
    times = np.sort(rng.integers(0, 60_000, 4_000))
    bid = 5_000 + np.cumsum(rng.integers(-1, 2, 4_000))
    trades = np.sort(rng.integers(0, 60_000, 1_000))
    price = bid[np.searchsorted(times, trades, side="right") - 1]
    return MarketDay(
        quote_ms=times,
        bid=bid,
        bid_size=rng.uniform(0.1, 5, 4_000),
        ask=bid + rng.integers(1, 3, 4_000),
        ask_size=rng.uniform(0.1, 5, 4_000),
        trade_ms=trades,
        price=price,
        size=rng.uniform(0.01, 2, 1_000),
        side=rng.choice([-1, 1], 1_000),
        tick=tick,
    )


def cut(day: MarketDay, last_ms: int) -> MarketDay:
    """The same day with everything after ``last_ms`` replaced by nonsense."""

    arrays = {name: getattr(day, name).copy() for name in MarketDay.__slots__ if name != "tick"}
    quotes, trades = arrays["quote_ms"] > last_ms, arrays["trade_ms"] > last_ms
    for name in ("bid", "ask"):
        arrays[name][quotes] += 700
    for name in ("bid_size", "ask_size"):
        arrays[name][quotes] *= 9
    arrays["size"][trades] *= 9
    arrays["side"][trades] *= -1
    return MarketDay(**arrays, tick=day.tick)


def test_features_do_not_see_the_future():
    own, sister = random_day(1, 0.1), random_day(2, 0.1)
    when = np.arange(12_000, 30_001, 10, dtype=np.int64)
    before = Features(own, sister, 1.0, 1.0).at(when)
    after = Features(cut(own, 30_000), cut(sister, 30_000), 1.0, 1.0).at(when)
    for side in (1, -1):
        assert np.array_equal(before.seen_from(side), after.seen_from(side))
    later = np.array([30_500], dtype=np.int64)
    changed = Features(cut(own, 30_000), cut(sister, 30_000), 1.0, 1.0).at(later)
    assert not np.array_equal(
        Features(own, sister, 1.0, 1.0).at(later).seen_from(1), changed.seen_from(1)
    )


def test_ridge_matches_its_definition_and_both_predictions_agree():
    rng = np.random.default_rng(0)
    features = Features(random_day(1, 0.1), random_day(2, 0.1), 1.0, 1.0)
    block = features.at(np.arange(11_000, 50_000, 20, dtype=np.int64))
    x = block.seen_from(1).astype(np.float64)
    y, size = x[:, 0] + rng.normal(size=len(x)), rng.uniform(0.5, 1.5, len(x))
    model = Ridge.fit(x, y, size, penalty=50.0)

    mean = np.average(x, axis=0, weights=size)
    scale = np.maximum(np.sqrt(np.average((x - mean) ** 2, axis=0, weights=size)), 1e-6)
    z = (x - mean) / scale
    gram = z.T @ (z * size[:, None]) + 50.0 * np.eye(x.shape[1])
    slope = np.linalg.solve(gram, z.T @ (size * (y - np.average(y, weights=size))))
    expected = np.average(y, weights=size) + z @ slope
    assert model.predict(x) == pytest.approx(expected, abs=1e-6)

    bid, ask = model.predict_both_sides(block)
    assert bid == pytest.approx(model.predict(block.seen_from(1)), abs=1e-3)
    assert ask == pytest.approx(model.predict(block.seen_from(-1)), abs=1e-3)
