"""The price index of a book must give what a scan of its levels would.

Failure modes covered:
- a level changed directly on ``book.bids`` or ``book.asks`` leaves a stale best price
- levels come back in price order, so their quantities add up to another last digit
- the queue model misses its own level, or takes a neighbour for it
"""

from __future__ import annotations

import copy
import math
import pickle
import random
from typing import Any

import pytest

from core.types import OrderSide
from simulator.book import OrderBook, PriceLevels
from simulator.queue_model.hazard import HazardQueueModel
from tests.offline_market import SYMBOL

LAST = 40  # Prices are 100.00 to 100.40, few enough to collide often.


def _price(rng: random.Random) -> float:
    return round(100.0 + 0.01 * rng.randint(0, LAST), 2)


def _quantity(rng: random.Random) -> float:
    return round(rng.uniform(0.001, 9.0), 3)


def _levels(rng: random.Random, count: int) -> dict[float, float]:
    return {_price(rng): _quantity(rng) for _ in range(count)}


def _diff(book: OrderBook, rng: random.Random) -> None:
    assert book.last_update_id is not None
    levels = [(_price(rng), rng.choice([0.0, _quantity(rng)])) for _ in range(4)]
    uid = book.last_update_id + 1
    book.buffer_depth_update(
        {"first_update_id": uid, "final_update_id": uid, "bids": levels[:2], "asks": levels[2:]}
    )


def _snapshot(book: OrderBook, rng: random.Random) -> None:
    assert book.last_update_id is not None
    book.apply_snapshot(
        bids=_levels(rng, 20).items(),
        asks=_levels(rng, 20).items(),
        last_update_id=book.last_update_id + 1,
    )


def _set(book: OrderBook, rng: random.Random) -> None:
    rng.choice([book.bids, book.asks])[_price(rng)] = _quantity(rng)


def _delete(book: OrderBook, rng: random.Random) -> None:
    levels = rng.choice([book.bids, book.asks])
    if levels:
        del levels[rng.choice(list(levels))]


def _merge(book: OrderBook, rng: random.Random) -> None:
    book.bids |= _levels(rng, 3)


def _assign(book: OrderBook, rng: random.Random) -> None:
    book.asks = _levels(rng, 10)  # type: ignore[assignment]


CHANGES: list[Any] = [
    _diff,
    _snapshot,
    _set,
    _delete,
    _merge,
    _assign,
    lambda book, rng: book.update_bid(_price(rng), rng.choice([0.0, 1.0])),
    lambda book, rng: book.update_ask(_price(rng), rng.choice([0.0, 1.0])),
    lambda book, rng: book.bids.pop(_price(rng), None),
    lambda book, rng: book.asks.setdefault(_price(rng), 1.0),
    lambda book, rng: book.asks.update(_levels(rng, 3)),
    lambda book, rng: book.bids.popitem() if book.bids else None,
    lambda book, rng: book.bids.clear() if rng.random() < 0.2 else None,
]


def _scan_consume(
    levels: dict[float, float], side: OrderSide, quantity: float, limit: float
) -> list[tuple[float, float]]:
    fills = []
    for price in sorted(levels, reverse=side is OrderSide.SELL):
        crosses = price <= limit if side is OrderSide.BUY else price >= limit
        if quantity <= 0 or not crosses:
            break
        traded = min(levels[price], quantity)
        levels[price] -= traded
        if levels[price] <= 0:
            del levels[price]
        fills.append((price, traded))
        quantity -= traded
    return fills


def test_lookups_match_a_scan_after_any_change() -> None:
    rng = random.Random(3)
    queue = HazardQueueModel(
        symbol=SYMBOL, tick_size=0.01, lot_size=0.0001, dt_seconds=0.05, config={}
    )
    book = OrderBook(symbol=SYMBOL, last_update_id=1)
    for _ in range(4_000):
        rng.choice(CHANGES)(book, rng)
        bids, asks = dict(book.bids), dict(book.asks)

        assert book.best_bid() == ((max(bids), bids[max(bids)]) if bids else None)
        assert book.best_ask() == ((min(asks), asks[min(asks)]) if asks else None)
        assert list(book.asks.ascending()) == sorted(asks)
        assert list(book.bids.descending()) == sorted(bids, reverse=True)

        price = _price(rng)
        better_bids = [level for level in bids.items() if level[0] >= price]
        better_asks = [level for level in asks.items() if level[0] <= price]
        assert book.bids.between(price, math.inf) == better_bids
        assert book.asks.between(-math.inf, price) == better_asks
        assert queue._depth_side(book, OrderSide.BUY, price) == sum(q for _, q in better_bids)
        assert queue._depth_side(book, OrderSide.SELL, price) == sum(q for _, q in better_asks)
        assert queue._depth_at_price(book, OrderSide.BUY, price) == bids.get(price, 0.0)
        assert queue._depth_at_price(book, OrderSide.SELL, price) == asks.get(price, 0.0)

        side = rng.choice(list(OrderSide))
        quantity = rng.uniform(0.0, 12.0)
        opposite = asks if side is OrderSide.BUY else bids
        fills = _scan_consume(opposite, side, quantity, price)
        assert book.consume(side, quantity, limit_price=price) == fills
        assert list(book.bids.items()) == list(bids.items())
        assert list(book.asks.items()) == list(asks.items())


@pytest.mark.parametrize("side", OrderSide)
def test_depth_at_price_keeps_its_relative_tolerance(side: OrderSide) -> None:
    """The tolerance is 1e-3 at a price of 100,000, a tenth of a tick."""

    queue = HazardQueueModel(
        symbol=SYMBOL, tick_size=0.01, lot_size=0.0001, dt_seconds=0.05, config={}
    )
    levels = {100_000.01: 1.0, 100_000.0009: 2.0, 99_999.9995: 3.0, 99_999.99: 4.0}
    book = OrderBook(symbol=SYMBOL, bids=PriceLevels(levels), asks=PriceLevels(levels))
    # Two levels are close enough. The one that entered the book first wins, as in a scan.
    assert queue._depth_at_price(book, side, 100_000.0) == 2.0
    assert queue._depth_at_price(book, side, 99_999.9989) == 3.0
    assert queue._depth_at_price(book, side, 99_999.998) == 0.0


@pytest.mark.parametrize(
    "duplicate", [copy.deepcopy, lambda book: pickle.loads(pickle.dumps(book))]
)
def test_a_copied_book_has_its_own_index(duplicate: Any) -> None:
    book = OrderBook(symbol=SYMBOL)
    book.apply_snapshot(bids=[(99.0, 1.0), (98.0, 1.0)], asks=[(101.0, 1.0)], last_update_id=1)
    assert book.best_bid() == (99.0, 1.0)
    other = duplicate(book)
    assert other == book
    del other.bids[99.0]
    other.asks[100.0] = 2.0
    assert (other.best_bid(), other.best_ask()) == ((98.0, 1.0), (100.0, 2.0))
    assert (book.best_bid(), book.best_ask()) == ((99.0, 1.0), (101.0, 1.0))
