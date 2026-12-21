import json
from pathlib import Path

import pytest

from core.types import OrderSide
from simulator.book import OrderBook, OrderBookOutOfSync

FIXTURES = Path(__file__).resolve().parents[1] / "fixtures"


def _load_snapshots():
    with (FIXTURES / "btcUSDC_depth_snapshot.json").open("r", encoding="utf-8") as fh:
        payload = json.load(fh)
    return payload["snapshots"]


def _load_diffs(name: str):
    path = FIXTURES / name
    with path.open("r", encoding="utf-8") as fh:
        return [json.loads(line) for line in fh]


def _assert_book_invariants(book: OrderBook) -> None:
    best_bid = book.best_bid()
    best_ask = book.best_ask()
    if best_bid and best_ask:
        assert best_bid[0] < best_ask[0], "book should never be crossed"
        assert best_bid[1] >= 0
        assert best_ask[1] >= 0
    for levels, side in ((book.bids, OrderSide.BUY), (book.asks, OrderSide.SELL)):
        prices = list(levels.keys())
        quantities = list(levels.values())
        assert all(qty >= 0 for qty in quantities)
        if not prices:
            continue
        if side is OrderSide.BUY:
            assert best_bid is not None and best_bid[0] == max(prices)
        else:
            assert best_ask is not None and best_ask[0] == min(prices)


def test_bootstrap_and_resync_sequence():
    snapshots = _load_snapshots()
    diffs = _load_diffs("btcUSDC_depth_diffs.jsonl")
    gap_diffs = _load_diffs("btcUSDC_depth_diffs_with_gap.jsonl")

    book = OrderBook(symbol="BTCUSDC")
    first = snapshots[0]
    book.apply_snapshot(
        bids=[(float(price), float(qty)) for price, qty in first["bids"]],
        asks=[(float(price), float(qty)) for price, qty in first["asks"]],
        last_update_id=int(first["lastUpdateId"]),
    )

    for update in diffs:
        try:
            book.buffer_depth_update(
                {
                    "first_update_id": int(update["first_update_id"]),
                    "final_update_id": int(update["final_update_id"]),
                    "bids": [tuple(level) for level in update.get("bids", [])],
                    "asks": [tuple(level) for level in update.get("asks", [])],
                }
            )
        except OrderBookOutOfSync:
            break
        _assert_book_invariants(book)

    baseline_best = book.best_bid(), book.best_ask()
    assert all(level is not None for level in baseline_best)

    with pytest.raises(OrderBookOutOfSync):
        book.buffer_depth_update(
            {
                "first_update_id": int(gap_diffs[0]["first_update_id"]),
                "final_update_id": int(gap_diffs[0]["final_update_id"]),
                "bids": [tuple(level) for level in gap_diffs[0].get("bids", [])],
                "asks": [tuple(level) for level in gap_diffs[0].get("asks", [])],
            }
        )

    with pytest.raises(OrderBookOutOfSync):
        book.buffer_depth_update(
            {
                "first_update_id": int(gap_diffs[1]["first_update_id"]),
                "final_update_id": int(gap_diffs[1]["final_update_id"]),
                "bids": [tuple(level) for level in gap_diffs[1].get("bids", [])],
                "asks": [tuple(level) for level in gap_diffs[1].get("asks", [])],
            }
        )

    resnapshot = snapshots[2]
    book.apply_snapshot(
        bids=[(float(price), float(qty)) for price, qty in resnapshot["bids"]],
        asks=[(float(price), float(qty)) for price, qty in resnapshot["asks"]],
        last_update_id=int(resnapshot["lastUpdateId"]),
    )

    book.buffer_depth_update(
        {
            "first_update_id": int(gap_diffs[2]["first_update_id"]),
            "final_update_id": int(gap_diffs[2]["final_update_id"]),
            "bids": [tuple(level) for level in gap_diffs[2].get("bids", [])],
            "asks": [tuple(level) for level in gap_diffs[2].get("asks", [])],
        }
    )

    _assert_book_invariants(book)

    fresh = OrderBook(symbol="BTCUSDC")
    fresh.apply_snapshot(
        bids=[(float(price), float(qty)) for price, qty in resnapshot["bids"]],
        asks=[(float(price), float(qty)) for price, qty in resnapshot["asks"]],
        last_update_id=int(resnapshot["lastUpdateId"]),
    )
    fresh.buffer_depth_update(
        {
            "first_update_id": int(gap_diffs[2]["first_update_id"]),
            "final_update_id": int(gap_diffs[2]["final_update_id"]),
            "bids": [tuple(level) for level in gap_diffs[2].get("bids", [])],
            "asks": [tuple(level) for level in gap_diffs[2].get("asks", [])],
        }
    )

    assert fresh.best_bid() == book.best_bid()
    assert fresh.best_ask() == book.best_ask()
