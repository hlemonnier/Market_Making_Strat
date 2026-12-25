from simulator.book import OrderBook


def test_insert_update_delete_levels_preserve_bbo():
    book = OrderBook(symbol="BTCUSDC")
    book.apply_snapshot(
        bids=[(100.0, 1.0), (99.9, 2.0), (99.8, 3.0)],
        asks=[(100.1, 1.5), (100.2, 2.5), (100.3, 3.5)],
        last_update_id=1,
    )

    best_bid = book.best_bid()
    best_ask = book.best_ask()
    assert best_bid == (100.0, 1.0)
    assert best_ask == (100.1, 1.5)

    # Update existing level
    book.buffer_depth_update(
        {
            "first_update_id": 2,
            "final_update_id": 2,
            "bids": [(100.0, 0.5)],
            "asks": [(100.1, 1.0)],
        }
    )
    assert book.best_bid() == (100.0, 0.5)
    assert book.best_ask() == (100.1, 1.0)

    # Insert new better bid and worse ask
    book.buffer_depth_update(
        {
            "first_update_id": 3,
            "final_update_id": 4,
            "bids": [(100.1, 1.2)],
            "asks": [(100.4, 2.0)],
        }
    )
    assert book.best_bid() == (100.1, 1.2)
    assert book.best_ask() == (100.1, 1.0)

    # Delete level by setting quantity to zero
    book.buffer_depth_update(
        {
            "first_update_id": 5,
            "final_update_id": 5,
            "bids": [(100.1, 0.0)],
            "asks": [(100.1, 0.0)],
        }
    )
    assert book.bids == {100.0: 0.5, 99.9: 2.0, 99.8: 3.0}
    assert book.asks == {100.2: 2.5, 100.3: 3.5, 100.4: 2.0}


def test_a_new_snapshot_replaces_both_sides():
    book = OrderBook(symbol="BTCUSDC")
    book.apply_snapshot(bids=[(99.8, 1.0)], asks=[(100.1, 1.2)], last_update_id=100)
    book.apply_snapshot(bids=[(100.05, 1.4)], asks=[(100.25, 1.0)], last_update_id=231)
    book.buffer_depth_update(
        {
            "first_update_id": 232,
            "final_update_id": 233,
            "bids": [(100.15, 0.6)],
            "asks": [(100.28, 1.1)],
        }
    )
    assert book.bids == {100.05: 1.4, 100.15: 0.6}
    assert book.asks == {100.25: 1.0, 100.28: 1.1}
