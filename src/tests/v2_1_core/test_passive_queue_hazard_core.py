from datetime import datetime, timedelta, timezone

from core.types import Order, OrderSide, OrderType
from simulator.book import OrderBook
from simulator.queue_model.hazard import HazardQueueModel


def _load_config() -> dict:
    from core.config import Settings
    from simulator.rules import PaperRules

    settings = Settings.load("binance_spot", symbol="BTCUSDC")
    rules = PaperRules.from_settings(settings, symbol="BTCUSDC")
    return dict(rules.hazard)


def _make_queue(dt_seconds: float = 0.05) -> HazardQueueModel:
    cfg = _load_config()
    cfg["rng_seed"] = 2025
    return HazardQueueModel(
        symbol="BTCUSDC",
        tick_size=0.01,
        lot_size=0.0001,
        dt_seconds=dt_seconds,
        config=cfg,
    )


def _make_book() -> OrderBook:
    book = OrderBook(symbol="BTCUSDC")
    book.apply_snapshot(
        bids=[(99.9, 2.0), (99.8, 3.0)],
        asks=[(100.1, 1.5), (100.2, 2.5)],
        last_update_id=1,
    )
    return book


def test_rate_monotonicity_in_delta_spread_and_imbalance():
    queue = _make_queue()
    base_features = {
        "spread": 1.0,
        "depth_lvl": 2.0,
        "depth_side": 4.0,
        "ofi": 0.0,
        "imbalance": 0.5,
        "sigma": 0.01,
        "tod": 0.25,
    }
    deltas = [0.0, 1.0, 3.0]
    rates = []
    for delta in deltas:
        features = dict(base_features, delta=delta)
        rho_mo, _ = queue._compute_rates(features)  # type: ignore[attr-defined]
        rates.append(rho_mo)
    assert rates[0] > rates[1] > rates[2]

    tight_rate, _ = queue._compute_rates(dict(base_features, delta=1.0, spread=1.0))  # type: ignore[attr-defined]
    wide_rate, _ = queue._compute_rates(dict(base_features, delta=1.0, spread=3.0))  # type: ignore[attr-defined]
    assert queue.coeffs is not None
    if queue.coeffs.beta_spread >= 0:
        assert wide_rate >= tight_rate
    else:
        assert wide_rate <= tight_rate

    high_imb_rate, _ = queue._compute_rates(dict(base_features, delta=1.0, imbalance=0.8))  # type: ignore[attr-defined]
    low_imb_rate, _ = queue._compute_rates(dict(base_features, delta=1.0, imbalance=0.2))  # type: ignore[attr-defined]
    if queue.coeffs.beta_imbalance >= 0:
        assert high_imb_rate >= low_imb_rate
    else:
        assert high_imb_rate <= low_imb_rate


def test_rng_seed_reproducibility():
    queue_a = _make_queue()
    queue_b = _make_queue()
    book = _make_book()
    ts = datetime.now(tz=timezone.utc)

    order_a = Order(
        order_id="haz-a",
        client_id="haz-a",
        symbol="BTCUSDC",
        venue="binance_spot",
        side=OrderSide.BUY,
        type=OrderType.LIMIT,
        price=99.9,
        quantity=0.5,
        ts_created=ts,
    )
    order_b = Order(
        order_id="haz-b",
        client_id="haz-b",
        symbol="BTCUSDC",
        venue="binance_spot",
        side=OrderSide.BUY,
        type=OrderType.LIMIT,
        price=99.9,
        quantity=0.5,
        ts_created=ts,
    )

    queue_a.add_order(order_a, book=book, ts=ts)
    queue_b.add_order(order_b, book=book, ts=ts)

    actions_a = queue_a.advance(ts=ts + timedelta(seconds=queue_a.dt_seconds), book=book)
    actions_b = queue_b.advance(ts=ts + timedelta(seconds=queue_b.dt_seconds), book=book)
    assert actions_a == actions_b


def test_rates_respect_clamps_and_positive():
    queue = _make_queue()
    features = {
        "delta": 0.0,
        "spread": 1.0,
        "depth_lvl": 0.5,
        "depth_side": 1.0,
        "ofi": 0.0,
        "imbalance": 0.5,
        "sigma": 0.5,
        "tod": 0.5,
    }
    rho_mo, rho_cancel = queue._compute_rates(features)  # type: ignore[attr-defined]
    assert queue.rho_min <= rho_mo <= queue.rho_max
    assert queue.rho_min <= rho_cancel <= queue.rho_max
