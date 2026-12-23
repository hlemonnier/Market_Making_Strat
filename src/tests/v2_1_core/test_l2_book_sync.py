"""The L2 book must recover from sequence gaps without losing updates.

Failure modes covered:
- the update that revealed the gap is discarded, so the next one gaps again
- a snapshot older than the buffered updates stops the engine at startup
- one failed REST call during a resync ends the session
- resyncs are not counted, so KPI quality never reports them
- the snapshot that every live session starts with counts as a resync
- a request the exchange refuses, such as an unknown symbol, is repeated forever
"""

import httpx
import pytest

from core.types import EventType, MarketDataEvent, OrderSide
from simulator.l2_engine import L2Engine
from tests.offline_market import (
    SYMBOL,
    T0,
    VENUE,
    FakeBinanceRest,
    depth,
    engine_session,
    make_order,
    rest_snapshot,
    wait_until,
)

BIDS = [(99.9, 4.0)]
ASKS = [(100.1, 1.0)]


def _use(monkeypatch: pytest.MonkeyPatch, *script) -> FakeBinanceRest:
    rest = FakeBinanceRest(script)
    monkeypatch.setattr("simulator.l2_engine.BinanceRestClient", rest)
    monkeypatch.setattr("simulator.l2_engine.RESYNC_RETRY_SECONDS", 0.001, raising=False)
    return rest


@pytest.mark.asyncio
async def test_gap_resync_keeps_the_update_that_revealed_it(monkeypatch) -> None:
    rest = _use(
        monkeypatch,
        rest_snapshot(10, bids=BIDS, asks=ASKS),
        rest_snapshot(15, bids=BIDS, asks=ASKS),
    )
    async with engine_session(L2Engine) as session:
        await session.market(depth(15, 16, asks=[(100.05, 2.0)]))
        book = session.engine.book
        assert book.last_update_id == 16
        assert book.best_ask() == (100.05, 2.0)

        await session.market(depth(17, 17, asks=[(100.05, 3.0)]))
        assert book.best_ask() == (100.05, 3.0)
        assert rest.calls == 2
        assert session.engine.metrics_snapshot()["resync_count"] == 1


@pytest.mark.asyncio
async def test_snapshot_older_than_buffered_updates_is_fetched_again(monkeypatch) -> None:
    rest = _use(
        monkeypatch,
        httpx.ConnectError("offline"),
        rest_snapshot(100, bids=BIDS, asks=ASKS),
        rest_snapshot(106, bids=BIDS, asks=ASKS),
    )
    async with engine_session(L2Engine, latency_place_ms=0) as session:
        book = session.engine.book
        await session.bus.publish("market_data", depth(105, 107, asks=[(100.05, 2.0)]))
        await wait_until(lambda: book.last_update_id == 107)
        assert book.best_ask() == (100.05, 2.0)
        assert rest.calls == 3
        await session.send(make_order("ok", OrderSide.BUY, 1.0, 100.05))
        assert session.filled("ok") == pytest.approx(1.0)


@pytest.mark.asyncio
async def test_rest_failure_during_resync_is_retried(monkeypatch) -> None:
    _use(
        monkeypatch,
        rest_snapshot(10, bids=BIDS, asks=ASKS),
        httpx.ConnectError("offline"),
        rest_snapshot(20, bids=BIDS, asks=ASKS),
    )
    async with engine_session(L2Engine) as session:
        await session.market(depth(15, 16))
        assert session.engine.book.last_update_id == 20


def _snapshot_event(update_id: int) -> MarketDataEvent:
    return MarketDataEvent(
        type=EventType.DEPTH_SNAPSHOT,
        symbol=SYMBOL,
        venue=VENUE,
        ts_event=T0,
        ts_ingest=T0,
        payload={"last_update_id": update_id, "bids": BIDS, "asks": ASKS},
    )


@pytest.mark.asyncio
async def test_published_snapshots_count_as_resyncs_only_mid_session(monkeypatch) -> None:
    rest = _use(monkeypatch, rest_snapshot(10, bids=BIDS, asks=ASKS))
    async with engine_session(L2Engine) as session:
        await session.market(_snapshot_event(20), depth(21, 21))
        assert session.engine.metrics_snapshot()["resync_count"] == 0
        # The stream reconnects and publishes a newer snapshot.
        await session.market(_snapshot_event(50), depth(51, 52), _snapshot_event(40))
        assert session.engine.metrics_snapshot()["resync_count"] == 1
        assert session.engine.book.last_update_id == 52
        assert rest.calls == 1


@pytest.mark.asyncio
async def test_refused_snapshot_request_ends_the_session(monkeypatch) -> None:
    request = httpx.Request("GET", "https://exchange.test/api/v3/depth")
    refused = httpx.HTTPStatusError(
        "Invalid symbol", request=request, response=httpx.Response(400, request=request)
    )
    _use(monkeypatch, refused)
    with pytest.raises(httpx.HTTPStatusError):
        async with engine_session(L2Engine):
            pass
