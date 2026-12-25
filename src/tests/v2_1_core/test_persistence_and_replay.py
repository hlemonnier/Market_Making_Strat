import asyncio
from datetime import timedelta, timezone
from uuid import UUID

import pytest

from core.config import Settings, get_app_config
from core.eventbus import EventBus
from core.types import EventType, MarketDataEvent, MarketMessage
from replay.replayer import MarketDataReplayer
from tests.offline_market import SYMBOL, T0, VENUE, MemoryRepository


def test_app_config_parsing(monkeypatch):
    monkeypatch.setenv("SYMBOLS", "BTCUSDC,ethUSDC")
    monkeypatch.setenv("REPLAY_SPEED", "2.5")
    monkeypatch.setenv("GLOBAL_SEED", "4242")
    monkeypatch.setenv("DETERMINISTIC", "true")
    get_app_config.cache_clear()
    cfg = get_app_config()
    assert cfg.symbol_list == ["BTCUSDC", "ETHUSDC"]
    assert cfg.deterministic is True
    assert cfg.replay_speed == pytest.approx(2.5)
    assert cfg.async_database_url.startswith("postgresql+asyncpg://")


@pytest.mark.asyncio
async def test_a_replay_emits_the_same_events_in_the_same_order_each_time(monkeypatch) -> None:
    monkeypatch.setenv("SYMBOLS", SYMBOL)
    monkeypatch.setenv("DETERMINISTIC", "1")
    row = {"ts": T0 + timedelta(minutes=1), "symbol": SYMBOL}
    levels = {"bids": [["100.0", "1.0"]], "asks": [["100.1", "1.5"]]}
    repo = MemoryRepository()
    repo.snapshots = [{"ts_snapshot": T0, "symbol": SYMBOL, "last_update_id": 100, **levels}]
    repo.diffs = [{**row, "u_from": 101, "u_to": 102, **levels}]
    repo.trades = [{**row, "px": "100.2", "sz": "0.1", "aggressor": "B", "trade_id": 1}]
    repo.bbo = [{**row, "bid": "100.0", "bid_sz": "1.0", "ask": "100.2", "ask_sz": "1.5"}]

    async def replay() -> tuple[list[object], list[MarketDataEvent]]:
        messages: list[object] = []
        events: list[MarketDataEvent] = []
        bus = EventBus[MarketMessage]()

        async def record(message: MarketMessage) -> None:
            if isinstance(message, MarketDataEvent):
                events.append(message)
            else:
                messages.append(message["kind"])

        for topic in ("md.depth.diff", "md.trade", "md.bbo"):
            bus.subscribe(f"{topic}.{SYMBOL}", record)
        bus.subscribe("market_data", record)
        await MarketDataReplayer(Settings.load(VENUE, symbol=SYMBOL), repo, bus).run()
        return messages, events

    messages, events = await replay()
    assert messages == ["L2_DIFF", "TRADE", "BBO"]
    assert [event.type for event in events] == [
        EventType.DEPTH_SNAPSHOT,
        EventType.DEPTH_UPDATE,
        EventType.TRADE,
        EventType.BOOK_TICKER,
    ]
    assert await replay() == (messages, events)
    assert len(repo.runs) == 2
    for run_uuid, run in repo.runs.items():
        assert isinstance(run_uuid, UUID)
        assert run["started_at"].tzinfo == run["ended_at"].tzinfo == timezone.utc
        assert run["ended_at"] >= run["started_at"]


@pytest.mark.asyncio
async def test_replay_closes_each_registered_run_after_reader_failure(monkeypatch):
    repo = MemoryRepository()

    async def broken_reader(*args, **kwargs):
        raise RuntimeError("replay reader failed")

    monkeypatch.setattr(repo, "get_last_snapshot_before", broken_reader)
    replay = MarketDataReplayer(Settings.load(VENUE), repo, EventBus())
    for _ in range(2):
        with pytest.raises(RuntimeError, match="replay reader failed"):
            await replay.run()
    assert len(repo.runs) == 2
    assert all("ended_at" in run for run in repo.runs.values())


@pytest.mark.asyncio
async def test_replay_metadata_failure_does_not_replace_reader_error(monkeypatch, caplog):
    repo = MemoryRepository()

    async def fail(*args, **kwargs):
        raise OSError("metadata unavailable")

    async def broken_reader(*args, **kwargs):
        raise RuntimeError("replay reader failed")

    monkeypatch.setattr(repo, "get_last_snapshot_before", broken_reader)
    monkeypatch.setattr(repo, "complete_run", fail)
    replay = MarketDataReplayer(Settings.load(VENUE), repo, EventBus())
    with pytest.raises(RuntimeError, match="replay reader failed"):
        await replay.run()
    assert "metadata unavailable" in caplog.text
    caplog.clear()
    monkeypatch.setattr(repo, "register_run", fail)
    with pytest.raises(RuntimeError, match="replay reader failed"):
        await replay.run()
    assert len(caplog.records) == 1
    assert "register" in caplog.records[0].getMessage().lower()


@pytest.mark.asyncio
async def test_replay_drains_sibling_readers_before_closing(monkeypatch):
    repo = MemoryRepository()
    waiting = asyncio.Event()
    stopped = asyncio.Event()
    order = []

    async def read(symbol, ts):
        if symbol == "BTCUSDC":
            await waiting.wait()
            raise ValueError("broken snapshot")
        waiting.set()
        try:
            await stopped.wait()
        finally:
            order.append("reader stopped")

    async def close(*args, **kwargs):
        order.append("run closed")

    monkeypatch.setattr(repo, "get_last_snapshot_before", read)
    monkeypatch.setattr(repo, "complete_run", close)
    settings = Settings.load(VENUE)
    config = settings.app.model_copy(update={"symbols": ["BTCUSDC", "ETHUSDC"]})
    replay = MarketDataReplayer(settings, repo, EventBus(), config)
    try:
        with pytest.raises(ValueError, match="broken snapshot"):
            await asyncio.wait_for(replay.run(), timeout=3)
        assert order == ["reader stopped", "run closed"]
    finally:
        stopped.set()
        await asyncio.sleep(0)
