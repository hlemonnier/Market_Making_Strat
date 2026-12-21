import asyncio
import json
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Dict, Iterable, Mapping
from uuid import UUID

import pytest
from sqlalchemy.dialects import postgresql

from core.config import Settings, get_app_config
from core.eventbus import EventBus
from core.types import EventType, MarketDataEvent, MarketMessage
from data.storage.repo import MarketDataRepository
from replay.replayer import MarketDataReplayer


@pytest.fixture(autouse=True)
def _reset_app_config(monkeypatch):
    monkeypatch.delenv("DATABASE_URL", raising=False)
    monkeypatch.delenv("SYMBOLS", raising=False)
    monkeypatch.setenv("DATABASE_URL", "postgresql://mm_user:change_me@localhost:5432/mm_sim")
    monkeypatch.setenv("SYMBOLS", "BTCUSDC")
    monkeypatch.setenv("DETERMINISTIC", "1")
    get_app_config.cache_clear()
    yield
    get_app_config.cache_clear()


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
async def test_repository_filters_invalid_bbo(monkeypatch: pytest.MonkeyPatch) -> None:
    settings = Settings.load("binance_spot", symbol="BTCUSDC")

    class DummyEngine:
        async def dispose(self):
            pass

    monkeypatch.setattr(
        "data.storage.repo.create_async_engine", lambda dsn, echo=False: DummyEngine()
    )
    repo = MarketDataRepository(settings=settings)
    captured: Dict[str, Any] = {}

    async def fake_execute(self, statement):  # type: ignore[override]
        captured["statement"] = statement

        class DummyResult:
            rowcount = 1

        return DummyResult()

    monkeypatch.setattr(MarketDataRepository, "_execute", fake_execute, raising=False)

    ts = datetime.now(timezone.utc)
    count = await repo.insert_bbo_batch(
        [
            {"ts": ts, "symbol": "BTCUSDC", "bid": 100.0, "bid_sz": 1, "ask": 100.5, "ask_sz": 2},
            {
                "ts": ts,
                "symbol": "BTCUSDC",
                "bid": 101.0,
                "bid_sz": 1,
                "ask": 100.5,
                "ask_sz": 2,
            },  # invalid
        ]
    )
    assert count == 1
    compiled = captured["statement"].compile(dialect=postgresql.dialect())
    sql_text = str(compiled)
    assert "INSERT" in sql_text and "md_bbo" in sql_text
    await repo.close()


class _StubRepo:
    def __init__(
        self,
        snapshot: Mapping[str, Any],
        diffs: Iterable[Mapping[str, Any]],
        trades: Iterable[Mapping[str, Any]],
        bbo: Iterable[Mapping[str, Any]],
    ):
        self.snapshot = snapshot
        self.diffs = list(diffs)
        self.trades = list(trades)
        self.bbo = list(bbo)

        self.started: dict[UUID, datetime] = {}
        self.finished: dict[UUID, datetime] = {}

    async def register_run(self, *, run_uuid: UUID, started_at: datetime, **_: Any) -> int:
        self.started[run_uuid] = started_at
        return 1

    async def complete_run(self, run_uuid: UUID, *, ended_at: datetime, **_: Any) -> None:
        self.finished[run_uuid] = ended_at

    async def get_last_snapshot_before(
        self, symbol: str, ts: datetime | None
    ) -> Mapping[str, Any] | None:
        return self.snapshot

    async def iter_l2_diffs_from_u(
        self,
        symbol: str,
        _u_min: int,
        *,
        start_ts: datetime | None = None,
        end_ts: datetime | None = None,
    ) -> AsyncIterator[Mapping[str, Any]]:
        for row in self.diffs:
            yield row

    async def iter_trades(
        self, symbol: str, *, start_ts: datetime | None = None, end_ts: datetime | None = None
    ) -> AsyncIterator[Mapping[str, Any]]:
        for row in self.trades:
            yield row

    async def iter_bbo(
        self, symbol: str, *, start_ts: datetime | None = None, end_ts: datetime | None = None
    ) -> AsyncIterator[Mapping[str, Any]]:
        for row in self.bbo:
            yield row


@pytest.mark.asyncio
async def test_replayer_emits_topics_in_order() -> None:
    symbol = "BTCUSDC"
    start_ts = datetime(2025, 1, 1, 12, 0, tzinfo=timezone.utc)
    snapshot = {
        "ts_snapshot": start_ts,
        "symbol": symbol,
        "last_update_id": 100,
        "bids": [["100.0", "1.0"]],
        "asks": [["100.1", "1.5"]],
    }
    diff_ts = start_ts.replace(minute=start_ts.minute + 1)
    repo = _StubRepo(
        snapshot,
        diffs=[
            {
                "ts": diff_ts,
                "symbol": symbol,
                "u_from": 101,
                "u_to": 102,
                "bids": [["100.0", "0.5"]],
                "asks": [["100.1", "0.5"]],
            }
        ],
        trades=[
            {
                "ts": diff_ts,
                "symbol": symbol,
                "px": "100.2",
                "sz": "0.1",
                "aggressor": "B",
                "trade_id": 1,
            }
        ],
        bbo=[
            {
                "ts": diff_ts,
                "symbol": symbol,
                "bid": "100.0",
                "bid_sz": "1.0",
                "ask": "100.2",
                "ask_sz": "1.5",
            }
        ],
    )

    settings = Settings.load("binance_spot", symbol=symbol)
    bus = EventBus[MarketMessage]()
    topic_order: list[str] = []
    market_events: list[MarketDataEvent] = []

    async def record_diff(message: MarketMessage) -> None:
        assert isinstance(message, Mapping)
        topic_order.append("diff")
        assert message["kind"] == "L2_DIFF"

    async def record_trade(message: MarketMessage) -> None:
        assert isinstance(message, Mapping)
        topic_order.append("trade")

    async def record_bbo(message: MarketMessage) -> None:
        assert isinstance(message, Mapping)
        topic_order.append("bbo")

    async def record_market(event: MarketMessage) -> None:
        assert isinstance(event, MarketDataEvent)
        market_events.append(event)

    bus.subscribe(f"md.depth.diff.{symbol}", record_diff)
    bus.subscribe(f"md.trade.{symbol}", record_trade)
    bus.subscribe(f"md.bbo.{symbol}", record_bbo)
    bus.subscribe("market_data", record_market)

    replayer = MarketDataReplayer(settings=settings, repo=repo, bus=bus)
    await replayer.run()

    assert len(repo.started) == 1
    run_uuid, started_at = next(iter(repo.started.items()))
    assert isinstance(run_uuid, UUID)
    assert started_at.tzinfo == timezone.utc
    assert repo.finished[run_uuid].tzinfo == timezone.utc
    assert repo.finished[run_uuid] >= started_at
    assert topic_order[:3] == ["diff", "trade", "bbo"]
    assert any(event.type is EventType.DEPTH_SNAPSHOT for event in market_events)
    assert any(event.type is EventType.DEPTH_UPDATE for event in market_events)


@pytest.mark.asyncio
async def test_replay_determinism(monkeypatch):
    symbol = "BTCUSDC"
    base_ts = datetime(2025, 1, 1, 12, 0, tzinfo=timezone.utc)

    monkeypatch.setenv("DETERMINISTIC", "1")
    monkeypatch.setenv("SYMBOLS", symbol)
    get_app_config.cache_clear()

    snapshot = {
        "ts_snapshot": base_ts,
        "symbol": symbol,
        "last_update_id": 500,
        "bids": [["100.0", "1.0"], ["99.9", "2.0"]],
        "asks": [["100.1", "1.5"], ["100.2", "2.5"]],
    }
    diff_ts = base_ts.replace(minute=base_ts.minute + 1)
    depth_diff = {
        "ts": diff_ts,
        "symbol": symbol,
        "u_from": 501,
        "u_to": 502,
        "bids": [["100.0", "0.5"]],
        "asks": [["100.1", "3.0"]],
    }
    trade_row = {
        "ts": diff_ts,
        "symbol": symbol,
        "px": "100.15",
        "sz": "0.25",
        "aggressor": "B",
        "trade_id": 42,
    }
    bbo_row = {
        "ts": diff_ts,
        "symbol": symbol,
        "bid": "100.0",
        "bid_sz": "0.5",
        "ask": "100.2",
        "ask_sz": "3.0",
    }

    async def run_once() -> list[tuple[str, str, str]]:
        # Ensure a fresh AppConfig view is used each run.
        get_app_config.cache_clear()
        settings = Settings.load("binance_spot", symbol=symbol)
        repo = _StubRepo(snapshot, [depth_diff], [trade_row], [bbo_row])
        bus = EventBus[MarketMessage]()
        collected: list[tuple[str, str, str]] = []

        async def record(event: MarketMessage) -> None:
            assert isinstance(event, MarketDataEvent)
            payload = json.dumps(event.payload, sort_keys=True, default=str)
            collected.append((event.type.value, event.ts_event.isoformat(), payload))

        bus.subscribe("market_data", record)
        replayer = MarketDataReplayer(settings=settings, repo=repo, bus=bus)
        await replayer.run()
        return collected

    first = await run_once()
    second = await run_once()

    assert first == second, "Deterministic replay must yield identical event sequences"


@pytest.mark.asyncio
async def test_replay_closes_each_registered_run_after_reader_failure(monkeypatch):
    repo = _StubRepo({}, [], [], [])

    async def broken_reader(*args, **kwargs):
        raise RuntimeError("replay reader failed")

    monkeypatch.setattr(repo, "get_last_snapshot_before", broken_reader)
    replay = MarketDataReplayer(Settings.load("binance_spot"), repo, EventBus())
    for _ in range(2):
        with pytest.raises(RuntimeError, match="replay reader failed"):
            await replay.run()
    assert len(repo.started) == 2
    assert repo.finished.keys() == repo.started.keys()


@pytest.mark.asyncio
async def test_replay_metadata_failure_does_not_replace_reader_error(monkeypatch, caplog):
    repo = _StubRepo({}, [], [], [])

    async def fail(*args, **kwargs):
        raise OSError("metadata unavailable")

    async def broken_reader(*args, **kwargs):
        raise RuntimeError("replay reader failed")

    monkeypatch.setattr(repo, "get_last_snapshot_before", broken_reader)
    monkeypatch.setattr(repo, "complete_run", fail)
    replay = MarketDataReplayer(Settings.load("binance_spot"), repo, EventBus())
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
    repo = _StubRepo({}, [], [], [])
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
    settings = Settings.load("binance_spot")
    config = settings.app.model_copy(update={"symbols": ["BTCUSDC", "ETHUSDC"]})
    replay = MarketDataReplayer(settings, repo, EventBus(), config)
    try:
        with pytest.raises(ValueError, match="broken snapshot"):
            await asyncio.wait_for(replay.run(), timeout=3)
        assert order == ["reader stopped", "run closed"]
    finally:
        stopped.set()
        await asyncio.sleep(0)
