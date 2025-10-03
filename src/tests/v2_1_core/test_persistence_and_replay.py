import asyncio
import json
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Dict, Iterable, Mapping

import pytest
from sqlalchemy.dialects import postgresql

from core.config import get_app_config
from core.eventbus import EventBus
from core.types import EventType, MarketDataEvent
from data.storage.repo import MarketDataRepository
from replay.replayer import MarketDataReplayer
from core.config import Settings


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
async def test_repository_filters_invalid_bbo(monkeypatch):
    settings = Settings.load("binance_spot", symbol="BTCUSDC")
    class DummyEngine:
        async def dispose(self):
            pass

    monkeypatch.setattr('data.storage.repo.create_async_engine', lambda dsn, echo=False: DummyEngine())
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
            {"ts": ts, "symbol": "BTCUSDC", "bid": 101.0, "bid_sz": 1, "ask": 100.5, "ask_sz": 2},  # invalid
        ]
    )
    assert count == 1
    compiled = captured["statement"].compile(dialect=postgresql.dialect())
    sql_text = str(compiled)
    assert "INSERT" in sql_text and "md_bbo" in sql_text
    await repo.close()


class _StubRepo:
    def __init__(self, snapshot: Mapping[str, Any], diffs: Iterable[Mapping[str, Any]], trades: Iterable[Mapping[str, Any]], bbo: Iterable[Mapping[str, Any]]):
        self.snapshot = snapshot
        self.diffs = list(diffs)
        self.trades = list(trades)
        self.bbo = list(bbo)

    async def register_run(self, **_: Any) -> int:
        return 1

    async def get_last_snapshot_before(self, symbol: str, ts: datetime | None) -> Mapping[str, Any] | None:
        return self.snapshot

    async def iter_l2_diffs_from_u(self, symbol: str, _u_min: int, *, start_ts: datetime | None = None, end_ts: datetime | None = None) -> AsyncIterator[Mapping[str, Any]]:
        for row in self.diffs:
            yield row

    async def iter_trades(self, symbol: str, *, start_ts: datetime | None = None, end_ts: datetime | None = None) -> AsyncIterator[Mapping[str, Any]]:
        for row in self.trades:
            yield row

    async def iter_bbo(self, symbol: str, *, start_ts: datetime | None = None, end_ts: datetime | None = None) -> AsyncIterator[Mapping[str, Any]]:
        for row in self.bbo:
            yield row


@pytest.mark.asyncio
async def test_replayer_emits_topics_in_order(monkeypatch):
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
        diffs=[{"ts": diff_ts, "symbol": symbol, "u_from": 101, "u_to": 102, "bids": [["100.0", "0.5"]], "asks": [["100.1", "0.5"]]}],
        trades=[{"ts": diff_ts, "symbol": symbol, "px": "100.2", "sz": "0.1", "aggressor": "B", "trade_id": 1}],
        bbo=[{"ts": diff_ts, "symbol": symbol, "bid": "100.0", "bid_sz": "1.0", "ask": "100.2", "ask_sz": "1.5"}],
    )

    settings = Settings.load("binance_spot", symbol=symbol)
    bus = EventBus[MarketDataEvent]()
    topic_order: list[str] = []
    market_events: list[MarketDataEvent] = []

    async def record_diff(message: Mapping[str, Any]) -> None:
        topic_order.append("diff")
        assert message["kind"] == "L2_DIFF"

    async def record_trade(message: Mapping[str, Any]) -> None:
        topic_order.append("trade")

    async def record_bbo(message: Mapping[str, Any]) -> None:
        topic_order.append("bbo")

    async def record_market(event: MarketDataEvent) -> None:
        market_events.append(event)

    bus.subscribe(f"md.depth.diff.{symbol}", record_diff)
    bus.subscribe(f"md.trade.{symbol}", record_trade)
    bus.subscribe(f"md.bbo.{symbol}", record_bbo)
    bus.subscribe("market_data", record_market)

    replayer = MarketDataReplayer(settings=settings, repo=repo, bus=bus)
    await replayer.run()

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
        bus = EventBus[MarketDataEvent]()
        collected: list[tuple[str, str, str]] = []

        async def record(event: MarketDataEvent) -> None:
            payload = json.dumps(event.payload, sort_keys=True, default=str)
            collected.append((event.type.value, event.ts_event.isoformat(), payload))

        bus.subscribe("market_data", record)
        replayer = MarketDataReplayer(settings=settings, repo=repo, bus=bus)
        await replayer.run()
        return collected

    first = await run_once()
    second = await run_once()

    assert first == second, "Deterministic replay must yield identical event sequences"
