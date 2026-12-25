"""Offline stand-ins for Postgres and Binance used by the workflow tests.

``MemoryRepository`` keeps the filtering and ordering rules of the SQL queries.
``FakeBinanceRest`` returns scripted depth snapshots. Nothing here opens a socket.
"""

from __future__ import annotations

import asyncio
import importlib
import random
from contextlib import asynccontextmanager
from dataclasses import dataclass, field, replace
from datetime import datetime, timedelta, timezone
from typing import Any, AsyncIterator, Callable, Iterable, Literal, Mapping, Sequence
from uuid import UUID

import pytest

from core.config import Settings
from core.eventbus import EventBus
from core.types import EventType, Fill, MarketDataEvent, Order, OrderSide, OrderStatus, OrderType
from simulator.l1_engine import L1Engine
from simulator.l2_engine import L2Engine
from simulator.rules import PaperRules

SYMBOL = "BTCUSDC"
VENUE = "binance_spot"
T0 = datetime(2025, 1, 1, 12, 0, tzinfo=timezone.utc)

Levels = Sequence[tuple[float, float]]
Row = Mapping[str, Any]


# ---------------------------------------------------------------------------
# Events
# ---------------------------------------------------------------------------
def _event(kind: EventType, ts: datetime, payload: dict[str, object]) -> MarketDataEvent:
    return MarketDataEvent(
        type=kind, symbol=SYMBOL, venue=VENUE, ts_event=ts, ts_ingest=ts, payload=payload
    )


def depth(
    first: int, final: int, *, bids: Levels = (), asks: Levels = (), ts: datetime = T0
) -> MarketDataEvent:
    return _event(
        EventType.DEPTH_UPDATE,
        ts,
        {
            "first_update_id": first,
            "final_update_id": final,
            "bids": list(bids),
            "asks": list(asks),
        },
    )


def bbo(
    bid: float, ask: float, *, bid_qty: float = 1.0, ask_qty: float = 1.0, ts: datetime = T0
) -> MarketDataEvent:
    return _event(
        EventType.BOOK_TICKER,
        ts,
        {"bid_price": bid, "bid_qty": bid_qty, "ask_price": ask, "ask_qty": ask_qty},
    )


def trade(price: float, quantity: float = 0.1, *, ts: datetime = T0) -> MarketDataEvent:
    return _event(EventType.TRADE, ts, {"price": price, "quantity": quantity})


def make_order(
    order_id: str,
    side: OrderSide,
    quantity: float,
    price: float = 0.0,
    *,
    type: OrderType = OrderType.LIMIT,
    tif: str = "DAY",
    stop_price: float | None = None,
    trigger_side: str | None = None,
) -> Order:
    return Order(
        order_id=order_id,
        client_id=order_id,
        symbol=SYMBOL,
        venue=VENUE,
        side=side,
        type=type,
        price=price,
        quantity=quantity,
        ts_created=datetime.now(tz=timezone.utc),
        tif=tif,
        stop_price=stop_price,
        trigger_side=trigger_side,
    )


def make_fill(
    side: OrderSide,
    quantity: float,
    price: float = 100.0,
    *,
    fee: float = 0.0,
    liquidity: Literal["maker", "taker"] = "maker",
    ts: datetime = T0,
) -> Fill:
    return Fill("o", SYMBOL, VENUE, side, price, quantity, fee, liquidity, ts, ts)


def feature_snapshot(mid: float = 100.0, **overrides: Any) -> Any:
    """Return what the strategy sees of a still market around ``mid``."""

    values: dict[str, Any] = {
        "mid": mid,
        "prev_mid": mid,
        "bid": mid - 0.1,
        "ask": mid + 0.1,
        "bid_size": 1.0,
        "ask_size": 1.0,
        "spread": 0.2,
        "sigma": 0.01,
        "sigma_p50": 0.01,
        "ofi_0p5": 0.0,
        "imbalance": 0.5,
        "depth_median_bid": 1.0,
        "depth_median_ask": 1.0,
        "mid_velocity": 0.0,
        "ts": None,
    }
    features = importlib.import_module("strategy.as.features")
    return features.FeatureSnapshot(**(values | overrides))


# ---------------------------------------------------------------------------
# Engine sessions driven only through the bus
# ---------------------------------------------------------------------------
class FakeBinanceRest:
    """Return scripted depth snapshots. Exceptions in the script are raised."""

    def __init__(self, script: Iterable[Mapping[str, Any] | Exception]) -> None:
        self._script = list(script)
        self.calls = 0

    def __call__(self, **_: Any) -> "FakeBinanceRest":
        return self

    async def get_depth_snapshot(self, *, limit: int = 5000) -> Mapping[str, Any]:
        _ = limit
        step = self._script[min(self.calls, len(self._script) - 1)]
        self.calls += 1
        if isinstance(step, Exception):
            raise step
        return step

    async def close(self) -> None:
        return None


def rest_snapshot(update_id: int, *, bids: Levels, asks: Levels) -> dict[str, Any]:
    return {
        "lastUpdateId": update_id,
        "bids": [[str(price), str(qty)] for price, qty in bids],
        "asks": [[str(price), str(qty)] for price, qty in asks],
    }


@dataclass
class EngineSession:
    engine: L1Engine | L2Engine
    bus: EventBus[Any]
    task: asyncio.Task[None]
    fills: list[Fill] = field(default_factory=list)
    updates: list[tuple[str, OrderStatus]] = field(default_factory=list)

    async def send(self, order: Order) -> Order:
        await self.bus.publish("orders_in", order)
        await self.settle()
        return order

    async def market(self, *events: MarketDataEvent) -> None:
        for event in events:
            await self.bus.publish("market_data", event)
        await self.settle()

    async def settle(self, seconds: float = 0.005) -> None:
        await asyncio.sleep(seconds)
        if self.task.done():
            self.task.result()

    def filled(self, order_id: str | None = None) -> float:
        return sum(f.quantity for f in self.fills if order_id in (None, f.order_id))

    def position(self) -> float:
        return sum(f.quantity if f.side is OrderSide.BUY else -f.quantity for f in self.fills)


@asynccontextmanager
async def engine_session(
    engine_cls: type[L1Engine] | type[L2Engine], **rules: Any
) -> AsyncIterator[EngineSession]:
    """Run an engine the way the scripts do, with latency and jitter off by default."""

    settings = Settings.load(VENUE, symbol=SYMBOL)
    overrides: dict[str, Any] = {
        "fill_mode": "L2" if engine_cls is L2Engine else "L1",
        "queue_model": "none",
        "latency_place_ms": 0,
        "latency_cancel_ms": 0,
        "latency_jitter_ms": 0,
        "maker_fill_ratio": 1.0,
    }
    overrides.update(rules)
    configured = replace(PaperRules.from_settings(settings, symbol=SYMBOL), **overrides)
    bus: EventBus[Any] = EventBus()
    engine = engine_cls(settings=settings, bus=bus, rules=configured, symbol=SYMBOL)
    session = EngineSession(engine=engine, bus=bus, task=asyncio.create_task(engine.run()))

    async def on_fill(fill: Fill) -> None:
        session.fills.append(fill)

    async def on_update(order: Order) -> None:
        session.updates.append((order.order_id, order.status))

    bus.subscribe("fills", on_fill)
    bus.subscribe("order_updates", on_update)
    try:
        await session.settle()
        yield session
    finally:
        session.task.cancel()
        await asyncio.gather(session.task, return_exceptions=True)


# ---------------------------------------------------------------------------
# Storage
# ---------------------------------------------------------------------------
def _within(ts: datetime, start: datetime | None, end: datetime | None) -> bool:
    return (start is None or ts >= start) and (end is None or ts <= end)


class MemoryRepository:
    """In-memory MarketDataRepository with the query semantics of the SQL version."""

    engine = None

    def __init__(self) -> None:
        self.snapshots: list[dict[str, Any]] = []
        self.diffs: list[dict[str, Any]] = []
        self.trades: list[dict[str, Any]] = []
        self.bbo: list[dict[str, Any]] = []
        self.orders: dict[str, dict[str, Any]] = {}
        self.fills: list[dict[str, Any]] = []
        self.exposures: list[dict[str, Any]] = []
        self.params: list[dict[str, Any]] = []
        self.runs: dict[UUID, dict[str, Any]] = {}

    def __call__(self, **_: Any) -> "MemoryRepository":
        """Stand in for the class when a script builds its own repository."""

        return self

    async def close(self) -> None:
        return None

    # Market data -----------------------------------------------------------
    async def insert_snapshot(self, snapshot: Row) -> None:
        self.snapshots.append({**snapshot, "ts_snapshot": snapshot["ts"]})

    async def insert_l2_diff_batch(self, rows: Sequence[Row]) -> int:
        self.diffs.extend(dict(row) for row in rows)
        return len(rows)

    async def insert_bbo_batch(self, rows: Sequence[Row]) -> int:
        self.bbo.extend(dict(row) for row in rows)
        return len(rows)

    async def insert_trades_batch(self, rows: Sequence[Row]) -> int:
        self.trades.extend(dict(row) for row in rows)
        return len(rows)

    async def get_last_snapshot_before(self, symbol: str, ts: datetime | None) -> Row | None:
        rows = sorted(self.snapshots, key=lambda row: row["ts_snapshot"])
        if ts is None:
            return rows[0] if rows else None
        eligible = [row for row in rows if row["ts_snapshot"] <= ts]
        return eligible[-1] if eligible else None

    async def iter_l2_diffs_from_u(
        self,
        symbol: str,
        u_min: int,
        *,
        start_ts: datetime | None = None,
        end_ts: datetime | None = None,
    ) -> AsyncIterator[Row]:
        for row in sorted(self.diffs, key=lambda item: (item["ts"], item["u_from"])):
            if row["u_to"] >= u_min and _within(row["ts"], start_ts, end_ts):
                yield row

    async def iter_trades(
        self, symbol: str, *, start_ts: datetime | None = None, end_ts: datetime | None = None
    ) -> AsyncIterator[Row]:
        for row in sorted(self.trades, key=lambda item: item["ts"]):
            if _within(row["ts"], start_ts, end_ts):
                yield row

    async def iter_bbo(
        self, symbol: str, *, start_ts: datetime | None = None, end_ts: datetime | None = None
    ) -> AsyncIterator[Row]:
        for row in sorted(self.bbo, key=lambda item: item["ts"]):
            if _within(row["ts"], start_ts, end_ts):
                yield row

    async def fetch_bbo_rows(
        self, symbol: str, *, start_ts: datetime, end_ts: datetime
    ) -> list[Row]:
        return [row async for row in self.iter_bbo(symbol, start_ts=start_ts, end_ts=end_ts)]

    async def count_l2_diff_events(
        self, symbol: str, *, start_ts: datetime, end_ts: datetime
    ) -> Row:
        return {"diffs": sum(_within(row["ts"], start_ts, end_ts) for row in self.diffs)}

    # Trading ---------------------------------------------------------------
    async def upsert_order(
        self, order: Order, *, note: str | None = None, run_id: str | None = None
    ) -> None:
        self.orders[order.order_id] = {
            "id": order.order_id,
            "ts_submit": order.ts_created,
            "ts_ack": order.ts_ack,
            "ts_done": order.ts_done,
            "side": order.side.name,
            "px": order.price,
            "qty": order.quantity,
            "status": "CANCELED" if order.status is OrderStatus.CANCELLED else order.status.name,
            "run_id": run_id or order.run_id,
        }

    async def insert_fill(self, fill: Fill, *, run_id: str | None = None) -> None:
        self.fills.append(
            {
                "id": len(self.fills) + 1,
                "order_id": fill.order_id,
                "ts": fill.ts_event,
                "symbol": fill.symbol,
                "side": fill.side.name,
                "px": fill.price,
                "qty": fill.quantity,
                "liquidity": fill.liquidity.upper(),
                "fee": fill.fee,
                "run_id": run_id or fill.run_id,
            }
        )

    async def insert_exposure_batch(self, rows: Sequence[Row]) -> int:
        self.exposures.extend(dict(row) for row in rows)
        return len(rows)

    async def fetch_orders_by_run(self, run_id: str) -> list[Row]:
        return [row for row in self.orders.values() if row["run_id"] == run_id]

    async def fetch_fills_by_run(self, run_id: str) -> list[Row]:
        return [row for row in self.fills if row["run_id"] == run_id]

    async def fetch_exposures_by_run(self, run_id: str) -> list[Row]:
        return [row for row in self.exposures if row["run_id"] == run_id]

    # Parameters and runs ----------------------------------------------------
    async def insert_mm_params(self, params: Row) -> None:
        self.params.append(dict(params))

    async def latest_mm_params(self, symbol: str, *, before: datetime | None = None) -> Row | None:
        rows = [row for row in self.params if before is None or row["ts"] <= before]
        return max(rows, key=lambda row: row["ts"]) if rows else None

    async def register_run(self, *, run_uuid: UUID, **values: Any) -> int:
        assert run_uuid not in self.runs, "run_uuid is unique in the database"
        self.runs[run_uuid] = dict(values)
        return len(self.runs)

    async def complete_run(self, run_uuid: UUID, **values: Any) -> None:
        assert "ended_at" not in self.runs[run_uuid], "a run ends once"
        self.runs[run_uuid].update(values)

    async def get_run(self, run_uuid: Any) -> Row | None:
        return self.runs.get(UUID(str(run_uuid)))


# ---------------------------------------------------------------------------
# A recorded market
# ---------------------------------------------------------------------------
def record_market(
    repo: MemoryRepository,
    *,
    start: datetime = T0,
    seconds: float = 60.0,
    base: float = 60_000.0,
    first_update_id: int = 1_000,
    snapshot: bool = True,
) -> int:
    """Store a calm market that jumps every 2.5 s, far enough to reach passive quotes.

    Each 100 ms step stores one depth diff and one BBO. Every update ID is contiguous.
    Return the last update ID.
    """

    def ladder(mid: float) -> tuple[dict[float, float], dict[float, float]]:
        bids = {round(mid - 0.01 * (i + 1), 2): 1.0 + i for i in range(5)}
        asks = {round(mid + 0.01 * (i + 1), 2): 1.0 + i for i in range(5)}
        return bids, asks

    pattern = (0.0, -15.0, 0.0, 15.0)
    bids, asks = ladder(base)
    update_id = first_update_id
    if snapshot:
        repo.snapshots.append(
            {
                "ts_snapshot": start,
                "symbol": SYMBOL,
                "last_update_id": update_id,
                "bids": [[str(p), str(q)] for p, q in sorted(bids.items(), reverse=True)],
                "asks": [[str(p), str(q)] for p, q in sorted(asks.items())],
            }
        )
    for step in range(1, int(seconds * 10) + 1):
        ts = start + timedelta(milliseconds=100 * step)
        mid = base + pattern[(step // 25) % len(pattern)]
        new_bids, new_asks = ladder(mid)
        changed_bids = [[str(p), "0"] for p in bids if p not in new_bids]
        changed_asks = [[str(p), "0"] for p in asks if p not in new_asks]
        changed_bids += [[str(p), str(q)] for p, q in new_bids.items()]
        changed_asks += [[str(p), str(q)] for p, q in new_asks.items()]
        repo.diffs.append(
            {
                "ts": ts,
                "symbol": SYMBOL,
                "u_from": update_id + 1,
                "u_to": update_id + 3,
                "bids": changed_bids,
                "asks": changed_asks,
            }
        )
        update_id += 3
        bids, asks = new_bids, new_asks
        repo.bbo.append(
            {
                "ts": ts,
                "symbol": SYMBOL,
                "bid": max(bids),
                "bid_sz": bids[max(bids)],
                "ask": min(asks),
                "ask_sz": asks[min(asks)],
            }
        )
    return update_id


def without_hazard_fit(monkeypatch: pytest.MonkeyPatch) -> None:
    """Answer hazard-fit lookups as an empty table does, without a database."""

    async def no_fit(self: Any, symbol: str) -> None:
        return None

    monkeypatch.setattr("data.storage.repo_hazard.HazardPersistence.latest_fit", no_fit)


async def wait_until(condition: Callable[[], bool], *, timeout: float = 2.0) -> None:
    deadline = asyncio.get_running_loop().time() + timeout
    while not condition():
        if asyncio.get_running_loop().time() > deadline:
            raise AssertionError("condition was not met in time")
        await asyncio.sleep(0.001)


def record_queue_market(
    repo: MemoryRepository,
    *,
    activity: Sequence[float],
    start: datetime = T0,
    seconds: float = 120.0,
    first_update_id: int = 1_000,
    levels: int = 4,
    seed: int = 1,
) -> int:
    """Store a still market whose queues shrink in bursts and refill.

    ``activity[d]`` is the chance that the queue ``d`` ticks behind the best quote loses half
    of its quantity in a 100 ms step. The other steps leave it unchanged.
    """

    rng = random.Random(seed)
    prices = {
        OrderSide.BUY: [round(100.0 - 0.01 * (i + 1), 2) for i in range(levels)],
        OrderSide.SELL: [round(100.0 + 0.01 * i, 2) for i in range(levels)],
    }
    full = 8.0
    queues = {(side, i): full for side in prices for i in range(levels)}

    def ladder(side: OrderSide) -> list[list[str]]:
        return [[str(price), str(queues[side, i])] for i, price in enumerate(prices[side])]

    repo.snapshots.append(
        {
            "ts_snapshot": start,
            "symbol": SYMBOL,
            "last_update_id": first_update_id,
            "bids": ladder(OrderSide.BUY),
            "asks": ladder(OrderSide.SELL),
        }
    )
    update_id = first_update_id
    for step in range(1, int(seconds * 10) + 1):
        ts = start + timedelta(milliseconds=100 * step)
        changed: dict[OrderSide, list[list[str]]] = {OrderSide.BUY: [], OrderSide.SELL: []}
        for (side, i), quantity in list(queues.items()):
            chance = activity[i] if i < len(activity) else 0.0
            if rng.random() < chance:
                queues[side, i] = round(quantity / 2, 6)
            elif quantity < full and rng.random() < 0.5:
                queues[side, i] = full
            else:
                continue
            changed[side].append([str(prices[side][i]), str(queues[side, i])])
            if i == 0 and queues[side, i] < quantity:
                repo.trades.append(
                    {
                        "ts": ts,
                        "symbol": SYMBOL,
                        "px": str(prices[side][i]),
                        "sz": str(quantity - queues[side, i]),
                        "aggressor": "S" if side is OrderSide.BUY else "B",
                        "trade_id": len(repo.trades) + 1,
                    }
                )
        repo.diffs.append(
            {
                "ts": ts,
                "symbol": SYMBOL,
                "u_from": update_id + 1,
                "u_to": update_id + 1,
                "bids": changed[OrderSide.BUY],
                "asks": changed[OrderSide.SELL],
            }
        )
        update_id += 1
    return update_id
