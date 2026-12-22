"""Replay market data events from storage into the event bus."""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
from dataclasses import dataclass
from datetime import datetime, timezone
from typing import Any, AsyncIterator, Iterable, List, Mapping, Protocol, Tuple
from uuid import UUID, uuid4

from core.config import AppConfig, Settings
from core.eventbus import EventBus
from core.types import EventType, MarketDataEvent, MarketMessage
from simulator.book import OrderBook, OrderBookOutOfSync

LOGGER = logging.getLogger(__name__)

EventPriority = {"diff": 0, "trade": 1, "bbo": 2}


def _iso(ts: datetime) -> str:
    if ts.tzinfo is None:
        ts = ts.replace(tzinfo=timezone.utc)
    return ts.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


def _float_ladder(levels: Iterable[Iterable[Any]]) -> List[Tuple[float, float]]:
    ladder: List[Tuple[float, float]] = []
    for price, qty in levels:
        ladder.append((float(price), float(qty)))
    return ladder


class ReplayRepository(Protocol):
    """Storage operations used while replaying recorded market data."""

    async def register_run(
        self,
        *,
        run_uuid: UUID,
        started_at: datetime,
        symbol: str,
        mode: str,
        deterministic: bool,
        global_seed: str | None,
        hazard_fit_id: int | None,
        code_rev: str | None,
        config_hash: str | None,
        notes: str | None = None,
    ) -> int: ...

    async def complete_run(self, run_uuid: UUID, *, ended_at: datetime) -> None: ...

    async def get_last_snapshot_before(
        self, symbol: str, ts: datetime | None
    ) -> Mapping[str, Any] | None: ...

    def iter_l2_diffs_from_u(
        self, symbol: str, u_min: int, /, *, start_ts: datetime | None, end_ts: datetime | None
    ) -> AsyncIterator[Mapping[str, Any]]: ...

    def iter_trades(
        self, symbol: str, /, *, start_ts: datetime | None, end_ts: datetime | None
    ) -> AsyncIterator[Mapping[str, Any]]: ...

    def iter_bbo(
        self, symbol: str, /, *, start_ts: datetime | None, end_ts: datetime | None
    ) -> AsyncIterator[Mapping[str, Any]]: ...


@dataclass(slots=True, init=False)
class MarketDataReplayer:
    """Sequentially emit events from persisted storage onto the bus."""

    settings: Settings
    repo: ReplayRepository
    bus: EventBus[MarketMessage]
    config: AppConfig
    register_run: bool

    def __init__(
        self,
        settings: Settings,
        repo: ReplayRepository,
        bus: EventBus[MarketMessage],
        config: AppConfig | None = None,
        *,
        register_run: bool = True,
    ) -> None:
        # A strategy session already owns the run that its fills and KPIs refer to.
        self.settings = settings
        self.repo = repo
        self.bus = bus
        self.config = config if config is not None else settings.app
        self.register_run = register_run

    async def run(self) -> None:
        run_uuid = await self._open_run() if self.register_run else None

        symbols = self.config.symbol_list or [self.settings.symbol]
        tasks = [asyncio.create_task(self._run_symbol(symbol)) for symbol in symbols]
        try:
            await asyncio.gather(*tasks)
        finally:
            # gather propagates the first exception before sibling readers finish.
            for task in tasks:
                if not task.done():
                    task.cancel()
            await asyncio.gather(*tasks, return_exceptions=True)
            if run_uuid is not None:
                try:
                    await self.repo.complete_run(run_uuid, ended_at=datetime.now(timezone.utc))
                except Exception:
                    LOGGER.exception("Unable to close replay run metadata")

    async def _open_run(self) -> UUID | None:
        """Register a standalone replay. A storage failure must not block the replay."""
        config_hash = hashlib.sha256(
            json.dumps(self.settings.paper, default=str, sort_keys=True).encode("utf-8")
        ).hexdigest()
        run_uuid = uuid4()
        try:
            await self.repo.register_run(
                run_uuid=run_uuid,
                started_at=datetime.now(timezone.utc),
                symbol=",".join(self.config.symbol_list),
                mode="replay",
                deterministic=self.config.deterministic,
                global_seed=(
                    str(self.config.global_seed) if self.config.global_seed is not None else None
                ),
                hazard_fit_id=None,
                code_rev=None,
                config_hash=config_hash,
                notes=None,
            )
        except Exception:  # pragma: no cover - operational log
            LOGGER.exception("Unable to register replay run metadata")
            return None
        return run_uuid

    async def _run_symbol(self, symbol: str) -> None:
        start_ts = self.config.replay_from
        end_ts = self.config.replay_to
        symbol = symbol.upper()

        snapshot = await self.repo.get_last_snapshot_before(symbol, start_ts)
        book = OrderBook(symbol=symbol)
        last_update_id = None
        if snapshot:
            last_update_id = snapshot["last_update_id"]
            await self._apply_snapshot(book, symbol, snapshot)

        depth_rows = [
            row
            async for row in self.repo.iter_l2_diffs_from_u(
                symbol, last_update_id or 0, start_ts=start_ts, end_ts=end_ts
            )
        ]
        trade_rows = [
            row async for row in self.repo.iter_trades(symbol, start_ts=start_ts, end_ts=end_ts)
        ]
        bbo_rows = [
            row async for row in self.repo.iter_bbo(symbol, start_ts=start_ts, end_ts=end_ts)
        ]

        events: list[tuple[datetime, str, Mapping[str, Any]]] = []
        for row in depth_rows:
            events.append((row["ts"], "diff", row))
        for row in trade_rows:
            events.append((row["ts"], "trade", row))
        for row in bbo_rows:
            events.append((row["ts"], "bbo", row))
        events.sort(key=lambda item: (item[0], EventPriority[item[1]]))

        last_ts: datetime | None = None
        for ts, kind, row in events:
            if (
                not self.config.deterministic
                and last_ts is not None
                and self.config.replay_speed > 0
            ):
                delta = (ts - last_ts).total_seconds() / self.config.replay_speed
                if delta > 0:
                    await asyncio.sleep(delta)
            last_ts = ts

            if kind == "diff":
                await self._emit_diff(book, symbol, row)
            elif kind == "trade":
                await self._emit_trade(symbol, row)
            elif kind == "bbo":
                await self._emit_bbo(symbol, row)

    async def _apply_snapshot(
        self, book: OrderBook, symbol: str, snapshot: Mapping[str, Any]
    ) -> None:
        bids = _float_ladder(snapshot.get("bids", []))
        asks = _float_ladder(snapshot.get("asks", []))
        ts_snapshot = snapshot.get("ts_snapshot") or snapshot.get("ts")
        ts_snapshot = (
            ts_snapshot if isinstance(ts_snapshot, datetime) else _ensure_datetime(ts_snapshot)
        )
        book.apply_snapshot(bids=bids, asks=asks, last_update_id=int(snapshot["last_update_id"]))

        message = {
            "kind": "L2_SNAPSHOT",
            "symbol": symbol,
            "ts": _iso(ts_snapshot),
            "last_update_id": snapshot["last_update_id"],
            "bids": snapshot.get("bids", []),
            "asks": snapshot.get("asks", []),
        }
        await self.bus.publish(f"md.depth.snapshot.{symbol}", message)

        event = MarketDataEvent(
            type=EventType.DEPTH_SNAPSHOT,
            symbol=symbol,
            venue=self.settings.venue_key,
            ts_event=ts_snapshot,
            ts_ingest=ts_snapshot,
            payload={
                "last_update_id": snapshot["last_update_id"],
                "bids": bids,
                "asks": asks,
            },
        )
        await self.bus.publish("market_data", event)

    async def _emit_diff(self, book: OrderBook, symbol: str, row: Mapping[str, Any]) -> None:
        ts: datetime = row["ts"]
        bids = _float_ladder(row.get("bids", []))
        asks = _float_ladder(row.get("asks", []))
        diff_payload = {
            "first_update_id": row["u_from"],
            "final_update_id": row["u_to"],
            "bids": bids,
            "asks": asks,
        }
        try:
            book.buffer_depth_update(
                {
                    "first_update_id": row["u_from"],
                    "final_update_id": row["u_to"],
                    "bids": bids,
                    "asks": asks,
                }
            )
        except OrderBookOutOfSync:
            LOGGER.warning("Order book out of sync for %s at %s; resyncing", symbol, ts)
            snapshot = await self.repo.get_last_snapshot_before(symbol, ts)
            if snapshot:
                await self._apply_snapshot(book, symbol, snapshot)
                try:
                    book.buffer_depth_update(
                        {
                            "first_update_id": row["u_from"],
                            "final_update_id": row["u_to"],
                            "bids": bids,
                            "asks": asks,
                        }
                    )
                except OrderBookOutOfSync:
                    LOGGER.error("Unable to resync order book for %s", symbol)
            else:
                LOGGER.error("Missing snapshot to resync order book for %s", symbol)

        message = {
            "kind": "L2_DIFF",
            "symbol": symbol,
            "ts": _iso(ts),
            "u_from": row["u_from"],
            "u_to": row["u_to"],
            "bids": row.get("bids", []),
            "asks": row.get("asks", []),
        }
        await self.bus.publish(f"md.depth.diff.{symbol}", message)

        event = MarketDataEvent(
            type=EventType.DEPTH_UPDATE,
            symbol=symbol,
            venue=self.settings.venue_key,
            ts_event=ts,
            ts_ingest=ts,
            payload=diff_payload,
        )
        await self.bus.publish("market_data", event)

    async def _emit_trade(self, symbol: str, row: Mapping[str, Any]) -> None:
        ts: datetime = row["ts"]
        message = {
            "kind": "TRADE",
            "symbol": symbol,
            "ts": _iso(ts),
            "px": str(row["px"]),
            "sz": str(row["sz"]),
            "aggressor": row.get("aggressor"),
            "trade_id": row.get("trade_id"),
        }
        await self.bus.publish(f"md.trade.{symbol}", message)

        event = MarketDataEvent(
            type=EventType.TRADE,
            symbol=symbol,
            venue=self.settings.venue_key,
            ts_event=ts,
            ts_ingest=ts,
            payload={
                "price": float(row["px"]),
                "quantity": float(row["sz"]),
                "aggressor": row.get("aggressor"),
                "trade_id": row.get("trade_id"),
            },
        )
        await self.bus.publish("market_data", event)

    async def _emit_bbo(self, symbol: str, row: Mapping[str, Any]) -> None:
        ts: datetime = row["ts"]
        message = {
            "kind": "BBO",
            "symbol": symbol,
            "ts": _iso(ts),
            "bid": str(row["bid"]),
            "bid_sz": str(row["bid_sz"]),
            "ask": str(row["ask"]),
            "ask_sz": str(row["ask_sz"]),
        }
        await self.bus.publish(f"md.bbo.{symbol}", message)

        event = MarketDataEvent(
            type=EventType.BOOK_TICKER,
            symbol=symbol,
            venue=self.settings.venue_key,
            ts_event=ts,
            ts_ingest=ts,
            payload={
                "bid_price": float(row["bid"]),
                "bid_qty": float(row["bid_sz"]),
                "ask_price": float(row["ask"]),
                "ask_qty": float(row["ask_sz"]),
            },
        )
        await self.bus.publish("market_data", event)


def _ensure_datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        text = value.strip().replace("Z", "+00:00")
        return datetime.fromisoformat(text)
    raise TypeError(f"Unsupported datetime value {value!r}")


__all__ = ["MarketDataReplayer"]
