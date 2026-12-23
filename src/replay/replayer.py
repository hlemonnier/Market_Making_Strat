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

from core.clock import ReplayClock
from core.config import AppConfig, Settings
from core.eventbus import EventBus
from core.types import EventType, MarketDataEvent, MarketMessage
from simulator.book import OrderBook, OrderBookOutOfSync

LOGGER = logging.getLogger(__name__)

EventPriority = {"snapshot": -1, "diff": 0, "trade": 1, "bbo": 2}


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
    clock: ReplayClock | None

    def __init__(
        self,
        settings: Settings,
        repo: ReplayRepository,
        bus: EventBus[MarketMessage],
        config: AppConfig | None = None,
        *,
        register_run: bool = True,
        clock: ReplayClock | None = None,
    ) -> None:
        # A strategy session already owns the run that its fills and KPIs refer to.
        self.settings = settings
        self.repo = repo
        self.bus = bus
        self.config = config if config is not None else settings.app
        self.register_run = register_run
        self.clock = clock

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
        start_ts = _as_utc(self.config.replay_from)
        end_ts = _as_utc(self.config.replay_to)
        symbol = symbol.upper()
        recording = _RecordedBook(repo=self.repo, symbol=symbol)

        # Start from the last snapshot before the window, or from the first one recorded.
        await recording.sync(start_ts)
        last_update_id = recording.book.last_update_id
        depth_rows = [
            row
            async for row in self.repo.iter_l2_diffs_from_u(
                symbol,
                last_update_id or 0,
                start_ts=start_ts if last_update_id is None else None,
                end_ts=end_ts,
            )
        ]
        trade_rows = [
            row async for row in self.repo.iter_trades(symbol, start_ts=start_ts, end_ts=end_ts)
        ]
        bbo_rows = [
            row async for row in self.repo.iter_bbo(symbol, start_ts=start_ts, end_ts=end_ts)
        ]

        events: list[tuple[datetime, str, Mapping[str, Any]]] = []
        if recording.snapshot_ts is not None:
            events.append((start_ts or recording.snapshot_ts, "snapshot", {}))
        for row in depth_rows:
            if start_ts is not None and row["ts"] < start_ts:
                await recording.apply(row)
            else:
                events.append((row["ts"], "diff", row))
        for row in trade_rows:
            events.append((row["ts"], "trade", row))
        for row in bbo_rows:
            events.append((row["ts"], "bbo", row))
        events.sort(key=lambda item: (item[0], EventPriority[item[1]]))

        last_ts: datetime | None = None
        diffs = diffs_out_of_sync = 0
        for index, (ts, kind, row) in enumerate(events):
            if (
                not self.config.deterministic
                and last_ts is not None
                and self.config.replay_speed > 0
            ):
                delta = (ts - last_ts).total_seconds() / self.config.replay_speed
                if delta > 0:
                    await asyncio.sleep(delta)
            elif index % 1_000 == 0:
                await asyncio.sleep(0)  # Let signals and other tasks run.
            last_ts = ts

            await self._advance(ts)
            if kind == "snapshot":
                if recording.in_sync:
                    await self._emit_snapshot(recording.book, symbol, ts)
            elif kind == "diff":
                await self._emit_diff(recording, symbol, row)
                diffs += 1
                diffs_out_of_sync += not recording.in_sync
            elif kind == "trade":
                await self._emit_trade(symbol, row)
            elif kind == "bbo":
                await self._emit_bbo(symbol, row)

        if diffs_out_of_sync:
            LOGGER.error(
                "The recorded %s book was out of sync for %d of %d diffs, because no stored "
                "snapshot connects to them. The L2 engine cannot trade during that time.",
                symbol,
                diffs_out_of_sync,
                diffs,
            )

    async def _advance(self, ts: datetime) -> None:
        if self.clock is not None:
            await self.clock.advance(ts)

    async def _emit_snapshot(self, book: OrderBook, symbol: str, ts: datetime) -> None:
        bids = sorted(book.bids.items(), reverse=True)
        asks = sorted(book.asks.items())
        message = {
            "kind": "L2_SNAPSHOT",
            "symbol": symbol,
            "ts": _iso(ts),
            "last_update_id": book.last_update_id,
            "bids": bids,
            "asks": asks,
        }
        await self.bus.publish(f"md.depth.snapshot.{symbol}", message)

        event = MarketDataEvent(
            type=EventType.DEPTH_SNAPSHOT,
            symbol=symbol,
            venue=self.settings.venue_key,
            ts_event=ts,
            ts_ingest=ts,
            payload={"last_update_id": book.last_update_id, "bids": bids, "asks": asks},
        )
        await self.bus.publish("market_data", event)

    async def _emit_diff(
        self, recording: "_RecordedBook", symbol: str, row: Mapping[str, Any]
    ) -> None:
        ts: datetime = row["ts"]
        resynced = await recording.apply(row)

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

        if resynced:
            # The book already contains this diff, so consumers take it as a whole.
            await self._emit_snapshot(recording.book, symbol, ts)
        event = MarketDataEvent(
            type=EventType.DEPTH_UPDATE,
            symbol=symbol,
            venue=self.settings.venue_key,
            ts_event=ts,
            ts_ingest=ts,
            payload={
                "first_update_id": row["u_from"],
                "final_update_id": row["u_to"],
                "bids": _float_ladder(row.get("bids", [])),
                "asks": _float_ladder(row.get("asks", [])),
            },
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


class _RecordedBook:
    """Rebuild a recorded book from its diffs and the snapshots that connect to them."""

    def __init__(self, *, repo: ReplayRepository, symbol: str) -> None:
        self.book = OrderBook(symbol=symbol)
        self.snapshot_ts: datetime | None = None
        self._repo = repo
        self._symbol = symbol
        self._rejected_snapshot: int | None = None

    @property
    def in_sync(self) -> bool:
        return self.book.last_update_id is not None

    async def apply(self, row: Mapping[str, Any]) -> bool:
        """Apply a diff. Return True when it took a snapshot to do so."""

        update = {
            "first_update_id": row["u_from"],
            "final_update_id": row["u_to"],
            "bids": _float_ladder(row.get("bids", [])),
            "asks": _float_ladder(row.get("asks", [])),
        }
        try:
            self.book.buffer_depth_update(update)
        except OrderBookOutOfSync as exc:
            LOGGER.warning("Recorded book for %s lost sync: %s", self._symbol, exc)
            self.book.mark_out_of_sync(update)
        return not self.in_sync and await self.sync(row["ts"])

    async def sync(self, ts: datetime | None) -> bool:
        """Load the last snapshot stored by ``ts`` if it connects to the buffered diffs."""

        snapshot = await self._repo.get_last_snapshot_before(self._symbol, ts)
        if not snapshot:
            return False
        last_update_id = int(snapshot["last_update_id"])
        if last_update_id == self._rejected_snapshot:
            return False
        try:
            self.book.apply_snapshot(
                bids=_float_ladder(snapshot.get("bids", [])),
                asks=_float_ladder(snapshot.get("asks", [])),
                last_update_id=last_update_id,
            )
        except OrderBookOutOfSync:
            self._rejected_snapshot = last_update_id
            return False
        self.snapshot_ts = _ensure_datetime(snapshot.get("ts_snapshot") or snapshot.get("ts"))
        return True


def _as_utc(value: datetime | None) -> datetime | None:
    """Read bounds without a timezone as UTC, like every stored timestamp."""

    if value is not None and value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value


__all__ = ["MarketDataReplayer"]
