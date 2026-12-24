"""High-level repository helpers for market data and trading persistence."""

from __future__ import annotations

import uuid
from dataclasses import dataclass
from datetime import datetime
from decimal import Decimal
from typing import Any, AsyncIterator, Iterable, Mapping, Sequence

from sqlalchemy import Select, func, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import CursorResult
from sqlalchemy.ext.asyncio import AsyncEngine

from core.config import Settings
from core.types import Fill, Order, OrderSide, OrderStatus, OrderType
from data.storage import models as m
from data.storage.db import create_async_engine

Number = str | int | float | Decimal
LadderInput = Iterable[Sequence[Number]]
STATUS_MAP: dict[OrderStatus, str] = {
    OrderStatus.NEW: "NEW",
    OrderStatus.WORKING: "WORKING",
    OrderStatus.PARTIAL: "PARTIALLY_FILLED",
    OrderStatus.FILLED: "FILLED",
    OrderStatus.CANCELLED: "CANCELED",
    OrderStatus.REJECTED: "REJECTED",
}
TYPE_MAP: dict[OrderType, str] = {
    OrderType.LIMIT: "LIMIT",
    OrderType.MARKET: "MARKET",
    OrderType.POST_ONLY: "LIMIT",
}


def _to_decimal_str(value: Number) -> str:
    decimal_value = Decimal(str(value))
    return format(decimal_value, "f")


def _normalize_ladder(levels: LadderInput) -> list[list[str]]:
    ladder: list[list[str]] = []
    for entry in levels:
        if len(entry) != 2:
            raise ValueError(f"Level must contain price and quantity, got {entry!r}")
        price, quantity = entry
        ladder.append([_to_decimal_str(price), _to_decimal_str(quantity)])
    return ladder


def _ensure_datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value
    if isinstance(value, (int, float)):
        return datetime.fromtimestamp(float(value))
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("Empty datetime string")
        if text.endswith("Z"):
            text = text[:-1] + "+00:00"
        return datetime.fromisoformat(text)
    raise TypeError(f"Unsupported datetime value {value!r}")


def _symbol_upper(symbol: str) -> str:
    return symbol.upper()


def _optional_datetime(value: Any) -> datetime | None:
    if value is None:
        return None
    return _ensure_datetime(value)


def _ensure_uuid(value: Any) -> uuid.UUID:
    if isinstance(value, uuid.UUID):
        return value
    return uuid.UUID(str(value))


def _decimal_or_none(value: Any) -> str | None:
    if value in (None, ""):
        return None
    return _to_decimal_str(value)


def _normalize_side(value: Any) -> str:
    if isinstance(value, OrderSide):
        return value.name
    if isinstance(value, str):
        text = value.strip()
        if not text:
            raise ValueError("Empty side value")
        return text.upper()
    raise TypeError(f"Unsupported side value {value!r}")


@dataclass(slots=True, init=False)
class MarketDataRepository:
    """Append-only access layer to persist and stream market and trading data."""

    settings: Settings
    echo_sql: bool
    engine: AsyncEngine

    def __init__(
        self, settings: Settings, echo_sql: bool = False, engine: AsyncEngine | None = None
    ) -> None:
        self.settings = settings
        self.echo_sql = echo_sql
        self.engine = (
            engine
            if engine is not None
            else create_async_engine(settings.database_dsn, echo=echo_sql)
        )

    # ------------------------------------------------------------------
    # Insert helpers
    # ------------------------------------------------------------------
    async def insert_l2_diff_batch(self, rows: Sequence[Mapping[str, Any]]) -> int:
        if not rows:
            return 0
        payload = []
        for row in rows:
            payload.append(
                {
                    "ts": _ensure_datetime(row["ts"]),
                    "symbol": _symbol_upper(row["symbol"]),
                    "u_from": int(row["u_from"]),
                    "u_to": int(row["u_to"]),
                    "bids": _normalize_ladder(row.get("bids", [])),
                    "asks": _normalize_ladder(row.get("asks", [])),
                    "source": row.get("source", "ws"),
                }
            )
        stmt = (
            insert(m.md_l2_diff).values(payload)
            # Migration 0006 changes the key, so accept a conflict on either version of it.
            .on_conflict_do_nothing()
        )
        result = await self._execute(stmt)
        return result.rowcount or 0

    async def insert_snapshot(self, snapshot: Mapping[str, Any]) -> None:
        record = {
            "ts_snapshot": _ensure_datetime(snapshot["ts"]),
            "symbol": _symbol_upper(snapshot["symbol"]),
            "last_update_id": int(snapshot["last_update_id"]),
            "bids": _normalize_ladder(snapshot.get("bids", [])),
            "asks": _normalize_ladder(snapshot.get("asks", [])),
            "source": snapshot.get("source", "rest"),
        }
        stmt = (
            insert(m.md_l2_snapshot)
            .values(record)
            .on_conflict_do_nothing(
                index_elements=[m.md_l2_snapshot.c.symbol, m.md_l2_snapshot.c.last_update_id]
            )
        )
        await self._execute(stmt)

    async def insert_bbo_batch(self, rows: Sequence[Mapping[str, Any]]) -> int:
        if not rows:
            return 0
        payload = []
        for row in rows:
            bid = Decimal(str(row["bid"]))
            ask = Decimal(str(row["ask"]))
            if bid >= ask:
                continue
            payload.append(
                {
                    "ts": _ensure_datetime(row["ts"]),
                    "symbol": _symbol_upper(row["symbol"]),
                    "bid": _to_decimal_str(bid),
                    "bid_sz": _to_decimal_str(row.get("bid_sz", 0)),
                    "ask": _to_decimal_str(ask),
                    "ask_sz": _to_decimal_str(row.get("ask_sz", 0)),
                    "source": row.get("source", "ws"),
                }
            )
        if not payload:
            return 0
        stmt = insert(m.md_bbo).values(payload)
        result = await self._execute(stmt)
        return result.rowcount or 0

    async def insert_trades_batch(self, rows: Sequence[Mapping[str, Any]]) -> int:
        if not rows:
            return 0
        payload = []
        for row in rows:
            payload.append(
                {
                    "ts": _ensure_datetime(row["ts"]),
                    "symbol": _symbol_upper(row["symbol"]),
                    "px": _to_decimal_str(row["px"]),
                    "sz": _to_decimal_str(row["sz"]),
                    "aggressor": row.get("aggressor", ""),
                    "trade_id": int(row["trade_id"]),
                }
            )
        stmt = (
            insert(m.md_trades)
            .values(payload)
            .on_conflict_do_nothing(index_elements=[m.md_trades.c.symbol, m.md_trades.c.trade_id])
        )
        result = await self._execute(stmt)
        return result.rowcount or 0

    async def upsert_order(
        self, order: Order, *, note: str | None = None, run_id: str | None = None
    ) -> None:
        try:
            order_id = _ensure_uuid(order.order_id)
        except (TypeError, ValueError):
            return

        status = STATUS_MAP.get(order.status)
        if status is None:
            raise ValueError(f"Unsupported order status: {order.status}")

        order_type = TYPE_MAP.get(order.type)
        if order_type is None:
            raise ValueError(f"Unsupported order type: {order.type}")

        record = {
            "id": order_id,
            "client_id": order.client_id,
            "ts_submit": _ensure_datetime(order.ts_created),
            "symbol": _symbol_upper(order.symbol),
            "side": order.side.name,
            "type": order_type,
            "tif": (order.tif or "DAY").upper(),
            "px": _to_decimal_str(order.price) if order.price is not None else None,
            "qty": _to_decimal_str(order.quantity),
            "status": status,
            "ts_ack": _optional_datetime(order.ts_ack),
            "ts_done": _optional_datetime(order.ts_done),
            "note": note,
            "run_id": run_id or order.run_id,
        }
        stmt = (
            insert(m.orders)
            .values(record)
            .on_conflict_do_update(
                index_elements=[m.orders.c.id],
                set_={key: value for key, value in record.items() if key != "id"},
            )
        )
        await self._execute(stmt)

    async def insert_fill(self, fill: Fill, *, run_id: str | None = None) -> None:
        try:
            order_id = _ensure_uuid(fill.order_id)
        except (TypeError, ValueError):
            return

        record = {
            "order_id": order_id,
            "ts": _ensure_datetime(fill.ts_event),
            "symbol": _symbol_upper(fill.symbol),
            "px": _to_decimal_str(fill.price),
            "qty": _to_decimal_str(fill.quantity),
            "liquidity": fill.liquidity.upper(),
            "fee": _to_decimal_str(fill.fee),
            "run_id": run_id or fill.run_id,
        }
        stmt = insert(m.fills).values(record)
        await self._execute(stmt)

    async def insert_exposure_batch(self, rows: Sequence[Mapping[str, Any]]) -> int:
        if not rows:
            return 0
        payload = []
        for row in rows:
            payload.append(
                {
                    "symbol": _symbol_upper(row["symbol"]),
                    "side": _normalize_side(row["side"]),
                    "delta_ticks": int(row["delta_ticks"]),
                    "ts_start": _ensure_datetime(row["ts_start"]),
                    "ts_end": _ensure_datetime(row["ts_end"]),
                    "time_exposed": _to_decimal_str(row.get("time_exposed", 0)),
                    "fills_cnt": int(row.get("fills_cnt", 0)),
                    "fills_qty": _to_decimal_str(row.get("fills_qty", 0)),
                    "spread_avg": _decimal_or_none(row.get("spread_avg")),
                    "ofi_avg": _decimal_or_none(row.get("ofi_avg")),
                    "imbalance_avg": _decimal_or_none(row.get("imbalance_avg")),
                    "run_id": row.get("run_id"),
                }
            )
        stmt = insert(m.mm_exposures).values(payload)
        result = await self._execute(stmt)
        return result.rowcount or 0

    async def insert_mm_params(self, params: Mapping[str, Any]) -> None:
        record = {
            "ts": _ensure_datetime(params["ts"]),
            "symbol": _symbol_upper(params["symbol"]),
            "a": _to_decimal_str(params["A"]),
            "k": _to_decimal_str(params["k"]),
            "sigma": _to_decimal_str(params["sigma"]),
            "gamma": _to_decimal_str(params["gamma"]),
            "tau": _to_decimal_str(params["tau"]),
            "spread_scale": _to_decimal_str(params["spread_scale"]),
        }
        stmt = insert(m.mm_params).values(record)
        await self._execute(stmt)

    async def latest_mm_params(
        self, symbol: str, *, before: datetime | None = None
    ) -> Mapping[str, Any] | None:
        stmt = (
            select(m.mm_params)
            .where(m.mm_params.c.symbol == _symbol_upper(symbol))
            .order_by(m.mm_params.c.ts.desc())
            .limit(1)
        )
        if before is not None:
            stmt = stmt.where(m.mm_params.c.ts <= before)
        async with self.engine.connect() as conn:
            result = await conn.execute(stmt)
            row = result.first()
        return dict(row._mapping) if row else None

    async def aggregate_exposures(
        self,
        symbol: str,
        *,
        start_ts: datetime | None,
        end_ts: datetime | None,
        run_id: str | None = None,
    ) -> list[Mapping[str, Any]]:
        stmt = select(
            m.mm_exposures.c.delta_ticks,
            func.sum(m.mm_exposures.c.time_exposed).label("time_exposed"),
            func.sum(m.mm_exposures.c.fills_qty).label("fills_qty"),
            func.sum(m.mm_exposures.c.fills_cnt).label("fills_cnt"),
            func.avg(m.mm_exposures.c.spread_avg).label("spread_avg"),
        ).where(m.mm_exposures.c.symbol == _symbol_upper(symbol))
        if start_ts is not None:
            stmt = stmt.where(m.mm_exposures.c.ts_end >= start_ts)
        if end_ts is not None:
            stmt = stmt.where(m.mm_exposures.c.ts_start <= end_ts)
        if run_id is not None:
            stmt = stmt.where(m.mm_exposures.c.run_id == run_id)
        stmt = stmt.group_by(m.mm_exposures.c.delta_ticks)
        async with self.engine.connect() as conn:
            result = await conn.execute(stmt)
            rows = result.fetchall()
        return [dict(row._mapping) for row in rows]

    async def fetch_orders_by_run(self, run_id: str) -> list[Mapping[str, Any]]:
        stmt = select(m.orders).where(m.orders.c.run_id == run_id)
        async with self.engine.connect() as conn:
            result = await conn.execute(stmt)
            rows = result.fetchall()
        return [dict(row._mapping) for row in rows]

    async def fetch_fills_by_run(self, run_id: str) -> list[Mapping[str, Any]]:
        stmt = (
            select(
                m.fills.c.id,
                m.fills.c.order_id,
                m.fills.c.ts,
                m.fills.c.symbol,
                m.fills.c.px,
                m.fills.c.qty,
                m.fills.c.liquidity,
                m.fills.c.fee,
                m.fills.c.run_id,
                m.orders.c.side,
            )
            .select_from(m.fills.join(m.orders, m.fills.c.order_id == m.orders.c.id))
            .where(m.fills.c.run_id == run_id)
            .order_by(m.fills.c.ts)
        )
        async with self.engine.connect() as conn:
            result = await conn.execute(stmt)
            rows = result.fetchall()
        return [dict(row._mapping) for row in rows]

    async def fetch_exposures_by_run(self, run_id: str) -> list[Mapping[str, Any]]:
        stmt = select(m.mm_exposures).where(m.mm_exposures.c.run_id == run_id)
        async with self.engine.connect() as conn:
            result = await conn.execute(stmt)
            rows = result.fetchall()
        return [dict(row._mapping) for row in rows]

    async def fetch_bbo_rows(
        self,
        symbol: str,
        *,
        start_ts: datetime,
        end_ts: datetime,
    ) -> list[Mapping[str, Any]]:
        stmt = (
            select(m.md_bbo)
            .where(m.md_bbo.c.symbol == _symbol_upper(symbol))
            .where(m.md_bbo.c.ts >= start_ts)
            .where(m.md_bbo.c.ts <= end_ts)
            .order_by(m.md_bbo.c.ts)
        )
        async with self.engine.connect() as conn:
            result = await conn.execute(stmt)
            rows = result.fetchall()
        return [dict(row._mapping) for row in rows]

    async def count_l2_diff_events(
        self,
        symbol: str,
        *,
        start_ts: datetime,
        end_ts: datetime,
    ) -> Mapping[str, Any]:
        stmt = (
            select(func.count().label("diffs"))
            .select_from(m.md_l2_diff)
            .where(m.md_l2_diff.c.symbol == _symbol_upper(symbol))
            .where(m.md_l2_diff.c.ts >= start_ts)
            .where(m.md_l2_diff.c.ts <= end_ts)
        )
        async with self.engine.connect() as conn:
            result = await conn.execute(stmt)
            row = result.first()
        return dict(row._mapping) if row else {"diffs": 0}

    async def fetch_fills(
        self,
        symbol: str,
        *,
        start_ts: datetime | None,
        end_ts: datetime | None,
        run_id: str | None = None,
    ) -> list[Mapping[str, Any]]:
        stmt = (
            select(
                m.fills.c.ts,
                m.fills.c.qty,
                m.fills.c.px,
                m.fills.c.fee,
                m.fills.c.liquidity,
                m.orders.c.side,
                m.fills.c.run_id,
            )
            .select_from(m.fills.join(m.orders, m.fills.c.order_id == m.orders.c.id))
            .where(m.fills.c.symbol == _symbol_upper(symbol))
        )
        if start_ts is not None:
            stmt = stmt.where(m.fills.c.ts >= start_ts)
        if end_ts is not None:
            stmt = stmt.where(m.fills.c.ts <= end_ts)
        if run_id is not None:
            stmt = stmt.where(m.fills.c.run_id == run_id)
        stmt = stmt.order_by(m.fills.c.ts)
        async with self.engine.connect() as conn:
            result = await conn.execute(stmt)
            rows = result.fetchall()
        return [dict(row._mapping) for row in rows]

    async def register_run(
        self,
        *,
        run_uuid: uuid.UUID,
        started_at: datetime,
        symbol: str,
        mode: str,
        deterministic: bool,
        global_seed: str | None,
        hazard_fit_id: int | None,
        code_rev: str | None,
        config_hash: str | None,
        notes: str | None = None,
    ) -> int:
        stmt = (
            insert(m.runs)
            .values(
                {
                    "run_uuid": run_uuid,
                    "started_at": started_at,
                    "symbol": _symbol_upper(symbol),
                    "mode": mode,
                    "deterministic": deterministic,
                    "global_seed": global_seed,
                    "hazard_fit_id": hazard_fit_id,
                    "code_rev": code_rev,
                    "config_hash": config_hash,
                    "notes": notes,
                }
            )
            .returning(m.runs.c.id)
        )
        result = await self._execute(stmt)
        row = result.first()
        return int(row[0]) if row else 0

    async def complete_run(
        self,
        run_uuid: uuid.UUID,
        *,
        ended_at: datetime,
        status: str | None = None,
        notes: str | None = None,
    ) -> None:
        values: dict[str, Any] = {"ended_at": ended_at}
        if notes:
            values["notes"] = notes
        stmt = m.runs.update().where(m.runs.c.run_uuid == run_uuid).values(**values)
        async with self.engine.begin() as conn:
            await conn.execute(stmt)

    async def get_run(self, run_uuid: uuid.UUID) -> Mapping[str, Any] | None:
        stmt = select(m.runs).where(m.runs.c.run_uuid == run_uuid)
        async with self.engine.connect() as conn:
            result = await conn.execute(stmt)
            row = result.first()
        return dict(row._mapping) if row else None

    # ------------------------------------------------------------------
    # Query helpers
    # ------------------------------------------------------------------
    async def get_last_snapshot_before(
        self, symbol: str, ts: datetime | None
    ) -> Mapping[str, Any] | None:
        """Return the last snapshot stored by ``ts``, or the first one when ``ts`` is None."""

        stmt = select(m.md_l2_snapshot).where(m.md_l2_snapshot.c.symbol == _symbol_upper(symbol))
        ts_snapshot = m.md_l2_snapshot.c.ts_snapshot
        if ts is None:
            stmt = stmt.order_by(ts_snapshot).limit(1)
        else:
            stmt = stmt.where(ts_snapshot <= ts).order_by(ts_snapshot.desc()).limit(1)
        async with self.engine.connect() as conn:
            result = await conn.execute(stmt)
            row = result.first()
            return dict(row._mapping) if row else None

    async def iter_l2_diffs_from_u(
        self,
        symbol: str,
        u_min: int,
        *,
        start_ts: datetime | None = None,
        end_ts: datetime | None = None,
    ) -> AsyncIterator[Mapping[str, Any]]:
        stmt: Select[Any] = select(m.md_l2_diff).where(
            m.md_l2_diff.c.symbol == _symbol_upper(symbol)
        )
        stmt = stmt.where(m.md_l2_diff.c.u_to >= int(u_min))
        if start_ts is not None:
            stmt = stmt.where(m.md_l2_diff.c.ts >= start_ts)
        if end_ts is not None:
            stmt = stmt.where(m.md_l2_diff.c.ts <= end_ts)
        stmt = stmt.order_by(m.md_l2_diff.c.ts, m.md_l2_diff.c.u_from)
        async with self.engine.connect() as conn:
            stream = await conn.stream(stmt)
            async for row in stream:
                yield dict(row._mapping)

    async def iter_bbo(
        self,
        symbol: str,
        *,
        start_ts: datetime | None = None,
        end_ts: datetime | None = None,
    ) -> AsyncIterator[Mapping[str, Any]]:
        stmt: Select[Any] = select(m.md_bbo).where(m.md_bbo.c.symbol == _symbol_upper(symbol))
        if start_ts is not None:
            stmt = stmt.where(m.md_bbo.c.ts >= start_ts)
        if end_ts is not None:
            stmt = stmt.where(m.md_bbo.c.ts <= end_ts)
        stmt = stmt.order_by(m.md_bbo.c.ts)
        async with self.engine.connect() as conn:
            stream = await conn.stream(stmt)
            async for row in stream:
                yield dict(row._mapping)

    async def iter_trades(
        self,
        symbol: str,
        *,
        start_ts: datetime | None = None,
        end_ts: datetime | None = None,
    ) -> AsyncIterator[Mapping[str, Any]]:
        stmt: Select[Any] = select(m.md_trades).where(m.md_trades.c.symbol == _symbol_upper(symbol))
        if start_ts is not None:
            stmt = stmt.where(m.md_trades.c.ts >= start_ts)
        if end_ts is not None:
            stmt = stmt.where(m.md_trades.c.ts <= end_ts)
        stmt = stmt.order_by(m.md_trades.c.ts)
        async with self.engine.connect() as conn:
            stream = await conn.stream(stmt)
            async for row in stream:
                yield dict(row._mapping)

    async def close(self) -> None:
        await self.engine.dispose()

    # ------------------------------------------------------------------
    # Internal execution helpers
    # ------------------------------------------------------------------
    async def _execute(self, statement) -> CursorResult:
        async with self.engine.begin() as conn:
            return await conn.execute(statement)


__all__ = ["MarketDataRepository"]
