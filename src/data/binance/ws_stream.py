"""Binance WebSocket streaming client producing market data events and persisting batches."""

from __future__ import annotations

import asyncio
import contextlib
import json
import logging
import ssl
from datetime import datetime, timezone
from typing import Any, Iterable, Sequence

import httpx
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosedError, ConnectionClosedOK

from core.config import Settings
from core.eventbus import EventBus
from core.types import EventType, MarketDataEvent, MarketMessage
from data.binance.schemas import (
    AggTradePayload,
    BookTickerPayload,
    DepthUpdatePayload,
    TradePayload,
    to_market_data,
)
from data.storage.repo import MarketDataRepository

LOGGER = logging.getLogger(__name__)

RECONNECT_DELAY_SECONDS = 1.0


def _isoformat(dt: datetime) -> str:
    if dt.tzinfo is None:
        dt = dt.replace(tzinfo=timezone.utc)
    return dt.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")


class BinanceWebSocketStream:
    """Consume Binance public feeds and forward them to the event bus and repository."""

    def __init__(
        self,
        *,
        settings: Settings,
        symbols: Sequence[str],
        bus: EventBus[MarketMessage],
        repo: MarketDataRepository | None = None,
        batch_size: int = 500,
        flush_interval: float = 1.0,
    ) -> None:
        if not symbols:
            raise ValueError("At least one symbol must be provided")

        self.settings = settings
        self.symbols = [symbol.upper() for symbol in symbols]
        self.bus = bus
        self.repo = repo
        self._batch_size = max(1, batch_size)
        self._flush_interval = max(0.1, flush_interval)
        self._stop = asyncio.Event()
        self._flush_task: asyncio.Task[None] | None = None
        self._conn: ClientConnection | None = None
        self._depth_buffer: list[dict[str, Any]] = []
        self._bbo_buffer: list[dict[str, Any]] = []
        self._trade_buffer: list[dict[str, Any]] = []

        venue_cfg = settings.venue_config or {}
        ws_cfg = venue_cfg.get("ws", {})
        self._ws_base_url: str = ws_cfg.get(
            "base_url", "wss://stream.binance.com:9443/stream"
        ).rstrip("/")
        self._ws_stream_templates: list[str] = [
            str(item) for item in ws_cfg.get("streams", ["bookTicker"])
        ]
        self._ws_multiplex: bool = bool(ws_cfg.get("multiplex", True))
        self._ping_interval = float(ws_cfg.get("ping_interval_sec", 15))
        ws_verify_ssl = bool(ws_cfg.get("verify_ssl", True))
        ws_cafile = ws_cfg.get("cafile")
        self._ssl_context = ssl.create_default_context()
        if ws_cafile:
            try:
                self._ssl_context.load_verify_locations(cafile=ws_cafile)
            except Exception:  # pragma: no cover - configuration error
                LOGGER.warning("Failed to load websocket CA file %s", ws_cafile, exc_info=True)
        if not ws_verify_ssl:
            self._ssl_context.check_hostname = False
            self._ssl_context.verify_mode = ssl.CERT_NONE
        symbol_map = venue_cfg.get("symbol_map", {})
        self._ws_symbols = [symbol_map.get(symbol, symbol.lower()) for symbol in self.symbols]
        self._streams = self._build_streams()

        rest_cfg = venue_cfg.get("rest", {"enabled": True})
        self._use_rest = bool(rest_cfg.get("enabled", True))
        depth_cfg = rest_cfg.get("depth_snapshot", {}) if isinstance(rest_cfg, dict) else {}
        self._rest_depth_enabled = bool(depth_cfg.get("enabled", False))
        self._rest_depth_limit = int(depth_cfg.get("limit", 0) or 0)
        self._rest_client: httpx.AsyncClient | None = None
        self._filters_loaded = False
        if self._use_rest:
            base_url = rest_cfg.get(
                "base_url", venue_cfg.get("api_base", "https://api.binance.com")
            )
            rest_verify_ssl = rest_cfg.get("verify_ssl", True)
            rest_cafile = rest_cfg.get("cafile")
            if not rest_verify_ssl:
                rest_verify_param: bool | str = False
            elif rest_cafile:
                rest_verify_param = rest_cafile
            else:
                rest_verify_param = True
            self._rest_client = httpx.AsyncClient(
                base_url=base_url,
                timeout=httpx.Timeout(10.0, connect=5.0, read=10.0),
                verify=rest_verify_param,
            )

    async def load_symbol_filters(self) -> None:
        """Load the exchange's tick, lot and notional limits for the traded symbol.

        Call this before creating an engine or a strategy: both read the limits once.
        """

        if self._filters_loaded or not self._use_rest or self._rest_client is None:
            return
        self._filters_loaded = True
        if self.settings.symbol.upper() not in self.symbols:
            return
        try:
            filters = await self._fetch_exchange_info(self.settings.symbol)
        except (httpx.HTTPError, ValueError) as exc:
            LOGGER.warning("Failed to load exchange filters, using configured values: %s", exc)
            return
        self.settings.symbol_meta.update(filters)

    async def _record_depth_snapshots(self) -> None:
        """Store a snapshot for each symbol so that the recorded diffs can be replayed.

        The socket must already be open. Otherwise the diffs between the snapshot and the
        first message are lost and the recorded book starts with a gap.
        """

        if self.repo is None or not self._rest_depth_enabled or self._rest_client is None:
            return

        for symbol in self.symbols:
            try:
                snapshot = await self._fetch_depth_snapshot(
                    symbol, limit=self._rest_depth_limit or 5000
                )
            except httpx.HTTPError as exc:  # pragma: no cover - operational log
                LOGGER.warning("Failed to fetch depth snapshot for %s: %s", symbol, exc)
                continue
            ts_snapshot = datetime.now(timezone.utc)
            record = {
                "ts": ts_snapshot,
                "symbol": symbol,
                "last_update_id": snapshot.get("lastUpdateId"),
                "bids": snapshot.get("bids", []),
                "asks": snapshot.get("asks", []),
                "source": "rest",
            }
            await self.repo.insert_snapshot(record)

            message = {
                "kind": "L2_SNAPSHOT",
                "symbol": symbol,
                "ts": _isoformat(ts_snapshot),
                "last_update_id": snapshot.get("lastUpdateId"),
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
                    "last_update_id": snapshot.get("lastUpdateId"),
                    "bids": [[float(px), float(qty)] for px, qty in snapshot.get("bids", [])],
                    "asks": [[float(px), float(qty)] for px, qty in snapshot.get("asks", [])],
                },
            )
            await self.bus.publish("market_data", event)

    async def run(self) -> None:
        await self.load_symbol_filters()
        retries = 0
        if self.repo is not None:
            self._flush_task = asyncio.create_task(self._flush_periodically())
        try:
            while not self._stop.is_set():
                try:
                    await self._connect()
                    await self._record_depth_snapshots()
                    await self._consume()
                    retries = 0
                    if not self._stop.is_set():
                        await asyncio.sleep(RECONNECT_DELAY_SECONDS)
                except (ConnectionClosedError, ConnectionClosedOK, OSError) as exc:
                    if self._stop.is_set():
                        break
                    retries += 1
                    wait_time = min(5 * retries, 60.0)
                    LOGGER.warning("Binance WS disconnect (%s). Retrying in %.1fs", exc, wait_time)
                    await asyncio.sleep(wait_time)
                except asyncio.CancelledError:  # pragma: no cover - cooperative shutdown
                    break
                finally:
                    await self._close_connection()
        finally:
            await self._flush_batches(force=True)
            if self._flush_task:
                self._flush_task.cancel()
                with contextlib.suppress(asyncio.CancelledError):
                    await self._flush_task
            if self._rest_client is not None:
                await self._rest_client.aclose()

    async def stop(self) -> None:
        self._stop.set()
        await self._close_connection()

    async def _flush_periodically(self) -> None:
        try:
            while not self._stop.is_set():
                await asyncio.sleep(self._flush_interval)
                await self._flush_batches()
        except asyncio.CancelledError:  # pragma: no cover - cooperative shutdown
            return

    async def _flush_batches(self, *, force: bool = False) -> None:
        if self.repo is None:
            self._depth_buffer.clear()
            self._bbo_buffer.clear()
            self._trade_buffer.clear()
            return

        if not (self._depth_buffer or self._bbo_buffer or self._trade_buffer):
            return

        depth_batch, self._depth_buffer = self._depth_buffer, []
        bbo_batch, self._bbo_buffer = self._bbo_buffer, []
        trade_batch, self._trade_buffer = self._trade_buffer, []

        tasks = []
        if depth_batch:
            tasks.append(self.repo.insert_l2_diff_batch(depth_batch))
        if bbo_batch:
            tasks.append(self.repo.insert_bbo_batch(bbo_batch))
        if trade_batch:
            tasks.append(self.repo.insert_trades_batch(trade_batch))
        if tasks:
            try:
                await asyncio.gather(*tasks)
            except Exception:  # pragma: no cover - operational log
                LOGGER.exception("Failed to flush market data batches")

    async def _connect(self) -> None:
        if not self._streams:
            raise RuntimeError("No websocket streams configured")

        url = self._build_ws_url(self._streams)
        LOGGER.info("Connecting to Binance WS %s", url)
        self._conn = await connect(
            url,
            ping_interval=self._ping_interval,
            ping_timeout=self._ping_interval * 2,
            close_timeout=5,
            ssl=self._ssl_context,
        )

    async def _consume(self) -> None:
        if self._conn is None:
            raise RuntimeError("Websocket not connected")
        async for message in self._conn:
            if self._stop.is_set():
                break
            await self._handle_message(message)

    async def _handle_message(self, message: str | bytes) -> None:
        try:
            data = json.loads(message)
        except json.JSONDecodeError as exc:  # pragma: no cover - defensive guard
            LOGGER.debug("Invalid JSON from Binance WS: %s", exc)
            return

        payload = data.get("data", data)
        event_type = payload.get("e")
        stream_name = data.get("stream")

        # Multiplex bookTicker payloads do not include the "e" field, so detect via stream/payload keys.
        if event_type is None and (
            (stream_name and stream_name.endswith("@bookTicker"))
            or {"b", "B", "a", "A", "s", "u"}.issubset(payload.keys())
        ):
            event_type = "bookTicker"

        if event_type == "depthUpdate":
            await self._handle_depth_update(payload)
        elif event_type in ("aggTrade", "trade"):
            await self._handle_trade(payload)
        elif event_type == "bookTicker":
            await self._handle_book_ticker(payload)

        event = to_market_data(payload, venue=self.settings.venue_key)
        if event is not None:
            await self.bus.publish("market_data", event)

    async def _handle_depth_update(self, payload: dict[str, Any]) -> None:
        model = DepthUpdatePayload.model_validate(payload)
        ts_event = datetime.fromtimestamp(model.event_time / 1000, tz=timezone.utc)
        diff_record = {
            "ts": ts_event,
            "symbol": model.symbol.upper(),
            "u_from": model.first_update_id,
            "u_to": model.final_update_id,
            "bids": model.bids,
            "asks": model.asks,
            "source": "ws",
        }
        self._depth_buffer.append(diff_record)
        if len(self._depth_buffer) >= self._batch_size:
            await self._flush_batches()

        message = {
            "kind": "L2_DIFF",
            "symbol": model.symbol.upper(),
            "ts": _isoformat(ts_event),
            "u_from": model.first_update_id,
            "u_to": model.final_update_id,
            "bids": model.bids,
            "asks": model.asks,
        }
        await self.bus.publish(f"md.depth.diff.{model.symbol.upper()}", message)

    async def _handle_trade(self, payload: dict[str, Any]) -> None:
        model: TradePayload | AggTradePayload
        if payload.get("e") == "aggTrade":
            model = AggTradePayload.model_validate(payload)
            ts_event = datetime.fromtimestamp(model.trade_time / 1000, tz=timezone.utc)
            trade_id = model.agg_id
            price = model.price
            qty = model.quantity
        else:
            model = TradePayload.model_validate(payload)
            ts_event = datetime.fromtimestamp(model.trade_time / 1000, tz=timezone.utc)
            trade_id = model.trade_id
            price = model.price
            qty = model.quantity
        # Binance sets "m" when the buyer is the maker, so the seller was the aggressor.
        aggressor = "S" if model.is_market_maker else "B"
        record = {
            "ts": ts_event,
            "symbol": model.symbol.upper(),
            "px": price,
            "sz": qty,
            "aggressor": aggressor,
            "trade_id": trade_id,
            "source": "ws",
        }
        self._trade_buffer.append(record)
        if len(self._trade_buffer) >= self._batch_size:
            await self._flush_batches()

        message = {
            "kind": "TRADE",
            "symbol": model.symbol.upper(),
            "ts": _isoformat(ts_event),
            "px": str(price),
            "sz": str(qty),
            "aggressor": aggressor,
            "trade_id": trade_id,
        }
        await self.bus.publish(f"md.trade.{model.symbol.upper()}", message)

    async def _handle_book_ticker(self, payload: dict[str, Any]) -> None:
        model = BookTickerPayload.model_validate(payload)
        event_ms = model.transaction_time or model.event_time
        if event_ms is not None:
            ts_event = datetime.fromtimestamp(event_ms / 1000, tz=timezone.utc)
        else:
            ts_event = datetime.now(timezone.utc)
        bid = model.bid_price
        ask = model.ask_price
        if bid >= ask:
            return
        record = {
            "ts": ts_event,
            "symbol": model.symbol.upper(),
            "bid": bid,
            "bid_sz": model.bid_qty,
            "ask": ask,
            "ask_sz": model.ask_qty,
            "source": "ws",
        }
        self._bbo_buffer.append(record)
        if len(self._bbo_buffer) >= self._batch_size:
            await self._flush_batches()

        message = {
            "kind": "BBO",
            "symbol": model.symbol.upper(),
            "ts": _isoformat(ts_event),
            "bid": str(bid),
            "bid_sz": str(model.bid_qty),
            "ask": str(ask),
            "ask_sz": str(model.ask_qty),
        }
        await self.bus.publish(f"md.bbo.{model.symbol.upper()}", message)

    async def _fetch_exchange_info(self, symbol: str) -> dict[str, Any]:
        assert self._rest_client is not None
        params = {"symbol": symbol.upper()}
        response = await self._rest_client.get("/api/v3/exchangeInfo", params=params)
        response.raise_for_status()
        body = response.json()
        symbols = body.get("symbols", [])
        if not symbols:
            return {}
        info = symbols[0]
        return {
            "lot_size": _extract_filter(
                info, "LOT_SIZE", "stepSize", default=self.settings.symbol_meta.get("lot_size", 0.0)
            ),
            "tick_size": _extract_filter(
                info,
                "PRICE_FILTER",
                "tickSize",
                default=self.settings.symbol_meta.get("tick_size", 0.0),
            ),
            # Spot symbols moved from MIN_NOTIONAL to NOTIONAL. Accept either.
            "min_notional": _extract_filter(
                info,
                "NOTIONAL",
                "minNotional",
                default=_extract_filter(
                    info,
                    "MIN_NOTIONAL",
                    "minNotional",
                    default=self.settings.symbol_meta.get("min_notional", 0.0),
                ),
            ),
        }

    async def _fetch_depth_snapshot(self, symbol: str, *, limit: int) -> dict[str, Any]:
        assert self._rest_client is not None
        params: dict[str, str | int] = {"symbol": symbol.upper(), "limit": limit}
        response = await self._rest_client.get("/api/v3/depth", params=params)
        response.raise_for_status()
        return response.json()

    def _build_streams(self) -> list[str]:
        streams: list[str] = []
        for ws_symbol in self._ws_symbols:
            for template in self._ws_stream_templates:
                if "{symbol" in template:
                    streams.append(template.format(symbol=ws_symbol))
                else:
                    streams.append(f"{ws_symbol}@{template}")
        return streams

    def _build_ws_url(self, streams: Iterable[str]) -> str:
        stream_list = list(streams)
        if self._ws_multiplex:
            joined = "/".join(stream_list)
            return f"{self._ws_base_url}?streams={joined}"
        if len(stream_list) != 1:
            raise ValueError("Non-multiplex mode currently supports a single stream")
        return f"{self._ws_base_url}/{stream_list[0]}"

    async def _close_connection(self) -> None:
        if self._conn is not None:
            try:
                await self._conn.close()
            finally:
                self._conn = None


def _extract_filter(info: dict[str, Any], filter_type: str, key: str, *, default: float) -> float:
    for entry in info.get("filters", []):
        if entry.get("filterType") == filter_type:
            return float(entry.get(key, default))
    return float(default)


__all__ = ["BinanceWebSocketStream"]
