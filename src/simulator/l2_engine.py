"""Level-2 paper trading engine with walk-the-book, latency, and hazard queue."""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass, field
from datetime import datetime
from typing import Any, ClassVar, Dict, Iterable, Mapping

import httpx

from core.clock import Action
from core.types import EventType, MarketDataEvent, Order, OrderSide, OrderStatus
from data.binance.rest import BinanceRestClient
from data.storage.repo import MarketDataRepository
from data.storage.repo_hazard import HazardPersistence
from simulator.book import OrderBookOutOfSync
from simulator.paper_engine import PaperEngine
from simulator.queue_model.hazard import HazardCancelEvent, HazardFillEvent, HazardQueueModel
from simulator.queue_model.tape import traded_through

LOGGER = logging.getLogger(__name__)

RESYNC_RETRY_SECONDS = 0.5
RESYNC_RETRY_MAX_SECONDS = 5.0


@dataclass
class L2Engine(PaperEngine):
    """Match against a depth book kept in sync from diffs and snapshots.

    A live engine downloads the snapshots it needs. In a replay the replayer publishes
    the recorded ones, because the exchange only knows the current book.
    """

    source: ClassVar[str] = "paper_l2"

    _depth_ready: asyncio.Event = field(default_factory=asyncio.Event, init=False)
    _resync_lock: asyncio.Lock = field(default_factory=asyncio.Lock, init=False)
    _waiting_for_book: list[Action] = field(default_factory=list, init=False)
    _resync_count: int = field(default=0, init=False)
    _diffs_applied: bool = field(default=False, init=False)
    _queue_model: HazardQueueModel | None = field(default=None, init=False)
    _hazard_loaded: bool = field(default=False, init=False)
    _queue_dt_seconds: float = field(default=0.0, init=False)
    _queue_config: Dict[str, object] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        if self.rules.fill_mode.upper() != "L2":
            raise ValueError("L2 engine expects fill_mode L2")
        super().__post_init__()

        self._queue_dt_seconds = max(self.rules.dt_ms, 1) / 1000.0
        if self.rules.queue_model.lower() == "hazard":
            self._queue_config = dict(self.rules.hazard or {})
            seed = self.settings.app.global_seed
            if seed is not None:
                self._queue_config["rng_seed"] = seed
            self._queue_model = self._build_queue_model(self._queue_dt_seconds, self._queue_config)
        else:
            self._hazard_loaded = True

    # ------------------------------------------------------------------
    # Book synchronisation
    # ------------------------------------------------------------------
    async def _prepare(self) -> None:
        if self._replaying:
            await self._ensure_queue_model()
        else:
            await self._ensure_book_ready()

    async def _when_ready(self, action: Action) -> None:
        if self._replaying:
            if not self._depth_ready.is_set():
                self._waiting_for_book.append(action)
                return
        else:
            await self._ensure_book_ready()
        await action()

    async def _ensure_book_ready(self) -> None:
        await self._ensure_queue_model()
        if self.book.last_update_id is None:
            await self._resync_book()
        await self._depth_ready.wait()

    async def _resync_book(self) -> None:
        if self._replaying:
            self._depth_ready.clear()
            return
        async with self._resync_lock:
            attempt = 0
            while self.book.last_update_id is None:
                self._depth_ready.clear()
                try:
                    snapshot = await self._fetch_snapshot()
                    await self._load_snapshot(
                        snapshot.get("bids", []),
                        snapshot.get("asks", []),
                        int(snapshot["lastUpdateId"]),
                    )
                except (httpx.HTTPError, OrderBookOutOfSync) as exc:
                    if _is_permanent(exc):
                        raise
                    attempt += 1
                    delay = min(RESYNC_RETRY_SECONDS * attempt, RESYNC_RETRY_MAX_SECONDS)
                    LOGGER.warning(
                        "No usable depth snapshot for %s (%s); retrying in %.1fs",
                        self.symbol,
                        exc,
                        delay,
                    )
                    await asyncio.sleep(delay)
            self._depth_ready.set()

    async def _fetch_snapshot(self) -> Mapping[str, Any]:
        rest_cfg = self.settings.venue_config.get("rest", {})
        limit = int(rest_cfg.get("depth_snapshot", {}).get("limit", 5000))
        client = BinanceRestClient(settings=self.settings, symbol=self.symbol)
        try:
            return await client.get_depth_snapshot(limit=limit)
        finally:
            await client.close()

    async def _load_snapshot(
        self, bids: Iterable[Any], asks: Iterable[Any], last_update_id: int
    ) -> None:
        self.book.apply_snapshot(
            bids=[(float(price), float(qty)) for price, qty in bids],
            asks=[(float(price), float(qty)) for price, qty in asks],
            last_update_id=last_update_id,
        )
        if self._queue_model is not None:
            self._queue_model.resync(book=self.book)
        self._depth_ready.set()
        waiting, self._waiting_for_book = self._waiting_for_book, []
        for action in waiting:
            await action()

    async def _on_snapshot(self, payload: Mapping[str, Any]) -> None:
        current = self.book.last_update_id
        last_update_id = int(payload["last_update_id"])
        if current is not None:
            if last_update_id <= current:
                return
            if self._diffs_applied:
                self._resync_count += 1
        try:
            await self._load_snapshot(payload["bids"], payload["asks"], last_update_id)
        except OrderBookOutOfSync:
            LOGGER.warning("Snapshot %s is too old for %s", last_update_id, self.symbol)

    async def _apply_depth_update(self, payload: Mapping[str, Any]) -> bool:
        """Apply a diff and return whether the book is in sync afterwards."""

        update = {
            "first_update_id": int(payload["first_update_id"]),
            "final_update_id": int(payload["final_update_id"]),
            "bids": [tuple(level) for level in payload.get("bids", [])],
            "asks": [tuple(level) for level in payload.get("asks", [])],
        }
        try:
            self.book.buffer_depth_update(update)
        except OrderBookOutOfSync as exc:
            LOGGER.warning("Order book for %s lost sync: %s", self.symbol, exc)
            self._resync_count += 1
            self.book.mark_out_of_sync(update)
            await self._resync_book()
        in_sync = self.book.last_update_id is not None
        self._diffs_applied = self._diffs_applied or in_sync
        return in_sync

    # ------------------------------------------------------------------
    # Matching
    # ------------------------------------------------------------------
    async def _on_market_data(self, event: MarketDataEvent) -> None:
        if event.symbol != self.symbol:
            return
        self._record_event(event)
        if event.type is EventType.DEPTH_SNAPSHOT:
            await self._on_snapshot(event.payload)
            return
        if event.type is EventType.DEPTH_UPDATE:
            if not await self._apply_depth_update(event.payload):
                return
            await self._match_resting_orders(event_ts=event.ts_event)
        elif self.book.last_update_id is None:
            return
        elif event.type is EventType.BOOK_TICKER:
            await self._match_best_quotes(event.payload)
            await self._advance_queue(event.ts_event)
        elif event.type is EventType.TRADE:
            await self._match_trade(event)
        await self._expire_orders(event.ts_event)
        await self._evaluate_stop_orders(event.ts_event)

    async def _match_best_quotes(self, payload: Mapping[str, Any]) -> None:
        """Fill orders that the best opposite quote has passed, before the next diff shows it.

        Only live: recorded best quotes carry the local clock, so a replay delivers them
        after the diffs, when they no longer describe the market.
        """

        if self._replaying:
            return
        bid = float(payload.get("bid_price") or 0.0)
        ask = float(payload.get("ask_price") or 0.0)
        for order in list(self._resting_orders.values()):
            if order.order_id not in self._resting_orders:
                continue
            opposite = ask if order.side is OrderSide.BUY else bid
            if opposite > 0 and traded_through(order, opposite):
                await self._register_fills(
                    order, [(order.price, order.remaining)], liquidity="maker"
                )

    async def _match_resting_orders(self, *, event_ts: datetime) -> None:
        await self._match_crossed_orders()
        self._observe_queues()
        await self._advance_queue(event_ts)

    async def _advance_queue(self, ts: datetime) -> None:
        if self._queue_model is None:
            return
        for action in self._queue_model.advance(ts=ts, book=self.book):
            order = self._resting_orders.get(action.order_id)
            if order is None:
                continue
            if isinstance(action, HazardFillEvent):
                await self._register_fills(
                    order, [(action.price, action.quantity)], liquidity="maker", from_queue=True
                )
            elif isinstance(action, HazardCancelEvent):
                self._resting_orders.pop(order.order_id, None)
                await self._cancel_order(order)

    # ------------------------------------------------------------------
    # Queue model
    # ------------------------------------------------------------------
    def _displayed_at(self, order: Order) -> float | None:
        levels = self.book.bids if order.side is OrderSide.BUY else self.book.asks
        return levels.get(order.price, 0.0)

    def _expires_orders(self) -> bool:
        return self._queue_model is None  # The hazard model applies it at its own steps.

    def _on_rested(self, order: Order, *, ts: datetime) -> None:
        if self._queue_model is not None:
            self._queue_model.add_order(order, book=self.book, ts=ts)

    def _on_reduced(self, order: Order, quantity: float, *, ts: datetime) -> None:
        if self._queue_model is not None:
            self._queue_model.handle_external_fill(order.order_id, quantity, ts=ts)

    def _on_closed(self, order: Order, *, ts: datetime) -> None:
        if self._queue_model is not None:
            outcome = "filled" if order.status is OrderStatus.FILLED else "cancelled"
            self._queue_model.remove(order.order_id, ts=ts, outcome=outcome)

    def _build_queue_model(
        self, dt_seconds: float, config: Mapping[str, object]
    ) -> HazardQueueModel:
        return HazardQueueModel(
            symbol=self.symbol,
            tick_size=self.risk.tick_size,
            lot_size=self.risk.lot_size,
            dt_seconds=dt_seconds,
            config=config,
        )

    async def _ensure_queue_model(self) -> None:
        if self._hazard_loaded:
            return
        hazard_cfg: Dict[str, object] = dict(self._queue_config)
        dt_seconds = self._queue_dt_seconds
        repo: MarketDataRepository | None = None
        try:
            repo = MarketDataRepository(settings=self.settings)
            persistence = HazardPersistence(repo.engine)
            fit = await persistence.latest_fit(self.symbol)
            if fit is not None and not fit.validated:
                LOGGER.warning(
                    "The stored hazard fit for %s is not validated; using configured coefficients",
                    self.symbol,
                )
            elif fit is not None:
                hazard_cfg["fit"] = fit.to_dict()
                hazard_cfg["rho_min"] = float(fit.rho_min)
                hazard_cfg["rho_max"] = float(fit.rho_max)
                dt_seconds = max(fit.dt_ms / 1000.0, 0.001)
        except Exception:
            pass
        finally:
            if repo is not None:
                await repo.close()

        self._queue_model = self._build_queue_model(dt_seconds, hazard_cfg)
        self._queue_dt_seconds = dt_seconds
        self._hazard_loaded = True

    def metrics_snapshot(self) -> dict[str, Any]:
        hazard_stats: dict[str, Any] = {}
        if self._queue_model is not None:
            hazard_stats = self._queue_model.metrics_snapshot()
            hazard_stats.setdefault("mode", getattr(self.rules, "queue_model", "hazard"))
            hazard_stats.setdefault("rho_min", getattr(self._queue_model, "rho_min", None))
            hazard_stats.setdefault("rho_max", getattr(self._queue_model, "rho_max", None))
            hazard_stats.setdefault("rho_mean", None)
        return {
            "resync_count": self._resync_count,
            "events_processed": self._events_processed,
            "engine_dt_ms_mean": self._queue_dt_seconds * 1000.0,
            "hazard": hazard_stats,
        }


def _is_permanent(exc: Exception) -> bool:
    """Tell a request the exchange will always refuse from one worth repeating."""

    if not isinstance(exc, httpx.HTTPStatusError):
        return False
    status = exc.response.status_code
    return status < 500 and status not in {408, 418, 429}


__all__ = ["L2Engine"]
