"""Order routing helpers: place/cancel with TTL, dedupe, anti-flap."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime
from typing import Dict, Iterable, Optional

from core.clock import Clock, LiveClock
from core.eventbus import EventBus
from core.types import CancelRequest, Order, OrderSide, OrderStatus, OrderType
from oms.orders import OrderManager

from .config_v15 import ReplaceConfig
from .features import FeatureSnapshot
from .quoting import QuoteCandidate

LOGGER = logging.getLogger(__name__)


def _extract_ev(metadata: dict[str, float | str] | None) -> float | None:
    if not metadata:
        return None
    value = metadata.get("ev_bps_est")
    try:
        return float(value) if value is not None else None
    except (TypeError, ValueError):
        return None


def _mean_or_none(values: list[float]) -> float | None:
    if not values:
        return None
    return sum(values) / len(values)


@dataclass
class ActiveQuote:
    order: Order
    price: float
    quantity: float
    ts_created: datetime
    delta_ticks: int
    score: float = 0.0
    score_breakdown: dict[str, float] | None = None
    ev_bps: float | None = None


class QuoteRouter:
    """Maintain a pair of quotes, handle replacements and TTL/cancels."""

    def __init__(
        self,
        *,
        bus: EventBus,
        order_manager: OrderManager,
        ttl_ms: float,
        maker_tif: str,
        tick_size: float,
        exposures,
        inventory_manager,
        run_id: str | None = None,
        replace_config: ReplaceConfig | None = None,
        ev_replace_threshold_bps: float = 0.1,
        replace_cooldown_ms: float = 0.0,
        clock: Clock | None = None,
    ) -> None:
        self.clock = clock or LiveClock()
        self.bus = bus
        self.order_manager = order_manager
        self.ttl_ms = ttl_ms
        self.maker_tif = maker_tif
        self.tick_size = tick_size
        self._active: Dict[OrderSide, ActiveQuote] = {}
        # Orders asked to leave, with the time of the request, until the venue answers.
        self._cancelling: Dict[str, tuple[ActiveQuote, datetime]] = {}
        self._cancel_latency_ms: list[float] = []
        self._exposures = exposures
        self._inventory = inventory_manager
        self._run_id = run_id
        self._replacement_ids: set[str] = set()
        self._replace_attempts = 0
        self._replace_filled = 0
        self._replace_config = replace_config
        self._replaces_saved = 0
        self._ev_replace_threshold_bps = max(ev_replace_threshold_bps, 0.0)
        self._replace_cooldown = max(replace_cooldown_ms, 0.0) / 1000.0
        self._last_replace_ts: Dict[OrderSide, datetime] = {}
        self._last_reject_ts: Dict[OrderSide, datetime] = {}
        self._ev_submissions: list[float] = []
        self._ev_fills: list[float] = []

    async def on_order_update(self, order: Order) -> None:
        requested = self._cancelling.get(order.order_id)
        state = self._active.get(order.side)
        if requested is not None:
            state = requested[0]
        elif state is None or state.order.order_id != order.order_id:
            return
        state.order = order
        if order.status not in {OrderStatus.CANCELLED, OrderStatus.FILLED, OrderStatus.REJECTED}:
            return
        ts = self.clock.now()
        # Finish with the order before waiting for the database: when a fill crosses a cancel,
        # the end of the order can be reported again in the meantime.
        if requested is not None:
            self._cancelling.pop(order.order_id)
            if order.status is OrderStatus.CANCELLED:
                self._cancel_latency_ms.append((ts - requested[1]).total_seconds() * 1000.0)
        else:
            self._active.pop(order.side, None)
            if order.status is OrderStatus.CANCELLED:
                self._inventory.record_cancel(ts)
        if order.status is OrderStatus.FILLED:
            if order.order_id in self._replacement_ids:
                self._replace_filled += 1
            if state.ev_bps is not None:
                self._ev_fills.append(state.ev_bps)
        self._replacement_ids.discard(order.order_id)
        if order.status is OrderStatus.REJECTED:
            self._last_reject_ts[order.side] = ts
            self._exposures.discard(order.order_id)
        else:
            await self._exposures.stop(order_id=order.order_id, ts_end=ts)

    async def process(
        self,
        *,
        quotes: Iterable[QuoteCandidate],
        now: datetime,
        mid: float | None,
        snapshot: FeatureSnapshot,
    ) -> None:
        desired: Dict[OrderSide, QuoteCandidate] = {q.side: q for q in quotes}
        if mid is not None:
            for active in list(self._active.values()):
                self._exposures.observe(order_id=active.order.order_id, mid=mid)
        for side in (OrderSide.BUY, OrderSide.SELL):
            candidate = desired.get(side)
            state = self._active.get(side)
            if candidate is None:
                if state is not None:
                    await self._cancel(state, reason="inventory_gate")
                continue
            if state is None:
                if not self._waiting_after_reject(side):
                    await self._submit(candidate, now, mid, snapshot, is_replacement=False)
                continue
            score, breakdown = self._compute_score(
                state=state, candidate=candidate, snapshot=snapshot, now=now
            )
            state.score = score
            state.score_breakdown = breakdown
            if self._should_replace(
                score=score, breakdown=breakdown, state=state, now=now, candidate=candidate
            ):
                self._log_replace(
                    state=state,
                    candidate=candidate,
                    snapshot=snapshot,
                    score=score,
                    reason="score_replace",
                )
                self._last_replace_ts[state.order.side] = now
                await self._cancel(state, reason="score_replace")
                await self._submit(
                    candidate,
                    now,
                    mid,
                    snapshot,
                    is_replacement=True,
                    score=score,
                    breakdown=breakdown,
                )
            elif self._candidate_differs(state=state, candidate=candidate):
                self._replaces_saved += 1

    def _waiting_after_reject(self, side: OrderSide) -> bool:
        """Give the market data time to catch up before a refused side quotes again."""

        rejected = self._last_reject_ts.get(side)
        if rejected is None:
            return False
        return (self.clock.now() - rejected).total_seconds() < self._replace_cooldown

    async def _submit(
        self,
        candidate: QuoteCandidate,
        now: datetime,
        mid: float | None,
        snapshot: FeatureSnapshot,
        *,
        is_replacement: bool,
        score: float = 0.0,
        breakdown: dict[str, float] | None = None,
    ) -> None:
        price = self._apply_anti_cross(candidate, snapshot)
        if price != candidate.price:
            LOGGER.debug(
                "Anti-cross adjust %s price %.8f -> %.8f",
                candidate.side.name,
                candidate.price,
                price,
            )
            candidate = QuoteCandidate(
                side=candidate.side,
                price=price,
                quantity=candidate.quantity,
                delta_ticks=self._delta_ticks(candidate.side, price, mid),
                reservation=candidate.reservation,
                half_spread=candidate.half_spread,
                metadata=candidate.metadata,
            )
        client_id = f"AS-{candidate.side.name}-{int(now.timestamp() * 1000)}"
        order = self.order_manager.create(
            side=candidate.side,
            quantity=candidate.quantity,
            price=candidate.price,
            # A quote that would cross on arrival is refused instead of paying taker fees.
            order_type=OrderType.POST_ONLY,
            tif=self.maker_tif,
            client_id=client_id,
            run_id=self._run_id,
        )
        order.ttl_ms = self.ttl_ms
        state = ActiveQuote(
            order=order,
            price=candidate.price,
            quantity=candidate.quantity,
            ts_created=now,
            delta_ticks=candidate.delta_ticks,
            score=score,
            score_breakdown=breakdown,
            ev_bps=_extract_ev(candidate.metadata),
        )
        self._active[candidate.side] = state
        self._exposures.start(order=order, delta_ticks=candidate.delta_ticks, mid=mid)
        self._last_replace_ts[candidate.side] = now
        if is_replacement:
            self._replace_attempts += 1
            self._replacement_ids.add(order.order_id)
        if state.ev_bps is not None:
            self._ev_submissions.append(state.ev_bps)
        await self.bus.publish("orders_in", order)

    def _apply_anti_cross(self, candidate: QuoteCandidate, snapshot: FeatureSnapshot) -> float:
        tick = self.tick_size
        if tick <= 0:
            return candidate.price
        price = candidate.price
        best_bid = snapshot.bid
        best_ask = snapshot.ask
        if candidate.side is OrderSide.BUY and best_ask is not None:
            guard = best_ask - tick
            if price >= guard:
                price = max(guard, 0.0)
        elif candidate.side is OrderSide.SELL and best_bid is not None:
            guard = best_bid + tick
            if price <= guard:
                price = guard
        if price < 0.0:
            price = 0.0
        return price

    def _delta_ticks(self, side: OrderSide, price: float, mid: float | None) -> int:
        if mid is None or self.tick_size <= 0:
            return 0
        offset = (
            (mid - price) / self.tick_size
            if side is OrderSide.BUY
            else (price - mid) / self.tick_size
        )
        if offset <= 0:
            return 0
        return max(int(offset), 0)

    async def _cancel(self, state: ActiveQuote, *, reason: str) -> None:
        """Ask for a cancel. The order can still trade until the venue confirms it."""

        ts = self.clock.now()
        self._active.pop(state.order.side, None)
        self._cancelling[state.order.order_id] = (state, ts)
        self._inventory.record_cancel(ts)
        await self.bus.publish(
            "order_cancel", CancelRequest(order_id=state.order.order_id, reason=reason, ts=ts)
        )

    def active_quote(self, side: OrderSide) -> Optional[ActiveQuote]:
        return self._active.get(side)

    def metrics_snapshot(self) -> dict[str, float | int | list[float] | None]:
        ev_place = _mean_or_none(self._ev_submissions)
        ev_fill = _mean_or_none(self._ev_fills)
        return {
            "orders_replaced": self._replace_attempts,
            "orders_replaced_filled": self._replace_filled,
            "replaces_saved": self._replaces_saved,
            "ev_bps_place_mean": ev_place,
            "ev_bps_fill_mean": ev_fill,
            "cancel_latency_ms": list(self._cancel_latency_ms),
        }

    # ------------------------------------------------------------------
    # Obsolescence scoring
    # ------------------------------------------------------------------
    def _compute_score(
        self,
        *,
        state: ActiveQuote,
        candidate: QuoteCandidate,
        snapshot: FeatureSnapshot,
        now: datetime,
    ) -> tuple[float, dict[str, float]]:
        cfg = self._replace_config
        if cfg is None:
            return 1.0, {}

        drift = 0.0
        if snapshot.mid is not None and snapshot.prev_mid is not None and self.tick_size > 0:
            drift = min(abs(snapshot.mid - snapshot.prev_mid) / self.tick_size, 1.0)

        side_sign = 1.0 if state.order.side is OrderSide.BUY else -1.0
        # Sellers press on our bid, buyers on our ask.
        ofi = max(0.0, min(-snapshot.ofi_0p5 * side_sign, 1.0))

        vol = 0.0
        if snapshot.sigma_p50 > 1e-9:
            vol = min(snapshot.sigma / snapshot.sigma_p50, 1.0)

        # Compare both prices with the mid of now: the market may have come to the quote.
        approach = 0.0
        spread_gap = 0.0
        if snapshot.mid is not None and self.tick_size > 0:
            target = max((snapshot.mid - candidate.price) * side_sign, self.tick_size)
            distance = (snapshot.mid - state.price) * side_sign
            approach = max(0.0, min((target - distance) / target, 1.0))
            spread_gap = min(abs(target - distance) / target, 1.0)

        size_gap = 0.0
        if candidate.quantity > 0:
            size_gap = min(
                abs(state.quantity - candidate.quantity) / max(candidate.quantity, 1e-12), 1.0
            )
        spread_gap = max(spread_gap, size_gap)

        elapsed_ms = max((now - state.ts_created).total_seconds() * 1000.0, 0.0)
        ttl_term = min(elapsed_ms / max(self.ttl_ms, 1.0), 1.0)

        weights = cfg.weights
        score = (
            weights.drift * drift
            + weights.ofi * ofi
            + weights.vol * vol
            + weights.spread_gap * spread_gap
            + weights.ttl * ttl_term
        )
        score = max(score, ttl_term, approach)
        breakdown = {
            "approach": approach,
            "drift": drift,
            "ofi": ofi,
            "vol": vol,
            "spread": spread_gap,
            "ttl": ttl_term,
            "size": size_gap,
        }
        return max(0.0, min(score, 1.0)), breakdown

    def _should_replace(
        self,
        *,
        score: float,
        breakdown: dict[str, float],
        state: ActiveQuote,
        now: datetime,
        candidate: QuoteCandidate,
    ) -> bool:
        cfg = self._replace_config
        if cfg is None:
            return True
        if score < cfg.theta:
            return False
        if breakdown["approach"] >= cfg.theta:
            return True  # Too close to the market to wait for anything else.
        hold_elapsed = (now - state.ts_created).total_seconds() * 1000.0
        if hold_elapsed < cfg.min_hold_ms:
            return False
        if breakdown["ttl"] >= 1.0:
            return True
        if self._ev_replace_threshold_bps <= 0:
            return True
        current_ev = state.ev_bps
        candidate_ev = _extract_ev(candidate.metadata)
        if current_ev is None or candidate_ev is None:
            return True
        improvement = candidate_ev - current_ev
        if improvement < self._ev_replace_threshold_bps:
            return False
        if self._replace_cooldown <= 0:
            return True
        last = self._last_replace_ts.get(state.order.side)
        if last is None:
            return True
        elapsed = (now - last).total_seconds()
        return elapsed >= self._replace_cooldown

    def _candidate_differs(self, *, state: ActiveQuote, candidate: QuoteCandidate) -> bool:
        if abs(candidate.price - state.price) > self.tick_size * 0.5:
            return True
        if abs(candidate.quantity - state.quantity) > 1e-9:
            return True
        if candidate.delta_ticks != state.delta_ticks:
            return True
        return False

    def _log_replace(
        self,
        *,
        state: ActiveQuote,
        candidate: QuoteCandidate,
        snapshot: FeatureSnapshot,
        score: float,
        reason: str,
    ) -> None:
        if not LOGGER.isEnabledFor(logging.INFO):
            return

        def _fmt(value: float | None) -> str:
            if value is None:
                return "NA"
            return f"{value:.6f}"

        LOGGER.info(
            "quote_replace side=%s reason=%s score=%.3f ev=%.3f S=%s r=%s delta_star=%s price=%s size=%s q=%s sigma=%s bid=%s ask=%s",
            candidate.side.name,
            reason,
            score,
            _fmt(_extract_ev(candidate.metadata)),
            _fmt(snapshot.mid),
            _fmt(candidate.reservation),
            _fmt(candidate.half_spread),
            _fmt(candidate.price),
            _fmt(candidate.quantity),
            _fmt(self._inventory.inventory),
            _fmt(snapshot.sigma),
            _fmt(snapshot.bid),
            _fmt(snapshot.ask),
        )


__all__ = ["QuoteRouter", "ActiveQuote"]
