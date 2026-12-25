"""Avellaneda–Stoikov V1 controller."""

from __future__ import annotations

import asyncio
import logging
from collections import deque
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

import yaml

from core.clock import Clock, LiveClock, ReplayClock
from core.config import Settings
from core.eventbus import EventBus
from core.gamma import gamma_for_inventory_shift
from core.types import Fill, MarketDataEvent, OrderSide
from data.storage.repo import MarketDataRepository
from oms.orders import OrderManager
from simulator.rules import PaperRules

from .config_v15 import V15Config
from .exposures import ExposureLogger
from .features import FeatureExtractor, FeatureSnapshot
from .inventory import InventoryManager, KillSwitchConfig
from .quoting import (
    QuoteCandidate,
    QuoteConfig,
    make_quote_candidates,
    optimal_half_spread,
    reservation_price,
)
from .router import QuoteRouter

LOGGER = logging.getLogger(__name__)


def load_strategy_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


@dataclass
class PendingToxicity:
    ts_fill: datetime
    ts_eval: datetime
    side: OrderSide
    price: float
    mid_at_fill: float | None


class AvellanedaStoikovV1:
    """Main loop orchestrating quoting / risk / order management."""

    def __init__(
        self,
        *,
        settings: Settings,
        rules: PaperRules,
        bus: EventBus,
        repo: MarketDataRepository | None,
        config: dict[str, Any],
        run_id: str | None = None,
        clock: Clock | None = None,
    ) -> None:
        self.clock = clock or LiveClock()
        self.settings = settings
        self.rules = rules
        self.bus = bus
        self.repo = repo
        self.config = config
        self.run_id = run_id
        quote_cfg = config.get("quote", {})
        risk_cfg = config.get("risk", {})
        vol_cfg = config.get("vol", {})
        hazard_cfg = config.get("hazard", {})
        fees_cfg = config.get("fees", {})
        ev_cfg = config.get("ev", {})

        self.tick_size = float(self.settings.symbol_meta.get("tick_size", 0.01))
        self.lot_size = float(self.settings.symbol_meta.get("lot_size", 0.0001))
        self.v15_config = V15Config.from_mapping(config.get("v15"))

        self.refresh_ms = int(config.get("refresh_ms", 100))
        self.quote_config = QuoteConfig(
            tick_size=self.tick_size,
            lot_size=self.lot_size,
            min_spread_ticks=int(quote_cfg.get("min_spread_ticks", 1)),
            max_spread_ticks=int(quote_cfg.get("max_spread_ticks", 20)),
            max_shift_ticks=int(quote_cfg.get("max_shift_ticks", 50)),
        )
        self.ttl_ms = float(quote_cfg.get("ttl_ms", 2000))
        self.size_base = float(quote_cfg.get("size_base", 0.01))
        self.size_floor = float(quote_cfg.get("size_floor", 0.002))
        self.size_decay = str(quote_cfg.get("size_decay", "linear")).lower()
        self.spread_scale = float(quote_cfg.get("spread_scale", 1.0))
        self.quote_config.spread_scale = self.spread_scale
        self.inventory_size_kappa = float(quote_cfg.get("inventory_size_kappa", 0.75))
        self.ev_threshold_bps = max(float(ev_cfg.get("place_min_bps", 0.1)), 0.0)
        self.ev_replace_improvement_bps = max(float(ev_cfg.get("replace_improve_bps", 0.1)), 0.0)
        self.ev_replace_cooldown_ms = max(float(ev_cfg.get("replace_cooldown_ms", 0.0)), 0.0)

        taker_fee_cfg = fees_cfg.get("taker_bps")
        maker_fee_cfg = fees_cfg.get("maker_bps")
        self.taker_fee_bps = float(
            taker_fee_cfg if taker_fee_cfg is not None else self.rules.taker_fee_bps
        )
        self.maker_fee_bps = float(
            maker_fee_cfg if maker_fee_cfg is not None else self.rules.maker_fee_bps
        )
        safety_edge_bps = float(fees_cfg.get("edge_bps", fees_cfg.get("safety_bps", 0.0)) or 0.0)
        explicit_floor_bps = float(fees_cfg.get("min_total_bps", 0.0) or 0.0)
        round_trip_bps = 2.0 * (
            self.taker_fee_bps if self.taker_fee_bps > 0.0 else self.maker_fee_bps
        )
        self._min_total_spread_bps = max(explicit_floor_bps, round_trip_bps + safety_edge_bps, 0.0)

        kill_cfg = risk_cfg.get("kill_switch", {})
        kill_switch = KillSwitchConfig(
            max_drawdown_usd=float(kill_cfg.get("max_drawdown_usd", 1_000.0)),
            max_sigma_p99=float(kill_cfg.get("max_sigma_p99", 0.05)),
            max_cancels_per_min=int(kill_cfg.get("max_cancels_per_min", 1200)),
        )
        self.inventory_mgr = InventoryManager(
            qmax=float(risk_cfg.get("qmax", 0.1)),
            kill_switch=kill_switch,
            advanced=self.v15_config.killswitch,
        )
        self.inventory_gate_threshold = float(risk_cfg.get("inventory_gate_threshold", 0.7))

        self.features = FeatureExtractor(
            half_life_s=float(vol_cfg.get("ewma_half_life_s", 60.0)),
            floor=float(vol_cfg.get("floor", 1e-4)),
            ceil=float(vol_cfg.get("ceil", 5e-2)),
            tick_size=self.tick_size,
            velocity_window_s=max(self.v15_config.latency.lookback_ms / 1000.0, 0.05),
            volatility_interval_s=float(vol_cfg.get("interval_s", 1.0)),
        )
        self.hazard_k = float(hazard_cfg.get("k", 100.0))

        exposure_symbol = self.settings.symbol
        self.exposures = ExposureLogger(
            repo=self.repo, symbol=exposure_symbol, tick_size=self.tick_size, run_id=self.run_id
        )

        self.order_manager = OrderManager(
            venue=self.settings.venue_key,
            symbol=self.settings.symbol,
            allowed_tifs=self.rules.tif_allowed,
            clock=self.clock,
        )
        self.router = QuoteRouter(
            bus=self.bus,
            order_manager=self.order_manager,
            ttl_ms=self.ttl_ms,
            tick_size=self.tick_size,
            exposures=self.exposures,
            inventory_manager=self.inventory_mgr,
            run_id=self.run_id,
            replace_config=self.v15_config.replace,
            ev_replace_threshold_bps=self.ev_replace_improvement_bps,
            replace_cooldown_ms=self.ev_replace_cooldown_ms,
            clock=self.clock,
        )

        params_cfg = self.settings.strategy.get("avellaneda_stoikov", {})
        self.gamma = float(params_cfg.get("gamma", 0.1))
        # tau is the risk horizon; reuse window_seconds if available
        self.tau = float(params_cfg.get("window_seconds", 120))
        autocal_cfg = config.get("autocal", {})
        self._ticks_target = float(autocal_cfg.get("ticks_target", 3.0))

        self._pending_toxicity: deque[PendingToxicity] = deque()

        self._last_params_ts: datetime | None = None
        self._last_params_check_ts: datetime | None = None
        self._param_refresh_interval = timedelta(seconds=30)

        # Subscriptions
        self.bus.subscribe("market_data", self._on_market_data)
        self.bus.subscribe("fills", self._on_fill)
        self.bus.subscribe("order_updates", self.router.on_order_update)

    async def run(self) -> None:
        """Quote until cancelled. In a replay, schedule the steps and return."""

        refresh = max(self.refresh_ms / 1000.0, 0.01)
        if isinstance(self.clock, ReplayClock):
            self._schedule_step(self.clock, refresh)
            return
        while True:
            await self._step()
            await asyncio.sleep(refresh)

    def _schedule_step(self, clock: ReplayClock, refresh: float) -> None:
        async def step() -> None:
            await self._step()
            self._schedule_step(clock, refresh)

        clock.call_later(refresh, step)

    async def _step(self) -> None:
        mid = self.features.mid
        if mid is None or mid <= 0:
            return
        await self._refresh_mm_params(mid=mid)
        # Only now: the market moves while the database answers.
        snapshot = self.features.snapshot()
        mid = snapshot.mid or mid

        now = snapshot.ts or self.clock.now()
        sigma_rel = max(snapshot.sigma, 0.0)

        tau_effective = self._compute_tau(snapshot=snapshot)
        sigma_abs = sigma_rel * mid if mid is not None else 0.0
        if sigma_abs <= 0.0 and mid is not None:
            sigma_abs = max(self.tick_size, 1e-9)
        reservation = reservation_price(
            mid=mid,
            inventory=self.inventory_mgr.inventory,
            gamma=self.gamma,
            sigma_abs=sigma_abs,
            tau=tau_effective,
            config=self.quote_config,
        )
        reservation = self._apply_microstructure_skew(reservation=reservation, snapshot=snapshot)

        half_spread = optimal_half_spread(
            gamma=self.gamma,
            hazard_k=self.hazard_k,
            sigma_abs=sigma_abs,
            tau=tau_effective,
            config=self.quote_config,
        )
        half_spread = self._apply_fee_floor(half_spread=half_spread, mid=mid)

        sizes, _ = self._compute_sizes(snapshot)
        latency_offsets = self._latency_offsets(snapshot)
        custom_prices = self._compose_custom_prices(
            reservation=reservation,
            half_spread=half_spread,
            snapshot=snapshot,
            latency_offsets=latency_offsets,
        )
        candidates = make_quote_candidates(
            mid=mid,
            sizes=sizes,
            reservation=reservation,
            half_spread=half_spread,
            config=self.quote_config,
            custom_prices=custom_prices,
        )

        allowed_sides, *_ = self._directional_gate(snapshot=snapshot)
        filtered: list[QuoteCandidate] = []
        for candidate in candidates:
            side = candidate.side
            if side not in allowed_sides or not self.inventory_mgr.side_allowed(side):
                continue
            candidate.ev_bps = self._estimate_ev_bps(
                side=side,
                mid=mid,
                half_spread=half_spread,
                sigma_abs=sigma_abs,
                tau=tau_effective,
                snapshot=snapshot,
            )
            if candidate.ev_bps < self.ev_threshold_bps and not self.inventory_mgr.reduces(side):
                continue
            filtered.append(candidate)

        self.inventory_mgr.check_drawdown(mid)
        if self.inventory_mgr.kill_switch_triggered(sigma=sigma_rel, now=now):
            filtered = []

        await self.router.process(quotes=filtered, now=now, mid=mid, snapshot=snapshot)
        self._evaluate_pending_toxicity(now=now)

    def _apply_fee_floor(self, *, half_spread: float, mid: float) -> float:
        """Ensure the quoted half-spread covers round-trip fees."""

        if mid is None or mid <= 0.0:
            return half_spread
        min_total_bps = max(self._min_total_spread_bps, 0.0)
        if min_total_bps <= 0.0:
            return half_spread
        required_total_px = (min_total_bps / 10_000.0) * mid
        min_half_px = self.quote_config.min_spread_ticks * self.quote_config.tick_size
        required_half = max(required_total_px / 2.0, min_half_px)
        return half_spread if half_spread >= required_half else required_half

    def _compute_sizes(
        self, snapshot: "FeatureSnapshot"
    ) -> tuple[dict[OrderSide, float], dict[OrderSide, dict[str, float]]]:
        inventory = self.inventory_mgr.inventory
        qmax = self.inventory_mgr.qmax
        q_abs = abs(inventory)
        ratio = min(q_abs / qmax, 1.0) if qmax > 0 else 0.0
        if self.size_decay == "sqrt":
            inventory_factor = (max(0.0, 1.0 - ratio)) ** 0.5
        else:
            inventory_factor = max(0.0, 1.0 - ratio)

        sizes: dict[OrderSide, float] = {}
        metadata: dict[OrderSide, dict[str, float]] = {}

        queue_floor = max(self.size_floor, self.v15_config.sizing.floor)
        inv_ratio = inventory / qmax if qmax > 0 else 0.0
        gate_threshold = max(self.inventory_gate_threshold, 0.0)
        gate_active = qmax > 0 and q_abs >= gate_threshold * qmax
        skew_coeff = max(self.inventory_size_kappa, 0.0)
        skew_term = -inv_ratio

        for side in (OrderSide.BUY, OrderSide.SELL):
            if side is OrderSide.BUY and inventory >= qmax:
                sizes[side] = 0.0
                metadata[side] = {
                    "inventory_factor": inventory_factor,
                    "queue_factor": 0.0,
                    "inventory_skew": 0.0,
                }
                continue
            if side is OrderSide.SELL and inventory <= -qmax:
                sizes[side] = 0.0
                metadata[side] = {
                    "inventory_factor": inventory_factor,
                    "queue_factor": 0.0,
                    "inventory_skew": 0.0,
                }
                continue

            if gate_active:
                if inventory > 0 and side is OrderSide.BUY:
                    sizes[side] = 0.0
                    metadata[side] = {
                        "inventory_factor": inventory_factor,
                        "queue_factor": 0.0,
                        "inventory_skew": 0.0,
                    }
                    continue
                if inventory < 0 and side is OrderSide.SELL:
                    sizes[side] = 0.0
                    metadata[side] = {
                        "inventory_factor": inventory_factor,
                        "queue_factor": 0.0,
                        "inventory_skew": 0.0,
                    }
                    continue

            queue_ahead = snapshot.bid_size if side is OrderSide.BUY else snapshot.ask_size
            depth_median = (
                snapshot.depth_median_bid if side is OrderSide.BUY else snapshot.depth_median_ask
            )
            ref = self.v15_config.sizing.qahead_ref_multiplier * max(depth_median or 0.0, 0.0)
            if ref <= 1e-9:
                queue_factor = 1.0
            else:
                queue_factor = min(1.0, max(queue_ahead or 0.0, 0.0) / ref)

            base_size = self.size_base * inventory_factor
            size = max(queue_floor, base_size * queue_factor)
            if skew_coeff > 0 and qmax > 0:
                if side is OrderSide.BUY:
                    multiplier = max(0.0, 1.0 + skew_coeff * skew_term)
                else:
                    multiplier = max(0.0, 1.0 - skew_coeff * skew_term)
                size *= multiplier
            else:
                multiplier = 1.0

            headroom = qmax - inventory if side is OrderSide.BUY else qmax + inventory
            sizes[side] = min(size, headroom)
            metadata[side] = {
                "inventory_factor": inventory_factor,
                "queue_factor": queue_factor,
                "inventory_skew": multiplier,
            }

        return sizes, metadata

    def _compute_tau(self, snapshot: FeatureSnapshot) -> float:
        cfg = self.v15_config.tau
        if not cfg.enable:
            return self.tau

        target_sigma: float
        if isinstance(cfg.sigma_target, str) and cfg.sigma_target.lower() == "p50":
            target_sigma = snapshot.sigma_p50 or snapshot.sigma
        else:
            try:
                target_sigma = float(cfg.sigma_target)
            except (TypeError, ValueError):
                target_sigma = snapshot.sigma
        if target_sigma <= 0:
            target_sigma = snapshot.sigma
        sigma_now = max(snapshot.sigma, 1e-6)
        sigma_floor = max(snapshot.sigma_p50, 1e-6)
        denom = max(sigma_now, sigma_floor)

        inventory_ratio = min(abs(self.inventory_mgr.inventory) / self.inventory_mgr.qmax, 1.0)
        inventory_term = max(0.0, 1.0 - cfg.lambda_inv * inventory_ratio)

        tau_dynamic = cfg.base_s * target_sigma / denom * inventory_term
        tau_dynamic = max(cfg.min_s, tau_dynamic)
        return min(max(self.ttl_ms / 1000.0, cfg.min_s), tau_dynamic)

    def _apply_microstructure_skew(self, *, reservation: float, snapshot: FeatureSnapshot) -> float:
        cfg = self.v15_config.skew
        shift = 0.0
        if cfg.use_ofi:
            shift += cfg.beta_ofi_bps * snapshot.ofi_0p5
        if cfg.use_imbalance and snapshot.imbalance is not None:
            shift += cfg.beta_imb_bps * (snapshot.imbalance - 0.5)
        shift = min(max(shift, -cfg.max_shift_bps), cfg.max_shift_bps)

        adjusted = reservation + shift * reservation / 10_000.0
        if snapshot.mid is not None:
            max_config_shift = self.quote_config.max_shift_ticks * self.tick_size
            upper = snapshot.mid + max_config_shift
            lower = snapshot.mid - max_config_shift
            adjusted = min(max(adjusted, lower), upper)
        return adjusted

    def _latency_offsets(self, snapshot: FeatureSnapshot) -> dict[OrderSide, float]:
        cfg = self.v15_config.latency
        if not cfg.enable or snapshot.mid_velocity is None:
            return {}
        latency_s = max(cfg.place_latency_ms / 1000.0, 0.0)
        offset = snapshot.mid_velocity * latency_s
        cap = cfg.max_shift_ticks * self.tick_size
        offset = max(min(offset, cap), -cap)
        # Both quotes follow the mid expected when the order arrives.
        return {
            OrderSide.BUY: offset,
            OrderSide.SELL: offset,
        }

    def _compose_custom_prices(
        self,
        *,
        reservation: float,
        half_spread: float,
        snapshot: FeatureSnapshot,
        latency_offsets: dict[OrderSide, float],
    ) -> dict[OrderSide, float]:
        custom: dict[OrderSide, float] = {}

        for side in (OrderSide.BUY, OrderSide.SELL):
            if side is OrderSide.BUY:
                base_price = reservation - half_spread
                best = snapshot.bid
            else:
                base_price = reservation + half_spread
                best = snapshot.ask

            base_price += latency_offsets.get(side, 0.0)

            if best is not None:
                if side is OrderSide.BUY:
                    base_price = min(base_price, best)
                else:
                    base_price = max(base_price, best)

            opp_best = snapshot.ask if side is OrderSide.BUY else snapshot.bid
            if opp_best is not None and self.tick_size > 0:
                if side is OrderSide.BUY:
                    guard_price = opp_best - self.tick_size
                    if guard_price < 0.0:
                        guard_price = 0.0
                    base_price = min(base_price, guard_price)
                else:
                    guard_price = opp_best + self.tick_size
                    base_price = max(base_price, guard_price)

            if base_price < 0.0:
                base_price = 0.0

            custom[side] = base_price

        return custom

    def _estimate_ev_bps(
        self,
        *,
        side: OrderSide,
        mid: float,
        half_spread: float,
        sigma_abs: float,
        tau: float,
        snapshot: FeatureSnapshot,
    ) -> float:
        if mid <= 0.0:
            return 0.0
        spread_component = (half_spread / mid) * 10_000.0
        shift = self.gamma * (sigma_abs**2) * tau * abs(self.inventory_mgr.inventory)
        # The reservation price does not move further than this either.
        shift = min(shift, self.quote_config.max_shift_ticks * self.tick_size)
        shift_bps = shift / mid * 10_000.0
        drift_px = snapshot.mid_drift_px_0p2
        drift_penalty = abs(drift_px) / mid * 10_000.0
        if drift_px < 0 and side is OrderSide.BUY:
            drift_penalty *= 1.5
        elif drift_px > 0 and side is OrderSide.SELL:
            drift_penalty *= 1.5
        inv_ratio = 0.0
        if self.inventory_mgr.qmax > 0:
            inv_ratio = self.inventory_mgr.inventory / self.inventory_mgr.qmax
        side_sign = 1.0 if side is OrderSide.BUY else -1.0
        inventory_penalty = max(0.0, inv_ratio * side_sign) * spread_component
        ofi_threshold = snapshot.ofi_abs_p95 if snapshot.ofi_abs_p95 > 0 else 0.25
        ofi_excess = max(0.0, abs(snapshot.ofi_0p5) - ofi_threshold)
        ofi_penalty = ofi_excess * spread_component
        ev = spread_component - self.maker_fee_bps
        ev -= shift_bps + drift_penalty + inventory_penalty + ofi_penalty
        return float(ev)

    def _directional_gate(
        self, *, snapshot: FeatureSnapshot
    ) -> tuple[set[OrderSide], bool, str, float]:
        drift_ticks = snapshot.mid_drift_ticks_0p2
        drift_abs = abs(drift_ticks)
        ofi_abs = abs(snapshot.ofi_0p5)
        ofi_threshold = snapshot.ofi_abs_p95 if snapshot.ofi_abs_p95 > 0 else 0.25
        allowed = {OrderSide.BUY, OrderSide.SELL}
        skip = False
        mode = "bilateral"
        cfg = self.v15_config.gate
        if drift_abs >= cfg.skip_ticks:
            allowed = set()
            skip = True
            mode = "skip"
        elif drift_abs > cfg.one_side_ticks or ofi_abs > ofi_threshold:
            if drift_ticks > 0:
                allowed = {OrderSide.BUY}
                mode = "bid_only"
            elif drift_ticks < 0:
                allowed = {OrderSide.SELL}
                mode = "ask_only"
            else:
                mode = "neutral"
        return allowed, skip, mode, ofi_threshold

    def _evaluate_pending_toxicity(self, *, now: datetime) -> None:
        if not self._pending_toxicity:
            return
        keep: deque[PendingToxicity] = deque()
        grace = timedelta(seconds=2)
        while self._pending_toxicity:
            pending = self._pending_toxicity.popleft()
            if now < pending.ts_eval:
                keep.append(pending)
                continue

            mid_future = self.features.mid_at(pending.ts_eval)
            if mid_future is None:
                if now - pending.ts_eval <= grace:
                    keep.append(pending)
                continue

            mid_fill = pending.mid_at_fill or self.features.mid_at(pending.ts_fill)
            if mid_fill is None or mid_fill <= 1e-9:
                continue
            side_sign = 1.0 if pending.side is OrderSide.BUY else -1.0
            tox_bps = side_sign * (mid_future - pending.price) / mid_fill * 1e4
            self.inventory_mgr.record_toxicity(pending.ts_eval, tox_bps)
        self._pending_toxicity = keep

    async def _on_market_data(self, event: MarketDataEvent) -> None:
        if event.symbol != self.settings.symbol:
            return
        self.features.update(event)

    async def _on_fill(self, fill: Fill) -> None:
        if fill.symbol != self.settings.symbol:
            return
        self.inventory_mgr.record_fill(fill)
        self.exposures.record_fill(order_id=fill.order_id, quantity=fill.quantity, ts=fill.ts_event)

        horizon = timedelta(milliseconds=self.v15_config.toxicity.horizon_ms)
        ts_fill = fill.ts_event
        if ts_fill.tzinfo is None:
            ts_fill = ts_fill.replace(tzinfo=timezone.utc)
        ts_eval = ts_fill + horizon
        mid_at_fill = self.features.mid_at(ts_fill)
        pending = PendingToxicity(
            ts_fill=ts_fill,
            ts_eval=ts_eval,
            side=fill.side,
            price=fill.price,
            mid_at_fill=mid_at_fill,
        )
        self._pending_toxicity.append(pending)

    async def shutdown(self) -> None:
        await self.exposures.flush(self.clock.now())

    def metrics_snapshot(self) -> dict[str, Any]:
        return {
            "sigma_history": self.features.sigma_history(),
            "volatility": {"sigma_last": self.features.sigma_last},
            "ttf_ms_by_delta": self.exposures.metrics_snapshot(),
            **self.inventory_mgr.metrics_snapshot(self.clock.now()),
            **self.router.metrics_snapshot(),
        }

    async def _refresh_mm_params(self, *, mid: float) -> None:
        """Load stored parameters, which need a price to be turned into a risk aversion.

        A replay loads them once, and only if they existed at the recorded time. Later ones
        were calibrated on data that the strategy could not have seen.
        """

        if self.repo is None:
            return
        now = self.clock.now()
        replaying = isinstance(self.clock, ReplayClock)
        if self._last_params_check_ts is not None and (
            replaying or now - self._last_params_check_ts < self._param_refresh_interval
        ):
            return
        self._last_params_check_ts = now
        row = await self.repo.latest_mm_params(
            self.settings.symbol, before=now if replaying else None
        )
        if not row:
            return
        ts = row.get("ts")
        if self._last_params_ts is not None and ts is not None and ts <= self._last_params_ts:
            return
        if ts is not None:
            self._last_params_ts = ts
        ttl_seconds = max(self.ttl_ms / 1000.0, 1e-3)
        tau_from_row = row.get("tau")
        if tau_from_row is not None:
            try:
                tau_candidate = float(tau_from_row)
            except (TypeError, ValueError):
                tau_candidate = ttl_seconds
        else:
            tau_candidate = ttl_seconds
        if tau_candidate > ttl_seconds:
            LOGGER.warning("Tau %s exceeds TTL %.3f; clamping to TTL.", tau_candidate, ttl_seconds)
        self.tau = min(max(self.v15_config.tau.min_s, tau_candidate), ttl_seconds)

        sigma_row = row.get("sigma")
        try:
            sigma_candidate = float(sigma_row) if sigma_row is not None else None
        except (TypeError, ValueError):
            sigma_candidate = None
        if sigma_candidate is None or sigma_candidate <= 0.0:
            sigma_candidate = max(self.features.sigma_last, 1e-6)
        sigma_rel = max(sigma_candidate, 1e-6)

        sigma_abs = max(sigma_rel * mid, 1e-8)
        tau_eff = max(min(self.tau, ttl_seconds), 1e-3)
        qmax = max(self.inventory_mgr.qmax, 1e-9)
        self.gamma = gamma_for_inventory_shift(
            shift=self._ticks_target * self.tick_size,
            inventory=qmax,
            sigma_abs=sigma_abs,
            tau=tau_eff,
        )
        new_scale = float(row.get("spread_scale", self.spread_scale))
        self.spread_scale = new_scale
        self.quote_config.spread_scale = new_scale
        self.config["params"] = {
            "gamma": self.gamma,
            "tau": self.tau,
            "spread_scale": self.spread_scale,
        }
        LOGGER.info(
            "AS hot-reload: gamma=%.6f tau=%.3f sigma_rel=%.6f scale=%.3f",
            self.gamma,
            self.tau,
            sigma_rel,
            self.spread_scale,
        )
        k_value = row.get("k")
        if k_value is not None:
            self.hazard_k = float(k_value)


__all__ = ["AvellanedaStoikovV1"]
