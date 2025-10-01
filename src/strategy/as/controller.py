"""Avellaneda–Stoikov V1 controller."""
from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Optional

import yaml

from core.config import Settings
from core.eventbus import EventBus
from core.types import CancelRequest, Fill, MarketDataEvent, Order, OrderSide
from data.storage.repo import MarketDataRepository
from data.storage.repo_hazard import HazardPersistence
from simulator.rules import PaperRules

from .exposures import ExposureLogger
from .features import FeatureExtractor
from .inventory import InventoryManager, KillSwitchConfig
from .quoting import QuoteCandidate, QuoteConfig, make_quote_candidates, optimal_half_spread, reservation_price
from .router import QuoteRouter


def load_strategy_config(path: Path) -> dict[str, Any]:
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


@dataclass
class HazardParams:
    A: float
    k: float
    rho_min: float
    rho_max: float


class AvellanedaStoikovV1:
    """Main loop orchestrating quoting / risk / order management."""

    def __init__(
        self,
        *,
        settings: Settings,
        rules: PaperRules,
        bus: EventBus,
        repo: MarketDataRepository,
        config: dict[str, Any],
    ) -> None:
        self.settings = settings
        self.rules = rules
        self.bus = bus
        self.repo = repo
        self.config = config
        quote_cfg = config.get("quote", {})
        risk_cfg = config.get("risk", {})
        vol_cfg = config.get("vol", {})
        hazard_cfg = config.get("hazard", {})
        det_cfg = config.get("deterministic", {})

        tick_size = float(self.settings.symbol_meta.get("tick_size", 0.01))
        lot_size = float(self.settings.symbol_meta.get("lot_size", 0.0001))

        self.refresh_ms = int(config.get("refresh_ms", 100))
        self.quote_config = QuoteConfig(
            tick_size=tick_size,
            lot_size=lot_size,
            min_spread_ticks=int(quote_cfg.get("min_spread_ticks", 1)),
            max_spread_ticks=int(quote_cfg.get("max_spread_ticks", 20)),
            max_shift_ticks=int(quote_cfg.get("max_shift_ticks", 50)),
        )
        self.ttl_ms = float(quote_cfg.get("ttl_ms", 2000))
        self.maker_tif = quote_cfg.get("maker_tif", "DAY")
        self.size_base = float(quote_cfg.get("size_base", 0.01))
        self.size_floor = float(quote_cfg.get("size_floor", 0.002))
        self.size_decay = str(quote_cfg.get("size_decay", "linear")).lower()

        kill_cfg = risk_cfg.get("kill_switch", {})
        kill_switch = KillSwitchConfig(
            max_drawdown_usd=float(kill_cfg.get("max_drawdown_usd", 1_000.0)),
            max_sigma_p99=float(kill_cfg.get("max_sigma_p99", 0.05)),
            max_cancels_per_min=int(kill_cfg.get("max_cancels_per_min", 1200)),
        )
        self.inventory_mgr = InventoryManager(
            qmax=float(risk_cfg.get("qmax", 0.1)),
            kill_switch=kill_switch,
        )

        self.features = FeatureExtractor(
            half_life_s=float(vol_cfg.get("ewma_half_life_s", 60.0)),
            floor=float(vol_cfg.get("floor", 1e-4)),
            ceil=float(vol_cfg.get("ceil", 5e-2)),
        )
        self.hazard_fallback = HazardParams(
            A=float(hazard_cfg.get("A", 5.0)),
            k=float(hazard_cfg.get("k", 0.7)),
            rho_min=float(hazard_cfg.get("rho_min", 1e-6)),
            rho_max=float(hazard_cfg.get("rho_max", 1e3)),
        )
        self.hazard_params: HazardParams | None = None

        exposure_symbol = self.settings.symbol
        self.exposures = ExposureLogger(repo=self.repo, symbol=exposure_symbol, tick_size=tick_size)

        self.order_manager = self._create_order_manager()
        self.router = QuoteRouter(
            bus=self.bus,
            order_manager=self.order_manager,
            ttl_ms=self.ttl_ms,
            maker_tif=self.maker_tif,
            tick_size=tick_size,
            exposures=self.exposures,
            inventory_manager=self.inventory_mgr,
        )

        params_cfg = self.settings.strategy.get("avellaneda_stoikov", {})
        self.gamma = float(params_cfg.get("gamma", 0.1))
        self.kappa = float(params_cfg.get("kappa", 1.5))
        # tau is the risk horizon; reuse window_seconds if available
        self.tau = float(params_cfg.get("window_seconds", 120))

        self.deterministic = bool(det_cfg.get("enable", True))
        self._tasks: list[asyncio.Task[Any]] = []

        # Subscriptions
        self.bus.subscribe("market_data", self._on_market_data)
        self.bus.subscribe("fills", self._on_fill)
        self.bus.subscribe("order_updates", self.router.on_order_update)

    def _create_order_manager(self):
        from oms.orders import OrderManager

        return OrderManager(
            venue=self.settings.venue_key,
            symbol=self.settings.symbol,
            allowed_tifs=self.rules.tif_allowed,
        )

    async def bootstrap(self) -> None:
        persistence = HazardPersistence(self.repo.engine)
        fit = await persistence.latest_fit(self.settings.symbol)
        if fit is not None:
            metadata = fit.metadata or {}
            k = float(metadata.get("k", self.hazard_fallback.k))
            A = float(metadata.get("A", self.hazard_fallback.A))
            rho_min = float(metadata.get("rho_min", self.hazard_fallback.rho_min))
            rho_max = float(metadata.get("rho_max", self.hazard_fallback.rho_max))
            self.hazard_params = HazardParams(A=A, k=k, rho_min=rho_min, rho_max=rho_max)
        else:
            self.hazard_params = self.hazard_fallback

    async def run(self) -> None:
        await self.bootstrap()
        refresh = max(self.refresh_ms / 1000.0, 0.01)
        try:
            while True:
                await self._step()
                await asyncio.sleep(refresh)
        finally:
            for task in self._tasks:
                task.cancel()

    async def _step(self) -> None:
        snapshot = self.features.snapshot()
        if snapshot.mid is None:
            return
        sigma = snapshot.sigma
        hazard = self.hazard_params or self.hazard_fallback
        reservation = reservation_price(
            mid=snapshot.mid,
            inventory=self.inventory_mgr.inventory,
            gamma=self.gamma,
            sigma=sigma,
            tau=self.tau,
            config=self.quote_config,
        )
        half_spread = optimal_half_spread(
            gamma=self.gamma,
            hazard_k=hazard.k,
            sigma=sigma,
            tau=self.tau,
            config=self.quote_config,
        )

        sizes = self._compute_sizes()
        candidates = list(
            make_quote_candidates(
                mid=snapshot.mid,
                sizes=sizes,
                reservation=reservation,
                half_spread=half_spread,
                config=self.quote_config,
            )
        )

        # risk gating: skip sides outside qmax
        filtered: list[QuoteCandidate] = []
        for candidate in candidates:
            if self.inventory_mgr.side_allowed(candidate.side):
                filtered.append(candidate)

        if self.inventory_mgr.kill_switch_triggered(sigma=sigma):
            filtered = []

        now = datetime.now(timezone.utc)
        await self.router.process(quotes=filtered, now=now, mid=snapshot.mid)
        self.inventory_mgr.check_drawdown(snapshot.mid)

    def _compute_sizes(self) -> dict[OrderSide, float]:
        q = abs(self.inventory_mgr.inventory)
        ratio = min(q / self.inventory_mgr.qmax, 1.0)
        if self.size_decay == "sqrt":
            factor = (max(0.0, 1.0 - ratio)) ** 0.5
        else:
            factor = max(0.0, 1.0 - ratio)
        size = max(self.size_floor, self.size_base * factor)
        return {
            OrderSide.BUY: size if self.inventory_mgr.inventory < self.inventory_mgr.qmax else 0.0,
            OrderSide.SELL: size if self.inventory_mgr.inventory > -self.inventory_mgr.qmax else 0.0,
        }

    async def _on_market_data(self, event: MarketDataEvent) -> None:
        if event.symbol != self.settings.symbol:
            return
        self.features.update(event)

    async def _on_fill(self, fill: Fill) -> None:
        if fill.symbol != self.settings.symbol:
            return
        self.inventory_mgr.record_fill(fill)
        self.exposures.record_fill(order_id=fill.order_id, quantity=fill.quantity)


__all__ = ["AvellanedaStoikovV1"]
