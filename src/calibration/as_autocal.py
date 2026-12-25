"""Auto-calibration routines for Avellaneda–Stoikov parameters (V1)."""

from __future__ import annotations

import logging
from dataclasses import dataclass
from datetime import datetime, timedelta, timezone
from statistics import pstdev
from typing import Any, Mapping, Sequence

from core.gamma import gamma_for_inventory_shift
from core.types import OrderSide
from core.volatility import SampledVolatility
from data.storage.repo import MarketDataRepository
from data.storage.repo_hazard import HazardPersistence

EPS = 1e-12


LOGGER = logging.getLogger(__name__)


def _clamp(value: float, minimum: float, maximum: float) -> float:
    return max(minimum, min(maximum, value))


def _clamp_change(new_value: float, prev_value: float | None, limit: float) -> float:
    if prev_value is None:
        return new_value
    upper = prev_value * (1.0 + limit)
    lower = prev_value * (1.0 - limit)
    return max(lower, min(upper, new_value))


def _ema(new_value: float, prev_value: float | None, alpha: float) -> float:
    if prev_value is None:
        return new_value
    return prev_value + alpha * (new_value - prev_value)


@dataclass
class AutoCalResult:
    gamma: float
    tau: float
    spread_scale: float
    sigma: float
    A: float
    k: float

    def __str__(self) -> str:
        return (
            f"gamma={self.gamma:.6f}, tau={self.tau:.2f}s, "
            f"spread_scale={self.spread_scale:.3f}, sigma={self.sigma:.5f}"
        )


class ASAutoCalibrator:
    """Derive (gamma, tau, spread_scale) from exposures and volatility observations."""

    def __init__(
        self,
        *,
        repo: MarketDataRepository,
        symbol: str,
        strategy_config: dict[str, Any],
        window_seconds: int = 3600,
        fill_ratio_target: float = 0.3,
        ticks_target: float = 3.0,
        smoothing_alpha: float = 0.2,
    ) -> None:
        self.repo = repo
        self.symbol = symbol
        self.config = strategy_config
        self.window_seconds = max(window_seconds, 300)
        self.fill_ratio_target = fill_ratio_target
        self.ticks_target = ticks_target
        self.smoothing_alpha = smoothing_alpha

        quote_cfg = strategy_config.get("quote", {})
        risk_cfg = strategy_config.get("risk", {})
        vol_cfg = strategy_config.get("vol", {})
        hazard_cfg = strategy_config.get("hazard", {})

        symbol_meta = quote_cfg.get("symbol_meta")
        # Tick/lot size come from settings meta, inject via controller; fallback to typical defaults
        self.tick_size = float(symbol_meta.get("tick_size", 0.01)) if symbol_meta else 0.01
        ttl_ms = float(quote_cfg.get("ttl_ms", 2000)) if quote_cfg else 2000.0
        self.ttl_seconds = max(ttl_ms / 1000.0, 1e-3)
        self.qmax = float(risk_cfg.get("qmax", 0.1))
        self.half_life_s = float(vol_cfg.get("ewma_half_life_s", 60.0))
        self.sigma_floor = float(vol_cfg.get("floor", 1e-5))
        self.sigma_ceil = min(float(vol_cfg.get("ceil", 5e-2)), 5e-2)
        self.volatility_interval_s = float(vol_cfg.get("interval_s", 1.0))
        self.hazard_fallback_A = float(hazard_cfg.get("A", 5.0))
        self.hazard_fallback_k = float(hazard_cfg.get("k", 100.0))
        self._last_mid_estimate: float | None = None

        self.prev_params: Mapping[str, Any] | None = None

    async def run(self) -> AutoCalResult | None:
        await self._load_previous_params()
        now = datetime.now(timezone.utc)
        start_ts = now - timedelta(seconds=self.window_seconds)

        exposures = await self.repo.aggregate_exposures(self.symbol, start_ts=start_ts, end_ts=now)
        if not exposures:
            return None

        sigma, mid_ref = await self._estimate_sigma(start_ts, now)
        inventory_std = await self._estimate_inventory_std(start_ts, now)
        hazard_params = await self._load_hazard_params()

        tau = self._calibrate_tau(inventory_std)
        gamma = self._calibrate_gamma(
            sigma_rel=sigma,
            tau=tau,
            mid_reference=mid_ref,
        )
        spread_scale = self._calibrate_spread_scale(exposures)

        payload = {
            "ts": now,
            "symbol": self.symbol,
            "A": hazard_params.A,
            "k": hazard_params.k,
            "sigma": sigma,
            "gamma": gamma,
            "tau": tau,
            "spread_scale": spread_scale,
        }
        await self.repo.insert_mm_params(payload)
        return AutoCalResult(
            gamma=gamma,
            tau=tau,
            spread_scale=spread_scale,
            sigma=sigma,
            A=hazard_params.A,
            k=hazard_params.k,
        )

    async def _load_previous_params(self) -> None:
        self.prev_params = await self.repo.latest_mm_params(self.symbol)

    async def _load_hazard_params(self) -> "HazardParams":
        persistence = HazardPersistence(self.repo.engine)
        fit = await persistence.latest_fit(self.symbol)
        if fit is None:
            return HazardParams(A=self.hazard_fallback_A, k=self.hazard_fallback_k)
        metadata = fit.metadata or {}
        return HazardParams(
            A=float(metadata.get("A", self.hazard_fallback_A)),
            k=float(metadata.get("k", self.hazard_fallback_k)),
        )

    async def _estimate_sigma(
        self, start_ts: datetime, end_ts: datetime
    ) -> tuple[float, float | None]:
        volatility = SampledVolatility(
            half_life_s=self.half_life_s, interval_s=self.volatility_interval_s
        )
        last_mid = self._last_mid_estimate
        async for row in self.repo.iter_bbo(self.symbol, start_ts=start_ts, end_ts=end_ts):
            bid = float(row["bid"])
            ask = float(row["ask"])
            if bid <= 0 or ask <= 0:
                continue
            last_mid = (bid + ask) / 2.0
            volatility.update(row["ts"], last_mid)

        sigma = volatility.value
        sigma = _clamp(sigma, self.sigma_floor, self.sigma_ceil)
        if self.prev_params is not None and "sigma" in self.prev_params:
            sigma = _ema(sigma, float(self.prev_params["sigma"]), self.smoothing_alpha)
        if last_mid is not None:
            self._last_mid_estimate = last_mid
        return sigma, self._last_mid_estimate

    async def _estimate_inventory_std(self, start_ts: datetime, end_ts: datetime) -> float:
        fills = await self.repo.fetch_fills(self.symbol, start_ts=start_ts, end_ts=end_ts)
        inventory = 0.0
        path: list[float] = []
        for row in fills:
            side = row.get("side")
            qty = float(row.get("qty", 0.0))
            if side and side.upper() == OrderSide.BUY.name:
                inventory += qty
            else:
                inventory -= qty
            path.append(inventory)
        if not path:
            return 0.0
        return pstdev(path)

    def _calibrate_tau(self, inventory_std: float) -> float:
        prev_tau = (
            float(self.prev_params["tau"])
            if self.prev_params and "tau" in self.prev_params
            else None
        )
        target_std = 0.5 * self.qmax
        base_tau = prev_tau if prev_tau is not None else min(self.ttl_seconds, 60.0)
        if inventory_std <= EPS:
            tau_candidate = base_tau
        else:
            tau_candidate = base_tau * (target_std / inventory_std)
        tau_candidate = max(tau_candidate, 0.1)
        tau_candidate = min(tau_candidate, self.ttl_seconds)
        tau_smoothed = _ema(tau_candidate, prev_tau, self.smoothing_alpha)
        tau_clamped = min(max(tau_smoothed, 0.1), self.ttl_seconds)
        tau_final = _clamp_change(tau_clamped, prev_tau, 0.1)
        return min(tau_final, self.ttl_seconds)

    def _calibrate_gamma(
        self,
        *,
        sigma_rel: float,
        tau: float,
        mid_reference: float | None,
    ) -> float:
        mid = mid_reference if mid_reference and mid_reference > 0 else self._last_mid_estimate
        if mid is None or mid <= 0:
            mid = 1.0
        return gamma_for_inventory_shift(
            shift=self.ticks_target * self.tick_size,
            inventory=self.qmax,
            sigma_abs=sigma_rel * mid,
            tau=tau,
        )

    def _calibrate_spread_scale(self, exposures: Sequence[Mapping[str, Any]]) -> float:
        prev_scale = (
            float(self.prev_params["spread_scale"])
            if self.prev_params and "spread_scale" in self.prev_params
            else None
        )
        observed_ratio: float | None = None
        for row in exposures:
            if row.get("delta_ticks") == 0:
                time_exposed = float(row.get("time_exposed", 0.0))
                fills_cnt = float(row.get("fills_cnt", 0.0))
                if time_exposed > EPS and self.ttl_seconds > EPS:
                    exposures_est = time_exposed / self.ttl_seconds
                    if exposures_est > EPS:
                        observed_ratio = min(fills_cnt / exposures_est, 1.0)
                break
        if prev_scale is None:
            prev_scale = 1.0
        if observed_ratio is None:
            return prev_scale  # Nothing was quoted at the best price.
        # Too few fills means the quotes are too wide, so the scale must fall.
        error = observed_ratio - self.fill_ratio_target
        scale_candidate = prev_scale * (1.0 + 0.5 * error)
        scale_candidate = _clamp(scale_candidate, 0.3, 3.0)
        scale_smoothed = _ema(scale_candidate, prev_scale, self.smoothing_alpha)
        return _clamp_change(scale_smoothed, prev_scale, 0.1)


@dataclass
class HazardParams:
    A: float
    k: float


__all__ = ["ASAutoCalibrator", "AutoCalResult"]
