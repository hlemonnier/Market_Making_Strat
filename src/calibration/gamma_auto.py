"""Gamma auto-tuning placeholder."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime, timezone

from core.config import Settings
from data.storage.repo import MarketDataRepository



@dataclass
class GammaAutoCalibrator:
    settings: Settings
    symbol: str

    async def run(self) -> None:
        # TODO: use inventory exposures to adjust gamma with a proper estimator
        params_cfg = self.settings.strategy.get("avellaneda_stoikov", {})
        symbol_meta = self.settings.symbol_meta
        tick_size = float(symbol_meta.get("tick_size", 0.01))
        base_spread_ticks = float(params_cfg.get("base_spread_ticks", 2.0))
        gamma = float(params_cfg.get("gamma", 0.1))
        kappa = float(params_cfg.get("kappa", 1.5))
        tau = float(params_cfg.get("window_seconds", 120))

        # Simple placeholders until calibration consumes historical metrics.
        sigma = float(symbol_meta.get("sigma_seed", 0.01))
        intensity_A = float(params_cfg.get("intensity_seed", 1.0))
        spread_scale = base_spread_ticks * tick_size

        repo = MarketDataRepository(settings=self.settings)
        try:
            await repo.insert_mm_params(
                {
                    "ts": datetime.now(tz=timezone.utc),
                    "symbol": self.symbol,
                    "A": intensity_A,
                    "k": kappa,
                    "sigma": sigma,
                    "gamma": gamma,
                    "tau": tau,
                    "spread_scale": spread_scale,
                }
            )
        finally:
            await repo.close()


__all__ = ["GammaAutoCalibrator"]
