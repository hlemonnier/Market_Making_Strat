"""Parameter container for the Avellaneda–Stoikov strategy."""
from __future__ import annotations

from dataclasses import dataclass

from core.config import Settings


@dataclass(slots=True)
class AvellanedaStoikovParams:
    window_seconds: int
    base_spread_ticks: float
    gamma: float
    kappa: float
    inventory_target: float

    @classmethod
    def from_settings(cls, settings: Settings) -> "AvellanedaStoikovParams":
        cfg = settings.strategy.get("avellaneda_stoikov", {})
        return cls(
            window_seconds=int(cfg.get("window_seconds", 120)),
            base_spread_ticks=float(cfg.get("base_spread_ticks", 2.0)),
            gamma=float(cfg.get("gamma", 0.1)),
            kappa=float(cfg.get("kappa", 1.5)),
            inventory_target=float(cfg.get("inventory_target", 0.0)),
        )


__all__ = ["AvellanedaStoikovParams"]
