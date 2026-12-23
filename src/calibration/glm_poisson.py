"""Poisson regression for quote intensity calibration."""

from __future__ import annotations

from dataclasses import dataclass

from core.config import Settings


@dataclass
class PoissonIntensityCalibrator:
    settings: Settings
    symbol: str

    async def run(self) -> None:
        raise NotImplementedError("Poisson intensity calibration is not implemented")


__all__ = ["PoissonIntensityCalibrator"]
