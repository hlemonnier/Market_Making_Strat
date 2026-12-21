"""Poisson regression for quote intensity calibration."""

from __future__ import annotations

from dataclasses import dataclass

from core.config import Settings


@dataclass
class PoissonIntensityCalibrator:
    settings: Settings
    symbol: str

    async def run(self) -> None:
        # TODO: implement using statsmodels or custom GLM
        return None


__all__ = ["PoissonIntensityCalibrator"]
