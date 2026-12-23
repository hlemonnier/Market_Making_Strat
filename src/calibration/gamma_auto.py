"""Gamma auto-tuning placeholder."""

from __future__ import annotations

from dataclasses import dataclass

from core.config import Settings


@dataclass
class GammaAutoCalibrator:
    settings: Settings
    symbol: str

    async def run(self) -> None:
        """Refuse to run: stored parameters are loaded by live sessions as calibrated."""

        raise NotImplementedError(
            "Gamma auto-tuning is not implemented; use calibration.as_autocal.ASAutoCalibrator"
        )


__all__ = ["GammaAutoCalibrator"]
