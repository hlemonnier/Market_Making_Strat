"""PI controller for spread adjustments."""

from __future__ import annotations

from dataclasses import dataclass

from core.config import Settings


@dataclass
class SpreadPIController:
    settings: Settings
    symbol: str
    target_fill_ratio: float = 0.5
    kp: float = 0.1
    ki: float = 0.01

    def __post_init__(self) -> None:
        self._integral = 0.0

    async def run(self) -> None:
        # TODO: compute error from recent fills and adjust spread parameters
        return None


__all__ = ["SpreadPIController"]
