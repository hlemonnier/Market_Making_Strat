"""Kill-switch and guardrail utilities."""
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ExposureGuard:
    max_position: float

    def check(self, position: float) -> bool:
        return abs(position) <= self.max_position


__all__ = ["ExposureGuard"]
