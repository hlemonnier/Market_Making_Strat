"""Volatility estimation routines."""
from __future__ import annotations

from collections import deque
from typing import Deque


class EWMAVolatility:
    """Exponentially weighted moving average volatility."""

    def __init__(self, alpha: float = 0.06, window: int = 120) -> None:
        self.alpha = alpha
        self.window = window
        self.history: Deque[float] = deque(maxlen=window)

    def update(self, price: float) -> float:
        self.history.append(price)
        if len(self.history) < 2:
            return 0.0
        ema = 0.0
        weight_sum = 0.0
        for i, value in enumerate(reversed(self.history)):
            weight = (1 - self.alpha) ** i
            weight_sum += weight
            ema += weight * value
        mean = ema / weight_sum if weight_sum else 0.0
        variance = sum(((p - mean) ** 2) for p in self.history) / len(self.history)
        return variance ** 0.5


__all__ = ["EWMAVolatility"]
