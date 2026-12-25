"""Miscellaneous helpers."""

from __future__ import annotations

from decimal import ROUND_DOWN, ROUND_HALF_EVEN, ROUND_UP, Decimal
from typing import Sequence

# Fraction of a step treated as float noise around a value already on the grid.
_NOISE = Decimal("1e-6")


def quantize(value: float, step: float, *, up: bool = False) -> float:
    """Round a float to a multiple of ``step``, down by default."""

    decimal_step = Decimal(str(step))
    units = Decimal(str(value)) / decimal_step
    whole = units.to_integral_value(rounding=ROUND_HALF_EVEN)
    if abs(units - whole) > _NOISE:
        whole = units.to_integral_value(rounding=ROUND_UP if up else ROUND_DOWN)
    return float(whole * decimal_step)


def mean_or_none(values: Sequence[float]) -> float | None:
    return sum(values) / len(values) if values else None


__all__ = ["mean_or_none", "quantize"]
