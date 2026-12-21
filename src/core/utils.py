"""Miscellaneous helpers."""

from __future__ import annotations

from decimal import ROUND_DOWN, Decimal


def quantize(value: float, step: float) -> float:
    """Quantize a float using decimal arithmetic to avoid FP drift."""

    decimal_value = Decimal(str(value))
    decimal_step = Decimal(str(step))
    return float(
        (decimal_value / decimal_step).to_integral_value(rounding=ROUND_DOWN) * decimal_step
    )


__all__ = ["quantize"]
