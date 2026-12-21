"""Fee computation helpers."""

from __future__ import annotations


def maker_fee(notional: float, bps: float) -> float:
    return notional * bps / 10_000


def taker_fee(notional: float, bps: float) -> float:
    return notional * bps / 10_000


__all__ = ["maker_fee", "taker_fee"]
