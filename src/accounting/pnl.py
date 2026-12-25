"""PnL computation helpers."""

from __future__ import annotations


def conservative_mark(position: float, bid_price: float | None, ask_price: float | None) -> float:
    """Mark long inventory to bid and shorts to ask."""

    if position > 0 and bid_price is not None:
        return position * bid_price
    if position < 0 and ask_price is not None:
        return position * ask_price
    return 0.0


def mid_mark(position: float, mid_price: float | None) -> float:
    if mid_price is None:
        return 0.0
    return position * mid_price


__all__ = ["conservative_mark", "mid_mark"]
