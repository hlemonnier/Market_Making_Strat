"""Deterministic queue model placeholder."""

from __future__ import annotations


def compute_position(queue_depth: list[float], our_price: float) -> int:
    """Return deterministic queue rank based on price level."""

    try:
        return queue_depth.index(our_price)
    except ValueError:
        return len(queue_depth)
