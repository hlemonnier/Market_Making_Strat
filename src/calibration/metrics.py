"""Derived metrics from exposure and fill data."""

from __future__ import annotations

from dataclasses import dataclass


@dataclass
class ExposureMetrics:
    symbol: str
    ofi: float
    imbalance: float
    turnover: float


__all__ = ["ExposureMetrics"]
