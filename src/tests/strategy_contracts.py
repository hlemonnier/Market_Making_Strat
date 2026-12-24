"""Interfaces exercised by fixtures for the dynamically loaded strategy.as package.

The package name contains a Python keyword. Attributes returned by import_module
are runtime values, so the fixtures describe the interfaces used by each test.
"""

from datetime import datetime
from typing import Protocol

from core.types import Fill, OrderSide


class Snapshot(Protocol):
    mid: float | None
    sigma: float
    sigma_p50: float
    ofi_0p5: float
    imbalance: float | None
    depth_median_bid: float | None
    depth_median_ask: float | None


class Inventory(Protocol):
    max_equity: float
    cash: float
    inventory: float

    def record_fill(self, fill: Fill) -> None: ...
    def record_cancel(self, ts: datetime) -> None: ...
    def record_toxicity(self, ts: datetime, tox_bps: float) -> None: ...
    def check_drawdown(self, mid: float | None) -> None: ...
    def kill_switch_triggered(self, *, sigma: float, now: datetime | None = None) -> bool: ...
    def kill_switch_reason(self) -> str | None: ...


class SizingController(Protocol):
    def _compute_sizes(
        self, snapshot: Snapshot
    ) -> tuple[dict[OrderSide, float], dict[OrderSide, dict[str, float]]]: ...


class SkewParameters(Protocol):
    use_ofi: bool
    beta_ofi_bps: float
    use_imbalance: bool
    beta_imb_bps: float
    max_shift_bps: float


class QuoteLimits(Protocol):
    max_shift_ticks: int


class SkewController(Protocol):
    tick_size: float
    quote_config: QuoteLimits

    def _apply_microstructure_skew(self, *, reservation: float, snapshot: Snapshot) -> float: ...


class Position(Protocol):
    inventory: float


class TauController(Protocol):
    inventory_mgr: Position
    config: dict[str, dict[str, float]]

    def _compute_tau(self, snapshot: Snapshot) -> float: ...
