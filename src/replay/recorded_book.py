"""Rebuild an order book from stored diffs and snapshots."""

from __future__ import annotations

import logging
from datetime import datetime
from typing import Any, Iterable, List, Mapping, Protocol, Tuple

from simulator.book import OrderBook, OrderBookOutOfSync

LOGGER = logging.getLogger(__name__)


class SnapshotRepository(Protocol):
    async def get_last_snapshot_before(
        self, symbol: str, ts: datetime | None
    ) -> Mapping[str, Any] | None: ...


def float_ladder(levels: Iterable[Iterable[Any]]) -> List[Tuple[float, float]]:
    ladder: List[Tuple[float, float]] = []
    for price, qty in levels:
        ladder.append((float(price), float(qty)))
    return ladder


def _ensure_datetime(value: Any) -> datetime:
    if isinstance(value, datetime):
        return value
    if isinstance(value, str):
        text = value.strip().replace("Z", "+00:00")
        return datetime.fromisoformat(text)
    raise TypeError(f"Unsupported datetime value {value!r}")


class RecordedBook:
    """Rebuild a recorded book from its diffs and the snapshots that connect to them."""

    def __init__(self, *, repo: SnapshotRepository, symbol: str) -> None:
        self.book = OrderBook(symbol=symbol)
        self.snapshot_ts: datetime | None = None
        self._repo = repo
        self._symbol = symbol
        self._rejected_snapshot: int | None = None

    @property
    def in_sync(self) -> bool:
        return self.book.last_update_id is not None

    async def apply(self, row: Mapping[str, Any]) -> bool:
        """Apply a diff. Return True when it took a snapshot to do so."""

        update = {
            "first_update_id": row["u_from"],
            "final_update_id": row["u_to"],
            "bids": float_ladder(row.get("bids", [])),
            "asks": float_ladder(row.get("asks", [])),
        }
        try:
            self.book.buffer_depth_update(update)
        except OrderBookOutOfSync as exc:
            LOGGER.warning("Recorded book for %s lost sync: %s", self._symbol, exc)
            self.book.mark_out_of_sync(update)
        return not self.in_sync and await self.sync(row["ts"])

    async def sync(self, ts: datetime | None) -> bool:
        """Load the last snapshot stored by ``ts`` if it connects to the buffered diffs."""

        snapshot = await self._repo.get_last_snapshot_before(self._symbol, ts)
        if not snapshot:
            return False
        last_update_id = int(snapshot["last_update_id"])
        if last_update_id == self._rejected_snapshot:
            return False
        try:
            self.book.apply_snapshot(
                bids=float_ladder(snapshot.get("bids", [])),
                asks=float_ladder(snapshot.get("asks", [])),
                last_update_id=last_update_id,
            )
        except OrderBookOutOfSync:
            self._rejected_snapshot = last_update_id
            return False
        self.snapshot_ts = _ensure_datetime(snapshot.get("ts_snapshot") or snapshot.get("ts"))
        return True


__all__ = ["RecordedBook", "SnapshotRepository", "float_ladder"]
