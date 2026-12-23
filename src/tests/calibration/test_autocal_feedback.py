"""Auto-calibration must move the spread towards the target fill ratio.

Failure modes covered:
- too few fills widen the spread, which reduces fills further
- a window without exposures at the best quote counts as zero fills
"""

from __future__ import annotations

from datetime import datetime, timedelta, timezone
from typing import Any

import pytest

from calibration.as_autocal import ASAutoCalibrator
from tests.offline_market import SYMBOL, MemoryRepository, record_market, without_hazard_fit


class _ExposureRepository(MemoryRepository):
    aggregates: list[dict[str, Any]]

    async def aggregate_exposures(self, symbol: str, **_: Any) -> list[dict[str, Any]]:
        return self.aggregates

    async def fetch_fills(self, symbol: str, **_: Any) -> list[dict[str, Any]]:
        return []


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ("delta_ticks", "fills", "direction"),
    [(0, 0, -1), (0, 100, 1), (3, 0, 0)],
    ids=["too-few-fills-tightens", "too-many-fills-widens", "no-best-quote-data-holds"],
)
async def test_spread_scale_feedback(monkeypatch, delta_ticks, fills, direction) -> None:
    without_hazard_fit(monkeypatch)
    repo = _ExposureRepository()
    record_market(repo, start=datetime.now(timezone.utc) - timedelta(minutes=2), seconds=20)
    repo.aggregates = [{"delta_ticks": delta_ticks, "time_exposed": 200.0, "fills_cnt": fills}]
    calibrator = ASAutoCalibrator(
        repo=repo,  # type: ignore[arg-type]
        symbol=SYMBOL,
        strategy_config={"quote": {"ttl_ms": 2000, "symbol_meta": {"tick_size": 0.01}}},
        fill_ratio_target=0.35,
    )
    first = await calibrator.run()
    second = await calibrator.run()
    assert first is not None and second is not None
    scales = [1.0, first.spread_scale, second.spread_scale]
    assert [(b > a) - (b < a) for a, b in zip(scales, scales[1:])] == [direction, direction]
    assert repo.params[-1]["spread_scale"] == second.spread_scale
