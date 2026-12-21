"""Malformed fill timestamps must not break report generation."""

from datetime import datetime, timezone

from analytics.report import _build_timeseries


def test_invalid_timestamps_are_skipped_before_sorting() -> None:
    later = {"ts": "2025-02-01T10:01:00Z", "qty": 1, "px": 12, "side": "SELL"}
    earlier = {
        "ts": datetime(2025, 2, 1, 10, tzinfo=timezone.utc),
        "qty": 1,
        "px": 10,
        "side": "BUY",
    }
    expected = _build_timeseries([dict(earlier, ts="2025-02-01T10:00:00Z"), later])
    assert _build_timeseries([later, {}, earlier, {"ts": "bad"}]) == expected
