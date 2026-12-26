"""Exercise the recording check on disk without a network or a live trading study."""

from __future__ import annotations

import subprocess
import sys
from datetime import timedelta
from pathlib import Path

import numpy as np

from tests.test_recorded_quotes import DAY, DAY_MS, both, quote, trade, write


def run_check(tmp_path: Path, *args: str) -> subprocess.CompletedProcess[str]:
    return subprocess.run(
        [
            sys.executable,
            "-m",
            "scripts.solusdc_live_test",
            "--recorded",
            str(tmp_path),
            "--data",
            str(tmp_path / "converted"),
            "--out",
            str(tmp_path / "study.csv"),
            *args,
        ],
        capture_output=True,
        text=True,
        check=False,
    )


def test_no_verdict_or_traceback_without_enough_recorded_days(tmp_path: Path) -> None:
    result = run_check(tmp_path)
    assert result.returncode != 0
    assert "insufficient" in result.stderr.lower()
    assert "Traceback" not in result.stderr
    assert not (tmp_path / "study.csv").exists()


def test_check_reads_every_run_overlapping_midnight_once(tmp_path: Path) -> None:
    write(tmp_path, "20261226T225500.000000.000006", both(quote(0, 1), trade(10, 7)))
    tomorrow = DAY + timedelta(days=1)
    # Both runs are active over midnight. Only the second has the late trade.
    for run, lines in (
        ("20261226T225500.000000.000007", [quote(DAY_MS - 50, 2, bid=61.0)]),
        ("20261226T235500.000000.000001", [trade(DAY_MS - 10, 8), quote(DAY_MS + 5, 3)]),
        ("20261226T235600.000000.000001", [trade(DAY_MS - 10, 8), trade(DAY_MS - 3, 9)]),
    ):
        write(tmp_path, run, both(*lines), folder=tomorrow)
    result = run_check(tmp_path, "--check-only")
    assert result.returncode == 0, result.stderr
    for symbol in ("SOLUSDC", "SOLUSDT"):
        with np.load(tmp_path / "converted" / f"{symbol}_{DAY}.npz") as arrays:
            assert arrays["quote_ms"].tolist() == [0, DAY_MS - 50]
            assert arrays["trade_ms"].tolist() == [10, DAY_MS - 10, DAY_MS - 3]
    assert not (tmp_path / "study.csv").exists()


def test_one_missing_market_cannot_reuse_an_old_day(tmp_path: Path) -> None:
    # The first feed is continuous. The other market has no quotes or trades.
    write(
        tmp_path,
        "20261226T000000.000000.000000",
        [trade(0, 1), *(quote(ms, ms) for ms in range(0, DAY_MS, 9000))],
    )
    converted = tmp_path / "converted"
    converted.mkdir()
    stale = converted / f"SOLUSDT_{DAY}.npz"
    stale.write_bytes(b"old")
    result = run_check(tmp_path, "--check-only")
    assert result.returncode == 0, result.stderr
    assert f"{DAY} SOLUSDT" in result.stdout
    assert "no usable" in result.stdout.lower()
    assert stale.read_bytes() == b"old"
    assert not (tmp_path / "study.csv").exists()


def test_delayed_hourly_start_still_overlaps_without_recording_after_the_deadline() -> None:
    # Load the schedule without connecting to a cloud account or starting a recorder.
    import runpy
    from unittest.mock import MagicMock, patch

    modal = MagicMock()
    with patch.dict(sys.modules, {"modal": modal}):
        plan = runpy.run_module("scripts.record_quotes_modal")
    minute = int(modal.Cron.call_args.args[0].split()[0])
    first = minute * 60
    following = first + 3600 + 75
    assert plan["run_end"](first) > following
    assert plan["run_end"](following) >= 3 * 3600
    assert plan["run_end"](plan["END"] - 30) == plan["END"]
    assert plan["run_end"](plan["END"] + 3600) == plan["END"]
