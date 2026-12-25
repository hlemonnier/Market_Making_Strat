"""Code that is not implemented must say so instead of reporting success.

Failure mode covered: the backfill command crashes on missing repository methods, or does nothing.
"""

from __future__ import annotations

import importlib

from typer.testing import CliRunner

from tests.offline_market import SYMBOL


def test_backfill_command_reports_that_it_is_not_implemented() -> None:
    backfill = importlib.import_module("scripts.backfill_binance")
    result = CliRunner().invoke(backfill.app, ["--symbol", SYMBOL])
    assert result.exit_code == 1
    assert "not implemented" in result.output
