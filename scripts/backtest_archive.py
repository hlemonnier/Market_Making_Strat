"""Backtest the strategy on real quotes and trades from Binance's public archive.

Needs no database and no recording. Files are kept in ``logs/archive`` after the first run.

    python -m scripts.backtest_archive --day 2024-03-12 --start 13 --hours 2
    python -m scripts.backtest_archive --day 2024-03-12 --set v15.skew.use_ofi=false

The data is BTCUSDC on USD-M futures, not Spot: the only market whose best quotes are archived.
"""

from __future__ import annotations

import asyncio
import copy
import json
import logging
import sys
from datetime import datetime, timedelta
from pathlib import Path
from typing import Any

import typer
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from core.config import Settings, get_app_config  # noqa: E402
from data.binance.archive import (  # noqa: E402
    ARCHIVE_URL,
    day_bounds,
    download,
    read_quotes,
    read_trades,
)
from replay.backtest import block_interval, run_backtest  # noqa: E402
from simulator.rules import PaperRules  # noqa: E402

app = typer.Typer(help=__doc__, add_completion=False)

# The futures tick is ten times the Spot tick, so limits counted in ticks shrink accordingly.
FUTURES_LIMITS = ["quote.max_spread_ticks=500", "quote.max_shift_ticks=100"]


def override(config: dict[str, Any], assignments: list[str]) -> dict[str, Any]:
    """Return a copy of ``config`` with ``path.to.key=value`` assignments applied."""

    config = copy.deepcopy(config)
    for assignment in assignments:
        path, separator, value = assignment.partition("=")
        if not separator:
            raise typer.BadParameter(f"Expected key=value, got {assignment!r}")
        *parents, key = path.split(".")
        section = config
        for parent in parents:
            section = section.setdefault(parent, {})
        section[key] = yaml.safe_load(value)
    return config


@app.command()
def main(
    day: datetime = typer.Option(..., formats=["%Y-%m-%d"], help="UTC day of the archive."),
    start: float = typer.Option(0.0, help="First hour of the day to replay."),
    hours: float = typer.Option(1.0, help="Number of hours to replay."),
    symbol: str = typer.Option("BTCUSDC", help="Symbol, present in configs/symbols.yml."),
    tick_size: float = typer.Option(0.1, help="Price step on the futures market."),
    lot_size: float = typer.Option(0.001, help="Quantity step on the futures market."),
    config: Path = typer.Option(ROOT / "configs/strategy/as.yml", help="Strategy profile."),
    set_: list[str] = typer.Option([], "--set", help="Strategy override, such as risk.qmax=0.05."),
    paper: list[str] = typer.Option([], help="Override of the paper section, same syntax."),
    archive: Path = typer.Option(ROOT / "logs/archive", help="Where archive files are kept."),
    base_url: str = typer.Option(ARCHIVE_URL, help="Address of the archive."),
) -> None:
    logging.basicConfig(level=logging.WARNING)
    app_config = get_app_config()
    app_config.db_enabled = False  # The archive replaces the database.
    if app_config.global_seed is None:
        app_config.global_seed = 0  # Latency has a random part, and two runs must agree.
    begin = day_bounds(day.date())[0] + timedelta(hours=start)
    end = begin + timedelta(hours=hours)
    files = {
        kind: download(kind, symbol, day.date(), archive, base_url=base_url)
        for kind in ("bookTicker", "aggTrades")
    }

    settings = Settings.load("binance_spot", symbol=symbol)
    meta = {**settings.symbol_meta, "tick_size": tick_size, "lot_size": lot_size}
    defaults = ["engine.fill_mode=L1", "engine.queue_model=trades", "fees.maker_probability=1"]
    settings = settings.model_copy(
        update={"symbol_meta": meta, "paper": override(settings.paper, [*defaults, *paper])}
    )
    strategy = override(
        yaml.safe_load(config.read_text(encoding="utf-8")), [*FUTURES_LIMITS, *set_]
    )
    result = asyncio.run(
        run_backtest(
            settings=settings,
            rules=PaperRules.from_settings(settings, symbol=symbol),
            strategy_config=strategy,
            quotes=read_quotes(files["bookTicker"], start=begin, end=end),
            trades=read_trades(files["aggTrades"], start=begin, end=end),
        )
    )
    summary = result.summary()
    summary["pnl_net_interval"] = block_interval(summary["pnl_blocks"])
    header = {"start": begin.isoformat(), "seed": app_config.global_seed, "set": set_}
    typer.echo(json.dumps({**header, **summary}, indent=2))


if __name__ == "__main__":
    app()
