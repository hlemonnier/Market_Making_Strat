"""Does predicting the value of a fill make a passive quoter profitable?

Trains the model on 2024-01-22 to 02-11, then replays the quoters of ``configs/research/fill_edge.yml``
on the held-out days (2024-02-26 to 03-30). Data comes from Binance's public archive: about 0.5 GB of
downloads a day for BTCUSDC with its sister contract, kept as compact copies of 0.4 GB in ``--data``.

    python -m scripts.fill_edge_study --market BTCUSDC --workers 2
    python -m scripts.fill_edge_study --market BTCUSDC --days validation --fee -0.5

Results and method: ``docs/research/fill_edge_2026-12.md``.
"""

from __future__ import annotations

import sys
from pathlib import Path

import polars as pl
import typer
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from data.binance.archive import ARCHIVE_URL  # noqa: E402
from research.fill_edge.study import (  # noqa: E402
    HELD_OUT,
    VALIDATION,
    Setting,
    replay,
    summarise,
    train,
)

app = typer.Typer(help=__doc__, add_completion=False)
PERIODS = {"validation": VALIDATION, "held-out": HELD_OUT}


@app.command()
def main(
    market: str = typer.Option("BTCUSDC", help="BTCUSDC, BTCUSDT, ETHUSDC or SOLUSDC."),
    days: str = typer.Option("held-out", help="validation or held-out."),
    fee: float = typer.Option(0.0, help="Maker fee in bps. Negative for a rebate."),
    settings: Path = typer.Option(ROOT / "configs/research/fill_edge.yml"),
    data: Path = typer.Option(ROOT / "logs/archive"),
    out: Path = typer.Option(ROOT / "logs/fill_edge.csv", help="One row per day and setting."),
    base_url: str = typer.Option(ARCHIVE_URL, help="Another host of the same archive."),
    workers: int = typer.Option(1, help="Processes. A BTCUSDT day needs up to 7 GB to read."),
) -> None:
    if days not in PERIODS:
        raise typer.BadParameter(f"Choose one of {', '.join(PERIODS)}")
    chosen = [Setting(**values) for values in yaml.safe_load(settings.read_text())[market]]
    models = {}
    for setting in chosen:
        if setting.start_bps is not None and setting.model_key() not in models:
            models[setting.model_key()] = train(
                market, setting, data, base_url=base_url, workers=workers
            )
    rows = replay(market, PERIODS[days], chosen, models, data, base_url=base_url, workers=workers)
    out.parent.mkdir(parents=True, exist_ok=True)
    rows.write_csv(out)
    table = summarise(rows, fee)
    shown = ["queue_share", "start_bps", "latency_ms", "distance_bps", "fills_day", "notional_day"]
    shown += [c for c in table.columns if c.startswith(("pnl_", "held_"))]
    with pl.Config(tbl_cols=-1, tbl_rows=-1, tbl_width_chars=240, float_precision=2):
        typer.echo(table.select(shown))


if __name__ == "__main__":
    app()
