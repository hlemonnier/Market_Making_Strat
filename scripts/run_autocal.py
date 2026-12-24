"""Entrypoint for Avellaneda–Stoikov auto-calibration."""

from __future__ import annotations

import asyncio
import importlib
from pathlib import Path

import typer

from calibration.as_autocal import ASAutoCalibrator
from core.config import Settings, get_app_config
from data.storage.repo import MarketDataRepository

load_strategy_config = importlib.import_module("strategy.as.controller").load_strategy_config

app = typer.Typer(help="Auto-calibrate Avellaneda–Stoikov parameters from recorded exposures.")


@app.command()
def main(
    symbol: str | None = typer.Option(
        None,
        "--symbol",
        help="Trading symbol (defaults to primary symbol from configuration)",
    ),
    venue: str = typer.Option("binance_spot", help="Venue key from configs"),
    window_seconds: int = typer.Option(3600, help="Sliding window (seconds) for statistics."),
    fill_target: float = typer.Option(0.3, help="Target fill ratio at best quote."),
    ticks_target: float | None = typer.Option(
        None, help="Shift in ticks at Qmax (default: autocal.ticks_target in as.yml)."
    ),
) -> None:
    """Run the calibration loop once."""

    async def _run() -> None:
        app_cfg = get_app_config()
        effective_symbol = symbol or app_cfg.primary_symbol
        settings = Settings.load(venue, symbol=effective_symbol)
        repo = MarketDataRepository(settings=settings)
        try:
            strat_cfg_path = Path(__file__).resolve().parents[1] / "configs" / "strategy" / "as.yml"
            strat_cfg = load_strategy_config(strat_cfg_path)
            strat_cfg.setdefault("quote", {})["symbol_meta"] = settings.symbol_meta

            calibrator = ASAutoCalibrator(
                repo=repo,
                symbol=effective_symbol,
                strategy_config=strat_cfg,
                window_seconds=window_seconds,
                fill_ratio_target=fill_target,
                ticks_target=(
                    ticks_target
                    if ticks_target is not None
                    else float(strat_cfg.get("autocal", {}).get("ticks_target", 3.0))
                ),
            )
            result = await calibrator.run()
            if result is None:
                typer.echo("No exposures available in the requested window; nothing to calibrate.")
            else:
                typer.echo(
                    "Calibrated parameters -> gamma={:.6f}, tau={:.2f}s, spread_scale={:.3f}, sigma={:.5f}".format(
                        result.gamma,
                        result.tau,
                        result.spread_scale,
                        result.sigma,
                    )
                )
        finally:
            await repo.close()

    asyncio.run(_run())


if __name__ == "__main__":
    app()
