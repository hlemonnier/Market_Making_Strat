"""Offline calibration pipeline for the hazard queue model."""

from __future__ import annotations

import asyncio
from dataclasses import replace
from datetime import datetime
from typing import Dict

import typer

from calibration.dataset_builder import HazardDatasetBuilder
from calibration.hazard_eval import HazardEvaluator, compare_models
from calibration.hazard_fit import HazardFitter
from core.config import Settings
from data.storage.repo import MarketDataRepository
from data.storage.repo_hazard import HazardPersistence

app = typer.Typer(help="Offline calibration for the hazard queue model")

SIZE_PRESETS: Dict[str, Dict[str, float]] = {
    "default": {"small": 0.2, "mid": 0.5},
    "small": {"small": 0.2},
    "mid": {"mid": 0.5},
}


def _parse_datetime(value: str | None) -> datetime | None:
    if value in (None, ""):
        return None
    text = value.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    return datetime.fromisoformat(text)


async def run_pipeline(
    *,
    settings: Settings,
    repo: MarketDataRepository,
    persistence: HazardPersistence,
    symbol: str,
    start: datetime,
    end: datetime,
    dt_ms: int,
    deltas: tuple[int, ...],
    size_profiles: dict[str, float],
    mode: str,
    notes: str | None = None,
    validation_share: float = 0.3,
) -> None:
    hazard_cfg = settings.paper.get("hazard", {})
    rho_min = float(hazard_cfg.get("rho_min", 1e-6))
    rho_max = float(hazard_cfg.get("rho_max", 1e3))

    builder = HazardDatasetBuilder(
        settings=settings,
        repo=repo,
        dt_ms=dt_ms,
        deltas=deltas,
        size_profiles=size_profiles,
    )
    dataset = await builder.build(symbol, start=start, end=end)
    if not dataset.samples:
        typer.echo("Dataset empty; nothing to do")
        return

    fitter = HazardFitter(rho_min=rho_min, rho_max=rho_max)
    if mode == "fit":
        # Fit on the first part of the window and judge the result on the rest.
        cut = start + (end - start) * (1.0 - validation_share)
        training = replace(dataset, samples=[s for s in dataset.samples if s.ts < cut])
        validation = replace(dataset, samples=[s for s in dataset.samples if s.ts >= cut])
        if not training.samples or not validation.samples:
            typer.echo("Fit not stored: the window is too short to validate it.")
            raise typer.Exit(code=1)
        result = fitter.fit(training)
        comparison = compare_models(
            result,
            training=training,
            validation=validation,
            hazard_config=hazard_cfg,
            tick_size=builder.tick_size,
        )
        for line in comparison.lines():
            typer.echo(line)
        if not comparison.fit_wins:
            typer.echo("Fit not stored: it does not beat the other models on unseen data.")
            raise typer.Exit(code=1)
        result.metadata.update(
            validated=1.0,
            validation_time_error_s=comparison.time_error_s["fit"],
            validation_fill_brier=comparison.fill_brier["fit"],
        )
        fit_id = await persistence.insert_fit(
            symbol=symbol,
            fit=result,
            dataset_start=training.samples[0].ts,
            dataset_end=training.samples[-1].ts,
            notes=notes,
        )
        typer.echo(f"Stored hazard fit #{fit_id} for {symbol}")
        return

    if mode in {"eval", "report"}:
        fit = await persistence.latest_fit(symbol)
        if fit is None:
            typer.echo("No existing fit found; run with --mode fit first")
            return
        evaluator = HazardEvaluator(fit)
        report = evaluator.evaluate(dataset)
        if mode == "eval":
            eval_id = await persistence.insert_eval(
                symbol=symbol,
                fit_id=None,
                report=report,
                dataset_start=dataset.samples[0].ts,
                dataset_end=dataset.samples[-1].ts,
                notes=notes,
            )
            typer.echo(f"Stored hazard evaluation #{eval_id} for {symbol}")
        else:
            typer.echo("Hazard evaluation report:")
            typer.echo(f"  TTF MAE: {report.ttf_mae_ms:.1f} ms")
            typer.echo(f"  TTF MAPE: {report.ttf_mape:.2%}")
            for horizon, value in report.fill_ratio_mae.items():
                typer.echo(f"  Fill ratio MAE @ {horizon:.1f}s: {value:.3f}")
            typer.echo(f"  Monotonic total rho: {report.monotonic_total}")
            typer.echo(f"  Monotonic fill error: {report.monotonic_fill}")


@app.command()
def main(
    symbol: str = typer.Option(..., help="Trading symbol"),
    mode: str = typer.Option(
        "fit", help="Pipeline mode", case_sensitive=False, rich_help_panel="Modes"
    ),
    start: str = typer.Option(..., "--from", help="Start time ISO8601 (UTC)"),
    end: str = typer.Option(..., "--to", help="End time ISO8601 (UTC)"),
    dt_ms: int = typer.Option(None, help="Sampling window in milliseconds"),
    deltas: str = typer.Option("0,1,2,3", help="Comma-separated tick deltas"),
    size_set: str = typer.Option("default", help="Size profile preset (default/small/mid)"),
    notes: str | None = typer.Option(None, help="Optional notes stored with artefacts"),
    validation_share: float = typer.Option(
        0.3, min=0.05, max=0.9, help="Last part of the window, kept to validate a fit"
    ),
) -> None:
    symbol = symbol.upper()
    start_ts = _parse_datetime(start)
    end_ts = _parse_datetime(end)
    if start_ts is None or end_ts is None:
        raise typer.BadParameter("--from/--to must be valid ISO timestamps")

    deltas_tuple = tuple(int(item.strip()) for item in deltas.split(",") if item.strip())
    if not deltas_tuple:
        raise typer.BadParameter("At least one delta required")

    size_profiles = SIZE_PRESETS.get(size_set.lower())
    if size_profiles is None:
        raise typer.BadParameter("Unknown size preset")

    settings = Settings.load("binance_spot", symbol=symbol)
    sampling = dt_ms or settings.paper.get("engine", {}).get("dt_ms", 50)

    repo = MarketDataRepository(settings=settings)
    persistence = HazardPersistence(repo.engine)

    async def _async_main() -> None:
        try:
            await run_pipeline(
                settings=settings,
                repo=repo,
                persistence=persistence,
                symbol=symbol,
                start=start_ts,
                end=end_ts,
                dt_ms=int(sampling),
                deltas=deltas_tuple,
                size_profiles=dict(size_profiles),
                mode=mode.lower(),
                notes=notes,
                validation_share=validation_share,
            )
        finally:
            # Connections belong to this event loop and must be closed in it.
            await repo.engine.dispose()

    asyncio.run(_async_main())


if __name__ == "__main__":
    app()
