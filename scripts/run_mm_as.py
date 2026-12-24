"""Wire the Avellaneda–Stoikov strategy to the paper engine."""

from __future__ import annotations

import asyncio
import logging
import os
import signal
import sys
from collections import deque
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
from typing import Optional

try:
    from rich import box
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
    from rich.theme import Theme

    RICH_AVAILABLE = True
except ImportError:  # pragma: no cover - optional dependency
    Console = None  # type: ignore[assignment]
    Table = None  # type: ignore[assignment]
    Panel = None  # type: ignore[assignment]
    Text = None  # type: ignore[assignment]
    Theme = None  # type: ignore[assignment]
    box = None  # type: ignore[assignment]
    RICH_AVAILABLE = False


import importlib

import typer

from accounting.reporting import MultiSessionAccounting
from analytics import KPIAggregator
from calibration.as_autocal import ASAutoCalibrator
from core.clock import Clock, LiveClock, ReplayClock
from core.config import AppConfig, Settings, get_app_config
from core.eventbus import EventBus
from core.run import RunManager
from core.types import MarketMessage, OrderSide
from data.binance.ws_stream import BinanceWebSocketStream
from data.storage.repo import MarketDataRepository
from data.storage.sinks import TradingSink
from replay.replayer import MarketDataReplayer
from simulator.l1_engine import L1Engine
from simulator.l2_engine import L2Engine
from simulator.rules import PaperRules

ROOT = Path(__file__).resolve().parents[1]
_as_module = importlib.import_module("strategy.as.controller")
AvellanedaStoikovV1 = getattr(_as_module, "AvellanedaStoikovV1")
load_strategy_config = getattr(_as_module, "load_strategy_config")

app = typer.Typer(help="Run the AS strategy loop with the paper engine.")

if RICH_AVAILABLE:
    CHARM_THEME = Theme(
        {
            "charm.title": "bold green",
            "charm.subtitle": "green",
            "charm.label": "#a0a0a0",
            "charm.value": "white",
            "charm.hint": "#6e6e6e",
            "charm.info": "green",
            "charm.success": "bold green",
            "charm.warn": "yellow",
            "charm.error": "bold red",
            "charm.border": "#3b7f59",
        }
    )
    charm_console = Console(theme=CHARM_THEME, highlight=False, soft_wrap=True)
else:
    CHARM_THEME = None
    charm_console = None


def _parse_iso8601(value: str | None) -> Optional[datetime]:
    if value in (None, ""):
        return None
    text = value.strip()
    if not text:
        return None
    if text.endswith("Z"):
        text = text[:-1] + "+00:00"
    try:
        return datetime.fromisoformat(text)
    except ValueError as exc:  # pragma: no cover - CLI validation guard
        raise typer.BadParameter(f"Invalid ISO timestamp: {value}") from exc


@app.command()
def main(
    symbol: str | None = typer.Option(
        None,
        "--symbol",
        help="Trading symbol (defaults to primary symbol from configuration)",
    ),
    venue: str = typer.Option("binance_spot", help="Venue key from configs"),
    pnl_interval: int = typer.Option(10, help="Seconds between PnL prints"),
    stream: bool = typer.Option(
        True,
        "--stream/--no-stream",
        help="Attach live Binance websocket (disable when replaying from storage).",
    ),
    from_ts: str | None = typer.Option(
        None,
        "--from-ts",
        help="ISO start timestamp for replay mode (requires --no-stream).",
    ),
    to_ts: str | None = typer.Option(
        None,
        "--to-ts",
        help="ISO end timestamp for replay mode (requires --no-stream).",
    ),
    replay_speed: float = typer.Option(
        1.0,
        "--replay-speed",
        help="Speed factor for replay mode (ignored when streaming or DETERMINISTIC=1).",
    ),
    autocal_interval: int = typer.Option(
        0,
        "--autocal-interval",
        help="Run auto-calibration every N seconds (disabled when 0).",
    ),
    autocal_window: int = typer.Option(3600, help="Window (seconds) for auto-calibration inputs."),
    autocal_fill_target: float = typer.Option(0.3, help="Target fill ratio at best quote."),
    autocal_ticks_target: float | None = typer.Option(
        None, help="Shift in ticks at Qmax (default: autocal.ticks_target in as.yml)."
    ),
) -> None:
    """Run the strategy, ingest source, and paper engine concurrently."""

    async def _run() -> None:
        app_cfg = get_app_config()
        effective_symbol = symbol or app_cfg.primary_symbol
        settings = Settings.load(venue, symbol=effective_symbol)
        db_enabled = settings.database_enabled
        if not db_enabled and not stream:
            raise typer.BadParameter(
                "Replay mode (--no-stream) requires database persistence (enable db_enabled)."
            )
        bus: EventBus[MarketMessage] = EventBus()
        rules = PaperRules.from_settings(settings, symbol=effective_symbol)
        repo: MarketDataRepository | None = None
        if db_enabled:
            repo = MarketDataRepository(settings=settings)
        else:
            typer.secho(
                "Database disabled: running without persistence or KPI exports.", fg="yellow"
            )

        strategy_config_path = ROOT / "configs" / "strategy" / "as.yml"
        strat_cfg = load_strategy_config(strategy_config_path)
        strat_cfg.setdefault("quote", {})["symbol_meta"] = settings.symbol_meta
        if "refresh_ms" not in strat_cfg:
            strat_cfg["refresh_ms"] = 100

        autocal_cfg = strat_cfg.setdefault("autocal", {})
        if autocal_ticks_target is not None:
            # The strategy turns the target into a risk aversion, so it must read the same one.
            autocal_cfg["ticks_target"] = autocal_ticks_target
        effective_autocal_interval = autocal_interval
        effective_autocal_window = autocal_window
        effective_autocal_fill_target = autocal_fill_target
        effective_autocal_ticks_target = float(autocal_cfg.get("ticks_target", 3.0))
        if effective_autocal_interval <= 0 and autocal_cfg.get("enable"):
            effective_autocal_interval = int(autocal_cfg.get("interval_s", 900))
            effective_autocal_window = int(autocal_cfg.get("window_s", effective_autocal_window))
            effective_autocal_fill_target = float(
                autocal_cfg.get("fill_ratio_target", effective_autocal_fill_target)
            )

        mode = "live" if stream else "replay"
        run_manager = RunManager(
            repo=repo,
            settings=settings,
            app_config=app_cfg,
            symbol=effective_symbol,
            mode=mode,
            strategy_config=strat_cfg,
        )
        await run_manager.register()
        TradingSink(repo=repo, bus=bus, run_id=run_manager.run_id)

        ws_stream: BinanceWebSocketStream | None = None
        replayer: MarketDataReplayer | None = None
        replay_task: asyncio.Task[None] | None = None
        replay_clock: ReplayClock | None = None
        clock: Clock = LiveClock()

        if stream:
            ws_stream = BinanceWebSocketStream(
                settings=settings, symbols=[effective_symbol], bus=bus, repo=repo
            )
            await ws_stream.load_symbol_filters()
        else:
            clock = replay_clock = ReplayClock()
            from_dt = _parse_iso8601(from_ts)
            to_dt = _parse_iso8601(to_ts)
            update_data: dict[str, object] = {
                "symbols": [effective_symbol],
                "replay_speed": replay_speed,
            }
            if from_dt is not None:
                update_data["replay_from"] = from_dt
            if to_dt is not None:
                update_data["replay_to"] = to_dt
            app_cfg: AppConfig = settings.app.model_copy(update=update_data)
            # run_manager has already registered this session.
            replayer = MarketDataReplayer(
                settings=settings,
                repo=repo,
                bus=bus,
                config=app_cfg,
                register_run=False,
                clock=replay_clock,
            )
            run_manager.update_stats(replay={"from": from_dt, "to": to_dt, "speed": replay_speed})
        run_manager.update_stats(
            tick_size=settings.symbol_meta.get("tick_size"), hazard_mode=app_cfg.hazard_mode
        )

        engine_cls = L2Engine if rules.fill_mode.upper() == "L2" else L1Engine
        engine = engine_cls(
            settings=settings, bus=bus, rules=rules, symbol=effective_symbol, clock=clock
        )
        controller = AvellanedaStoikovV1(
            settings=settings,
            rules=rules,
            bus=bus,
            repo=repo,
            config=strat_cfg,
            run_id=run_manager.run_id,
            clock=clock,
        )

        loop = asyncio.get_running_loop()
        log_buffer: deque[str] = deque(maxlen=50)
        update_event = asyncio.Event()

        def _append_log(message: str) -> None:
            if loop.is_closed():
                return

            timestamp = datetime.now().strftime("%H:%M:%S")
            entry = f"[{timestamp}] {message}"

            def _do_append() -> None:
                log_buffer.append(entry)
                update_event.set()

            loop.call_soon_threadsafe(_do_append)

        class _BufferLogHandler(logging.Handler):
            def emit(self, record: logging.LogRecord) -> None:
                msg = self.format(record)
                _append_log(msg)

        log_handler = _BufferLogHandler()
        log_handler.setLevel(logging.INFO)
        log_handler.setFormatter(logging.Formatter("%(message)s"))
        session_logger = logging.getLogger("mm_session")
        session_logger.handlers.clear()
        session_logger.addHandler(log_handler)
        session_logger.setLevel(logging.INFO)
        session_logger.propagate = False

        GREEN_DOT = "\033[32m●\033[0m"
        RED_DOT = "\033[31m●\033[0m"

        session_logger.info(f"Session started for {effective_symbol}")

        autocal_task: asyncio.Task[None] | None = None
        # Calibration reads the latest market and stores parameters for live sessions.
        if effective_autocal_interval > 0 and repo is not None and stream:
            calibrator = ASAutoCalibrator(
                repo=repo,
                symbol=effective_symbol,
                strategy_config=strat_cfg,
                window_seconds=effective_autocal_window,
                fill_ratio_target=effective_autocal_fill_target,
                ticks_target=effective_autocal_ticks_target,
            )

            async def _autocal_loop() -> None:
                while True:
                    result = await calibrator.run()
                    if result is not None:
                        session_logger.info(
                            "[autocal] gamma={:.6f}, tau={:.2f}s, spread_scale={:.3f}, sigma={:.5f}".format(
                                result.gamma,
                                result.tau,
                                result.spread_scale,
                                result.sigma,
                            )
                        )
                    await asyncio.sleep(max(effective_autocal_interval, 1))

            autocal_task = asyncio.create_task(_autocal_loop(), name="autocal")
        elif effective_autocal_interval > 0 and repo is None:
            typer.secho("Auto-calibration skipped: database disabled.", fg="yellow")

        accounting = MultiSessionAccounting(
            mark_mode=rules.mark_mode, seed_symbols=(effective_symbol,)
        )
        bus.subscribe("market_data", accounting.on_market_data)
        bus.subscribe("fills", accounting.on_fill)

        async def _log_fill(fill):
            dot = GREEN_DOT if fill.side is OrderSide.BUY else RED_DOT
            liquidity = (fill.liquidity or "").upper()
            session_logger.info(
                f"{dot} Fill {fill.quantity:.4f} {fill.symbol} @ {fill.price:.2f} ({liquidity})"
            )

        bus.subscribe("fills", _log_fill)

        async def _pnl_printer() -> None:
            force_tty = os.environ.get("MM_FORCE_TTY", "").strip().lower() in {
                "1",
                "true",
                "yes",
                "on",
            }
            use_live_display = sys.stdout.isatty() or force_tty
            prev_summary: str | None = None
            prev_table_sig: str | None = None
            prev_logs_len = 0

            def render() -> tuple[str, list[str], list[str]]:
                snapshot = accounting.snapshot()
                total = snapshot.total
                total_bps = "-" if total.bps is None else f"{total.bps:+.2f}"
                total_bps_net = "-" if total.bps_net is None else f"{total.bps_net:+.2f}"
                summary = (
                    f"PnL(net) {total.total_pnl:+.2f}   Real:{total.cash:+.2f}   "
                    f"Unrl:{total.unrealised_pnl:+.2f}   Fees:{total.fees_paid:.2f}   "
                    f"Fills:{snapshot.fills_total}   Bps:{total_bps}   BpsNet:{total_bps_net}"
                )

                headers = [
                    "Symbol",
                    "Pos",
                    "Mid",
                    "Cash",
                    "Fees",
                    "Unrl",
                    "Total",
                    "Bps",
                    "BpsNet",
                    "Fills",
                ]
                widths = [12, 12, 12, 14, 10, 12, 12, 10, 10, 8]
                table_lines: list[str] = []
                table_lines.append("┌" + "┬".join("─" * w for w in widths) + "┐")
                table_lines.append(
                    "│" + "│".join(f"{headers[i]:^{widths[i]}}" for i in range(len(headers))) + "│"
                )
                table_lines.append("├" + "┼".join("─" * w for w in widths) + "┤")
                for row in snapshot.per_symbol:
                    mid_str = "-" if row.last_mid is None else f"{row.last_mid:.2f}"
                    cols = [
                        f"{row.symbol:<{widths[0]}}",
                        f"{row.position:+{widths[1]}.4f}",
                        f"{mid_str:>{widths[2]}}",
                        f"{row.cash:+{widths[3]}.2f}",
                        f"{row.fees_paid:>{widths[4]}.2f}",
                        f"{row.unrealised_pnl:+{widths[5]}.2f}",
                        f"{row.total_pnl:+{widths[6]}.2f}",
                        (
                            f"{row.bps:+{widths[7]}.2f}"
                            if row.bps is not None
                            else f"{'-':>{widths[7]}}"
                        ),
                        (
                            f"{row.bps_net:+{widths[8]}.2f}"
                            if row.bps_net is not None
                            else f"{'-':>{widths[8]}}"
                        ),
                        f"{row.fills:>{widths[9]}}",
                    ]
                    table_lines.append("│" + "│".join(cols) + "│")
                table_lines.append("└" + "┴".join("─" * w for w in widths) + "┘")

                logs = list(log_buffer)
                return summary, table_lines, logs

            clear_prefix = "\033[2J\033[H" if use_live_display else ""

            def emit(summary: str, table_lines: list[str], logs: list[str]) -> None:
                nonlocal prev_summary, prev_table_sig, prev_logs_len
                if use_live_display:
                    if clear_prefix:
                        sys.stdout.write(clear_prefix)
                    lines = [summary, "", *table_lines, "", "Logs:", *logs]
                    sys.stdout.write("\n".join(lines))
                    sys.stdout.write("\n")
                    sys.stdout.flush()
                else:
                    table_sig = "\n".join(table_lines)
                    if summary != prev_summary or table_sig != prev_table_sig:
                        sys.stdout.write(summary + "\n\n")
                        sys.stdout.write(table_sig + "\n\n")
                        prev_summary = summary
                        prev_table_sig = table_sig
                    if len(logs) > prev_logs_len:
                        for line in logs[prev_logs_len:]:
                            sys.stdout.write(line + "\n")
                        prev_logs_len = len(logs)
                    sys.stdout.flush()

            summary, table_lines, logs = render()
            emit(summary, table_lines, logs)
            update_event.clear()

            while True:
                sleep_task = asyncio.create_task(asyncio.sleep(pnl_interval))
                event_task = asyncio.create_task(update_event.wait())
                done, pending = await asyncio.wait(
                    {sleep_task, event_task}, return_when=asyncio.FIRST_COMPLETED
                )
                for task in pending:
                    task.cancel()
                    with suppress(asyncio.CancelledError):
                        await task
                if event_task in done:
                    update_event.clear()
                summary, table_lines, logs = render()
                emit(summary, table_lines, logs)

        typer.echo()

        tasks: list[asyncio.Task[None]] = [
            asyncio.create_task(_pnl_printer(), name="pnl_printer"),
        ]
        if stream:
            tasks.append(asyncio.create_task(engine.run(), name="paper_engine"))
            tasks.append(asyncio.create_task(controller.run(), name="strategy"))
        if autocal_task is not None:
            tasks.append(autocal_task)

        if ws_stream is not None:
            tasks.append(asyncio.create_task(ws_stream.run(), name="binance_stream"))
        elif replayer is not None:

            async def _replay() -> None:
                # Both return once prepared. The replayer then drives them through the clock.
                await engine.run()
                await controller.run()
                await replayer.run()

            replay_task = asyncio.create_task(_replay(), name="replay")
            tasks.append(replay_task)

        stop_event = asyncio.Event()
        stop_reason: dict[str, str] = {"value": "completed"}
        loop = asyncio.get_running_loop()
        registered_signals: list[signal.Signals] = []

        def _make_signal_handler(sig_name: str):
            def _handler() -> None:
                if not stop_event.is_set():
                    stop_reason["value"] = sig_name
                    stop_event.set()

            return _handler

        for sig in (signal.SIGINT, signal.SIGTERM):
            try:
                loop.add_signal_handler(sig, _make_signal_handler(sig.name))
            except (NotImplementedError, RuntimeError):  # pragma: no cover - platform guard
                continue
            else:
                registered_signals.append(sig)

        if replay_task is not None:

            def _on_replay_done(task: asyncio.Task[None]) -> None:
                if not stop_event.is_set():
                    failed = task.cancelled() or task.exception() is not None
                    stop_reason["value"] = "task_error" if failed else "replay_complete"
                    stop_event.set()

            replay_task.add_done_callback(_on_replay_done)

        async def _watch_tasks() -> None:
            done, _ = await asyncio.wait(tasks, return_when=asyncio.FIRST_EXCEPTION)
            for task in done:
                if task.cancelled():
                    continue
                exc = task.exception()
                if exc is not None and not stop_event.is_set():
                    stop_reason["value"] = "task_error"
                    stop_event.set()
                    break

        watcher = asyncio.create_task(_watch_tasks(), name="task_watcher")

        results: list[object] = []
        try:
            await stop_event.wait()
        finally:
            for sig in registered_signals:
                try:
                    loop.remove_signal_handler(sig)
                except RuntimeError:  # pragma: no cover - event loop closing
                    pass
            watcher.cancel()
            await asyncio.gather(watcher, return_exceptions=True)
            for task in tasks:
                task.cancel()
            results = await asyncio.gather(*tasks, return_exceptions=True)

        errors = [
            exc
            for exc in results
            if isinstance(exc, Exception) and not isinstance(exc, asyncio.CancelledError)
        ]

        if ws_stream is not None:
            await ws_stream.stop()

        try:
            await controller.shutdown()
        except Exception as exc:
            errors.append(exc)

        engine_metrics: dict[str, object] = {}
        if hasattr(engine, "metrics_snapshot"):
            try:
                engine_metrics = engine.metrics_snapshot()
            except Exception:  # pragma: no cover - defensive metrics collection
                engine_metrics = {}

        controller_metrics = controller.metrics_snapshot()
        runtime_stats: dict[str, object] = {}
        runtime_stats.update(controller_metrics)
        hazard_cfg = (
            strat_cfg.get("hazard", {}) if isinstance(strat_cfg.get("hazard"), dict) else {}
        )
        hazard_kpi_enabled = bool(hazard_cfg.get("kpi_enabled", True))
        if engine_metrics:
            runtime_stats.update({k: v for k, v in engine_metrics.items() if k != "hazard"})
            if "hazard" in engine_metrics and hazard_kpi_enabled:
                runtime_stats["hazard"] = engine_metrics["hazard"]

        if errors:
            runtime_stats.setdefault("issues", []).extend(str(err) for err in errors)

        run_manager.update_stats(**runtime_stats)
        run_manager.update_stats(stop_reason=stop_reason["value"])
        await run_manager.complete()

        quote_cfg = strat_cfg.get("quote", {}) if isinstance(strat_cfg.get("quote"), dict) else {}
        risk_cfg = strat_cfg.get("risk", {}) if isinstance(strat_cfg.get("risk"), dict) else {}
        qmax = float(risk_cfg.get("qmax", 0.0))
        ttl_ms = float(quote_cfg.get("ttl_ms", 0.0))
        refresh_ms_cfg = strat_cfg.get("refresh_ms", quote_cfg.get("refresh_ms", 0))
        refresh_ms = int(refresh_ms_cfg)
        min_spread_ticks = int(quote_cfg.get("min_spread_ticks", 0))
        max_spread_ticks = int(quote_cfg.get("max_spread_ticks", 0))

        start_label = run_manager.started_at.astimezone(timezone.utc).strftime("%Y-%m-%d_%H-%M-%S")
        symbol_upper = effective_symbol.upper()
        output_dir = (
            ROOT / "logs" / "kpi" / f"{start_label}__{symbol_upper}__{mode}__{run_manager.run_id}"
        )

        market_window = None
        if replay_clock is not None and replay_clock.started_at is not None:
            market_window = (replay_clock.started_at, replay_clock.now())

        summary = None
        if repo is not None:
            aggregator = KPIAggregator(
                repo=repo,
                run_uuid=run_manager.run_id,
                symbol=symbol_upper,
                venue=settings.venue_key,
                mode=mode,
                started_at=run_manager.started_at,
                ended_at=run_manager.ended_at or datetime.now(timezone.utc),
                deterministic=run_manager.deterministic,
                global_seed=run_manager.global_seed,
                hazard_mode=run_manager.hazard_mode,
                config=strat_cfg,
                qmax=qmax,
                ttl_ms=ttl_ms,
                refresh_ms=refresh_ms,
                min_spread_ticks=min_spread_ticks,
                max_spread_ticks=max_spread_ticks,
                runtime_stats=run_manager.runtime_stats,
                market_window=market_window,
            )

            try:
                summary = await aggregator.compute(output_dir)
            finally:
                await repo.close()
        else:
            typer.secho("Skipped KPI aggregation because database is disabled.", fg="yellow")

        if summary is not None:
            for line in summary.console_lines:
                typer.echo(line)

        if errors:
            typer.echo(f"Encountered {len(errors)} task error(s) during run shutdown:", err=True)
            for err in errors:
                typer.echo(f" - {err}", err=True)

    try:
        asyncio.run(_run())
    except KeyboardInterrupt:
        typer.echo("Run interrupted by user.")


if __name__ == "__main__":
    app()
