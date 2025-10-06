"""Wire the Avellaneda–Stoikov strategy to the paper engine."""
from __future__ import annotations

import asyncio
import logging
import sys
from collections import deque
from contextlib import suppress
from datetime import datetime, timezone
from pathlib import Path
import signal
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

ROOT = Path(__file__).resolve().parents[1]
SRC_PATH = ROOT / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))


import typer

from accounting.reporting import MultiSessionAccounting
from analytics import KPIAggregator
from core.config import AppConfig, Settings, get_app_config
from core.run import RunManager
from core.eventbus import EventBus
from core.types import MarketDataEvent, OrderSide
from data.binance.ws_stream import BinanceWebSocketStream
from data.storage.repo import MarketDataRepository
from data.storage.sinks import TradingSink
from replay.replayer import MarketDataReplayer
from simulator.l1_engine import L1Engine
from simulator.l2_engine import L2Engine
from simulator.rules import PaperRules
from calibration.as_autocal import ASAutoCalibrator
import importlib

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
        help="Speed factor for replay mode (ignored when streaming).",
    ),
    autocal_interval: int = typer.Option(
        0,
        "--autocal-interval",
        help="Run auto-calibration every N seconds (disabled when 0).",
    ),
    autocal_window: int = typer.Option(3600, help="Window (seconds) for auto-calibration inputs."),
    autocal_fill_target: float = typer.Option(0.3, help="Target fill ratio at best quote."),
    autocal_ticks_target: float = typer.Option(3.0, help="Target mid shift (in ticks) at Qmax."),
) -> None:
    """Run the strategy, ingest source, and paper engine concurrently."""

    async def _run() -> None:
        app_cfg = get_app_config()
        effective_symbol = symbol or app_cfg.primary_symbol
        settings = Settings.load(venue, symbol=effective_symbol)
        bus: EventBus[MarketDataEvent] = EventBus()
        rules = PaperRules.from_settings(settings, symbol=effective_symbol)
        repo = MarketDataRepository(settings=settings)

        strategy_config_path = ROOT / "configs" / "strategy" / "as.yml"
        strat_cfg = load_strategy_config(strategy_config_path)
        strat_cfg.setdefault("quote", {})["symbol_meta"] = settings.symbol_meta
        if "refresh_ms" not in strat_cfg:
            strat_cfg["refresh_ms"] = 100

        autocal_cfg = strat_cfg.get("autocal", {}) if isinstance(strat_cfg.get("autocal"), dict) else {}
        effective_autocal_interval = autocal_interval
        effective_autocal_window = autocal_window
        effective_autocal_fill_target = autocal_fill_target
        effective_autocal_ticks_target = autocal_ticks_target
        if effective_autocal_interval <= 0 and autocal_cfg.get("enable"):
            effective_autocal_interval = int(autocal_cfg.get("interval_s", 900))
            effective_autocal_window = int(autocal_cfg.get("window_s", effective_autocal_window))
            effective_autocal_fill_target = float(autocal_cfg.get("fill_ratio_target", effective_autocal_fill_target))
            effective_autocal_ticks_target = float(autocal_cfg.get("ticks_target", effective_autocal_ticks_target))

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
        symbol_meta = settings.symbol_meta or {}
        run_manager.update_stats(tick_size=symbol_meta.get("tick_size"), hazard_mode=app_cfg.hazard_mode)

        TradingSink(repo=repo, bus=bus, run_id=run_manager.run_id)

        ws_stream: BinanceWebSocketStream | None = None
        replayer: MarketDataReplayer | None = None
        replay_task: asyncio.Task[None] | None = None

        if stream:
            ws_stream = BinanceWebSocketStream(settings=settings, symbols=[effective_symbol], bus=bus, repo=repo)
        else:
            from_dt = _parse_iso8601(from_ts)
            to_dt = _parse_iso8601(to_ts)
            update_data: dict[str, object] = {"symbols": [effective_symbol], "replay_speed": replay_speed}
            if from_dt is not None:
                update_data["replay_from"] = from_dt
            if to_dt is not None:
                update_data["replay_to"] = to_dt
            app_cfg: AppConfig = settings.app.model_copy(update=update_data)
            replayer = MarketDataReplayer(settings=settings, repo=repo, bus=bus, config=app_cfg)
            run_manager.update_stats(
                replay={"from": from_dt, "to": to_dt, "speed": replay_speed}
            )

        engine_cls = L2Engine if rules.fill_mode.upper() == "L2" else L1Engine
        engine = engine_cls(settings=settings, bus=bus, rules=rules, symbol=effective_symbol)
        controller = AvellanedaStoikovV1(
            settings=settings,
            rules=rules,
            bus=bus,
            repo=repo,
            config=strat_cfg,
            run_id=run_manager.run_id,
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
        if effective_autocal_interval > 0:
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
            def render() -> list[str]:
                snapshot = accounting.snapshot()
                total = snapshot.total
                total_bps = "-" if total.bps is None else f"{total.bps:+.2f}"
                total_bps_net = "-" if total.bps_net is None else f"{total.bps_net:+.2f}"
                rows: list[str] = []

                if RICH_AVAILABLE and charm_console is not None and Table is not None and Panel is not None:
                    summary = Table.grid(expand=False, padding=(0, 2))
                    summary.add_column(style="charm.label", justify="right")
                    summary.add_column(style="charm.value", justify="left")
                    summary.add_row("PnL (net)", f"{total.total_pnl:+.2f}")
                    summary.add_row("Realized", f"{total.cash:+.2f}")
                    summary.add_row("Unrealized", f"{total.unrealised_pnl:+.2f}")
                    summary.add_row("Fees", f"{total.fees_paid:.2f}")
                    summary.add_row("Fills", str(snapshot.fills_total))
                    summary.add_row("Bps", total_bps)
                    summary.add_row("Bps net", total_bps_net)

                    renderables = [
                        Panel(
                            summary,
                            title=Text("Session Metrics", style="charm.subtitle") if Text is not None else "Session Metrics",
                            border_style="charm.border",
                            box=box.ROUNDED if box is not None else None,
                        )
                    ]

                    if snapshot.per_symbol:
                        symbol_table = Table(
                            show_header=True,
                            header_style="charm.label",
                            style="charm.value",
                            box=box.SIMPLE_HEAVY if box is not None else None,
                            border_style="charm.border",
                        )
                        symbol_table.add_column("Symbol", justify="left")
                        symbol_table.add_column("Position", justify="right")
                        symbol_table.add_column("Mid", justify="right")
                        symbol_table.add_column("Cash", justify="right")
                        symbol_table.add_column("Fees", justify="right")
                        symbol_table.add_column("Unrealized", justify="right")
                        symbol_table.add_column("Total", justify="right")
                        symbol_table.add_column("Bps", justify="right")
                        symbol_table.add_column("Bps net", justify="right")
                        symbol_table.add_column("Fills", justify="right")

                        for row in snapshot.per_symbol:
                            mid_str = "-" if row.last_mid is None else f"{row.last_mid:.2f}"
                            bps_str = "-" if row.bps is None else f"{row.bps:+.2f}"
                            bps_net_str = "-" if row.bps_net is None else f"{row.bps_net:+.2f}"
                            symbol_table.add_row(
                                row.symbol,
                                f"{row.position:+.4f}",
                                mid_str,
                                f"{row.cash:+.2f}",
                                f"{row.fees_paid:.2f}",
                                f"{row.unrealised_pnl:+.2f}",
                                f"{row.total_pnl:+.2f}",
                                bps_str,
                                bps_net_str,
                                str(row.fills),
                            )

                        renderables.append(
                            Panel(
                                symbol_table,
                                title=Text("Symbols", style="charm.subtitle") if Text is not None else "Symbols",
                                border_style="charm.border",
                                box=box.ROUNDED if box is not None else None,
                            )
                        )

                    with charm_console.capture() as capture:
                        for renderable in renderables:
                            charm_console.print(renderable)
                    captured = capture.get().rstrip("\n")
                    if captured:
                        rows.extend(captured.split("\n"))
                else:
                    rows.append(
                        (
                            f"PnL(net) {total.total_pnl:+.2f}   Real:{total.cash:+.2f}   "
                            f"Unrl:{total.unrealised_pnl:+.2f}   Fees:{total.fees_paid:.2f}   "
                            f"Fills:{snapshot.fills_total}   Bps:{total_bps}   BpsNet:{total_bps_net}"
                        )
                    )
                    if snapshot.per_symbol:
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
                        top_border = "┌" + "┬".join("─" * w for w in widths) + "┐"
                        header_line = "│" + "│".join(
                            f"{headers[i]:^{widths[i]}}" for i in range(len(headers))
                        ) + "│"
                        mid_border = "├" + "┼".join("─" * w for w in widths) + "┤"
                        bottom_border = "└" + "┴".join("─" * w for w in widths) + "┘"
                        rows.append(top_border)
                        rows.append(header_line)
                        rows.append(mid_border)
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
                            rows.append("│" + "│".join(cols) + "│")
                        rows.append(bottom_border)

                rows.extend(["", "", "Logs:"])
                rows.extend(list(log_buffer))
                return rows

            prev_lines = 0
            prev_width = 0
            SAVE_POS = "\0337"
            RESTORE_POS = "\0338"
            CLEAR_TO_END = "\033[J"

            def emit(lines: list[str], *, first: bool) -> tuple[int, int]:
                nonlocal prev_lines, prev_width
                if not lines:
                    return prev_lines, prev_width
                width = max((len(line) for line in lines), default=0)
                width = max(width, prev_width)
                if first:
                    sys.stdout.write(SAVE_POS)
                else:
                    sys.stdout.write(RESTORE_POS)
                    sys.stdout.write(CLEAR_TO_END)

                for line in lines:
                    sys.stdout.write(line.ljust(width) + "\n")

                sys.stdout.flush()
                prev_lines = len(lines)
                prev_width = width
                return prev_lines, prev_width

            initial_lines = render()
            prev_lines, prev_width = emit(initial_lines, first=True)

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
                new_lines = render()
                prev_lines, prev_width = emit(new_lines, first=False)

        typer.echo()

        tasks: list[asyncio.Task[None]] = [
            asyncio.create_task(engine.run(), name="paper_engine"),
            asyncio.create_task(controller.run(), name="strategy"),
            asyncio.create_task(_pnl_printer(), name="pnl_printer"),
        ]
        if autocal_task is not None:
            tasks.append(autocal_task)

        if ws_stream is not None:
            tasks.append(asyncio.create_task(ws_stream.run(), name="binance_stream"))
        elif replayer is not None:
            replay_task = asyncio.create_task(replayer.run(), name="replay")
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
            def _on_replay_done(_task: asyncio.Task[None]) -> None:
                if not stop_event.is_set():
                    stop_reason["value"] = "replay_complete"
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

        errors = [exc for exc in results if isinstance(exc, Exception) and not isinstance(exc, asyncio.CancelledError)]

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
        hazard_cfg = strat_cfg.get("hazard", {}) if isinstance(strat_cfg.get("hazard"), dict) else {}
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
        output_dir = ROOT / "logs" / "kpi" / f"{start_label}__{symbol_upper}__{mode}__{run_manager.run_id}"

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
        )

        summary = None
        try:
            summary = await aggregator.compute(output_dir)
        finally:
            await repo.close()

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
