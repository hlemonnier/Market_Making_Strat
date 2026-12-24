"""Interactive command palette for market-making workflows."""

from __future__ import annotations

import asyncio
import json
import os
import shlex
import signal
import subprocess
import sys
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, Mapping, Sequence

import typer
from sqlalchemy import select

try:
    from prompt_toolkit import PromptSession
    from prompt_toolkit.application import Application
    from prompt_toolkit.completion import Completer, Completion
    from prompt_toolkit.formatted_text import HTML, FormattedText
    from prompt_toolkit.history import InMemoryHistory
    from prompt_toolkit.key_binding import KeyBindings
    from prompt_toolkit.layout import Layout
    from prompt_toolkit.layout.containers import HSplit, Window
    from prompt_toolkit.layout.controls import FormattedTextControl
    from prompt_toolkit.styles import Style

    try:
        from prompt_toolkit.shortcuts import radiolist_dialog
    except ImportError:  # pragma: no cover - optional helper
        radiolist_dialog = None
    PROMPT_TOOLKIT_AVAILABLE = True
except ImportError:
    PromptSession = None  # type: ignore[assignment]
    Completer = object  # type: ignore[assignment]
    Completion = object  # type: ignore[assignment]
    HTML = None  # type: ignore[assignment]
    InMemoryHistory = None  # type: ignore[assignment]
    Style = None  # type: ignore[assignment]
    FormattedText = None  # type: ignore[assignment]
    Application = None  # type: ignore[assignment]
    KeyBindings = None  # type: ignore[assignment]
    Layout = None  # type: ignore[assignment]
    HSplit = None  # type: ignore[assignment]
    Window = None  # type: ignore[assignment]
    FormattedTextControl = None  # type: ignore[assignment]
    PROMPT_TOOLKIT_AVAILABLE = False
    radiolist_dialog = None  # type: ignore[assignment]

import yaml

from core.config import Settings, get_app_config
from data.storage import models as m
from data.storage.repo import MarketDataRepository

try:
    from rich import box
    from rich.console import Console
    from rich.panel import Panel
    from rich.table import Table
    from rich.text import Text
    from rich.theme import Theme

    RICH_AVAILABLE = True
except ImportError:
    Console = None  # type: ignore[assignment]
    Table = None  # type: ignore[assignment]
    Panel = None  # type: ignore[assignment]
    Text = None  # type: ignore[assignment]
    Theme = None  # type: ignore[assignment]
    box = None  # type: ignore[assignment]
    RICH_AVAILABLE = False

VENUE_DEFAULT = os.environ.get("VENUE", "binance_spot")
ROOT = Path(__file__).resolve().parents[1]
AUTOCAL_DEFAULT = 900

if RICH_AVAILABLE:
    CHARM_THEME = Theme(  # type: ignore[operator]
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
            "charm.step": "white",
        }
    )
    console = Console(highlight=False, theme=CHARM_THEME)
else:
    CHARM_THEME = None
    console = None

STATE: dict[str, Any] = {
    "default_symbol": None,
    "autocal_interval": AUTOCAL_DEFAULT,
    "recent_runs": [],
    "last_launch": None,
    "db_enabled": get_app_config().db_enabled,
}

COMMAND_CATEGORIES: dict[str, str] = {
    "/live": "Live",
    "/live-cal": "Live",
    "/replay": "Replay",
    "/runs": "Data",
    "/recent": "Data",
    "/kpi": "Diagnostics",
    "/help": "Meta",
    "/exit": "Meta",
}

app = typer.Typer(
    add_completion=False, help="Interactive launcher for MM workflows (Codex-style palette)."
)


def _panel_box():
    if not RICH_AVAILABLE or box is None:
        return None
    return box.ROUNDED


def _render_session_snapshot(title: str = "Session") -> None:
    default_symbol = STATE.get("default_symbol") or get_app_config().primary_symbol.upper()
    autocal = STATE.get("autocal_interval", AUTOCAL_DEFAULT)
    recent_count = len(STATE.get("recent_runs", []))
    last = STATE.get("last_launch") or {}
    db_active = bool(STATE.get("db_enabled", True))

    if RICH_AVAILABLE and console is not None and Table is not None:
        grid = Table.grid(expand=False, padding=(0, 2))
        grid.add_column(style="charm.label", justify="right", ratio=1)
        grid.add_column(style="charm.value", justify="left", ratio=2)
        grid.add_row("Venue", VENUE_DEFAULT)
        grid.add_row("Default symbol", str(default_symbol))
        grid.add_row("DB active", "true" if db_active else "false")
        grid.add_row("Autocal", f"{autocal}s")
        if last:
            summary = f"{last.get('mode', '-')} / {last.get('symbol', '-')}"
            grid.add_row("Last launch", summary)
        grid.add_row("Recent runs", str(recent_count))
        panel = Panel(
            grid,
            title=Text(title, style="charm.subtitle") if Text is not None else title,
            border_style="charm.border",
            box=_panel_box(),
        )
        console.print(panel)
        return

    typer.echo(f"{title}:")
    typer.echo(f"  venue: {VENUE_DEFAULT}")
    typer.echo(f"  default symbol: {default_symbol}")
    typer.echo(f"  db active: {'true' if db_active else 'false'}")
    typer.echo(f"  autocal: {autocal}s")
    if last:
        typer.echo(f"  last launch: {last.get('mode', '-')}/{last.get('symbol', '-')}")
    typer.echo(f"  recent runs: {recent_count}")


def _log_step(message: str, *, icon: str = "▸", style: str = "charm.step") -> None:
    if RICH_AVAILABLE and console is not None:
        console.print(f"[{style}]{icon}[/] {message}")
    else:
        typer.echo(f"{icon} {message}")


def _log_success(message: str) -> None:
    _log_step(message, icon="✔", style="charm.success")


def _log_warning(message: str) -> None:
    _log_step(message, icon="!", style="charm.warn")


def _log_error(message: str) -> None:
    _log_step(message, icon="✖", style="charm.error")


def _classify_process_line(line: str) -> tuple[str, str]:
    normalized = line.lower()
    if any(token in normalized for token in ("error", "traceback", "exception", "critical")):
        return "✖", "charm.error"
    if "warn" in normalized or "⚠" in normalized:
        return "!", "charm.warn"
    if "fill" in normalized or "filled" in normalized:
        return "◎", "charm.success"
    if "order" in normalized or "submit" in normalized:
        return "↦", "charm.info"
    if "started" in normalized or "launch" in normalized:
        return "▹", "charm.info"
    return "▹", "charm.step"


def _is_screen_block_line(text: str) -> bool:
    if not text:
        return False
    if text.startswith("\033["):
        return True
    if text.startswith(("PnL(net)", "┌", "│", "├", "└", "Logs:")):
        return True
    return False


def _emit_process_line(line: str) -> None:
    stripped = line.rstrip()
    if not stripped:
        if RICH_AVAILABLE and console is not None:
            console.print()
        else:
            typer.echo()
        return
    if _is_screen_block_line(stripped):
        if RICH_AVAILABLE and console is not None:
            console.print(stripped, markup=False, highlight=False)
        else:
            typer.echo(stripped)
        return
    icon, style = _classify_process_line(stripped)
    if RICH_AVAILABLE and console is not None and Text is not None:
        text = Text()
        text.append(icon, style=style)
        text.append(" ")
        line_style = (
            style if style in {"charm.error", "charm.success", "charm.warn"} else "charm.value"
        )
        text.append(stripped, style=line_style)
        console.print(text)
    else:
        typer.echo(f"{icon} {stripped}")


def _missing_greenlet(exc: ModuleNotFoundError) -> bool:
    name = getattr(exc, "name", "") or ""
    return name == "greenlet" or "greenlet" in str(exc)


def _notify_missing_greenlet(action: str) -> None:
    tip = "Install it with `pip install greenlet` or `pip install .[dev]`."
    _log_error(f"`greenlet` is required to {action}. {tip}")


@dataclass(slots=True)
class CommandSpec:
    name: str
    description: str
    handler: Callable[[Sequence[str]], None]
    aliases: tuple[str, ...] = ()
    requires_db: bool = False

    def matches(self, token: str) -> bool:
        token = token.lower()
        if token == self.name.lower():
            return True
        return any(token == alias.lower() for alias in self.aliases)


if PROMPT_TOOLKIT_AVAILABLE:

    class SlashCompleter(Completer):  # type: ignore[misc]
        def __init__(self, commands: Iterable[CommandSpec]) -> None:
            self._entries: list[tuple[str, str, bool]] = []
            for command in commands:
                self._entries.append((command.name, command.description, command.requires_db))
                for alias in command.aliases:
                    if alias.startswith("/"):
                        self._entries.append((alias, command.description, command.requires_db))

        def get_completions(self, document, complete_event):  # type: ignore[override]
            text = document.text_before_cursor.lstrip()
            if not text.startswith("/"):
                return
            word = document.get_word_before_cursor(WORD=True)
            db_active = bool(STATE.get("db_enabled", True))
            for cmd, description, requires_db in self._entries:
                if cmd.lower().startswith(word.lower()):
                    disabled = requires_db and not db_active
                    display = cmd if not disabled else f"{cmd} (disabled)"
                    meta = description
                    if disabled:
                        meta = f"{description} — nécessite la DB (configs/paper.yml)"
                    yield Completion(
                        cmd, start_position=-len(word), display=display, display_meta=meta
                    )

    PROMPT_STYLE = Style.from_dict(
        {  # type: ignore[union-attr]
            "prompt": "ansigreen",
            "arrow": "ansigreen",
        }
    )
    SESSION_KEY_BINDINGS = KeyBindings()

    @SESSION_KEY_BINDINGS.add("c-k")
    def _(event) -> None:  # pragma: no cover - interactive helper
        event.app.current_buffer.insert_text("/")

    @SESSION_KEY_BINDINGS.add("c-q")
    def _(event) -> None:  # pragma: no cover - interactive helper
        event.app.exit(exception=KeyboardInterrupt())

else:

    class SlashCompleter:  # fallback stub
        def __init__(self, *_args, **_kwargs):
            pass

    PROMPT_STYLE = None
    SESSION_KEY_BINDINGS = None


def _supports_dialog() -> bool:
    return bool(PROMPT_TOOLKIT_AVAILABLE and sys.stdin.isatty() and sys.stdout.isatty())


def _interactive_select(
    title: str, options: list[tuple[str, str]], default_value: str | None = None
) -> str | None:
    if not options:
        return None
    if not _supports_dialog():
        return None

    selected_index = 0
    if default_value is not None:
        for idx, (value, _label) in enumerate(options):
            if value == default_value:
                selected_index = idx
                break

    kb = KeyBindings()

    def get_formatted_text() -> FormattedText:
        fragments: list[tuple[str, str]] = []
        fragments.append(("class:title", f"{title}\n"))
        for idx, (_value, label) in enumerate(options):
            prefix = "➤" if idx == selected_index else " "
            style = "class:selected" if idx == selected_index else ""
            fragments.append((style, f"{prefix} {label}\n"))
        fragments.append(("class:hint", "Use ↑/↓ to move, Enter to confirm, Esc to cancel"))
        return FormattedText(fragments)

    control = FormattedTextControl(get_formatted_text)
    container = HSplit([Window(content=control, always_hide_cursor=True)])

    app: Application[str] | None = None

    @kb.add("up")
    def _go_up(event) -> None:  # pragma: no cover - interactive helper
        nonlocal selected_index
        selected_index = (selected_index - 1) % len(options)
        event.app.invalidate()

    @kb.add("down")
    def _go_down(event) -> None:  # pragma: no cover - interactive helper
        nonlocal selected_index
        selected_index = (selected_index + 1) % len(options)
        event.app.invalidate()

    @kb.add("enter")
    def _confirm(event) -> None:  # pragma: no cover - interactive helper
        event.app.exit(result=options[selected_index][0])

    @kb.add("escape")
    def _cancel(event) -> None:  # pragma: no cover - interactive helper
        event.app.exit(result=None)

    app = Application(
        layout=Layout(container),
        key_bindings=kb,
        mouse_support=False,
        full_screen=False,
        style=Style.from_dict(
            {
                "title": "bold",
                "selected": "reverse",
                "hint": "italic",
            }
        ),
    )

    return app.run()


def _bottom_toolbar() -> HTML | None:
    if not PROMPT_TOOLKIT_AVAILABLE:
        return None
    return HTML("<toolbar>Enter=run  Tab=complete  Ctrl+K=/  Ctrl+Q=quit</toolbar>")


async def _fetch_runs(
    symbol_filter: str | None = None,
    *,
    limit: int = 15,
    mode_filter: str | None = "live",
) -> list[dict[str, Any]]:
    app_cfg = get_app_config()
    effective_symbol = (symbol_filter or app_cfg.primary_symbol).upper()
    settings = Settings.load(VENUE_DEFAULT, symbol=effective_symbol)
    repo = MarketDataRepository(settings=settings)
    try:
        stmt = select(m.runs)
        if mode_filter is not None:
            stmt = stmt.where(m.runs.c.mode == mode_filter)
        stmt = stmt.order_by(m.runs.c.started_at.desc()).limit(limit)
        if symbol_filter:
            stmt = stmt.where(m.runs.c.symbol == symbol_filter.upper())
        async with repo.engine.connect() as conn:
            rows = (await conn.execute(stmt)).fetchall()
        return [dict(row._mapping) for row in rows]
    finally:
        await repo.close()


async def _fetch_symbols_with_runs(
    limit: int = 50, *, mode_filter: str | None = "live"
) -> list[str]:
    app_cfg = get_app_config()
    settings = Settings.load(VENUE_DEFAULT, symbol=app_cfg.primary_symbol)
    repo = MarketDataRepository(settings=settings)
    try:
        stmt = select(m.runs.c.symbol).distinct()
        if mode_filter is not None:
            stmt = stmt.where(m.runs.c.mode == mode_filter)
        stmt = stmt.order_by(m.runs.c.symbol.asc()).limit(limit)
        async with repo.engine.connect() as conn:
            rows = (await conn.execute(stmt)).fetchall()
        return [str(row[0]).upper() for row in rows if row and row[0]]
    finally:
        await repo.close()


async def _fetch_active_live_runs(symbol: str) -> list[dict[str, Any]]:
    settings = Settings.load(VENUE_DEFAULT, symbol=symbol)
    repo = MarketDataRepository(settings=settings)
    try:
        stmt = (
            select(m.runs)
            .where(m.runs.c.mode == "live")
            .where(m.runs.c.symbol == symbol.upper())
            .where(m.runs.c.ended_at.is_(None))
            .order_by(m.runs.c.started_at.desc())
        )
        async with repo.engine.connect() as conn:
            rows = (await conn.execute(stmt)).fetchall()
        return [dict(row._mapping) for row in rows]
    finally:
        await repo.close()


async def _fetch_latest_run(symbol: str, mode: str) -> dict[str, Any] | None:
    runs = await _fetch_runs(symbol_filter=symbol, mode_filter=mode, limit=1)
    return runs[0] if runs else None


def _normalize_ts(value: datetime | None) -> datetime | None:
    if value is None:
        return None
    if value.tzinfo is None:
        return value.replace(tzinfo=timezone.utc)
    return value.astimezone(timezone.utc)


def _format_time(value: datetime | None) -> str:
    normalized = _normalize_ts(value)
    if normalized is None:
        return "-"
    return normalized.strftime("%Y-%m-%d %H:%M:%SZ")


def _format_duration(start: datetime | None, end: datetime | None) -> str:
    start_norm = _normalize_ts(start)
    end_norm = _normalize_ts(end)
    if not start_norm or not end_norm:
        return "-"
    seconds = (end_norm - start_norm).total_seconds()
    if seconds < 60:
        return f"{seconds:.0f}s"
    return f"{seconds / 60:.1f} min"


def _print_banner() -> None:
    app_cfg = get_app_config()
    STATE["default_symbol"] = STATE.get("default_symbol") or app_cfg.primary_symbol.upper()
    STATE["db_enabled"] = app_cfg.db_enabled
    hint = (
        "Type `/` then press Tab to browse commands."
        if PROMPT_TOOLKIT_AVAILABLE
        else "Type commands like `/replay` or `/live`. Install `prompt_toolkit` for autocompletion."
    )
    if RICH_AVAILABLE and console is not None:
        heading = Panel.fit(
            "[charm.title]mm-cli[/charm.title]\n[charm.hint]Command palette for market-making workflows[/charm.hint]",
            border_style="charm.border",
            box=_panel_box(),
        )
        console.print(heading)
        console.print(Text(hint, style="charm.hint"))
    else:
        header = "┌──────────────────────────────┐\n"
        header += "│  mm-cli command palette      │\n"
        header += "└──────────────────────────────┘"
        typer.echo(header)
        typer.echo(hint)
    _render_session_snapshot()


def _run_subprocess(
    args: list[str],
    *,
    env_updates: Dict[str, str] | None = None,
    context: Mapping[str, Any] | None = None,
    post_run: Callable[[subprocess.CompletedProcess[Any]], None] | None = None,
) -> None:
    env = os.environ.copy()
    if env_updates:
        env.update(env_updates)
    env.setdefault("MM_FORCE_TTY", "1")
    if context:
        _show_launch_context(context)
    command_label = " ".join(shlex.quote(arg) for arg in args)
    _log_step(f"Launching `{command_label}`", icon="▸", style="charm.info")
    try:
        proc = subprocess.Popen(
            args,
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
    except Exception as exc:
        _log_error(f"Unable to launch subprocess: {exc}")
        _render_session_snapshot()
        return

    assert proc.stdout is not None
    try:
        for raw_line in proc.stdout:
            _emit_process_line(raw_line.rstrip("\n"))
    except KeyboardInterrupt:
        _log_warning("Process interrupted by user. Sending SIGINT to child…")
        try:
            proc.send_signal(signal.SIGINT)
        except Exception:
            proc.terminate()
        try:
            proc.wait(timeout=5)
        except subprocess.TimeoutExpired:
            _log_warning("Child unresponsive; killing.")
            proc.kill()
        _render_session_snapshot()
        return
    finally:
        proc.stdout.close()

    returncode = proc.wait()
    result = subprocess.CompletedProcess(args=args, returncode=returncode)  # type: ignore[arg-type]
    if post_run is not None:
        try:
            post_run(result)
        except Exception as exc:  # pragma: no cover - defensive
            _log_error(f"Post-run hook failed: {exc}")
    if returncode == 0:
        _log_success("Process exited cleanly.")
    else:
        _log_error(f"Process exited with code {returncode}.")
    _render_session_snapshot()


def _show_launch_context(context: Mapping[str, Any]) -> None:
    STATE["last_launch"] = dict(context)
    if RICH_AVAILABLE and console is not None:
        table = Table.grid(expand=False, padding=(0, 2))
        table.add_column(style="charm.label", justify="right")
        table.add_column(style="charm.value", justify="left")
        for key, value in context.items():
            table.add_row(key, str(value))
        console.print(
            Panel(
                table,
                title=(
                    Text("Launch context", style="charm.subtitle")
                    if Text is not None
                    else "Launch context"
                ),
                border_style="charm.border",
                box=_panel_box(),
            )
        )
        return

    typer.echo("Launch context:")
    for key, value in context.items():
        typer.echo(f"  {key}: {value}")


def _prompt_symbol(default_symbol: str) -> str:
    value = typer.prompt("symbol", default=default_symbol)
    return value.strip().upper() or default_symbol


def _prompt_speed(default_speed: float = 1.0) -> float:
    while True:
        value = typer.prompt("replay speed", default=str(default_speed))
        try:
            speed = float(value)
        except ValueError:
            typer.echo("Enter a numeric speed (e.g. 1, 5, 10).")
            continue
        if speed <= 0:
            typer.echo("Speed must be positive.")
            continue
        return speed


def _load_config_symbols() -> list[str]:
    symbols_path = ROOT / "configs" / "symbols.yml"
    if not symbols_path.exists():
        return []
    try:
        data = yaml.safe_load(symbols_path.read_text(encoding="utf-8")) or {}
    except Exception:
        return []
    payload = data.get("symbols") if isinstance(data, dict) else {}
    if isinstance(payload, dict):
        return [str(symbol).upper() for symbol in payload.keys()]
    if isinstance(payload, list):
        return [str(symbol).upper() for symbol in payload]
    return []


def _prompt_autocal_interval(default_interval: int = 900) -> int:
    presets = [300, 600, 900, 1200, 1800]
    options = [(str(value), f"{value} s") for value in presets]
    options.append(("custom", "Custom…"))

    selection: str | None = None
    if _supports_dialog():
        default_value = str(default_interval) if default_interval in presets else None
        selection = _interactive_select(
            "Select autocal interval", options, default_value=default_value
        )
    if selection is not None:
        if selection == "custom":
            return _prompt_autocal_interval_manual(default_interval)
        try:
            return int(selection)
        except ValueError:
            return default_interval

    typer.echo("Suggested intervals (seconds):")
    for idx, value in enumerate(presets, start=1):
        typer.echo(f"  [{idx}] {value}")
    typer.echo("  [0] Custom…")
    while True:
        choice = typer.prompt("select interval", default="3").strip()
        if choice == "0":
            return _prompt_autocal_interval_manual(default_interval)
        if choice.isdigit():
            idx = int(choice)
            if 1 <= idx <= len(presets):
                return presets[idx - 1]
        try:
            value = int(choice)
        except ValueError:
            typer.echo("Enter an integer value or pick from the list.")
            continue
        if value >= 0:
            return value


def _prompt_autocal_interval_manual(default_interval: int = 900) -> int:
    while True:
        value = typer.prompt("autocal interval (seconds)", default=str(default_interval))
        try:
            interval = int(value)
        except ValueError:
            typer.echo("Enter an integer value.")
            continue
        if interval < 0:
            typer.echo("Interval must be >= 0.")
            continue
        return interval


def _render_runs_listing(rows: list[dict[str, Any]]) -> None:
    if RICH_AVAILABLE and console is not None and Table is not None:
        table = Table(
            title=None,
            header_style="charm.title",
            box=box.SIMPLE_HEAVY if box is not None else None,
            show_lines=False,
        )
        table.add_column("idx", justify="right", no_wrap=True)
        table.add_column("symbol", justify="left", style="charm.value")
        table.add_column("mode", justify="left", style="charm.label")
        table.add_column("det", justify="center", style="charm.label")
        table.add_column("start", justify="left")
        table.add_column("end", justify="left")
        table.add_column("duration", justify="left")
        table.add_column("uuid", justify="left", style="charm.label")
        for idx, row in enumerate(rows, start=1):
            mode = (row.get("mode") or "-").upper()
            deterministic = "Y" if row.get("deterministic") else "N"
            table.add_row(
                str(idx),
                str(row.get("symbol", "-")),
                mode,
                deterministic,
                _format_time(row.get("started_at")),
                _format_time(row.get("ended_at")),
                _format_duration(row.get("started_at"), row.get("ended_at")),
                str(row.get("run_uuid", "-")),
            )
        console.print(
            Panel(
                table,
                title=(
                    Text(f"Runs ({len(rows)})", style="charm.subtitle")
                    if Text is not None
                    else f"Runs ({len(rows)})"
                ),
                border_style="charm.border",
                box=_panel_box(),
            )
        )
        return

    typer.echo(
        "┌ idx ─ symbol ─ mode ─ det ────── start ───────────── end ───────────── duration ───── uuid"
    )
    for idx, row in enumerate(rows, start=1):
        mode = (row.get("mode") or "-").upper()
        deterministic = "Y" if row.get("deterministic") else "N"
        typer.echo(
            f"│ {idx:>3} │ {row.get('symbol','-'):>7} │ {mode:<5} │ {deterministic:^3} │"
            f" {_format_time(row.get('started_at')):<22} │ {_format_time(row.get('ended_at')):<22} │"
            f" {_format_duration(row.get('started_at'), row.get('ended_at')):<8} │"
            f" {row.get('run_uuid')}"
        )
    typer.echo(
        "└──────────────────────────────────────────────────────────────────────────────────────────────"
    )


def _select_run(rows: list[dict[str, Any]]) -> dict[str, Any] | None:
    if not rows:
        typer.echo("No live runs found.")
        return None
    values: list[tuple[str, str]] = []
    for idx, row in enumerate(rows, start=1):
        run_uuid = str(row.get("run_uuid") or idx)
        label = f"{idx:02d}. {row.get('symbol','-'):>6}  {(row.get('mode') or '-').upper():<5}  {_format_time(row.get('started_at'))}"
        values.append((run_uuid, label))

    selected = _interactive_select(
        "Select run", values, default_value=values[0][0] if values else None
    )
    if selected is not None:
        for row in rows:
            if str(row.get("run_uuid")) == selected:
                return row
        try:
            index = int(selected)
            if 0 <= index - 1 < len(rows):
                return rows[index - 1]
        except ValueError:
            pass
    _render_runs_listing(rows)
    while True:
        choice = typer.prompt("select run idx", default="1").strip()
        if not choice:
            choice = "1"
        if choice.lower() in {"exit", "q"}:
            return None
        try:
            idx = int(choice)
        except ValueError:
            typer.echo("Enter a numeric index from the table (or 'exit').")
            continue
        if 1 <= idx <= len(rows):
            return rows[idx - 1]
        typer.echo("Out of range; try again.")


def _select_symbol(options: list[str], default_symbol: str) -> str | None:
    if not options:
        return None
    values = [(symbol, symbol) for symbol in options]
    default_value = (
        default_symbol if default_symbol in options else (values[0][0] if values else None)
    )
    result = _interactive_select("Select symbol", values, default_value=default_value)
    if result is not None:
        selected = result.upper()
        return selected if selected in options else None
    typer.echo("Available symbols:")
    for idx, symbol in enumerate(options, start=1):
        typer.echo(f"  [{idx:02d}] {symbol}")
    default_idx = 1
    if default_symbol and default_symbol in options:
        default_idx = options.index(default_symbol) + 1
    while True:
        choice = typer.prompt("select symbol", default=str(default_idx)).strip()
        if not choice:
            choice = str(default_idx)
        if choice.lower() in {"exit", "q"}:
            return None
        if choice.isdigit():
            idx = int(choice)
            if 1 <= idx <= len(options):
                return options[idx - 1]
            typer.echo("Index out of range; try again.")
            continue
        symbol_up = choice.upper()
        if symbol_up in options:
            return symbol_up
        typer.echo("Unknown symbol; pick from the list or enter index.")


def _maybe_warn_active_runs(symbol: str) -> bool:
    if not STATE.get("db_enabled", True):
        return True
    try:
        active = asyncio.run(_fetch_active_live_runs(symbol))
    except Exception as exc:
        if isinstance(exc, ModuleNotFoundError) and _missing_greenlet(exc):
            _notify_missing_greenlet("check active live runs")
            return True
        typer.secho(f"Warning: unable to query active runs ({exc})", fg="yellow")
        return True
    if not active:
        return True
    typer.secho("Active live runs detected for this symbol:", fg="yellow", bold=True)
    _render_runs_listing(active)
    return typer.confirm("Start another live session anyway?", default=False)


def _append_recent_run(run: Mapping[str, Any]) -> None:
    if not run:
        return
    run_uuid = run.get("run_uuid")
    if not run_uuid:
        return
    record = dict(run)
    summary_path = _locate_summary_path(run)
    if summary_path is not None:
        record["_summary_path"] = str(summary_path)
    if record.get("symbol"):
        record["symbol"] = str(record["symbol"]).upper()
    recent = STATE.get("recent_runs", [])
    recent = [item for item in recent if item.get("run_uuid") != run_uuid]
    recent.insert(0, record)
    STATE["recent_runs"] = recent[:12]


def _locate_summary_path(run: Mapping[str, Any]) -> Path | None:
    run_uuid = run.get("run_uuid")
    if not run_uuid:
        return None
    base_dir = ROOT / "logs" / "kpi"
    start_norm = _normalize_ts(run.get("started_at"))
    symbol = str(run.get("symbol") or "").upper() or "UNKNOWN"
    mode = str(run.get("mode") or "unknown").lower()
    if start_norm is not None:
        label = start_norm.strftime("%Y-%m-%d_%H-%M-%S")
        candidate = base_dir / f"{label}__{symbol}__{mode}__{run_uuid}" / "summary.json"
        if candidate.exists():
            return candidate
    if base_dir.exists():
        matches = list(base_dir.glob(f"*__{run_uuid}/summary.json"))
        if matches:
            return matches[0]
    return None


def _fmt_float(value: Any, *, precision: int = 2, plus: bool = False) -> str:
    if value in (None, ""):
        return "-"
    try:
        number = float(value)
    except (TypeError, ValueError):
        return str(value)
    fmt = f"{{:{'+' if plus else ''}.{precision}f}}"
    return fmt.format(number)


def _fmt_int(value: Any) -> str:
    if value in (None, ""):
        return "-"
    try:
        return f"{int(value)}"
    except (TypeError, ValueError):
        return str(value)


def _fmt_pct(value: Any) -> str:
    if value in (None, ""):
        return "-"
    try:
        return f"{float(value):.2f}%"
    except (TypeError, ValueError):
        return str(value)


def _render_kpi_summary(summary: Mapping[str, Any]) -> None:
    meta = summary.get("meta", {})
    pnl = summary.get("pnl", {})
    strategy = summary.get("strategy", {})
    market = summary.get("market", {})
    quality = summary.get("quality", {})
    params = summary.get("params", {})

    typer.echo("Meta:")
    typer.echo(
        "  mode={mode}  symbol={symbol}  venue={venue}".format(
            mode=meta.get("mode", "-"),
            symbol=meta.get("symbol", "-"),
            venue=meta.get("venue", "-"),
        )
    )
    typer.echo(
        "  started={start}  ended={end}  duration={duration}s".format(
            start=meta.get("started_at", "-"),
            end=meta.get("ended_at", "-"),
            duration=_fmt_float(meta.get("duration_s"), precision=1),
        )
    )
    det = meta.get("deterministic")
    typer.echo(
        f"  deterministic={'yes' if det else 'no'}  seed={meta.get('global_seed', '-') if det else '-'}"
    )
    typer.echo()

    typer.echo("PnL:")
    # The mid and bid/ask values differ, and 0 is a valid one.
    unrealized = pnl.get("pnl_unrealized_marked")
    for key in ("pnl_unrealized_mid", "pnl_unrealized_bidask"):
        if unrealized is None:
            unrealized = pnl.get(key)
    typer.echo(
        "  net={net}  realized={real}  unrealized={unrl}  fees={fees}".format(
            net=_fmt_float(pnl.get("pnl_net"), plus=True),
            real=_fmt_float(pnl.get("pnl_realized"), plus=True),
            unrl=_fmt_float(unrealized, plus=True),
            fees=_fmt_float(pnl.get("fees_total")),
        )
    )
    typer.echo(
        "  drawdown={dd}  sharpe_like={sharpe}".format(
            dd=_fmt_float(pnl.get("drawdown_max")),
            sharpe=_fmt_float(pnl.get("sharpe_like")),
        )
    )
    typer.echo()

    typer.echo("Strategy:")
    typer.echo(
        "  orders={orders}  fills={fills}  exposures={exposures}".format(
            orders=_fmt_int(strategy.get("orders_submitted")),
            fills=_fmt_int(strategy.get("fills_count")),
            exposures=_fmt_int(strategy.get("exposures_count")),
        )
    )
    typer.echo(
        "  maker_share={maker_share}  cancels/min={cancels}  replace_eff={replace}".format(
            maker_share=_fmt_pct(strategy.get("maker_share_pct")),
            cancels=_fmt_float(strategy.get("cancels_per_min")),
            replace=_fmt_float(strategy.get("replace_efficiency_pct")),
        )
    )
    typer.echo()

    typer.echo("Market:")
    typer.echo(
        "  spread_p50={spread} ticks  sigma_ewma={sigma}".format(
            spread=_fmt_float(market.get("spread_ticks_p50")),
            sigma=_fmt_float(market.get("mid_sigma_ewma")),
        )
    )
    typer.echo(
        "  l2_diffs={diffs}  resyncs={resyncs}".format(
            diffs=_fmt_int(market.get("l2_diffs_count")),
            resyncs=_fmt_int(market.get("resync_count")),
        )
    )
    typer.echo()

    typer.echo("Params:")
    typer.echo(
        "  gamma={gamma}  tau={tau}s  spread_scale={scale}  sigma={sigma}".format(
            gamma=_fmt_float(params.get("gamma"), precision=6),
            tau=_fmt_float(params.get("tau")),
            scale=_fmt_float(params.get("spread_scale")),
            sigma=_fmt_float(params.get("sigma_ewma_last")),
        )
    )
    typer.echo()

    typer.echo("Quality:")
    status = quality.get("status", "-")
    typer.echo(f"  status={status}")
    issues = quality.get("issues") or []
    if issues:
        for issue in issues:
            typer.echo(f"   • {issue}")
    else:
        typer.echo("   • no recorded issues")


def _handle_live(args: Sequence[str]) -> None:
    default_symbol = get_app_config().primary_symbol.upper()
    available_symbols = _load_config_symbols()

    if args:
        symbol = args[0].upper()
    else:
        if available_symbols:
            symbol_choice = _select_symbol(available_symbols, default_symbol)
            if symbol_choice is None:
                typer.echo("Live session aborted.")
                return
            symbol = symbol_choice
        else:
            symbol = _prompt_symbol(default_symbol)

    STATE["default_symbol"] = symbol.upper()
    db_active = bool(STATE.get("db_enabled", True))

    if db_active:
        if not _maybe_warn_active_runs(symbol):
            return
    else:
        typer.secho("DB désactivée : lancement live sans persistance ni historique.", fg="yellow")

    context = {"mode": "live", "symbol": symbol.upper()}

    def _after(result):
        if not STATE.get("db_enabled", True):
            return
        try:
            run = asyncio.run(_fetch_latest_run(symbol, "live"))
        except ModuleNotFoundError as exc:
            if _missing_greenlet(exc):
                _notify_missing_greenlet("record latest live runs")
                return
            run = None
        except Exception:
            run = None
        if run:
            _append_recent_run(run)

    _run_subprocess(
        [sys.executable, "-m", "scripts.run_mm_as", "--symbol", symbol.upper()],
        context=context,
        post_run=_after,
    )


def _handle_live_cal(args: Sequence[str]) -> None:
    default_symbol = get_app_config().primary_symbol.upper()
    available_symbols = _load_config_symbols()

    if args:
        symbol = args[0].upper()
        remaining = list(args[1:])
    else:
        remaining = []
        if available_symbols:
            symbol_choice = _select_symbol(available_symbols, default_symbol)
            if symbol_choice is None:
                typer.echo("Live session aborted.")
                return
            symbol = symbol_choice
        else:
            symbol = _prompt_symbol(default_symbol)

    db_active = bool(STATE.get("db_enabled", True))

    if db_active:
        if not _maybe_warn_active_runs(symbol):
            return
    else:
        typer.secho("DB désactivée : autocalibration live sans persistance.", fg="yellow")

    if remaining:
        try:
            interval = int(remaining[0])
        except ValueError:
            typer.echo("Invalid interval provided; falling back to picker.")
            interval = _prompt_autocal_interval(STATE.get("autocal_interval", AUTOCAL_DEFAULT))
    else:
        interval = _prompt_autocal_interval(STATE.get("autocal_interval", AUTOCAL_DEFAULT))

    STATE["autocal_interval"] = interval
    STATE["default_symbol"] = symbol.upper()

    context = {"mode": "live-cal", "symbol": symbol.upper(), "autocal_interval": interval}

    def _after(result):
        if not STATE.get("db_enabled", True):
            return
        try:
            run = asyncio.run(_fetch_latest_run(symbol, "live"))
        except ModuleNotFoundError as exc:
            if _missing_greenlet(exc):
                _notify_missing_greenlet("record latest live runs")
                return
            run = None
        except Exception:
            run = None
        if run:
            _append_recent_run(run)

    _run_subprocess(
        [
            sys.executable,
            "-m",
            "scripts.run_mm_as",
            "--symbol",
            symbol.upper(),
            "--autocal-interval",
            str(interval),
        ],
        context=context,
        post_run=_after,
    )


def _handle_replay(args: Sequence[str]) -> None:
    default_symbol = get_app_config().primary_symbol.upper()
    if args:
        symbol = args[0].upper()
    else:
        try:
            symbols = asyncio.run(_fetch_symbols_with_runs())
        except ModuleNotFoundError as exc:
            if _missing_greenlet(exc):
                _notify_missing_greenlet("list symbols with recorded runs for `/replay`")
                return
            raise
        if not symbols:
            typer.echo("No live runs recorded yet; nothing to replay.")
            return
        selected_symbol = _select_symbol(symbols, default_symbol)
        if selected_symbol is None:
            typer.echo("Replay aborted.")
            return
        symbol = selected_symbol
    STATE["default_symbol"] = symbol.upper()
    try:
        runs = asyncio.run(_fetch_runs(symbol_filter=symbol, mode_filter="live"))
    except ModuleNotFoundError as exc:
        if _missing_greenlet(exc):
            _notify_missing_greenlet("fetch runs for `/replay`")
            return
        raise
    if not runs:
        typer.echo(f"No live runs found for {symbol}.")
        return
    typer.echo(f"Recent runs for {symbol}:")
    selection = _select_run(runs)
    if not selection:
        return
    started_at: datetime | None = selection.get("started_at")
    ended_at: datetime | None = selection.get("ended_at")
    start_norm = _normalize_ts(started_at)
    end_norm = _normalize_ts(ended_at)
    if start_norm is None or end_norm is None:
        typer.echo("Run is missing timestamps; cannot replay.")
        return
    if len(args) > 1:
        try:
            speed = float(args[1])
        except ValueError:
            typer.echo("Invalid speed provided; falling back to prompt.")
            speed = _prompt_speed(10.0)
    else:
        speed = _prompt_speed(10.0)
    deterministic = typer.confirm("force deterministic mode?", default=True)
    env_updates = {"DETERMINISTIC": "1" if deterministic else "0"}
    if deterministic:
        env_updates.setdefault("SYMBOLS", "")
    context = {
        "mode": "replay",
        "symbol": symbol.upper(),
        "window": f"{start_norm.isoformat()} -> {end_norm.isoformat()}",
        "speed": speed,
        "deterministic": deterministic,
    }

    def _after(result: subprocess.CompletedProcess[Any]) -> None:
        try:
            run = asyncio.run(_fetch_latest_run(symbol, "replay"))
        except ModuleNotFoundError as exc:
            if _missing_greenlet(exc):
                _notify_missing_greenlet("record latest replay runs")
                return
            run = None
        except Exception:
            run = None
        if run:
            _append_recent_run(run)

    _run_subprocess(
        [
            sys.executable,
            "-m",
            "scripts.run_mm_as",
            "--symbol",
            selection.get("symbol", symbol.upper()),
            "--no-stream",
            "--from-ts",
            start_norm.isoformat().replace("+00:00", "Z"),
            "--to-ts",
            end_norm.isoformat().replace("+00:00", "Z"),
            "--replay-speed",
            str(speed),
        ],
        env_updates=env_updates,
        context=context,
        post_run=_after,
    )


def _handle_runs(args: Sequence[str]) -> None:
    symbol = args[0] if args else None
    try:
        rows = asyncio.run(_fetch_runs(symbol_filter=symbol, mode_filter="live"))
    except ModuleNotFoundError as exc:
        if _missing_greenlet(exc):
            _notify_missing_greenlet("list runs (`/runs`)")
            return
        raise
    if not rows:
        typer.echo("No live runs recorded.")
        return
    if symbol:
        typer.echo(f"Recent runs for {symbol.upper()}:")
    _render_runs_listing(rows)


def _handle_kpi(args: Sequence[str]) -> None:
    default_symbol = get_app_config().primary_symbol.upper()
    try:
        symbols = asyncio.run(_fetch_symbols_with_runs(mode_filter=None))
    except ModuleNotFoundError as exc:
        if _missing_greenlet(exc):
            _notify_missing_greenlet("gather runs for `/kpi`")
            return
        raise

    symbol: str | None = None
    remaining: list[str] = []
    if args:
        first = args[0]
        if first.isdigit() and STATE.get("recent_runs"):
            idx = int(first)
            recent = STATE.get("recent_runs", [])
            if 1 <= idx <= len(recent):
                chosen = recent[idx - 1]
                symbol = str(chosen.get("symbol", default_symbol)).upper()
                remaining = [str(chosen.get("run_uuid"))]
            else:
                typer.echo("Index out of range for recent runs; falling back to symbol list.")
        if symbol is None:
            symbol = first.upper()
            remaining = list(args[1:])
        if symbol and symbol not in symbols:
            symbols.append(symbol)
    else:
        if not symbols:
            typer.echo("No runs recorded yet; nothing to display.")
            return
        if _supports_dialog():
            items = [(sym, sym) for sym in symbols]
            default_value = (
                default_symbol if default_symbol in symbols else (items[0][0] if items else None)
            )
            result = _interactive_select("Select symbol", items, default_value=default_value)
            if result is None:
                typer.echo("KPI view aborted.")
                return
            symbol = result.upper()
        else:
            typer.echo("Available symbols:")
            for idx, sym in enumerate(symbols, start=1):
                typer.echo(f"  [{idx:02d}] {sym}")
            default_idx = 1
            if default_symbol and default_symbol in symbols:
                default_idx = symbols.index(default_symbol) + 1
            while True:
                choice = typer.prompt("select symbol", default=str(default_idx)).strip()
                if not choice:
                    choice = str(default_idx)
                if choice.lower() in {"exit", "q"}:
                    typer.echo("KPI view aborted.")
                    return
                if choice.isdigit():
                    idx = int(choice)
                    if 1 <= idx <= len(symbols):
                        symbol = symbols[idx - 1]
                        break
                    typer.echo("Index out of range; try again.")
                    continue
                choice_up = choice.upper()
                if choice_up in symbols:
                    symbol = choice_up
                    break
                typer.echo("Unknown symbol; re-enter index or symbol.")

    if symbol is None:
        typer.echo("KPI view aborted.")
        return

    symbol = symbol.upper()
    STATE["default_symbol"] = symbol
    if args:
        remaining = list(args[1:])
    if symbol not in symbols:
        if symbols:
            typer.echo(f"No runs found for {symbol}. Available symbols: {', '.join(symbols)}")
        else:
            typer.echo(f"No runs found for {symbol}.")
        return

    try:
        runs = asyncio.run(_fetch_runs(symbol_filter=symbol, mode_filter=None, limit=25))
    except ModuleNotFoundError as exc:
        if _missing_greenlet(exc):
            _notify_missing_greenlet("fetch runs for `/kpi`")
            return
        raise
    if not runs:
        typer.echo(f"No runs found for {symbol}.")
        return

    run_row: dict[str, Any] | None = None
    if remaining:
        target = remaining[0].lower()
        for row in runs:
            if str(row.get("run_uuid", "")).lower() == target:
                run_row = row
                break
        if run_row is None:
            typer.echo("Run identifier not in recent list; pick interactively.")

    if run_row is None:
        typer.echo(f"Recent runs for {symbol}:")
        run_row = _select_run(runs)
    if run_row is None:
        typer.echo("KPI view aborted.")
        return

    summary_path = _locate_summary_path(run_row)
    if summary_path is None or not summary_path.exists():
        typer.echo(
            "No KPI summary found for this run (missing summary.json). The run may still be active or logs were cleaned."
        )
        return
    try:
        summary = json.loads(summary_path.read_text(encoding="utf-8"))
    except Exception as exc:
        typer.echo(f"Failed to read KPI summary: {exc}")
        return

    typer.echo(
        f"KPI summary for run {run_row.get('run_uuid')} (symbol={run_row.get('symbol', '-')}, mode={run_row.get('mode', '-')})"
    )
    typer.echo(f"Source: {summary_path}")
    typer.echo()
    _render_kpi_summary(summary)
    STATE["last_launch"] = {
        "mode": "kpi",
        "symbol": symbol.upper(),
        "run_uuid": run_row.get("run_uuid"),
    }
    _render_session_snapshot()


def _handle_recent(_: Sequence[str]) -> None:
    recent = STATE.get("recent_runs", [])
    if not recent:
        typer.echo("No recent runs recorded in this session.")
        return
    _render_runs_listing(recent)
    for idx, run in enumerate(recent, start=1):
        summary_path = run.get("_summary_path")
        if summary_path:
            typer.echo(f"  [{idx}] summary -> {summary_path}")
    typer.echo("Use /kpi <index> to open one of these runs directly.")
    STATE["last_launch"] = {"mode": "recent", "symbol": STATE.get("default_symbol", "-")}
    _render_session_snapshot()


def _handle_help(_: Sequence[str]) -> None:
    db_active = bool(STATE.get("db_enabled", True))
    entries = []
    for spec in COMMANDS:
        aliases = ", ".join(alias for alias in spec.aliases if alias != spec.name)
        category = COMMAND_CATEGORIES.get(spec.name, "Misc")
        disabled = spec.requires_db and not db_active
        description = spec.description
        if disabled:
            description = f"{description} (désactivé - configs/paper.yml)"
        entries.append((spec.name, category, description, aliases, disabled))
    if RICH_AVAILABLE and console is not None and Table is not None:
        table_title = Text("Commands", style="charm.subtitle") if Text is not None else "Commands"
        table = Table(
            title=table_title,
            header_style="charm.title",
            border_style="charm.border",
            box=_panel_box(),
        )
        table.add_column("Command")
        table.add_column("Category")
        table.add_column("Description")
        table.add_column("Aliases")
        for name, category, desc, aliases, disabled in entries:
            row_style = "charm.hint" if disabled else None
            table.add_row(name, category, desc, aliases, style=row_style)
        console.print(table)
    else:
        typer.echo("Commands:")
        for name, category, desc, aliases, disabled in entries:
            label = f"{name} ({aliases})" if aliases else name
            if disabled:
                label = f"{label} [disabled]"
            typer.echo(f"  {label:<20}  [{category}] {desc}")


def _handle_exit(_: Sequence[str]) -> None:
    raise KeyboardInterrupt


COMMANDS: tuple[CommandSpec, ...] = (
    CommandSpec("/live", "Start live paper loop", _handle_live, aliases=("live",)),
    CommandSpec(
        "/live-cal",
        "Live loop avec autocalibration",
        _handle_live_cal,
        aliases=("live-cal",),
    ),
    CommandSpec(
        "/replay", "Replay a recorded window", _handle_replay, aliases=("replay",), requires_db=True
    ),
    CommandSpec(
        "/runs", "List recent live runs", _handle_runs, aliases=("runs",), requires_db=True
    ),
    CommandSpec("/recent", "Show recently completed runs", _handle_recent, aliases=("recent",)),
    CommandSpec(
        "/kpi", "Show KPI summary for a run", _handle_kpi, aliases=("kpi",), requires_db=True
    ),
    CommandSpec("/help", "Show available commands", _handle_help, aliases=("help",)),
    CommandSpec("/exit", "Exit the palette", _handle_exit, aliases=("exit",)),
)

COMMAND_LOOKUP: dict[str, CommandSpec] = {}
for spec in COMMANDS:
    for key in (spec.name, *spec.aliases):
        COMMAND_LOOKUP[key.lower()] = spec


def _dispatch(command_line: str) -> bool:
    command_line = command_line.strip()
    if not command_line:
        return True
    tokens = shlex.split(command_line)
    if not tokens:
        return True
    command_token = tokens[0].lower()
    args = tokens[1:]

    spec = COMMAND_LOOKUP.get(command_token)
    if spec is None:
        typer.echo("Unknown command. Use /help or install prompt_toolkit for command palette.")
        return True
    if spec.requires_db and not STATE.get("db_enabled", True):
        _log_error(
            "Veuillez activer la DB dans configs/paper.yml (db_enabled: true) pour utiliser cette commande."
        )
        return True
    try:
        spec.handler(args)
    except KeyboardInterrupt:
        return False
    except Exception as exc:  # pragma: no cover - defensive logging
        typer.echo(f"Error executing {spec.name}: {exc}")
    return True


@app.command()
def main() -> None:
    _print_banner()
    if PROMPT_TOOLKIT_AVAILABLE:
        completer = SlashCompleter(COMMANDS)
        session = PromptSession(  # type: ignore[call-arg]
            history=InMemoryHistory(),
            completer=completer,
            complete_while_typing=True,
            key_bindings=SESSION_KEY_BINDINGS,
            bottom_toolbar=_bottom_toolbar,
        )
        while True:
            try:
                text = session.prompt(
                    HTML("<prompt>mm-cli</prompt><arrow> ▸ </arrow>"), style=PROMPT_STYLE
                )
            except KeyboardInterrupt:
                typer.echo("Bye.")
                return
            except EOFError:
                typer.echo("Bye.")
                return
            if not _dispatch(text):
                typer.echo("Bye.")
                return
    else:
        while True:
            try:
                text = typer.prompt("mm-cli >")
            except KeyboardInterrupt:
                typer.echo("Bye.")
                return
            if not _dispatch(text):
                typer.echo("Bye.")
                return


if __name__ == "__main__":
    app()
