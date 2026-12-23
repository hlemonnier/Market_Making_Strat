"""Database retention, partition management, and vacuum tooling."""

from __future__ import annotations

import asyncio
from dataclasses import dataclass
from datetime import date, datetime, time, timedelta, timezone
from typing import Iterable

import typer
from sqlalchemy import text

from core.config import get_app_config
from data.storage.db import create_async_engine

app = typer.Typer(help="Data engineering tasks for market data storage.")


@dataclass(slots=True)
class _TableWindow:
    table: str
    column: str
    days: int


def _iso_start_end(target: date) -> tuple[str, str]:
    start = datetime.combine(target, time.min, tzinfo=timezone.utc)
    end = start + timedelta(days=1)
    return start.isoformat(), end.isoformat()


def _partition_statements(table: str, partition: str, start: str, end: str) -> tuple[str, ...]:
    """Create a daily partition and move the day's rows out of the default one.

    Postgres refuses a partition for rows that the default partition already holds.
    """

    day = f"ts >= '{start}' AND ts < '{end}'"
    return (
        f"CREATE TABLE {partition} (LIKE mm.{table} INCLUDING DEFAULTS INCLUDING CONSTRAINTS)",
        f"WITH moved AS (DELETE FROM mm.{table}_default WHERE {day} RETURNING *) "
        f"INSERT INTO {partition} SELECT * FROM moved",
        f"ALTER TABLE mm.{table} ATTACH PARTITION {partition} "
        f"FOR VALUES FROM ('{start}') TO ('{end}')",
    )


def _quote_ident(identifier: str) -> str:
    return '"' + identifier.replace('"', '""') + '"'


@app.command("retention")
def retention(
    md_bbo_days: int = typer.Option(14, help="Retention window (days) for mm.md_bbo."),
    md_l2_diff_days: int = typer.Option(30, help="Retention window (days) for mm.md_l2_diff."),
    mm_exposures_days: int = typer.Option(90, help="Retention window (days) for mm.mm_exposures."),
) -> None:
    """Purge aged rows according to the agreed retention policy."""

    windows: Iterable[_TableWindow] = (
        _TableWindow("mm.md_bbo", "ts", md_bbo_days),
        _TableWindow("mm.md_l2_diff", "ts", md_l2_diff_days),
        _TableWindow("mm.mm_exposures", "ts_end", mm_exposures_days),
    )

    async def _purge() -> None:
        app_cfg = get_app_config()
        engine = create_async_engine(app_cfg.async_database_url)
        async with engine.begin() as conn:
            for window in windows:
                days = max(window.days, 0)
                stmt = text(
                    f"DELETE FROM {window.table} "
                    f"WHERE {window.column} < now() - make_interval(days => :days)"
                )
                result = await conn.execute(stmt, {"days": days})
                typer.echo(
                    f"{window.table}: removed {result.rowcount or 0} rows older than {days} days"
                )
        await engine.dispose()

    asyncio.run(_purge())


@app.command("ensure-partitions")
def ensure_partitions(
    days_back: int = typer.Option(1, help="How many days in the past to ensure partitions exist."),
    days_forward: int = typer.Option(3, help="How many future days to pre-create partitions for."),
) -> None:
    """Create daily range partitions for the BBO and L2 diff tables."""

    if days_back < 0 or days_forward < 0:
        raise typer.BadParameter("days_back and days_forward must be non-negative")

    targets = range(-days_back, days_forward + 1)

    async def _ensure() -> None:
        app_cfg = get_app_config()
        engine = create_async_engine(app_cfg.async_database_url)
        async with engine.begin() as conn:
            today = datetime.now(timezone.utc).date()
            for offset in targets:
                partition_day = today + timedelta(days=offset)
                start_iso, end_iso = _iso_start_end(partition_day)
                suffix = partition_day.strftime("%Y%m%d")
                for table in ("md_bbo", "md_l2_diff"):
                    partition = f"mm.{table}_p{suffix}"
                    exists = await conn.scalar(
                        text("SELECT to_regclass(:name) IS NOT NULL"), {"name": partition}
                    )
                    if not exists:
                        for statement in _partition_statements(
                            table, partition, start_iso, end_iso
                        ):
                            await conn.execute(text(statement))
                    typer.echo(f"Ensured partition {partition} [{start_iso} → {end_iso})")
        await engine.dispose()

    asyncio.run(_ensure())


@app.command("vacuum")
def vacuum(
    bloat_threshold: float = typer.Option(
        0.30, help="Trigger VACUUM/REINDEX when dead tuple ratio exceeds this threshold."
    )
) -> None:
    """Run vacuum/reindex on bloated tables within the mm schema."""

    if bloat_threshold <= 0 or bloat_threshold >= 1:
        raise typer.BadParameter("bloat_threshold must be between 0 and 1")

    async def _vacuum() -> None:
        app_cfg = get_app_config()
        engine = create_async_engine(app_cfg.async_database_url)
        async with engine.connect() as conn:
            stats = await conn.execute(
                text(
                    "SELECT relname, n_dead_tup, n_live_tup "
                    "FROM pg_stat_user_tables WHERE schemaname = 'mm'"
                )
            )
            rows = stats.fetchall()

        def _needs_maintenance(row) -> bool:
            dead = row.n_dead_tup or 0
            return dead > 0 and dead / (dead + (row.n_live_tup or 0)) >= bloat_threshold

        targets = [row for row in rows if _needs_maintenance(row)]
        if not targets:
            typer.echo("No tables require vacuum.")

        # VACUUM cannot run inside a transaction.
        autocommit = engine.execution_options(isolation_level="AUTOCOMMIT")
        for row in targets:
            relname = row.relname
            qualified = f"mm.{_quote_ident(relname)}"
            typer.echo(f"VACUUM + REINDEX on {qualified} (dead tuples={row.n_dead_tup})")
            async with autocommit.connect() as conn:
                await conn.execute(text(f"VACUUM (ANALYZE) {qualified}"))
                await conn.execute(text(f"REINDEX TABLE {qualified}"))
        await engine.dispose()

    asyncio.run(_vacuum())


if __name__ == "__main__":  # pragma: no cover - CLI entrypoint
    app()
