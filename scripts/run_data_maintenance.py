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
                interval = f"{max(window.days, 0)} days"
                stmt = text(
                    f"DELETE FROM {window.table} WHERE {window.column} < (now() AT TIME ZONE 'UTC') - INTERVAL :window"
                )
                result = await conn.execute(stmt, {"window": interval})
                typer.echo(
                    f"{window.table}: removed {result.rowcount or 0} rows older than {interval}"
                )
            await conn.commit()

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
            today = date.today()
            for offset in targets:
                partition_day = today + timedelta(days=offset)
                start_iso, end_iso = _iso_start_end(partition_day)
                suffix = partition_day.strftime("%Y%m%d")
                for table in ("md_bbo", "md_l2_diff"):
                    partition = f"mm.{table}_p{suffix}"
                    stmt = text(
                        f"CREATE TABLE IF NOT EXISTS {partition} "
                        f"PARTITION OF mm.{table} FOR VALUES FROM (:start_ts) TO (:end_ts)"
                    )
                    await conn.execute(stmt, {"start_ts": start_iso, "end_ts": end_iso})
                    typer.echo(f"Ensured partition {partition} [{start_iso} → {end_iso})")
            await conn.commit()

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
                    "SELECT relname, n_dead_tup, reltuples "
                    "FROM pg_stat_user_tables WHERE schemaname = 'mm'"
                )
            )
            rows = stats.fetchall()

        def _needs_maintenance(row) -> bool:
            reltuples = max(float(row.reltuples or 0), 1.0)
            ratio = float(row.n_dead_tup or 0) / reltuples
            return ratio >= bloat_threshold

        targets = [row for row in rows if _needs_maintenance(row)]
        if not targets:
            typer.echo("No tables require vacuum.")
            return

        for row in targets:
            relname = row.relname
            qualified = f"mm.{_quote_ident(relname)}"
            typer.echo(f"VACUUM + REINDEX on {qualified} (dead tuples={row.n_dead_tup})")
            async with engine.connect() as conn:
                await conn.execution_options(isolation_level="AUTOCOMMIT").execute(
                    text(f"VACUUM (ANALYZE) {qualified}")
                )
                await conn.execution_options(isolation_level="AUTOCOMMIT").execute(
                    text(f"REINDEX TABLE {qualified}")
                )

    asyncio.run(_vacuum())


if __name__ == "__main__":  # pragma: no cover - CLI entrypoint
    app()
