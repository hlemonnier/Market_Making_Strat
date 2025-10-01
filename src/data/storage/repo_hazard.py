"""Persistence helpers for hazard calibration artefacts."""
from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime
from typing import Any, Mapping

from sqlalchemy import select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.ext.asyncio import AsyncEngine
from sqlalchemy.exc import ProgrammingError

from calibration.hazard_eval import HazardEvalReport
from calibration.hazard_fit import HazardFitResult
from data.storage import models as m


@dataclass(slots=True)
class HazardPersistence:
    """Wrapper to persist hazard fits and evaluations."""

    engine: AsyncEngine

    async def insert_fit(
        self,
        *,
        symbol: str,
        fit: HazardFitResult,
        dataset_start: datetime | None,
        dataset_end: datetime | None,
        notes: str | None = None,
    ) -> int:
        payload = {
            "symbol": symbol.upper(),
            "dt_ms": fit.dt_ms,
            "rho_min": fit.rho_min,
            "rho_max": fit.rho_max,
            "coeffs": fit.to_dict(),
            "dataset_start": dataset_start,
            "dataset_end": dataset_end,
            "notes": notes,
        }
        stmt = insert(m.hazard_fit).values(payload).returning(m.hazard_fit.c.id)
        async with self.engine.begin() as conn:
            result = await conn.execute(stmt)
            row = result.first()
        return int(row[0]) if row else 0

    async def insert_eval(
        self,
        *,
        symbol: str,
        fit_id: int | None,
        report: HazardEvalReport,
        dataset_start: datetime | None,
        dataset_end: datetime | None,
        notes: str | None = None,
    ) -> int:
        payload = {
            "symbol": symbol.upper(),
            "fit_id": fit_id,
            "metrics": report.to_dict(),
            "dataset_start": dataset_start,
            "dataset_end": dataset_end,
            "notes": notes,
        }
        stmt = insert(m.hazard_eval).values(payload).returning(m.hazard_eval.c.id)
        async with self.engine.begin() as conn:
            result = await conn.execute(stmt)
            row = result.first()
        return int(row[0]) if row else 0

    async def latest_fit(self, symbol: str) -> HazardFitResult | None:
        stmt = (
            select(m.hazard_fit)
            .where(m.hazard_fit.c.symbol == symbol.upper())
            .order_by(m.hazard_fit.c.created_at.desc())
            .limit(1)
        )
        try:
            async with self.engine.connect() as conn:
                result = await conn.execute(stmt)
                row = result.first()
        except ProgrammingError as exc:  # table missing or not migrated
            if "hazard_fit" in str(exc.orig):  # type: ignore[attr-defined]
                return None
            raise
        if row:
            return HazardFitResult.from_dict(row._mapping["coeffs"])
        return None


__all__ = ["HazardPersistence"]
