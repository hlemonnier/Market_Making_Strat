"""Runtime helpers to manage session lifecycle and metadata."""

from __future__ import annotations

import hashlib
import json
import subprocess
import uuid
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Mapping

from core.config import PROJECT_ROOT, AppConfig, Settings
from data.storage.repo import MarketDataRepository


def _now_utc() -> datetime:
    """Return the current UTC timestamp with tzinfo."""

    return datetime.now(tz=timezone.utc)


def _json_default(value: Any) -> Any:
    """Best-effort serializer for hashing config payloads."""

    if isinstance(value, datetime):
        return value.astimezone(timezone.utc).isoformat()
    if isinstance(value, Path):
        return str(value)
    if hasattr(value, "model_dump"):
        return value.model_dump()  # type: ignore[no-any-return]
    if isinstance(value, Mapping):
        return dict(value)
    raise TypeError(f"Unsupported value for JSON hashing: {value!r}")


def _hash_payload(payload: Mapping[str, Any]) -> str:
    """Stable SHA-256 hash of a mapping."""

    encoded = json.dumps(payload, sort_keys=True, default=_json_default).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _resolve_git_revision(root: Path) -> str | None:
    """Return the current git HEAD SHA if available."""

    try:
        result = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=False,
            capture_output=True,
            text=True,
        )
    except Exception:
        return None
    if result.returncode != 0:
        return None
    sha = result.stdout.strip()
    return sha or None


@dataclass(slots=True)
class RunManager:
    """Manage lifecycle metadata for a strategy session run."""

    repo: MarketDataRepository | None
    settings: Settings
    app_config: AppConfig
    symbol: str
    mode: str
    strategy_config: Mapping[str, Any]
    hazard_fit_id: int | None = None
    notes: str | None = None
    run_uuid: uuid.UUID = field(init=False)
    run_id: str = field(init=False)
    started_at: datetime = field(init=False)
    ended_at: datetime | None = field(default=None, init=False)
    config_hash: str = field(init=False)
    code_rev: str | None = field(init=False)
    global_seed: str | None = field(init=False)
    deterministic: bool = field(init=False)
    hazard_mode: str | None = field(init=False)
    _registered: bool = field(default=False, init=False)
    _runtime_stats: dict[str, Any] = field(default_factory=dict, init=False)

    def __post_init__(self) -> None:
        self.run_uuid = uuid.uuid4()
        self.run_id = str(self.run_uuid)
        self.started_at = _now_utc()
        payload = dict(self.strategy_config) if self.strategy_config else {}
        self.config_hash = _hash_payload(payload)
        self.code_rev = _resolve_git_revision(PROJECT_ROOT)
        seed = self.app_config.global_seed
        self.global_seed = str(seed) if seed is not None else None
        self.deterministic = bool(self.app_config.deterministic)
        self.hazard_mode = getattr(self.app_config, "hazard_mode", None)
        self.symbol = self.symbol.upper()

    @property
    def runtime_stats(self) -> Mapping[str, Any]:
        return self._runtime_stats

    def update_stats(self, **values: Any) -> None:
        """Merge runtime metrics captured during the session."""

        self._runtime_stats.update(values)

    async def register(self) -> None:
        """Persist run metadata to storage at start."""

        if self._registered:
            return
        if self.repo is None:
            self._registered = True
            return
        await self.repo.register_run(
            run_uuid=self.run_uuid,
            started_at=self.started_at,
            symbol=self.symbol,
            mode=self.mode,
            deterministic=self.deterministic,
            global_seed=self.global_seed,
            hazard_fit_id=self.hazard_fit_id,
            code_rev=self.code_rev,
            config_hash=self.config_hash,
            notes=self.notes,
        )
        self._registered = True

    async def complete(self, *, notes: str | None = None) -> None:
        """Mark the run as completed and persist end timestamp."""

        if not self._registered:
            await self.register()
        if self.ended_at is None:
            self.ended_at = _now_utc()
        if self.repo is None:
            return
        final_notes = notes or self.notes
        await self.repo.complete_run(self.run_uuid, ended_at=self.ended_at, notes=final_notes)

    @property
    def duration_seconds(self) -> float:
        end = self.ended_at or _now_utc()
        return max((end - self.started_at).total_seconds(), 0.0)


__all__ = ["RunManager"]
