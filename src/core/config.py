"""Configuration helpers for the mm-sim project."""

from __future__ import annotations

import os
from datetime import datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Iterable, List

import yaml
from pydantic import AliasChoices, Field, field_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_DIR = PROJECT_ROOT / "configs"
_DEFAULT_SYMBOL = "BTCUSDC"


@lru_cache(maxsize=32)
def load_config(name: str) -> dict[str, Any]:
    """Load a YAML document from the shared configuration directory."""

    file_name = f"{name}.yml"
    return _load_yaml(CONFIG_DIR / file_name)


def _load_yaml(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Missing configuration file: {path}")
    with path.open("r", encoding="utf-8") as fh:
        return yaml.safe_load(fh) or {}


def _expand(value: str | None) -> str | None:
    if value is None:
        return None
    return os.path.expandvars(value)


def parse_datetime(value: Any) -> datetime | None:
    if value in (None, "", 0):
        return None
    if isinstance(value, datetime):
        return value
    if isinstance(value, (int, float)):
        # Assume seconds
        return datetime.fromtimestamp(value)
    if isinstance(value, str):
        candidate = value.strip()
        if not candidate:
            return None
        if candidate.endswith("Z"):
            candidate = candidate[:-1] + "+00:00"
        try:
            return datetime.fromisoformat(candidate)
        except ValueError as exc:  # pragma: no cover - validation guard
            raise ValueError(f"Invalid datetime value: {value!r}") from exc
    raise TypeError(f"Unsupported datetime value: {value!r}")


def ensure_async_driver(dsn: str) -> str:
    """Ensure the SQLAlchemy URL uses the asyncpg driver when targeting Postgres."""

    if dsn.startswith("postgres://"):
        dsn = "postgresql://" + dsn[len("postgres://") :]
    if dsn.startswith("postgresql://"):
        dsn = "postgresql+asyncpg://" + dsn[len("postgresql://") :]
    if dsn.startswith("postgresql+asyncpg://"):
        # asyncpg takes the same values as libpq's sslmode, but under the name ssl.
        base, separator, query = dsn.partition("?")
        options = [
            "ssl=" + option[len("sslmode=") :] if option.startswith("sslmode=") else option
            for option in query.split("&")
        ]
        dsn = base + separator + "&".join(options)
    return dsn


class AppConfig(BaseSettings):
    """Environment-driven configuration shared across the application."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="allow",
        populate_by_name=True,
    )

    db_enabled: bool = Field(
        default=True,
        validation_alias=AliasChoices("DB_ENABLED", "db_enabled"),
    )
    pg_host: str | None = Field(default=None, alias="PGHOST")
    pg_port: int | None = Field(default=None, alias="PGPORT")
    pg_database: str | None = Field(default=None, alias="PGDATABASE")
    pg_user: str | None = Field(default=None, alias="PGUSER")
    pg_password: str | None = Field(default=None, alias="PGPASSWORD")
    pg_sslmode: str | None = Field(default=None, alias="PGSSLMODE")

    database_url: str | None = Field(default=None, alias="DATABASE_URL")

    app_env: str = Field(default="dev", alias="APP_ENV")
    timezone: str = Field(default="UTC", alias="APP_TIMEZONE")

    replay_speed: float = Field(default=1.0, alias="REPLAY_SPEED")
    replay_from: datetime | None = Field(default=None, alias="REPLAY_FROM")
    replay_to: datetime | None = Field(default=None, alias="REPLAY_TO")

    symbols: List[str] | str | None = Field(default=None, alias="SYMBOLS")

    global_seed: int | None = Field(default=None, alias="GLOBAL_SEED")
    deterministic: bool = Field(default=False, alias="DETERMINISTIC")
    hazard_mode: str = Field(default="strict", alias="HAZARD_MODE")

    @field_validator("database_url", mode="before")
    @classmethod
    def _expand_database_url(cls, value: Any) -> Any:
        if isinstance(value, str):
            return _expand(value)
        return value

    @field_validator("symbols", mode="before")
    @classmethod
    def _parse_symbols(cls, value: Any) -> list[str]:
        if value in (None, "", []):
            return []
        if isinstance(value, str):
            raw = value.replace(";", ",")
            parts = [part.strip().upper() for part in raw.split(",") if part.strip()]
            return parts
        if isinstance(value, Iterable):
            return [str(item).strip().upper() for item in value if str(item).strip()]
        raise TypeError(f"Unsupported SYMBOLS value {value!r}")

    @field_validator("replay_from", "replay_to", mode="before")
    @classmethod
    def _parse_replay_bounds(cls, value: Any) -> datetime | None:
        return parse_datetime(value)

    @field_validator("deterministic", "db_enabled", mode="before")
    @classmethod
    def _parse_bool(cls, value: Any) -> bool:
        if isinstance(value, bool):
            return value
        if value in (None, "", 0, "0", "false", "False", "no", "NO"):
            return False
        return True

    @property
    def resolved_database_url(self) -> str:
        if not self.db_enabled:
            raise RuntimeError("Database usage disabled via configuration")
        if self.database_url:
            return self.database_url
        components = [self.pg_user, self.pg_password, self.pg_host, self.pg_port, self.pg_database]
        if any(item is None for item in components):
            raise ValueError("DATABASE_URL is not set and PG* components are incomplete")
        sslmode = self.pg_sslmode or "disable"
        return (
            f"postgresql://{self.pg_user}:{self.pg_password}@{self.pg_host}:{self.pg_port}/"
            f"{self.pg_database}?sslmode={sslmode}"
        )

    @property
    def async_database_url(self) -> str:
        return ensure_async_driver(self.resolved_database_url)

    @property
    def primary_symbol(self) -> str:
        return (self.symbols[0] if self.symbols else _DEFAULT_SYMBOL).upper()

    @property
    def symbol_list(self) -> list[str]:
        if self.symbols:
            return [symbol.upper() for symbol in self.symbols]
        return [_DEFAULT_SYMBOL]


@lru_cache(maxsize=1)
def _load_app_defaults() -> dict[str, Any]:
    try:
        doc = load_config("paper")
    except FileNotFoundError:
        return {}
    if not isinstance(doc, dict):
        return {}
    paper_doc = doc.get("paper")
    if isinstance(paper_doc, dict) and "db_enabled" in paper_doc:
        return {"db_enabled": paper_doc["db_enabled"]}
    if "db_enabled" in doc:
        return {"db_enabled": doc["db_enabled"]}
    return {}


@lru_cache(maxsize=1)
def get_app_config() -> AppConfig:
    """Return the cached application configuration derived from configs + env vars."""

    defaults = _load_app_defaults()
    return AppConfig(**defaults)


class Settings(BaseSettings):
    """Composite application settings built from env vars + YAML profiles."""

    model_config = SettingsConfigDict(
        env_file=".env",
        env_file_encoding="utf-8",
        extra="allow",
        populate_by_name=True,
    )

    venue_key: str = Field(default="binance_spot", alias="VENUE")
    symbol: str = Field(default=_DEFAULT_SYMBOL)
    database_url: str | None = Field(default=None, alias="DATABASE_URL")
    db_enabled: bool = Field(
        default_factory=lambda: get_app_config().db_enabled,
        validation_alias=AliasChoices("DB_ENABLED", "db_enabled"),
    )
    log_level: str = Field(default="INFO")
    venue_config: dict[str, Any] = Field(default_factory=dict)
    symbol_meta: dict[str, Any] = Field(default_factory=dict)
    paper: dict[str, Any] = Field(default_factory=dict)
    strategy: dict[str, Any] = Field(default_factory=dict)

    @classmethod
    def load(cls, venue: str, *, symbol: str | None = None, root: Path | None = None) -> "Settings":
        """Load settings by merging env vars with YAML documents."""

        project_root = root or PROJECT_ROOT
        config_dir = project_root / "configs"
        symbols_cfg = _load_yaml(config_dir / "symbols.yml").get("symbols", {})
        venues_cfg = _load_yaml(config_dir / "venues.yml").get("venues", {})
        paper_cfg = _load_yaml(config_dir / "paper.yml").get("paper", {})
        strategy_cfg = _load_yaml(config_dir / "strategy.yml")

        symbol_key = symbol or (next(iter(symbols_cfg)) if symbols_cfg else _DEFAULT_SYMBOL)
        if venue not in venues_cfg:
            raise KeyError(f"Unknown venue '{venue}'. Check configs/venues.yml")
        if symbol_key not in symbols_cfg:
            raise KeyError(f"Unknown symbol '{symbol_key}'. Check configs/symbols.yml")

        env_cfg = get_app_config()

        data = {
            "venue_config": venues_cfg[venue],
            "venue_key": venue,
            "symbol": symbol_key,
            "symbol_meta": symbols_cfg[symbol_key],
            "paper": paper_cfg,
            "strategy": strategy_cfg,
            "database_url": env_cfg.resolved_database_url if env_cfg.db_enabled else None,
            "db_enabled": env_cfg.db_enabled,
        }
        return cls(**data)

    @property
    def database_dsn(self) -> str:
        if not self.database_url:
            raise RuntimeError("Database usage disabled; no DSN available")
        return ensure_async_driver(self.database_url)

    @property
    def database_enabled(self) -> bool:
        return bool(self.db_enabled and self.database_url)

    @property
    def app(self) -> AppConfig:
        return get_app_config()


__all__ = [
    "AppConfig",
    "Settings",
    "ensure_async_driver",
    "get_app_config",
    "load_config",
    "parse_datetime",
]
