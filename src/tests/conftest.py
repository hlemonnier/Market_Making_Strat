"""Default environment of every test."""

from __future__ import annotations

import pytest

from core.config import get_app_config


@pytest.fixture(autouse=True)
def _provide_default_env(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://test_user:test_pass@localhost:5432/mm_sim")
    monkeypatch.delenv("SYMBOLS", raising=False)
    get_app_config.cache_clear()
    yield
    get_app_config.cache_clear()
