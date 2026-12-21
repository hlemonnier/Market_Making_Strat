"""Test configuration ensuring project sources are importable from any cwd."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from core.config import get_app_config

SRC_PATH = Path(__file__).resolve().parents[2] / "src"
if str(SRC_PATH) not in sys.path:
    sys.path.insert(0, str(SRC_PATH))


@pytest.fixture(autouse=True)
def _provide_default_env(monkeypatch):
    monkeypatch.setenv("DATABASE_URL", "postgresql://test_user:test_pass@localhost:5432/mm_sim")
    monkeypatch.delenv("SYMBOLS", raising=False)
    get_app_config.cache_clear()
    yield
    get_app_config.cache_clear()
