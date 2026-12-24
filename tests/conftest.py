"""Pytest fixtures keeping unit/CLI tests isolated from the user's live ~/.cache/deepzero/cache.db."""

from __future__ import annotations

from pathlib import Path

import pytest

import deepzero.cache as cache_mod


@pytest.fixture(autouse=True)
def _isolate_sqlite_cache(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(cache_mod, "DEFAULT_CACHE_PATH", tmp_path / "test_cache.db")
