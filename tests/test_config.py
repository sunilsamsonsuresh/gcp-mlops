"""Phase 0 checks: settings load without secrets, and missing settings fail clearly."""

import pytest

from app import config


def test_paths_point_inside_project():
    assert config.DATA_DIR.parent == config.PROJECT_ROOT
    assert config.MODELS_DIR.parent == config.PROJECT_ROOT


def test_require_fails_with_clear_message(monkeypatch):
    monkeypatch.delenv("SOME_MISSING_SETTING", raising=False)
    with pytest.raises(RuntimeError, match="SOME_MISSING_SETTING"):
        config.require("SOME_MISSING_SETTING")


def test_require_returns_value(monkeypatch):
    monkeypatch.setenv("SOME_SETTING", "abc")
    assert config.require("SOME_SETTING") == "abc"
