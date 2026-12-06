"""Test configuration: inline verification (no worker processes) and an isolated feedback file."""

from __future__ import annotations

import os

os.environ.setdefault("HG_VERIFY_MODE", "inline")

import pytest
from fastapi.testclient import TestClient

from backend.app.core.config import get_settings


@pytest.fixture
def feedback_path(tmp_path, monkeypatch):
    path = tmp_path / "feedback.jsonl"
    monkeypatch.setenv("HG_FEEDBACK_PATH", str(path))
    get_settings.cache_clear()
    yield path
    get_settings.cache_clear()


@pytest.fixture
def client(feedback_path):
    from backend.app.main import create_app

    with TestClient(create_app()) as c:
        yield c
