
"""Greeting fast-path must surface the user's name from USER memory."""

from __future__ import annotations

import importlib
import os
from pathlib import Path

import pytest

from lollms_client.lollms_tiered_memory import SCOPE_GLOBAL, TieredMemory


def _personality_with(tm):
    from lollms_client.lollms_personality.lollms_personality import LollmsPersonality
    p = LollmsPersonality.__new__(LollmsPersonality)
    object.__setattr__(p, "_tiered_memory", tm)
    return p


def test_greeting_uses_user_name_from_user_memory(tmp_path, monkeypatch):
    monkeypatch.setenv("LOLLMS_DATA_DIR", str(tmp_path / "d1"))
    tm = TieredMemory(workspace_path=str(tmp_path))
    tm.remember("The user's name is Saif.", scope=SCOPE_GLOBAL,
                tags=["#user_name", "#identity"], importance=0.95, pump=True)
    p = _personality_with(tm)
    assert "Saif" in p._personalized_greeting()


def test_greeting_without_user_memory_stays_generic(tmp_path, monkeypatch):
    monkeypatch.setenv("LOLLMS_DATA_DIR", str(tmp_path / "d2"))
    tm = TieredMemory(workspace_path=str(tmp_path))
    p = _personality_with(tm)
    g = p._personalized_greeting()
    assert g.startswith("Hello!")
    assert "Saif" not in g
