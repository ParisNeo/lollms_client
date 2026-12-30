
"""Tests for relevance-gated, tracked memory hydration (personality + discussion)."""

from __future__ import annotations

import os
from pathlib import Path

import pytest

from lollms_client.lollms_tiered_memory import (
    SCOPE_GLOBAL,
    SCOPE_PROJECT,
    TieredMemory,
    format_hydration_report,
)


@pytest.fixture()
def tiered(tmp_path, monkeypatch):
    monkeypatch.setenv("LOLLMS_DATA_DIR", str(tmp_path / "data"))
    tm = TieredMemory(workspace_path=str(tmp_path))
    tm.remember("The user's name is Saif.", scope=SCOPE_GLOBAL, tags=["#user_name"], importance=0.95, pump=True)
    tm.remember("The build system is make, not ninja.", scope=SCOPE_PROJECT, tags=["#build"], importance=0.9)
    tm.remember("Tests live in test/ and run with pytest -q.", scope=SCOPE_PROJECT, tags=["#tests"], importance=0.8)
    return tm


def test_relevance_gate_only_hydrates_matching_memories(tiered):
    r = tiered.hydrate_for_prompt("please run the tests with pytest")
    contents = [h["content"] for h in r["hydrated"]]
    assert any("Tests live in test/" in c for c in contents)
    assert not any("make, not ninja" in c for c in contents)


def test_noise_query_does_not_hydrate_project_memories(tiered):
    r = tiered.hydrate_for_prompt("what is the weather today")
    scopes = {h["scope"] for h in r["hydrated"]}
    assert SCOPE_PROJECT not in scopes
    assert "Tests live" not in r["block"] and "make, not ninja" not in r["block"]


def test_already_hydrated_ids_are_not_returned_again(tiered):
    first = tiered.hydrate_for_prompt("how do I build the project")
    ids = [h["id"] for h in first["hydrated"]]
    assert ids
    second = tiered.hydrate_for_prompt("how do I build the project", already_hydrated=ids)
    assert second["hydrated"] == []


def test_hydration_report_lists_every_tier():
    line = format_hydration_report({"global": [1, 2], "personality": [], "project": [9]}, label="hydrated at chat start")
    assert "hydrated at chat start" in line
    assert "global=2" in line and "personality=0" in line and "project=1" in line


def test_discussion_delta_hydration_tracks_and_appends_once(tiered):
    from lollms_client.lollms_discussion import LollmsDiscussion

    disc = LollmsDiscussion.create_new(lollms_client=None)
    object.__setattr__(disc, "_tiered_memory", tiered)

    block = disc.hydrate_memory_delta("please run the tests with pytest")
    assert "Tests live in test/" in block
    # second identical call must not re-inject anything (already tracked)
    assert disc.hydrate_memory_delta("please run the tests with pytest") == ""
    # a different topic still works and is tracked separately
    b2 = disc.hydrate_memory_delta("how do I build the project")
    assert "make" in b2
