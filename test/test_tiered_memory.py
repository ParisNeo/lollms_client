
"""Tests for the three-tier persistent memory (global / personality / project)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lollms_client.lollms_tiered_memory import (
    ALL_SCOPES,
    SCOPE_GLOBAL,
    SCOPE_PERSONALITY,
    SCOPE_PROJECT,
    TieredMemory,
    build_finding_instructions,
    parse_finding_tags,
    strip_finding_tags,
)


def _make(tmp_path):
    ws = tmp_path / "ws"
    ws.mkdir()
    return TieredMemory(workspace_path=ws, data_dir=tmp_path / "data")


def test_three_scopes_have_distinct_stores(tmp_path):
    tm = _make(tmp_path)
    for scope in ALL_SCOPES:
        assert tm.get_store(scope) is not None
    # distinct databases for global / personality / project
    dbs = {scope: str(tm._scope_db_url(scope)) for scope in ALL_SCOPES}
    assert len(set(dbs.values())) == 3
    assert ".lollms/lollms_code" in dbs[SCOPE_PROJECT].replace("\\", "/")


def test_remember_and_search_per_scope(tmp_path):
    tm = _make(tmp_path)
    tm.remember("The user is Saif", scope=SCOPE_GLOBAL, tags=["identity"], importance=1.0)
    tm.remember("Prefers dark themes", scope=SCOPE_PERSONALITY, tags=["ui"], importance=0.8)
    tm.save_finding("Build uses make not ninja", scope=SCOPE_PROJECT, tags=["build"])
    assert tm.search("dark themes", scope=SCOPE_PERSONALITY)
    assert tm.search("build make", scope=SCOPE_PROJECT)
    # searching all scopes tags results with their scope
    all_hits = tm.search("user", scope="all")
    assert all("scope" in h for h in all_hits)


def test_objectives_survive_and_reinject(tmp_path):
    tm = _make(tmp_path)
    tm.set_objectives(["Implement tiered memory", "Never lose findings"], scope=SCOPE_PROJECT)
    objs = tm.get_objectives(scope=SCOPE_PROJECT)
    assert objs, "objectives must be retrievable"
    assert "Implement tiered memory" in objs[0]["content"]
    blocks = tm.build_context_blocks("anything")
    assert "ACTIVE TASK OBJECTIVES" in blocks
    assert "Implement tiered memory" in blocks


def test_context_blocks_include_top_important_without_query(tmp_path):
    tm = _make(tmp_path)
    tm.remember("The user's name is Saif", scope=SCOPE_GLOBAL, importance=1.0)
    tm.save_finding("The API base is /v2", scope=SCOPE_PROJECT)
    blocks = tm.build_context_blocks("")  # no query -> still inject durable memory
    assert "GLOBAL MEMORY" in blocks
    assert "PROJECT MEMORY" in blocks


def test_finding_tag_grammar_roundtrip():
    text = 'Intro <finding scope="project" tags="arch,decision" importance="0.9">Use make</finding> outro'
    parsed = parse_finding_tags(text)
    assert parsed == [{"scope": "project", "tags": ["arch", "decision"], "importance": 0.9, "content": "Use make"}]
    stripped = strip_finding_tags(text)
    assert "<finding" not in stripped and "Use make" not in stripped


def test_finding_instructions_teach_three_scopes():
    instr = build_finding_instructions()
    for token in ("global", "personality", "project", "<finding"):
        assert token in instr


def test_personality_and_discussion_expose_save_finding():
    from lollms_client.lollms_discussion._mixin_memory import MemoryMixin
    assert hasattr(MemoryMixin, "save_finding")
    assert hasattr(MemoryMixin, "set_objectives")
    import lollms_client.lollms_personality.lollms_personality as lp
    source = Path(lp.__file__).read_text(encoding="utf-8")
    assert "tool_save_finding" in source and "tool_recall_memory" in source
    assert "save_finding" in source
