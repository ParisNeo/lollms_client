
"""Tests for the three memory areas and per-user isolation of USER memory."""

from __future__ import annotations

import os
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def _tiered(workspace=None, user_id=None, **kw):
    from lollms_client.lollms_tiered_memory import TieredMemory
    return TieredMemory(workspace_path=workspace, user_id=user_id, **kw)


def test_user_memory_is_isolated_per_user(tmp_path):
    from lollms_client.lollms_tiered_memory import SCOPE_GLOBAL

    alice = _tiered(data_dir=tmp_path, user_id="alice")
    bob = _tiered(data_dir=tmp_path, user_id="bob")

    assert alice._scope_db_url(SCOPE_GLOBAL) != bob._scope_db_url(SCOPE_GLOBAL)
    assert "users" in alice._scope_db_url(SCOPE_GLOBAL)

    alice.remember("Alice prefers vim", scope=SCOPE_GLOBAL)
    bob.remember("Bob prefers emacs", scope=SCOPE_GLOBAL)

    assert [m["content"] for m in alice.list_scope(SCOPE_GLOBAL)] == ["Alice prefers vim"]
    assert [m["content"] for m in bob.list_scope(SCOPE_GLOBAL)] == ["Bob prefers emacs"]


def test_project_and_personality_are_not_per_user(tmp_path):
    from lollms_client.lollms_tiered_memory import SCOPE_PERSONALITY, SCOPE_PROJECT

    ws = tmp_path / "proj"
    alice = _tiered(workspace=ws, data_dir=tmp_path, user_id="alice")
    bob = _tiered(workspace=ws, data_dir=tmp_path, user_id="bob")

    assert alice._scope_db_url(SCOPE_PROJECT) == bob._scope_db_url(SCOPE_PROJECT)
    assert alice._scope_db_url(SCOPE_PERSONALITY) == bob._scope_db_url(SCOPE_PERSONALITY)


def test_shared_store_when_no_user_id(tmp_path):
    from lollms_client.lollms_tiered_memory import SCOPE_GLOBAL

    shared = _tiered(data_dir=tmp_path)
    assert shared.is_user_scoped is False
    assert "users" not in shared._scope_db_url(SCOPE_GLOBAL)


def test_set_user_id_reroutes_user_memory(tmp_path):
    from lollms_client.lollms_tiered_memory import SCOPE_GLOBAL

    tm = _tiered(data_dir=tmp_path, user_id="alice")
    before = tm._scope_db_url(SCOPE_GLOBAL)
    tm.set_user_id("bob")
    after = tm._scope_db_url(SCOPE_GLOBAL)
    assert before != after
    assert tm.user_id == "bob"


def test_strict_user_isolation_guard_on_discussion():
    from lollms_client.lollms_discussion._mixin_memory import MemoryMixin

    class Fake(MemoryMixin):
        pass

    fake = Fake()
    fake._tiered_memory = _tiered(data_dir=tempfile.mkdtemp())   # shared, no user_id
    fake.strict_user_isolation = True

    try:
        fake._check_user_routing("global")
        assert False, "expected PermissionError"
    except PermissionError:
        pass

    fake.strict_user_isolation = False
    fake._check_user_routing("global")   # only warns
