
"""Tests for deterministic USER-fact capture and the two-step /forget flow."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))


def test_name_declaration_is_captured_as_user_fact():
    from lollms_client.lollms_personality.lollms_personality import _extract_explicit_user_facts

    assert _extract_explicit_user_facts("my name is saif") == ["The user's name is Saif."]
    assert _extract_explicit_user_facts("Hi, I'm Saif") == ["The user's name is Saif."]
    assert _extract_explicit_user_facts("call me Sam") == ["The user's name is Sam."]


def test_preference_and_nonfacts():
    from lollms_client.lollms_personality.lollms_personality import _extract_explicit_user_facts

    pref = _extract_explicit_user_facts("I prefer terse answers")
    assert pref and pref[0].startswith("The user said:")
    assert _extract_explicit_user_facts("what can you do?") == []
    assert _extract_explicit_user_facts("hello") == []
    assert _extract_explicit_user_facts("fix the build") == []


def test_useless_memories_are_rejected():
    """Ephemeral requests and output-protocol instructions must never be stored."""
    from lollms_client.lollms_personality.lollms_personality import (
        _is_durable_project_fact,
        _is_useless_memory,
    )

    junk = [
        "The user asked to explain the code.",
        "User wants to add feature X",
        "The user requires an immediate adherence to a strict output protocol "
        "where the functional XML tag must be the FIRST token of the reply.",
    ]
    for s in junk:
        assert _is_useless_memory(s), s
        assert not _is_durable_project_fact(s), s

    keep = [
        "The build system is `make`, not ninja.",
        "Tests live in `test/`, run via `pytest -q`.",
    ]
    for s in keep:
        assert not _is_useless_memory(s), s
        assert _is_durable_project_fact(s), s


def test_forget_tier_parsing():
    from lollms_client.apps.lollms_code.cli import _pick_forget_tier

    assert _pick_forget_tier("user") == "user"
    assert _pick_forget_tier("U 3") == "user"
    assert _pick_forget_tier("personality") == "personality"
    assert _pick_forget_tier("project") == "project"
    assert _pick_forget_tier("all") == "all"
