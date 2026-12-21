
"""Hydrate-once memory contract: hydrate from the first prompt, then recall on demand."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lollms_client.lollms_discussion._mixin_memory import MemoryMixin


class _StubManager:
    def __init__(self):
        self.deep_pulls = []
        self.decays = 0

    def apply_decay(self):
        self.decays += 1

    def auto_pull_deep_memories(self, q):
        self.deep_pulls.append(q)

    def enforce_budget(self, token_counter=None):
        pass

    def build_working_zone(self, token_counter=None):
        return ""

    def build_handles_zone(self, token_counter=None):
        return ""


class _Harness(MemoryMixin):
    pass


def _harness(mm=None):
    h = _Harness()
    h._init_memory(mm)
    return h


def test_hydrate_runs_deep_pull_exactly_once():
    mm = _StubManager()
    h = _harness(mm)
    h.hydrate_memory_once("first prompt about build tooling", mm)
    assert mm.deep_pulls == ["first prompt about build tooling"]
    # later calls do not re-search
    h.hydrate_memory_once("second prompt", mm)
    h.hydrate_memory_once("third prompt", mm)
    assert mm.deep_pulls == ["first prompt about build tooling"]


def test_build_context_block_uses_frozen_snapshot_after_hydration():
    mm = _StubManager()
    h = _harness(mm)
    object.__setattr__(h, '_hydrated_memory_block', "=== PROJECT MEMORY ===\n- frozen fact")
    object.__setattr__(h, '_memory_hydrated', True)
    block = h._build_memory_context_block(mm)
    assert "frozen fact" in block
    # frozen snapshot is repeated verbatim on subsequent calls
    assert h._build_memory_context_block(mm) == block


def test_pre_turn_skips_deep_pull_once_hydrated():
    mm = _StubManager()
    h = _harness(mm)
    # not hydrated yet -> deep pull happens once
    h._memory_pre_turn(mm, user_message="hello", enable_deep_memory_pulling=True)
    assert mm.deep_pulls == ["hello"]
    # now hydrated -> no further deep pulls
    h._memory_pre_turn(mm, user_message="again", enable_deep_memory_pulling=True)
    h._memory_pre_turn(mm, user_message="and again", enable_deep_memory_pulling=True)
    assert mm.deep_pulls == ["hello"]
    # decay still runs each turn
    assert mm.decays >= 1
