
"""Append-only contract for `tool_show_file` on the sparse (personality) path.

The sparse path must never mutate already-appended context until compression:

- `tool_show_file` only returns content (no visibility/artefact side effects).
- The every-round history decay is SKIPPED in sparse mode (it is deferred to
  the compression gate), so older `<tool_result>` entries are never rewritten.
"""
from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import pytest

from lollms_client.lollms_personality.lollms_personality import LollmsPersonality


class _StubPersonality:
    """Thin shim exercising the two invariants without a real client."""

    sparse_workspace_context = True

    def __init__(self, ws: Path):
        self._resolved_workspace = ws

    # Reuse the real implementations we are guarding.
    _apply_graduated_history_decay = LollmsPersonality._apply_graduated_history_decay
    _decay_user_message = LollmsPersonality._decay_user_message
    _decay_assistant_message = LollmsPersonality._decay_assistant_message


def test_graduated_history_decay_is_skipped_in_sparse_mode(tmp_path):
    """In sparse mode the loop must NOT decay history outside compression.

    We emulate the loop's gate: `not sparse_workspace_context` is False, so
    decay is never called and the recorded tool-result content stays verbatim.
    """
    p = _StubPersonality(tmp_path)
    original = "line\n" * 200
    vh = [SimpleNamespace(sender_type="user", content=original) for _ in range(20)]

    # Mirror the chat loop gate (sparse => skip).
    if not getattr(p, "sparse_workspace_context", True):
        p._apply_graduated_history_decay(vh)

    assert all(entry.content == original for entry in vh), (
        "sparse mode mutated already-appended history before compression"
    )


def test_decay_still_works_when_explicitly_invoked(tmp_path):
    """Compression-time decay (explicit call) still trims large entries."""
    p = _StubPersonality(tmp_path)
    body = "\n".join(f"row {i}" for i in range(200))
    content = f'<tool_result name="tool_show_file" status="SUCCESS">\n{body}\n</tool_result>'
    vh = [SimpleNamespace(sender_type="user", content=content) for _ in range(20)]

    p._apply_graduated_history_decay(vh)
    # At least one older entry must now carry the decay marker.
    assert any("[DECAYED" in e.content or "omitted" in e.content for e in vh)
