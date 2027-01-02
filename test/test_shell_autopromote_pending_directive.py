
"""A long shell command that outlives the foreground window is promoted to a
background job. The model must be told to POLL (not that "the task is DONE"),
and the tool itself now gives a short grace window so a build finishing just
after the timeout still returns its real output inline."""
from __future__ import annotations

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from lollms_client.tools_bindings.lcp.default_tools.system_shell import TOOLS as SHELL


def test_foreground_default_is_generous_but_bounded():
    assert SHELL._FOREGROUND_DEFAULT_TIMEOUT >= 300.0
    assert SHELL._FOREGROUND_DEFAULT_TIMEOUT <= SHELL._FOREGROUND_MAX_TIMEOUT
    assert SHELL._PROMOTED_GRACE_WAIT > 0.0


def test_promoted_payload_marks_result_as_pending():
    """The auto-promoted payload must announce it has NOT collected output."""
    src = (ROOT / "src/lollms_client/tools_bindings/lcp/default_tools/system_shell/TOOLS.py").read_text(
        encoding="utf-8"
    )
    assert 'payload["waiting_for_result"] = True' in src
    assert "RESULT NOT YET AVAILABLE" in src
    assert "tool_poll_shell_job" in src


def test_personality_emits_poll_directive_for_background_shell():
    """Both tool-result branches must special-case a still-running background
    job instead of telling the model 'the task is DONE'."""
    src = (ROOT / "src/lollms_client/lollms_personality/lollms_personality.py").read_text(
        encoding="utf-8"
    )
    assert src.count("waiting_for_result") >= 2
    assert src.count("RUNNING IN BACKGROUND") >= 2
    assert "tool_poll_shell_job(job_id=" in src
