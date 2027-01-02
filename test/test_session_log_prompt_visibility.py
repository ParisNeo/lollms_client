
"""Multi-agent session logging: prompts (system + task) go to
<workspace>/.lollms/logs/multi_agent_*.log when enabled, and the worker spawn
exposes the exact system/task prompt so the operator can verify what each
sub-agent received."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lollms_client.lollms_agentic.session_log import (
    SessionLogger,
    get_session_logger,
    start_session_log,
    stop_session_log,
)


def test_start_log_creates_file_under_workspace_dot_lollms(tmp_path):
    lg = start_session_log(str(tmp_path))
    try:
        assert lg.path is not None
        assert ".lollms" in str(lg.path)
        assert "logs" in str(lg.path)
        lg.block("WORKER", "worker_1 SYSTEM PROMPT", "You are a worker.")
        lg.block("WORKER", "worker_1 TASK PROMPT", "Do the thing.")
        lg.log("WORKER", "worker_1: rounds=10 model=coder")
        lg.close()
        text = Path(lg.path).read_text(encoding="utf-8")
        assert "worker_1 SYSTEM PROMPT" in text
        assert "You are a worker." in text
        assert "Do the thing." in text
        assert "rounds=10" in text
    finally:
        stop_session_log()


def test_logger_disabled_is_noop(tmp_path):
    lg = SessionLogger(None)
    assert lg.enabled is False
    lg.log("x", "y")            # must not raise
    lg.block("x", "t", "body")
    lg.close()


def test_get_session_logger_returns_none_after_stop(tmp_path):
    start_session_log(str(tmp_path))
    assert get_session_logger() is not None
    stop_session_log()
    assert get_session_logger() is None


def test_worker_spawn_meta_carries_prompts():
    """The harness worker spawn must be able to surface the prompts."""
    src = Path(__file__).resolve().parents[1] / "src/lollms_client/lollms_agentic/harness.py"
    text = src.read_text(encoding="utf-8")
    assert "_worker_sys_prompt = WORKER_SYSTEM_PROMPT" in text
    assert "ma_show_prompts" in text
    assert "get_session_logger" in text
    assert "TASK PROMPT" in text
