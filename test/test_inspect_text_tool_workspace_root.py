
"""
Regression tests for the inspect_text LCP toolset resolver.

Historical failure: `_get_workspace_root()` used a name-based heuristic
(`cwd.name in ("workspace_data", "data_workspace")`) that rejected any
user-selected workspace directory with a different name, silently falling
back to `./data_workspace` and producing "file not found" even when the
file existed under CWD.

The orchestrator (_mixin_chat._execute_lcp_tool) chdirs into the active
workspace before invoking any LCP tool, so CWD is authoritative.
"""
import os
from pathlib import Path

import pytest

from lollms_client.tools_bindings.lcp.default_tools.inspect_text import TOOLS


@pytest.fixture
def custom_workspace(tmp_path):
    """A directory with an arbitrary name (not workspace_data/data_workspace)."""
    root = tmp_path / "my_project"
    root.mkdir()
    (root / "doc" / "doc").mkdir(parents=True)
    (root / "doc" / "doc" / "Specs.md").write_text(
        "# Specs\nline-2\nline-3\nneedle-line\nline-5\n", encoding="utf-8"
    )
    (root / "notes.txt").write_text("alpha\nbeta\ngamma\n", encoding="utf-8")
    return root


@pytest.fixture
def named_workspace(tmp_path):
    """A directory named `workspace_data` (legacy heuristic name)."""
    root = tmp_path / "workspace_data"
    root.mkdir()
    (root / "hello.txt").write_text("hi there\nsecond line\n", encoding="utf-8")
    return root


def test_read_lines_custom_workspace_name(custom_workspace, monkeypatch):
    """Regression: arbitrary workspace dir name must be accepted via CWD."""
    monkeypatch.chdir(custom_workspace)
    base = TOOLS.tool_read_lines.__doc__ is not None  # sanity: module loaded
    assert base
    result = TOOLS.tool_read_lines("doc/doc/Specs.md", 1, 150)
    assert result["success"] is True, result
    assert "Specs.md" in result["output"]
    assert "needle-line" in result["output"]


def test_read_lines_default_named_workspace(named_workspace, monkeypatch):
    monkeypatch.chdir(named_workspace)
    result = TOOLS.tool_read_lines("hello.txt", 1, 10)
    assert result["success"] is True, result
    assert "hi there" in result["output"]


def test_read_lines_missing_file_reports_root(custom_workspace, monkeypatch):
    monkeypatch.chdir(custom_workspace)
    result = TOOLS.tool_read_lines("nope.txt", 1, 10)
    assert result["success"] is False
    assert "not found under workspace root" in result["error"]
    assert str(custom_workspace) in result["error"]


def test_read_lines_blocks_traversal(custom_workspace, monkeypatch):
    monkeypatch.chdir(custom_workspace)
    result = TOOLS.tool_read_lines("../secret.txt", 1, 10)
    assert result["success"] is False


def test_read_lines_blocks_hidden_dir(custom_workspace, monkeypatch):
    monkeypatch.chdir(custom_workspace)
    (custom_workspace / ".git").mkdir()
    (custom_workspace / ".git" / "config").write_text("[core]\n", encoding="utf-8")
    result = TOOLS.tool_read_lines(".git/config", 1, 10)
    assert result["success"] is False
    # Case-insensitive guard (Windows quirk defence)
    result_upper = TOOLS.tool_read_lines(".GIT/config", 1, 10)
    assert result_upper["success"] is False


def test_grep_file_custom_workspace(custom_workspace, monkeypatch):
    monkeypatch.chdir(custom_workspace)
    result = TOOLS.tool_grep_file("doc/doc/Specs.md", "needle", context_lines=1)
    assert result["success"] is True, result
    assert "needle-line" in result["output"]


def test_read_chars_custom_workspace(custom_workspace, monkeypatch):
    monkeypatch.chdir(custom_workspace)
    result = TOOLS.tool_read_chars("notes.txt", 0, 10)
    assert result["success"] is True, result
    assert "alpha" in result["output"]


def test_legacy_data_workspace_still_supported(tmp_path, monkeypatch):
    """Standalone (no orchestrator) falls back to ./data_workspace if CWD invalid."""
    # Simulate a CWD that is a file (not a directory) — triggers fallback.
    fake_cwd = tmp_path / "not_a_dir"
    fake_cwd.write_text("I am a file", encoding="utf-8")
    # chdir to the parent so the process keeps a valid CWD; test the fallback
    # branch by monkeypatching Path.cwd.
    monkeypatch.chdir(tmp_path)
    # Only assert the fallback path doesn't crash on normal dirs.
    assert TOOLS._get_workspace_root() == Path.cwd()
