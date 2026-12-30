
"""Tests for the unified drone workspace (``.lollms/<drone>/``) and sub-workspace."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from lollms_client.drone_workspace import (
    SubWorkspaceManager,
    drone_home,
    drone_root,
    migrate_legacy_drone_dirs,
    sub_workspace_dir,
)


def test_layout_is_under_one_dot_lollms_root(tmp_path):
    assert drone_root(tmp_path) == tmp_path / ".lollms"
    assert drone_home(tmp_path, "lollms_code") == tmp_path / ".lollms" / "lollms_code"
    assert sub_workspace_dir(tmp_path, "lollms_shell") == tmp_path / ".lollms" / "lollms_shell" / "sub_workspace"


def test_legacy_folder_is_migrated_and_removed(tmp_path):
    legacy = tmp_path / ".lollms_code"
    (legacy / "sub_workspace").mkdir(parents=True)
    (legacy / "sub_workspace" / "guide.md").write_text("guide", encoding="utf-8")

    migrated = migrate_legacy_drone_dirs(tmp_path)

    assert "lollms_code" in migrated
    assert (tmp_path / ".lollms" / "lollms_code" / "sub_workspace" / "guide.md").read_text(encoding="utf-8") == "guide"
    assert not legacy.exists()


def test_sub_workspace_files_are_unloaded_by_default_and_loadable(tmp_path):
    m = SubWorkspaceManager(tmp_path, drone="lollms_code")
    m.save_text_file("docs/spec.md", "The specification")

    listed = m.list_files()
    assert [f["rel_path"] for f in listed] == ["docs/spec.md"]
    assert listed[0]["is_loaded"] is False
    assert m.get_loaded_files() == set()

    assert m.load_file("docs/spec.md") is True
    assert m.get_loaded_files() == {"docs/spec.md"}
    block = m.build_context_block()
    assert "[C]" in block and "The specification" in block

    assert m.unload_file("docs/spec.md") is True
    assert m.get_loaded_files() == set()


def test_each_drone_has_its_own_isolated_sub_workspace(tmp_path):
    m_code = SubWorkspaceManager(tmp_path, drone="lollms_code")
    m_shell = SubWorkspaceManager(tmp_path, drone="lollms_shell")
    m_code.save_text_file("only_code.md", "code")
    m_shell.save_text_file("only_shell.md", "shell")

    assert [f["rel_path"] for f in m_code.list_files()] == ["only_code.md"]
    assert [f["rel_path"] for f in m_shell.list_files()] == ["only_shell.md"]
