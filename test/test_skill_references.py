
"""Tests for skill reference sub-files support (a skill's ``references/`` folder)."""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from lollms_client.lollms_personality.skills_manager import SkillsManager


def _make_skill(root: Path, name: str = "ref_skill", refs: dict | None = None) -> Path:
    """Create a skill directory on disk (SKILL.md + optional references/)."""
    skill_dir = root / name
    skill_dir.mkdir(parents=True, exist_ok=True)
    (skill_dir / "SKILL.md").write_text(
        "---\n"
        f"title: {name}\n"
        "description: skill with references\n"
        "category: test\n"
        "tags: [refs]\n"
        "modifiable: false\n"
        "---\n"
        "Main skill body.",
        encoding="utf-8",
    )
    if refs:
        refs_root = skill_dir / "references"
        for rel, content in refs.items():
            target = refs_root / rel
            target.parent.mkdir(parents=True, exist_ok=True)
            target.write_text(content, encoding="utf-8")
    return skill_dir


def test_skill_references_are_listed_and_read(tmp_path):
    _make_skill(tmp_path, refs={"guide.md": "deep guide", "nested/table.md": "| a | b |"})
    sm = SkillsManager(skills_dirs=[str(tmp_path)], mode="visible")
    sm.reload()

    refs = sm.list_skill_references("ref_skill")
    assert {r["path"] for r in refs} == {"guide.md", "nested/table.md"}

    out = sm.read_skill_reference("ref_skill", "guide.md")
    assert out and out["content"] == "deep guide" and not out["truncated"]

    nested = sm.read_skill_reference("ref_skill", "nested/table.md")
    assert nested and nested["content"] == "| a | b |"


def test_skill_reference_path_traversal_is_refused(tmp_path):
    skill_dir = _make_skill(tmp_path, refs={"guide.md": "deep guide"})
    sm = SkillsManager(skills_dirs=[str(tmp_path)], mode="visible")
    sm.reload()

    # Escaping the references/ folder (relative or absolute) must fail closed.
    assert sm.read_skill_reference("ref_skill", "../SKILL.md") is None
    assert sm.read_skill_reference("ref_skill", str(skill_dir / "SKILL.md")) is None


def test_reference_tools_only_exposed_when_a_visible_skill_has_refs(tmp_path):
    _make_skill(tmp_path, refs={"guide.md": "deep guide"})
    sm = SkillsManager(skills_dirs=[str(tmp_path)], mode="visible")
    sm.reload()
    tools = sm.build_skill_tools()
    assert "tool_list_skill_references" in tools
    assert "tool_read_skill_reference" in tools

    out = tools["tool_list_skill_references"]["callable"](title="ref_skill")
    assert out["success"] and "guide.md" in out["output"]

    out = tools["tool_read_skill_reference"]["callable"](title="ref_skill", path="guide.md")
    assert out["success"] and out["output"] == "deep guide"


def test_skill_without_refs_reports_none(tmp_path):
    _make_skill(tmp_path)
    sm = SkillsManager(skills_dirs=[str(tmp_path)], mode="visible")
    sm.reload()
    assert sm.list_skill_references("ref_skill") == []
    assert sm.read_skill_reference("ref_skill", "guide.md") is None
