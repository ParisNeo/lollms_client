
"""Guards for 'scout the repo' sessions: no fabricated docs, no empty-arg calls."""

from __future__ import annotations

import re

from lollms_client.lollms_discussion import _mixin_chat as mc


def test_read_evidence_regex_matches_inspection_tools():
    for name in ("tool_read_file", "tool_list_files", "tool_grep_files", "list_dir", "read_text"):
        assert mc._READ_EVIDENCE_TOOL_RE.search(name), name
    for name in ("tool_load_skill", "tool_write_file", "tool_execute_python_code"):
        assert not mc._READ_EVIDENCE_TOOL_RE.search(name), name


def test_codebase_doc_claim_regex_catches_invented_artifacts():
    for body in ("# Classes Definition\n* **LollmsClient** … LCPManager …",
                 "## Architecture and components",
                 "Tool mapping / router configuration"):
        assert mc._CODEBASE_DOC_CLAIM_RE.search(body), body
    assert not mc._CODEBASE_DOC_CLAIM_RE.search("A poem about the sea")


def test_empty_arg_guard_detects_missing_required_param():
    spec = {"parameters": [{"name": "skill_name", "type": "str", "description": "skill to load"}]}
    assert mc._missing_required_tool_params(spec, {}) == ["skill_name"]
    assert mc._missing_required_tool_params(spec, {"skill_name": "  "}) == ["skill_name"]
    assert mc._missing_required_tool_params(spec, {"skill_name": "Building LCP Tools"}) == []
