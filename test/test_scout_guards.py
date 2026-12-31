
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


def test_codebase_code_evidence_regex_requires_concrete_code():
    # Prose documents (letters, roadmaps, replies to a colleague) that merely
    # use words like "architecture"/"module" must NOT look like codebase docs.
    prose = (
        "Bonjour Olivier,\n\n"
        "Merci pour ton retour sur l'architecture de l'agence de programmes ASIC. "
        "Nous avons discuté de la feuille de route techno et des composants du "
        "calendrier. Je reste disponible pour le créneau de jeudi."
    )
    assert not mc._CODEBASE_CODE_EVIDENCE_RE.search(prose), prose

    # Genuine invented-codebase artifacts DO contain code-shaped evidence
    # (filenames, symbols, code constructs) and must still be caught.
    for body in (
        "# Classes Definition\n* **LollmsClient** ... LCPManager ...\nSee `src/lollms_discussion/_mixin_chat.py`",
        "## Architecture and components\n\nclass LCPManager(Base):\n    pass",
        "def run_agent():\n    import lollms_client\n    return Router()",
    ):
        assert mc._CODEBASE_DOC_CLAIM_RE.search(body), body
        assert mc._CODEBASE_CODE_EVIDENCE_RE.search(body), body


def test_code_context_gate_is_inert_for_non_coding_discussions():
    # A general writing session (no file/read tools mounted, no "this repo"
    # claim) must NEVER be treated as a code context -> the fabricated-doc
    # guard stays completely out of the way of emails, letters and roadmaps.
    prose = "Merci Olivier, voici ma réponse sur l'architecture du programme ASIC."
    assert not mc._session_looks_like_code_context(
        discussion=None,
        param_types_by_tool={"tool_generate_email": {"to": "str"}},
        title="reponse_olivier.md",
        body=prose,
    )
    # Mounting an inspection tool turns the session into a code context.
    assert mc._session_looks_like_code_context(
        discussion=None,
        param_types_by_tool={"tool_read_file": {"path": "str"}},
        title="notes.md",
        body=prose,
    )
    # An explicit "this codebase" claim is a code context even without tools.
    assert mc._session_looks_like_code_context(
        discussion=None,
        param_types_by_tool=None,
        title="architecture.md",
        body="This codebase is organised into three layers.",
    )


def test_empty_arg_guard_detects_missing_required_param():
    spec = {"parameters": [{"name": "skill_name", "type": "str", "description": "skill to load"}]}
    assert mc._missing_required_tool_params(spec, {}) == ["skill_name"]
    assert mc._missing_required_tool_params(spec, {"skill_name": "  "}) == ["skill_name"]
    assert mc._missing_required_tool_params(spec, {"skill_name": "Building LCP Tools"}) == []
