
"""Tests for discussion-scoped restriction defaults in execute_python.

Covers the optional ``restriction_defaults`` map forwarded through
``chat(...)`` -> host tool config -> ``set_restriction_defaults`` in the
execute_python tool. The tool module imports heavy optional dependencies
(``rich``, sandbox kernel), so these tests extract the pure policy functions
via AST and exercise them in isolation — deterministic and dependency-free.
"""

import ast
from pathlib import Path

import pytest


TOOLS_PATH = (
    Path(__file__).resolve().parent.parent
    / "src"
    / "lollms_client"
    / "tools_bindings"
    / "lcp"
    / "default_tools"
    / "execute_python"
    / "TOOLS.py"
)

_POLICY_FUNCS = {
    "_categories_for",
    "_classify_risk_categories",
    "_is_category_approved",
    "_denied_families",
    "set_restriction_defaults",
}


def _load_policy_namespace():
    """Compile only the pure policy functions into a fresh namespace."""
    source = TOOLS_PATH.read_text(encoding="utf-8")
    tree = ast.parse(source)
    subset = ast.Module(
        body=[
            node
            for node in tree.body
            if isinstance(node, ast.FunctionDef) and node.name in _POLICY_FUNCS
        ],
        type_ignores=[],
    )
    namespace = {
        "_APPROVED_CATEGORIES": set(),
        "_DISCUSSION_RESTRICTION_DEFAULTS": {},
    }
    exec(compile(subset, "<restriction_defaults>", "exec"), namespace)
    return namespace


def test_module_defines_required_symbols():
    """The tool must expose the new helpers exactly once."""
    source = TOOLS_PATH.read_text(encoding="utf-8")
    assert source.count("def set_restriction_defaults") == 1
    assert source.count("def _denied_families") == 1
    assert source.count("_DISCUSSION_RESTRICTION_DEFAULTS = {}") == 1


def test_clear_restores_legacy():
    ns = _load_policy_namespace()
    ns["set_restriction_defaults"](None)
    assert ns["_DISCUSSION_RESTRICTION_DEFAULTS"] == {}
    assert ns["_denied_families"]("socket", None) == set()


def test_deny_blocks_family():
    ns = _load_policy_namespace()
    ns["set_restriction_defaults"]({"network": "deny"})
    assert "network" in ns["_denied_families"]("socket", None)


def test_allow_auto_approves_no_prompt():
    ns = _load_policy_namespace()
    ns["_APPROVED_CATEGORIES"] = set()
    ns["set_restriction_defaults"]({"network": "allow"})
    assert ns["_is_category_approved"]("socket", None) is True


def test_ask_behaves_like_legacy():
    ns = _load_policy_namespace()
    ns["_APPROVED_CATEGORIES"] = set()
    ns["set_restriction_defaults"]({"network": "ask"})
    assert ns["_is_category_approved"]("socket", None) is False


def test_invalid_entries_ignored():
    ns = _load_policy_namespace()
    ns["set_restriction_defaults"]({"bogus": "allow", "network": "MAYBE"})
    assert ns["_DISCUSSION_RESTRICTION_DEFAULTS"] == {}


def test_deny_not_overridden_by_allow_other_family():
    """A denied family stays denied even if another family is allowed."""
    ns = _load_policy_namespace()
    ns["set_restriction_defaults"]({"network": "deny", "subprocess": "allow"})
    reason = "socket"  # network only
    assert "network" in ns["_denied_families"](reason, None)


def test_empty_dict_is_noop():
    ns = _load_policy_namespace()
    ns["set_restriction_defaults"]({})
    assert ns["_DISCUSSION_RESTRICTION_DEFAULTS"] == {}
