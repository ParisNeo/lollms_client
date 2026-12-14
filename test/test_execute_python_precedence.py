
"""Regression tests — execute_python autonomy PRECEDENCE LADDER.

Authoritative ordering implemented in
``execute_python/TOOLS.py::_resolve_execution_permission`` (strict >
full_access > safe). These tests lock the contract so a future refactor can
never silently regress the security semantics:

  1. STRICT        → highest effect; IGNORES family_permissions/auto_approve.
                     Risky surface is REFUSED; benign code still prompts.
  2. FULL_ACCESS   → sandbox off; everything runs without prompting.
  3. SAFE          → family_permissions is the source of truth:
                       * no policy (None)   → ask on risky/deletion/env.
                       * partial dict       → ask only for undeclared families.
                       * full dict          → allow runs / deny blocks.
  4. A discussion-wide grant (an earlier "always") OVERRIDES an undeclared
     family permission — but NEVER covers `delete` and never beats an
     explicit `deny`.
"""
from __future__ import annotations

import importlib.util
import sys
from pathlib import Path

import pytest

_TOOLS_PATH = (
    Path(__file__).resolve().parent.parent
    / "src"
    / "lollms_client"
    / "tools_bindings"
    / "lcp"
    / "default_tools"
    / "execute_python"
    / "TOOLS.py"
)


def _load_tools_module():
    """Load the execute_python TOOLS.py module by path (folder has no __init__)."""
    spec = importlib.util.spec_from_file_location(
        "_exec_python_tools_under_test", _TOOLS_PATH
    )
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    return module


@pytest.fixture(scope="module")
def tools():
    return _load_tools_module()


@pytest.fixture(autouse=True)
def _reset_policy(tools):
    """Reset process-wide permission state around every test for isolation."""
    tools._reset_approved_categories()
    tools.set_restriction_defaults(None)
    yield
    tools._reset_approved_categories()
    tools.set_restriction_defaults(None)


# ── Source snippets exercising each risk surface ──
_BENIGN = "print('hello')"
# Network surface (raises a `network` risk reason, no deletion/env).
_NETWORK = "import socket\nsocket.socket()"
# Deletion surface (no risk reason, but `delete` family present).
_DELETION = "import os\nos.remove('somefile.txt')"


def _resolve(tools, autonomy, source, risk=None, pre_authorized=False):
    return tools._resolve_execution_permission(
        autonomy_level=autonomy,
        risky_reason=risk,
        source=source,
        pre_authorized=pre_authorized,
        script_label="test",
    )


# ══════════════════════════════════════════════════════════════════════
# RULE 1 — STRICT is highest effect and ignores family_permissions/auto_approve
# ══════════════════════════════════════════════════════════════════════

def test_strict_refuses_risky_even_with_all_families_allowed(tools):
    # family_permissions grants EVERYTHING — strict must still refuse.
    tools.set_restriction_defaults(
        {f: "allow" for f in tools._RESTRICTION_FAMILIES}
    )
    perm = _resolve(tools, "strict", _NETWORK, risk="network access")
    assert perm.action == "deny"
    assert perm.user_authorized_risky is False


def test_strict_refuses_deletion_even_when_delete_allowed(tools):
    tools.set_restriction_defaults({"delete": "allow"})
    perm = _resolve(tools, "strict", _DELETION)
    assert perm.action == "deny"


def test_strict_prompts_benign_code(tools):
    perm = _resolve(tools, "strict", _BENIGN)
    assert perm.action == "ask"
    assert perm.prompt_label.startswith("[STRICT]")


def test_strict_ignores_auto_approved_categories(tools):
    # Even a discussion-wide pre-approval must NOT let strict auto-run.
    tools._approve_categories(frozenset({"network"}))
    perm = _resolve(tools, "strict", _NETWORK, risk="network access")
    assert perm.action == "deny"


# ══════════════════════════════════════════════════════════════════════
# RULE 2 — FULL_ACCESS deactivates the sandbox; everything runs silently
# ══════════════════════════════════════════════════════════════════════

def test_full_access_runs_risky_silently(tools):
    perm = _resolve(tools, "full_access", _NETWORK, risk="network access")
    assert perm.action == "run"
    assert perm.user_authorized_risky is True


def test_full_access_runs_benign_silently(tools):
    perm = _resolve(tools, "full_access", _BENIGN)
    assert perm.action == "run"


def test_full_access_ignores_family_deny(tools):
    # An explicit deny must not survive full_access (sandbox is off).
    tools.set_restriction_defaults({"network": "deny"})
    perm = _resolve(tools, "full_access", _NETWORK, risk="network access")
    assert perm.action == "run"


# ══════════════════════════════════════════════════════════════════════
# RULE 3 — SAFE: family_permissions is the source of truth
# ══════════════════════════════════════════════════════════════════════

def test_safe_no_policy_prompts_on_risky(tools):
    perm = _resolve(tools, "safe", _NETWORK, risk="network access")
    assert perm.action == "ask"
    assert perm.family_decision is None


def test_safe_no_policy_prompts_on_deletion(tools):
    perm = _resolve(tools, "safe", _DELETION)
    assert perm.action == "ask"


def test_safe_no_policy_runs_benign(tools):
    perm = _resolve(tools, "safe", _BENIGN)
    assert perm.action == "run"


def test_safe_full_dict_allow_runs_silently(tools):
    tools.set_restriction_defaults({"network": "allow"})
    perm = _resolve(tools, "safe", _NETWORK, risk="network access")
    assert perm.action == "run"
    assert perm.user_authorized_risky is True
    assert perm.family_decision == "allow"


def test_safe_explicit_deny_hard_blocks(tools):
    tools.set_restriction_defaults({"network": "deny"})
    perm = _resolve(tools, "safe", _NETWORK, risk="network access")
    assert perm.action == "deny"


def test_safe_partial_dict_prompts_for_undeclared_family(tools):
    # `network` allowed, but the snippet ALSO deletes → `delete` is undeclared.
    tools.set_restriction_defaults({"network": "allow"})
    mixed = "import socket\nimport os\nsocket.socket()\nos.remove('x.txt')"
    perm = _resolve(tools, "safe", mixed, risk="network access")
    assert perm.action == "ask"
    assert perm.family_decision == "ask"


def test_safe_explicit_delete_allow_runs_silently(tools):
    tools.set_restriction_defaults({"delete": "allow"})
    perm = _resolve(tools, "safe", _DELETION)
    assert perm.action == "run"


# ══════════════════════════════════════════════════════════════════════
# RULE 4 — discussion-wide grant overrides UNDECLARED family (never `delete`,
#           never an explicit `deny`)
# ══════════════════════════════════════════════════════════════════════

def test_discussion_grant_overrides_undeclared_family(tools):
    # Partial dict leaves `network` undeclared → would normally ask. But a
    # discussion-wide "always" already covered `network`, so it runs silently.
    tools.set_restriction_defaults({"filesystem": "allow"})
    tools._approve_categories(frozenset({"network"}))
    perm = _resolve(tools, "safe", _NETWORK, risk="network access")
    assert perm.action == "run"
    assert perm.auto_approved_now is True


def test_discussion_grant_does_not_override_explicit_deny(tools):
    # Explicit deny must win over a discussion-wide grant.
    tools.set_restriction_defaults({"network": "deny"})
    tools._approve_categories(frozenset({"network"}))
    perm = _resolve(tools, "safe", _NETWORK, risk="network access")
    assert perm.action == "deny"


def test_discussion_grant_never_covers_delete(tools):
    # Even with a discussion grant for filesystem, deletion still forces ask:
    # `delete` is never persisted by _approve_categories.
    tools.set_restriction_defaults({"filesystem": "allow"})
    tools._approve_categories(frozenset({"filesystem"}))
    perm = _resolve(tools, "safe", _DELETION)
    assert perm.action == "ask"


# ══════════════════════════════════════════════════════════════════════
# pre_authorized short-circuit (write+execute flow — never re-prompt)
# ══════════════════════════════════════════════════════════════════════

def test_pre_authorized_runs_risky_without_prompt(tools):
    perm = _resolve(tools, "safe", _NETWORK, risk="network access", pre_authorized=True)
    assert perm.action == "run"
    assert perm.user_authorized_risky is True


def test_pre_authorized_cannot_bypass_strict_refusal(tools):
    # STRICT has the highest effect: pre-authorization does not lift a refusal.
    perm = _resolve(tools, "strict", _NETWORK, risk="network access", pre_authorized=True)
    assert perm.action == "deny"
