
"""Regression tests for the ``execute_python`` permission precedence ladder.

Authoritative contract (see TOOLS.py `_run_python_source` and project memory
`execute_python_precedence_ladder`). The ladder is evaluated BEFORE static
validation and has strict ordering:

    1. ``strict``      — HIGHEST effect. Risky surface (network/process/
                         filesystem/env/delete) is REFUSED outright.
                         ``family_permissions`` and ``auto_approve`` are
                         IGNORED. Benign code still prompts.
    2. ``full_access`` — sandbox deactivated, everything runs silently.
    3. ``safe``        — ``family_permissions`` decides:
                           * no/empty dict -> always ask on risky surface;
                           * partial dict  -> ask only for undeclared families;
                           * full dict     -> dict is the source of truth.
      A discussion-wide grant (earlier "always") overrides a family that the
      dict merely OMITTED, but NEVER overrides an explicit ``False`` (deny)
      and NEVER covers ``delete``.

These tests exercise the pure resolver layer + the strict early-return, which
do not spawn a sandbox child, so they are fast and hermetic.
"""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

try:
    from lollms_client.tools_bindings.lcp.default_tools.execute_python import TOOLS as ep
except Exception:  # pragma: no cover - dev checkout fallback
    pytest.skip(
        "execute_python TOOLS module not importable in this environment",
        allow_module_level=True,
    )


# ── Reason strings that the classifier maps to concrete families ──
# (See _RISK_CATEGORY_SIGNALS: the substring must match a registered signal.)
REASON_NETWORK = "Low-level system access (socket)"   # -> network
REASON_PROCESS = "spawn external processes (subprocess)"  # -> process
REASON_DELETE = "deletes files"                        # -> delete


def _reset_policy():
    ep.set_restriction_defaults(None)
    ep._reset_approved_categories()


@pytest.fixture(autouse=True)
def _isolate_global_state():
    """Snapshot and restore module globals touched by these tests."""
    saved_autonomy = ep.AUTONOMY_LEVEL
    saved_defaults = dict(ep._DISCUSSION_RESTRICTION_DEFAULTS)
    saved_approved = ep._get_approved_categories()
    _reset_policy()
    yield
    ep.AUTONOMY_LEVEL = saved_autonomy
    ep.set_restriction_defaults(saved_defaults or None)
    ep._reset_approved_categories()
    if saved_approved:
        ep._approve_categories(saved_approved)


def _apply_family_permissions(perms):
    """Mirror init_tools_library's family_permissions translation."""
    ep.init_tools_library({"family_permissions": perms, "autonomy_level": "safe"})


# ══════════════════════════════════════════════════════════════════════════
# Rule 3 — SAFE mode: family_permissions is the source of truth
# ══════════════════════════════════════════════════════════════════════════
class TestSafeFamilyPermissionResolution:
    def test_no_policy_returns_none(self):
        """No family_permissions dict -> no policy -> legacy prompt path."""
        assert ep._resolve_family_permission(REASON_NETWORK) is None

    def test_full_allow_dict_returns_allow(self):
        _apply_family_permissions({"network": True})
        assert ep._resolve_family_permission(REASON_NETWORK) == "allow"

    def test_explicit_false_dict_returns_deny(self):
        _apply_family_permissions({"network": False})
        assert ep._resolve_family_permission(REASON_NETWORK) == "deny"

    def test_partial_dict_asks_for_undeclared_family(self):
        """Dict declares network=True; snippet ALSO spawns a process that the
        dict did not mention -> must ASK (undeclared family)."""
        _apply_family_permissions({"network": True})
        reason = f"{REASON_NETWORK} and {REASON_PROCESS}"
        assert ep._resolve_family_permission(reason) == "ask"

    def test_full_dict_both_families_returns_allow(self):
        _apply_family_permissions({"network": True, "process": True})
        reason = f"{REASON_NETWORK} and {REASON_PROCESS}"
        assert ep._resolve_family_permission(reason) == "allow"


# ══════════════════════════════════════════════════════════════════════════
# Rule 4 — discussion-wide grant overrides an OMITTED family ...
# ══════════════════════════════════════════════════════════════════════════
class TestDiscussionWideGrantOverride:
    def test_grant_does_not_change_explicit_deny(self):
        """An explicit False stays a hard block even after a discussion grant:
        the grant only overrides *undeclared* families."""
        ep._approve_categories(frozenset({"network"}))
        _apply_family_permissions({"network": False})
        assert ep._resolve_family_permission(REASON_NETWORK) == "deny"

    def test_category_approved_detects_prior_grant(self):
        """A prior "always" makes `_is_category_approved` True for a family
        the snippet exercises — this is the signal the ladder uses to skip the
        prompt for an OMITTED family."""
        ep._approve_categories(frozenset({"network"}))
        assert ep._is_category_approved(REASON_NETWORK) is True

    def test_grant_never_covers_delete(self):
        """`delete` is never persisted by `_approve_categories`: destructive
        actions always re-prompt."""
        ep._approve_categories(frozenset({"delete"}))
        assert "delete" not in ep._get_approved_categories()
        assert ep._is_category_approved(REASON_DELETE, source="os.remove('x')") is False


# ══════════════════════════════════════════════════════════════════════════
# Rule 1 — STRICT mode refuses everything (highest precedence)
# ══════════════════════════════════════════════════════════════════════════
class TestStrictRefusesEverything:
    def test_strict_refuses_risky_even_with_full_allow_dict(self):
        """Even a full-allow family_permissions dict cannot loosen strict:
        the risky snippet is refused before the policy is consulted."""
        ep.init_tools_library(
            {"autonomy_level": "strict", "family_permissions": {"network": True}}
        )
        assert ep.AUTONOMY_LEVEL == "strict"
        result = ep._run_python_source(
            "import socket", "strict_probe", argv=["strict_probe"]
        )
        assert result["success"] is False
        assert "STRICT" in result["error"].upper()

    def test_strict_refuses_deletion(self):
        ep.init_tools_library({"autonomy_level": "strict"})
        result = ep._run_python_source(
            "import os\nos.remove('data.txt')", "strict_del", argv=["strict_del"]
        )
        assert result["success"] is False
        assert "STRICT" in result["error"].upper()


# ══════════════════════════════════════════════════════════════════════════
# Rule 3 — denial blocks before any prompt (safe mode)
# ══════════════════════════════════════════════════════════════════════════
class TestSafeDenyBlocks:
    def test_safe_explicit_deny_hard_blocks(self):
        """A family set to False hard-blocks the snippet with no prompt."""
        ep.init_tools_library({"autonomy_level": "safe", "family_permissions": {"network": False}})
        result = ep._run_python_source(
            "import socket", "safe_deny", argv=["safe_deny"]
        )
        assert result["success"] is False
        assert "FAMILY PERMISSIONS" in result["error"].upper()


# ══════════════════════════════════════════════════════════════════════════
# Consistency — the resolver never contradicts the deny helper
# ══════════════════════════════════════════════════════════════════════════
class TestResolverDenyConsistency:
    @pytest.mark.parametrize("perms,reason,expected", [
        ({"network": False}, REASON_NETWORK, "deny"),
        ({"process": False}, REASON_PROCESS, "deny"),
        ({"network": True}, REASON_NETWORK, "allow"),
        ({"process": True}, REASON_PROCESS, "allow"),
    ])
    def test_resolver_matches_expected(self, perms, reason, expected):
        _apply_family_permissions(perms)
        assert ep._resolve_family_permission(reason) == expected
        if expected == "deny":
            assert ep._denied_families(reason)


# ══════════════════════════════════════════════════════════════════════════
# Rule 2 — FULL_ACCESS deactivates the sandbox entirely
# ══════════════════════════════════════════════════════════════════════════
class TestFullAccessSandboxBypass:
    def test_full_access_skips_static_validation_and_passes_full_profile(self, monkeypatch):
        """full_access must (a) NEVER call the AST validator (sandbox off) and
        (b) spawn the child with profile='full_access' (kernel early-returns)."""
        ep.init_tools_library({"autonomy_level": "full_access"})
        assert ep.AUTONOMY_LEVEL == "full_access"

        calls = {"validate": 0, "profile": None}

        def _fail_validate(*args, **kwargs):  # pragma: no cover - must not run
            calls["validate"] += 1
            raise AssertionError("validate_source must NOT be called under full_access")

        def _stub_child(source, workspace_root, profile, script_label, argv,
                        seed_locals, persist_df_name, hard_timeout,
                        timeout_decision_cb, approved_categories):
            calls["profile"] = profile
            return {"success": True, "stdout": "ran\n", "stderr": "",
                    "traceback": "", "error_type": "", "figures": []}

        monkeypatch.setattr(ep, "_sandbox_validate_source", _fail_validate, raising=False)
        monkeypatch.setattr(ep, "_sandbox_kernel",
                            type("K", (), {"validate_source": _fail_validate}), raising=False)
        monkeypatch.setattr(ep, "_run_in_sandboxed_child", _stub_child, raising=False)

        # Force the lazy kernel import path to reuse our stub.
        monkeypatch.setattr(ep, "_ensure_sandbox_kernel",
                            lambda: type("K", (), {"validate_source": _fail_validate,
                                                   "run_in_sandboxed_child": _stub_child})())

        result = ep._run_python_source(
            "import socket", "fa_probe", argv=["fa_probe"]
        )
        assert result["success"] is True
        assert calls["validate"] == 0, "AST validator ran under full_access"
        assert calls["profile"] == "full_access"

    def test_full_access_never_prompts(self, monkeypatch):
        """No confirmation prompt is issued under full_access."""
        ep.init_tools_library({"autonomy_level": "full_access"})
        prompted = {"n": 0}

        def _boom(*a, **k):  # pragma: no cover - must not run
            prompted["n"] += 1
            raise AssertionError("full_access must not prompt")

        monkeypatch.setattr(ep, "_prompt_user_validation", _boom, raising=False)
        monkeypatch.setattr(ep, "_ensure_sandbox_kernel",
                            lambda: type("K", (), {
                                "validate_source": lambda *a, **k: None,
                                "run_in_sandboxed_child": lambda *a, **k: {
                                    "success": True, "stdout": "", "stderr": "",
                                    "traceback": "", "error_type": "", "figures": []},
                            })())

        result = ep._run_python_source("import socket", "fa_noprompt", argv=["fa_noprompt"])
        assert result["success"] is True
        assert prompted["n"] == 0


# ══════════════════════════════════════════════════════════════════════════
# Rule 3 — SAFE prompt path: dict silences/prompts at the dispatch layer
# ══════════════════════════════════════════════════════════════════════════
class TestSafePromptPath:
    def _stub_sandbox(self, monkeypatch):
        monkeypatch.setattr(ep, "_ensure_sandbox_kernel",
                            lambda: type("K", (), {
                                "validate_source": lambda *a, **k: None,
                                "run_in_sandboxed_child": lambda *a, **k: {
                                    "success": True, "stdout": "", "stderr": "",
                                    "traceback": "", "error_type": "", "figures": []},
                            })())

    def test_full_allow_dict_runs_without_prompt(self, monkeypatch):
        """Every present family allowed -> no prompt, runs."""
        ep.init_tools_library(
            {"autonomy_level": "safe", "family_permissions": {"network": True}}
        )
        self._stub_sandbox(monkeypatch)
        prompted = {"n": 0}

        def _no_prompt(*a, **k):  # pragma: no cover - must not run
            prompted["n"] += 1
            return ("reject", "should not prompt")

        monkeypatch.setattr(ep, "_prompt_user_validation", _no_prompt, raising=False)
        result = ep._run_python_source("import socket", "safe_allow", argv=["safe_allow"])
        assert result["success"] is True
        assert prompted["n"] == 0

    def test_partial_dict_prompts_for_undeclared_family(self, monkeypatch):
        """network allowed but subprocess undeclared -> operator IS prompted."""
        ep.init_tools_library(
            {"autonomy_level": "safe", "family_permissions": {"network": True}}
        )
        self._stub_sandbox(monkeypatch)
        prompted = {"n": 0}

        def _reject(*a, **k):
            prompted["n"] += 1
            return ("reject", "operator declined")

        monkeypatch.setattr(ep, "_prompt_user_validation", _reject, raising=False)
        source = "import socket\nimport subprocess"
        result = ep._run_python_source(source, "safe_partial", argv=["safe_partial"])
        assert prompted["n"] == 1, "undeclared family must trigger a prompt"
        assert result["success"] is False
