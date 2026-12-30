
"""Regression tests for the `execute_python` autonomy precedence ladder.

The ladder is the single source of truth for whether a Python snippet runs,
runs after an operator prompt, is silently allowed, or is hard-blocked. Its
ordering is load-bearing security behaviour, so these tests pin every branch:

  1. STRICT      -> refuses all risky surface (ignores family_permissions /
                    auto_approve); benign code still requires a prompt.
  2. FULL_ACCESS -> sandbox off, everything runs silently.
  3. SAFE        -> family_permissions decides:
                      * no/empty dict  -> prompt on risky/deletion/env;
                      * partial dict   -> prompt only for undeclared families;
                      * full dict      -> the dict is the source of truth.
  4. A discussion-wide grant (an earlier "always") overrides a family entry
     that merely OMITTED the family (but an explicit deny still wins, and
     `delete` is never covered by a grant).

The tests call the PURE decision helper `_resolve_execution_permission` and
mutate only module globals, so no process is spawned and no prompt is shown.
"""

import importlib
import sys
from pathlib import Path

import pytest

_TOOLSET_DIR = (
    Path(__file__).resolve().parent.parent
    / "src"
    / "lollms_client"
    / "tools_bindings"
    / "lcp"
    / "default_tools"
    / "execute_python"
)

# The toolset exposes its symbols under the module name `TOOLS` once loaded by
# the LCP loader. For a direct import we add its directory to sys.path and
# import it as a top-level module.
if str(_TOOLSET_DIR) not in sys.path:
    sys.path.insert(0, str(_TOOLSET_DIR))

tools = importlib.import_module("TOOLS")


RISKY_SOURCE = "import subprocess\nsubprocess.run(['echo', 'hi'])\n"
BENIGN_SOURCE = "print('hello world')\n"
DELETE_SOURCE = "import os\nos.remove('x.txt')\n"
ENV_SOURCE = "import os\nos.environ['X'] = '1'\n"


@pytest.fixture(autouse=True)
def _reset_policy():
    """Isolate each test: reset the module-level policy globals afterwards."""
    saved_level = tools.AUTONOMY_LEVEL
    saved_defaults = dict(tools._DISCUSSION_RESTRICTION_DEFAULTS)
    saved_approved = tools._APPROVED_CATEGORIES
    yield
    tools.AUTONOMY_LEVEL = saved_level
    tools._DISCUSSION_RESTRICTION_DEFAULTS = saved_defaults
    tools._APPROVED_CATEGORIES = saved_approved


def _set_policy(level, defaults=None, approved=frozenset()):
    tools.AUTONOMY_LEVEL = level
    tools._DISCUSSION_RESTRICTION_DEFAULTS = dict(defaults or {})
    tools._APPROVED_CATEGORIES = frozenset(approved)


def _resolve(source, pre_authorized=False):
    """Compute the risk reason the real dispatcher would, then resolve.

    Mirrors the dispatcher: reads the module-level ``AUTONOMY_LEVEL`` set by
    ``_set_policy`` so the precedence ladder sees the intended tier.
    """
    risky_reason = tools._detect_risky_operations(source)
    return tools._resolve_execution_permission(
        tools.AUTONOMY_LEVEL,
        risky_reason,
        source,
        pre_authorized,
        "test_script",
    )


# ─────────────────────────────────────────────────────────────────────────────
# Rule 1: STRICT has the highest effect and ignores family_permissions.
# ─────────────────────────────────────────────────────────────────────────────
class TestStrictMode:
    def test_strict_refuses_risky_even_when_family_allowed(self):
        # family_permissions says "allow everything" — strict must ignore it.
        _set_policy(
            "strict",
            defaults={"network": "allow", "process": "allow", "filesystem": "allow",
                      "env": "allow", "delete": "allow"},
            approved=frozenset({"network", "process", "filesystem", "env"}),
        )
        perm = _resolve(RISKY_SOURCE)
        assert perm.action == "deny", perm
        # The short token "strict_mode_refusal" lives in the returned dict's
        # `stderr`; `reason` carries the human-readable error message.
        assert "BLOCKED BY STRICT MODE" in perm.reason, perm
        assert "ignored under 'strict'" in perm.reason, perm

    def test_strict_refuses_deletion_and_env(self):
        _set_policy("strict")
        assert _resolve(DELETE_SOURCE).action == "deny"
        assert _resolve(ENV_SOURCE).action == "deny"

    def test_strict_prompts_on_benign_code(self):
        _set_policy("strict")
        perm = _resolve(BENIGN_SOURCE)
        assert perm.action == "ask", perm
        assert "STRICT" in perm.prompt_label, perm

    def test_strict_pre_authorized_benign_skips_prompt(self):
        _set_policy("strict")
        perm = _resolve(BENIGN_SOURCE, pre_authorized=True)
        assert perm.action == "run", perm


# ─────────────────────────────────────────────────────────────────────────────
# Rule 2: FULL_ACCESS deactivates the sandbox and runs everything silently.
# ─────────────────────────────────────────────────────────────────────────────
class TestFullAccessMode:
    def test_full_access_allows_risky_without_prompt(self):
        _set_policy("full_access")
        perm = _resolve(RISKY_SOURCE)
        assert perm.action == "run", perm
        assert perm.user_authorized_risky is True, perm

    def test_full_access_ignores_explicit_deny(self):
        _set_policy("full_access", defaults={"process": "deny"})
        perm = _resolve(RISKY_SOURCE)
        assert perm.action == "run", perm


# ─────────────────────────────────────────────────────────────────────────────
# Rule 3: SAFE mode — family_permissions drives the decision.
# ─────────────────────────────────────────────────────────────────────────────
class TestSafeModeFamilyPermissions:
    def test_safe_no_policy_prompts_on_risky(self):
        _set_policy("safe")
        perm = _resolve(RISKY_SOURCE)
        assert perm.action == "ask", perm

    def test_safe_no_policy_benign_runs(self):
        _set_policy("safe")
        perm = _resolve(BENIGN_SOURCE)
        assert perm.action == "run", perm

    def test_safe_full_dict_allow_is_source_of_truth(self):
        # Every family the snippet could exercise is explicitly allowed.
        _set_policy("safe", defaults={"process": "allow"})
        perm = _resolve(RISKY_SOURCE)
        assert perm.action == "run", perm

    def test_safe_explicit_deny_hard_blocks(self):
        _set_policy("safe", defaults={"process": "deny"})
        perm = _resolve(RISKY_SOURCE)
        assert perm.action == "deny", perm
        assert "process" in perm.reason, perm

    def test_safe_partial_dict_prompts_for_undeclared_family(self):
        # network allowed, process NOT declared -> the process surface prompts.
        _set_policy("safe", defaults={"network": "allow"})
        perm = _resolve(RISKY_SOURCE)
        assert perm.action == "ask", perm

    def test_safe_deletion_forces_prompt_even_when_filesystem_allowed(self):
        # `delete` is unset -> deletion must still prompt.
        _set_policy("safe", defaults={"filesystem": "allow"})
        perm = _resolve(DELETE_SOURCE)
        assert perm.action == "ask", perm


# ─────────────────────────────────────────────────────────────────────────────
# Rule 4: a discussion-wide grant overrides an OMITTED family (not a deny).
# ─────────────────────────────────────────────────────────────────────────────
class TestDiscussionWideGrantOverride:
    def test_grant_overrides_undeclared_family(self):
        # Partial dict leaves `process` undeclared, but an earlier "always"
        # granted it for the whole discussion -> must run silently.
        _set_policy(
            "safe",
            defaults={"network": "allow"},
            approved=frozenset({"process"}),
        )
        perm = _resolve(RISKY_SOURCE)
        assert perm.action == "run", perm

    def test_grant_does_not_override_explicit_deny(self):
        # Explicit deny beats a stale discussion-wide grant.
        _set_policy(
            "safe",
            defaults={"process": "deny"},
            approved=frozenset({"process"}),
        )
        perm = _resolve(RISKY_SOURCE)
        assert perm.action == "deny", perm

    def test_grant_never_covers_delete(self):
        # `delete` is excluded from the persistent grant set -> still prompts.
        _set_policy(
            "safe",
            approved=frozenset({"filesystem"}),  # delete deliberately absent
        )
        perm = _resolve(DELETE_SOURCE)
        assert perm.action == "ask", perm


# ─────────────────────────────────────────────────────────────────────────────
# Rule 5: the "install" family governs package installation.
# ─────────────────────────────────────────────────────────────────────────────
INSTALL_SOURCE = (
    'import subprocess\nsubprocess.run(["pip", "install", "numpy"])\n'
)


class TestInstallFamily:
    def test_install_detected(self):
        assert tools._detect_install_ops(INSTALL_SOURCE) == [
            "subprocess.run(pip install)"
        ]
        assert "install" in tools._categories_for(INSTALL_SOURCE)

    def test_install_detected_for_shell_string(self):
        src = 'import os\nos.system("pip install numpy")\n'
        assert tools._detect_install_ops(src) == ["os.system(pip install)"]

    def test_install_deny_hard_blocks(self):
        _set_policy("safe", defaults={"install": "deny", "process": "deny"})
        assert _resolve(INSTALL_SOURCE).action == "deny"

    def test_install_allow_runs_silently_with_present_families(self):
        _set_policy("safe", defaults={"install": "allow", "process": "allow"})
        assert _resolve(INSTALL_SOURCE).action == "run"

    def test_install_allow_only_prompts_for_undeclared_process(self):
        _set_policy("safe", defaults={"install": "allow"})
        assert _resolve(INSTALL_SOURCE).action == "ask"

    def test_full_access_ignores_install_deny(self):
        _set_policy("full_access", defaults={"install": "deny"})
        assert _resolve(INSTALL_SOURCE).action == "run"
