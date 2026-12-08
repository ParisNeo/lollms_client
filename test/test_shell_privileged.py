
"""
Tests for lollms_shell privilege elevation (credential-isolated admin/root runs).

The security guarantees under test — these are the reasons the feature exists:

1. The model NEVER sees a password. ``redact_secrets`` scrubs output, the vault
   never exposes the secret, and ``__repr__`` cannot leak it.
2. Elevation is NEVER silent. A non-interactive session always refuses, and a
   human decline always refuses.
3. The tool layer degrades safely: no vault, no handler, disabled config — all
   refuse with a model-safe message rather than crashing or running anything.
"""

from __future__ import annotations

import sys

import pytest

from lollms_client.apps.lollms_shell import privileged as priv
from lollms_client.apps.lollms_shell.tools import shell_session as ss


@pytest.fixture(autouse=True)
def _clean_vault():
    """Every test starts with no global vault, and leaves none behind."""
    priv.set_vault(None)
    yield
    vault = priv.get_vault()
    if vault is not None:
        try:
            vault.lock()
        except Exception:
            pass
    priv.set_vault(None)
    ss.attach_session(None, None)


# ── REDACTION ──────────────────────────────────────────────────────────────

def test_redact_known_secret_literal():
    assert "s3cr3t" not in priv.redact_secrets("leaked s3cr3t here", ("s3cr3t",))


def test_redact_password_assignment():
    text = priv.redact_secrets("password: hunter2")
    assert "hunter2" not in text
    assert "********" in text


def test_redact_token_and_sudo_prompt():
    assert "abc123" not in priv.redact_secrets("token=abc123")
    assert "alice" not in priv.redact_secrets("[sudo] password for alice:")


def test_redact_empty_passthrough():
    assert priv.redact_secrets("") == ""


# ── VAULT STATE ────────────────────────────────────────────────────────────

def test_vault_starts_locked():
    vault = priv.PrivilegeVault(ttl_seconds=900)
    assert vault.is_unlocked() is False
    assert vault.seconds_remaining() == 0.0
    assert vault.get_session() is None


def test_vault_unlock_without_password_fails_cleanly():
    vault = priv.PrivilegeVault(ttl_seconds=900)
    ok, message = vault.unlock(password_getter=lambda: "")
    assert ok is False
    assert vault.is_unlocked() is False
    assert "cancel" in message.lower() or "no password" in message.lower()


def test_vault_run_when_locked_returns_none():
    vault = priv.PrivilegeVault(ttl_seconds=900)
    assert vault.run("whoami") is None


def test_vault_lock_is_idempotent():
    vault = priv.PrivilegeVault(ttl_seconds=900)
    vault.lock()
    vault.lock()
    assert vault.is_unlocked() is False


def test_elevated_session_repr_has_no_secret():
    session = priv.ElevatedShellSession.__new__(priv.ElevatedShellSession)
    session.shell_kind = "powershell"
    session._closed = True
    assert "password" not in repr(session).lower()


# ── GLOBAL REGISTRY ────────────────────────────────────────────────────────

def test_global_vault_roundtrip():
    vault = priv.PrivilegeVault(ttl_seconds=900)
    priv.set_vault(vault)
    assert priv.get_vault() is vault


# ── TOOL: STATUS ───────────────────────────────────────────────────────────

def test_status_reports_unavailable_without_vault():
    result = ss.tool_shell_privileged_status()
    assert result["available"] is False
    assert result["unlocked"] is False
    assert "restart" in result["advice"].lower()


def test_status_reports_locked_when_vault_present():
    priv.set_vault(priv.PrivilegeVault(ttl_seconds=900))
    result = ss.tool_shell_privileged_status()
    assert result["available"] is True
    assert result["unlocked"] is False
    assert "prompt" in result["advice"].lower()


# ── TOOL: EXECUTE GATES ────────────────────────────────────────────────────

def test_execute_rejects_empty_command():
    result = ss.tool_shell_privileged_execute("   ")
    assert result["success"] is False
    assert result["elevated"] is False


def test_execute_refuses_without_vault():
    result = ss.tool_shell_privileged_execute("whoami")
    assert result["success"] is False
    assert "not available" in result["output"].lower()


def test_execute_refuses_without_handler():
    priv.set_vault(priv.PrivilegeVault(ttl_seconds=900))
    ss.attach_session(None, None)
    result = ss.tool_shell_privileged_execute("whoami")
    assert result["success"] is False
    assert "no authorization handler" in result["output"].lower()


def test_execute_refuses_when_user_declines():
    priv.set_vault(priv.PrivilegeVault(ttl_seconds=900))
    seen: dict = {}

    def declining(request: dict):
        seen.update(request)
        return "reject", "User declined elevated execution."

    ss.attach_session(None, declining)
    result = ss.tool_shell_privileged_execute("whoami", explanation="test reason")

    assert result["success"] is False
    assert result["elevated"] is False
    assert seen["elevated"] is True
    assert seen["command"] == "whoami"
    assert seen["explanation"] == "test reason"


def test_execute_never_runs_command_when_handler_declines():
    """A declined request must not touch the vault's session (no side effect)."""
    vault = priv.PrivilegeVault(ttl_seconds=900)
    priv.set_vault(vault)
    ss.attach_session(None, lambda request: ("reject", "no"))

    runs: list[str] = []
    vault.run = lambda command, timeout=120.0: runs.append(command) or ("x", 0)  # type: ignore[method-assign]

    result = ss.tool_shell_privileged_execute("dangerous")

    assert result["success"] is False
    assert runs == []


# ── TOOL REGISTRY ──────────────────────────────────────────────────────────

def test_registry_exposes_all_six_tools():
    registry = ss.init_tools_library()
    assert set(registry) == {
        "tool_shell_session_execute",
        "tool_shell_safety_check",
        "tool_shell_which",
        "tool_shell_common_tasks",
        "tool_shell_privileged_status",
        "tool_shell_privileged_execute",
    }


def test_registry_schemas_are_wellformed():
    registry = ss.init_tools_library()
    for name, spec in registry.items():
        assert callable(spec["function"]), name
        assert spec["description"], name
        assert spec["parameters_schema"]["type"] == "object", name


def test_privileged_execute_schema_requires_command():
    registry = ss.init_tools_library()
    schema = registry["tool_shell_privileged_execute"]["parameters_schema"]
    assert schema["required"] == ["command"]


def test_privileged_status_schema_requires_nothing():
    registry = ss.init_tools_library()
    schema = registry["tool_shell_privileged_status"]["parameters_schema"]
    assert schema["required"] == []
