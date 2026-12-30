
"""Tests for command `validate:` declarations and the secret-binding FR aliases."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from lollms_client.lollms_command_schema import (
    normalize_command,
    validate_command_args,
)


def _cmd(validate_block):
    return normalize_command(
        {
            "name": "rotate_key",
            "parameters": [{"name": "key_name", "type": "str", "mandatory": True}],
            "validate": validate_block,
        },
        scope="binding",
        invocable=True,
    )


def test_validate_declaration_is_normalized():
    cmd = _cmd({"pattern": {"key_name": r"^[A-Za-z0-9_-]+$"}, "min_length": {"key_name": 3}})
    assert cmd["validate"] == {
        "pattern": {"key_name": r"^[A-Za-z0-9_-]+$"},
        "min_length": {"key_name": 3},
    }


def test_validate_command_args_reports_violations():
    cmd = _cmd({"min_length": {"key_name": 3}})
    assert validate_command_args(cmd, {"key_name": "x"})  # too short
    assert validate_command_args(cmd, {"key_name": "abcdef"}) == []


def test_mandatory_parameter_is_enforced():
    cmd = _cmd(None)
    assert validate_command_args(cmd, {})  # missing mandatory
    assert validate_command_args(cmd, {"key_name": "abc"}) == []


def test_secret_binding_french_vocabulary_aliases():
    from lollms_client.secret_bindings.vault_file import VaultFileSecretBinding

    b = VaultFileSecretBinding(vault_path="/tmp/lollms_test_vault.bin")
    assert b.backend_actif == b.binding_name == "vault_file"
    assert b.chemin_coffre and "vault" in b.chemin_coffre
    assert b.etat_verrouillage in ("locked", "unlocked")
    b.lock()
    assert b.etat_verrouillage == "locked"
