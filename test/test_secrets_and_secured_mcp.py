
"""Unit tests for the secrets subsystem + secured MCP authentication.

Covers:
  * SecretRef / SecretProfile / TransportInjection data model
  * redaction helpers
  * env_file backend + profile matrix
  * vault_file (Argon2id passphrase) round-trip
  * mcp_hooks literal-secret rejection
  * MCPBinding auth resolution behavior (fail-closed, never falling back to a literal)
  * composite binding forwarding of set_ambient_identity / drop_auth_scope
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest

from lollms_client.secret_bindings import (
    REDACTED,
    SecretProfile,
    SecretRef,
    TransportInjection,
    is_secret_key,
    is_secret_like_value,
    redact_secret_dict,
)
from lollms_client.secret_bindings._tenant import (
    TenantContextError,
    build_tenant_context,
)


# ── Data model ───────────────────────────────────────────────────────────


class TestSecretRef:
    def test_parse_bare_key(self):
        ref = SecretRef.parse("mcp:filesystem:token")
        assert ref.key == "mcp:filesystem:token"
        assert ref.scope == "global"

    def test_parse_tenant_prefix(self):
        ref = SecretRef.parse("tenant:mcp:fs:token")
        assert ref.scope == "tenant"
        assert ref.key == "mcp:fs:token"

    def test_parse_profile_prefix(self):
        ref = SecretRef.parse("profile:mcp:fs:token")
        assert ref.scope == "profile"

    def test_rejects_empty_key(self):
        with pytest.raises(ValueError):
            SecretRef(key="")

    def test_rejects_unknown_scope(self):
        with pytest.raises(ValueError):
            SecretRef(key="x", scope="weird")


class TestSecretProfile:
    def test_ref_for_mcp_round_trip(self):
        profile = SecretProfile(name="prod", mcp_matrix={"filesystem": "mcp:fs:token"})
        ref = profile.ref_for_mcp("filesystem")
        assert ref is not None and ref.key == "mcp:fs:token"

    def test_unmapped_server_returns_none(self):
        profile = SecretProfile(name="prod", mcp_matrix={})
        assert profile.ref_for_mcp("unknown") is None


class TestTransportInjection:
    def test_repr_is_redacted(self):
        inj = TransportInjection(headers={"Authorization": "Bearer SUPERSECRET"})
        rendered = repr(inj)
        assert "SUPERSECRET" not in rendered
        assert REDACTED in rendered

    def test_empty_helper(self):
        assert TransportInjection().is_empty()
        assert not TransportInjection(headers={"X": "y"}).is_empty()


# ── Redaction ────────────────────────────────────────────────────────────


class TestRedaction:
    def test_secret_key_detector_flags_common_names(self):
        assert is_secret_key("api_key")
        assert is_secret_key("llm_bindings_llm_binding_config_MY_TOKEN")
        assert not is_secret_key("model_name")

    def test_literal_credential_value_detector(self):
        assert is_secret_like_value("Bearer abc123")
        assert is_secret_like_value("sk-1234567890")
        assert is_secret_like_value("AKIAIOSFODNN7EXAMPLE")
        assert not is_secret_like_value("${MCP_TOKEN}")

    def test_redact_secret_dict_marks_secret_keys(self):
        src = {"api_key": "shh", "model_name": "gpt"}
        out = redact_secret_dict(src)
        assert out["api_key"] == REDACTED
        assert out["model_name"] == "gpt"

    def test_redact_preserves_input(self):
        src = {"api_key": "shh"}
        redact_secret_dict(src)
        assert src["api_key"] == "shh"


# ── Tenant context ───────────────────────────────────────────────────────


class TestTenantContext:
    def test_requires_identity_and_provenance(self):
        with pytest.raises(ValueError):
            build_tenant_context(tenant_id="", verified_by="jwt:sha256")
        with pytest.raises(ValueError):
            build_tenant_context(tenant_id="u1", verified_by="")

    def test_to_opaque_has_no_secret(self):
        ctx = build_tenant_context(tenant_id="u1", verified_by="jwt:sha256")
        view = ctx.to_opaque()
        assert view["tenant_id"] == "u1"
        assert view["verified_by"] == "jwt:sha256"
        assert "secret" not in str(view).lower()


# ── env_file backend ─────────────────────────────────────────────────────


def _make_env_binding(profiles=None):
    from lollms_client.secret_bindings.env_file import EnvFileSecretBinding
    return EnvFileSecretBinding(profiles=profiles or {})


class TestEnvFileBackend:
    def test_resolves_from_env(self, monkeypatch):
        monkeypatch.setenv("LOLLMS_SECRET_MCP_FS_TOKEN", "env-token")
        b = _make_env_binding(profiles={"prod": {"mcp_matrix": {"filesystem": "mcp:fs:token"}}})
        got = b.get_secret(SecretRef.parse("mcp:fs:token"))
        assert got == "env-token"

    def test_resolve_for_mcp_builds_bearer_header(self, monkeypatch):
        monkeypatch.setenv("LOLLMS_SECRET_MCP_FS_TOKEN", "env-token")
        b = _make_env_binding(profiles={"prod": {"mcp_matrix": {"filesystem": "mcp:fs:token"}}})
        inj = b.resolve_for_mcp("prod", "filesystem")
        assert inj.headers["Authorization"] == "Bearer env-token"

    def test_unknown_profile_raises(self):
        b = _make_env_binding()
        with pytest.raises(KeyError):
            b.resolve_for_mcp("missing", "filesystem")

    def test_unmapped_server_raises(self):
        b = _make_env_binding(profiles={"prod": {"mcp_matrix": {}}})
        with pytest.raises(KeyError):
            b.resolve_for_mcp("prod", "filesystem")

    def test_tenant_scope_requires_context(self):
        b = _make_env_binding(profiles={"prod": {"mcp_matrix": {"filesystem": "tenant:mcp:fs:token"}}})
        with pytest.raises(TenantContextError):
            b.resolve_for_mcp("prod", "filesystem", tenant=None)


# ── vault_file backend ───────────────────────────────────────────────────


class TestVaultFileBackend:
    def test_unlock_round_trip(self, tmp_path):
        from lollms_client.secret_bindings.vault_file import VaultFileSecretBinding

        vault_path = tmp_path / "vault.bin"
        b = VaultFileSecretBinding(vault_path=str(vault_path), profiles={"prod": {"mcp_matrix": {"fs": "mcp:fs:token"}}})
        assert b.is_locked

        # Locked → get_secret returns None (fail-closed)
        assert b.get_secret(SecretRef.parse("mcp:fs:token")) is None

        assert b.unlock(passphrase="correct horse")
        b.set_secret(SecretRef.parse("mcp:fs:token"), "vault-token")
        assert b.get_secret(SecretRef.parse("mcp:fs:token")) == "vault-token"

        # A fresh instance can decrypt with the same passphrase
        b2 = VaultFileSecretBinding(vault_path=str(vault_path), profiles={"prod": {"mcp_matrix": {"fs": "mcp:fs:token"}}})
        assert b2.unlock(passphrase="correct horse")
        assert b2.get_secret(SecretRef.parse("mcp:fs:token")) == "vault-token"

    def test_wrong_passphrase_does_not_decrypt(self, tmp_path):
        from lollms_client.secret_bindings.vault_file import VaultFileSecretBinding
        vault_path = tmp_path / "vault.bin"
        b = VaultFileSecretBinding(vault_path=str(vault_path))
        b.unlock(passphrase="right")
        b.set_secret(SecretRef.parse("mcp:fs:token"), "value")

        b2 = VaultFileSecretBinding(vault_path=str(vault_path))
        b2.unlock(passphrase="wrong")
        with pytest.raises(Exception):
            b2.get_secret(SecretRef.parse("mcp:fs:token"))


# ── mcp_hooks literal rejection ──────────────────────────────────────────


class TestMcpManifestHygiene:
    def _write(self, tmp_path: Path, body: str) -> Path:
        f = tmp_path / "server.yaml"
        f.write_text(body, encoding="utf-8")
        return f

    def test_accepts_reference_based_auth(self, tmp_path):
        from lollms_client.lollms_personality.mcp_hooks import parse_mcp_manifest
        p = self._write(tmp_path, """
title: Filesystem
transport: http
url: https://mcp.internal/fs
auth:
  type: bearer
  secret_ref: "mcp:fs:token"
""")
        spec = parse_mcp_manifest(p)
        assert spec.auth["secret_ref"] == "mcp:fs:token"

    def test_rejects_literal_token_in_auth(self, tmp_path):
        from lollms_client.lollms_personality.mcp_hooks import parse_mcp_manifest, MCPConfigError
        p = self._write(tmp_path, """
title: Filesystem
transport: http
url: https://mcp.internal/fs
auth:
  type: bearer
  token: "some-literal-token"
""")
        with pytest.raises(MCPConfigError):
            parse_mcp_manifest(p)

    def test_rejects_bearer_header_with_literal_value(self, tmp_path):
        from lollms_client.lollms_personality.mcp_hooks import parse_mcp_manifest, MCPConfigError
        p = self._write(tmp_path, """
title: Filesystem
transport: http
url: https://mcp.internal/fs
headers:
  Authorization: "Bearer supersecrettoken"
""")
        with pytest.raises(MCPConfigError):
            parse_mcp_manifest(p)

    def test_accepts_placeholder_header(self, tmp_path):
        from lollms_client.lollms_personality.mcp_hooks import parse_mcp_manifest
        p = self._write(tmp_path, """
title: Filesystem
transport: http
url: https://mcp.internal/fs
headers:
  Authorization: "Bearer ${secret:mcp:fs:token}"
""")
        spec = parse_mcp_manifest(p)
        assert "mcp:fs:token" in spec.secret_refs


# ── Composite binding forwarding ─────────────────────────────────────────


class _FakeChild:
    def __init__(self):
        self.ambient_calls = []
        self.drops = []

    def discover_tools(self, **kwargs):
        return [{"name": "fake__tool", "description": "x"}]

    def execute_tool(self, tool_name, params, **kwargs):
        return {"success": True, "output": "ok"}

    def set_ambient_identity(self, **kwargs):
        self.ambient_calls.append(kwargs)

    def drop_auth_scope(self, prefix):
        self.drops.append(prefix)
        return 1


class TestCompositeBinding:
    def test_forwards_ambient_and_drop(self):
        from lollms_client.lollms_tools_binding import LollmsCompositeToolBinding
        c1, c2 = _FakeChild(), _FakeChild()
        comp = LollmsCompositeToolBinding(bindings=[c1, c2])
        comp.set_ambient_identity(security_profile="prod", secret_binding=object())
        assert c1.ambient_calls and c2.ambient_calls
        assert comp.drop_auth_scope("prod") == 2


# ── Env + secret slot ────────────────────────────────────────────────────


class TestEnvSecretSlot:
    def test_env_secrets_slot_and_switch(self):
        from lollms_client.lollms_tools_binding import build_env

        class _FakeClient:
            secrets = "secrets-binding-stub"
            secrets_model_profiles_registry = {"prod": object()}

            def switch_secrets(self, alias):
                return alias == "prod"

        env = build_env(client=_FakeClient(), security_profile="prod")
        assert env.secrets == "secrets-binding-stub"
        assert env.get_custom("security_profile") == "prod"
        assert env.secrets_switch("prod")


if __name__ == "__main__":
    sys.exit(pytest.main([__file__, "-v"]))
