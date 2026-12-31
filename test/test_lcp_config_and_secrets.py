
"""Tests for LCP declarative configuration + secrets-backed binding."""

from __future__ import annotations

import importlib.util
import types
from pathlib import Path

import pytest
from pydantic import BaseModel, Field

from lollms_client.secret_bindings import (
    SecretProfile,
    SecretRef,
    LollmsSecretBinding,
)
from lollms_client.tools_bindings.lcp.tool_config import (
    ToolConfigBuilder,
    schema_from_dict,
    schema_from_module,
    schema_from_pydantic,
    build_configs_from_secret_profile,
)


class _MemSecrets(LollmsSecretBinding):
    """In-memory secret binding for tests."""

    def __init__(self):
        super().__init__(binding_name="mem")
        self._store = {}

    def get_secret(self, ref, *, tenant=None):
        return self._store.get(ref.key)

    def set_secret(self, ref, value, *, tenant=None):
        self._store[ref.key] = value

    def delete_secret(self, ref, *, tenant=None):
        return self._store.pop(ref.key, None) is not None


class _SampleConfig(BaseModel):
    bridge_ip: str = Field(..., description="bridge IP")
    units: str = "metric"
    api_key: str = Field("", json_schema_extra={"secret": True})


# ── schema discovery / normalisation ─────────────────────────────────────────


def test_schema_from_pydantic_marks_secret_fields():
    sch = schema_from_pydantic("hue", _SampleConfig)
    assert sch.field_names() == ["bridge_ip", "units", "api_key"]
    assert [f.name for f in sch.secret_fields()] == ["api_key"]
    bridge = sch.get("bridge_ip")
    assert bridge.required is True


def test_schema_from_dict_supports_fields_and_properties_shapes():
    s1 = schema_from_dict("x", {"fields": [{"name": "a", "type": "str", "required": True}]})
    assert s1.get("a").required is True

    s2 = schema_from_dict(
        "y",
        {"properties": {"k": {"type": "string", "secret": True}}, "required": []},
    )
    assert s2.get("k").secret is True


def test_schema_from_module_returns_none_without_schema():
    mod = types.ModuleType("noschema")
    assert schema_from_module("noschema", mod) is None


def test_schema_from_module_discovers_config_schema():
    mod = types.ModuleType("withschema")
    mod.CONFIG_SCHEMA = _SampleConfig
    sch = schema_from_module("withschema", mod)
    assert sch is not None
    assert "api_key" in sch.field_names()


# ── builder + validation ─────────────────────────────────────────────────────


def test_builder_validates_and_applies_defaults():
    cfg = ToolConfigBuilder("hue", _SampleConfig).set("bridge_ip", "10.0.0.1").build()
    assert cfg["bridge_ip"] == "10.0.0.1"
    assert cfg["units"] == "metric"  # default applied


def test_builder_rejects_missing_required_field():
    with pytest.raises(ValueError):
        ToolConfigBuilder("hue", _SampleConfig).build()


def test_builder_resolves_secret_from_binding():
    binding = _MemSecrets()
    binding.set_secret(SecretRef("hue:api_key"), "TOPSECRET")
    cfg = (
        ToolConfigBuilder("hue", _SampleConfig)
        .set("bridge_ip", "10.0.0.1")
        .set_secret("api_key", "hue:api_key")
        .resolve_secrets(binding)
        .build()
    )
    assert cfg["api_key"] == "TOPSECRET"


def test_builder_secret_resolution_fails_closed_when_missing():
    binding = _MemSecrets()
    with pytest.raises(KeyError):
        (
            ToolConfigBuilder("hue", _SampleConfig)
            .set("bridge_ip", "10.0.0.1")
            .set_secret("api_key", "hue:missing_key")
            .resolve_secrets(binding)
            .build()
        )


# ── secret profile → tool configs ────────────────────────────────────────────


def test_build_configs_from_secret_profile_resolves_credentials():
    binding = _MemSecrets()
    binding.set_secret(SecretRef("hue:api_key"), "HUEKEY")
    binding.register_profile(
        SecretProfile(name="prod", mcp_matrix={"hue:api_key": "hue:api_key"})
    )

    configs = build_configs_from_secret_profile(
        binding,
        "prod",
        {"hue": _SampleConfig},
        plain_values={"hue": {"bridge_ip": "192.168.1.9", "units": "imperial"}},
    )
    assert configs["hue"]["bridge_ip"] == "192.168.1.9"
    assert configs["hue"]["units"] == "imperial"
    assert configs["hue"]["api_key"] == "HUEKEY"


def test_build_configs_from_secret_profile_fails_closed_on_missing_credential():
    binding = _MemSecrets()
    binding.register_profile(
        SecretProfile(name="prod", mcp_matrix={"hue:api_key": "hue:does_not_exist"})
    )
    with pytest.raises(KeyError):
        build_configs_from_secret_profile(
            binding,
            "prod",
            {"hue": _SampleConfig},
            plain_values={"hue": {"bridge_ip": "1.1.1.1"}},
        )


# ── LCP validation wiring ────────────────────────────────────────────────────


def test_lcp_validate_tool_config_accepts_valid_and_passes_raw_on_invalid():
    from lollms_client.tools_bindings.lcp import LCPBinding

    mod = types.ModuleType("fake_lib")
    mod.CONFIG_SCHEMA = _SampleConfig

    binding = LCPBinding()
    valid = binding._validate_tool_config("fake_lib", mod, {"bridge_ip": "1.2.3.4"})
    assert valid["bridge_ip"] == "1.2.3.4"
    assert valid["units"] == "metric"  # default applied by schema

    raw_invalid = {"confirm_handler": lambda x: x}  # missing required bridge_ip
    out = binding._validate_tool_config("fake_lib", mod, raw_invalid)
    assert out is raw_invalid  # soft: raw dict passed through unchanged


def test_lcp_host_tool_configs_accepts_builder_object():
    from lollms_client.tools_bindings.lcp import LCPBinding

    builder = ToolConfigBuilder("hue", _SampleConfig).set("bridge_ip", "9.9.9.9")
    binding = LCPBinding(host_tool_configs={"hue": builder})
    # The builder is materialised when the config is applied to a module.
    mod = types.ModuleType("hue")
    result = binding._validate_tool_config("hue", mod, {"dummy": 1})
    # no schema on `mod` -> raw dict passes through; builder path is exercised
    assert isinstance(result, dict)
