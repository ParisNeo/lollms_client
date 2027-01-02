
"""Regression: a profile whose ``binding_alias`` names ANOTHER PROFILE (not a
binding) must be kept — inheriting the sibling's binding — instead of being
dropped, so it appears in the model ranking / active-model selector."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lollms_client.lollms_config_cli_env import _extract_profiles_from_env


def _env_with_sibling_profile():
    return {
        "LLM_BINDINGS_ALIAS_A_BINDING_NAME": "llama_cpp_server",
        "LLM_PROFILES_QWEN_3_8_27B_Q3_BINDING_ALIAS": "alias_a",
        "LLM_PROFILES_QWEN_3_8_27B_Q3_MODEL_NAME": "qwen3-8-27b-q3.gguf",
        # a LOCAL .gguf profile pointing at a sibling PROFILE alias, not a binding
        "LLM_PROFILES_DEEPSEEK_BINDING_ALIAS": "qwen_3_8_27b_q3",
        "LLM_PROFILES_DEEPSEEK_MODEL_NAME": "DeepSeekV4.1Flash.gguf",
    }


def _bindings():
    return {"alias_a": {"binding_name": "llama_cpp_server", "binding_config": {}}}


def test_profile_referencing_sibling_profile_is_kept():
    out = _extract_profiles_from_env("LLM", _bindings(), _env_with_sibling_profile())
    assert "deepseek" in out, "deepseek profile was dropped by the resolver"
    ds = out["deepseek"]
    assert ds["binding_name"] == "llama_cpp_server"
    assert ds["model_name"] == "DeepSeekV4.1Flash.gguf"


def test_profile_referencing_unknown_alias_still_skipped():
    env = {
        "LLM_BINDINGS_ALIAS_A_BINDING_NAME": "llama_cpp_server",
        "LLM_PROFILES_GHOST_BINDING_ALIAS": "no_such_binding_or_profile",
        "LLM_PROFILES_GHOST_MODEL_NAME": "ghost",
    }
    out = _extract_profiles_from_env("LLM", _bindings(), env)
    assert "ghost" not in out


def test_deepseek_lands_in_the_ranking_capabilities():
    from lollms_client.lollms_agentic.model_ranking import build_capabilities
    profiles = _extract_profiles_from_env("LLM", _bindings(), _env_with_sibling_profile())
    caps = build_capabilities(profiles)
    aliases = {c.alias for c in caps}
    assert "deepseek" in aliases
