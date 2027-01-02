
"""The CLI wizard's per-profile edit menu must expose FORCED_CONTEXT_SIZE
(context size) for LLM profiles even when the key was never set, and accept
both a numeric value and clearing it back to unset."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import lollms_client.lollms_config_cli_env as CE


def test_llm_profile_defaults_include_forced_context_size():
    assert "FORCED_CONTEXT_SIZE" in CE._LLM_PROFILE_DEFAULTS


def test_edit_menu_backfills_forced_context_size_for_llm_profiles():
    """Opening the profile edit menu backfills the key so it can be edited."""
    cmap = {
        "LLM_PROFILES_DEEPSEEK_BINDING_ALIAS": "master",
        "LLM_PROFILES_DEEPSEEK_MODEL_NAME": "DeepSeekV4.1Flash",
    }
    # Simulate the backfill block that runs at the top of _edit_keys_menu.
    prefix_upper = "LLM_PROFILES_DEEPSEEK_"
    existing = {k.upper() for k in cmap}
    for default_key, default_val in CE._LLM_PROFILE_DEFAULTS.items():
        full_key = f"{prefix_upper}{default_key}"
        if full_key not in existing:
            cmap[full_key] = default_val
    assert cmap["LLM_PROFILES_DEEPSEEK_FORCED_CONTEXT_SIZE"] == ""


def test_forced_context_size_is_an_int_key():
    assert "FORCED_CONTEXT_SIZE" in CE._PROFILE_INT_KEYS


def test_extract_reads_forced_context_size():
    env = {
        "LLM_BINDINGS_MASTER_BINDING_NAME": "lollms",
        "LLM_PROFILES_DEEPSEEK_BINDING_ALIAS": "master",
        "LLM_PROFILES_DEEPSEEK_MODEL_NAME": "DeepSeekV4.1Flash",
        "LLM_PROFILES_DEEPSEEK_FORCED_CONTEXT_SIZE": "131072",
    }
    bindings = CE._extract_bindings_from_env("LLM", env)
    profs = CE._extract_profiles_from_env("LLM", bindings, env)
    assert profs["deepseek"]["forced_context_size"] == 131072


def test_extract_ignores_blank_forced_context_size():
    env = {
        "LLM_BINDINGS_MASTER_BINDING_NAME": "lollms",
        "LLM_PROFILES_DEEPSEEK_BINDING_ALIAS": "master",
        "LLM_PROFILES_DEEPSEEK_MODEL_NAME": "DeepSeekV4.1Flash",
        "LLM_PROFILES_DEEPSEEK_FORCED_CONTEXT_SIZE": "",
    }
    bindings = CE._extract_bindings_from_env("LLM", env)
    profs = CE._extract_profiles_from_env("LLM", bindings, env)
    assert profs["deepseek"].get("forced_context_size") is None
