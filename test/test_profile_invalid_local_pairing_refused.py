
"""Regression: a profile whose binding_alias names a sibling LOCAL llama_cpp
profile but whose model_name is remote (not .gguf) must NOT inherit the local
binding — it must be refused with a warning (previously it silently produced
llama_cpp_server + DeepSeekV4.1Flash -> "Model not found")."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lollms_client.lollms_config_cli_env import _extract_profiles_from_env


def _env():
    return {
        "LLM_BINDINGS_LOCAL_LLAMA_BINDING_NAME": "llama_cpp_server",
        "LLM_BINDINGS_MASTER_BINDING_NAME": "lollms",
        "LLM_PROFILES_QWEN_3_8_27B_Q3_BINDING_ALIAS": "local_llama",
        "LLM_PROFILES_QWEN_3_8_27B_Q3_MODEL_NAME": "qwen3-8-27b-q3.gguf",
        # remote model pointed at a LOCAL llama profile alias
        "LLM_PROFILES_DEEPSEEK_BINDING_ALIAS": "qwen_3_8_27b_q3",
        "LLM_PROFILES_DEEPSEEK_MODEL_NAME": "DeepSeekV4.1Flash",
    }


def _bindings():
    return {
        "local_llama": {"binding_name": "llama_cpp_server", "binding_config": {}},
        "master": {"binding_name": "lollms", "binding_config": {}},
    }


def test_remote_model_pointed_at_local_profile_is_rebound_to_remote():
    """A remote model whose binding_alias names a LOCAL llama_cpp sibling profile
    must NOT inherit that local binding — it is rebound to a REMOTE binding."""
    out = _extract_profiles_from_env("LLM", _bindings(), _env())
    assert "deepseek" in out, "the profile must survive (rebound), not be dropped"
    ds = out["deepseek"]
    assert ds["binding_name"] == "lollms", ds
    assert "llama_cpp" not in ds["binding_name"]


def test_remote_model_is_dropped_when_no_remote_binding_exists():
    """With NO remote binding available there is nothing sane to rebind to —
    the profile must be skipped rather than silently bound to llama_cpp."""
    local_only = {"local_llama": {"binding_name": "llama_cpp_server", "binding_config": {}}}
    out = _extract_profiles_from_env("LLM", local_only, _env())
    assert "deepseek" not in out


def test_local_gguf_profile_still_inherits_from_local_sibling():
    env = {
        "LLM_BINDINGS_LOCAL_LLAMA_BINDING_NAME": "llama_cpp_server",
        "LLM_PROFILES_QWEN_3_8_27B_Q3_BINDING_ALIAS": "local_llama",
        "LLM_PROFILES_QWEN_3_8_27B_Q3_MODEL_NAME": "qwen3-8-27b-q3.gguf",
        # a .gguf model pointed at a local profile alias → inheritance is FINE
        "LLM_PROFILES_MY_LOCAL_BINDING_ALIAS": "qwen_3_8_27b_q3",
        "LLM_PROFILES_MY_LOCAL_MODEL_NAME": "other-model.gguf",
    }
    out = _extract_profiles_from_env("LLM", _bindings(), env)
    assert "my_local" in out
    assert out["my_local"]["binding_name"] == "llama_cpp_server"
