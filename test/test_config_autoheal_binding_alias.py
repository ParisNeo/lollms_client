
"""Self-heal: when the resolver rebounds a profile whose binding_alias pointed at
a sibling LOCAL llama_cpp profile but whose model is remote (non-.gguf), it must
persist the corrected binding_alias into the effective YAML config so the
warning never repeats on the next run."""
from __future__ import annotations

import sys
from pathlib import Path

import yaml

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lollms_client.lollms_config_cli_env import (
    _AUTOHEAL_DONE,
    _autoheal_profile_binding_alias,
)


def _write_cfg(tmp_path: Path) -> Path:
    cfg = {
        "llm": {
            "bindings": {
                "local_llama": {"binding_name": "llama_cpp_server"},
                "master_2": {"binding_name": "lollms"},
                "master": {"binding_name": "lollms"},
            },
            "profiles": {
                "qwen_3_8_27b_q3": {
                    "binding_alias": "LOCAL_LLAMA",
                    "model_name": "Qwen3.8-27B-UD-IQ3_XXS.gguf",
                },
                "deepseek": {
                    "binding_alias": "qwen_3_8_27b_q3",
                    "model_name": "DeepSeekV4.1Flash",
                },
            },
        }
    }
    f = tmp_path / "config.yaml"
    f.write_text(yaml.safe_dump(cfg, sort_keys=False), encoding="utf-8")
    return f


def test_autoheal_rewrites_only_the_broken_binding_alias(tmp_path):
    _AUTOHEAL_DONE.clear()
    f = _write_cfg(tmp_path)
    changed = _autoheal_profile_binding_alias("deepseek", "master_2", config_file=f)
    assert changed is True
    raw = yaml.safe_load(f.read_text(encoding="utf-8"))
    assert raw["llm"]["profiles"]["deepseek"]["binding_alias"] == "master_2"
    # everything else must be untouched
    assert raw["llm"]["profiles"]["qwen_3_8_27b_q3"]["binding_alias"] == "LOCAL_LLAMA"
    assert raw["llm"]["bindings"]["master_2"]["binding_name"] == "lollms"


def test_autoheal_is_idempotent(tmp_path):
    _AUTOHEAL_DONE.clear()
    f = _write_cfg(tmp_path)
    assert _autoheal_profile_binding_alias("deepseek", "master_2", config_file=f) is True
    # already correct now → no second write
    assert _autoheal_profile_binding_alias("deepseek", "master_2", config_file=f) is False


def test_autoheal_noop_on_missing_file(tmp_path):
    _AUTOHEAL_DONE.clear()
    missing = tmp_path / "nope.yaml"
    assert _autoheal_profile_binding_alias("deepseek", "master_2", config_file=missing) is False
