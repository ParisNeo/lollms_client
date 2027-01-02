
"""Regression: a stale saved ranking is reconciled against live model profiles
so newly added/renamed/removed models appear in the ranking + selector."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lollms_client.lollms_agentic.model_ranking import (
    ModelCapability, ModelRankingConfig, RANKING_MODE_ACTIVE,
    sync_config_with_profiles,
)


def _stale_cfg():
    return ModelRankingConfig(mode=RANKING_MODE_ACTIVE, models=[
        ModelCapability(alias="old_a", model_name="old_a", rank=1, pertinence=.5,
                        role_scores={"planner": .5}),
        ModelCapability(alias="old_b", model_name="old_b", rank=2, pertinence=.5,
                        role_scores={"planner": .5}),
    ])


def _live_profiles():
    # shape matches lollms_config_cli_env._extract_profiles_from_env output:
    # each resolved profile carries an explicit binding_name.
    return {
        "gemma": {"binding_alias": "local_llama", "binding_name": "llama_cpp_server",
                  "model_name": "gemma.gguf"},
        "deepseek": {"binding_alias": "master", "binding_name": "lollms",
                     "model_name": "DeepSeekV4.1Flash"},
    }


def _resolver(alias):
    return {"LOCAL_LLAMA": "llama_cpp_server", "MASTER": "lollms"}.get(
        (_live_profiles().get(alias, {}) or {}).get("binding_alias", ""),
        "",
    )


def test_sync_adds_missing_models_and_drops_stale_ones():
    cfg, changed = sync_config_with_profiles(_stale_cfg(), _live_profiles(), _resolver)
    assert changed is True
    aliases = {m.alias for m in cfg.models}
    assert aliases == {"gemma", "deepseek"}
    assert "deepseek" in aliases
    ds = cfg.by_alias()["deepseek"]
    assert ds.model_name == "DeepSeekV4.1Flash"
    assert ds.binding_name == "lollms"


def test_sync_is_a_noop_when_aliases_match():
    cfg, _ = sync_config_with_profiles(_stale_cfg(), _live_profiles(), _resolver)
    cfg2, changed = sync_config_with_profiles(cfg, _live_profiles(), _resolver)
    assert changed is False
    assert cfg2 is cfg


def test_sync_preserves_enabled_flags_for_retained_models():
    cfg, _ = sync_config_with_profiles(_stale_cfg(), _live_profiles(), _resolver)
    cfg.edit_model("deepseek", enabled=False)
    # drift again (a new profile appears) → enabled=False must survive
    live = _live_profiles()
    live["glm"] = {"binding_alias": "MASTER", "model_name": "GLM"}
    cfg2, changed = sync_config_with_profiles(cfg, live, _resolver)
    assert changed is True
    assert cfg2.by_alias()["deepseek"].enabled is False
