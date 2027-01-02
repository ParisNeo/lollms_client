
"""Behavioral tests for the multi-agent model SUBSET (include/exclude) feature."""
from __future__ import annotations

import sys
import time
from pathlib import Path
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lollms_client.lollms_agentic.model_ranking import (
    ModelCapability,
    ModelRankingConfig,
    reprocess_config,
    summarize_config,
    RANKING_MODE_ACTIVE,
)


def _cap(alias, rank=1, planner=0.9, vision=0.0, enabled=True, **kw):
    return ModelCapability(
        alias=alias, model_name=alias, rank=rank, pertinence=0.5,
        role_scores={"planner": planner, "coder": planner, "vision": vision},
        enabled=enabled, **kw,
    )


def _cfg(*caps):
    return ModelRankingConfig(mode=RANKING_MODE_ACTIVE, models=list(caps))


# ── 1. ModelCapability.enabled round-trips through dict ───────────────────

def test_enabled_flag_roundtrips_to_dict():
    c = _cap("m1", enabled=False)
    assert c.enabled is False
    assert c.to_dict()["enabled"] is False
    assert ModelCapability.from_dict(c.to_dict()).enabled is False


def test_enabled_defaults_true_when_absent_from_dict():
    d = _cap("m1").to_dict()
    d.pop("enabled")
    assert ModelCapability.from_dict(d).enabled is True


# ── 2. active_models / ranked ─────────────────────────────────────────────

def test_active_models_is_the_enabled_subset_in_rank_order():
    cfg = _cfg(_cap("a", rank=2), _cap("b", rank=1, enabled=False), _cap("c", rank=3))
    assert [m.alias for m in cfg.active_models()] == ["a", "c"]
    # ranked() still returns everything (the UI table shows excluded models too)
    assert [m.alias for m in cfg.ranked()] == ["b", "a", "c"]


# ── 3. best_for never picks an excluded (disabled) model ──────────────────

def test_best_for_skips_disabled_models():
    cfg = _cfg(
        _cap("best", rank=1, planner=0.99, enabled=False),
        _cap("second", rank=2, planner=0.70),
    )
    assert cfg.best_for("planner").alias == "second"


def test_best_for_none_when_everything_is_disabled():
    cfg = _cfg(_cap("a", enabled=False), _cap("b", enabled=False))
    assert cfg.best_for("planner") is None


# ── 4. resolve_model honours exclusion even by explicit name ──────────────

def test_resolve_model_by_name_honours_enabled():
    cfg = _cfg(_cap("a", rank=1), _cap("b", rank=2, planner=0.5))
    assert cfg.resolve_model("a", fallback_role="planner").alias == "a"


def test_resolve_model_refuses_a_disabled_named_model():
    cfg = _cfg(
        _cap("excluded", rank=1, planner=0.99, enabled=False),
        _cap("usable", rank=2, planner=0.40),
    )
    # ask for the excluded model by name → must fall back to an enabled one
    assert cfg.resolve_model("excluded", fallback_role="planner").alias == "usable"


def test_resolve_model_returns_none_if_nothing_enabled():
    cfg = _cfg(_cap("excluded", enabled=False))
    assert cfg.resolve_model("excluded", fallback_role="planner") is None


# ── 5. is_active requires at least one enabled model ──────────────────────

def test_is_active_false_when_all_models_excluded():
    cfg_active = _cfg(_cap("a", enabled=True))
    assert cfg_active.is_active is True
    cfg_all_off = _cfg(_cap("a", enabled=False), _cap("b", enabled=False))
    assert cfg_all_off.is_active is False


# ── 6. edit_model toggles enabled ─────────────────────────────────────────

def test_edit_model_can_toggle_enabled():
    cfg = _cfg(_cap("a", enabled=True))
    assert cfg.edit_model("a", enabled=False) is True
    assert cfg.by_alias()["a"].enabled is False
    assert cfg.active_models() == []


# ── 7. reprocess preserves the include/exclude choice ─────────────────────

def test_reprocess_preserves_enabled_flags():
    cfg = _cfg(
        _cap("a", rank=1, enabled=True),
        _cap("b", rank=2, enabled=False),
    )
    cfg2 = reprocess_config(cfg)
    by_alias = cfg2.by_alias()
    assert by_alias["a"].enabled is True
    assert by_alias["b"].enabled is False


# ── 8. summarize counts enabled vs total ──────────────────────────────────

def test_summarize_reports_enabled_over_total():
    cfg = _cfg(_cap("a", enabled=True), _cap("b", enabled=False), _cap("c", enabled=False))
    s = summarize_config(cfg)
    assert "1/3 enabled" in s


# ── 9. harness: catalog lists only enabled models ─────────────────────────

class _FakeRankingEntry:
    def __init__(self, alias="m1", model_name="m1"):
        self.alias = alias
        self.model_name = model_name


class _FakeRanking(ModelRankingConfig):
    limits = {}
    is_active = True


def _harness(ranking):
    from lollms_client.lollms_agentic.harness import MultiAgentHarness
    prefs = SimpleNamespace(
        enable_multi_agent_mode=True,
        ma_max_rounds=3, ma_worker_rounds=2, ma_max_agents=4, ma_max_total_rounds=20,
        reasoning_effort=None, workspace_path=str(Path(__file__).parent),
        _ma_chat_kwargs={}, _ma_worker_chat_kwargs={},
    )
    personality = SimpleNamespace(workspace_path=str(Path(__file__).parent))
    return MultiAgentHarness(personality, SimpleNamespace(), prefs, ranking=ranking,
                             callback=lambda *a, **k: None)


def test_harness_model_catalog_omits_excluded_models():
    cfg = _cfg(
        _cap("included", rank=1, enabled=True),
        _cap("excluded", rank=2, enabled=False),
    )
    h = _harness(cfg)
    catalog = h._model_catalog()
    assert "included" in catalog
    assert "excluded" not in catalog


def test_harness_vision_promotion_refuses_a_disabled_alias():
    # The requested alias is disabled + not a VLM; the enabled VLM must win.
    cfg = _cfg(
        _cap("text_only_disabled", rank=1, vision=0.0, enabled=False),
        _cap("vision_enabled", rank=2, vision=0.95, enabled=True, is_vlm=True),
    )
    h = _harness(cfg)
    chosen = h._ensure_vision_model("text_only_disabled", has_images=True)
    assert chosen == "vision_enabled"
