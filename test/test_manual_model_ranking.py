
"""Manual model ranking: operator pins always win over the auto order, survive
reprocessing, and clear cleanly. Plus the advanced scoring helpers."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lollms_client.lollms_agentic.model_ranking import (
    ModelCapability,
    ModelRankingConfig,
    build_capabilities,
    rank_capabilities,
    reprocess_config,
)


def _cfg():
    caps = build_capabilities({
        "gemma": {"model_name": "gemma-e2b.gguf", "binding_name": "llama_cpp_server"},
        "deepseek": {"model_name": "DeepSeekV4.1Flash", "binding_name": "lollms",
                     "is_default": True},
        "glm": {"model_name": "GLM-5.3", "binding_name": "lollms", "ctx_size": 200000},
    })
    return ModelRankingConfig(models=caps, harness_model="deepseek")


def test_set_manual_rank_pins_model_to_top():
    cfg = _cfg()
    assert cfg.ranked()[0].alias != "gemma"
    assert cfg.set_manual_rank("gemma", 1)
    assert cfg.ranked()[0].alias == "gemma"
    assert cfg.by_alias()["gemma"].manual_rank == 1


def test_clear_manual_rank_restores_auto_order():
    cfg = _cfg()
    cfg.set_manual_rank("gemma", 1)
    assert cfg.ranked()[0].alias == "gemma"
    cfg.set_manual_rank("gemma", None)
    assert cfg.by_alias()["gemma"].manual_rank is None
    assert cfg.ranked()[0].alias != "gemma"


def test_move_manual_swaps_neighbours_and_materialises_order():
    cfg = _cfg()
    order0 = [m.alias for m in cfg.ranked()]
    assert cfg.move_manual(order0[2], -1)
    order1 = [m.alias for m in cfg.ranked()]
    assert order1[1] == order0[2] and order1[2] == order0[1]


def test_manual_rank_survives_reprocess():
    cfg = _cfg()
    cfg.set_manual_rank("gemma", 1)
    profiles = {
        "gemma": {"model_name": "gemma-e2b.gguf", "binding_name": "llama_cpp_server"},
        "deepseek": {"model_name": "DeepSeekV4.1Flash", "binding_name": "lollms",
                     "is_default": True},
        "glm": {"model_name": "GLM-5.3", "binding_name": "lollms", "ctx_size": 200000},
    }
    out = reprocess_config(cfg, model_profiles=profiles)
    assert out.by_alias()["gemma"].manual_rank == 1
    assert out.ranked()[0].alias == "gemma"


def test_clear_manual_ranks_clears_all():
    cfg = _cfg()
    cfg.set_manual_rank("gemma", 1)
    cfg.set_manual_rank("glm", 2)
    cfg.clear_manual_ranks()
    assert all(m.manual_rank is None for m in cfg.models)


def test_rank_capabilities_places_pinned_before_auto():
    caps = [
        ModelCapability(alias="a", pertinence=0.9),
        ModelCapability(alias="b", pertinence=0.1, manual_rank=1),
    ]
    out = rank_capabilities(caps)
    assert out[0].alias == "b"
    assert [c.rank for c in out] == [1, 2]


def test_default_profile_gets_pertinence_nudge():
    caps = build_capabilities({
        "plain": {"model_name": "plain-model", "binding_name": "lollms"},
        "chosen": {"model_name": "plain-model", "binding_name": "lollms",
                   "is_default": True},
    })
    by_alias = {c.alias: c for c in caps}
    assert by_alias["chosen"].pertinence > by_alias["plain"].pertinence


def test_quality_tier_and_score_breakdown():
    cap = ModelCapability(alias="x", ctx_size=200_000, reasoning_class="frontier")
    assert cap.quality_tier == "frontier"
    rows = cap.score_breakdown()
    labels = {r["label"] for r in rows}
    assert {"planner", "coder", "reasoner", "tool", "vision", "bonuses"} <= labels
