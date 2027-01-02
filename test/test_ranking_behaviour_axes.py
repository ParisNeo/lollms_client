
"""Behaviour axes (intelligence / speed / cost) drive model selection:
orchestrator = most intelligent; atomic workers = fastest/cheapest;
a refused staged report escalates to a next-stronger model."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lollms_client.lollms_agentic.model_ranking import (
    ModelCapability,
    ModelRankingConfig,
    build_capabilities,
)


def _cfg():
    caps = build_capabilities({
        # big remote frontier model → high intelligence, slower, pricier
        "bigbrain": {"model_name": "DeepSeekV4.1Flash", "binding_name": "lollms",
                     "ctx_size": 200_000, "reasoning_class": "frontier", "cost_per_1m": 2.0},
        # small local model → fast + free, low intelligence
        "tiny": {"model_name": "tiny-coder.gguf", "binding_name": "llama_cpp_server",
                 "ctx_size": 8192, "reasoning_class": "minimal"},
        # middle model
        "mid": {"model_name": "mid-coder.gguf", "binding_name": "llama_cpp_server",
                "ctx_size": 65_536, "reasoning_class": "strong"},
    })
    return ModelRankingConfig(models=caps)


def test_axes_are_derived_and_persisted():
    cfg = _cfg()
    big = cfg.by_alias()["bigbrain"]
    tiny = cfg.by_alias()["tiny"]
    assert big.intelligence > tiny.intelligence
    assert tiny.speed > big.speed
    assert tiny.cost_score >= big.cost_score
    # persisted round-trip
    cfg2 = ModelRankingConfig.from_dict(cfg.to_dict())
    assert cfg2.by_alias()["bigbrain"].intelligence == big.intelligence
    assert cfg2.by_alias()["tiny"].speed == tiny.speed


def test_orchestrator_picks_most_intelligent():
    cfg = _cfg()
    assert cfg.most_intelligent().alias == "bigbrain"


def test_worker_picks_fastest_then_cheapest():
    cfg = _cfg()
    assert cfg.best_worker(tier="fastest").alias == "tiny"
    assert cfg.best_worker(tier="cheapest").alias == "tiny"


def test_next_tier_up_escalates_to_stronger_model():
    cfg = _cfg()
    tiny = cfg.by_alias()["tiny"]
    stronger = cfg.next_tier_up(tiny)
    assert stronger is not None
    assert stronger.intelligence > tiny.intelligence
    # escalating from the strongest: nothing is stronger, so it falls back to
    # the most intelligent OTHER model (never loops back to itself).
    top = cfg.by_alias()["bigbrain"]
    nxt = cfg.next_tier_up(top)
    assert nxt is None or nxt.alias != top.alias
    if nxt is not None:
        assert nxt.alias == "mid"


def test_policy_fields_and_manual_rank_still_coexist():
    cfg = _cfg()
    cfg.set_manual_rank("tiny", 1)
    assert cfg.ranked()[0].alias == "tiny"          # manual wins the display
    assert cfg.most_intelligent().alias == "bigbrain"  # policy is capability-driven
