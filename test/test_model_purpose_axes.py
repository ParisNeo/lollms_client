
"""Per-model purpose axes: all start at 50%, the operator can set/lock them,
auto mode fills the rest (derivation + internet), and selection is
purpose-aware so coding / text / security / scouting roles get the right model."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lollms_client.lollms_agentic.model_ranking import (
    PURPOSE_KEYS,
    ModelCapability,
    ModelRankingConfig,
    build_capabilities,
    enrich_with_internet,
)


def _cfg():
    caps = build_capabilities({
        "coder-model": {"model_name": "qwen-coder.gguf", "binding_name": "llama_cpp_server",
                        "ctx_size": 65_536},
        "chat-model": {"model_name": "chat-assistant.gguf", "binding_name": "llama_cpp_server",
                       "ctx_size": 8_192},
        "sec-model": {"model_name": "sec-auditor.gguf", "binding_name": "llama_cpp_server",
                      "ctx_size": 32_768},
    })
    return ModelRankingConfig(models=caps)


def test_every_purpose_starts_at_50_percent():
    cap = ModelCapability(alias="x")
    for k in PURPOSE_KEYS:
        assert cap.purpose(k) == 0.5, f"{k} should default to 0.5"


def test_manual_set_locks_the_axis():
    cap = ModelCapability(alias="x")
    cap.set_purpose("coding", 0.95)
    assert cap.purpose("coding") == 0.95
    assert cap.is_purpose_locked("coding")
    # auto derivation must NOT overwrite a locked axis
    cap.role_scores = {}
    from lollms_client.lollms_agentic.model_ranking import compute_role_scores
    compute_role_scores(cap)
    assert cap.purpose("coding") == 0.95


def test_unlock_returns_axis_to_auto():
    cap = ModelCapability(alias="x")
    cap.set_purpose("text_writing", 0.9)
    cap.set_purpose("text_writing", None)
    assert not cap.is_purpose_locked("text_writing")


def test_coding_role_picks_the_coder_model():
    cfg = _cfg()
    assert cfg.best_for_purpose("coding").alias == "coder-model"


def test_security_role_picks_the_security_model():
    cfg = _cfg()
    assert cfg.best_for_purpose("security").alias == "sec-model"


def test_manual_purpose_override_changes_the_pick():
    cfg = _cfg()
    # operator says the chat model is actually the text-writing expert
    cfg.set_purpose("chat-model", "text_writing", 1.0)
    cfg.set_purpose("coder-model", "text_writing", 0.1)
    assert cfg.best_for_purpose("text_writing").alias == "chat-model"


def test_enrichment_fills_purposes_but_respects_manual_lock():
    caps = build_capabilities({"m": {"model_name": "m-1", "binding_name": "lollms"}})
    caps[0].set_purpose("coding", 0.9)          # operator locked coding
    reply = json.dumps({"m-1": {"purposes": {"coding": 0.1, "security": 0.8}}})
    caps, meta = enrich_with_internet(caps, lambda p: reply, verbose=False)
    assert caps[0].purpose("coding") == 0.9, "manual lock must survive enrichment"
    assert caps[0].purpose("security") == 0.8, "unlocked axis filled from internet"


def test_purposes_persist_round_trip():
    cfg = _cfg()
    cfg.set_purpose("coder-model", "coding", 0.97)
    cfg2 = ModelRankingConfig.from_dict(cfg.to_dict())
    c2 = cfg2.by_alias()["coder-model"]
    assert c2.purpose("coding") == 0.97
    assert c2.is_purpose_locked("coding")
