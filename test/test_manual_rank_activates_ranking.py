
"""Manual ranking is an unambiguous request to USE the ranking: pinning,
moving, editing a model or setting a purpose must re-activate a config that
was left REVOKED (otherwise the harness reports 'ranking absent or revoked'
even though the operator just curated it)."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from lollms_client.lollms_agentic.model_ranking import (
    RANKING_MODE_ACTIVE,
    RANKING_MODE_REVOKED,
    ModelCapability,
    ModelRankingConfig,
)


def _cfg() -> ModelRankingConfig:
    cfg = ModelRankingConfig(models=[
        ModelCapability(alias="a", model_name="a.gguf", pertinence=0.9, rank=1),
        ModelCapability(alias="b", model_name="b.gguf", pertinence=0.5, rank=2),
    ])
    cfg.mode = RANKING_MODE_REVOKED
    return cfg


def test_revoked_config_reports_itself_inactive():
    cfg = _cfg()
    assert cfg.mode == RANKING_MODE_REVOKED
    assert cfg.is_active is False


def test_set_manual_rank_activates_a_revoked_config():
    cfg = _cfg()
    assert cfg.set_manual_rank("b", 1) is True
    assert cfg.mode == RANKING_MODE_ACTIVE
    assert cfg.is_active is True
    assert cfg.ranked()[0].alias == "b"


def test_move_manual_activates_a_revoked_config():
    cfg = _cfg()
    assert cfg.move_manual("b", -1) is True
    assert cfg.mode == RANKING_MODE_ACTIVE
    assert cfg.is_active is True


def test_edit_model_activates_a_revoked_config():
    cfg = _cfg()
    assert cfg.edit_model("a", ctx_size=65536) is True
    assert cfg.mode == RANKING_MODE_ACTIVE


def test_set_purpose_activates_a_revoked_config():
    cfg = _cfg()
    assert cfg.set_purpose("a", "coding", 0.9) is True
    assert cfg.mode == RANKING_MODE_ACTIVE
    assert cfg.is_active is True


def test_clear_pin_also_activates():
    """Clearing a pin is still an operator ranking action."""
    cfg = _cfg()
    cfg.set_manual_rank("a", 1)          # activates
    cfg.mode = RANKING_MODE_REVOKED      # revoke again
    assert cfg.set_manual_rank("a", None) is True
    assert cfg.mode == RANKING_MODE_ACTIVE
