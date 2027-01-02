
"""Behavioral tests for the ascii_colors Menu-based active-model selector."""
from __future__ import annotations

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import lollms_client.apps.lollms_code.gui.settings_multi_agent as S
from lollms_client.lollms_agentic.model_ranking import (
    ModelCapability, ModelRankingConfig, RANKING_MODE_ACTIVE,
)


def _cap(alias, rank=1, enabled=True):
    return ModelCapability(alias=alias, model_name=alias, rank=rank,
                           pertinence=0.5, role_scores={"planner": 0.5},
                           enabled=enabled)


def _cfg():
    return ModelRankingConfig(mode=RANKING_MODE_ACTIVE,
                              models=[_cap("a", 1), _cap("b", 2, enabled=False), _cap("c", 3)])


# ── 1. dialog builds a checkbox Menu seeded with current enabled state ───

class _FakeMenu:
    instances = []

    def __init__(self, title, **kw):
        self.title = title
        self.kw = kw
        self.checkboxes = []
        self.ran = False
        _FakeMenu.instances.append(self)

    def add_checkbox(self, text, value=None, checked=False, **_):
        self.checkboxes.append({"text": text, "value": value, "checked": checked})
        return self

    def run(self):
        self.ran = True
        # emulate: user keeps a and c, adds b
        return [c["value"] for c in self.checkboxes if c["value"] in ("a", "b")]


def test_dialog_uses_checkbox_mode_and_filtering(monkeypatch):
    _FakeMenu.instances.clear()
    import ascii_colors
    monkeypatch.setattr(ascii_colors, "Menu", _FakeMenu)

    cfg = _cfg()
    result = S._select_active_models_dialog(cfg)

    assert len(_FakeMenu.instances) == 1
    m = _FakeMenu.instances[0]
    assert m.kw.get("mode") == "checkbox"
    assert m.kw.get("enable_filtering") is True
    # one checkbox per ranked model, seeded with its current enabled state
    assert [c["value"] for c in m.checkboxes] == ["a", "b", "c"]
    assert [c["checked"] for c in m.checkboxes] == [True, False, True]
    assert m.ran is True
    assert result == ["a", "b"]


def test_dialog_returns_none_when_no_models():
    cfg = ModelRankingConfig(mode=RANKING_MODE_ACTIVE, models=[])
    assert S._select_active_models_dialog(cfg) is None


def test_dialog_returns_none_on_ctrl_c(monkeypatch):
    class _BoomMenu(_FakeMenu):
        def run(self):
            raise KeyboardInterrupt

    import ascii_colors
    monkeypatch.setattr(ascii_colors, "Menu", _BoomMenu)
    assert S._select_active_models_dialog(_cfg()) is None


# ── 2. apply selection enables exactly the chosen aliases ─────────────────

def test_apply_selection_enables_only_chosen():
    cfg = _cfg()
    S._apply_active_model_selection(cfg, ["b"])
    by = cfg.by_alias()
    assert by["a"].enabled is False
    assert by["b"].enabled is True
    assert by["c"].enabled is False
    assert [m.alias for m in cfg.active_models()] == ["b"]


def test_apply_selection_empty_disables_all_and_deactivates():
    cfg = _cfg()
    S._apply_active_model_selection(cfg, [])
    assert cfg.active_models() == []
    assert cfg.is_active is False


def test_apply_selection_all_enabled():
    cfg = _cfg()
    S._apply_active_model_selection(cfg, ["a", "b", "c"])
    assert len(cfg.active_models()) == 3
    assert cfg.is_active is True
