
"""Behavioral test: the CLI multi-agent menu exposes an Active Models entry and
the checkbox selector applies the chosen subset to the ranking config."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from ascii_colors import Menu
from lollms_client.lollms_agentic.model_ranking import (
    ModelCapability, ModelRankingConfig, RANKING_MODE_ACTIVE, save_config, load_config,
)
import lollms_client.apps.lollms_code.cli as CLI
from lollms_client.lollms_config_cli_env import _BACK_VALUE


def _cfg_with_models():
    return ModelRankingConfig(mode=RANKING_MODE_ACTIVE, models=[
        ModelCapability(alias="a", model_name="a", rank=1, pertinence=.5,
                        role_scores={"planner": .5}, enabled=True),
        ModelCapability(alias="b", model_name="b", rank=2, pertinence=.5,
                        role_scores={"planner": .5}, enabled=False),
        ModelCapability(alias="c", model_name="c", rank=3, pertinence=.5,
                        role_scores={"planner": .5}, enabled=True),
    ])


def _run_menu(tmp_path, monkeypatch, picks):
    cfg = _cfg_with_models()
    p = tmp_path / "ranking.json"
    save_config(cfg, p)

    class _Cfg:
        enable_multi_agent_mode = True
        ma_ranking_config_path = str(p)
        ma_max_rounds = 12
        ma_worker_rounds = 6
        ma_max_agents = 6
        ma_max_total_rounds = 80
        ma_enable_internet_enrichment = False
        ma_harness_model = ""
        ma_orchestrator_model = ""
        llm_model_profiles = {}
        def save(self):
            pass

    captured = []
    state = {"n": 0}
    orig_add = Menu.add_choice
    def _spy(self, text, value=None, *a, **k):
        captured.append((text, value))
        return orig_add(self, text, value, *a, **k)

    def _run(self):
        if self.title.startswith("\U0001F91D"):
            state["n"] += 1
            return "active_models" if state["n"] == 1 else _BACK_VALUE
        if "active models" in self.title.lower():
            return picks
        return []

    monkeypatch.setattr(Menu, "add_choice", _spy)
    monkeypatch.setattr(Menu, "run", _run)
    CLI._configure_multi_agent_menu(_Cfg())
    return captured, load_config(p)


def test_cli_menu_has_active_models_entry(tmp_path, monkeypatch):
    captured, _ = _run_menu(tmp_path, monkeypatch, ["b"])
    labels = [t for t, v in captured if v == "active_models"]
    assert labels and "Active Models" in labels[0]
    assert "[2/3 enabled]" in labels[0]


def test_cli_active_models_checkbox_applies_selection(tmp_path, monkeypatch):
    _, reloaded = _run_menu(tmp_path, monkeypatch, ["b"])
    assert {m.alias: m.enabled for m in reloaded.models} == {
        "a": False, "b": True, "c": False,
    }
    assert [m.alias for m in reloaded.active_models()] == ["b"]
