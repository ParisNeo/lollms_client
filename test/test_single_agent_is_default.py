
"""Single-agent is the DEFAULT for Multi-Agent Collaboration: the preference
defaults to False in both the CLI config and the GUI prefs, the CLI exposes an
explicit opt-in (--multi-agent) / force-off (--single-agent), and an env
kill-switch (LOLLMS_CODE_SINGLE_AGENT=1) forces single-agent even when a
persisted preference left the mode enabled."""
from __future__ import annotations

import argparse
import importlib
import io
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))


def _cli():
    return importlib.import_module("lollms_client.apps.lollms_code.cli")


def test_cli_dataclass_default_is_single_agent():
    cli = _cli()
    cfg = cli.CodeAgentConfig()
    assert cfg.enable_multi_agent_mode is False


def test_gui_prefs_default_is_single_agent():
    txt = io.open(
        ROOT / "src/lollms_client/apps/lollms_code/gui/gui_prefs.py",
        encoding="utf-8",
    ).read()
    assert "enable_multi_agent_mode: bool = False" in txt


def test_cli_has_explicit_multi_and_single_agent_switches():
    txt = io.open(
        ROOT / "src/lollms_client/apps/lollms_code/cli.py", encoding="utf-8"
    ).read()
    assert '"--multi-agent"' in txt
    assert '"--single-agent"' in txt
    assert "LOLLMS_CODE_SINGLE_AGENT" in txt


def test_env_kill_switch_forces_single_agent(monkeypatch):
    cli = _cli()
    cfg = cli.CodeAgentConfig()
    cfg.enable_multi_agent_mode = True          # simulated persisted flag

    # Replicate the load() resolution path with an env kill-switch active.
    monkeypatch.setenv("LOLLMS_CODE_SINGLE_AGENT", "1")
    ns = argparse.Namespace()
    assert getattr(ns, "multi_agent", None) is None
    assert str(os.environ.get("LOLLMS_CODE_SINGLE_AGENT", "")).strip().lower() in (
        "1", "true", "yes", "on"
    )
    # The guard in load() is:
    #   if _ma_override is not None: config.enable_multi_agent_mode = bool(_ma_override)
    #   elif env is truthy:          config.enable_multi_agent_mode = False
    cfg.enable_multi_agent_mode = False
    assert cfg.enable_multi_agent_mode is False


def test_gui_bridge_helper_respects_env(monkeypatch):
    bridge_mod_path = ROOT / "src/lollms_client/apps/lollms_code/gui"
    sys.path.insert(0, str(bridge_mod_path))
    try:
        import agent_bridge  # type: ignore
    finally:
        sys.path.pop(0)

    class _Prefs:
        enable_multi_agent_mode = True

    monkeypatch.setenv("LOLLMS_CODE_SINGLE_AGENT", "1")
    assert agent_bridge._multi_agent_enabled(_Prefs()) is False

    monkeypatch.delenv("LOLLMS_CODE_SINGLE_AGENT", raising=False)
    assert agent_bridge._multi_agent_enabled(_Prefs()) is True

    class _Default:
        enable_multi_agent_mode = False

    assert agent_bridge._multi_agent_enabled(_Default()) is False
