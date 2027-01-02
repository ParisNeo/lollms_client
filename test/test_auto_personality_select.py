
"""Auto personality select: when enabled, the agent gets a new toolset
(`personality_tools`) that lists installed personalities and switches the
running session to a more suitable one."""
from __future__ import annotations

import importlib
import io

TOOLS_SRC = "src/lollms_client/tools_bindings/lcp/default_tools/personality_tools/TOOLS.py"
CLI_SRC = "src/lollms_client/apps/lollms_code/cli.py"
PREFS_SRC = "src/lollms_client/apps/lollms_code/gui/gui_prefs.py"
BRIDGE_SRC = "src/lollms_client/apps/lollms_code/gui/agent_bridge.py"


def _tools_module():
    return importlib.import_module(
        "lollms_client.tools_bindings.lcp.default_tools.personality_tools.TOOLS"
    )


def test_tool_library_contract():
    m = _tools_module()
    assert m.TOOL_LIBRARY_NAME == "Personality Selector"
    assert m.TOOL_LIBRARY_LOAD_FLAG == "enable_auto_personality_select"
    assert hasattr(m, "tool_list_personalities")
    assert hasattr(m, "tool_select_personality")


def test_tools_report_missing_client_and_runtime():
    m = _tools_module()
    out = m.tool_list_personalities(lollms_client_instance=None)
    assert out["success"] is False and "client" in out["error"].lower()

    class _C:
        pass

    out2 = m.tool_list_personalities(lollms_client_instance=_C())
    assert out2["success"] is False and "runtime" in out2["error"].lower()


def test_select_requires_a_name():
    m = _tools_module()

    class _C:
        _lollms_code_runtime = {"config": object(), "personality": None}

    out = m.tool_select_personality("", lollms_client_instance=_C())
    assert out["success"] is False
    assert "personality_name" in out["error"]


def test_cli_flag_and_menu_and_mount():
    src = io.open(CLI_SRC, encoding="utf-8").read()
    assert "enable_auto_personality_select: bool = False" in src
    # menu toggle + mount of the new library
    assert "Auto Personality Select" in src
    assert "personality_tools" in src
    assert "_bind_code_runtime" in src


def test_gui_parity():
    prefs = io.open(PREFS_SRC, encoding="utf-8").read()
    bridge = io.open(BRIDGE_SRC, encoding="utf-8").read()
    assert "enable_auto_personality_select: bool = False" in prefs
    assert "enable_auto_personality_select" in bridge
    assert 'mount_tool_library("personality_tools")' in bridge
    assert "_lollms_code_runtime" in bridge
