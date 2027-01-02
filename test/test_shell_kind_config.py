
"""The shell tool must honour the operator's configured shell (cmd /
powershell / pwsh / bash / sh) and tell the model which shell is active."""
from __future__ import annotations

import importlib
import platform


def _shell_mod():
    return importlib.import_module(
        "lollms_client.tools_bindings.lcp.default_tools.system_shell.TOOLS")


def test_default_is_auto_resolved_to_platform_shell():
    m = _shell_mod()
    m.SHELL_KIND = "auto"
    expected = "cmd" if platform.system() == "Windows" else "sh"
    assert m._active_shell_name() == expected


def test_launch_spec_per_shell():
    m = _shell_mod()
    m.SHELL_KIND = "cmd"
    target, shell = m._launch_spec("dir")
    assert shell is True and target == "dir"

    m.SHELL_KIND = "powershell"
    target, shell = m._launch_spec("Get-ChildItem")
    assert shell is False
    assert target[:1] == ["powershell"] and target[-1] == "Get-ChildItem"

    m.SHELL_KIND = "pwsh"
    target, shell = m._launch_spec("Get-ChildItem")
    assert shell is False and target[0] == "pwsh"

    m.SHELL_KIND = "bash"
    target, shell = m._launch_spec("ls")
    assert shell is False and target == ["bash", "-c", "ls"]


def test_init_tools_library_reads_shell_and_prompt_names_it():
    m = _shell_mod()
    m.init_tools_library({"shell": "powershell", "autonomy_level": "safe"})
    assert m.SHELL_KIND == "powershell"
    prompt = m.tool_execute_shell_command_prompt()
    assert "PowerShell" in prompt
    m.init_tools_library({"shell": "bash", "autonomy_level": "safe"})
    assert "bash" in m.tool_execute_shell_command_prompt().lower()
    # invalid value falls back to auto
    m.init_tools_library({"shell": "nonsense"})
    assert m.SHELL_KIND == "auto"
