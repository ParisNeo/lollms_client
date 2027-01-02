
"""system_shell must decode child-process output with the REAL console code
page so Windows legacy tools (cmd.exe / dir / copy in cp850) and UTF-8 tools
both render correctly — never mojibake like "copiï¿½(s)"."""
from __future__ import annotations

import importlib.util
import platform
from pathlib import Path

import pytest

_SHELL = (
    Path(__file__).resolve().parents[1]
    / "src/lollms_client/tools_bindings/lcp/default_tools/system_shell/TOOLS.py"
)


def _load():
    spec = importlib.util.spec_from_file_location("system_shell_tools", _SHELL)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_cp850_console_bytes_decode_with_accents():
    m = _load()
    raw = "1 fichier(s) copié(s).".encode("cp850")
    assert m._decode_console(raw) == "1 fichier(s) copié(s)."


def test_utf8_bytes_decode_unchanged():
    m = _load()
    raw = "Répertoire de C:\\Windows — 7 876 608 octets".encode("utf-8")
    assert m._decode_console(raw) == "Répertoire de C:\\Windows — 7 876 608 octets"


def test_console_encoding_is_a_real_codec():
    m = _load()
    codecs_codec = __import__("codecs")
    assert codecs_codec.lookup(m._CONSOLE_ENCODING) is not None


def test_no_forced_utf8_on_the_launch():
    """The Popen must NOT force encoding='utf-8' (that was the mojibake bug)."""
    src = _SHELL.read_text(encoding="utf-8")
    launch = src.split("subprocess.Popen(")[1][:600]
    assert 'encoding="utf-8"' not in launch
    assert "text=True" not in launch


@pytest.mark.skipif(platform.system() != "Windows", reason="Windows console only")
def test_real_dir_output_has_no_mojibake():
    m = _load()
    m.AUTONOMY_LEVEL = "full_access"
    res = m.tool_execute_shell_command(command="dir C:\\Windows", wait_timeout_seconds=20)
    out = res.get("output", "") if isinstance(res, dict) else str(res)
    assert "\ufffd" not in out, "replacement char leaked into shell output"
    assert "fichier" in out.lower() or "file" in out.lower() or out.strip()
