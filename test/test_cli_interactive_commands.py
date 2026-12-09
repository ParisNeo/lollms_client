
"""Tests for the CLI wizard's interactive-command support.

An interactive binding command calls ``request_input(spec)`` mid-run; the CLI
wizard must render ``spec['fields']`` on the terminal and return the user's
answers. These tests exercise the rendering helper and the parameter-collection
skip rule without importing the heavy wizard module.
"""

import builtins
import re
import sys
from pathlib import Path

import pytest

_SRC = Path(__file__).resolve().parent.parent / "src" / "lollms_client" / "lollms_config_cli_env.py"


def _extract(names):
    """Pull the source of the named top-level functions out of the module file."""
    text = _SRC.read_text(encoding="utf-8")
    out = {}
    for name in names:
        m = re.search(rf"\ndef {name}\(.*?\n(?=\ndef |\nclass |\Z)", text, re.S)
        assert m, f"function {name} not found in module"
        out[name] = m.group(0)
    return out


class _FakeColors:
    @staticmethod
    def rich_print(*a, **k):
        pass
    info = yellow = cyan = red = staticmethod(lambda *a, **k: None)


@pytest.fixture
def cli_ns(monkeypatch):
    """A namespace with the interactive helpers and a scripted input()."""
    ns = {
        "List": list, "Any": object, "Dict": dict, "Optional": object,
        "ASCIIColors": _FakeColors, "_BACK_SENTINEL": "__WIZARD_BACK__",
    }
    scripted = {"values": []}
    ns["__builtins__"] = dict(vars(builtins))
    ns["__builtins__"]["input"] = lambda prompt="": scripted["values"].pop(0)

    exec("def _safe_input(prompt, default=''):\n"
         "    v = input(prompt).strip()\n"
         "    return v if v else default\n", ns)
    exec("def _safe_input_or_back(prompt, default=''):\n"
         "    v = input(prompt).strip()\n"
         "    if v.lower() in ('b', 'back'):\n        return None\n"
         "    return v if v else default\n", ns)
    exec("def _safe_confirm(prompt, default=False):\n"
         "    return input(prompt).strip().lower().startswith('y')\n", ns)
    exec("def _prompt_param(name, desc, ptype, mandatory, default):\n"
         "    v = input('x').strip()\n"
         "    if ptype == 'int':\n        return int(v)\n"
         "    if ptype == 'float':\n        return float(v)\n"
         "    return v\n", ns)

    for name, code in _extract(["_cli_ask_numbered", "_prompt_input_request"]).items():
        exec(code, ns)

    ns["_scripted"] = scripted
    return ns


def test_prompt_renders_select_bool_and_text(cli_ns):
    cli_ns["_scripted"]["values"] = ["2", "y", "some note"]
    spec = {
        "title": "Bind a vision projector",
        "fields": [
            {"name": "model_name", "type": "select", "options": ["a.gguf", "b.gguf"], "required": True},
            {"name": "use_flash", "type": "bool", "default": True},
            {"name": "note", "type": "text"},
        ],
    }
    result = cli_ns["_prompt_input_request"](spec)
    assert result["model_name"] == "b.gguf"   # picked option 2
    assert result["use_flash"] is True        # answered "y"
    assert result["note"] == "some note"


def test_prompt_number_coercion(cli_ns):
    cli_ns["_scripted"]["values"] = ["7"]
    result = cli_ns["_prompt_input_request"]({"fields": [{"name": "n", "type": "number"}]})
    assert result["n"] == 7


def test_prompt_select_back_cancels(cli_ns):
    # Typing "b" at the numbered prompt means "back" -> whole form cancelled.
    cli_ns["_scripted"]["values"] = ["b"]
    result = cli_ns["_prompt_input_request"](
        {"fields": [{"name": "m", "type": "select", "options": ["x", "y"]}]}
    )
    assert result is None


def test_empty_select_falls_back_to_text(cli_ns):
    cli_ns["_scripted"]["values"] = ["manual.gguf"]
    result = cli_ns["_prompt_input_request"](
        {"fields": [{"name": "m", "type": "select", "options": []}]}
    )
    assert result["m"] == "manual.gguf"


def test_collect_skips_interactive_optional_params():
    """_collect_command_params must NOT prompt optional params of an interactive command."""
    text = _SRC.read_text(encoding="utf-8")
    # The skip rule lives inside _collect_command_params; assert it is present.
    assert 'command.get("interactive") and not mandatory' in text
    assert "deferred to the command itself" in text
