
"""Smoke tests for the ``lollms-forge`` connector-builder drone app."""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from lollms_client.apps.lollms_forge.analyzer import analyze_cli, analyze_openapi, make_spec
from lollms_client.apps.lollms_forge.generator import generate_toolset


def test_analyze_cli_produces_basic_spec():
    spec = analyze_cli("python")
    assert spec["schema"] == "lollms_forge_spec/v1"
    assert spec["kind"] == "cli"
    assert spec["target"] == "python"
    assert spec["commands"], "a CLI must declare at least one command"


def test_analyze_openapi_from_local_json(tmp_path):
    schema = {
        "openapi": "3.0.0",
        "servers": [{"url": "http://localhost:9000"}],
        "paths": {
            "/items": {"get": {"operationId": "listItems", "summary": "List items"}},
            "/items/{id}": {"post": {"operationId": "createItem", "summary": "Create item"}},
        },
    }
    p = tmp_path / "openapi.json"
    p.write_text(json.dumps(schema), encoding="utf-8")

    spec = analyze_openapi(str(p))
    assert spec["kind"] == "openapi"
    names = {c["name"] for c in spec["commands"]}
    assert names == {"tool_listitems", "tool_createitem"}


def test_generate_toolset_emits_canonical_description_and_tools(tmp_path):
    spec = {
        "schema": "lollms_forge_spec/v1",
        "kind": "cli",
        "target": "mytool",
        "description": "Demo connector",
        "commands": [
            {"name": "tool_do", "action": "do", "description": "Runs mytool do"},
            {"name": "tool_run", "action": "", "description": "Runs mytool"},
        ],
    }
    out = tmp_path / "connector"
    res = generate_toolset(spec, out)
    assert res["ok"] is True
    assert (out / "TOOLS.py").exists()
    assert (out / "description.yaml").exists()
    assert set(res["commands"]) == {"tool_do", "tool_run"}

    # Generated toolset must be importable and expose tool_* callables
    import importlib.util

    spec_mod = importlib.util.spec_from_file_location("gen_tools", str(out / "TOOLS.py"))
    mod = importlib.util.module_from_spec(spec_mod)
    spec_mod.loader.exec_module(mod)
    assert callable(getattr(mod, "tool_do"))
    assert callable(getattr(mod, "tool_run"))


def test_generate_refuses_overwrite_without_yes(tmp_path):
    spec = {"schema": "lollms_forge_spec/v1", "kind": "cli", "target": "mytool",
            "commands": [{"name": "tool_run", "action": "", "description": "x"}]}
    out = tmp_path / "connector"
    first = generate_toolset(spec, out)
    assert first["ok"] is True
    second = generate_toolset(spec, out)
    assert second["ok"] is False and "--yes" in second["error"]
    third = generate_toolset(spec, out, yes=True)
    assert third["ok"] is True
