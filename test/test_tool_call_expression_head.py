
"""Regression tests: a model that inlines a Python call expression into the
``<tool name="…">`` attribute must not produce a phantom tool name.

Observed in the wild (lollms-code, gemma-4)::

    <tool name="tool_show_workspace_tree(folder='')"></tool>

The name was passed verbatim to the dispatcher, matched no tool, and the model
looped forever. ``parse_tool_call`` now normalises the head into
``(tool_show_workspace_tree, {"folder": ""})``.
"""

from __future__ import annotations

from lollms_client.lollms_tool_call_format import (
    parse_tool_call,
    parse_tool_call_text,
)
from lollms_client.lollms_tool_system import parse_tool_call_block


def test_call_expression_head_is_recovered():
    call = parse_tool_call('<tool name="tool_show_workspace_tree(folder=\'\')">', "")
    assert call == {"name": "tool_show_workspace_tree", "parameters": {"folder": ""}}


def test_call_expression_with_multiple_kwargs():
    call = parse_tool_call(
        '<tool name="tool_read_file(file=\'a.py\', start_line=1)">', ""
    )
    assert call["name"] == "tool_read_file"
    assert call["parameters"] == {"file": "a.py", "start_line": "1"}


def test_child_body_wins_over_head_params():
    call = parse_tool_call(
        '<tool name="tool_read_file(file=\'a.py\')">',
        "<end_line>10</end_line>",
    )
    assert call["name"] == "tool_read_file"
    # head supplies `file`; XML child supplies `end_line`
    assert call["parameters"]["file"] == "a.py"
    assert call["parameters"]["end_line"] == "10"


def test_canonical_form_is_unchanged():
    call = parse_tool_call('<tool name="tool_list_files">', "<directory>.</directory>")
    assert call == {"name": "tool_list_files", "parameters": {"directory": "."}}


def test_full_text_round_trip():
    call = parse_tool_call_text('<tool name="tool_show_workspace_tree(folder=\'\')"></tool>')
    assert call["name"] == "tool_show_workspace_tree"


def test_central_parser_matches():
    call = parse_tool_call_block(
        '<tool name="tool_show_workspace_tree(folder=\'\')"></tool>'
    )
    assert call == {"name": "tool_show_workspace_tree", "parameters": {"folder": ""}}
