
"""Tests for artefact-form tool-call coercion.

Artefacts are XML tags, not tools. When a model routes `<artifact ...>`
through its native tool-calling channel, the resulting tool name is either
the bare alias (`artifact`/`artefact`) or a malformed whole-tag head. The
`_coerce_artifact_tool_call` helper must rebuild a canonical tag so the normal
StreamState dispatch can persist it instead of hitting the phantom-tool guard.
"""
from lollms_client.lollms_discussion._mixin_chat import _coerce_artifact_tool_call


def test_bare_artifact_alias_builds_canonical_tag():
    result = _coerce_artifact_tool_call(
        "artifact",
        {"name": "page.html", "type": "code", "language": "html", "content": "<h1>x</h1>"},
    )
    assert result is not None
    assert result["opening_tag"] == '<artifact name="page.html" type="code" language="html">'
    assert result["body"] == "<h1>x</h1>"
    assert result["full_text"].endswith("</artifact>")


def test_artefact_spelling_is_accepted():
    result = _coerce_artifact_tool_call("artefact", {"name": "a.py", "content": "print(1)"})
    assert result is not None
    assert result["body"] == "print(1)"


def test_malformed_whole_tag_head_extracts_inline_attributes():
    result = _coerce_artifact_tool_call(
        'artifact name="structure.html" type="code" visibility="full',
        {},
    )
    assert result is not None
    assert 'name="structure.html"' in result["opening_tag"]
    assert 'type="code"' in result["opening_tag"]


def test_visibility_and_ephemeral_attributes_pass_through():
    result = _coerce_artifact_tool_call(
        "artifact",
        {"name": "x.txt", "type": "document", "visibility": "full", "ephemeral": "true", "content": "hi"},
    )
    assert result is not None
    assert 'visibility="full"' in result["opening_tag"]
    assert 'ephemeral="true"' in result["opening_tag"]


def test_nested_parameters_dict_is_flattened():
    result = _coerce_artifact_tool_call(
        "artifact",
        {"parameters": {"name": "nested.txt", "content": "body text"}},
    )
    assert result is not None
    assert 'name="nested.txt"' in result["opening_tag"]
    assert result["body"] == "body text"


def test_body_recovered_from_alternate_keys():
    result = _coerce_artifact_tool_call("artifact", {"name": "a.md", "markdown": "# Title"})
    assert result is not None
    assert result["body"] == "# Title"


def test_non_artifact_tool_returns_none():
    assert _coerce_artifact_tool_call("tool_execute_python", {"code": "x"}) is None


def test_empty_or_none_name_returns_none():
    assert _coerce_artifact_tool_call("", {}) is None
    assert _coerce_artifact_tool_call(None, None) is None
