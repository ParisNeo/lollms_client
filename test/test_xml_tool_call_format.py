
"""Tests for the fully-XML tool-call wire grammar (``lollms_tool_call_format``).

The custom (non-native) tool tier used to teach a JSON object wedged inside an
XML wrapper. That body forced escaping of every newline, quote and backslash,
which small/quantized models routinely got wrong. The grammar is now pure XML:
each parameter is its own child tag whose body is verbatim text.

These tests pin emission, parsing, type restoration, backward compatibility with
the legacy JSON body, and the odd-but-legal parameter names that must round-trip.
"""
from __future__ import annotations

import json

import pytest

from lollms_client.lollms_tool_call_format import (
    build_param_types_map,
    build_tool_call_xml,
    coerce_param_value,
    coerce_tool_parameters,
    derive_param_types,
    iter_tool_calls,
    parse_tool_call,
    parse_tool_call_text,
    render_tool_call_syntax_example,
    split_tool_tag,
)

HOSTILE_CODE = (
    "import json\n"
    'print("hello world")\n'
    'payload = {"a": 1, "<b>": "&c"}\n'
    'path = r"C:\\tmp\\f.py"\n'
    "if 1 < 2 and 3 > 2:\n"
    '    print(payload["<b>"])\n'
)

LIST_SPEC = {
    "parameters": [
        {"name": "count", "type": "int"},
        {"name": "ratio", "type": "float"},
        {"name": "flag", "type": "bool"},
        {"name": "items", "type": "list"},
        {"name": "opts", "type": "dict"},
        {"name": "text", "type": "str"},
    ]
}
SCHEMA_SPEC = {
    "parameters": {
        "type": "object",
        "properties": {"count": {"type": "integer"}, "flag": {"type": "boolean"}},
    }
}


class TestEmission:
    def test_opener_carries_the_tool_name(self):
        xml = build_tool_call_xml("tool_run", {"code": "print(1)"})
        assert xml.startswith('<tool name="tool_run">')
        assert xml.endswith("</tool>")

    def test_payload_is_emitted_verbatim(self):
        xml = build_tool_call_xml("tool_run", {"code": HOSTILE_CODE})
        assert HOSTILE_CODE in xml
        assert "\\n" not in xml
        assert '\\"' not in xml

    def test_each_parameter_becomes_a_child_tag(self):
        xml = build_tool_call_xml("t", {"a": 7, "b": 5})
        assert "<a>7</a>" in xml and "<b>5</b>" in xml

    def test_parameterless_call(self):
        assert build_tool_call_xml("tool_ping") == '<tool name="tool_ping">\n</tool>'

    def test_bool_and_collection_values(self):
        xml = build_tool_call_xml("t", {"flag": True, "off": False, "items": [1, 2]})
        assert "<flag>true</flag>" in xml
        assert "<off>false</off>" in xml
        body = xml.split("<items>")[1].split("</items>")[0]
        assert json.loads(body) == [1, 2]

    def test_illegal_xml_name_uses_param_attribute_form(self):
        xml = build_tool_call_xml("t", {"my param": "v"})
        assert '<param name="my param">v</param>' in xml

    def test_reserved_param_name_uses_attribute_form(self):
        xml = build_tool_call_xml("t", {"param": "v"})
        assert '<param name="param">v</param>' in xml

    def test_prompt_example_is_xml_not_json(self):
        example = render_tool_call_syntax_example("tool_add", [("a", "7")])
        assert '<tool name="tool_add">' in example
        assert "<a>7</a>" in example
        assert "{" not in example


class TestParsing:
    def test_round_trip_preserves_hostile_payload(self):
        xml = build_tool_call_xml("tool_run", {"code": HOSTILE_CODE})
        parsed = parse_tool_call_text(xml)
        assert parsed["name"] == "tool_run"
        assert parsed["parameters"]["code"] == HOSTILE_CODE

    def test_multi_line_body_keeps_newlines(self):
        xml = build_tool_call_xml("t", {"code": "line1\nline2\nline3"})
        assert parse_tool_call_text(xml)["parameters"]["code"] == "line1\nline2\nline3"

    def test_nested_markup_kept_verbatim(self):
        html = '<div class="x">\n  <b>hi</b>\n</div>'
        xml = build_tool_call_xml("t", {"code": html})
        assert parse_tool_call_text(xml)["parameters"]["code"] == html

    def test_self_closing_call(self):
        assert parse_tool_call_text('<tool name="tool_ping"/>') == {
            "name": "tool_ping",
            "parameters": {},
        }

    def test_split_tool_tag(self):
        opener, body = split_tool_tag('<tool name="t">\n<a>1</a>\n</tool>')
        assert opener == '<tool name="t">'
        assert body.strip() == "<a>1</a>"

    def test_bare_tool_tag_reports_empty_name(self):
        assert parse_tool_call_text("<tool></tool>") == {"name": "", "parameters": {}}

    def test_multiple_calls_in_order(self):
        text = (
            build_tool_call_xml("a", {"x": "1"})
            + "\nprose\n"
            + build_tool_call_xml("b", {"y": "2"})
        )
        calls = list(iter_tool_calls(text))
        assert [c["name"] for c in calls] == ["a", "b"]
        assert calls[0]["parameters"] == {"x": "1"}
        assert calls[1]["parameters"] == {"y": "2"}

    def test_no_tags_yields_nothing(self):
        assert list(iter_tool_calls("just prose")) == []


class TestLegacyCompatibility:
    def test_legacy_nested_json_body(self):
        legacy = '<tool>{"name": "tool_x", "parameters": {"a": 1}}</tool>'
        assert parse_tool_call_text(legacy) == {
            "name": "tool_x",
            "parameters": {"a": 1},
        }

    def test_legacy_flat_json_body_normalized(self):
        legacy = '<tool>{"name": "tool_y", "q": "hi"}</tool>'
        assert parse_tool_call_text(legacy) == {
            "name": "tool_y",
            "parameters": {"q": "hi"},
        }

    def test_unparseable_json_body_returns_none(self):
        assert parse_tool_call_text("<tool>{not json</tool>") is None


class TestTypeRestoration:
    def test_derive_types_from_list_shape(self):
        assert derive_param_types(LIST_SPEC) == {
            "count": "int",
            "ratio": "float",
            "flag": "bool",
            "items": "list",
            "opts": "dict",
            "text": "str",
        }

    def test_derive_types_from_json_schema_shape(self):
        assert derive_param_types(SCHEMA_SPEC) == {
            "count": "integer",
            "flag": "boolean",
        }

    def test_derive_types_tolerates_garbage(self):
        assert derive_param_types(None) == {}
        assert derive_param_types({"parameters": 5}) == {}

    def test_build_param_types_map(self):
        assert build_param_types_map({"tool_a": LIST_SPEC})["tool_a"]["count"] == "int"

    @pytest.mark.parametrize(
        "raw,declared,expected",
        [
            ("42", "int", 42),
            (" 42 ", "integer", 42),
            ("3.5", "float", 3.5),
            ("true", "bool", True),
            ("NO", "bool", False),
            ('["a","b"]', "list", ["a", "b"]),
            ('{"k": 1}', "dict", {"k": 1}),
            ("5", "str", "5"),
            ("5", "", "5"),
            ("not-an-int", "int", "not-an-int"),
            ("maybe", "bool", "maybe"),
        ],
    )
    def test_coerce_param_value(self, raw, declared, expected):
        assert coerce_param_value(raw, declared) == expected

    def test_parse_applies_declared_types(self):
        xml = build_tool_call_xml(
            "t", {"count": "7", "flag": "yes", "text": "7", "items": '["x"]'}
        )
        parsed = parse_tool_call_text(
            xml, {"count": "int", "flag": "bool", "text": "str", "items": "list"}
        )
        assert parsed["parameters"] == {
            "count": 7,
            "flag": True,
            "text": "7",
            "items": ["x"],
        }

    def test_coerce_tool_parameters_leaves_non_strings_alone(self):
        assert coerce_tool_parameters({"count": 7, "flag": True}, LIST_SPEC) == {
            "count": 7,
            "flag": True,
        }

    def test_coerce_tool_parameters_without_schema_is_identity(self):
        assert coerce_tool_parameters({"a": "1"}, {}) == {"a": "1"}


class TestWeirdButLegalNames:
    def test_spaced_parameter_round_trips(self):
        xml = build_tool_call_xml("t", {"my param": "v"})
        assert parse_tool_call_text(xml)["parameters"] == {"my param": "v"}

    def test_dotted_and_dashed_names_round_trip(self):
        xml = build_tool_call_xml("t", {"a.b": "1", "c-d": "2"})
        assert parse_tool_call_text(xml)["parameters"] == {"a.b": "1", "c-d": "2"}

    def test_reserved_param_name_round_trips(self):
        xml = build_tool_call_xml("t", {"param": "v"})
        assert parse_tool_call_text(xml)["parameters"] == {"param": "v"}

    def test_empty_value_round_trips(self):
        xml = build_tool_call_xml("t", {"a": ""})
        assert parse_tool_call_text(xml)["parameters"] == {"a": ""}


class TestStreamIntegration:
    @staticmethod
    def _make_state():
        from types import SimpleNamespace

        from lollms_client.lollms_discussion._mixin_chat import _StreamState

        return _StreamState(
            discussion=SimpleNamespace(artefacts=None, lollmsClient=None),
            callback=None,
            forward_artefact_chunks=False,
            ai_message=SimpleNamespace(content="", thoughts=None),
            param_types_by_tool={"tool_run": {"count": "int"}},
        )

    def test_streamed_xml_call_is_dispatched(self):
        state = self._make_state()
        state.feed(
            '<tool name="tool_run">\n<code>print(2+2)</code>\n<count>3</count>\n</tool>'
        )
        assert state.was_action_dispatched()
        payload = json.loads(state.get_tool_call_json())
        assert payload["name"] == "tool_run"
        assert payload["parameters"]["code"] == "print(2+2)"
        assert payload["parameters"]["count"] == 3

    def test_streamed_call_split_across_chunks(self):
        state = self._make_state()
        for chunk in [
            '<tool name="tool_run">',
            "\n<code>line1\n",
            "line2</code>",
            "\n</tool>",
        ]:
            state.feed(chunk)
        payload = json.loads(state.get_tool_call_json())
        assert payload["parameters"]["code"] == "line1\nline2"

    def test_self_closing_streamed_call_dispatches(self):
        state = self._make_state()
        state.feed('<tool name="tool_ping"/>')
        assert state.was_action_dispatched()
        assert json.loads(state.get_tool_call_json())["name"] == "tool_ping"

    def test_truncated_call_is_flush_dispatched(self):
        state = self._make_state()
        state.feed('<tool name="tool_run">\n<code>x = 1')
        state.flush_remaining_buffer()
        payload = json.loads(state.get_tool_call_json())
        assert payload["name"] == "tool_run"
        assert payload["parameters"]["code"] == "x = 1"

    def test_legacy_json_call_still_streams(self):
        state = self._make_state()
        state.feed('<tool>{"name": "tool_legacy", "parameters": {"a": 1}}</tool>')
        assert json.loads(state.get_tool_call_json()) == {
            "name": "tool_legacy",
            "parameters": {"a": 1},
        }
