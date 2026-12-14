
"""Unit tests for the native empty-arguments self-heal guard.

The native tool-calling wire can deliver an EMPTY or unusable ``arguments``
payload (small/quantized models routinely emit ``arguments: ""`` or malformed
JSON). Before the guard existed, such a call was dispatched anyway, handing the
tool an empty mapping and dead-ending on its own "the 'x' parameter is empty"
error — the Python executors being the most visible victims.

``_missing_required_tool_params`` powers the harness-level fix: when a tool's
schema declares REQUIRED parameters that are missing or blank, the harness
short-circuits with a schema-derived correction instead of dispatching.

These tests pin that contract for every supported schema shape so the guard
cannot silently regress into blocking legitimate calls.
"""
import unittest

from lollms_client.lollms_discussion._mixin_chat import _missing_required_tool_params


class TestMissingRequiredToolParamsFlatList(unittest.TestCase):
    """The flat ``[{"name","type","optional","default"}]`` schema form."""

    def _spec(self, params):
        return {"name": "tool_execute_python_file", "parameters": params}

    def test_all_required_present_and_non_blank(self):
        spec = self._spec([{"name": "file_name", "type": "str"}])
        self.assertEqual(
            _missing_required_tool_params(spec, {"file_name": "build.py"}), []
        )

    def test_missing_required_key_is_reported(self):
        spec = self._spec([{"name": "file_name", "type": "str"}])
        self.assertEqual(
            _missing_required_tool_params(spec, {}), ["file_name"]
        )

    def test_blank_string_required_value_is_reported(self):
        spec = self._spec([{"name": "code", "type": "str"}])
        self.assertEqual(
            _missing_required_tool_params(spec, {"code": "   "}), ["code"]
        )

    def test_optional_param_is_never_required(self):
        spec = self._spec([
            {"name": "code", "type": "str"},
            {"name": "args", "type": "list", "optional": True},
        ])
        self.assertEqual(
            _missing_required_tool_params(spec, {"code": "print(1)"}), []
        )

    def test_defaulted_param_is_never_required(self):
        spec = self._spec([{"name": "code", "type": "str", "default": ""}])
        self.assertEqual(_missing_required_tool_params(spec, {}), [])

    def test_multiple_missing_preserves_schema_order(self):
        spec = self._spec([
            {"name": "a", "type": "str"},
            {"name": "b", "type": "str"},
            {"name": "c", "type": "str"},
        ])
        self.assertEqual(
            _missing_required_tool_params(spec, {"b": "x"}), ["a", "c"]
        )

    def test_empty_list_value_counts_as_supplied(self):
        spec = self._spec([{"name": "items", "type": "list"}])
        # An explicit empty list is the caller's deliberate choice, not absence.
        self.assertEqual(
            _missing_required_tool_params(spec, {"items": []}), []
        )


class TestMissingRequiredToolParamsJSONSchema(unittest.TestCase):
    """The JSON-Schema-dict schema form (``{"type","properties","required"}``)."""

    def _spec(self, required):
        return {
            "name": "tool_x",
            "parameters": {
                "type": "object",
                "properties": {name: {"type": "string"} for name in required},
                "required": required,
            },
        }

    def test_missing_required_in_json_schema(self):
        spec = self._spec(["file_name"])
        self.assertEqual(
            _missing_required_tool_params(spec, {}), ["file_name"]
        )

    def test_blank_value_in_json_schema(self):
        spec = self._spec(["code"])
        self.assertEqual(
            _missing_required_tool_params(spec, {"code": "\n\t "}), ["code"]
        )

    def test_satisfied_json_schema_is_clean(self):
        spec = self._spec(["code"])
        self.assertEqual(
            _missing_required_tool_params(spec, {"code": "print(2+2)"}), []
        )


class TestMissingRequiredToolParamsEdgeCases(unittest.TestCase):
    """Defensive behavior: unusable specs must never block a real call."""

    def test_none_spec_returns_empty(self):
        self.assertEqual(_missing_required_tool_params(None, {}), [])

    def test_non_mapping_spec_returns_empty(self):
        self.assertEqual(_missing_required_tool_params("nonsense", {}), [])

    def test_spec_without_parameters_key_returns_empty(self):
        self.assertEqual(_missing_required_tool_params({"name": "x"}, {}), [])

    def test_parameter_entry_without_name_is_skipped(self):
        spec = {"parameters": [{"type": "str"}]}
        self.assertEqual(_missing_required_tool_params(spec, {}), [])

    def test_empty_parameter_list_returns_empty(self):
        self.assertEqual(_missing_required_tool_params({"parameters": []}, {}), [])


if __name__ == "__main__":
    unittest.main()
