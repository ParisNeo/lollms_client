
"""Regression tests for the 'see slides' capability (tool_view_slides).

Covers:
- The vision capability gate: tool_view_slides is vision-gated (the matching
  logic lives in _mixin_chat's office mount loop via `_active_llm_has_vision`,
  which we exercise through the helper's contract).
- The slides-spec parse reuse (capped vs uncapped).
- The native-path vision injection contract: a tool result carrying `images`
  is converted to vision content blocks by `inject_tool_images_for_vlm` only
  when the model has vision.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path

import pytest

from lollms_client.lollms_chat_core import inject_tool_images_for_vlm

_PPTX_TOOLS_PATH = (
    Path(__file__).resolve().parents[1]
    / "src" / "lollms_client" / "tools_bindings" / "lcp"
    / "default_tools" / "powerpoint_tools" / "TOOLS.py"
)


def _load_pptx_tools():
    spec = importlib.util.spec_from_file_location("pptx_tools_test", _PPTX_TOOLS_PATH)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


class _FakeClient:
    """Minimal client exposing the vision capability accessor."""

    def __init__(self, has_vision: bool):
        self._has_vision = has_vision
        self.llm = None

    def has_vision_capability(self) -> bool:
        return self._has_vision


def test_slides_spec_parse_caps_view_at_four():
    m = _load_pptx_tools()
    # tool_view_slides caps at _MAX_VIEW_SLIDES (4); the unlimited parse does not.
    assert m._parse_slides_spec("5-9", 10) == [5, 6, 7, 8]
    assert m._parse_slides_spec_unlimited("5-9", 10) == [5, 6, 7, 8, 9]


def test_inject_tool_images_requires_vision_and_surfaces_rendered_slides():
    # A tool result shaped exactly like tool_view_slides' success payload.
    # The base64 MUST begin with the real PNG magic prefix (`iVBORw0KGgo`) so
    # the collector's magic-header sniffer recognises the payload — genuine
    # pypdfium2 PNG renders always do.
    import base64
    png_b64 = base64.b64encode(
        b"\x89PNG\r\n\x1a\n" + b"\x00" * 32
    ).decode("utf-8")
    assert png_b64.startswith("iVBORw0KGgo")
    tool_res = {
        "success": True,
        "images": [png_b64],
        "image_media_types": ["image/png"],
    }

    # A non-vision model gets NO image blocks (the slide images are dropped).
    assert inject_tool_images_for_vlm(tool_res, _FakeClient(has_vision=False)) == []

    # A VLM receives the rendered slide as a data-URL vision block.
    blocks = inject_tool_images_for_vlm(tool_res, _FakeClient(has_vision=True))
    assert len(blocks) == 1
    assert blocks[0]["type"] == "image_url"
    assert blocks[0]["image_url"]["url"].startswith("data:image/png;base64,")


def test_tool_view_slides_is_registered_with_vision_focused_description():
    m = _load_pptx_tools()
    specs = {spec["name"]: spec for spec in m.get_tools()}
    assert "tool_view_slides" in specs
    desc = specs["tool_view_slides"]["description"].lower()
    # The description must steer a model toward SEEING image-heavy slides,
    # not just verifying layout.
    assert "image" in desc
    assert "vision" in desc


def test_active_llm_has_vision_drives_the_slide_tool_gate():
    # The office mount loop withholds `tool_view_slides` when
    # `_active_llm_has_vision()` is False. Exercise that predicate directly.
    from lollms_client.lollms_discussion._mixin_chat import ChatMixin

    class _Shim:
        _active_llm_has_vision = ChatMixin._active_llm_has_vision

        def __init__(self, client):
            self.lollmsClient = client

    assert _Shim(_FakeClient(has_vision=True))._active_llm_has_vision() is True
    assert _Shim(_FakeClient(has_vision=False))._active_llm_has_vision() is False
