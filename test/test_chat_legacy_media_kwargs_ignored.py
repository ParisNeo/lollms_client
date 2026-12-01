
"""Regression test: legacy modality kwargs on ``chat()`` are absorbed by ``**kwargs``.

The architecture moved away from explicit ``enable_*`` modality parameters:
the tool surface for multimodal capabilities is derived from actually-attached
bindings + LCP toolset libraries, never from chat-level flags.

Backward compatibility is preserved purely through ``**kwargs`` on ``chat()``:
callers passing the old flags do NOT raise ``TypeError`` — their values are
silently absorbed and ignored. No sanitizer sink exists — the parameters are
simply gone from the signature.

These tests exercise the compat surface by:
  1. Confirming ``chat()`` declares ``**kwargs`` and none of the legacy
     modality flags appear as explicit parameters.
  2. Confirming every LCP modality toolset is discoverable on disk.
  3. Confirming each toolset exposes its tool through the inventory.
"""
from __future__ import annotations

import inspect

from lollms_client.lollms_discussion._mixin_chat import ChatMixin
from lollms_client.tools_bindings.lcp import LCPBinding

# Every legacy modality kwarg that used to be an explicit ``chat()`` parameter.
# These MUST NOT appear in the signature any more; ``**kwargs`` absorbs them.
LEGACY_MODALITY_KWARGS = (
    "enable_image_generation", "enable_image_editing",
    "enable_media_generation",
    "enable_tts", "enable_stt", "enable_ttm", "enable_ttv",
    "enable_video_generation", "enable_video_editing",
    "enable_music_generation", "enable_connection",
)

# Every LCP library slug the new toolsets live under. Image *generation* is
# not an LCP tool — it runs through the ``<generate_image>`` artefact stream.
NEW_MODALITY_LIBRARIES = (
    "image_editing_tools",
    "tts_tools", "stt_tools",
    "ttm_tools", "song_tools",
    "ttv_tools", "video_editing_tools",
    "connection_tools",
)

# Every tool name each new toolset exposes.
NEW_MODALITY_TOOLS = {
    "image_editing_tools": "tool_edit_image",
    "tts_tools": "tool_text_to_speech",
    "stt_tools": "tool_speech_to_text",
    "ttm_tools": "tool_generate_music",
    "song_tools": "tool_generate_song",
    "ttv_tools": "tool_generate_video",
    "video_editing_tools": "tool_edit_video",
    "connection_tools": "tool_send_connection",
}


def test_legacy_modality_kwargs_are_absorbed_by_kwargs():
    """Legacy modality flags must be absorbed by ``**kwargs``, not declared.

    ``chat()`` must keep ``**kwargs`` so callers passing the old ``enable_*``
    flags never raise ``TypeError``. The flags must NOT appear as explicit
    parameters — they were removed in favour of the LCP toolset surface.
    """
    sig = inspect.signature(ChatMixin.chat)
    assert any(
        p.kind is inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    ), "chat() must declare **kwargs so legacy modality flags are absorbed."

    explicit = set(sig.parameters.keys())
    leaked = [flag for flag in LEGACY_MODALITY_KWARGS if flag in explicit]
    assert not leaked, (
        f"Legacy modality flags must not remain explicit chat() parameters: {leaked}"
    )


def test_all_new_modality_libraries_are_discoverable():
    """Every new LCP toolset exists on disk and iter_library_slugs() lists it."""
    slug_set = set(LCPBinding().iter_library_slugs())
    for lib in NEW_MODALITY_LIBRARIES:
        assert lib in slug_set, (
            f"Modality toolset '{lib}' missing from default_tools/ — "
            f"check lcp/default_tools/{lib}/TOOLS.py exists."
        )


def test_every_new_modality_library_exposes_its_tool():
    """Each toolset must expose its tool through enumerate_tool_inventory()."""
    inventory = LCPBinding().enumerate_tool_inventory()
    by_name = {entry["name"]: entry for entry in inventory}
    for lib, tool_name in NEW_MODALITY_TOOLS.items():
        assert tool_name in by_name, (
            f"Tool '{tool_name}' from library '{lib}' not discoverable. "
            "Check tools_bindings/lcp/default_tools/.../TOOLS.py defines it."
        )
        assert by_name[tool_name]["library"] == lib, (
            f"Tool '{tool_name}' resolved to library '{by_name[tool_name]['library']}' "
            f"instead of '{lib}'."
        )


def test_legacy_flag_does_not_leak_into_tool_registry():
    """A deprecated flag passed True must NOT cause a modality tool to appear.

    The old ``_DEPRECATED_MODALITY_KWARGS`` sink is gone: legacy flags are
    excluded from the signature entirely, so no sanitizer is required. This
    test guards against reintroduction by asserting the resolver source no
    longer references the retired sink or any legacy modality flag literal.
    """
    from lollms_client.lollms_discussion import _mixin_chat as chat_module

    resolver_src = inspect.getsource(chat_module.ChatMixin._resolve_active_tools)
    assert "_DEPRECATED_MODALITY_KWARGS" not in resolver_src, (
        "_resolve_active_tools must not reference the retired "
        "_DEPRECATED_MODALITY_KWARGS sink."
    )
    for flag in ("enable_image_generation", "enable_tts", "enable_ttv",
                 "enable_stt", "enable_ttm"):
        assert flag not in resolver_src, (
            f"_resolve_active_tools must not reference legacy modality flag "
            f"'{flag}'."
        )


def test_binding_tools_builder_documented_as_deprecated():
    """BindingToolsBuilder.build_tools must signal that modalities moved."""
    from lollms_client.lollms_personality.lollms_personality import BindingToolsBuilder
    doc = inspect.getdoc(BindingToolsBuilder.build_tools) or ""
    assert "DEPRECATED" in doc, (
        "BindingToolsBuilder.build_tools docstring must mention DEPRECATED so "
        "future maintainers know the LCP toolsets superseded it."
    )
    assert "default_tools" in doc or "LCP" in doc, (
        "Deprecation note must point at the LCP toolsets location."
    )
