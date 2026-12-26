
"""Admission contract for per-binding-type chat tools (TTI/TTS/STT/TTM/TTV/connection).

A modality's tool(s) are exposed ONLY when:
  1. the modality's TOGGLE is on,
  2. the modality's BINDING is configured on the client, and
  3. a USABLE model profile exists for it.

"Usable" mirrors `LollmsClient.ensure_<modality>()`: the core prefers the
`is_default` profile and falls back to the FIRST registered profile, so a
registry holding any profile is usable. Demanding an explicit `is_default`
flag would hide an ACTIVE binding whose DEFAULT slot was never filled in.

The same gate (`is_binding_tool_admitted`) backs both the personality tier
(`BindingToolsBuilder.build_tools`) and the discussion tier (`chat()` mounting
the LCP modality toolsets), so the two surfaces can never drift apart.
"""

import shutil
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace

from lollms_client.lollms_personality.lollms_personality import (
    BindingToolsBuilder,
    CapabilityFlags,
    is_binding_tool_admitted,
    resolve_modality_toggles,
)


class _TTS:
    def generate(self, **kwargs):
        return b"RIFF"


class _TTI:
    def generate_image(self, prompt, **kwargs):
        return b"\x89PNG"

    def edit_image(self, image_path, prompt, **kwargs):
        return b"\x89PNG"


def _client(**overrides):
    base = SimpleNamespace(
        tti=None, tts=None, stt=None, ttm=None, ttv=None, connection=None,
        tti_model_profiles_registry={},
        tts_model_profiles_registry={},
        stt_model_profiles_registry={},
        ttm_model_profiles_registry={},
        ttv_model_profiles_registry={},
        connection_model_profiles_registry={},
    )
    for key, value in overrides.items():
        setattr(base, key, value)
    return base


class TestAdmissionGate(unittest.TestCase):
    def test_toggle_off_always_denies(self):
        client = _client(tts=_TTS(), tts_model_profiles_registry={"p": {"is_default": True}})
        self.assertFalse(is_binding_tool_admitted(client, "tts", False))

    def test_unconfigured_modality_denies(self):
        """No live binding AND no profile registry => nothing is configured."""
        self.assertFalse(is_binding_tool_admitted(_client(), "tts", True))

    def test_declared_default_profile_is_configured(self):
        """Profiles are lazily instantiated: a default profile alone configures."""
        client = _client(tts_model_profiles_registry={"p": {"is_default": True}})
        self.assertTrue(is_binding_tool_admitted(client, "tts", True))

    def test_registry_profile_without_default_flag_is_still_usable(self):
        """No profile flagged default => the core mounts the FIRST profile."""
        client = _client(tts=_TTS(), tts_model_profiles_registry={"p": {"is_default": False}})
        self.assertTrue(is_binding_tool_admitted(client, "tts", True))

    def test_empty_registry_denies(self):
        """A registry with no profile at all leaves nothing for the core to mount."""
        client = _client(tts=None, tts_model_profiles_registry={})
        self.assertFalse(is_binding_tool_admitted(client, "tts", True))

    def test_live_binding_without_registry_is_its_own_default(self):
        self.assertTrue(is_binding_tool_admitted(_client(tts=_TTS()), "tts", True))

    def test_all_three_conditions_admit(self):
        client = _client(tts=_TTS(), tts_model_profiles_registry={"p": {"is_default": True}})
        self.assertTrue(is_binding_tool_admitted(client, "tts", True))

    def test_toggles_extracted_from_kwargs(self):
        toggles = resolve_modality_toggles({"enable_tts": True, "enable_stt": True})
        self.assertTrue(toggles["tts"])
        self.assertTrue(toggles["stt"])
        self.assertTrue(toggles["tti"])  # image generation defaults on

    def test_unspecified_modality_defaults_on(self):
        """An absent flag must not hide a configured binding.

        The webui passes the documented legacy media names and has no STT
        switch at all; denying on "no flag" silently removed every modality
        except TTI (the only one that defaulted True). The admission gate still
        requires a configured binding + profile, so an unconfigured modality
        is never admitted by this default.
        """
        toggles = resolve_modality_toggles({})
        for modality in ("tti", "tts", "stt", "ttm", "ttv", "connection"):
            self.assertTrue(toggles[modality], modality)

    def test_explicit_false_still_denies(self):
        toggles = resolve_modality_toggles({"enable_stt": False})
        self.assertFalse(toggles["stt"])
        self.assertTrue(toggles["tts"])

    def test_documented_legacy_alias_names_are_honoured(self):
        toggles = resolve_modality_toggles({
            "enable_synthesize_speech": False,
            "enable_generate_music": True,
            "enable_generate_video": False,
        })
        self.assertFalse(toggles["tts"])
        self.assertTrue(toggles["ttm"])
        self.assertFalse(toggles["ttv"])


class TestBuilderHonoursGate(unittest.TestCase):
    def setUp(self):
        self.ws = Path(tempfile.mkdtemp(prefix="lollms_modality_admit_"))

    def tearDown(self):
        shutil.rmtree(self.ws, ignore_errors=True)

    def test_tts_tool_requires_a_usable_profile(self):
        caps = CapabilityFlags(enable_tts=True)
        admitted = _client(tts=_TTS(), tts_model_profiles_registry={"p": {"is_default": True}})
        no_default_flag = _client(tts=_TTS(), tts_model_profiles_registry={"p": {"is_default": False}})
        denied = _client(tts=None, tts_model_profiles_registry={})
        self.assertIn("tool_text_to_speech", BindingToolsBuilder.build_tools(admitted, caps, self.ws))
        self.assertIn(
            "tool_text_to_speech",
            BindingToolsBuilder.build_tools(no_default_flag, caps, self.ws),
            "an unset DEFAULT slot does not disable an ACTIVE binding (core mounts the first profile)",
        )
        self.assertNotIn("tool_text_to_speech", BindingToolsBuilder.build_tools(denied, caps, self.ws))

    def test_tti_exposes_generate_and_edit_independently(self):
        caps = CapabilityFlags(enable_image_generation=True, enable_image_editing=False)
        client = _client(tti=_TTI())
        tools = BindingToolsBuilder.build_tools(client, caps, self.ws)
        self.assertIn("tool_generate_image", tools)
        self.assertNotIn("tool_edit_image", tools)

    def test_connection_requires_its_own_toggle(self):
        client = _client(connection=object())
        self.assertNotIn(
            "tool_send_connection",
            BindingToolsBuilder.build_tools(client, CapabilityFlags(), self.ws),
        )
        self.assertIn(
            "tool_send_connection",
            BindingToolsBuilder.build_tools(
                client, CapabilityFlags(enable_connection=True), self.ws
            ),
        )


if __name__ == "__main__":
    unittest.main()
