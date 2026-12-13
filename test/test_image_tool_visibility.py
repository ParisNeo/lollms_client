
"""End-to-end regression tests: image generation/editing must be VISIBLE to the model.

Background
----------
``enable_image_generation`` / ``enable_image_editing`` are the documented
chat() switches for image work. The capability itself is a pair of XML TAGS
(``<generate_image>`` / ``<edit_image>``), not an LCP tool — but the model can
only learn that grammar if the media doctrine is injected into the system
prompt. Historically:

  1. ``PromptMixin._build_media_generation_instructions()`` existed but had NO
     call site, so the doctrine never reached the prompt and the model invented
     a phantom ``generate_image`` tool (rejected by the dispatcher).
  2. ``_resolve_toolset_admission()`` read the image flags from ``**kwargs``
     instead of the real named parameters, so the admission always saw False
     and the ``image_editing_tools`` library stayed fail-closed.

These tests lock the contract down: with a TTI capability present, the prompt
MUST advertise the tags; without one, it MUST stay silent.
"""

import inspect
import shutil
import tempfile
import unittest
from types import SimpleNamespace

import lollms_client.lollms_discussion._mixin_chat as chat_module
from lollms_client.lollms_discussion._mixin_prompt import PromptMixin


class _FakeTTI:
    """Minimal TTI surface exposing both generate_image and edit_image."""

    def generate_image(self, prompt, **kwargs):
        return b"\x89PNG\r\n\x1a\n"

    def edit_image(self, image_path, prompt, **kwargs):
        return b"\x89PNG\r\n\x1a\n"


def _make_prompt_mixin(client) -> PromptMixin:
    """Build a PromptMixin bound to `client` without running __init__."""
    probe = PromptMixin.__new__(PromptMixin)
    probe.lollmsClient = client
    return probe


class TestMediaDoctrineWiring(unittest.TestCase):
    """The media doctrine must be reachable and must self-gate on capability."""

    def test_chat_calls_the_media_doctrine_orchestrator(self):
        """chat() must call the orchestrator, else the tags are never taught."""
        self.assertIn(
            "_build_media_generation_instructions",
            inspect.getsource(chat_module),
            "chat() must call the media-doctrine orchestrator; otherwise the model "
            "never learns the <generate_image>/<edit_image> grammar.",
        )

    def test_doctrine_advertises_tags_when_tti_present(self):
        """With a TTI capability, both tags and the anti-phantom warning appear."""
        client = SimpleNamespace(tti=_FakeTTI(), tti_model_profiles_registry={})
        doctrine = _make_prompt_mixin(client)._build_media_generation_instructions()

        self.assertIn("<generate_image", doctrine)
        self.assertIn("<edit_image", doctrine)
        self.assertIn("IMAGES ARE TAGS, NOT TOOLS", doctrine)
        self.assertIn("NO tool named", doctrine)

    def test_doctrine_silent_without_tti(self):
        """No TTI instance and no profile registry => no image doctrine at all."""
        client = SimpleNamespace(tti=None, tti_model_profiles_registry={})
        doctrine = _make_prompt_mixin(client)._build_media_generation_instructions()

        self.assertNotIn("<generate_image", doctrine)
        self.assertNotIn("<edit_image", doctrine)

    def test_doctrine_activates_from_profile_registry_only(self):
        """A declared (lazily mountable) TTI profile is enough to teach the tags."""
        client = SimpleNamespace(
            tti=None,
            tti_model_profiles_registry={"local_sd": {"binding": "diffusers"}},
        )
        doctrine = _make_prompt_mixin(client)._build_media_generation_instructions()
        self.assertIn("<generate_image", doctrine)


class TestImageToolsetAdmission(unittest.TestCase):
    """`image_editing_tools` must actually mount when an image flag is active."""

    def setUp(self):
        from lollms_client.tools_bindings.lcp import LCPBinding

        self.binding = LCPBinding()
        self.tmp_workspace = tempfile.mkdtemp(prefix="lollms_img_admit_")

    def tearDown(self):
        self.binding = None
        shutil.rmtree(self.tmp_workspace, ignore_errors=True)

    def test_tool_edit_image_mounts_with_editing_flag(self):
        """The library exposes tool_edit_image once its session flag is delivered."""
        self.binding.set_session_flags({"enable_image_editing": True})
        self.assertTrue(
            self.binding.mount_tool_library_if_absent("image_editing_tools"),
            "image_editing_tools must mount when enable_image_editing is set.",
        )
        self.assertIn("tool_edit_image", self.binding.to_chat_tool_specs())

    def test_admission_reads_named_parameters_not_kwargs(self):
        """`_resolve_toolset_admission` must honour the real chat() parameters."""
        source = inspect.getsource(chat_module)
        self.assertNotIn(
            'kwargs.get("enable_image_generation"',
            source,
            "The image flags are named chat() parameters — reading them from "
            "**kwargs always yields False and silently drops the admission.",
        )


if __name__ == "__main__":
    unittest.main()
