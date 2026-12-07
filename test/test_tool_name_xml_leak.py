
"""
Regression tests for the raw `<tool_NAME>` XML-tag leak.

The model sometimes emits the XML-tag-per-tool form:

    <tool_execute_python_code>
    <code>
    print("hi")
    </code>
    </tool_execute_python_code>

instead of the canonical `<tool>{"name": "...", "parameters": {...}}</tool>`.

Historically this block was NOT recognised by the display scrubbers, so the
raw tags (and their body) leaked verbatim into the visible chat transcript
while the tool still ran, producing the "raw XML text + green COMPLETE card"
artifact seen in the UI.

These tests lock in the fix across BOTH streaming implementations:

  * `lollms_discussion._mixin_chat._StreamState`           (discussion / GUI path — feed())
  * `lollms_personality.lollms_agent_state._AgentStreamState` (personality path — get_clean_text())
"""

import sys
import unittest
import tempfile
import shutil
from pathlib import Path
from types import SimpleNamespace

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT / "src"))

from lollms_client.lollms_discussion import LollmsDiscussion, LollmsDataManager
from lollms_client.lollms_personality.lollms_agent_state import _AgentStreamState


SAMPLE_TOOL_NAME_BLOCK = (
    "<tool_execute_python_code>\n"
    "<code>\n"
    "import os\n"
    "print('PROMOTION SUCCESSFUL')\n"
    "</code>\n"
    "</tool_execute_python_code>"
)


class MockClient:
    """Minimal LollmsClient surface required to build a discussion."""

    def __init__(self):
        self.llm = self
        self.ai_name = "Assistant"
        self.model_name = "mock"
        self.binding_name = "mock"
        self.tools = None

    def count_tokens(self, text: str) -> int:
        return len(text) // 4

    def count_image_tokens(self, img) -> int:
        return 0

    def remove_thinking_blocks(self, text: str) -> str:
        return text

    def generate_text(self, prompt: str, **kwargs) -> str:
        return "ok"

    def reset_cancel(self):
        pass


class TestStreamStateToolNameLeak(unittest.TestCase):
    """`_StreamState.feed()` must never emit a raw `<tool_NAME>` block to the UI."""

    def setUp(self):
        self.tmp_workspace = tempfile.mkdtemp(prefix="lollms_tool_name_leak_")
        self.client = MockClient()
        self.db_manager = LollmsDataManager("sqlite:///:memory:")
        self.discussion = LollmsDiscussion.create_new(
            lollms_client=self.client,
            db_manager=self.db_manager,
            id="tool_name_leak_test",
            workspace_path=self.tmp_workspace,
            autosave=True,
        )
        self.chunks = []
        self.callback = lambda chunk, msg_type, meta=None: self.chunks.append((chunk, msg_type)) or True
        self.ai_message = SimpleNamespace(content="", thoughts=None, id="msg_tool_name")

    def tearDown(self):
        self.discussion.close()
        shutil.rmtree(self.tmp_workspace, ignore_errors=True)

    def _make_stream_state(self, **kwargs):
        from lollms_client.lollms_discussion._mixin_chat import _StreamState
        return _StreamState(
            discussion=self.discussion,
            callback=self.callback,
            forward_artefact_chunks=False,
            ai_message=self.ai_message,
            processed_tags=set(),
            **kwargs,
        )

    def test_raw_tool_name_block_does_not_leak_visible_content(self):
        """A `<tool_NAME>…</tool_NAME>` block must be scrubbed from ai_message.content."""
        ss = self._make_stream_state()
        ss.feed("Let me verify the backup exists.\n\n")
        ss.feed(SAMPLE_TOOL_NAME_BLOCK)
        ss.feed("\nPromotion complete.")
        ss.flush_remaining_buffer()

        visible = self.ai_message.content
        self.assertNotIn("<tool_execute_python_code", visible, "Raw opening tag leaked to UI.")
        self.assertNotIn("</tool_execute_python_code>", visible, "Raw closing tag leaked to UI.")
        self.assertNotIn("PROMOTION SUCCESSFUL", visible, "Tool body leaked into visible chat.")
        # Surrounding conversational text must survive intact.
        self.assertIn("Let me verify the backup exists.", visible)
        self.assertIn("Promotion complete.", visible)

    def test_raw_tool_name_streamed_in_small_chunks_does_not_leak(self):
        """The block split across many chunks must still be fully suppressed."""
        ss = self._make_stream_state()
        text = "Intro line.\n" + SAMPLE_TOOL_NAME_BLOCK + "\nOutro line."
        for i in range(0, len(text), 7):
            ss.feed(text[i:i + 7])
        ss.flush_remaining_buffer()

        visible = self.ai_message.content
        self.assertNotIn("<tool_execute_python_code", visible)
        self.assertNotIn("</tool_execute_python_code>", visible)
        self.assertNotIn("PROMOTION SUCCESSFUL", visible)
        self.assertIn("Intro line.", visible)
        self.assertIn("Outro line.", visible)

    def test_orphan_tool_name_tag_is_stripped(self):
        """A lone/self-closing `<tool_NAME ...>` tag must not leak either."""
        ss = self._make_stream_state()
        ss.feed("Calling now.\n")
        ss.feed('<tool_load_skill title="file_organization" />')
        ss.feed("\nDone.")
        ss.flush_remaining_buffer()

        visible = self.ai_message.content
        self.assertNotIn("<tool_load_skill", visible, "Orphan <tool_NAME> tag leaked.")
        self.assertIn("Calling now.", visible)
        self.assertIn("Done.", visible)

    def test_canonical_tool_json_inside_code_fence_is_preserved(self):
        """Counter-guard: `<tool_NAME>` shown inside a closed code fence is documentation."""
        ss = self._make_stream_state()
        ss.feed("Example:\n```xml\n")
        ss.feed(SAMPLE_TOOL_NAME_BLOCK)
        ss.feed("\n```\nThat is how you call it.")
        ss.flush_remaining_buffer()

        visible = self.ai_message.content
        # Inside a properly closed fence, the text is documentation and must survive.
        self.assertIn("<tool_execute_python_code>", visible,
                      "Documented <tool_NAME> inside a code fence was wrongly stripped.")
        self.assertIn("That is how you call it.", visible)


class TestAgentStreamStateToolNameLeak(unittest.TestCase):
    """`_AgentStreamState.get_clean_text()` must scrub raw `<tool_NAME>` blocks."""

    def _make_state(self):
        return _AgentStreamState(callback=lambda *a, **k: True)

    def test_get_clean_text_strips_raw_tool_name_block(self):
        ss = self._make_state()
        ss.content = "Let me verify the backup exists.\n\n" + SAMPLE_TOOL_NAME_BLOCK + "\nPromotion complete."
        cleaned = ss.get_clean_text()

        self.assertNotIn("<tool_execute_python_code", cleaned)
        self.assertNotIn("</tool_execute_python_code>", cleaned)
        self.assertNotIn("PROMOTION SUCCESSFUL", cleaned)
        self.assertIn("Let me verify the backup exists.", cleaned)
        self.assertIn("Promotion complete.", cleaned)

    def test_get_clean_text_strips_orphan_tool_name_tag(self):
        ss = self._make_state()
        ss.content = 'Calling now.\n<tool_load_skill title="file_organization" />\nDone.'
        cleaned = ss.get_clean_text()

        self.assertNotIn("<tool_load_skill", cleaned)
        self.assertIn("Calling now.", cleaned)
        self.assertIn("Done.", cleaned)

    def test_get_clean_text_preserves_canonical_tool_json(self):
        """Counter-guard: the generic `<tool>{json}</tool>` scrub must still work."""
        ss = self._make_state()
        ss.content = 'Before.\n<tool>{"name": "tool_read_file", "parameters": {"file_name": "a.txt"}}</tool>\nAfter.'
        cleaned = ss.get_clean_text()

        self.assertNotIn("<tool>", cleaned)
        self.assertNotIn("tool_read_file", cleaned)
        self.assertIn("Before.", cleaned)
        self.assertIn("After.", cleaned)


if __name__ == "__main__":
    unittest.main()
