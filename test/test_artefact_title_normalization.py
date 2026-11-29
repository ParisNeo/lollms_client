
"""
Tests for artefact title normalization (the "nested folder twin" fix).

Background
----------
The bug: the same logical file emitted by a caller under different spellings
(`hello_world.py`, `./hello_world.py`, `/hello_world.py`, `src//hello_world.py`,
or with Windows back-slash separators) used to register as **distinct**
artefacts. Each spelling produced its own `physical_path`, hence its own
on-disk file — so the workspace ended up with e.g. `hello_world.py` at the root
AND a duplicate nested under a deeper folder.

The fix: `ArtefactManager._normalize_artefact_title` canonicalizes a title to a
single workspace-relative path before `add()` / `update()` use it, while still
preserving legitimate sub-paths (`src/utils/foo.py` stays nested) and rejecting
`..` traversal.

These tests pin that contract directly on the static method (fast, no I/O) and
verify end-to-end registration through a real `LollmsDiscussion`.
"""
import sys
import tempfile
import shutil
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from lollms_client.lollms_discussion import LollmsDiscussion, LollmsDataManager
from lollms_client.lollms_artefact.lollms_artefact import ArtefactManager


class DummyClient:
    """Minimal client stub so LollmsDiscussion can be constructed offline."""

    def __init__(self):
        self.debug = True
        self.llm = self
        self.model_name = "unknown"
        self.binding_name = "unknown"

    def count_tokens(self, text):
        return len(text) // 4

    def count_image_tokens(self, img):
        return 256

    def remove_thinking_blocks(self, text):
        return text

    def generate_text(self, prompt, **kwargs):
        return "Simulated response"

    def chat(self, discussion, **kwargs):
        return "Chat response"


class TestArtefactTitleNormalization(unittest.TestCase):
    """Unit + integration coverage for artefact title canonicalization."""

    def setUp(self):
        self.tmp_workspace = tempfile.mkdtemp(prefix="lollms_title_norm_")
        self.db_manager = LollmsDataManager("sqlite:///:memory:")
        self.client = DummyClient()
        self.discussion = LollmsDiscussion.create_new(
            lollms_client=self.client,
            db_manager=self.db_manager,
            id="test_title_norm_session",
            autosave=True,
            workspace_path=self.tmp_workspace,
        )

    def tearDown(self):
        try:
            self.discussion.close()
        except Exception:
            pass
        shutil.rmtree(self.tmp_workspace, ignore_errors=True)

    # ── Unit tests: the static normalizer in isolation ───────────────────

    def test_plain_name_is_unchanged(self):
        self.assertEqual(
            ArtefactManager._normalize_artefact_title("hello_world.py"),
            "hello_world.py",
        )

    def test_leading_dot_slash_is_stripped(self):
        self.assertEqual(
            ArtefactManager._normalize_artefact_title("./hello_world.py"),
            "hello_world.py",
        )

    def test_repeated_leading_dot_slash_is_stripped(self):
        self.assertEqual(
            ArtefactManager._normalize_artefact_title("././hello_world.py"),
            "hello_world.py",
        )

    def test_leading_absolute_slash_is_stripped(self):
        self.assertEqual(
            ArtefactManager._normalize_artefact_title("/hello_world.py"),
            "hello_world.py",
        )

    def test_trailing_slash_is_stripped(self):
        self.assertEqual(
            ArtefactManager._normalize_artefact_title("src/hello_world.py/"),
            "src/hello_world.py",
        )

    def test_double_slash_is_collapsed(self):
        self.assertEqual(
            ArtefactManager._normalize_artefact_title("src//hello_world.py"),
            "src/hello_world.py",
        )

    def test_backslash_is_normalized_to_forward_slash(self):
        self.assertEqual(
            ArtefactManager._normalize_artefact_title(r"src\utils\hello_world.py"),
            "src/utils/hello_world.py",
        )

    def test_legitimate_subpath_is_preserved(self):
        # A genuinely nested file must NOT be flattened — sub-paths stay nested.
        self.assertEqual(
            ArtefactManager._normalize_artefact_title("src/utils/hello_world.py"),
            "src/utils/hello_world.py",
        )

    def test_redundant_dot_segments_are_dropped(self):
        self.assertEqual(
            ArtefactManager._normalize_artefact_title("src/./hello_world.py"),
            "src/hello_world.py",
        )

    def test_dotdot_segment_is_rejected(self):
        with self.assertRaises(PermissionError):
            ArtefactManager._normalize_artefact_title("../escape.py")

    def test_dotdot_in_middle_is_rejected(self):
        with self.assertRaises(PermissionError):
            ArtefactManager._normalize_artefact_title("src/../../escape.py")

    def test_windows_style_dotdot_is_rejected(self):
        with self.assertRaises(PermissionError):
            ArtefactManager._normalize_artefact_title(r"..\escape.py")

    # ── Integration tests: no flat/nested twin through the real manager ──

    def test_all_spellings_resolve_to_one_artefact(self):
        """foo.py, ./foo.py, /foo.py, foo//bar style twins must collapse to ONE file."""
        artefacts = self.discussion.artefacts
        artefacts.add(title="hello_world.py", content="v1")
        # Re-register the same logical file under edge spellings; each should
        # resolve to the SAME title, producing new versions — not new files.
        artefacts.add(title="./hello_world.py", content="v2")
        artefacts.add(title="/hello_world.py", content="v3")

        all_for_file = [
            a for a in artefacts.list() if a.get("title") == "hello_world.py"
        ]
        # Three writes == three versions of a single title.
        self.assertEqual(len(all_for_file), 3)
        # No stray twin under a different (stripped-or-not) spelling.
        titles = {a.get("title") for a in artefacts.list()}
        self.assertNotIn("./hello_world.py", titles)
        self.assertNotIn("/hello_world.py", titles)

    def test_single_physical_file_on_disk(self):
        """Only one file must materialise on disk for the same logical name."""
        artefacts = self.discussion.artefacts
        artefacts.add(title="hello_world.py", content="print('hi')")
        artefacts.add(title="./hello_world.py", content="print('hi')")

        root_file = Path(self.discussion.workspace_data_path) / "hello_world.py"
        self.assertTrue(root_file.exists(), "flat file should exist on disk")
        # A leading-slash / dot-slash spelling must not create a sibling.
        self.assertFalse(
            (Path(self.discussion.workspace_data_path) / ".hello_world.py").exists()
        )

    def test_legitimate_subpath_stays_nested(self):
        artefacts = self.discussion.artefacts
        artefacts.add(title="src/utils/hello_world.py", content="print('nested')")

        nested = (
            Path(self.discussion.workspace_data_path)
            / "src"
            / "utils"
            / "hello_world.py"
        )
        self.assertTrue(nested.exists(), "legitimate sub-path must stay nested")
        # And it must NOT also appear flattened at the workspace root.
        self.assertFalse(
            (Path(self.discussion.workspace_data_path) / "hello_world.py").exists()
        )

    def test_add_and_update_agree_on_identity(self):
        """`update('./foo')` must hit the artefact stored as `foo`, no twin created."""
        artefacts = self.discussion.artefacts
        artefacts.add(title="hello_world.py", content="v1")
        updated = artefacts.update(title="./hello_world.py", new_content="v2")

        self.assertIsNotNone(updated)
        self.assertEqual(updated.get("title"), "hello_world.py")
        self.assertEqual(int(updated.get("version", 1)), 2)
        titles = {a.get("title") for a in artefacts.list()}
        self.assertEqual(titles, {"hello_world.py"})

    def test_traversal_rejected_at_registration(self):
        artefacts = self.discussion.artefacts
        with self.assertRaises(PermissionError):
            artefacts.add(title="../escape.py", content="bad")


if __name__ == "__main__":
    unittest.main()
