
"""
Regression tests for ArtefactManager visibility-tier preservation.

Bug history:
  * ``sync_to_workspace(title)`` implicitly called ``activate(title)`` whenever
    the target record was inactive, silently promoting an artefact into the
    LLM context on every sync (called per-turn by downstream platforms).
  * ``_set_active()`` unconditionally wrote
    ``visibility = FULL if state else HIDDEN``, clobbering the explicit user
    visibility tier on every activate/deactivate.

Contract enforced here:
  * ``sync_to_workspace`` is a pure, non-mutating operation by default.
  * ``activate`` / ``deactivate`` / ``toggle`` only toggle ``active`` and never
    touch the record's ``visibility`` tier.
"""
import shutil
import sys
import tempfile
import unittest
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from lollms_client.lollms_artefact import ArtefactVisibility
from lollms_client.lollms_discussion import LollmsDiscussion
from lollms_client.lollms_discussion._db import LollmsDataManager


class MockLollmsClient:
    """Minimal stand-in for a LollmsClient (see test_artefact_sync_extra.py)."""

    def __init__(self):
        self.debug = False
        self.llm = self
        self.model_name = "test-model"
        self.binding_name = "test-binding"
        self.ai_name = "Assistant"

    def count_tokens(self, text: str) -> int:
        return len(text.split())

    def count_image_tokens(self, image: str) -> int:
        return 256

    def remove_thinking_blocks(self, text: str) -> str:
        return text

    def generate_text(self, prompt: str, **kwargs) -> str:
        return "Simulated response"


# Every tier a user can explicitly choose that is NOT FULL. These must all be
# preserved verbatim across sync/activate/deactivate.
NON_FULL_TIERS = (
    ArtefactVisibility.TREE_UNLOCKABLE,
    ArtefactVisibility.METADATA,
    ArtefactVisibility.TREE_LOCKED,
    ArtefactVisibility.HIDDEN,
)


class TestArtefactVisibilityPreservation(unittest.TestCase):
    def setUp(self):
        self.tmp_workspace = tempfile.mkdtemp(prefix="lollms_artefact_vis_test_")
        self.db_manager = LollmsDataManager("sqlite:///:memory:")
        self.discussion = LollmsDiscussion.create_new(
            lollms_client=MockLollmsClient(),
            db_manager=self.db_manager,
            id="test_visibility_preservation",
            workspace_path=self.tmp_workspace,
            autosave=True,
        )
        self.ws_path = Path(self.discussion.workspace_data_path)
        self.ws_path.mkdir(parents=True, exist_ok=True)
        self.artefacts = self.discussion.artefacts

    def tearDown(self):
        self.discussion.close()
        shutil.rmtree(self.tmp_workspace, ignore_errors=True)

    def _make_artefact(self, title: str) -> None:
        self.artefacts.add(
            title=title,
            content="print('hello world')",
            active=True,
            visibility=ArtefactVisibility.FULL,
        )
        self.discussion.commit()

    # ── (a) + (b): sync_to_workspace must not mutate visibility/active ─────
    def test_sync_to_workspace_preserves_visibility_tier(self):
        for tier in NON_FULL_TIERS:
            with self.subTest(tier=tier):
                title = f"sync_vis_{tier}"
                self._make_artefact(title)

                self.artefacts.set_visibility(title, tier)
                self.discussion.commit()
                self.assertEqual(self.artefacts.get(title)["visibility"], tier)
                self.assertFalse(
                    self.artefacts.get(title)["active"],
                    f"set_visibility({tier!r}) should leave active=False",
                )

                # Sync must be a pure operation: no promotion, no tier change.
                self.artefacts.sync_to_workspace(title)
                self.discussion.commit()

                record = self.artefacts.get(title)
                self.assertEqual(
                    record["visibility"], tier,
                    f"sync_to_workspace clobbered visibility {tier!r} -> {record['visibility']!r}",
                )
                self.assertFalse(
                    record["active"],
                    f"sync_to_workspace re-activated an artefact at tier {tier!r}",
                )

    # ── (c): activate() keeps the tier, only flips active ──────────────────
    def test_activate_sets_active_without_changing_tier(self):
        title = "activate_keeps_tier"
        self._make_artefact(title)
        self.artefacts.set_visibility(title, ArtefactVisibility.TREE_UNLOCKABLE)
        self.discussion.commit()
        self.assertFalse(self.artefacts.get(title)["active"])

        self.artefacts.activate(title)
        self.discussion.commit()

        record = self.artefacts.get(title)
        self.assertTrue(record["active"], "activate() must set active=True")
        self.assertEqual(
            record["visibility"], ArtefactVisibility.TREE_UNLOCKABLE,
            "activate() must not overwrite the visibility tier",
        )

    # ── (d): deactivate() clears active, never forces HIDDEN ────────────────
    def test_deactivate_does_not_force_hidden(self):
        title = "deactivate_keeps_tier"
        self._make_artefact(title)
        self.artefacts.set_visibility(title, ArtefactVisibility.TREE_UNLOCKABLE)
        self.artefacts.activate(title)
        self.discussion.commit()
        self.assertTrue(self.artefacts.get(title)["active"])

        self.artefacts.deactivate(title)
        self.discussion.commit()

        record = self.artefacts.get(title)
        self.assertFalse(record["active"], "deactivate() must set active=False")
        self.assertEqual(
            record["visibility"], ArtefactVisibility.TREE_UNLOCKABLE,
            "deactivate() must not turn a non-HIDDEN tier into HIDDEN",
        )
        self.assertNotEqual(record["visibility"], ArtefactVisibility.HIDDEN)

    # ── Legacy opt-in: activate=True kwarg keeps the old promote behaviour ──
    def test_sync_to_workspace_activate_kwarg_opt_in(self):
        title = "legacy_activate_opt_in"
        self._make_artefact(title)
        self.artefacts.set_visibility(title, ArtefactVisibility.TREE_UNLOCKABLE)
        self.discussion.commit()
        self.assertFalse(self.artefacts.get(title)["active"])

        # Explicit opt-in preserves the historical promote-then-sync behaviour.
        self.artefacts.sync_to_workspace(title, activate=True)
        self.discussion.commit()
        self.assertTrue(
            self.artefacts.get(title)["active"],
            "activate=True must promote an inactive artefact before syncing",
        )
        # Even the opt-in path must not clobber the explicit visibility tier.
        self.assertEqual(
            self.artefacts.get(title)["visibility"],
            ArtefactVisibility.TREE_UNLOCKABLE,
        )


if __name__ == "__main__":
    unittest.main()
