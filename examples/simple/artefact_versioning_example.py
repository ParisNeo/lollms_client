
"""
Example: Artefact versioning end-to-end.

Demonstrates the full lifecycle of a workspace file managed by a
`LollmsDiscussion` in a throwaway (temp) folder:

  1. Build a client from the environment configuration.
  2. Create a discussion in a temporary, MANAGED workspace (versioning ON).
  3. Ask the LLM to build ``hello_world.py`` (via the ``<artifact>`` protocol).
  4. Sync the workspace to artefacts and confirm a new entry appeared.
  5. Ask the LLM to update the file.
  6. Confirm a new version exists and that we can revert to the previous one.

Why a "managed" workspace and not a custom path?
------------------------------------------------
Passing a custom ``workspace_path`` puts the discussion in AGENTIC mode
(``disable_artefact_versioning=True``): no ``.versions/`` snapshots and no
version bumping. To exercise versioning we must use the library-managed
layout (``./data_workspace/discussions/<id>/workspace_data``). We therefore
``chdir`` into a temporary directory for the duration of the run so the
managed tree is created there and cleaned up afterwards.

Run:
    python examples/simple/artefact_versioning_example.py
"""
from __future__ import annotations

import os
import tempfile
from pathlib import Path

from ascii_colors import ASCIIColors

from lollms_client import LollmsDiscussion
from lollms_client.lollms_config_cli_env import get_client_from_env


FILE_TITLE = "hello_world.py"
CREATE_INSTRUCTION = (
    "Create a Python file named hello_world.py that prints 'Hello, World!'. "
    "Respond with ONLY the artifact tag below and nothing else:\n"
    f'<artifact title="{FILE_TITLE}" type="code" language="python">'
    "print('Hello, World!')"
    "</artifact>"
)
UPDATE_INSTRUCTION = (
    "Update hello_world.py so it prints 'Hello, World!' AND your current name. "
    "Respond with ONLY the full updated artifact tag below and nothing else:\n"
    f'<artifact title="{FILE_TITLE}" type="code" language="python">'
    "print('Hello, World!')\nprint('Updated by the LLM')"
    "</artifact>"
)


def _assert(condition: bool, message: str) -> None:
    if not condition:
        raise AssertionError(message)


def _latest_version(discussion: LollmsDiscussion, title: str) -> int:
    artefact = discussion.artefacts.get(title)
    _assert(artefact is not None, f"Artefact '{title}' not found.")
    return int(artefact.get("version", 1))


def run() -> bool:
    client = get_client_from_env()
    if getattr(client, "llm", None) is None:
        ASCIIColors.error(
            "No LLM binding is configured. Run `lollms-config` first so the "
            "environment configuration can build a client."
        )
        return False

    with tempfile.TemporaryDirectory(prefix="lollms_versioning_") as tmp_dir:
        original_cwd = os.getcwd()
        os.chdir(tmp_dir)
        try:
            ASCIIColors.info(f"Working in temporary folder: {tmp_dir}")

            # ── 1. Managed-mode discussion (versioning ON) ────────────────
            discussion = LollmsDiscussion.create_new(
                lollms_client=client,
                auto_create_db=True,
            )
            _assert(
                not getattr(discussion, "disable_artefact_versioning", True),
                "Expected a MANAGED workspace with versioning enabled.",
            )

            baseline_count = len(discussion.artefacts.list())

            # ── 2. Ask the LLM to build the file ──────────────────────────
            ASCIIColors.info("Asking the LLM to build hello_world.py ...")
            client.chat(discussion, user_message=CREATE_INSTRUCTION)

            # ── 3. Sync disk -> artefacts ─────────────────────────────────
            discussion.sync_workspace_to_artefacts(enumerate_workspace=True)

            created = discussion.artefacts.get(FILE_TITLE)
            _assert(
                created is not None,
                f"After creation, artefact '{FILE_TITLE}' should exist.",
            )
            count_after_create = len(discussion.artefacts.list())
            _assert(
                count_after_create > baseline_count,
                "The artefact list should have a new entry for the new file.",
            )
            v1 = int(created.get("version", 1))
            ASCIIColors.success(
                f"New artefact registered: '{FILE_TITLE}' (version {v1})."
            )

            on_disk = Path(discussion.workspace_data_path) / FILE_TITLE
            _assert(on_disk.exists(), f"{FILE_TITLE} should exist on disk.")

            # ── 4. Ask the LLM to update the file ─────────────────────────
            ASCIIColors.info("Asking the LLM to update hello_world.py ...")
            client.chat(discussion, user_message=UPDATE_INSTRUCTION)
            discussion.sync_workspace_to_artefacts(enumerate_workspace=True)

            v2 = _latest_version(discussion, FILE_TITLE)
            _assert(v2 > v1, f"Expected a new version after update (had v{v1}, got v{v2}).")

            history = discussion.artefacts.get_version_history(FILE_TITLE)
            _assert(
                len(history) >= 2,
                f"Version history should contain at least 2 versions, got {len(history)}.",
            )
            ASCIIColors.success(
                f"New version created: v{v1} -> v{v2} "
                f"({len(history)} versions tracked)."
            )

            # ── 5. Revert to the previous version ─────────────────────────
            reverted = discussion.artefacts.revert(FILE_TITLE, v1)
            _assert(reverted is not None, "Revert returned no artefact.")
            v_reverted = int(reverted.get("version", 0))
            _assert(
                v_reverted > v2,
                "Reverting should create a NEW version carrying the old content.",
            )

            history_after_revert = discussion.artefacts.get_version_history(FILE_TITLE)
            _assert(
                len(history_after_revert) == len(history) + 1,
                "Revert should add exactly one version to the history.",
            )
            ASCIIColors.success(
                f"Reverted to v{v1} content via new version v{v_reverted}. "
                "Versioning works end-to-end."
            )
            return True
        finally:
            try:
                discussion.close()
            except Exception:
                pass
            os.chdir(original_cwd)


def main() -> None:
    ASCIIColors.panel(
        "[bold]Artefact Versioning Example[/bold]\n\n"
        "1. Build client from environment\n"
        "2. Create discussion in a temp managed workspace\n"
        "3. Build hello_world.py via the LLM\n"
        "4. Sync + assert new artefact entry\n"
        "5. Update via the LLM\n"
        "6. Assert new version + revert to previous",
        title="[bold magenta]lollms_client[/bold magenta]",
        border_style="magenta",
    )
    try:
        ok = run()
    except AssertionError as exc:
        ASCIIColors.error(f"ASSERTION FAILED: {exc}")
        raise
    except Exception as exc:  # noqa: BLE001 - example-level diagnostic
        ASCIIColors.error(f"Unexpected error: {exc}")
        raise

    if ok:
        ASCIIColors.success("✅ All versioning checks passed.")
    else:
        ASCIIColors.warning("⚠️ Example did not complete (no LLM configured).")


if __name__ == "__main__":
    main()
