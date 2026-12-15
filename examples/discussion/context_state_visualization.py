
"""
Context-State Visualization Example — LollmsDiscussion
=======================================================

This example walks through how a discussion's *context budget* evolves as
content is added, and how to inspect it with ``LollmsDiscussion.get_context_status()``.

The scenario
------------
1. Create a ``LollmsClient`` from the environment (one line).
2. Build a ``LollmsPersonality`` from a handbag folder on disk.
3. Create a fresh ``LollmsDiscussion`` and print the context state.
4. Instruct the personality to build a file (``chat`` with the personality).
5. Print the context state again — history zone has grown.
6. Add an *external* file we build by hand as an artefact.
7. Print the context state one more time — the artefacts zone now appears.

Run
---
    python examples/discussion/context_state_visualization.py

Configuration
-------------
The client is built entirely from the environment via
``lollms_config_cli_env.get_client_from_env()``. Provide a ``.env`` (see
``examples/.env.example``) or the equivalent environment variables for your
binding (e.g. ``LOLLMS_LLM_BINDING_NAME``, host/model settings, API keys).

If no usable backend is configured, the script prints a clear message instead
of crashing with a traceback.
"""

from __future__ import annotations

import sys
import tempfile
from pathlib import Path
from typing import Any, Dict, Optional

from ascii_colors import ASCIIColors

# Ensure the local package is importable when running from a source checkout.
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_SRC = PROJECT_ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from lollms_client import LollmsClient
from lollms_client.lollms_config_cli_env import get_client_from_env
from lollms_client.lollms_discussion import LollmsDiscussion
from lollms_client.lollms_personality import LollmsPersonality


# ────────────────────────────────────────────────────────────────────────────
# 1. Client creation — the one-line, environment-driven procedure
# ────────────────────────────────────────────────────────────────────────────

def create_client() -> Optional[LollmsClient]:
    """Build a LollmsClient purely from the environment configuration."""
    return get_client_from_env()


# ────────────────────────────────────────────────────────────────────────────
# 2. Handbag construction + personality
# ────────────────────────────────────────────────────────────────────────────

_SOUL_MD = """\
---
name: File Crafter
author: lollms_client
version: 1.0
category: demo
description: A small agent whose job is to create text files on request.
---

You are "File Crafter", a tiny, focused agent.
When the user asks you to build a file, reply with a short confirmation and
produce the file content inside a fenced code block. Keep answers concise.
"""


def build_demo_handbag(root: Path) -> Path:
    """Create a minimal but valid handbag folder and return its path."""
    handbag_dir = root / "file_crafter_handbag"
    handbag_dir.mkdir(parents=True, exist_ok=True)
    (handbag_dir / "SOUL.md").write_text(_SOUL_MD, encoding="utf-8")
    # A workspace folder is optional; we pass an explicit one below.
    return handbag_dir


# ────────────────────────────────────────────────────────────────────────────
# 3. Context-state reporting helper
# ────────────────────────────────────────────────────────────────────────────

_ARTEFACT_SECTION_HEADERS = (
    "## Partial File Signatures & Metadata [M]",
    "## Fully Loaded File Contents [C]",
)


def _split_artefacts_zone(zone_text: str) -> list[tuple[str, str]]:
    """Split ``build_artefacts_context_zone()`` output into named sub-parts.

    The artefacts zone bundles three logically distinct pieces that users want
    to see (and price) separately:

    * ``workspace_tree`` — the directory listing (``## Workspace Directory Tree Index``),
    * ``artefact_reference`` — the ergonomic tag reference (``## Artefact Tag Reference``),
    * ``artefact_files`` — the loaded ``[M]`` metadata and ``[C]`` file bodies.

    Splitting on the fixed section headers keeps each piece visible on its own
    ``---``-delimited block instead of one monolithic artefact block.
    """
    if not zone_text:
        return []

    tree_marker = "## Workspace Directory Tree Index"
    ref_marker = "## Artefact Tag Reference"

    tree_end = zone_text.find(ref_marker)
    tree_section = zone_text[len(tree_marker):tree_end] if tree_marker in zone_text else zone_text
    if tree_end == -1 and tree_marker not in zone_text:
        # Unknown layout — surface as a single block rather than losing content.
        return [("artefacts", zone_text.strip())]

    reference_region = zone_text[tree_end:] if tree_end != -1 else ""

    # The reference ends where the first file-body section begins.
    files_start = len(reference_region)
    for header in _ARTEFACT_SECTION_HEADERS:
        idx = reference_region.find(header)
        if idx != -1:
            files_start = min(files_start, idx)
    reference_section = reference_region[len(ref_marker):files_start]
    files_section = reference_region[files_start:]

    parts: list[tuple[str, str]] = []
    if tree_section.strip():
        parts.append(("workspace_tree", tree_section.strip()))
    if reference_section.strip():
        parts.append(("artefact_reference", reference_section.strip()))
    if files_section.strip():
        parts.append(("artefact_files", files_section.strip()))
    return parts


def _render_history_part(discussion: LollmsDiscussion) -> str:
    """Rebuild the exact message-history text ``get_context_status`` measures.

    Mirrors the zone/breakdown assembly in ``_mixin_utils.get_context_status``:
    walk the active branch (respecting the pruning cutoff) and render each
    message as ``!@>{sender}:\\n{content}\\n``, appending an image annotation
    when the message has active images attached.
    """
    branch_tip_id = discussion.active_branch_id
    if not branch_tip_id:
        return ""

    branch = discussion.get_branch(branch_tip_id)
    msgs_to_render = branch
    if discussion.pruning_summary and discussion.pruning_point_id:
        pi = next(
            (i for i, m in enumerate(branch) if m.id == discussion.pruning_point_id),
            -1,
        )
        if pi != -1:
            msgs_to_render = branch[pi:]

    rendered: list[str] = []
    for msg in msgs_to_render:
        sender_clean = msg.sender.replace(":", "").replace("!@>", "")
        content = msg.content.strip()
        img_count = len(msg.get_active_images())
        if img_count > 0:
            content += f"\n({img_count} image(s) attached)"
        rendered.append(f"!@>{sender_clean}:\n{content}\n")
    return "".join(rendered)


def _build_context_parts(discussion: LollmsDiscussion,
                         personality: Optional[LollmsPersonality] = None) -> list[tuple[str, str]]:
    """Return ``(part_name, raw_text)`` for every non-empty context part.

    The parts and their ordering mirror the exact sources measured by
    ``get_context_status``:

    * the serialized ``zone_map`` blocks (system prompt, memory, data zones,
      scratchpad, pruning summary),
    * the per-call personality prompt overlay (read-only, fresh discussions),
    * the memory-manager context block,
    * the artefacts zone (workspace tree + file bodies),
    * the rendered message history.

    This keeps the printed raw text aligned 1:1 with the token decomposition.
    """
    pruning_block = ""
    if discussion.pruning_summary and discussion.pruning_point_id:
        pruning_block = f"--- Conversation Summary ---\n{discussion.pruning_summary.strip()}"

    candidates = [
        ("system_prompt", discussion._system_prompt or ""),
        ("memory", discussion.memory or ""),
        ("user_data_zone", discussion.user_data_zone or ""),
        ("discussion_data_zone", discussion.discussion_data_zone or ""),
        ("personality_data_zone", discussion.personality_data_zone or ""),
        ("scratchpad", getattr(discussion, "scratchpad", "") or ""),
        ("pruning_summary", pruning_block),
    ]

    parts: list[tuple[str, str]] = []
    for name, text in candidates:
        text = (text or "").strip()
        if text:
            parts.append((name, text))

    # Personality prompt overlay — the main source of a fresh discussion's
    # system tokens. READ-ONLY collection, mirroring the status method.
    if personality is not None:
        try:
            overlay = discussion._collect_personality_prompt_zones(personality)
        except Exception:  # noqa: BLE001 — best-effort
            overlay = {}
        for name, text in (overlay or {}).items():
            text = (text or "").strip()
            if text:
                parts.append((f"personality:{name}", text))

    # Memory-manager context block (detached short-term/working/deep memory).
    try:
        memory_block = discussion._build_memory_context_block(None)
    except Exception:  # noqa: BLE001 — best-effort
        memory_block = ""
    if (memory_block or "").strip():
        parts.append(("memory_block", memory_block.strip()))

    # The artefacts zone is built on demand; split it into its distinct
    # sub-parts (workspace tree / tag reference / loaded file bodies).
    try:
        artefacts_text = (discussion.artefacts.build_artefacts_context_zone() or "").strip()
    except Exception:  # noqa: BLE001 — best-effort, never break visualization
        artefacts_text = ""
    parts.extend(_split_artefacts_zone(artefacts_text))

    history_text = _render_history_part(discussion).strip()
    if history_text:
        parts.append(("message_history", history_text))

    return parts


def print_context_parts(discussion: LollmsDiscussion,
                        personality: Optional[LollmsPersonality] = None) -> None:
    """Print each raw context part, separated by a ``---`` divider."""
    parts = _build_context_parts(discussion, personality)
    ASCIIColors.info("\nContext parts (raw content):")
    if not parts:
        print("  (no context parts yet)")
        return

    for name, text in parts:
        print("---")
        ASCIIColors.magenta(f"[{name}]")
        print(text)


def print_context_state(title: str, discussion: LollmsDiscussion,
                        personality: Optional[LollmsPersonality]) -> Dict[str, Any]:
    """Render a readable snapshot of the discussion's context budget."""
    ASCIIColors.cyan(f"\n{'=' * 66}\n{title}\n{'=' * 66}")

    status = discussion.get_context_status(personality=personality)

    total = status.get("current_tokens", 0)
    max_ctx = status.get("max_tokens", 0)
    percent = status.get("percent", 0.0)
    model = status.get("model")

    ASCIIColors.info(f"Model      : {model}")
    ASCIIColors.info(f"Context    : {total}/{max_ctx} tokens  ({percent}%)")

    # Per-zone attribution, largest first — the top line is the culprit.
    zones = status.get("zones", {})
    if zones:
        ASCIIColors.info("\nZones (largest first):")
        for name, zone in sorted(
            zones.items(), key=lambda kv: kv[1].get("tokens", 0), reverse=True
        ):
            zone_tokens = zone.get("tokens", 0)
            share = (zone_tokens / total * 100) if total else 0.0
            print(f"  {name:<22} {zone_tokens:>7} tokens  ({share:5.1f}%)")

    # Human-facing consolidated breakdown.
    breakdown = status.get("breakdown", {})
    if breakdown:
        ASCIIColors.info("\nConsolidated breakdown:")
        for category, value in breakdown.items():
            print(f"  {category:<22} {value:>7} tokens")

    # Flat image summary (additive — do not double-count with zones).
    images = status.get("images", {})
    if images.get("total_images"):
        ASCIIColors.info(
            f"\nImages: {images.get('total_images')} total, "
            f"{images.get('total_image_tokens')} tokens"
        )

    # Raw content of every context part, right after the decomposition list,
    # each separated by a `---` divider so the tokens above map to real text.
    print_context_parts(discussion, personality)

    return status


# ────────────────────────────────────────────────────────────────────────────
# 4. External artefact builder (step 6 of the scenario)
# ────────────────────────────────────────────────────────────────────────────

_EXTERNAL_ARTEFACT_TITLE = "external_notes.md"
_EXTERNAL_ARTEFACT_CONTENT = """\
# External Notes

This file was authored OUTSIDE the discussion and added as an artefact.
It demonstrates how externally supplied content inflates the artefacts zone
of the context budget.

## Why this matters

- The model sees this file in its context on the next turn.
- `get_context_status()` attributes its tokens to the `artefact_files` zone
  (and to the `files` bucket of the consolidated breakdown). The workspace
  tree itself is billed separately under the `workspace_tree` zone.
- Unloading it with `unload_artefact_from_data_zone(...)` reclaims them.
"""


def add_external_artefact(discussion: LollmsDiscussion) -> None:
    """Add a hand-built external file as an artefact to the discussion."""
    discussion.add_artefact(
        _EXTERNAL_ARTEFACT_TITLE,
        content=_EXTERNAL_ARTEFACT_CONTENT,
        type="document",
        language="markdown",
    )
    ASCIIColors.success(
        f"Added external artefact: {_EXTERNAL_ARTEFACT_TITLE} "
        f"({len(_EXTERNAL_ARTEFACT_CONTENT)} chars)"
    )


# ────────────────────────────────────────────────────────────────────────────
# 5. Main scenario
# ────────────────────────────────────────────────────────────────────────────

def main() -> int:
    ASCIIColors.cyan("=" * 66)
    ASCIIColors.cyan("LollmsDiscussion — Context-State Visualization")
    ASCIIColors.cyan("=" * 66)

    # ── Step 1: client from environment ──
    lc = create_client()
    if lc is None:
        ASCIIColors.error(
            "Could not create a LollmsClient from the environment.\n"
            "Provide a .env / environment variables for your binding "
            "(see examples/.env.example) and retry."
        )
        return 1
    ASCIIColors.info("✓ LollmsClient created from environment configuration")

    tmp_root = Path(tempfile.mkdtemp(prefix="ctx_state_example_"))
    workspace_dir = tmp_root / "workspace"
    workspace_dir.mkdir(parents=True, exist_ok=True)

    try:
        # ── Step 2: personality from a handbag ──
        handbag_dir = build_demo_handbag(tmp_root)
        personality = LollmsPersonality.from_handbag(
            handbag_dir,
            lollms_client=lc,
            workspace_path=workspace_dir,
        )
        ASCIIColors.info(f"✓ Personality built from handbag: {handbag_dir.name}")

        # ── Step 3: create the discussion + show the context state ──
        discussion = LollmsDiscussion(lc, workspace_path=workspace_dir)
        print_context_state(
            "STEP 3 — Fresh discussion (no messages yet)",
            discussion, personality,
        )

        # ── Step 4: instruct the personality to build a file ──
        ASCIIColors.magenta(
            "\nSTEP 4 — Instructing the personality to build a file..."
        )

        def _stream_cb(chunk: str, msg_type, metadata) -> bool:
            print(chunk, end="", flush=True)
            return True

        try:
            discussion.chat(
                "Please build a file named `hello.txt` that contains the "
                "single line: 'Hello from the File Crafter handbag.'",
                personality=personality,
                streaming_callback=_stream_cb,
            )
            print()
        except Exception as chat_exc:  # noqa: BLE001 — example: report, don't crash
            ASCIIColors.warning(
                f"Chat generation failed (backend issue?): {chat_exc}\n"
                "Continuing — we can still inspect the context state."
            )

        # ── Step 5: show the context state again ──
        print_context_state(
            "STEP 5 — After the personality replied (history has grown)",
            discussion, personality,
        )

        # ── Step 6: add an external, hand-built file as an artefact ──
        ASCIIColors.magenta(
            "\nSTEP 6 — Adding an external file as an artefact..."
        )
        add_external_artefact(discussion)

        # ── Step 7: show the context state one final time ──
        print_context_state(
            "STEP 7 — After adding the external artefact",
            discussion, personality,
        )

        # ── Report the final context size explicitly ──
        final = discussion.get_context_status(personality=personality)
        ASCIIColors.cyan("\n" + "=" * 66)
        ASCIIColors.success(
            f"FINAL CONTEXT SIZE: {final['current_tokens']} / "
            f"{final['max_tokens']} tokens ({final['percent']}%)"
        )
        ASCIIColors.cyan("=" * 66)
        return 0
    finally:
        try:
            discussion.close()  # type: ignore[possibly-undefined]
        except Exception:
            pass
        import shutil
        shutil.rmtree(tmp_root, ignore_errors=True)


if __name__ == "__main__":
    raise SystemExit(main())
