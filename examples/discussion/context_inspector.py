
"""
Context Inspector — browse a discussion DB and audit one discussion's context
==============================================================================

A small interactive CLI app that:

1. takes a path to a ``LollmsDiscussion`` SQLite database file,
2. opens it and lists every discussion stored inside (with **ids**),
3. lets the user pick one (by index, full id, or unique id-prefix),
4. loads it with ``LollmsDiscussion`` and prints its full context
   decomposition (``get_context_status()``): token budget, per-zone
   attribution (largest first, with nested sub-breakdown), the consolidated
   breakdown, and the image summary,
5. reports **how many artefacts are loaded fully**, and
6. offers an **interactive menu** (ascii_colors ``Menu``) to load / unload
   artefacts, re-rendering the context decomposition after each change.

Run
---
    python examples/discussion/context_inspector.py path/to/discussion.db

If no path is given as ``argv[1]``, the script prompts for one interactively.

Configuration
-------------
The DB is opened with :class:`LollmsDataManager`, which requires a
**SQLAlchemy URL** (``sqlite:///<absolute-path>``) — a bare filesystem path is
not a valid engine URL. Listing needs no client; rendering the context
decomposition needs a tokenizer supplied by a ``LollmsClient`` built from the
environment. If no backend is configured, a lightweight approximate tokenizer
is used so the report still renders (exact zone attribution, coarse tokens).
"""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Any, Dict, List, Optional

from ascii_colors import ASCIIColors, Menu

# Ensure the local package is importable when running from a source checkout.
PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
_SRC = PROJECT_ROOT / "src"
if _SRC.is_dir() and str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from lollms_client.lollms_discussion import LollmsDiscussion
from lollms_client.lollms_discussion._db import LollmsDataManager


# ────────────────────────────────────────────────────────────────────────────
# Tokenizer / client
# ────────────────────────────────────────────────────────────────────────────

class _ApproxTokenClient:
    """Offline stand-in that supplies a crude ``count_tokens`` estimator.

    ``get_context_status()`` only needs ``count_tokens`` from the client. When
    no real backend is available this keeps the report working with a coarse
    (characters / 4) estimate instead of failing outright.
    """

    model_name = "approx-tokenizer"

    @staticmethod
    def count_tokens(text: str) -> int:
        if not text:
            return 0
        return max(1, len(text) // 4)


def _build_client() -> Any:
    """Build a client from the environment, or fall back to an approximator."""
    try:
        from lollms_client.lollms_config_cli_env import get_client_from_env

        client = get_client_from_env()
        if client is not None:
            return client
    except Exception:  # noqa: BLE001 — offline is an expected, handled case
        pass
    ASCIIColors.warning(
        "No backend configured — using an approximate tokenizer "
        "(token counts are coarse)."
    )
    return _ApproxTokenClient()


# ────────────────────────────────────────────────────────────────────────────
# Step 1 — resolve the DB path + build the manager
# ────────────────────────────────────────────────────────────────────────────

def resolve_db_path(argv: List[str]) -> Optional[Path]:
    """Return a validated DB path from ``argv[1]`` or an interactive prompt."""
    raw = argv[1].strip() if len(argv) > 1 else input("Path to discussion .db file: ").strip()
    if not raw:
        ASCIIColors.error("No database path provided.")
        return None

    db_path = Path(raw).expanduser()
    if not db_path.is_file():
        ASCIIColors.error(f"File not found: {db_path}")
        return None
    return db_path


def _to_sqlite_url(db_path: Path) -> str:
    """Convert a filesystem path to a SQLAlchemy SQLite URL.

    ``create_engine`` rejects a bare path; it needs ``sqlite:///<abs-path>``.
    ``Path.as_posix()`` yields forward slashes, required by the URL form.
    """
    return f"sqlite:///{db_path.resolve().as_posix()}"


def open_manager(db_path: Path) -> Optional[LollmsDataManager]:
    """Open the discussion DB via a proper SQLAlchemy URL."""
    url = _to_sqlite_url(db_path)
    try:
        return LollmsDataManager(url)
    except Exception as exc:  # noqa: BLE001 — surface open failures clearly
        ASCIIColors.error(f"Failed to open database '{db_path}': {exc}")
        return None


# ────────────────────────────────────────────────────────────────────────────
# Step 2 — list + select discussions
# ────────────────────────────────────────────────────────────────────────────

def list_discussions(manager: LollmsDataManager) -> List[Dict[str, Any]]:
    """Return every discussion row in the DB (newest first)."""
    try:
        return manager.list_discussions() or []
    except Exception as exc:  # noqa: BLE001 — surface listing failures clearly
        ASCIIColors.error(f"Failed to list discussions: {exc}")
        return []


def render_discussion_list(discussions: List[Dict[str, Any]]) -> None:
    """Print the numbered discussion list with full ids (always visible).

    Uses ``print`` (not ASCIIColors) so every row renders regardless of colour
    state or output redirection — the user needs the ids to select one.
    """
    if not discussions:
        ASCIIColors.warning("This database contains no discussions.")
        return

    print(f"\nFound {len(discussions)} discussion(s):")
    for index, disc in enumerate(discussions, start=1):
        disc_id = str(disc.get("id", ""))
        title = str(disc.get("title") or "(untitled)")
        updated = str(disc.get("updated_at") or "")
        art_count = disc.get("artefacts_count")
        count_txt = f"  [{art_count} artefacts]" if art_count else ""
        print(f"  [{index:>2}] id={disc_id}  {title}{count_txt}  (updated {updated})")


def select_discussion(discussions: List[Dict[str, Any]]) -> Optional[str]:
    """Prompt for an index or id/prefix and return the chosen discussion id."""
    if not discussions:
        ASCIIColors.warning("This database contains no discussions.")
        return None

    raw = input("\nSelect a discussion (index or id/prefix): ").strip()
    if not raw:
        ASCIIColors.error("Nothing selected.")
        return None

    # Numeric selection by 1-based index (as displayed).
    if raw.isdigit():
        index = int(raw)
        if 1 <= index <= len(discussions):
            return str(discussions[index - 1].get("id"))
        ASCIIColors.error(f"Index out of range: {index}")
        return None

    # Exact full-id match.
    for disc in discussions:
        if str(disc.get("id")) == raw:
            return raw

    # Unique id-prefix match (lets a short id from the list work).
    prefix_matches = [
        str(disc.get("id")) for disc in discussions
        if str(disc.get("id", "")).startswith(raw)
    ]
    if len(prefix_matches) == 1:
        return prefix_matches[0]
    if len(prefix_matches) > 1:
        ASCIIColors.error(
            f"Ambiguous id prefix '{raw}' matches {len(prefix_matches)} discussions."
        )
        return None

    ASCIIColors.error(f"No discussion with id (or prefix): {raw}")
    return None


# ────────────────────────────────────────────────────────────────────────────
# Artefact load-state summary + interactive load/unload menu
# ────────────────────────────────────────────────────────────────────────────

# Visibility tiers whose bodies are rendered into the context zone (billed as
# ``files`` tokens). This is the TRUE loaded state — ``is_loaded`` from
# ``list_artefacts()`` checks a legacy ``--- Document: ... ---`` marker that the
# context-zone builder no longer emits, so it is unreliable for text artefacts.
_LOADED_VISIBILITIES = frozenset({"full", "single_round"})


def _artefact_rows(discussion: Any) -> List[Dict[str, Any]]:
    """Return artefact rows, filtering out ignored paths (defensive)."""
    try:
        return discussion.artefacts.list_artefacts() or []
    except Exception as exc:  # noqa: BLE001 — degrade gracefully
        ASCIIColors.error(f"Failed to list artefacts: {exc}")
        return []


def _is_loaded(row: Dict[str, Any]) -> bool:
    """Whether an artefact body is rendered into context (true loaded state)."""
    return str(row.get("visibility") or "") in _LOADED_VISIBILITIES


def report_loaded_files(discussion: Any) -> None:
    """Report how many artefact files are loaded fully vs. not loaded."""
    rows = _artefact_rows(discussion)
    total = len(rows)
    loaded = sum(1 for r in rows if _is_loaded(r))
    ASCIIColors.info(
        f"\nArtefact files: {loaded} loaded fully / {total - loaded} not loaded "
        f"(total {total})"
    )


def manage_artefacts_interactive(discussion: Any) -> bool:
    """Interactively load/unload artefact files with a checkbox menu.

    "Loaded" means the body is rendered into context, i.e. ``visibility`` is
    ``full`` or ``single_round``. Toggling a file switches its visibility
    between ``full`` (loaded) and ``tree_unlockable`` (in tree, body omitted)
    via :meth:`ArtefactManager.set_visibility`, which keeps ``active`` in sync.

    Returns ``True`` if any change was applied, ``False`` otherwise.
    """
    rows = _artefact_rows(discussion)
    if not rows:
        ASCIIColors.warning("No artefacts to manage in this discussion.")
        return False

    loaded_titles = {str(r.get("title")) for r in rows if _is_loaded(r)}
    loaded_count = len(loaded_titles)

    menu = Menu(
        f"Select files to LOAD — {loaded_count}/{len(rows)} currently loaded "
        f"(checked = loaded; uncheck to unload)",
        mode="checkbox",
        enable_filtering=True,
    )
    for row in rows:
        title = str(row.get("title") or "")
        if not title:
            continue
        menu.add_checkbox(title, value=title, checked=title in loaded_titles)

    try:
        selected = menu.run()
    except (KeyboardInterrupt, EOFError):
        return False
    if selected is None:
        ASCIIColors.warning("Menu cancelled — no changes applied.")
        return False
    if not isinstance(selected, (list, tuple, set)):
        selected = [selected]
    selected_titles = {str(v) for v in selected}

    # Apply the diff: load newly-checked, unload newly-unchecked.
    changes = 0
    for row in rows:
        title = str(row.get("title") or "")
        if not title:
            continue
        was_loaded = title in loaded_titles
        want_loaded = title in selected_titles
        if want_loaded == was_loaded:
            continue
        try:
            discussion.artefacts.set_visibility(
                title, "full" if want_loaded else "tree_unlockable"
            )
            changes += 1
        except Exception as exc:  # noqa: BLE001 — report per-file failures
            action = "load" if want_loaded else "unload"
            ASCIIColors.error(f"Failed to {action} '{title}': {exc}")

    ASCIIColors.success(f"Applied {changes} change(s).")
    return changes > 0
def render_loaded_summary(rows: List[Dict[str, Any]]) -> None:
    """Print how many artefacts are loaded fully out of the total."""
    total = len(rows)
    loaded = sum(1 for r in rows if r.get("is_loaded"))
    # Plain print: guaranteed visible regardless of ASCIIColors state.
    print(
        f"\nArtefact files loaded fully: {loaded} / {total}"
        f"  ({total - loaded} not loaded)"
    )


def _apply_artefact_state(discussion: Any, rows: List[Dict[str, Any]],
                          selected_titles: set) -> int:
    """Load/unload artefacts to match ``selected_titles``; return change count.

    Uses ``activate``/``deactivate`` by title so the direction is explicit
    (``toggle`` would flip an already-correct state if called twice).
    """
    changes = 0
    for row in rows:
        title = str(row.get("title", ""))
        if not title:
            continue
        was_loaded = bool(row.get("is_loaded"))
        want_loaded = title in selected_titles
        if want_loaded == was_loaded:
            continue
        try:
            if want_loaded:
                discussion.artefacts.activate(title)
            else:
                discussion.artefacts.deactivate(title)
            changes += 1
        except Exception as exc:  # noqa: BLE001 — report per-file failures
            verb = "load" if want_loaded else "unload"
            ASCIIColors.error(f"Failed to {verb} '{title}': {exc}")
    return changes


def manage_artefacts_interactive(discussion: Any) -> bool:
    """Load/unload artefact files via a checkbox menu.

    Returns ``True`` when any artefact state changed (so the caller knows to
    re-render the context decomposition), ``False`` otherwise.
    """
    rows = _artefact_rows(discussion)
    if not rows:
        ASCIIColors.warning("No artefacts to manage in this discussion.")
        return False

    loaded_titles = {str(r.get("title")) for r in rows if r.get("is_loaded")}
    total, loaded = len(rows), len(loaded_titles)

    menu = Menu(
        f"Select files to LOAD (checked=loaded) — {loaded}/{total} loaded",
        mode="checkbox",
        enable_filtering=True,
    )
    for row in rows:
        title = str(row.get("title", ""))
        if not title:
            continue
        menu.add_checkbox(title, value=title, checked=title in loaded_titles)

    try:
        selected = menu.run()
    except (KeyboardInterrupt, EOFError):
        ASCIIColors.warning("Menu cancelled — no changes applied.")
        return False

    if selected is None:
        ASCIIColors.warning("Menu cancelled — no changes applied.")
        return False
    if not isinstance(selected, (list, tuple, set)):
        selected = [selected]
    selected_titles = {str(v) for v in selected}

    changes = _apply_artefact_state(discussion, rows, selected_titles)
    if changes:
        ASCIIColors.success(f"Applied {changes} change(s).")
    else:
        ASCIIColors.info("No changes.")
    return changes > 0


# ────────────────────────────────────────────────────────────────────────────
# Step 4 — load and render the context decomposition
# ────────────────────────────────────────────────────────────────────────────

def render_context_status(title: str, status: Dict[str, Any]) -> None:
    """Render a ``get_context_status()`` dictionary as a readable report."""
    ASCIIColors.cyan(f"\n{'=' * 66}\n{title}\n{'=' * 66}")

    total = status.get("current_tokens", 0)
    max_ctx = status.get("max_tokens", 0)
    percent = status.get("percent", 0.0)
    model = status.get("model")

    ASCIIColors.info(f"Model   : {model}")
    ASCIIColors.info(f"Context : {total}/{max_ctx} tokens  ({percent}%)")

    zones = status.get("zones", {})
    if zones:
        ASCIIColors.info("\nZones (largest first):")
        for name, zone in sorted(
            zones.items(), key=lambda kv: kv[1].get("tokens", 0), reverse=True
        ):
            zone_tokens = zone.get("tokens", 0)
            share = (zone_tokens / total * 100) if total else 0.0
            print(f"  {name:<22} {zone_tokens:>7} tokens  ({share:5.1f}%)")

            sub = zone.get("breakdown")
            if isinstance(sub, dict):
                ordered = sorted(
                    ((k, v) for k, v in sub.items() if isinstance(v, dict)),
                    key=lambda kv: kv[1].get("tokens", 0),
                    reverse=True,
                )
                for sub_name, sub_val in ordered:
                    sub_tokens = sub_val.get("tokens", 0)
                    if sub_tokens:
                        print(f"      |- {sub_name:<18} {sub_tokens:>6} tokens")

    breakdown = status.get("breakdown", {})
    if breakdown:
        ASCIIColors.info("\nConsolidated breakdown:")
        for category, value in breakdown.items():
            print(f"  {category:<22} {value:>7} tokens")

    images = status.get("images", {})
    if images.get("total_images"):
        ASCIIColors.info(
            f"\nImages: {images.get('total_images')} total, "
            f"{images.get('total_image_tokens')} tokens"
        )


# ────────────────────────────────────────────────────────────────────────────
# Step 5 — load, render, and interact
# ────────────────────────────────────────────────────────────────────────────

def _render_discussion(discussion: Any, discussion_id: str) -> None:
    """Render the context decomposition + loaded-files summary."""
    status = discussion.get_context_status()
    render_context_status(f"Context — discussion {str(discussion_id)[:12]}…", status)
    render_loaded_summary(_artefact_rows(discussion))


def load_and_show(manager: LollmsDataManager, discussion_id: str, client: Any) -> int:
    """Load the chosen discussion, show its context, allow load/unload, close it."""
    discussion = manager.get_discussion(client, discussion_id)
    if discussion is None:
        ASCIIColors.error(f"Could not load discussion {discussion_id}.")
        return 1

    try:
        while True:
            _render_discussion(discussion, discussion_id)

            choice = Menu("Actions", mode="return")
            choice.add_choice("Manage artefact files (load/unload)", value="manage")
            choice.add_choice("Refresh report", value="refresh")
            choice.add_choice("Quit", value="quit")
            try:
                action = choice.run()
            except (KeyboardInterrupt, EOFError):
                break

            if action == "manage":
                if manage_artefacts_interactive(discussion):
                    continue  # re-render with updated token attribution
                continue
            break
        return 0
    finally:
        try:
            discussion.close()
        except Exception:
            pass


# ────────────────────────────────────────────────────────────────────────────
# Main
# ────────────────────────────────────────────────────────────────────────────

def main(argv: Optional[List[str]] = None) -> int:
    argv = list(sys.argv if argv is None else argv)

    ASCIIColors.cyan("=" * 66)
    ASCIIColors.cyan("LollmsDiscussion — Context Inspector")
    ASCIIColors.cyan("=" * 66)

    db_path = resolve_db_path(argv)
    if db_path is None:
        return 1

    manager = open_manager(db_path)
    if manager is None:
        return 1

    discussions = list_discussions(manager)
    render_discussion_list(discussions)

    discussion_id = select_discussion(discussions)
    if discussion_id is None:
        return 1

    return load_and_show(manager, discussion_id, _build_client())


if __name__ == "__main__":
    raise SystemExit(main())
