
# lollms_discussion/_mixin_workshop.py
#
# WorkshopMixin — "discussion about a tool or a skill".
#
# PURPOSE
# -------
# Open a discussion whose SUBJECT is one LCP toolset or one SKILL.md skill:
#
#   • the toolset / skill is loaded into the discussion as FIRST-CLASS ARTEFACTS
#     (type="tool" / type="skill"), fully visible in the Active Artefacts zone,
#     so the LLM can read AND rewrite it with ordinary `<artifact>` writes;
#   • the subject is BOUND to the LLM for live testing: `chat()` mounts the
#     `toolset_staging` (tool_stage_*) or `skill_editor` (tool_edit_skill_*)
#     surface and admits the subject as a valid edit + test target;
#   • the CURRENT on-disk source of the subject is re-rendered into the system
#     prompt every round, so an edit lands in the model's context immediately.
#
# The binding is persisted in `discussion_metadata["workshop_binding"]`, so a
# session reload re-derives the turn flags without the caller repeating them.
#
# DESIGN NOTES
# ------------
# * Nothing here duplicates the staging/skill-editor machinery: this mixin only
#   (a) SEEDS artefacts from the subject folder, (b) NORMALISES the binding
#   record, (c) DERIVES the `chat()` kwargs, and (d) RENDERS the prompt region.
# * The edit surface stays the sanctioned one. Artefact writes remain available
#   for reading/small textual edits, while structural toolset writes go through
#   `tool_stage_patch`/`tool_stage_rewrite` (which enforce `ast.parse` +
#   `def tool_*`). This mirrors `toolset_staging_state.build_staged_prompt_block`
#   doctrine instead of inventing a second, unvalidated write path.

from __future__ import annotations

import json
import os
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ascii_colors import ASCIIColors, trace_exception

# ── Binding record keys (persisted in discussion_metadata) ──────────────────
WORKSHOP_METADATA_KEY = "workshop_binding"
WORKSHOP_KIND_TOOL = "tool"
WORKSHOP_KIND_SKILL = "skill"

_TOOL_ENTRYPOINT = "TOOLS.py"
_SKILL_ENTRYPOINT = "SKILL.md"
_MAX_BOUND_SOURCE_CHARS = 400_000

# Prompt-region delimiters. `apply_workshop_regions()` strips a previously
# rendered region using these exact marker lines before re-appending it, so a
# per-round rebuild is idempotent and never stacks duplicate blocks.
WORKSHOP_PROMPT_BEGIN = "=== BOUND WORKSHOP SUBJECT (ALREADY IN YOUR CONTEXT) ==="
WORKSHOP_PROMPT_END = "=== END BOUND WORKSHOP SUBJECT ==="
PROJECT_SKILLS_PROMPT_BEGIN = "=== PROJECT SKILLS (WORKSPACE-LOCAL) ==="
PROJECT_SKILLS_PROMPT_END = "=== END PROJECT SKILLS ==="

# Skill attachment conventions: `references/` holds documentation a skill links
# to, `scripts/` holds callable helpers. Both are discovered recursively so
# nested layouts work.
_REFERENCE_DIR = "references"
_SCRIPT_DIR = "scripts"
_SKILLS_ROOT_DIR = "skills"
_STAGED_SKILLS_DIR = "staged_skills"
_MAX_ATTACHMENT_BYTES = 200_000
_MAX_ATTACHMENTS = 40

# Metadata key holding the staged-handbag-skill ledger:
#   {slug: {slug, origin_folder, origin_entry, workspace, staged_folder,
#           staged_at, was_modifiable}}
STAGED_SKILLS_METADATA_KEY = "staged_skills"


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="seconds")


# ══════════════════════════════════════════════════════════════════════════
# Subject resolution (path -> folder + entry point + identity)
# ══════════════════════════════════════════════════════════════════════════
def resolve_toolset_subject(toolset_path: str | Path) -> Dict[str, Any]:
    """Resolve a toolset candidate into a workshop subject descriptor.

    Accepts a toolset FOLDER (canonical `<name>/TOOLS.py` layout), a legacy
    `<name>/<name>.py` folder, or a single-file `<name>.py` tool.

    Raises:
        FileNotFoundError: the path does not exist.
        ValueError: the path exists but exposes no resolvable tool entry point.
    """
    candidate = Path(toolset_path).expanduser().resolve()
    if not candidate.exists():
        raise FileNotFoundError(f"Toolset path does not exist: {candidate}")

    resolved = _resolve_library_entry(candidate)
    if resolved is None:
        raise ValueError(
            f"'{candidate}' is not a toolset: expected a folder containing "
            f"{_TOOL_ENTRYPOINT} (or <folder>.py), or a single .py tool file."
        )
    library_dir, entry_py = resolved

    return {
        "kind": WORKSHOP_KIND_TOOL,
        "name": _toolset_display_name(library_dir, entry_py),
        "folder": str(library_dir),
        "entry_path": str(entry_py),
        "entry_filename": entry_py.name,
        "description": _toolset_description(library_dir, entry_py),
        "source": _read_text(entry_py),
    }


def resolve_skill_subject(skill_path: str | Path) -> Dict[str, Any]:
    """Resolve a skill candidate into a workshop subject descriptor.

    Accepts a skill FOLDER containing `SKILL.md`, a direct `SKILL.md` file, or
    a skills ROOT whose immediate children are skill folders (only when that
    root holds exactly one skill — otherwise the caller must disambiguate).

    Raises:
        FileNotFoundError: the path does not exist.
        ValueError: no unambiguous `SKILL.md` could be resolved.
    """
    candidate = Path(skill_path).expanduser().resolve()
    if not candidate.exists():
        raise FileNotFoundError(f"Skill path does not exist: {candidate}")

    skill_md: Optional[Path] = None
    if candidate.is_file():
        if candidate.name != _SKILL_ENTRYPOINT:
            raise ValueError(
                f"'{candidate}' is a file but not a {_SKILL_ENTRYPOINT} — "
                f"a skill source must be named {_SKILL_ENTRYPOINT}."
            )
        skill_md = candidate
    else:
        direct = candidate / _SKILL_ENTRYPOINT
        if direct.is_file():
            skill_md = direct
        else:
            nested = sorted(
                child / _SKILL_ENTRYPOINT
                for child in candidate.iterdir()
                if child.is_dir() and (child / _SKILL_ENTRYPOINT).is_file()
            )
            if len(nested) == 1:
                skill_md = nested[0]
            elif len(nested) > 1:
                raise ValueError(
                    f"'{candidate}' holds {len(nested)} skills "
                    f"({[p.parent.name for p in nested]}); pass the skill folder "
                    f"or its {_SKILL_ENTRYPOINT} explicitly."
                )

    if skill_md is None:
        raise ValueError(
            f"'{candidate}' is not a skill: expected a {_SKILL_ENTRYPOINT} file, "
            f"a folder containing one, or a skills root holding exactly one skill."
        )

    folder = skill_md.parent
    source = _read_text(skill_md)
    frontmatter = _parse_skill_frontmatter(source)
    slug = folder.name
    title = str(frontmatter.get("name") or slug.replace("_", " ").strip().title() or slug)

    return {
        "kind": WORKSHOP_KIND_SKILL,
        "name": slug,
        "title": title,
        "folder": str(folder),
        "entry_path": str(skill_md),
        "entry_filename": skill_md.name,
        "description": str(frontmatter.get("description") or ""),
        "frontmatter": frontmatter,
        "source": source,
        "attachments": iter_skill_attachments(folder, skill_md),
    }


def iter_skill_attachments(folder: str | Path, entry_path: str | Path) -> List[Dict[str, Any]]:
    """Inventory the auxiliary files a skill ships beside its `SKILL.md`.

    Two conventions are recognised (both scanned recursively, so nested layouts
    work):

        ``references/``  documentation the skill links to (`.md`, `.txt`, …)
        ``scripts/``     callable helpers (`.py`, `.sh`, `.ps1`, `.js`, …)

    Returns a list of descriptors (relative path, absolute path, kind, size).
    ``kind`` is ``"reference"`` or ``"script"``. Files larger than
    ``_MAX_ATTACHMENT_BYTES`` are reported with ``truncated=True`` and are not
    read into the prompt, and the list is capped at ``_MAX_ATTACHMENTS``.
    """
    base = Path(folder)
    entry = Path(entry_path)
    attachments: List[Dict[str, Any]] = []

    for subdir, kind in ((_REFERENCE_DIR, "reference"), (_SCRIPT_DIR, "script")):
        root = base / subdir
        if not root.is_dir():
            continue
        try:
            candidates = sorted(p for p in root.rglob("*") if p.is_file())
        except OSError:
            continue
        for path in candidates:
            if len(attachments) >= _MAX_ATTACHMENTS:
                return attachments
            if path.resolve() == entry.resolve():
                continue
            try:
                size = path.stat().st_size
            except OSError:
                size = 0
            attachments.append(
                {
                    "kind": kind,
                    "rel_path": path.relative_to(base).as_posix(),
                    "abs_path": str(path),
                    "size_bytes": size,
                    "truncated": size > _MAX_ATTACHMENT_BYTES,
                }
            )
    return attachments


# ══════════════════════════════════════════════════════════════════════════
# Binding record: create / read / derive
# ══════════════════════════════════════════════════════════════════════════
def build_binding_record(
    subject: Dict[str, Any],
    *,
    editable: bool = True,
    autostage: bool = True,
) -> Dict[str, Any]:
    """Normalise a resolved subject into the persisted binding record."""
    return {
        "kind": subject["kind"],
        "name": subject["name"],
        "title": subject.get("title") or subject["name"],
        "folder": subject["folder"],
        "entry_path": subject["entry_path"],
        "entry_filename": subject["entry_filename"],
        "description": subject.get("description") or "",
        "editable": bool(editable),
        "autostage": bool(autostage),
        "bound_at": _utc_now(),
    }


def get_binding(discussion: Any) -> Optional[Dict[str, Any]]:
    """Return the discussion's workshop binding, or None when unbound.

    Never raises: a malformed persisted record is treated as "unbound" so a
    corrupt metadata blob can never break a chat turn.
    """
    metadata = getattr(discussion, "metadata", None)
    if not isinstance(metadata, dict):
        try:
            metadata = dict(getattr(discussion, "metadata", None) or {})
        except Exception:
            return None
    record = metadata.get(WORKSHOP_METADATA_KEY)
    if not isinstance(record, dict):
        return None
    if record.get("kind") not in (WORKSHOP_KIND_TOOL, WORKSHOP_KIND_SKILL):
        return None
    if not record.get("folder") or not record.get("entry_path"):
        return None
    return record


def _persist_binding(discussion: Any, record: Optional[Dict[str, Any]]) -> None:
    """Write (or clear) the binding record in discussion metadata.

    Delegates to the canonical `metadata` property contract on
    `LollmsDiscussion`: assigning `discussion.metadata` writes straight through
    to `_db_discussion.discussion_metadata`, touches the row (marking the JSON
    column modified and autosaving), so no duplicate SQLAlchemy bookkeeping
    belongs here.
    """
    metadata = dict(getattr(discussion, "metadata", None) or {})
    if record is None:
        metadata.pop(WORKSHOP_METADATA_KEY, None)
    else:
        metadata[WORKSHOP_METADATA_KEY] = record
    try:
        discussion.metadata = metadata
    except Exception as exc:  # noqa: BLE001 - persistence is best-effort
        ASCIIColors.warning(f"[WorkshopMixin] Failed to persist binding record: {exc}")


def binding_turn_kwargs(discussion: Any) -> Dict[str, Any]:
    """Derive the `chat()` kwargs that BIND the subject to the LLM this turn.

    Returns an empty dict when the discussion is unbound (the caller's explicit
    kwargs then apply unchanged). When bound and `editable`, returns:

        tool  -> {"enable_toolset_editing": True,
                  "toolset_editing_paths": [<toolset folder>]}
        skill -> {"enable_skill_editing": True,
                  "skill_editing_paths": [<skill folder>]}

    `editable=False` keeps the subject readable/writable as artefacts but does
    not mount the editor surface, so a "review only" discussion stays passive.
    """
    binding = get_binding(discussion)
    if not binding or not binding.get("editable", True):
        return {}
    folder = str(binding.get("folder") or "").strip()
    if not folder:
        return {}
    if binding["kind"] == WORKSHOP_KIND_TOOL:
        return {
            "enable_toolset_editing": True,
            "toolset_editing_paths": [folder],
        }
    return {
        "enable_skill_editing": True,
        "skill_editing_paths": [folder],
    }


# ══════════════════════════════════════════════════════════════════════════
# Artefact seeding / refresh
# ══════════════════════════════════════════════════════════════════════════
def seed_bound_artefacts(discussion: Any, binding: Optional[Dict[str, Any]] = None) -> List[str]:
    """Register the bound subject's source files as visible artefacts.

    Idempotent: re-running refreshes the existing records in place instead of
    stacking versions. The entry point is registered at FULL visibility so its
    source sits in the Active Artefacts zone [C]; sibling support files
    (description.yaml, README.md, helper modules) are registered at
    TREE_UNLOCKABLE so the tree shows them without inflating the prompt.

    Returns the list of artefact titles touched (empty when unbound).
    """
    binding = binding or get_binding(discussion)
    if not binding:
        return []

    from lollms_client.lollms_artefact import ArtefactType, ArtefactVisibility

    folder = Path(binding["folder"])
    entry_path = Path(binding["entry_path"])
    if not entry_path.is_file():
        ASCIIColors.warning(
            f"[WorkshopMixin] Bound subject entry point is missing on disk: {entry_path}"
        )
        return []

    is_tool = binding["kind"] == WORKSHOP_KIND_TOOL
    primary_type = ArtefactType.TOOL if is_tool else ArtefactType.SKILL
    touched: List[str] = []

    primary_title = f"{binding['name']}/{entry_path.name}"
    touched.append(
        _upsert_artefact(
            discussion,
            title=primary_title,
            atype=primary_type,
            physical_path=primary_title,
            content=_read_text(entry_path),
            visibility=ArtefactVisibility.FULL,
            language="python" if is_tool else "markdown",
            tags=["workshop", binding["kind"], "bound-subject"],
        )
    )

    for sibling in _iter_support_files(folder, entry_path):
        rel_title = f"{binding['name']}/{sibling.name}"
        touched.append(
            _upsert_artefact(
                discussion,
                title=rel_title,
                atype=ArtefactType.DOCUMENT,
                physical_path=rel_title,
                content=_read_text(sibling),
                visibility=ArtefactVisibility.TREE_UNLOCKABLE,
                language=None,
                tags=["workshop", binding["kind"], "support"],
            )
        )

    # Skill attachments: `references/` and `scripts/` ship beside SKILL.md.
    # They are registered at TREE_UNLOCKABLE (listed in the tree, loaded on
    # demand) so a skill with many references never inflates the prompt, while
    # still being readable and editable through the artefact channel.
    for attachment in iter_skill_attachments(folder, entry_path):
        rel_title = f"{binding['name']}/{attachment['rel_path']}"
        ext = Path(attachment["rel_path"]).suffix.lower()
        is_script = attachment["kind"] == "script"
        content = None if attachment["truncated"] else _read_text(Path(attachment["abs_path"]))
        touched.append(
            _upsert_artefact(
                discussion,
                title=rel_title,
                atype=ArtefactType.CODE if is_script else ArtefactType.DOCUMENT,
                physical_path=rel_title,
                content=content or "",
                visibility=ArtefactVisibility.TREE_UNLOCKABLE,
                language=_language_for_suffix(ext),
                tags=["workshop", binding["kind"], attachment["kind"]],
            )
        )

    try:
        discussion.commit()
    except Exception as exc:  # noqa: BLE001 - commit is best-effort here
        ASCIIColors.warning(f"[WorkshopMixin] Failed to commit seeded artefacts: {exc}")
    return touched


def refresh_bound_artefacts(discussion: Any) -> List[str]:
    """Re-read the bound subject from disk and update its artefacts.

    Call this after any edit performed OUTSIDE the `<artifact>` channel (for
    example after `tool_stage_patch` or `tool_edit_skill_rewrite`), so the
    artefact view matches what the editors wrote.
    """
    return seed_bound_artefacts(discussion)


def _upsert_artefact(
    discussion: Any,
    *,
    title: str,
    atype: str,
    physical_path: str,
    content: str,
    visibility: str,
    language: Optional[str],
    tags: List[str],
) -> str:
    manager = discussion.artefacts
    existing = manager.get(title)
    if existing is None:
        manager.add(
            title=title,
            artefact_type=atype,
            content=content,
            physical_path=physical_path,
            file_ext=Path(physical_path).suffix.lower() or None,
            language=language if language is not None else _default_language(atype),
            visibility=visibility,
            active=visibility in ("full", "single_round"),
            tags=tags,
            commit_message="Workshop: bound subject loaded",
        )
        return title

    manager.update(
        title=title,
        new_content=content,
        physical_path=physical_path,
        new_type=atype,
        language=language if language is not None else existing.get("language"),
        visibility=visibility,
        bump_version=False,
        tags=tags,
        commit_message="Workshop: bound subject refreshed from disk",
    )
    return title


def _default_language(atype: str) -> Optional[str]:
    """Default language hint for first-time artefact registration."""
    if atype == "tool":
        return "python"
    if atype == "skill":
        return "markdown"
    return None


_SUFFIX_LANGUAGES = {
    ".py": "python",
    ".sh": "bash",
    ".ps1": "powershell",
    ".js": "javascript",
    ".ts": "typescript",
    ".json": "json",
    ".yaml": "yaml",
    ".yml": "yaml",
    ".md": "markdown",
    ".txt": None,
    ".csv": None,
}


def _language_for_suffix(suffix: str) -> Optional[str]:
    """Map a file suffix to an artefact language hint (None when unknown)."""
    return _SUFFIX_LANGUAGES.get(suffix.lower())


# ══════════════════════════════════════════════════════════════════════════
# Prompt region
# ══════════════════════════════════════════════════════════════════════════
def build_bound_prompt_block(discussion: Any) -> str:
    """Render the WORKSHOP region injected into the per-round system prompt.

    The source is re-read from DISK every round (never from the artefact cache),
    so an edit made through `tool_stage_patch`, `tool_edit_skill_patch`, or an
    `<artifact>` write is visible on the very next round with no reload.

    Returns an empty string when the discussion is unbound or the subject no
    longer exists, so an unbound turn pays zero prompt cost.
    """
    binding = get_binding(discussion)
    if not binding:
        return ""

    entry_path = Path(binding["entry_path"])
    source = _read_text(entry_path)
    if source is None:
        return (
            "\n=== BOUND WORKSHOP SUBJECT (MISSING ON DISK) ===\n"
            f"The bound {binding['kind']} '{binding['name']}' no longer exists at "
            f"{entry_path}. Unbind it before continuing.\n"
            "=== END BOUND WORKSHOP SUBJECT ===\n"
        )

    if len(source) > _MAX_BOUND_SOURCE_CHARS:
        source = source[:_MAX_BOUND_SOURCE_CHARS] + (
            f"\n\n# [... source truncated at {_MAX_BOUND_SOURCE_CHARS} chars — "
            f"use the read tools for the remainder]"
        )

    kind = binding["kind"]
    name = binding["name"]
    is_tool = kind == WORKSHOP_KIND_TOOL
    fence = "python" if is_tool else "markdown"

    lines: List[str] = [
        "\n" + WORKSHOP_PROMPT_BEGIN,
        f"This discussion is ABOUT one {kind}: '{name}'.",
        f"Entry point on disk: {binding['entry_filename']} "
        f"({'folder-layout toolset' if is_tool else 'SKILL.md skill'}).",
        "The complete CURRENT source is reproduced below, straight from disk. "
        "You do NOT need to read it with a tool — it is already here.",
        "",
    ]

    if is_tool:
        lines += [
            "HOW TO MODIFY IT:",
            "  • `tool_stage_patch(patches=\"...\")` — targeted edits (one or more",
            "    Aider SEARCH/REPLACE blocks, applied atomically).",
            "  • `tool_stage_rewrite(new_source=\"...\")` — replace the whole file.",
            "  • `tool_stage_test(tool_name=\"tool_x\", arguments_json='{...}')` — run",
            "    the edited `tool_*` from the on-disk source to prove it works.",
            "FORBIDDEN writers for this file: `execute_python`, any SQL/data-query",
            "tool, `tool_write_file`, and `<artifact>` tags. Those bypass the",
            "`ast.parse` + `def tool_*` guardrails. The ONLY sanctioned writers are",
            "`tool_stage_patch` and `tool_stage_rewrite`.",
        ]
    else:
        lines += [
            "HOW TO MODIFY IT:",
            "  • `tool_edit_skill_patch(patches=\"...\")` — targeted edits",
            "    (atomic Aider SEARCH/REPLACE blocks).",
            "  • `tool_edit_skill_rewrite(new_source=\"...\")` — replace the file.",
            "  • `tool_edit_skill_test()` — validate the current draft.",
            "The skill refuses edits when it declares `modifiable: false` or",
            "`SKILL_LIBRARY_READONLY: true`. Report a refusal; never try to bypass it.",
        ]

    lines += [
        "",
        f"--- BEGIN {binding['entry_filename']} ---",
        f"```{fence}",
        source.rstrip("\n"),
        "```",
        f"--- END {binding['entry_filename']} ---",
    ]

    attachment_lines = _render_attachment_lines(binding)
    if attachment_lines:
        lines.extend(attachment_lines)

    lines.append(WORKSHOP_PROMPT_END)
    return "\n".join(lines) + "\n"


def _render_attachment_lines(binding: Dict[str, Any]) -> List[str]:
    """Render the `references/` + `scripts/` inventory for the prompt region.

    References are documentation the model should read on demand; scripts are
    callable helpers it may execute. Every line states the concrete tool to use,
    so a small model never has to guess how to reach them.
    """
    attachments = iter_skill_attachments(binding["folder"], binding["entry_path"])
    if not attachments:
        return []

    references = [a for a in attachments if a["kind"] == "reference"]
    scripts = [a for a in attachments if a["kind"] == "script"]
    name = binding["name"]
    entry_filename = binding["entry_filename"]

    lines: List[str] = ["", "ATTACHED FILES (shipped beside the subject):"]

    if references:
        lines.append("")
        lines.append("  references/ — READ ON DEMAND. These are documentation files the")
        lines.append("  subject links to. Do NOT assume their content; open the ones you need:")
        for ref in references:
            title = f"{name}/{ref['rel_path']}"
            trunc = " (large — unlock a line window)" if ref["truncated"] else ""
            lines.append(
                f"    • `{ref['rel_path']}`{trunc} — load with `<unlock_file>{title}</unlock_file>` "
                f"or `tool_read_lines(file_name=\"{title}\")`."
            )

    if scripts:
        lines.append("")
        lines.append("  scripts/ — CALLABLE HELPERS. Run them instead of reimplementing")
        lines.append("  their logic. Paths are relative to the skill folder:")
        for script in scripts:
            title = f"{name}/{script['rel_path']}"
            ext = Path(script["rel_path"]).suffix.lower()
            if ext == ".py":
                hint = (
                    f"run with `tool_execute_python_file(file_name=\"{title}\")`"
                    f" or import it from the workspace"
                )
            elif ext in (".sh", ".ps1"):
                hint = f"run through the shell tool using `{title}`"
            else:
                hint = f"read with `<unlock_file>{title}</unlock_file>`"
            lines.append(f"    • `{script['rel_path']}` — {hint}.")

    lines.append("")
    lines.append(
        f"  When you edit `{entry_filename}`, keep these relative links valid: a"
    )
    lines.append(
        "  reference you rename or delete must be removed from the body in the SAME"
    )
    lines.append("  edit, and new attachments must live under references/ or scripts/.")
    return lines


# ══════════════════════════════════════════════════════════════════════════
# Staged handbag skills (copy in -> edit -> commit back -> remove copy)
# ══════════════════════════════════════════════════════════════════════════
def staged_skills_root(discussion: Any) -> Optional[Path]:
    """Return `<workspace>/staged_skills`, creating it on first use."""
    workspace = getattr(discussion, "workspace_data_path", None) or getattr(
        discussion, "workspace_path", None
    )
    if not workspace:
        return None
    root = Path(workspace) / _STAGED_SKILLS_DIR
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    return root


def _staged_ledger(discussion: Any) -> Dict[str, Dict[str, Any]]:
    """Read the staged-skill ledger from discussion metadata (never raises)."""
    metadata = getattr(discussion, "metadata", None) or {}
    ledger = metadata.get(STAGED_SKILLS_METADATA_KEY)
    return dict(ledger) if isinstance(ledger, dict) else {}


def _write_staged_ledger(discussion: Any, ledger: Dict[str, Dict[str, Any]]) -> None:
    """Persist the staged-skill ledger via the canonical metadata setter."""
    metadata = dict(getattr(discussion, "metadata", None) or {})
    if ledger:
        metadata[STAGED_SKILLS_METADATA_KEY] = ledger
    else:
        metadata.pop(STAGED_SKILLS_METADATA_KEY, None)
    try:
        discussion.metadata = metadata
    except Exception as exc:  # noqa: BLE001 - persistence is best-effort
        ASCIIColors.warning(f"[WorkshopMixin] Failed to persist staged-skill ledger: {exc}")


def _copy_skill_tree(source: Path, destination: Path) -> None:
    """Copy a skill folder, replacing any previous staged copy.

    A skill folder is small by construction (SKILL.md + references/ + scripts/)
    so a full copy is both cheap and the safest guarantee that the staged tree
    is a faithful, independent snapshot — an edit to the copy can never reach
    the handbag until `commit_staged_skill()` is called.
    """
    import shutil

    if destination.exists():
        shutil.rmtree(destination)
    destination.parent.mkdir(parents=True, exist_ok=True)
    shutil.copytree(source, destination)


def _markdown_allows_write(skill_md: Path) -> bool:
    """True when `SKILL.md` declares `modifiable: true`.

    Staging is a WRITE workflow (the copy is edited, then committed back), so a
    skill that refuses in-place writes is not stageable unless the caller
    explicitly forces it.
    """
    frontmatter = _parse_skill_frontmatter(_read_text(skill_md) or "")
    return frontmatter.get("modifiable") in (True, "true", "yes", 1, "1", "on")


def stage_handbag_skill(
    discussion: Any,
    skill_ref: str | Path,
    *,
    handbag: Any = None,
    force: bool = False,
) -> Dict[str, Any]:
    """Copy one handbag skill into `<workspace>/staged_skills/<slug>/`.

    `skill_ref` may be:
        • a skill folder (containing `SKILL.md`),
        • a `SKILL.md` file,
        • a skill TITLE, resolved against `handbag.builtin_skills`.

    The whole folder is copied — `SKILL.md`, `references/`, `scripts/`, and any
    other file — so the staged copy is a complete, independent snapshot the
    agent can edit. `commit_staged_skill()` copies it back; the staged folder is
    removed afterwards.

    Raises:
        RuntimeError: the discussion has no workspace.
        FileNotFoundError: the skill could not be resolved.
        PermissionError: the source skill is read-only and `force` is False.
    """
    root = staged_skills_root(discussion)
    if root is None:
        raise RuntimeError(
            "This discussion has no workspace; handbag skills cannot be staged. "
            "Pass workspace_path to LollmsDiscussion.create_new()."
        )

    origin_entry = _resolve_handbag_skill_entry(skill_ref, handbag)
    origin_folder = origin_entry.parent
    slug = origin_folder.name

    was_modifiable = _markdown_allows_write(origin_entry)
    if not was_modifiable and not force:
        raise PermissionError(
            f"Skill '{slug}' declares `modifiable: false` (or omits the key), so it "
            f"does not tolerate in-place modification. Staging is a write workflow: "
            f"pass force=True to stage a writable copy anyway, or edit the skill's "
            f"frontmatter at its source."
        )

    staged_folder = root / slug
    _copy_skill_tree(origin_folder, staged_folder)

    # A staged copy exists to be edited: grant write access in the COPY only.
    # The origin keeps its declared contract untouched until commit time.
    if not was_modifiable:
        _grant_staged_write_access(staged_folder / _SKILL_ENTRYPOINT)

    record = {
        "slug": slug,
        "origin_folder": str(origin_folder),
        "origin_entry": str(origin_entry),
        "staged_folder": str(staged_folder),
        "staged_at": _utc_now(),
        "was_modifiable": was_modifiable,
        "handbag": str(getattr(handbag, "path", "") or ""),
    }
    ledger = _staged_ledger(discussion)
    ledger[slug] = record
    _write_staged_ledger(discussion, ledger)

    _reload_project_skills(discussion)
    ASCIIColors.success(
        f"[WorkshopMixin] Staged handbag skill '{slug}' -> {staged_folder}"
        + ("" if was_modifiable else " (forced; origin is read-only)")
    )
    return record


def _grant_staged_write_access(skill_md: Path) -> None:
    """Set `modifiable: true` in a staged SKILL.md copy (copy only)."""
    source = _read_text(skill_md)
    if source is None:
        return
    if re.search(r"(?m)^modifiable\s*:", source):
        updated = re.sub(r"(?m)^modifiable\s*:.*$", "modifiable: true", source, count=1)
    else:
        updated = re.sub(
            r"(?m)^(---\r?\n)(.*?)(\r?\n---)",
            lambda m: f"{m.group(1)}{m.group(2)}\nmodifiable: true{m.group(3)}",
            source,
            count=1,
            flags=re.DOTALL,
        )
    if updated != source:
        try:
            skill_md.write_text(updated, encoding="utf-8")
        except OSError as exc:
            ASCIIColors.warning(
                f"[WorkshopMixin] Could not grant write access on staged copy: {exc}"
            )


def _resolve_handbag_skill_entry(skill_ref: str | Path, handbag: Any = None) -> Path:
    """Resolve a skill reference to its `SKILL.md` path."""
    candidate = Path(skill_ref).expanduser()

    if candidate.exists():
        resolved = candidate.resolve()
        if resolved.is_file():
            if resolved.name != _SKILL_ENTRYPOINT:
                raise FileNotFoundError(
                    f"'{resolved}' is a file but not a {_SKILL_ENTRYPOINT}."
                )
            return resolved
        entry = resolved / _SKILL_ENTRYPOINT
        if entry.is_file():
            return entry
        nested = sorted(
            child / _SKILL_ENTRYPOINT
            for child in resolved.iterdir()
            if child.is_dir() and (child / _SKILL_ENTRYPOINT).is_file()
        )
        if len(nested) == 1:
            return nested[0]
        if len(nested) > 1:
            raise FileNotFoundError(
                f"'{resolved}' holds {len(nested)} skills; pass one skill folder explicitly."
            )

    if handbag is not None:
        builtin = getattr(handbag, "builtin_skills", None) or {}
        target = re.sub(r"[^a-z0-9]+", " ", str(skill_ref).strip().lower()).strip()

        def _norm(text: str) -> str:
            return re.sub(r"[^a-z0-9]+", " ", text.lower()).strip()

        # 1. Exact normalised title match.
        for title, path in builtin.items():
            if _norm(title) == target:
                return Path(path)
        # 2. Exact normalised SLUG (folder name) match — the discussion prompts
        #    refer to staged skills by slug, so this is the common path.
        for _title, path in builtin.items():
            if _norm(Path(path).parent.name) == target:
                return Path(path)
        # 3. Substring fallback on either title or slug.
        for title, path in builtin.items():
            if target and (target in _norm(title) or target in _norm(Path(path).parent.name)):
                return Path(path)

    raise FileNotFoundError(
        f"Could not resolve handbag skill '{skill_ref}'. Pass a skill folder, a "
        f"{_SKILL_ENTRYPOINT} file, or a title present in handbag.builtin_skills."
    )


def commit_staged_skill(discussion: Any, slug: str) -> Dict[str, Any]:
    """Copy a staged skill back over its origin, then DELETE the staged copy.

    The commit is a full folder replacement (`references/` and `scripts/`
    included), so the handbag ends up byte-identical to what the agent authored.
    Deleting the copy afterwards is what makes staging a clean round-trip: no
    divergent second copy survives to be mistaken for the truth.
    """
    ledger = _staged_ledger(discussion)
    record = ledger.get(slug)
    if not record:
        raise KeyError(f"No staged skill named '{slug}'.")

    staged_folder = Path(record["staged_folder"])
    origin_folder = Path(record["origin_folder"])
    if not staged_folder.is_dir():
        raise FileNotFoundError(
            f"Staged copy for '{slug}' is missing at {staged_folder}; discard the record."
        )

    _copy_skill_tree(staged_folder, origin_folder)

    ledger.pop(slug, None)
    _write_staged_ledger(discussion, ledger)
    _reload_project_skills(discussion)

    try:
        import shutil

        shutil.rmtree(staged_folder)
    except OSError as exc:
        ASCIIColors.warning(
            f"[WorkshopMixin] Committed '{slug}' but could not remove the staged copy: {exc}"
        )

    ASCIIColors.success(
        f"[WorkshopMixin] Committed staged skill '{slug}' back to {origin_folder} "
        f"and removed the staged copy."
    )
    return {"slug": slug, "origin_folder": str(origin_folder), "removed": not staged_folder.exists()}


def discard_staged_skill(discussion: Any, slug: str) -> bool:
    """Delete a staged copy without touching the origin. True when removed."""
    ledger = _staged_ledger(discussion)
    record = ledger.get(slug)
    if not record:
        return False
    staged_folder = Path(record["staged_folder"])
    if staged_folder.is_dir():
        try:
            import shutil

            shutil.rmtree(staged_folder)
        except OSError as exc:
            ASCIIColors.warning(f"[WorkshopMixin] Could not remove staged copy: {exc}")
            return False
    ledger.pop(slug, None)
    _write_staged_ledger(discussion, ledger)
    _reload_project_skills(discussion)
    ASCIIColors.info(f"[WorkshopMixin] Discarded staged skill '{slug}'.")
    return True


def list_staged_skills(discussion: Any) -> List[Dict[str, Any]]:
    """Describe every staged skill, flagging drifted records as `missing`."""
    described: List[Dict[str, Any]] = []
    for slug, record in sorted(_staged_ledger(discussion).items()):
        staged_folder = Path(record.get("staged_folder") or "")
        described.append(
            {
                "slug": slug,
                "origin_folder": record.get("origin_folder"),
                "staged_folder": record.get("staged_folder"),
                "staged_at": record.get("staged_at"),
                "was_modifiable": record.get("was_modifiable"),
                "missing": not staged_folder.is_dir(),
            }
        )
    return described


def _reload_project_skills(discussion: Any) -> None:
    """Reload the project-skills index after a staging operation."""
    manager = getattr(discussion, "_project_skills_manager", None)
    if manager is not None:
        try:
            manager.reload()
        except Exception as exc:  # noqa: BLE001 - staging must not break a turn
            trace_exception(exc)
    try:
        object.__setattr__(
            discussion, "_workshop_disk_signature", workshop_disk_signature(discussion)
        )
    except Exception:
        pass


# ══════════════════════════════════════════════════════════════════════════
# Autoload (the one-call "make this subject usable" entry points)
# ══════════════════════════════════════════════════════════════════════════
def autoload_toolset(
    discussion: Any,
    toolset_ref: str | Path,
    *,
    editable: bool = True,
) -> Dict[str, Any]:
    """Bind a toolset AND return everything needed to call it this turn.

    One call does what used to take three: it binds the toolset as the
    discussion's subject (so its source is in the prompt and re-read every
    round) and returns the exact `chat()` arguments that make its tools
    callable.

    Returns the binding record augmented with:

        ``tool_paths``     list to pass as ``chat(tools=[...])`` — mounting the
                           library so the toolset's ``tool_*`` functions are
                           admitted to the registry;
        ``staging_paths``  folders for ``enable_toolset_editing`` (editable only);
        ``entry_path``     the ``TOOLS.py`` (or single-file tool) to inspect.
    """
    record = dict(discussion.bind_toolset(toolset_ref, editable=editable))
    record["tool_paths"] = [record["entry_path"]]
    record["staging_paths"] = [record["folder"]] if editable else []
    return record


def autoload_skill(
    discussion: Any,
    skill_ref: str | Path,
    *,
    handbag: Any = None,
    editable: bool = True,
    visible: bool = True,
    force: bool = False,
) -> Dict[str, Any]:
    """Make a skill usable in one call.

    A skill that lives INSIDE the workspace is bound in place. A skill that
    belongs to a HANDBAAG is staged first (the handbag is read-only), so the
    work happens on a copy that can be committed back afterwards.

    `visible=True` promotes the skill so its full content is rendered in the
    ACTIVE SKILLS region of the prompt — that is what "loaded as usable" means
    for a skill: the model can follow it without a `tool_load_skill` round-trip.

    Returns the binding record plus:

        ``staged``        True when a handbag copy was created (commit required);
        ``skill_title``   the title to pass to `tool_load_skill` / CRUD tools;
        ``staging_paths`` folders for ``enable_skill_editing`` (editable only).
    """
    staged = False
    origin_entry = _resolve_handbag_skill_entry(skill_ref, handbag)
    origin_folder = origin_entry.parent

    workspace_root = project_skills_root(discussion)
    in_workspace = False
    if workspace_root is not None:
        try:
            origin_folder.resolve().relative_to(workspace_root.resolve())
            in_workspace = True
        except ValueError:
            in_workspace = False

    # A handbag skill (or any skill outside the workspace) is copied in first:
    # the origin must never be edited in place.
    if not in_workspace:
        stage_handbag_skill(discussion, origin_folder, handbag=handbag, force=force)
        staged = True
        target_folder = staged_skills_root(discussion) / origin_folder.name
    else:
        target_folder = origin_folder

    record = dict(discussion.bind_skill(target_folder, editable=editable))

    manager = get_project_skills_manager(discussion)
    skill_title = record.get("title") or record.get("name")
    if manager is not None and visible and skill_title:
        try:
            promoted = manager.set_skill_visibility(skill_title, "visible")
            if promoted is not None:
                skill_title = promoted.title
        except Exception as exc:  # noqa: BLE001 - visibility is best-effort
            ASCIIColors.warning(
                f"[WorkshopMixin] Could not promote skill '{skill_title}' to visible: {exc}"
            )

    record["staged"] = staged
    record["skill_title"] = skill_title
    record["staging_paths"] = [str(target_folder)] if editable else []
    return record


# ══════════════════════════════════════════════════════════════════════════
# Project skills (skills living in the discussion workspace)
# ══════════════════════════════════════════════════════════════════════════
def project_skills_root(discussion: Any) -> Optional[Path]:
    """Return `<workspace>/skills`, creating it on first use.

    Returns None when the discussion has no workspace (nothing to project into).
    """
    workspace = getattr(discussion, "workspace_data_path", None) or getattr(
        discussion, "workspace_path", None
    )
    if not workspace:
        return None
    root = Path(workspace) / _SKILLS_ROOT_DIR
    try:
        root.mkdir(parents=True, exist_ok=True)
    except OSError:
        return None
    return root


def get_project_skills_manager(discussion: Any):
    """Lazily build (and cache) a `SkillsManager` over the workspace skills root.

    Cached on the discussion so the scan cost is paid once. New skills are
    written into the same root (`skills_output_path`), keeping the project
    self-contained: the workspace IS the skill library.
    """
    manager = getattr(discussion, "_project_skills_manager", None)
    if manager is not None:
        return manager

    root = project_skills_root(discussion)
    if root is None:
        return None

    from lollms_client.lollms_personality.skills_manager import SkillsManager

    # Staged handbag copies are scanned as project skills too: once staged, a
    # handbag skill behaves exactly like a workspace-local one (CRUD + prompt
    # refresh), which is the whole point of copying it in.
    scan_dirs: List[Path] = [root]
    staged = staged_skills_root(discussion)
    if staged is not None and staged != root:
        scan_dirs.append(staged)

    # `mode="mixed"` is required, not cosmetic: every other mode HARD-CLAMPS a
    # skill to the mode's tier, so a project skill could never be promoted to
    # `visible` (which is what makes its content render in the ACTIVE SKILLS
    # region — see `autoload_skill(visible=True)`). Mixed honours each skill's
    # own `visibility:` frontmatter, which is exactly the per-skill opt-in a
    # workspace library needs.
    manager = SkillsManager(
        skills_dirs=scan_dirs,
        mode="mixed",
        skills_output_path=root,
    )
    object.__setattr__(discussion, "_project_skills_manager", manager)
    ASCIIColors.info(
        f"[WorkshopMixin] Project skills manager ready over {scan_dirs} "
        f"({len(manager.get_unique_skills())} skill(s))."
    )
    return manager


def discover_project_skills(discussion: Any) -> List[Dict[str, Any]]:
    """Describe every project skill, including its attachment inventory."""
    manager = get_project_skills_manager(discussion)
    if manager is None:
        return []

    described: List[Dict[str, Any]] = []
    for skill in manager.get_unique_skills():
        entry = skill.file_path
        folder = skill.source_dir or (entry.parent if entry else None)
        attachments = iter_skill_attachments(folder, entry) if folder and entry else []
        described.append(
            {
                "title": skill.title,
                "slug": folder.name if folder else skill.title,
                "description": skill.description,
                "category": skill.category,
                "visibility": skill.visibility,
                "modifiable": skill.modifiable,
                "folder": str(folder) if folder else None,
                "entry_path": str(entry) if entry else None,
                "references": [a["rel_path"] for a in attachments if a["kind"] == "reference"],
                "scripts": [a["rel_path"] for a in attachments if a["kind"] == "script"],
            }
        )
    return described


def project_skills_prompt_block(discussion: Any) -> str:
    """Render the `=== PROJECT SKILLS ===` region for the system prompt.

    Lists workspace-local skills with their attachments so the model knows what
    exists in the project, which ones it may rewrite, and which helper scripts
    it can call. Returns an empty string when the project holds no skills.
    """
    skills = discover_project_skills(discussion)
    if not skills:
        return ""

    lines: List[str] = [
        "\n" + PROJECT_SKILLS_PROMPT_BEGIN,
        f"This workspace holds {len(skills)} skill(s) under `{_SKILLS_ROOT_DIR}/`.",
        "Each one is authorable content — edit it in place when the task is about",
        "that skill. Content is REPRODUCED IN THIS PROMPT, straight from disk,",
        "so a saved edit is visible on the next round without reloading.",
        "",
    ]

    for skill in skills:
        access = "read/write" if skill["modifiable"] else "READ-ONLY (modifiable: false)"
        cat = f" [{skill['category']}]" if skill["category"] else ""
        lines.append(f"• **{skill['title']}**{cat} — {access}")
        if skill["description"]:
            lines.append(f"    {skill['description']}")
        if skill["entry_path"]:
            lines.append(f"    source: `{skill['slug']}/{_SKILL_ENTRYPOINT}`")
        if skill["references"]:
            lines.append(f"    references: {', '.join(f'`{r}`' for r in skill['references'])}")
        if skill["scripts"]:
            lines.append(f"    scripts: {', '.join(f'`{s}`' for s in skill['scripts'])}")
        lines.append("")

    staged = list_staged_skills(discussion)
    if staged:
        lines.append("STAGED FROM THE HANDBAG (temporary copies — this workspace only):")
        for record in staged:
            drift = "  ⚠️ COPY IS MISSING ON DISK" if record["missing"] else ""
            origin_note = "" if record["was_modifiable"] else "  (origin was read-only; write access granted to the copy only)"
            lines.append(f"• **{record['slug']}** ← `{record['origin_folder']}`{origin_note}{drift}")
        lines += [
            "",
            "When the staged work is finished you MUST close the round-trip:",
            "  • `commit_staged_skill(slug)` — copy the folder back to the handbag",
            "    (references/ and scripts/ included) and DELETE the staged copy.",
            "  • `discard_staged_skill(slug)` — drop the copy, leave the handbag untouched.",
            "Never report a handbag skill as updated until `commit_staged_skill` has run:",
            "editing the copy alone changes nothing in the handbag.",
            "",
        ]

    lines += [
        "HOW TO CHANGE A PROJECT SKILL:",
        "  • `tool_update_skill(title=..., content=...)` — full rewrite (keeps",
        "    frontmatter, refuses a read-only skill).",
        "  • `tool_append_to_skill(title=..., content=...)` — append a section.",
        "  • `tool_create_skill(title=..., content=..., description=...)` — new skill.",
        "  • `tool_remove_skill(title=...)` — delete a read/write skill.",
        "  To edit a linked reference or script, unlock it and write it back with an",
        "  `<artifact>` tag; keep every relative link in the body consistent.",
        PROJECT_SKILLS_PROMPT_END,
    ]
    return "\n".join(lines) + "\n"


# ══════════════════════════════════════════════════════════════════════════
# Change detection (auto-refresh on modification)
# ══════════════════════════════════════════════════════════════════════════
def workshop_disk_signature(discussion: Any) -> str:
    """Fingerprint every file whose content reaches the prompt.

    Covers the bound subject's entry point plus, for skills, its `references/`
    and `scripts/` files; and EVERY project skill entry point with its
    attachments. Any editor — an `<artifact>` write, `tool_update_skill`,
    `tool_stage_patch`, or an out-of-band file save — changes at least one
    mtime/size, so the signature changes and the caller knows to refresh.
    """
    parts: List[str] = []

    def _stamp(path: Optional[str | Path]) -> None:
        if not path:
            return
        try:
            stat = Path(path).stat()
        except OSError:
            parts.append(f"{path}:missing")
            return
        parts.append(f"{path}:{stat.st_mtime_ns}:{stat.st_size}")

    binding = get_binding(discussion)
    if binding:
        _stamp(binding.get("entry_path"))
        if binding.get("kind") == WORKSHOP_KIND_SKILL:
            mirror_root = _bound_mirror_root(discussion, binding)
            for attachment in iter_skill_attachments(binding["folder"], binding["entry_path"]):
                _stamp(attachment["abs_path"])
                # The workspace MIRROR of an attachment is the surface an
                # `<artifact>` write targets (`physical_path` is
                # `<name>/references/...`). Tracking it too is what makes a
                # mirror edit observable; the origin stays the source of truth
                # and the divergence is reported in `refresh_workshop_state`.
                if mirror_root is not None:
                    _stamp(mirror_root / attachment["rel_path"])

    for skill in discover_project_skills(discussion):
        _stamp(skill.get("entry_path"))
        folder = skill.get("folder")
        entry = skill.get("entry_path")
        if folder and entry:
            for attachment in iter_skill_attachments(folder, entry):
                _stamp(attachment["abs_path"])

    return "|".join(parts)


def _bound_mirror_root(discussion: Any, binding: Dict[str, Any]) -> Optional[Path]:
    """Workspace folder mirroring a bound subject's files (`<ws>/<name>`)."""
    workspace = getattr(discussion, "workspace_data_path", None) or getattr(
        discussion, "workspace_path", None
    )
    if not workspace or not binding.get("name"):
        return None
    return Path(workspace) / str(binding["name"])


def _report_bound_mirror_divergence(discussion: Any, binding: Dict[str, Any]) -> List[str]:
    """Name attachments whose workspace mirror differs from the origin file.

    The origin folder is authoritative for a bound subject. A mirror edit (an
    `<artifact>` write to `<name>/references/...`) is therefore NOT automatically
    pushed back — silently overwriting a handbag would be far worse than
    reporting it. The caller is told exactly how to adopt such an edit: stage the
    skill, edit the copy, then commit.
    """
    if binding.get("kind") != WORKSHOP_KIND_SKILL:
        return []
    mirror_root = _bound_mirror_root(discussion, binding)
    if mirror_root is None or not mirror_root.is_dir():
        return []

    diverged: List[str] = []
    for attachment in iter_skill_attachments(binding["folder"], binding["entry_path"]):
        mirror = mirror_root / attachment["rel_path"]
        origin = Path(attachment["abs_path"])
        if not mirror.is_file() or not origin.is_file():
            continue
        if attachment["truncated"]:
            continue
        if _read_text(mirror) != _read_text(origin):
            diverged.append(attachment["rel_path"])
    return diverged


def refresh_workshop_state(discussion: Any) -> bool:
    """Reload the skills index when the on-disk sources changed.

    Returns True when a refresh actually happened, so `chat()` knows it must
    re-render the prompt regions for this round. Cheap when nothing changed:
    one stat() per tracked file.
    """
    signature = workshop_disk_signature(discussion)
    previous = getattr(discussion, "_workshop_disk_signature", None)
    if previous == signature:
        return False

    object.__setattr__(discussion, "_workshop_disk_signature", signature)
    if previous is None:
        # First observation of this turn: the prompt is about to be built from
        # disk anyway, so no action is required.
        return False

    manager = getattr(discussion, "_project_skills_manager", None)
    if manager is not None:
        try:
            manager.reload()
        except Exception as exc:  # noqa: BLE001 - refresh must never break a turn
            trace_exception(exc)
            ASCIIColors.warning(f"[WorkshopMixin] Project skills reload failed: {exc}")

    try:
        seed_bound_artefacts(discussion)
    except Exception as exc:  # noqa: BLE001 - best-effort artefact resync
        trace_exception(exc)

    binding = get_binding(discussion)
    if binding:
        diverged = _report_bound_mirror_divergence(discussion, binding)
        if diverged:
            ASCIIColors.warning(
                f"[WorkshopMixin] Workspace mirror of '{binding['name']}' diverges from the "
                f"origin for: {diverged}. The ORIGIN is authoritative and the artefacts were "
                f"re-synced from it. To adopt a mirror edit, stage the skill "
                f"(stage_handbag_skill), edit the copy, then commit_staged_skill(slug)."
            )

    ASCIIColors.info(
        "[WorkshopMixin] Subject/skills changed on disk - prompt and artefacts refreshed."
    )
    return True


# ══════════════════════════════════════════════════════════════════════════
# Prompt-region composition
# ══════════════════════════════════════════════════════════════════════════
def _strip_region(text: str, begin_marker: str, end_marker: str) -> str:
    """Remove one previously rendered prompt region (marker-delimited)."""
    if begin_marker not in text:
        return text
    pattern = re.compile(
        r"\n?" + re.escape(begin_marker) + r".*?" + re.escape(end_marker) + r"\n?",
        re.DOTALL,
    )
    return pattern.sub("\n", text)


def apply_workshop_regions(base_prompt: str, discussion: Any) -> str:
    """Strip and re-append every workshop-owned prompt region.

    Idempotent by construction: the previous regions are removed by their exact
    delimiter lines before the fresh ones are appended. `chat()` calls this once
    before the round loop and again whenever `refresh_workshop_state()` reports
    a disk change, so a mid-turn edit reaches the model on the next round.
    """
    prompt = base_prompt or ""
    prompt = _strip_region(prompt, WORKSHOP_PROMPT_BEGIN, WORKSHOP_PROMPT_END)
    prompt = _strip_region(prompt, PROJECT_SKILLS_PROMPT_BEGIN, PROJECT_SKILLS_PROMPT_END)

    for renderer in (build_bound_prompt_block, project_skills_prompt_block):
        try:
            block = renderer(discussion)
        except Exception as exc:  # noqa: BLE001 - never break a turn
            trace_exception(exc)
            block = ""
        if block:
            prompt += block
    return prompt


# ══════════════════════════════════════════════════════════════════════════
# Mixin
# ══════════════════════════════════════════════════════════════════════════
class WorkshopMixin:
    """Discussion-as-workshop: a conversation ABOUT one toolset or one skill.

    Public API (bound to LollmsDiscussion):

        disc.bind_toolset(path, editable=True)      -> dict
        disc.bind_skill(path, editable=True)        -> dict
        disc.unbind_workshop()                      -> bool
        disc.get_workshop_binding()                 -> dict | None
        disc.seed_workshop_artefacts()              -> list[str]
        disc.refresh_workshop_artefacts()           -> list[str]
        disc.workshop_turn_kwargs()                 -> dict
        disc.build_workshop_prompt_block()          -> str

    `chat()` consumes `workshop_turn_kwargs()` and
    `build_workshop_prompt_block()` automatically, so a bound discussion needs
    no per-turn flags from the caller.
    """

    # ── Binding ────────────────────────────────────────────────────────────
    def bind_toolset(
        self,
        toolset_path: str | Path,
        *,
        editable: bool = True,
        seed_artefacts: bool = True,
    ) -> Dict[str, Any]:
        """Bind one LCP toolset as this discussion's subject."""
        subject = resolve_toolset_subject(toolset_path)
        return self._bind_subject(subject, editable=editable, seed_artefacts=seed_artefacts)

    def bind_skill(
        self,
        skill_path: str | Path,
        *,
        editable: bool = True,
        seed_artefacts: bool = True,
    ) -> Dict[str, Any]:
        """Bind one SKILL.md skill as this discussion's subject."""
        subject = resolve_skill_subject(skill_path)
        return self._bind_subject(subject, editable=editable, seed_artefacts=seed_artefacts)

    def _bind_subject(
        self,
        subject: Dict[str, Any],
        *,
        editable: bool,
        seed_artefacts: bool,
    ) -> Dict[str, Any]:
        record = build_binding_record(subject, editable=editable)
        _persist_binding(self, record)
        ASCIIColors.success(
            f"[WorkshopMixin] Bound {record['kind']} '{record['name']}' "
            f"({'editable' if editable else 'read-only'}) from {record['folder']}"
        )
        if seed_artefacts:
            try:
                seed_bound_artefacts(self, record)
            except Exception as exc:  # noqa: BLE001 - seeding must not block binding
                trace_exception(exc)
                ASCIIColors.warning(
                    f"[WorkshopMixin] Artefact seeding failed for '{record['name']}': {exc}"
                )
        return record

    def unbind_workshop(self) -> bool:
        """Remove the binding. Returns True when a binding was cleared.

        The artefacts stay in the workspace (they are normal files); only the
        live-test binding and the prompt region are dropped.
        """
        if get_binding(self) is None:
            return False
        _persist_binding(self, None)
        ASCIIColors.info("[WorkshopMixin] Workshop binding cleared.")
        return True

    def get_workshop_binding(self) -> Optional[Dict[str, Any]]:
        """Return the persisted binding record, or None when unbound."""
        return get_binding(self)

    # ── Artefacts ──────────────────────────────────────────────────────────
    def seed_workshop_artefacts(self) -> List[str]:
        """(Re)load the bound subject's files as visible artefacts."""
        return seed_bound_artefacts(self)

    def refresh_workshop_artefacts(self) -> List[str]:
        """Re-sync the artefacts from disk after an out-of-band edit."""
        return refresh_bound_artefacts(self)

    # ── chat() integration ─────────────────────────────────────────────────
    def workshop_turn_kwargs(self) -> Dict[str, Any]:
        """Turn flags that bind the subject to the LLM (used by chat())."""
        return binding_turn_kwargs(self)

    def build_workshop_prompt_block(self) -> str:
        """Prompt region carrying the subject's current source (used by chat())."""
        return build_bound_prompt_block(self)

    # ── Project skills (workspace-local) ───────────────────────────────────
    def get_project_skills_manager(self):
        """The `SkillsManager` over `<workspace>/skills` (created on first call).

        The discussion owns this manager, so project skills are available in a
        plain conversation with no personality attached. `chat()` mounts its
        CRUD tools (`tool_create_skill`, `tool_update_skill`, …) automatically.
        """
        return get_project_skills_manager(self)

    def list_project_skills(self) -> List[Dict[str, Any]]:
        """Describe every project skill with its references/scripts inventory."""
        return discover_project_skills(self)

    def build_project_skills_prompt_block(self) -> str:
        """Prompt region listing workspace-local skills (used by chat())."""
        return project_skills_prompt_block(self)

    def create_project_skill(
        self,
        title: str,
        content: str,
        description: str = "",
        category: str = "",
        tags: Optional[List[str]] = None,
        visibility: str = "loadable",
    ) -> Any:
        """Create a new skill inside the workspace skills root."""
        manager = get_project_skills_manager(self)
        if manager is None:
            raise RuntimeError(
                "This discussion has no workspace, so project skills cannot be created. "
                "Pass a workspace_path to LollmsDiscussion.create_new()."
            )
        try:
            return manager.create_skill(
                title=title,
                content=content,
                description=description,
                category=category,
                tags=tags,
                visibility=visibility,
            )
        finally:
            self._after_project_skill_change()

    def update_project_skill(
        self,
        title: str,
        content: str,
        description: Optional[str] = None,
        category: Optional[str] = None,
        tags: Optional[List[str]] = None,
    ) -> Any:
        """Rewrite a project skill in place (refused when read-only)."""
        manager = get_project_skills_manager(self)
        if manager is None:
            return None
        try:
            return manager.update_skill(
                title=title,
                content=content,
                description=description,
                category=category,
                tags=tags,
            )
        finally:
            self._after_project_skill_change()

    def append_project_skill(self, title: str, content: str) -> Any:
        """Append a section to a project skill (refused when read-only)."""
        manager = get_project_skills_manager(self)
        if manager is None:
            return None
        try:
            return manager.append_to_skill(title=title, content=content)
        finally:
            self._after_project_skill_change()

    def remove_project_skill(self, title: str) -> bool:
        """Delete a project skill (refused when read-only)."""
        manager = get_project_skills_manager(self)
        if manager is None:
            return False
        try:
            return manager.remove_skill(title=title)
        finally:
            self._after_project_skill_change()

    # ── Autoload (one call makes a subject usable) ─────────────────────────
    def autoload_toolset(
        self,
        toolset_ref: str | Path,
        *,
        editable: bool = True,
    ) -> Dict[str, Any]:
        """Bind a toolset and return the `chat()` arguments that make it callable.

        ```python
        ts = disc.autoload_toolset("toolsets/csv_reader")
        disc.chat("Fix the size guard.", tools=ts["tool_paths"])
        ```
        """
        return autoload_toolset(self, toolset_ref, editable=editable)

    def autoload_skill(
        self,
        skill_ref: str | Path,
        *,
        handbag: Any = None,
        editable: bool = True,
        visible: bool = True,
        force: bool = False,
    ) -> Dict[str, Any]:
        """Make a skill usable: bind in place, or stage a handbag copy first.

        ```python
        sk = disc.autoload_skill("csv_inspector", handbag=handbag)
        ...
        if sk["staged"]:
            disc.commit_staged_skill(sk["name"])
        ```
        """
        return autoload_skill(
            self,
            skill_ref,
            handbag=handbag,
            editable=editable,
            visible=visible,
            force=force,
        )

    # ── Staged handbag skills ──────────────────────────────────────────────
    def stage_handbag_skill(
        self,
        skill_ref: str | Path,
        *,
        handbag: Any = None,
        force: bool = False,
    ) -> Dict[str, Any]:
        """Copy a handbag skill into `<workspace>/staged_skills/` for editing.

        The ENTIRE skill folder (SKILL.md + references/ + scripts/) is copied, so
        the staged tree is a complete, independent snapshot. A `modifiable: false`
        skill refuses staging (`PermissionError`) unless `force=True`; a forced
        copy is made writable in the COPY only.

        Finish with `commit_staged_skill(slug)` (copies back, then deletes the
        copy) or `discard_staged_skill(slug)` (drops the copy, origin untouched).
        """
        return stage_handbag_skill(self, skill_ref, handbag=handbag, force=force)

    def commit_staged_skill(self, slug: str) -> Dict[str, Any]:
        """Copy a staged skill back over its origin and remove the staged copy."""
        return commit_staged_skill(self, slug)

    def discard_staged_skill(self, slug: str) -> bool:
        """Delete a staged copy without touching the origin."""
        return discard_staged_skill(self, slug)

    def list_staged_skills(self) -> List[Dict[str, Any]]:
        """Describe every staged handbag skill (with a `missing` drift flag)."""
        return list_staged_skills(self)

    def get_staged_skills_root(self) -> Optional[Path]:
        """`<workspace>/staged_skills`, created on demand (None without workspace)."""
        return staged_skills_root(self)

    def refresh_workshop_state(self) -> bool:
        """Reload skills and re-sync artefacts when the sources changed on disk.

        Returns True when something changed. `chat()` calls this at every round
        head, so an edit made by ANY writer (an `<artifact>` tag, a skill-editor
        tool, the toolset staging surface, or an external save) reaches the
        model's context on the next round without a manual reload.
        """
        return refresh_workshop_state(self)

    def apply_workshop_prompt_regions(self, base_prompt: str) -> str:
        """Return `base_prompt` with the workshop regions freshly rendered."""
        return apply_workshop_regions(base_prompt, self)

    def _after_project_skill_change(self) -> None:
        """Re-snapshot the change signature after a CRUD write.

        The CRUD path already reloads the manager, so the in-memory index is
        fresh. Recomputing (not clearing) the signature keeps the next
        `refresh_workshop_state()` meaningful: it now compares against the
        POST-edit disk state, so a subsequent out-of-band edit is still
        detected. Clearing it would make the next refresh short-circuit on the
        "first observation" path and miss the reload.
        """
        try:
            object.__setattr__(
                self, "_workshop_disk_signature", workshop_disk_signature(self)
            )
        except Exception:  # noqa: BLE001 - signature bookkeeping is best-effort
            object.__setattr__(self, "_workshop_disk_signature", None)


# ══════════════════════════════════════════════════════════════════════════
# Internal helpers
# ══════════════════════════════════════════════════════════════════════════
def _resolve_library_entry(candidate: Path) -> Optional[Tuple[Path, Path]]:
    """Resolve a tool candidate to (library_dir, entry_py) via the LCP layout."""
    try:
        from lollms_client.tools_bindings.lcp.tool_layout import resolve_library

        return resolve_library(candidate)
    except Exception as exc:  # noqa: BLE001 - layout module is optional at runtime
        trace_exception(exc)
        return None


def _toolset_display_name(library_dir: Path, entry_py: Path) -> str:
    """Best-effort toolset name: description.yaml `name`, else the folder name."""
    yaml_path = library_dir / "description.yaml"
    if yaml_path.is_file():
        described = _yaml_field(yaml_path, "name")
        if described:
            return described
    if entry_py.name == _TOOL_ENTRYPOINT:
        return library_dir.name
    return entry_py.stem


def _toolset_description(library_dir: Path, entry_py: Path) -> str:
    """Best-effort toolset description from description.yaml, else the docstring."""
    yaml_path = library_dir / "description.yaml"
    if yaml_path.is_file():
        described = _yaml_field(yaml_path, "description")
        if described:
            return described
    source = _read_text(entry_py) or ""
    docstring = _module_docstring(source)
    return docstring or ""


def _yaml_field(path: Path, field: str) -> str:
    """Read one top-level scalar field from a YAML-ish description file.

    Deliberately dependency-free: `description.yaml` files in this codebase use
    flat `key: value` scalars at the top level, so a targeted line scan is both
    sufficient and avoids importing a YAML parser on the discussion hot path.
    """
    try:
        text = path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return ""
    prefix = f"{field}:"
    for raw_line in text.splitlines():
        line = raw_line.strip()
        if line.startswith(prefix):
            value = line[len(prefix):].strip().strip("'\"")
            return value
    return ""


def _module_docstring(source: str) -> str:
    """Extract a module docstring without importing the module."""
    try:
        import ast

        tree = ast.parse(source)
        doc = ast.get_docstring(tree)
        return (doc or "").strip().splitlines()[0] if doc else ""
    except Exception:
        return ""


def _parse_skill_frontmatter(source: Optional[str]) -> Dict[str, Any]:
    """Parse a SKILL.md frontmatter block from TEXT into a dict.

    `skill.parse_skill_md()` expects a *path*, not source text, so it cannot be
    used here. This parses the `---` fenced YAML block directly (with or without
    PyYAML) and returns `{}` when the document has no frontmatter.
    """
    if not source:
        return {}
    text = source.lstrip("\ufeff")
    if not text.startswith("---"):
        return {}
    match = re.match(r"^---\r?\n(.*?)\r?\n---", text, re.DOTALL)
    if not match:
        return {}
    block = match.group(1)

    try:
        import yaml

        parsed = yaml.safe_load(block)
        if isinstance(parsed, dict):
            return {str(k): v for k, v in parsed.items()}
    except Exception:
        pass

    # Dependency-free fallback: flat `key: value` scalars, plus inline lists.
    result: Dict[str, Any] = {}
    for raw_line in block.splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or ":" not in line:
            continue
        key, _, value = line.partition(":")
        key = key.strip()
        value = value.strip()
        if not key:
            continue
        if value.startswith("[") and value.endswith("]"):
            inner = value[1:-1].strip()
            result[key] = [v.strip().strip("'\"") for v in inner.split(",") if v.strip()]
        else:
            result[key] = value.strip("'\"")
    return result


def _iter_support_files(folder: Path, entry_path: Path) -> List[Path]:
    """Yield small textual sibling files worth showing in the workspace tree."""
    keep_names = {"description.yaml", "README.md", "LICENSE.md", "requirements.txt"}
    support: List[Path] = []
    try:
        for item in sorted(folder.iterdir()):
            if not item.is_file() or item.resolve() == entry_path.resolve():
                continue
            if item.name in keep_names:
                support.append(item)
    except OSError:
        return support
    return support


def _read_text(path: Path) -> Optional[str]:
    """Read a UTF-8 text file, returning None when it is missing or unreadable."""
    try:
        if not path.is_file():
            return None
        return path.read_text(encoding="utf-8", errors="ignore")
    except OSError:
        return None


__all__ = [
    "WORKSHOP_METADATA_KEY",
    "WORKSHOP_KIND_TOOL",
    "WORKSHOP_KIND_SKILL",
    "WorkshopMixin",
    "resolve_toolset_subject",
    "resolve_skill_subject",
    "build_binding_record",
    "get_binding",
    "binding_turn_kwargs",
    "seed_bound_artefacts",
    "refresh_bound_artefacts",
    "build_bound_prompt_block",
]
