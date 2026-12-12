
"""Read-only component introspection for ``LollmsPersonality``.

``describe_personality`` renders the multi-line inventory returned by
``LollmsPersonality.__repr__``; ``personality_inventory`` returns the same
data as a plain, JSON-serialisable dict for GUIs and tests.

Every probe here is deliberately READ-ONLY and cheap:

* no ``Handbag`` is instantiated (that would re-scan disk and re-open
  SafeStore bindings on every ``print()``) — handbag folders are inspected
  with plain, bounded path walks;
* no tool discovery is triggered — the already-resolved
  ``binding.discovered_tools`` snapshot is read instead, so printing never
  mutates the client or mounts extra toolsets;
* no conversation, prompt, memory or agent state is touched.

Datastores / knowledge bases are tagged with their origin (``handbag`` vs
``external``), because ``from_handbag`` merges handbag-declared sources with
caller-supplied ones into single lists — path containment is the only
remaining way to tell them apart.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Callable, Dict, List, Optional, Tuple

# --- Limits: a ``print()`` must never dump an unbounded inventory. ---------
_MAX_NAMES_PER_GROUP = 8
_MAX_LISTED_EXTRAS = 3
_MAX_DISK_SCAN = 2000

_DB_SUFFIXES = (".db", ".sqlite", ".sqlite3")
_MCP_SUFFIXES = (".yaml", ".yml")


# ---------------------------------------------------------------- primitives
def _attr(obj: Any, name: str, default: Any = None) -> Any:
    """``getattr`` that never raises (properties can explode on half-built objects)."""
    try:
        return getattr(obj, name, default)
    except Exception:
        return default


def _shorten(text: Any, limit: int = 110) -> str:
    flat = " ".join(str(text or "").split())
    return flat if len(flat) <= limit else flat[: limit - 1] + "…"


def _as_path(value: Any) -> Optional[Path]:
    if not value:
        return None
    try:
        return Path(value)
    except Exception:
        return None


def _resolved(path: Optional[Path]) -> Optional[Path]:
    if path is None:
        return None
    try:
        return path.resolve()
    except Exception:
        return path


def _under(path: Optional[Path], root: Optional[Path]) -> bool:
    """True when ``path`` lives inside ``root`` (both already resolved)."""
    if path is None or root is None:
        return False
    try:
        path.relative_to(root)
        return True
    except Exception:
        return False


def _origin_label(path: Optional[Path], roots: List[Tuple[str, Optional[Path]]]) -> str:
    """Classify a path against ordered ``(label, root)`` pairs."""
    resolved = _resolved(path)
    if resolved is None:
        return "internal"
    for label, root in roots:
        if _under(resolved, root):
            return label
    return "external"


def _plural(count: int, singular: str, plural: str = "") -> str:
    return f"{count} {singular if count == 1 else (plural or singular + 's')}"


_ID_HASH_CHARS = set("0123456789abcdef-")


def _short_id(value: Any) -> str:
    """Abbreviate UUID/hash-style ids only.

    ``personality_id`` is usually a human-readable slug
    (``"Unknown_My_Research_Handbag"``), not a UUID, so blind truncation
    produced meaningless fragments like ``"Unknown_"``. Only hex-ish
    identifiers (uuids, digests) are shortened.
    """
    text = str(value or "").strip()
    if not text:
        return ""
    if len(text) > 12 and set(text.lower()) <= _ID_HASH_CHARS:
        return text[:8]
    return text


def _tally(entries: List[Dict[str, Any]], key: str) -> Dict[str, int]:
    counts: Dict[str, int] = {}
    for entry in entries:
        value = str(entry.get(key) or "unknown")
        counts[value] = counts.get(value, 0) + 1
    return dict(sorted(counts.items()))


def _fmt_tally(counts: Dict[str, int]) -> str:
    if not counts:
        return "none"
    return ", ".join(f"{count} {label}" for label, count in counts.items())


# ----------------------------------------------------------------- disk scans
def _iter_files(root: Path, cap: int = _MAX_DISK_SCAN) -> List[Path]:
    """Bounded recursive file listing that skips dot-directories."""
    files: List[Path] = []
    try:
        if not root.is_dir():
            return files
        for current, dirnames, filenames in os.walk(root):
            dirnames[:] = [d for d in dirnames if not d.startswith(".")]
            for name in filenames:
                if name.startswith("."):
                    continue
                files.append(Path(current) / name)
                if len(files) >= cap:
                    return files
    except Exception:
        pass
    return files


def _count_children(root: Path, dirs_only: bool = False) -> int:
    try:
        if not root.is_dir():
            return 0
        return sum(
            1
            for entry in root.iterdir()
            if not entry.name.startswith(".") and (entry.is_dir() or not dirs_only)
        )
    except Exception:
        return 0


def _count_skills(root: Path) -> int:
    """Counts ``<slug>/SKILL.md`` folders plus single-file ``*.md`` skills."""
    try:
        if not root.is_dir():
            return 0
        total = 0
        for entry in root.iterdir():
            if entry.name.startswith("."):
                continue
            if entry.is_dir():
                if (entry / "SKILL.md").is_file():
                    total += 1
            elif entry.suffix.lower() == ".md" and entry.name.lower() != "readme.md":
                total += 1
        return total
    except Exception:
        return 0


def _builtin_tools_root() -> Optional[Path]:
    """Overrides directory of the packaged LCP default toolsets."""
    try:
        return Path(__file__).resolve().parent.parent / "tools_bindings" / "lcp" / "default_tools"
    except Exception:
        return None


# ------------------------------------------------------------------ inventories
def _handbag_inventory(handbag_root: Optional[Path]) -> Optional[Dict[str, Any]]:
    if handbag_root is None:
        return None
    exists = handbag_root.is_dir()
    rag_files = _iter_files(handbag_root / "rag") if exists else []
    return {
        "name": handbag_root.name,
        "path": str(handbag_root),
        "exists": exists,
        "soul": exists and (handbag_root / "SOUL.md").is_file(),
        "tools": _count_children(handbag_root / "tools", dirs_only=True),
        "skills": _count_skills(handbag_root / "skills"),
        "rag_datastores": sum(1 for f in rag_files if f.suffix.lower() in _DB_SUFFIXES),
        "rag_documents": sum(1 for f in rag_files if f.suffix.lower() not in _DB_SUFFIXES),
        "docs": len(_iter_files(handbag_root / "docs")) if exists else 0,
        "memory": (handbag_root / "memory" / "memory.db").is_file(),
        "mcp": sum(
            1 for f in _iter_files(handbag_root / "mcp") if f.suffix.lower() in _MCP_SUFFIXES
        ),
        "assets": _count_children(handbag_root / "assets"),
        "coworkers": _count_children(handbag_root / "coworkers", dirs_only=True),
    }


def _identity_inventory(personality: Any) -> Dict[str, Any]:
    return {
        "name": _attr(personality, "name", "?"),
        "id": _short_id(_attr(personality, "personality_id", "")),
        "author": _attr(personality, "author", "") or "",
        "category": _attr(personality, "category", "") or "",
        "role": _attr(personality, "role", "") or "",
        "description": _attr(personality, "description", "") or "",
    }


def _skills_inventory(
    personality: Any,
    handbag_root: Optional[Path],
    workspace_root: Optional[Path],
) -> Optional[Dict[str, Any]]:
    manager = _attr(personality, "skills_manager")
    if manager is None:
        return None
    try:
        skills = list(manager.get_unique_skills())
    except Exception:
        return None

    roots: List[Tuple[str, Optional[Path]]] = [
        ("handbag", handbag_root),
        ("workspace", workspace_root),
    ]
    entries = [
        {
            "title": _attr(skill, "title", "?"),
            "visibility": _attr(skill, "visibility", "loadable") or "loadable",
            "modifiable": bool(_attr(skill, "modifiable", False)),
            "origin": _origin_label(_as_path(_attr(skill, "file_path")), roots),
            "path": str(_attr(skill, "file_path", "") or "internal"),
        }
        for skill in skills
    ]
    entries.sort(key=lambda e: (e["origin"], str(e["title"]).lower()))
    return {
        "total": len(entries),
        "mode": _attr(manager, "mode", "") or "",
        "by_origin": _tally(entries, "origin"),
        "by_visibility": _tally(entries, "visibility"),
        "entries": entries,
    }


def _tools_inventory(personality: Any, handbag_root: Optional[Path]) -> Dict[str, Any]:
    binding = _attr(personality, "_tool_binding")
    attached = bool(binding)
    allowlist = list(_attr(personality, "mcp_tool_names", []) or [])
    discovered = list(_attr(binding, "discovered_tools", []) or []) if attached else []

    roots: List[Tuple[str, Optional[Path]]] = [
        ("handbag", handbag_root),
        ("builtin", _resolved(_builtin_tools_root())),
    ]
    entries = []
    for tool in discovered:
        source_path = _as_path(tool.get("_python_file_path") or tool.get("_source_file"))
        library = tool.get("_library_name") or (
            source_path.parent.name if source_path is not None else ""
        )
        entries.append(
            {
                "name": tool.get("name", "?"),
                "library": library or "",
                "origin": _origin_label(source_path, roots),
            }
        )
    entries.sort(key=lambda e: (e["origin"], e["library"], str(e["name"])))

    return {
        "attached": attached,
        "binding_name": _attr(binding, "binding_name", "") or "",
        "explicit_allowlist": bool(_attr(personality, "_has_explicit_allowlist", False)),
        "allowlist": allowlist,
        "total": len(entries),
        "by_origin": _tally(entries, "origin"),
        "by_library": _tally(entries, "library"),
        "entries": entries,
    }


def _knowledge_inventory(personality: Any, handbag_root: Optional[Path]) -> Dict[str, Any]:
    catalog: List[Dict[str, Any]] = []
    try:
        catalog = list(_attr(personality, "_build_rag_catalog", lambda: [])() or [])
    except Exception:
        catalog = []

    roots: List[Tuple[str, Optional[Path]]] = [("handbag", handbag_root)]
    entries = []
    for item in catalog:
        path = _as_path(item.get("path"))
        kind = item.get("kind", "?")
        if path is not None:
            origin, shown_path = _origin_label(path, roots), str(path)
        elif kind == "client_rag":
            # Backed by ``lollms_client.rag`` — no file on disk of our own.
            origin, shown_path = "client", "lollms_client.rag"
        else:
            # Declarative data source: a python callback, not a physical store.
            origin, shown_path = "in-memory", "—"
        entries.append(
            {
                "name": item.get("name", "?"),
                "kind": kind,
                "origin": origin,
                "path": shown_path,
                "description": item.get("description", "") or "",
            }
        )
    return {
        "total": len(entries),
        "by_kind": _tally(entries, "kind"),
        "by_origin": _tally(entries, "origin"),
        "data_source_count": len(_attr(personality, "data_sources", []) or []),
        "data_file_count": len(_attr(personality, "data_files", []) or []),
        "entries": entries,
    }


def _extras_inventory(personality: Any) -> Dict[str, List[str]]:
    """Caller-supplied components, tracked separately from handbag-native ones."""
    return {
        "tool_files": [str(p) for p in (_attr(personality, "_extra_tool_files", []) or [])],
        "staging_files": [str(p) for p in (_attr(personality, "_extra_staging_files", []) or [])],
        "skills_dirs": [str(p) for p in (_attr(personality, "_extra_skills_dirs", []) or [])],
    }


def _workspace_inventory(workspace_root: Optional[Path]) -> Dict[str, Any]:
    return {
        "path": str(workspace_root) if workspace_root is not None else None,
        "exists": bool(workspace_root is not None and workspace_root.is_dir()),
        "file_count": len(_iter_files(workspace_root)) if workspace_root is not None else 0,
    }


def _runtime_inventory(personality: Any) -> Dict[str, Any]:
    return {
        "memory_manager": _attr(personality, "memory_manager") is not None,
        "artefacts": _attr(personality, "_artefact_manager") is not None,
        "script": _attr(personality, "script_module") is not None,
        "conversation_turns": len(_attr(personality, "_conversation", []) or []),
        "coworkers": sorted((_attr(personality, "coworkers", {}) or {}).keys()),
        "git": bool(_attr(personality, "enable_git_management", False)),
    }


#: Capability values that are CONFIGURATION (not on/off switches). Reporting
#: them next to the enabled flags keeps ``skills_mode`` and the sub-agent
#: budgets visible even though they are not booleans.
_CAPABILITY_CONFIG_KEYS = ("skills_mode", "max_sub_agent_depth", "max_sub_agents_per_turn")


def _capabilities_inventory(personality: Any) -> Dict[str, Any]:
    capabilities = _attr(personality, "capabilities")
    if capabilities is None:
        return {"enabled": [], "config": {}}
    try:
        data = capabilities.to_dict()
    except Exception:
        return {"enabled": [], "config": {}}
    return {
        "enabled": sorted(key for key, value in data.items() if value is True),
        "config": {
            key: data[key]
            for key in _CAPABILITY_CONFIG_KEYS
            if key in data and data[key] not in (None, "")
        },
    }


def personality_inventory(personality: Any) -> Dict[str, Any]:
    """Return a plain, JSON-serialisable inventory of ``personality``'s components."""
    handbag_root = _resolved(_as_path(_attr(personality, "handbag_path")))
    workspace_root = _resolved(_as_path(_attr(personality, "_resolved_workspace")))
    return {
        "identity": _identity_inventory(personality),
        "handbag": _handbag_inventory(handbag_root),
        "skills": _skills_inventory(personality, handbag_root, workspace_root),
        "tools": _tools_inventory(personality, handbag_root),
        "knowledge": _knowledge_inventory(personality, handbag_root),
        "extras": _extras_inventory(personality),
        "workspace": _workspace_inventory(workspace_root),
        "runtime": _runtime_inventory(personality),
        "capabilities": _capabilities_inventory(personality),
    }


# ------------------------------------------------------------------- rendering
def _field(label: str, value: Any, indent: int = 2, width: int = 13) -> str:
    return f"{' ' * indent}{label:<{width}}: {value}"


def _render_entries(
    entries: List[Dict[str, Any]],
    format_entry: Callable[[Dict[str, Any]], str],
) -> List[str]:
    lines = [f"      - {format_entry(entry)}" for entry in entries[:_MAX_NAMES_PER_GROUP]]
    hidden = len(entries) - _MAX_NAMES_PER_GROUP
    if hidden > 0:
        lines.append(f"      … +{hidden} more")
    return lines


def _render_identity(identity: Dict[str, Any]) -> List[str]:
    header = f"LollmsPersonality(name={identity['name']!r}"
    if identity["id"]:
        header += f", id={identity['id']}"
    lines = [header + ")"]
    for key in ("author", "category", "role"):
        if identity[key]:
            lines.append(_field(key, identity[key]))
    if identity["description"]:
        lines.append(_field("description", _shorten(identity["description"])))
    return lines


def _render_handbag(info: Optional[Dict[str, Any]]) -> List[str]:
    if info is None:
        return [_field("handbag", "— (none bound)")]

    state = "found" if info["exists"] else "MISSING"
    lines = [_field("handbag", f"{info['name']}  [{state}]  {info['path']}")]
    if not info["exists"]:
        return lines

    parts: List[str] = []
    if info["soul"]:
        parts.append("SOUL.md")
    if info["tools"]:
        parts.append(f"tools={info['tools']}")
    if info["skills"]:
        parts.append(f"skills={info['skills']}")
    if info["rag_datastores"]:
        parts.append(f"rag db={info['rag_datastores']}")
    if info["rag_documents"]:
        parts.append(f"rag docs={info['rag_documents']}")
    if info["docs"]:
        parts.append(f"docs={info['docs']}")
    if info["memory"]:
        parts.append("memory")
    if info["mcp"]:
        parts.append(f"mcp={info['mcp']}")
    if info["assets"]:
        parts.append(f"assets={info['assets']}")
    if info["coworkers"]:
        parts.append(f"coworkers={info['coworkers']}")
    lines.append(_field("components", ", ".join(parts) or "empty"))
    return lines


def _render_skills(info: Optional[Dict[str, Any]]) -> List[str]:
    if info is None:
        return [_field("skills", "— (no skills manager)")]
    summary = f"{info['total']} ({_fmt_tally(info['by_origin'])})"
    if info["mode"]:
        summary += f"  mode={info['mode']}"
    lines = [_field("skills", summary)]
    return lines + _render_entries(
        info["entries"],
        lambda e: (
            f"[{e['origin']:<8}] {str(e['title']):<32} {e['visibility']}"
            f"{' (rw)' if e['modifiable'] else ''}"
        ),
    )


def _render_tools(info: Dict[str, Any]) -> List[str]:
    if not info["attached"] and not info["allowlist"]:
        return [_field("tools", "— (no tool binding attached)")]

    if info["attached"]:
        summary = f"{info['total']} ({_fmt_tally(info['by_origin'])})"
        if info["binding_name"]:
            summary += f"  binding={info['binding_name']}"
        if info["by_library"]:
            summary += f"  libraries={len(info['by_library'])}"
    else:
        summary = "allowlist-only, no binding"
    if info["explicit_allowlist"]:
        summary += f"  allowlist[{len(info['allowlist'])}]"
    lines = [_field("tools", summary)]
    if info["entries"]:
        lines += _render_entries(info["entries"], lambda e: f"[{e['origin']:<8}] {e['name']}")
    elif info["allowlist"]:
        lines += _render_entries(
            [{"name": name} for name in info["allowlist"]],
            lambda e: f"{e['name']}",
        )
    return lines


def _render_knowledge(info: Dict[str, Any]) -> List[str]:
    """Renders RAG sources, labelled by what they ACTUALLY are.

    Not every catalog entry is a database: declarative data sources and plain
    knowledge-base files are documents. Calling them all "databases" made the
    inventory lie about a handbag that only ships markdown.
    """
    summary = f"{_plural(info['total'], 'source')} ({_fmt_tally(info['by_kind'])})"
    if info["by_origin"]:
        summary += f"  origin: {_fmt_tally(info['by_origin'])}"
    if info["data_file_count"]:
        summary += f"  data_files={info['data_file_count']}"
    lines = [_field("knowledge", summary)]
    return lines + _render_entries(
        info["entries"],
        lambda e: f"[{e['origin']:<9}] {e['name']}  ({e['kind']})  {_shorten(e['path'], 60)}",
    )


def _render_extras(info: Dict[str, Any]) -> List[str]:
    populated = {key: paths for key, paths in info.items() if paths}
    if not populated:
        return [_field("extras", "— none")]
    lines = [_field("extras", ", ".join(f"{key}={len(paths)}" for key, paths in populated.items()))]
    for key, paths in populated.items():
        for path in paths[:_MAX_LISTED_EXTRAS]:
            lines.append(f"      - {key:<13}: {path}")
        if len(paths) > _MAX_LISTED_EXTRAS:
            lines.append(f"      … +{len(paths) - _MAX_LISTED_EXTRAS} more {key}")
    return lines


def _render_workspace(info: Dict[str, Any]) -> List[str]:
    if not info["path"]:
        return [_field("workspace", "— (none)")]
    state = "" if info["exists"] else "  [MISSING]"
    return [_field("workspace", f"{info['path']}  ({_plural(info['file_count'], 'file')}){state}")]


def _render_runtime(info: Dict[str, Any]) -> List[str]:
    flags = [name for name in ("memory_manager", "artefacts", "script", "git") if info[name]]
    summary = ", ".join(flags) if flags else "bare"
    if info["conversation_turns"]:
        summary += f"  turns={info['conversation_turns']}"
    if info["coworkers"]:
        summary += f"  coworkers={', '.join(info['coworkers'])}"
    return [_field("runtime", summary)]


def _render_capabilities(info: Dict[str, Any]) -> List[str]:
    summary = ", ".join(info["enabled"]) if info["enabled"] else "— all off"
    lines = [_field("capabilities", summary)]
    if info["config"]:
        detail = ", ".join(f"{key}={value}" for key, value in info["config"].items())
        lines.append(_field("limits", detail))
    return lines


def describe_personality(personality: Any) -> str:
    """Render a multi-line, human-readable inventory of ``personality``.

    Never raises: if introspection fails the reason is reported inline so a
    ``print()`` in a REPL or a log line can never mask the original bug.
    """
    try:
        inventory = personality_inventory(personality)
    except Exception as exc:  # pragma: no cover - defensive
        name = _attr(personality, "name", "?")
        return f"LollmsPersonality(name={name!r}, inventory_error={exc!r})"

    lines = _render_identity(inventory["identity"])
    lines += _render_handbag(inventory["handbag"])
    lines += _render_skills(inventory["skills"])
    lines += _render_tools(inventory["tools"])
    lines += _render_knowledge(inventory["knowledge"])
    lines += _render_extras(inventory["extras"])
    lines += _render_workspace(inventory["workspace"])
    lines += _render_runtime(inventory["runtime"])
    lines += _render_capabilities(inventory["capabilities"])
    return "\n".join(lines)
