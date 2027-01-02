# lollms_client/lollms_personality.py
#
# Design contract (relied upon by _mixin_chat.py — no guards needed there):
#
#   personality.name            str  — never None/empty
#   personality.system_prompt   str  — never None
#   personality.tools           _NullToolBinding | LollmsToolBinding — never None
#   personality.tool_specs()    Dict[str, spec]  — always a dict, never raises
#   personality.query_data(q)   normalised RAG dict — never raises
#   personality.has_data        bool
#   bool(personality)           False for NullPersonality, True otherwise

from __future__ import annotations

import ast
import base64
import builtins
import hashlib
import importlib
import importlib.util
import inspect
import json
import os
import re
import threading
import time
import traceback
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from types import ModuleType, SimpleNamespace
from typing import TYPE_CHECKING, Any, Callable, Dict, List, Optional, Tuple, Union

if TYPE_CHECKING:
    from lollms_client.lollms_client import LollmsClient

from ascii_colors import ASCIIColors, trace_exception
from lollms_client.lollms_console import (
    vdebug,
    verror,
    vinfo,
    vsuccess,
    vwarn,
)

from .doc_navigator import DocNavigator, build_doc_tools, build_docs_scope_block
from .handbag import Handbag
from .lollms_agent_state import (
    _AgentStreamState,
    _collapse_stream_repetition,
    _sanitize_tool_result,
    _ToolsManager,
    is_internal_artefact_title,
)
from .skills_manager import SkillsManager

from lollms_client.lollms_chat_core import (
    calculate_dynamic_tool_char_limit as _calculate_dynamic_tool_char_limit,
    inject_tool_images_for_vlm as _inject_tool_images_for_vlm_core,
    dump_error as _core_dump_error,
    take_workspace_snapshot as _core_take_workspace_snapshot,
    sync_workspace_diff as _core_sync_workspace_diff,
    execute_tool_call as _core_execute_tool_call,
    execute_context_visibility_operation as _core_execute_context_visibility,
    is_connection_or_server_error as _core_is_connection_or_server_error,
    run_fast_context_compaction as _core_run_fast_context_compaction,
)

if not callable(getattr(builtins, 'compile', None)) or builtins.compile.__module__ != 'builtins':
    import importlib as _importlib
    _builtins_mod = _importlib.import_module('builtins')
    if hasattr(_builtins_mod, 'compile') and _builtins_mod.compile.__module__ == 'builtins':
        builtins.compile = _builtins_mod.compile
    else:
        ASCIIColors.error("[LollmsPersonality] CRITICAL: builtins.compile is shadowed or missing. Tool execution may fail.")

_compile = getattr(builtins, 'compile', None)
if _compile is None or not callable(_compile) or _compile.__module__ != 'builtins':
    ASCIIColors.error("[LollmsPersonality] CRITICAL: Could not restore native compile(). exec() fallback will be used.")
    _compile = None


from lollms_client.lollms_artefact import ArtefactManager, ArtefactVisibility
from lollms_client.lollms_artefact.lollms_artefact import ArtefactManager as _ArtefactManager
from lollms_client.lollms_history import HistoryManager
from lollms_client.lollms_memory import FailureMemory, ProjectMemory
from lollms_client.lollms_types import MSG_TYPE, EventMode, normalize_event_mode


def _notify_staging_paths(pers: Any) -> None:
    """Push the personality's declared staging folders into the mounted
    ``toolset_staging`` module, if present.

    Mirrors the ``set_confirm_handler`` injection pattern: the staging toolset
    exposes ``set_staging_paths(...)`` and we call it against its live module
    object in ``sys.modules``. Best-effort — the toolset may not be mounted.
    """
    import sys as _sys
    staging_mod = None
    for mod_name, mod in list(_sys.modules.items()):
        if mod_name.endswith(".persistent_toolset_staging") and mod is not None:
            staging_mod = mod
            break
    if staging_mod is None or not hasattr(staging_mod, "set_staging_paths"):
        return
    try:
        declared = [str(p) for p in getattr(pers, "_extra_staging_files", []) if Path(p).exists()]
        staging_mod.set_staging_paths(declared)
    except Exception:
        pass


_TEXT_RAG_EXTS = {
    ".txt", ".md", ".csv", ".json", ".yaml", ".yml", ".xml", ".html",
    ".py", ".js", ".ts", ".rs", ".go", ".rb", ".php", ".java", ".kt",
    ".swift", ".c", ".cpp", ".h", ".hpp", ".sql", ".sh", ".bash",
    ".ps1", ".bat", ".toml", ".ini", ".cfg", ".log", ".rdf", ".ttl",
}

_SYNTHETIC_RESPONSE_PREFIXES = (
    "[Task terminated:",
    "[Terminated:",
    "[Empty response:",
    "[Generation error:",
    "[Context Window Exhausted:",
)

# Module-level cache of SafeStoreRAGBinding instances keyed by resolved .db path.
# Prevents re-instantiating the SentenceTransformer on every tool call while
# preserving the binding's lazy .get_store() contract.
_SAFESTORE_BINDING_CACHE: dict[str, Any] = {}

_INTENT_ANNOUNCEMENT_RE = re.compile(
    r'(?im)(?:'
    r'^\s*(?:'
    r'i\s+will\b'
    r'|i\s+am\s+going\s+to\b'
    r'|i\'?m\s+going\s+to\b'
    r'|i\'?ll\b'
    r'|let\s+me\b'
    r'|let\'?s\b'
    r'|allow\s+me\b'
    r'|first[,.]?\s+(?:i\s+will|let\s+me|allow\s+me|i\'?ll)\b'
    r'|now\s+(?:i\s+will|let\s+me|allow\s+me|i\'?ll)\b'
    r'|next[,.]?\s+(?:i\s+will|let\s+me|allow\s+me|i\'?ll)\b'
    r'|je\s+vais\b'
    r'|permettez[- ]moi\b'
    r'|laissez[- ]moi\b'
    r'|laisse[- ]moi\b'
    r'|je\s+commence\b'
    r')'
    r'|\b(?:i\'?ll|i\s+will|let\s+me|let\'?s)\s+(?:first\s+)?(?:copy|create|check|run|write|build|execute|delete|modify|update|search|read|inspect|list|look|verify|test|fix|find)\b'
    r')'
)

_HISTORY_HOT_ZONE = 10
_HISTORY_DECAY_MIN_LEN = 16
_MAX_CHRONICLE_ENTRIES = 80
_DECAY_TAG = "HISTORY-COMPACTED"

_DECAYED_TOOL_RESULT_RE = re.compile(
    r'(<tool_result name="[^"]*" status="(?:SUCCESS|FAILED)">\n)(.*?)(\n</tool_result>)',
    re.DOTALL,
)
_DECAYED_LOADED_FILE_RE = re.compile(
    r'(<file path="[^"]*">\n)(.*?)(\n</file>)',
    re.DOTALL,
)
_DECAYED_ARTIFACT_RE = re.compile(
    r'<art(?:ifact|efact)([^>]*)>.*?</art(?:ifact|efact)>',
    re.DOTALL | re.IGNORECASE,
)

_ASSISTANT_MARKER_PREFIXES = (
    "[Assistant executed batched actions]",
    "[Assistant repeated its previous preamble",
)

#: Non-idempotent tools that legitimately repeat in the same turn: a file may be
#: rewritten after a fix, a build re-run after an edit, etc. Deduping these by
#: parameter signature (the "identical successful call blocked" guard) wrongly
#: kills real work — the WHOLE-PAYLOAD signature is not a loop signal here, as
#: the world on disk changed between calls. The *failure* loop guard still
#: applies to them (repeating a verbatim failing call is a real loop).
_NON_IDEMPOTENT_TOOLS = {
    "tool_write_file",
    "tool_create_file",
    "tool_edit_file",
    "tool_patch_file",
    "tool_delete_file",
    "tool_move_file",
    "tool_execute_shell_command",
    "tool_shell_session_execute",
    "tool_execute_python_file",
    "tool_execute_python_code",
    "tool_create_skill",
    "tool_update_skill",
    "tool_computer_screenshot",
    "tool_computer_click",
    "tool_computer_type_text",
    "tool_computer_key_press",
    "tool_computer_move_mouse",
    "tool_computer_scroll",
    "tool_computer_drag",
}

_REPEATABLE_OBSERVATION_TOOLS = {
    "tool_computer_screenshot",
    "tool_computer_cursor_screenshot",
    "tool_computer_desktop_info",
    "tool_computer_cursor_position",
    "tool_computer_wait",
}

# Tools that keep their FULL description + parameter signature in COMPACT mode.
# Everything else is listed as a name only (retrievable via `tool_describe_tools`)
# so tiny 4B-class models are not drowned in tool chatter.
_COMPACT_CORE_TOOLS = frozenset({
    "tool_read_file", "tool_write_file", "tool_list_files",
    "tool_find_files", "tool_grep_files",
    "tool_execute_python_code", "tool_execute_python_file",
    "tool_execute_shell_command",
    "tool_show_workspace_tree", "tool_describe_tools",
    "tool_load_skill", "tool_load_tool",
})


def _is_synthetic_agent_response(text: str) -> bool:
    stripped = (text or "").strip()
    return any(stripped.startswith(prefix) for prefix in _SYNTHETIC_RESPONSE_PREFIXES)


def _get_or_create_safestore_binding(db_path: Path) -> Any | None:
    """
    Return a cached SafeStoreRAGBinding for the given .db path, instantiating it
    on first use. The binding stays lazy — .get_store() is only invoked when the
    caller actually queries it, so no SentenceTransformer load happens here.

    Returns None on any failure (missing package, invalid .db, etc.) and logs
    under [RAG-DIAG] so the caller can surface a clear error to the LLM.
    """
    try:
        key = str(Path(db_path).resolve())
    except (OSError, ValueError):
        key = str(db_path)

    cached = _SAFESTORE_BINDING_CACHE.get(key)
    if cached is not None:
        ASCIIColors.info(f"[RAG-DIAG] SafeStore cache HIT: {key}")
        return cached

    try:
        from lollms_client.rag_bindings.safe_store import SafeStoreRAGBinding
    except ImportError as imp_err:
        ASCIIColors.error(f"[RAG-DIAG] safe_store package not installed: {imp_err}")
        return None

    try:
        binding = SafeStoreRAGBinding(db_path=key)
        _SAFESTORE_BINDING_CACHE[key] = binding
        ASCIIColors.info(f"[RAG-DIAG] SafeStore auto-instantiated: {key}")
        return binding
    except Exception as inst_err:
        ASCIIColors.error(f"[RAG-DIAG] SafeStore instantiation failed for {key}: {inst_err}")
        trace_exception(inst_err)
        return None


def _make_rag_tool_from_safestore(store: Any, *, name: str, description: str) -> dict[str, Any]:
    """
    Wraps a SafeStoreRAGBinding (as produced by Handbag.extra_safe_stores) into a
    tool dict matching the canonical RAG tool shape used elsewhere in this module:
    {"name", "description", "parameters": [ {name,type,description,optional?} ], "callable"}.

    The binding is intentionally lazy: .get_store() is only invoked inside the
    callable, never at construction time, so the shared daemon / SentenceTransformer
    load is deferred until the LLM actually invokes the tool.
    """
    store_label = getattr(store, "db_path", None) or name

    def _tool_search(query: str, top_k: int = 5) -> dict:
        try:
            if hasattr(store, "query"):
                raw = store.query(query, top_k=top_k)
            elif hasattr(store, "search"):
                raw = store.search(query, top_k=top_k)
            elif hasattr(store, "get_store"):
                raw = store.get_store().query(query, top_k=top_k)
            else:
                return {"success": False, "error": f"[{name}] Store has no query/search method."}

            normalised = _normalise_raw(raw, query, str(store_label))
            hits = normalised.get("count", 0)
            ASCIIColors.debug(
                f"[RAG-QUERY] store='{store_label}' q='{query[:60]}' top_k={top_k} -> {hits} hit(s)"
            )

            if not normalised.get("sources"):
                return {"success": True, "output": f"No relevant content found in '{store_label}' for query: '{query}'."}

            parts = []
            for idx, src in enumerate(normalised["sources"], 1):
                title = src.get("title") or src.get("source") or "Document"
                score = src.get("score")
                score_str = f" (Score: {score:.2f})" if isinstance(score, (int, float)) else ""
                parts.append(f"[{idx}] {title}{score_str}:\n{src.get('content', '')}")
            return {
                "success": True,
                "sources_count": len(normalised["sources"]),
                "output": "\n\n".join(parts),
            }
        except Exception as e:
            return {"success": False, "error": f"[{name}] search failed: {e}"}

    return {
        "name": name,
        "description": description,
        "parameters": [
            {"name": "query", "type": "str", "description": "Natural language search query."},
            {"name": "top_k", "type": "int", "description": "Maximum excerpts to return (default 5).", "optional": True},
        ],
        "callable": _tool_search,
    }

def _sanitise_tool_ident(raw: str, *, fallback: str = "store") -> str:
    """Collapse an arbitrary display name into a safe snake_case tool identifier."""
    s = (raw or "").strip().lower()
    s = re.sub(r"[^a-z0-9]+", "_", s).strip("_")
    return s or fallback


def _resolve_store_identity_path(store: Any) -> Optional[str]:
    """Return the normalized resolved `.db` path backing a store-like object.

    Accepts a ``SafeStoreRAGBinding`` (``.db_path``), a deferred config dict
    (``{"db_path": ...}``), or a raw path/str. Returns ``None`` when no
    filesystem identity can be derived. Used for store-identity deduplication.
    """
    if store is None:
        return None
    raw: Any = None
    if isinstance(store, dict):
        raw = store.get("db_path") or store.get("path")
    else:
        raw = getattr(store, "db_path", None) or getattr(store, "path", None)
    if not raw:
        return None
    try:
        return str(Path(str(raw)).expanduser().resolve())
    except Exception:
        return str(raw)


def _resolve_store_identity_path(store: Any) -> Optional[str]:
    """Return the normalized resolved ``.db`` path backing a store-like object.

    Accepts a ``SafeStoreRAGBinding`` (``.db_path``), a deferred config dict
    (``{"db_path": ...}``), or a raw path/str. Returns ``None`` when no
    filesystem identity can be derived. Used for store-identity deduplication
    so the same physical datastore is never registered twice.
    """
    if store is None:
        return None
    raw: Any = None
    if isinstance(store, dict):
        raw = store.get("db_path") or store.get("path")
    else:
        raw = getattr(store, "db_path", None) or getattr(store, "path", None)
    if not raw:
        return None
    try:
        return str(Path(str(raw)).expanduser().resolve())
    except Exception:
        return str(raw)


def _resolve_rag_tool_identity(store: Any, idx: int) -> "tuple[str, str]":
    """
    Resolve (tool_name, tool_description) for a handbag SafeStore binding.

    Understands BOTH:
      * A live ``SafeStoreRAGBinding`` (attribute access on the object), and
      * A deferred config dict produced by Handbag when the ``.db`` could not
        be opened eagerly (``{"name","db_path","vectorizer_name","description"}``).

    For deferred dicts, attribute access (``getattr(store, "name", ...)``) always
    returns ``None`` because dict KEYS are not attributes. That bug previously
    caused EVERY deferred store to be labeled ``store_0`` / ``store_1`` — losing
    the human-authored name/description and making the catalog entry opaque to
    the LLM. The dict branch now reads the keys directly.

    Priority:
      1. Provenance written by Handbag  (_handbag_label / _handbag_description)
      2. Host-app-set attributes        (store.name / store.description)
      3. Dict keys                      (store["name"] / store["description"])
      4. Fallback                       (db_path stem + generic description)
    """
    def _get(key: str) -> Any:
        if isinstance(store, dict):
            return store.get(key)
        return getattr(store, key, None)

    raw_name = (
        _get("_handbag_label")
        or _get("name")
        or getattr(getattr(store, "db_path", None), "stem", None)
        or (Path(store["db_path"]).stem if isinstance(store, dict) and store.get("db_path") else None)
        or f"store_{idx}"
    )
    raw_desc = (
        _get("_handbag_description")
        or _get("description")
        or f"Search the '{raw_name}' knowledge base for relevant excerpts."
    )
    slug = _sanitise_tool_ident(str(raw_name), fallback=f"store_{idx}")
    return f"rag_{slug}", str(raw_desc)


class _NullArtefactManager:
    """Null-safe stand-in for ArtefactManager when no workspace is configured."""
    def get_context_images(self) -> list:
        return []


class _HistoryContextAdapter:
    """
    Adapter to provide LollmsDiscussion-like interface to HistoryManager
    for LollmsPersonality context generation.
    """
    def __init__(self, personality: 'LollmsPersonality', stable_system_prompt: str):
        self._personality = personality
        self._system_prompt_ref = stable_system_prompt
        self.lollmsClient = personality.lollms_client
        # Both scratchpad and active memories are already curated into stable_system_prompt.
        # Leaving them empty here prevents HistoryManager.export() from duplicating the scratchpad
        # inside the user's message and re-injecting memories into the system prompt.
        self.scratchpad = ""
        self.memory_manager = None
        self.pruning_summary = None
        self.pruning_point_id = None
        self.artefacts = getattr(personality, '_artefact_manager', None) or _NullArtefactManager()
        self.workspace_data_path = str(personality._resolved_workspace) if personality._resolved_workspace else "."

    @property
    def _system_prompt(self) -> str:
        return self._system_prompt_ref

    def get_full_data_zone(self) -> str:
        return ""

    def get_discussion_images(self) -> list:
        return []

    def _apply_three_view_protocol(self, msg, raw_content: str, distance_from_end: int = 0) -> str:
        from lollms_client.lollms_discussion._context_sanitizer import (
            scrub_processing_and_status_blocks,
        )

        if getattr(msg, "sender_type", "") != "assistant":
            return raw_content

        return scrub_processing_and_status_blocks(raw_content)

    def _build_memory_context_block(self, memory_manager, token_counter=None) -> str:
        if not memory_manager:
            return ""
        try:
            if hasattr(memory_manager, 'build_working_zone'):
                return memory_manager.build_working_zone(token_counter=token_counter)
        except Exception:
            pass
        return ""

    def _inject_memory_into_messages(self, messages, memory_manager, format_type, token_counter):
        if not memory_manager:
            return messages
        try:
            if hasattr(memory_manager, 'inject_into_messages'):
                return memory_manager.inject_into_messages(messages, format_type, token_counter=token_counter)
        except Exception:
            pass
        return messages

_STOP_WORDS = {
    "the", "a", "an", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could",
    "should", "may", "might", "must", "shall", "can", "to", "of", "in",
    "for", "on", "with", "at", "by", "from", "as", "and", "or", "but",
    "not", "no", "if", "then", "so", "i", "you", "he", "she", "it", "we",
    "they", "me", "him", "her", "us", "them", "my", "your", "his", "its",
    "our", "their", "this", "that", "these", "those", "what", "which",
    "who", "whom", "whose", "how", "when", "where", "why", "all", "each",
    "every", "some", "any", "many", "much", "more", "most", "other",
    "such", "only", "own", "same", "than", "too", "very", "just", "now",
}

_IGNORED_WS_DIRS = {"__pycache__", ".venv", "venv", ".git", ".idea", ".vscode", "node_modules", ".lollms", "build", "dist", ".next", "env", ".env", ".lollms/lollms_code", ".lollms_metadata", "egg-info", "dist-info", ".pytest_cache", ".mypy_cache", ".ruff_cache", "htmlcov", "site-packages", "artefacts_metadata", "discussions", ".git"}
_IGNORED_WS_EXTS = {".pyc", ".pyo", ".pyd", ".so", ".dll", ".dylib"}
_TEXT_EXTS = {".py", ".js", ".ts", ".tsx", ".jsx", ".html", ".css", ".scss", ".sql", ".md", ".txt", ".json", ".yaml", ".yml", ".xml", ".csv", ".log", ".toml", ".ini", ".cfg", ".sh", ".bash", ".ps1", ".bat", ".rdf", ".ttl", ".rs", ".go", ".rb", ".php", ".java", ".kt", ".swift", ".c", ".cpp", ".h", ".hpp"}
_BINARY_EXTS = {".db", ".sqlite", ".sqlite3", ".xlsx", ".xls", ".parquet", ".png", ".jpg", ".jpeg", ".gif", ".bmp", ".svg", ".webp", ".zip", ".tar", ".gz", ".pdf", ".docx", ".mp3", ".wav", ".mp4", ".avi", ".mov"}

_MAX_TREE_DEPTH = 2
_MAX_DIR_ITEMS = 12


def _format_compact_size(size_bytes: int) -> str:
    """Formats bytes into compact 1-2 token strings (e.g. 11.7 MB, 124 KB)."""
    if size_bytes < 1024:
        return f"{size_bytes} B"
    elif size_bytes < 1024 * 1024:
        return f"{size_bytes / 1024:.1f} KB"
    elif size_bytes < 1024 * 1024 * 1024:
        return f"{size_bytes / (1024 * 1024):.1f} MB"
    return f"{size_bytes / (1024 * 1024 * 1024):.1f} GB"


def _cluster_similar_files(files: List[Path]) -> Tuple[List[str], int, int]:
    """
    Groups sequences of similarly named/numbered files (e.g. img_dalle__1.png..img_dalle__16.png)
    to save tokens while preserving structural inventory.
    """
    from collections import defaultdict
    clusters = defaultdict(list)
    standalone = []

    for f in files:
        m = re.match(r'^(.*?)(\d+)(\.[a-zA-Z0-9]+)$', f.name)
        if m:
            prefix, _, ext = m.groups()
            clusters[(prefix, ext)].append(f)
        else:
            standalone.append(f)

    lines = []
    total_size = sum(f.stat().st_size for f in files if f.is_file())

    for (prefix, ext), cl_files in sorted(clusters.items()):
        if len(cl_files) >= 4:
            cl_size = sum(f.stat().st_size for f in cl_files)
            nums = []
            for cf in cl_files:
                m = re.search(r'\d+', cf.name)
                if m:
                    nums.append(int(m.group(0)))
            if nums:
                min_n, max_n = min(nums), max(nums)
                lines.append(f"{prefix}{min_n}{ext} .. {prefix}{max_n}{ext} ({len(cl_files)} {ext.lstrip('.').upper()} files, {_format_compact_size(cl_size)})")
            else:
                lines.append(f"{prefix}*{ext} ({len(cl_files)} files, {_format_compact_size(cl_size)})")
        else:
            standalone.extend(cl_files)

    for sf in standalone:
        s_sz = sf.stat().st_size if sf.is_file() else 0
        lines.append(f"{sf.name} ({_format_compact_size(s_sz)})")

    return lines, len(files), total_size


def _build_workspace_tree_r(
    directory: Path,
    workspace_root: Path,
    current_depth: int,
    collapsed_set: set,
    max_depth: int,
    max_items: int
) -> List[str]:
    if current_depth >= max_depth:
        return []

    lines = []
    try:
        raw_items = [p for p in directory.iterdir() if p.name not in _IGNORED_WS_DIRS and not p.name.startswith(".")]
    except Exception:
        return []

    subdirs = sorted([p for p in raw_items if p.is_dir()], key=lambda p: p.name.lower())
    files = sorted([p for p in raw_items if p.is_file() and p.suffix.lower() not in _IGNORED_WS_EXTS], key=lambda p: p.name.lower())

    indent = "  " * current_depth

    # 1. Render Subdirectories
    for d in subdirs:
        rel_dir = str(d.relative_to(workspace_root)).replace("\\", "/")
        try:
            d_files = [p for p in d.rglob("*") if p.is_file() and p.name not in _IGNORED_WS_DIRS and not p.name.startswith(".")]
            d_count = len(d_files)
            d_size = sum(p.stat().st_size for p in d_files)
            meta_str = f" ({d_count} items, {_format_compact_size(d_size)})" if d_count else ""
        except Exception:
            meta_str = ""

        if rel_dir in collapsed_set:
            lines.append(f"{indent}[📁 COLLAPSED] {d.name}/{meta_str}")
        elif current_depth + 1 >= max_depth:
            lines.append(f"{indent}[📁 DEEP] {d.name}/{meta_str}")
        else:
            lines.append(f"{indent}[📁] {d.name}/{meta_str}")
            lines.extend(_build_workspace_tree_r(d, workspace_root, current_depth + 1, collapsed_set, max_depth, max_items))

    # 2. Render Clustered Files
    if files:
        file_lines, total_f_cnt, total_f_sz = _cluster_similar_files(files)
        displayed_lines = file_lines[:max_items]

        for fl in displayed_lines:
            lines.append(f"{indent}├── {fl}")

        if len(file_lines) > max_items:
            overflow = len(file_lines) - max_items
            lines.append(f"{indent}└── ... (+{overflow} more files in this directory. Use tool_list_files to view)")

    return lines


def _build_workspace_context(workspace_path: Path, max_file_size: int = 12000, max_total_chars: int = 30000, collapsed_folders: Optional[set] = None) -> str:
    if not workspace_path or not workspace_path.exists():
        return ""

    collapsed_set = collapsed_folders or set()

    try:
        all_root_items = [p for p in workspace_path.iterdir() if p.name not in _IGNORED_WS_DIRS and not p.name.startswith(".")]
        total_items_count = len(all_root_items)
    except Exception:
        total_items_count = 0

    tree_entries = _build_workspace_tree_r(
        directory=workspace_path,
        workspace_root=workspace_path,
        current_depth=0,
        collapsed_set=collapsed_set,
        max_depth=_MAX_TREE_DEPTH,
        max_items=_MAX_DIR_ITEMS
    )

    if not tree_entries:
        return "=== WORKSPACE TREE ===\n(Workspace is empty)\n=== END WORKSPACE TREE ==="

    content_str = "\n".join(tree_entries)
    # Wrap inside preformatted ```text to guarantee literal line returns and prevent markdown horizontal collapsing
    return (
        f"=== WORKSPACE TREE ===\n"
        f"```text\n"
        f"Root: ./ ({total_items_count} items total)\n"
        f"{content_str}\n"
        f"```\n"
        f"=== END WORKSPACE TREE ==="
    )




def _normalize_messages(messages: List[Dict]) -> List[Dict]:
    """Ensure proper user/assistant alternation for OpenAI API."""
    if not messages:
        return messages

    normalized = []
    system_content_parts = []
    non_system_messages = []

    for msg in messages:
        if msg.get("role") == "system":
            content = msg.get("content", "")
            if isinstance(content, list):
                text_parts = [item.get("text", "") for item in content if item.get("type") == "text"]
                system_content_parts.append("\n".join(text_parts))
            else:
                system_content_parts.append(str(content))
        else:
            non_system_messages.append(msg)

    if system_content_parts:
        fused = "\n\n".join(p for p in system_content_parts if p.strip())
        if fused.strip():
            normalized.append({"role": "system", "content": fused})

    if non_system_messages:
        current_role = None
        current_content = []
        for msg in non_system_messages:
            role = msg.get("role")
            content = msg.get("content", "")
            if not content and not msg.get("images"):
                continue
            if role == current_role:
                if isinstance(content, list):
                    for item in content:
                        if isinstance(item, dict) and item.get("type") == "text":
                            current_content.append(item.get("text", ""))
                else:
                    current_content.append(str(content))
            else:
                if current_role is not None and current_content:
                    merged = "\n\n".join(c for c in current_content if c.strip())
                    if merged.strip():
                        normalized.append({"role": current_role, "content": merged})
                current_role = role
                current_content = []
                if isinstance(content, list):
                    for item in content:
                        if isinstance(item, dict) and item.get("type") == "text":
                            current_content.append(item.get("text", ""))
                else:
                    current_content.append(str(content))
        if current_role is not None and current_content:
            merged = "\n\n".join(c for c in current_content if c.strip())
            if merged.strip():
                normalized.append({"role": current_role, "content": merged})

    non_sys_start = -1
    for i, msg in enumerate(normalized):
        if msg.get("role") != "system":
            non_sys_start = i
            break
    if non_sys_start != -1 and non_sys_start < len(normalized):
        first_non_sys = normalized[non_sys_start]
        if first_non_sys.get("role") == "assistant":
            normalized.insert(non_sys_start, {"role": "user", "content": "Continue."})

    return normalized



# ===========================================================================
# RAGDataSource — Multi-source RAG Knowledge Base Schema
# ===========================================================================

@dataclass
class RAGDataSource:
    """
    Represents a named, described RAG data source with query resolution.
    """
    name: str
    description: str = ""
    query_fn: Optional[Callable] = None
    store: Optional[Any] = None
    auto_query: bool = True
    metadata: Dict[str, Any] = field(default_factory=dict)

    def query(self, query_text: str, **kwargs) -> Dict[str, Any]:
        if not self.query_fn:
            return {
                "success": False,
                "sources": [],
                "count": 0,
                "query": query_text,
                "datasource_name": self.name
            }
        try:
            raw = _call_query_engine(self.query_fn, query_text, store=self.store, **kwargs)
            return _normalise_raw(raw, query_text, self.name)
        except Exception as e:
            trace_exception(e)
            return {
                "success": False,
                "sources": [],
                "count": 0,
                "query": query_text,
                "error": str(e),
                "datasource_name": self.name
            }

    def to_dict(self) -> Dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "auto_query": self.auto_query,
            "metadata": self.metadata
        }

    @classmethod
    def from_dict(cls, data: Dict[str, Any]) -> "RAGDataSource":
        return cls(
            name=data.get("name", "knowledge_base"),
            description=data.get("description", ""),
            query_fn=data.get("query_fn") or data.get("source") or data.get("callable"),
            store=data.get("store") or data.get("ss"),
            auto_query=data.get("auto_query", True),
            metadata=data.get("metadata", {})
        )


def _call_query_engine(query_fn: Callable, query: str, store: Any = None, **kwargs) -> Any:
    """
    Dynamically calls query_fn matching signatures such as:
      - query_fn(query)
      - query_fn(query, ss, ...)
      - query_fn(query, store, **kwargs)
    """
    if not callable(query_fn):
        return str(query_fn)

    sig = None
    try:
        sig = inspect.signature(query_fn)
    except Exception:
        pass

    if sig:
        param_names = list(sig.parameters.keys())
        call_kwargs = {}

        if len(param_names) >= 2 and param_names[1] in ("ss", "store", "data_store", "storage", "database"):
            positional_args = [query, store]
            for k, v in kwargs.items():
                if k in param_names[2:]:
                    call_kwargs[k] = v
            try:
                return query_fn(*positional_args, **call_kwargs)
            except TypeError:
                pass

        for k, v in kwargs.items():
            if k in param_names:
                call_kwargs[k] = v

        if "ss" in param_names and "ss" not in call_kwargs and store is not None:
            call_kwargs["ss"] = store
        elif "store" in param_names and "store" not in call_kwargs and store is not None:
            call_kwargs["store"] = store

        has_var_keyword = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
        if has_var_keyword:
            call_kwargs.update(kwargs)
            if store is not None and "ss" not in call_kwargs:
                call_kwargs["ss"] = store

        try:
            return query_fn(query, **call_kwargs)
        except TypeError:
            if store is not None:
                try:
                    return query_fn(query, store)
                except TypeError:
                    return query_fn(query)
            return query_fn(query)
    else:
        if store is not None:
            try:
                return query_fn(query, store, **kwargs)
            except TypeError:
                try:
                    return query_fn(query, store)
                except TypeError:
                    return query_fn(query)
        try:
            return query_fn(query, **kwargs)
        except TypeError:
            return query_fn(query)


def _normalise_raw(raw: Any, query: str, source_label: str) -> Dict[str, Any]:
    """Normalizes raw RAG outputs (dicts, lists of chunks, strings) into standard format."""
    if isinstance(raw, dict) and "sources" in raw:
        if "success" not in raw:
            raw["success"] = True
        raw.setdefault("query", query)
        raw.setdefault("count", len(raw["sources"]))
        raw.setdefault("datasource_name", source_label)
        return raw

    if isinstance(raw, list):
        sources = []
        for chunk in raw:
            if isinstance(chunk, dict):
                if "error" in chunk and len(chunk) == 1 and not chunk.get("content"):
                    continue
                content = (
                    chunk.get("content") or
                    chunk.get("chunk_text") or
                    chunk.get("text") or
                    chunk.get("snippet") or
                    str(chunk)
                )
                title = (
                    chunk.get("title") or
                    chunk.get("name") or
                    (Path(chunk.get("file_path", "")).name if chunk.get("file_path") else "") or
                    source_label
                )
                score = chunk.get("score", chunk.get("similarity_percent", chunk.get("fused_score", chunk.get("value", 1.0))))
                try:
                    score = float(score)
                except (ValueError, TypeError):
                    score = 1.0

                sources.append({
                    "content":  content,
                    "score":    score,
                    "source":   title or source_label,
                    "metadata": chunk.get("document_metadata", chunk.get("metadata", {})),
                    "title":    title,
                    "datasource_name": source_label
                })
            else:
                sources.append({
                    "content": str(chunk),
                    "score": 1.0,
                    "source": source_label,
                    "metadata": {},
                    "title": source_label,
                    "datasource_name": source_label
                })
        return {
            "success": True,
            "sources": sources,
            "count": len(sources),
            "query": query,
            "datasource_name": source_label
        }

    text = str(raw) if raw is not None else ""
    return {
        "success": bool(text),
        "sources": [{"content": text, "score": 1.0, "source": source_label, "title": source_label, "datasource_name": source_label}] if text else [],
        "count":   1 if text else 0,
        "query":   query,
        "datasource_name": source_label
    }


# ===========================================================================
# AgentRole & CapabilityFlags
# ===========================================================================

class AgentRole:
    PROPOSER = "proposer"
    CRITIC = "critic"
    DEVIL_ADVOCATE = "devil_advocate"
    DOMAIN_EXPERT = "domain_expert"
    SYNTHESIZER = "synthesizer"
    MODERATOR = "moderator"
    IMPLEMENTER = "implementer"
    TESTER = "tester"
    NARRATOR = "narrator"
    PLAYER = "player"
    FREEFORM = "freeform"


@dataclass
class CapabilityFlags:
    """
    Controls what the agent is allowed to do.
    All dangerous capabilities default to False for safety.
    """
    # Code execution
    enable_code_execution: bool = False

    # File access
    enable_external_file_access: bool = False  # Access files outside workspace

    # Networking
    enable_networking: bool = False  # Internet/network tools

    # Multimodal bindings
    enable_image_generation: bool = True
    enable_image_editing: bool = False
    enable_tts: bool = False
    enable_stt: bool = False
    enable_ttm: bool = False  # Text-to-music
    enable_ttv: bool = False  # Text-to-video
    enable_connection: bool = False  # Send messages via a connection binding

    # Desktop UI automation (computer use)
    allow_computer_use: bool = False
    enable_computer_use: bool = False

    # Agentic features
    enable_sub_agents: bool = True
    enable_model_switching: bool = False
    enable_skill_creation: bool = True
    enable_skill_loading: bool = True

    # Skills display mode: "always_visible", "loadable", "mixed"
    skills_mode: str = "loadable"

    # Sub-agent limits
    max_sub_agent_depth: int = 3
    max_sub_agents_per_turn: int = 5

    # Workspace file tools (always enabled if workspace is configured)
    # These are not toggleable for security reasons — workspace tools are always safe
    enable_workspace_tools: bool = True  # tool_write_file, tool_read_file, tool_list_files

    def __post_init__(self):
        if self.allow_computer_use or self.enable_computer_use:
            self.allow_computer_use = True
            self.enable_computer_use = True

    def to_dict(self) -> Dict[str, Any]:
        return {
            "enable_code_execution": self.enable_code_execution,
            "enable_external_file_access": self.enable_external_file_access,
            "enable_networking": self.enable_networking,
            "enable_image_generation": self.enable_image_generation,
            "enable_image_editing": self.enable_image_editing,
            "enable_tts": self.enable_tts,
            "enable_stt": self.enable_stt,
            "enable_ttm": self.enable_ttm,
            "enable_ttv": self.enable_ttv,
            "enable_connection": self.enable_connection,
            "allow_computer_use": self.allow_computer_use,
            "enable_computer_use": self.enable_computer_use,
            "enable_sub_agents": self.enable_sub_agents,
            "enable_model_switching": self.enable_model_switching,
            "enable_skill_creation": self.enable_skill_creation,
            "enable_skill_loading": self.enable_skill_loading,
            "skills_mode": self.skills_mode,
            "max_sub_agent_depth": self.max_sub_agent_depth,
            "max_sub_agents_per_turn": self.max_sub_agents_per_turn,
        }


# ===========================================================================
# ToolsManager — Load and execute lollms-format tool scripts (existing, kept)
# ===========================================================================

class ToolsManager:
    SYSTEM_TOOLS_DIR = Path("app/tools")
    USER_TOOLS_DIR = Path.home() / ".lollms_hub" / "tools"

    def __init__(self, extra_dirs: Optional[List[Union[str, Path]]] = None):
        self._extra_dirs: List[Path] = [Path(d) for d in (extra_dirs or [])]
        self._loaded_modules: Dict[str, ModuleType] = {}

    @classmethod
    def ensure_dirs(cls):
        cls.SYSTEM_TOOLS_DIR.mkdir(parents=True, exist_ok=True)
        cls.USER_TOOLS_DIR.mkdir(parents=True, exist_ok=True)

    def _scan_paths(self) -> List[Path]:
        dirs = [self.SYSTEM_TOOLS_DIR, self.USER_TOOLS_DIR] + self._extra_dirs
        return [d for d in dirs if d.exists()]

    def list_available_files(self) -> List[Path]:
        files: set = set()
        for directory in self._scan_paths():
            for fp in directory.glob("*.py"):
                if fp.name == "__init__.py":
                    continue
                files.add(fp.resolve())
        return sorted(files, key=lambda p: p.name.lower())

    @staticmethod
    def parse_metadata(content: str) -> Dict[str, str]:
        meta = {"name": "Unnamed Tool Library", "description": "No description provided.", "icon": "🔧"}
        try:
            tree = ast.parse(content)
            for node in tree.body:
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name):
                            if target.id == "TOOL_LIBRARY_NAME":
                                meta["name"] = ast.literal_eval(node.value)
                            elif target.id == "TOOL_LIBRARY_DESC":
                                meta["description"] = ast.literal_eval(node.value)
                            elif target.id == "TOOL_LIBRARY_ICON":
                                meta["icon"] = ast.literal_eval(node.value)
        except Exception:
            pass
        return meta

    @staticmethod
    def get_tool_definitions(content: str) -> List[Dict[str, Any]]:
        tools: List[Dict[str, Any]] = []
        titles: Dict[str, str] = {}
        try:
            tree = ast.parse(content)
            for node in tree.body:
                if isinstance(node, ast.Assign):
                    for target in node.targets:
                        if isinstance(target, ast.Name) and target.id == "TOOL_TITLES":
                            titles = ast.literal_eval(node.value)
            for node in tree.body:
                if isinstance(node, ast.FunctionDef) and node.name.startswith("tool_"):
                    docstring = ast.get_docstring(node) or "No description provided."
                    params: Dict[str, Any] = {"type": "object", "properties": {}, "required": []}
                    arg_pattern = re.compile(
                        r'^\s*-\s+([\w_]+)\s*\(([\w_]+)(?:,\s*optional)?\):\s*(.*)',
                        re.MULTILINE | re.IGNORECASE,
                    )
                    for m in arg_pattern.finditer(docstring):
                        name, p_type, desc = m.groups()
                        p_type_map = {"str": "string", "int": "integer", "float": "number", "bool": "boolean", "dict": "object", "list": "array"}
                        params["properties"][name] = {"type": p_type_map.get(p_type.lower(), "string"), "description": desc.strip()}
                        if "optional" not in m.group(0).lower():
                            params["required"].append(name)
                    if not params["properties"]:
                        has_args = any((isinstance(arg, ast.arg) and arg.arg == "args") for arg in node.args.args)
                        if has_args:
                            params["properties"]["args"] = {"type": "object", "description": "Arguments for the tool"}
                    tools.append({"type": "function", "pretty_name": titles.get(node.name), "function": {"name": node.name, "description": docstring.split('\n\n')[0].strip(), "parameters": params}})
        except Exception:
            pass
        return tools

    def load_file(self, file_path: Union[str, Path]) -> ModuleType:
        fp = Path(file_path).resolve()
        key = str(fp)
        if key in self._loaded_modules:
            return self._loaded_modules[key]
        content = fp.read_text(encoding="utf-8")
        module_name = f"lollms_tools_{fp.stem}_{uuid.uuid4().hex[:8]}"
        module = ModuleType(module_name)
        module.__file__ = str(fp)
        try:
            exec(compile(content, str(fp), "exec"), module.__dict__)
        except TypeError as te:
            if "compile()" in str(te):
                ASCIIColors.warning(f"[ToolsManager] compile() signature error for {fp.name}. Falling back to direct exec. Error: {te}")
                exec(content, module.__dict__)
            else:
                raise
        if hasattr(module, "init_tools_library"):
            try:
                module.init_tools_library()
            except Exception as e:
                ASCIIColors.warning(f"Tool init failed for {fp.name}: {e}")
        self._loaded_modules[key] = module
        return module

    def get_callable_tools(self, file_path: Union[str, Path]) -> Dict[str, Callable]:
        module = self.load_file(file_path)
        return {name: getattr(module, name) for name in dir(module) if name.startswith("tool_") and callable(getattr(module, name))}

    def execute_tool(self, file_path: Union[str, Path], tool_name: str, args: Dict[str, Any]) -> Any:
        callables = self.get_callable_tools(file_path)
        if tool_name not in callables:
            raise ValueError(f"Tool '{tool_name}' not found in {file_path}")
        return callables[tool_name](args)

    def resolve_tool_file(self, tool_name: str) -> Optional[Path]:
        for fp in self.list_available_files():
            defs = self.get_tool_definitions(fp.read_text(encoding="utf-8"))
            for d in defs:
                if d["function"]["name"] == tool_name:
                    return fp
        return None

    def build_tool_specs(self, sources: List[Union[str, Path, Dict[str, Any]]]) -> List[Dict[str, Any]]:
        specs: List[Dict[str, Any]] = []
        for src in sources:
            if isinstance(src, dict):
                specs.append(src)
                continue
            fp = Path(src)
            if not fp.exists():
                raise FileNotFoundError(f"Tool file not found: {fp}")
            content = fp.read_text(encoding="utf-8")
            file_specs = self.get_tool_definitions(content)
            for s in file_specs:
                s["_source_file"] = str(fp.resolve())
            specs.extend(file_specs)
        return specs

    def build_inline_tools_dict(self, sources: List[Union[str, Path, Dict[str, Any]]]) -> Dict[str, Dict[str, Any]]:
        tools_dict: Dict[str, Dict[str, Any]] = {}
        for src in sources:
            if isinstance(src, dict):
                name = src.get("name", src.get("function", {}).get("name", "unknown"))
                tools_dict[name] = src
                continue
            fp = Path(src)
            if not fp.exists():
                raise FileNotFoundError(f"Tool file not found: {fp}")
            module = self.load_file(fp)
            callables = self.get_callable_tools(fp)
            for tool_name, fn in callables.items():
                doc = (fn.__doc__ or "").strip()
                params: List[Dict[str, Any]] = []
                arg_pattern = re.compile(r'^\s*-\s+([\w_]+)\s*\(([\w_]+)(?:,\s*optional)?\):\s*(.*)', re.MULTILINE | re.IGNORECASE)
                for m in arg_pattern.finditer(doc):
                    pname, ptype, pdesc = m.groups()
                    is_optional = "optional" in m.group(0).lower()
                    p_entry: Dict[str, Any] = {"name": pname, "type": ptype.lower(), "description": pdesc.strip()}
                    if is_optional:
                        p_entry["optional"] = True
                    params.append(p_entry)
                tools_dict[tool_name] = {"name": tool_name, "callable": fn, "parameters": params, "description": doc.split('\n\n')[0].strip() if doc else f"Execute {tool_name}", "_source_file": str(fp.resolve())}
        return tools_dict

    
# ===========================================================================
# SubAgentSpawner — Delegation to focused child agents
# ===========================================================================

class SubAgentSpawner:
    """
    Spawns child agents for sub-task delegation.
    Enforces recursion depth, per-turn spawn count limits, and cooperative cancellation.
    """

    def __init__(self, parent_agent: 'Agent', max_depth: int = 3, max_per_turn: int = 5):
        self.parent = parent_agent
        self.max_depth = max_depth
        self.max_per_turn = max_per_turn
        self._current_depth = 0
        self._spawned_this_turn = 0
        self.active_child_agent: Optional[LollmsPersonality] = None

    def reset_turn(self):
        self._spawned_this_turn = 0
        self.active_child_agent = None

    def set_depth(self, depth: int):
        self._current_depth = depth

    def cancel_active_child(self):
        """Immediately terminates any active running sub-agent."""
        if self.active_child_agent is not None:
            try:
                self.active_child_agent.cancel_generation()
            except Exception:
                pass

    def can_spawn(self) -> bool:
        return (
            not self.parent.is_generation_cancelled() and
            self._current_depth < self.max_depth and
            self._spawned_this_turn < self.max_per_turn
        )

    def spawn(
        self,
        instruction: str,
        personality_conditioning: Optional[str] = None,
        model_name: Optional[str] = None,
        temperature: float = 0.3,
        max_steps: int = 5,
        effort: Optional[str] = None,
        dynamic_effort: bool = False,
        **kwargs,
    ) -> Dict[str, Any]:
        """
        Spawns a child agent to perform a sub-task.
        The child shares the parent's workspace but has NO sub-agent capability
        (to prevent infinite recursion).

        Args:
            instruction: The specific task for the child agent.
            personality_conditioning: Custom system prompt for the child.
            model_name: Specific model to use (None = parent's model).
            temperature: Low temperature for focused work (default 0.3).
            max_steps: Maximum reasoning steps for the child (default 5).
            effort: Reasoning effort tier for the child ('none', 'low', 'medium', 'high').
            dynamic_effort: Whether child can adjust its reasoning effort dynamically.
        """
        if not self.can_spawn():
            return {
                "success": False,
                "error": f"Sub-agent spawn limit reached (depth: {self._current_depth}/{self.max_depth}, spawned: {self._spawned_this_turn}/{self.max_per_turn})."
            }

        self._spawned_this_turn += 1

        try:
            if self.parent.is_generation_cancelled():
                return {"success": False, "error": "Operation cancelled before sub-agent execution."}

            # ⛔ SINGLE SOURCE OF TRUTH for sub-agent capabilities.
            # Both the <agent> tag path (sub_agent_spawner.run_sub_agent) and
            # this in-process spawner path MUST produce identical confinement
            # flags. Divergence between the two was the root cause of the
            # infinite spawn chain bug (one path forgot enable_sub_agents=False).
            from lollms_client.lollms_agentic.sub_agent_spawner import (
                _build_worker_capabilities,
            )

            child_caps = _build_worker_capabilities()
            # Preserve the parent's code-execution grant (needed for real work)
            # but still refuse sub-agents / model switching / skill creation.
            if self.parent.capabilities is not None:
                child_caps.enable_code_execution = bool(
                    self.parent.capabilities.enable_code_execution
                )
                child_caps.enable_skill_loading = bool(
                    self.parent.capabilities.enable_skill_loading
                )

            # Authoritative Worker Sub-Agent Doctrine
            base_worker_prompt = (
                "=== WORKER SUB-AGENT OPERATING DOCTRINE (STRICT & MANDATORY) ===\n"
                "1. YOU ARE AN AUTONOMOUS SPECIALIST SUB-AGENT SPAWNED BY THE PRIMARY ORCHESTRATOR.\n"
                "2. NO HUMAN IN THE LOOP: You are running headlessly inside an isolated sub-task. You are strictly FORBIDDEN from asking the user questions, requesting human confirmation, or pausing for feedback. Make sound engineering assumptions and proceed!\n"
                "3. AUTONOMOUS ACTION MANDATE: Stating intent does nothing. You MUST immediately emit the functional XML tags (`<tool>`, `<artifact>`, `<unlock_file>`) in the same turn to execute code, read files, or write artifacts.\n"
                "4. FULL COMPLETION IN SILENCE: Complete all steps required for your assigned task thoroughly. Do not stop midway.\n"
                "5. REPORTING CONTRACT: When your task is finished, summarize all your actions, code written, and test results inside `<report>...</report>` and conclude with `<done/>` on a new line.\n"
                "=== END WORKER SUB-AGENT DOCTRINE ==="
            )

            conditioned_prompt = (
                f"{personality_conditioning.strip()}\n\n{base_worker_prompt}"
                if personality_conditioning
                else base_worker_prompt
            )

            # ── 🔄 DYNAMIC SUBTASK MODEL SELECTION & RESTORATION ──
            client = self.parent.lollms_client
            orig_model_alias = getattr(client, "_active_llm_alias", None)
            orig_model_name = getattr(getattr(client, "llm", None), "model_name", None)

            target_model_alias = (model_name or "").strip()
            model_switched = False

            if target_model_alias and client:
                try:
                    if hasattr(client, "llm_model_profiles_registry") and target_model_alias in client.llm_model_profiles_registry:
                        model_switched = client.switch_model(target_model_alias)
                        if model_switched:
                            ASCIIColors.success(f"[SubAgentSpawner] Subtask assigned model profile '{target_model_alias}'.")
                    elif hasattr(client, "switch_active_model"):
                        model_switched = client.switch_active_model(target_model_alias)
                        if model_switched:
                            ASCIIColors.success(f"[SubAgentSpawner] Subtask active model switched to '{target_model_alias}'.")
                except Exception as switch_err:
                    ASCIIColors.warning(f"[SubAgentSpawner] Subtask model switch failed ({switch_err}). Using parent model.")

            child_model_label = target_model_alias if model_switched else (orig_model_alias or orig_model_name or "parent model")

            try:
                child_agent = LollmsPersonality(
                    name=f"SubAgent_{self._spawned_this_turn}",
                    author="lollms_personality",
                    category="sub_agent",
                    description="A focused sub-agent spawned for a specific task.",
                    system_prompt=conditioned_prompt,
                    role=AgentRole.IMPLEMENTER,
                    workspace_path=self.parent.get_workspace_path(),
                    capabilities=child_caps,
                    skills_manager=self.parent.skills_manager,
                    model_params=self.parent.model_params,
                    max_tokens_per_turn=self.parent.max_tokens_per_turn,
                    memory_manager=None,
                    lollms_client=client,
                    _parent_depth=self._current_depth + 1,
                )

                # Grant workspace autonomy to child agent
                object.__setattr__(child_agent, "_git_autonomy_granted", True)

                self.active_child_agent = child_agent

                parent_cb = getattr(self.parent, '_active_streaming_callback', None)
                spawn_start_time = time.time()
                if parent_cb:
                    try:
                        parent_cb(
                            f"🤖 Spawning sub-agent '{child_agent.name}' (Model: {child_model_label}) for task:\n{instruction[:250]}...",
                            getattr(MSG_TYPE, "MSG_TYPE_WORKER_SPAWN_START", MSG_TYPE.MSG_TYPE_INFO),
                            {
                                "agent_name": child_agent.name,
                                "task": instruction,
                                "worker_index": self._spawned_this_turn,
                                "depth": self._current_depth + 1,
                                "max_depth": self.max_depth,
                                "max_steps": max_steps,
                                "model_name": child_model_label,
                                "effort": effort or "default",
                                "dynamic_effort": dynamic_effort,
                                "personality_conditioning": personality_conditioning or "Autonomous Worker Specialist",
                            }
                        )
                    except Exception:
                        pass

                def child_stream_relay(chunk: str, msg_type=None, meta=None) -> bool:
                    if self.parent.is_generation_cancelled() or child_agent.is_generation_cancelled():
                        child_agent.cancel_generation()
                        return False
                    if parent_cb is None:
                        return True
                    try:
                        m = dict(meta or {})
                        m["sub_agent"] = child_agent.name
                        m["model_name"] = child_model_label
                        # Relay tool, artifact, and info events live to the UI
                        if msg_type in (
                            MSG_TYPE.MSG_TYPE_TOOL_START, MSG_TYPE.MSG_TYPE_TOOL_END,
                            MSG_TYPE.MSG_TYPE_ARTEFACT_BUILD_START, MSG_TYPE.MSG_TYPE_ARTEFACT_BUILD_END,
                            MSG_TYPE.MSG_TYPE_INFO, MSG_TYPE.MSG_TYPE_THOUGHT_CHUNK
                        ):
                            return parent_cb(chunk, msg_type, m)
                        elif msg_type == MSG_TYPE.MSG_TYPE_CHUNK and not m.get("live_tool_chunk") and not m.get("was_processed"):
                            return parent_cb(chunk, MSG_TYPE.MSG_TYPE_CHUNK, m)
                    except Exception:
                        return True
                    return True

                task_wrapped_prompt = (
                    f"[ASSIGNED SUB-AGENT TASK]\n{instruction}\n\n"
                    "[EXECUTION DIRECTIVE]\n"
                    "Execute the task autonomously using your available tools and artifact tags.\n"
                    "Do NOT ask questions or await human approval. When complete, provide your summary inside `<report>...</report>` and end with `<done/>`."
                )

                # Execute child chat with live streaming relay
                result = child_agent.chat(
                    prompt=task_wrapped_prompt,
                    streaming_callback=child_stream_relay,
                    max_reasoning_steps=max_steps,
                    temperature=temperature,
                    use_internal_history=False,
                    reasoning_effort=effort,
                    dynamic_effort=dynamic_effort,
                    enable_shell=getattr(self.parent.capabilities, "enable_code_execution", True),
                    enable_workspace_tools=True,
                    enable_python_exec=True,
                )
            finally:
                self.active_child_agent = None
                # Restore parent model
                if model_switched and client:
                    try:
                        if orig_model_alias and hasattr(client, "switch_model"):
                            client.switch_model(orig_model_alias)
                        elif orig_model_name and hasattr(client, "switch_active_model"):
                            client.switch_active_model(orig_model_name)
                        ASCIIColors.info(f"[SubAgentSpawner] Restored primary model to '{orig_model_alias or orig_model_name}'.")
                    except Exception:
                        pass

            spawn_elapsed = time.time() - spawn_start_time
            if parent_cb:
                try:
                    parent_cb(
                        f"✅ Sub-agent '{child_agent.name}' completed in {result.get('rounds', 0)} round(s).",
                        getattr(MSG_TYPE, "MSG_TYPE_WORKER_SPAWN_END", MSG_TYPE.MSG_TYPE_INFO),
                        {
                            "agent_name": child_agent.name,
                            "task": instruction,
                            "rounds": result.get("rounds", 0),
                            "tools_count": len(result.get("tool_calls", [])),
                            "success": not result.get("was_cancelled", False),
                            "report_digest": result.get("response", ""),
                            "elapsed_seconds": round(spawn_elapsed, 1),
                            "worker_index": self._spawned_this_turn,
                        }
                    )
                except Exception:
                    pass

            child_response = result.get("response", "")
            child_tool_calls = result.get("tool_calls", [])

            return {
                "success": True,
                "output": child_response,
                "child_tool_calls": child_tool_calls,
                "child_rounds": result.get("rounds", 0),
                "prompt_injection": f"\n\n=== 🧠 SUB-AGENT REPORT ===\nThe sub-agent completed: '{instruction[:100]}...'\n\n{child_response}\n=== END SUB-AGENT REPORT ===",
            }

        except Exception as e:
            trace_exception(e)
            return {
                "success": False,
                "error": f"Sub-agent spawn failed: {e}",
                "traceback": traceback.format_exc(),
            }


# ===========================================================================
# ModelSwitcher — On-the-fly model switching
# ===========================================================================

class ModelSwitcher:
    """
    Allows the agent to switch between models during a session.
    Uses the LLM binding's mount/load capabilities.
    """

    def __init__(self, client: 'LollmsClient'):
        self.client = client
        self._original_model: Optional[str] = None
        self._current_model: Optional[str] = None
        self._available_models: List[str] = []

    def _get_llm(self):
        return getattr(self.client, 'llm', None)

    def list_models(self) -> List[str]:
        """Lists available models from the binding."""
        llm = self._get_llm()
        if not llm:
            return []

        # Try different methods based on binding type
        if hasattr(llm, 'list_models'):
            try:
                return llm.list_models()
            except Exception:
                pass

        if hasattr(llm, 'available_models'):
            try:
                return llm.available_models
            except Exception:
                pass

        # For local bindings with a models directory
        if hasattr(llm, 'models_path'):
            try:
                models_dir = Path(llm.models_path)
                if models_dir.exists():
                    exts = {'.gguf', '.bin', '.onnx', '.pt', '.safetensors'}
                    return [f.name for f in models_dir.iterdir() if f.is_file() and f.suffix.lower() in exts]
            except Exception:
                pass

        return self._available_models

    def get_current_model(self) -> str:
        llm = self._get_llm()
        if llm:
            return getattr(llm, 'model_name', 'unknown')
        return 'unknown'

    def switch_model(self, model_name: str) -> Dict[str, Any]:
        """
        Switches to a different model.
        For local bindings: unloads current model and loads the new one.
        For remote bindings: updates the model_name parameter.
        """
        llm = self._get_llm()
        if not llm:
            return {"success": False, "error": "No LLM binding available."}

        # Store original model for restoration
        if self._original_model is None:
            self._original_model = getattr(llm, 'model_name', None)

        try:
            # For local bindings with load_model/unload_model
            if hasattr(llm, 'unload_model') and hasattr(llm, 'load_model'):
                # Shared-server-aware bindings (llama_cpp_server: registry-based
                # attach + LRU capacity) MUST NOT be force-unloaded here —
                # unload_model() with no args kills EVERY running server of the
                # binding, including one another lollms-code instance is using.
                # Such bindings attach to an already-running model or evict the
                # LRU themselves when capacity requires it.
                _supports_sharing = (
                    hasattr(llm, 'is_model_loaded')
                    and hasattr(llm, 'get_loaded_models')
                )
                if not _supports_sharing:
                    try:
                        llm.unload_model()
                    except Exception:
                        pass
                success = llm.load_model(model_name)
                if not success:
                    # Try to restore original
                    if self._original_model:
                        try:
                            llm.load_model(self._original_model)
                        except Exception:
                            pass
                    return {"success": False, "error": f"Failed to load model '{model_name}'."}
                self._current_model = model_name
                return {
                    "success": True,
                    "output": f"Switched to model '{model_name}'.",
                    "current_model": model_name,
                }

            # For remote bindings, just set model_name
            elif hasattr(llm, 'model_name'):
                old_model = llm.model_name
                llm.model_name = model_name
                self._current_model = model_name
                return {
                    "success": True,
                    "output": f"Switched from '{old_model}' to '{model_name}'.",
                    "current_model": model_name,
                }

            else:
                return {"success": False, "error": "Binding does not support model switching."}

        except Exception as e:
            trace_exception(e)
            return {"success": False, "error": f"Model switch failed: {e}"}

    def restore_original_model(self) -> Dict[str, Any]:
        """Restores the original model if it was switched."""
        if self._original_model and self._current_model != self._original_model:
            return self.switch_model(self._original_model)
        return {"success": True, "output": "No restoration needed."}        



# ===========================================================================
# BindingToolsBuilder — Exposes lollms_client bindings as callable tools
# ===========================================================================

# ── BINDING-CONFIGURATION ADMISSION HELPERS ────────────────────────────────
# Single source of truth for "may a binding-type tool be exposed?".
# A modality tool is admitted ONLY when ALL three conditions hold:
#   1. the binding is CONFIGURED (a live binding object or a declared model
#      profile registry for that modality),
#   2. a DEFAULT model profile is available (a profile flagged is_default —
#      when profiles are declared, one of them must be the default; a host
#      with a directly-mounted binding and no registry needs no profile),
#   3. the capability TOGGLE is on.
# Shared by BindingToolsBuilder (personality chat) and ChatMixin
# (_resolve_active_tools of the discussion chat) so both surfaces agree.
_MODALITY_TOGGLE_FLAGS = {
    "tti": "enable_image_generation",
    "tts": "enable_tts",
    "stt": "enable_stt",
    "ttm": "enable_ttm",
    "ttv": "enable_ttv",
    "connection": "enable_connection",
}

# Documented legacy aliases the WebUI (and long-standing callers) still send.
# A modality is ON when ANY of its names is truthy; it is OFF only when one of
# them is explicitly falsy. Without this mapping the webui's documented flags
# (`enable_synthesize_speech`, `enable_generate_music`, …) were read as "no
# toggle", which silently denied every modality except TTI (the one that
# defaulted True) — the reported "I don't have a speech-to-text tool".
_MODALITY_TOGGLE_ALIASES = {
    "tti": ("enable_image_generation", "enable_image_editing"),
    "tts": ("enable_tts", "enable_synthesize_speech"),
    "stt": ("enable_stt",),
    "ttm": ("enable_ttm", "enable_generate_music", "enable_edit_music"),
    "ttv": ("enable_ttv", "enable_generate_video", "enable_edit_video"),
    "connection": ("enable_connection",),
}


def _modality_profile_has_default(registry: Any) -> bool:
    """True when at least one model profile in ``registry`` is flagged default.

    Accepts both dict-shaped profiles (``{"is_default": True}``) and profile
    objects exposing an ``is_default`` attribute. A non-mapping registry (mock,
    lazily-built placeholder) is treated as "no registry declared".
    """
    if not registry or not isinstance(registry, dict):
        return False
    for profile in registry.values():
        if isinstance(profile, dict):
            if profile.get("is_default"):
                return True
        elif getattr(profile, "is_default", False):
            return True
    return False


def _modality_registry_is_usable(registry: Any) -> bool:
    """True when the registry holds at least one profile the core would mount.

    ``LollmsClient.ensure_<modality>()`` picks the ``is_default`` profile, and
    when nothing is flagged default it falls back to the FIRST profile. A
    registry with any profile is therefore usable — requiring an explicit
    ``is_default`` flag would hide a perfectly working, ACTIVE binding whose
    DEFAULT slot the user never filled in (the reported "no TTS engine" case).
    """
    if not registry or not isinstance(registry, dict):
        return False
    return len(registry) > 0


def _modality_is_configured(client: Any, modality: str) -> bool:
    """True when ``modality`` has a live binding object or a profile registry."""
    if client is None:
        return False
    if getattr(client, modality, None) is not None:
        return True
    registry = getattr(client, f"{modality}_model_profiles_registry", None)
    return bool(registry) and isinstance(registry, dict)


def _modality_has_default_profile(client: Any, modality: str) -> bool:
    """True when the modality has a model profile the core can actually mount.

    A declared registry must hold at least one profile: the core prefers an
    ``is_default`` profile and falls back to the first one, so an ACTIVE binding
    with an unset DEFAULT slot is still usable. When no registry is declared at
    all (directly-mounted legacy host) the live binding object IS the default.
    """
    registry = getattr(client, f"{modality}_model_profiles_registry", None)
    if registry and isinstance(registry, dict):
        return _modality_registry_is_usable(registry)
    return getattr(client, modality, None) is not None


def is_binding_tool_admitted(client: Any, modality: str, toggle: Any) -> bool:
    """Admission gate for one modality's tool(s): toggle AND binding AND default profile."""
    if not toggle:
        return False
    if not _modality_is_configured(client, modality):
        return False
    return _modality_has_default_profile(client, modality)


def resolve_modality_toggles(kwargs: Any) -> Dict[str, bool]:
    """Extract the per-binding-type capability toggles from a ``**kwargs`` bag.

    Modality toggles are legacy-compat flags absorbed by ``**kwargs`` on
    ``chat()`` (never declared parameters). Callers that need them pass their
    kwargs here so the flag literals live in ONE place, keeping the chat
    resolver modality-agnostic.
    """
    source = kwargs if isinstance(kwargs, dict) else {}
    toggles: Dict[str, bool] = {}
    for modality, flag in _MODALITY_TOGGLE_FLAGS.items():
        names = _MODALITY_TOGGLE_ALIASES.get(modality, (flag,))
        # Explicit value wins — the first name present in the bag decides.
        decided = None
        for name in names:
            if name in source and source[name] is not None:
                decided = bool(source[name])
                break
        if decided is None:
            # No flag supplied (the webui only knows the legacy media names,
            # and knows no STT switch at all): default ON. The admission gate
            # still requires a configured binding + a profile, so an
            # unconfigured modality can never be admitted by this default.
            decided = True
        toggles[modality] = decided
    return toggles


class BindingToolsBuilder:
    """
    Builds callable tools from lollms_client's multimodal bindings (TTI, TTS, STT, etc.).
    Each tool is only registered if the corresponding binding is CONFIGURED, a DEFAULT
    model profile exists for it, and the matching capability toggle is enabled.
    """

    @staticmethod
    def build_tools(
        client: Any,
        capabilities: Optional["CapabilityFlags"] = None,
        workspace_path: Optional[Path] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """
        DEPRECATED — the multimodal modality tools now live as LCP toolsets
        (``lcp/default_tools/tts_tools``, ``stt_tools``, ``ttm_tools``,
        ``song_tools``, ``ttv_tools``, ``connection_tools``,
        ``image_editing_tools``), mounted by the chat layer. This builder is
        kept for the personality tier and backward compatibility; new code
        should rely on the LCP toolset surface instead.

        Build callable tools for all enabled binding types. Always returns a
        dict (never ``None``) so callers can safely iterate / ``.update()`` it.
        """
        tools: Dict[str, Any] = {}
        if client is None:
            return tools

        def _enabled(flag: str, default: bool = False) -> bool:
            if capabilities is None:
                return default
            return bool(getattr(capabilities, flag, default))

        # ── TTI (text-to-image): generate + edit, admitted independently ──
        # `enable_image_editing` follows generation when the caller left it unset.
        _image_editing_toggle = getattr(capabilities, "enable_image_editing", None)
        if _image_editing_toggle is None:
            _image_editing_toggle = _enabled("enable_image_generation", True)
        if is_binding_tool_admitted(client, "tti", _enabled("enable_image_generation", True)):
            tools["tool_generate_image"] = BindingToolsBuilder._make_tti_generate_tool(
                client, workspace_path
            )
        if is_binding_tool_admitted(client, "tti", _image_editing_toggle):
            tools["tool_edit_image"] = BindingToolsBuilder._make_tti_edit_tool(
                client, workspace_path
            )

        # ── TTS (text-to-speech) ──
        if is_binding_tool_admitted(client, "tts", _enabled("enable_tts")):
            tools["tool_text_to_speech"] = BindingToolsBuilder._make_tts_tool(
                getattr(client, "tts", None), workspace_path
            )

        # ── STT (speech-to-text) ──
        if is_binding_tool_admitted(client, "stt", _enabled("enable_stt")):
            tools["tool_speech_to_text"] = BindingToolsBuilder._make_stt_tool(
                getattr(client, "stt", None), workspace_path
            )

        # ── TTM (text-to-music): music + song under one toggle ──
        if is_binding_tool_admitted(client, "ttm", _enabled("enable_ttm")):
            _ttm = getattr(client, "ttm", None)
            tools["tool_generate_music"] = BindingToolsBuilder._make_ttm_tool(
                _ttm, workspace_path
            )
            tools["tool_generate_song"] = BindingToolsBuilder._make_song_tool(
                _ttm, workspace_path
            )

        # ── TTV (text-to-video) ──
        if is_binding_tool_admitted(client, "ttv", _enabled("enable_ttv")):
            tools["tool_generate_video"] = BindingToolsBuilder._make_ttv_tool(
                getattr(client, "ttv", None), workspace_path
            )

        # ── Connection (message dispatch) — fail-closed behind its own toggle ──
        if is_binding_tool_admitted(client, "connection", _enabled("enable_connection")):
            tools["tool_send_connection"] = BindingToolsBuilder._make_connection_tool(
                client
            )

        return tools

    @staticmethod
    def _make_rag_binding_tools(client, workspace_path: Optional[Path]) -> Dict[str, Any]:
        """Exposes native RAG data store operations as callable agent tools."""
        tools = {}

        def tool_query_rag(query: str, store_alias: str = "", top_k: int = 5, hybrid: bool = True) -> dict:
            """
            Query the active RAG knowledge base for semantically relevant document excerpts,
            facts, or technical guidelines.

            Args:
                query (str): The search keywords or question.
                store_alias (str, optional): Target knowledge store profile alias. Uses default store if empty.
                top_k (int, optional): Maximum number of matching excerpts to return. Defaults to 5.
                hybrid (bool, optional): If True (default), fuses dense semantic vector search with sparse BM25.
            """
            try:
                results = client.query_rag(query, top_k=top_k, store_alias=store_alias or None, hybrid=hybrid)
                if not results:
                    return {"success": True, "output": f"No matching documents found in RAG store for '{query}'."}

                output_parts = [f"Found {len(results)} relevant excerpt(s) in RAG store:"]
                for idx, r in enumerate(results, 1):
                    src = r.get("source") or r.get("title") or "Document"
                    score = r.get("relevance_percent", r.get("score", ""))
                    score_str = f" ({score:.1f}% relevance)" if isinstance(score, (int, float)) else ""
                    content = r.get("content", "").strip()
                    output_parts.append(f"[{idx}] {src}{score_str}:\n{content}\n")

                return {
                    "success": True,
                    "count": len(results),
                    "output": "\n".join(output_parts)
                }
            except Exception as e:
                return {"success": False, "error": f"RAG query failed: {e}"}

        def tool_sparql_query(sparql_query: str, store_alias: str = "") -> dict:
            """
            Execute a W3C SPARQL 1.1 query (SELECT, ASK, CONSTRUCT) against the RAG knowledge graph.

            Args:
                sparql_query (str): The W3C SPARQL 1.1 query string.
                store_alias (str, optional): Target knowledge store profile alias.
            """
            try:
                res = client.query_sparql(sparql_query, store_alias=store_alias or None)
                if isinstance(res, dict) and "results" in res and "bindings" in res["results"]:
                    bindings = res["results"]["bindings"]
                    if not bindings:
                        return {"success": True, "output": "SPARQL query executed successfully (0 matching bindings)."}
                    lines = [f"SPARQL Results ({len(bindings)} binding(s)):"]
                    for b in bindings[:25]:
                        row_items = [f"{var}: {info.get('value', '')}" for var, info in b.items()]
                        lines.append("  • " + " | ".join(row_items))
                    if len(bindings) > 25:
                        lines.append(f"  ... (+{len(bindings) - 25} more bindings)")
                    return {"success": True, "output": "\n".join(lines)}
                elif isinstance(res, dict) and "boolean" in res:
                    return {"success": True, "output": f"SPARQL ASK Result: {res['boolean']}"}
                else:
                    import json
                    return {"success": True, "output": json.dumps(res, indent=2, default=str)}
            except Exception as e:
                return {"success": False, "error": f"SPARQL execution failed: {e}"}

        def tool_add_document_to_rag(file_name: str, store_alias: str = "") -> dict:
            """
            Ingests a file from the workspace into the RAG knowledge base.
            Supports .pdf, .docx, .xlsx, .csv, .md, .txt, and code files.

            Args:
                file_name (str): Path or filename of the document in the workspace.
                store_alias (str, optional): Target knowledge store profile alias.
            """
            try:
                p = Path(file_name)
                if not p.exists() and workspace_path:
                    p = workspace_path / file_name

                if not p.exists():
                    return {"success": False, "error": f"File '{file_name}' not found in workspace."}

                ok = client.add_document_to_rag(p, store_alias=store_alias or None)
                if ok:
                    return {"success": True, "output": f"Document '{p.name}' successfully indexed into RAG store."}
                return {"success": False, "error": f"Failed to ingest document '{p.name}'."}
            except Exception as e:
                return {"success": False, "error": f"RAG ingestion failed: {e}"}

        def tool_get_rag_info(store_alias: str = "") -> dict:
            """
            Inspects diagnostic information about the active RAG store (total documents, chunks, vectorizer, and graph stats).

            Args:
                store_alias (str, optional): Target knowledge store profile alias.
            """
            try:
                info_data = client.get_rag_info(store_alias=store_alias or None)
                import json
                return {"success": True, "output": json.dumps(info_data, indent=2, default=str)}
            except Exception as e:
                return {"success": False, "error": f"Failed to get RAG info: {e}"}

        tools["tool_query_rag"] = {
            "name": "tool_query_rag",
            "description": "Query the RAG knowledge store for semantically relevant document excerpts and facts.",
            "parameters": [
                {"name": "query", "type": "str", "description": "The search query or keywords."},
                {"name": "store_alias", "type": "str", "description": "Target store alias (default = active).", "optional": True},
                {"name": "top_k", "type": "int", "description": "Maximum excerpts to return (default 5).", "optional": True},
                {"name": "hybrid", "type": "bool", "description": "Fuse dense vectors with sparse BM25 (default True).", "optional": True},
            ],
            "callable": tool_query_rag,
        }

        tools["tool_sparql_query"] = {
            "name": "tool_sparql_query",
            "description": "Execute a W3C SPARQL 1.1 query (SELECT, ASK, CONSTRUCT) against the RAG knowledge graph.",
            "parameters": [
                {"name": "sparql_query", "type": "str", "description": "W3C SPARQL 1.1 query string."},
                {"name": "store_alias", "type": "str", "description": "Target store alias (default = active).", "optional": True},
            ],
            "callable": tool_sparql_query,
        }

        tools["tool_add_document_to_rag"] = {
            "name": "tool_add_document_to_rag",
            "description": "Ingest and index a document file from the workspace into the RAG knowledge store.",
            "parameters": [
                {"name": "file_name", "type": "str", "description": "Path of the file to index."},
                {"name": "store_alias", "type": "str", "description": "Target store alias (default = active).", "optional": True},
            ],
            "callable": tool_add_document_to_rag,
        }

        tools["tool_get_rag_info"] = {
            "name": "tool_get_rag_info",
            "description": "Inspect diagnostic metadata and statistics of the RAG knowledge store.",
            "parameters": [
                {"name": "store_alias", "type": "str", "description": "Target store alias (default = active).", "optional": True},
            ],
            "callable": tool_get_rag_info,
        }

        return tools

    @staticmethod
    def _make_tti_generate_tool(client, workspace_path: Optional[Path]) -> Dict[str, Any]:
        def tool_generate_image(prompt: str, width: int = 1024, height: int = 1024, file_name: str = "") -> dict:
            """
            Generate an image from a text prompt using the Text-to-Image binding.

            Args:
                prompt (str): Detailed English prompt describing the image to generate.
                width (int, optional): Image width in pixels. Defaults to 1024.
                height (int, optional): Image height in pixels. Defaults to 1024.
                file_name (str, optional): Output filename (without extension). Auto-generated if empty.
            """
            try:
                tti_binding = getattr(client, 'tti', None)
                if tti_binding is None:
                    tti_registry = getattr(client, 'tti_model_profiles_registry', None)
                    if tti_registry:
                        default_alias = next((a for a, p in tti_registry.items() if p.is_default), None)
                        if default_alias and hasattr(client, 'switch_tti'):
                            client.switch_tti(default_alias)
                        tti_binding = getattr(client, 'tti', None)
                if tti_binding is None:
                    return {"success": False, "error": "No TTI binding available. Configure tti_binding_name or tti_model_profiles."}
                img_bytes = tti_binding.generate_image(prompt=prompt, width=width, height=height)
                if not img_bytes:
                    return {"success": False, "error": "Image generation returned no data."}

                fname = file_name or f"generated_image_{uuid.uuid4().hex[:6]}"
                if not fname.endswith(".png"):
                    fname += ".png"

                save_path = Path(fname)
                if workspace_path:
                    save_path = workspace_path / fname
                save_path.parent.mkdir(parents=True, exist_ok=True)
                save_path.write_bytes(img_bytes)

                img_b64 = base64.b64encode(img_bytes).decode('utf-8')
                return {
                    "success": True,
                    "output": f"Image generated and saved as '{fname}'.",
                    "image_filename": fname,
                    "image_b64": img_b64,
                    "prompt_injection": f"\n\n✅ **Image Generated:** `{fname}`\nReference it in your response."
                }
            except Exception as e:
                return {"success": False, "error": f"Image generation failed: {e}"}

        return {
            "name": "tool_generate_image",
            "description": "Generate an image from a text prompt using the Text-to-Image (TTI) binding. The image is saved to the workspace.",
            "parameters": [
                {"name": "prompt", "type": "str", "description": "Detailed English prompt describing the image."},
                {"name": "width", "type": "int", "description": "Image width in pixels (default 1024).", "optional": True},
                {"name": "height", "type": "int", "description": "Image height in pixels (default 1024).", "optional": True},
                {"name": "file_name", "type": "str", "description": "Output filename without extension (auto-generated if empty).", "optional": True},
            ],
            "callable": tool_generate_image,
        }

    @staticmethod
    def _make_tti_edit_tool(client, workspace_path: Optional[Path]) -> Dict[str, Any]:
        def tool_edit_image(prompt: str, image_file_name: str = "") -> dict:
            """
            Edit an existing image in the workspace using a text prompt.

            Args:
                prompt (str): Detailed English prompt describing the edits to apply.
                image_file_name (str): Filename of the image to edit (in the workspace).
            """
            try:
                tti_binding = getattr(client, 'tti', None)
                if tti_binding is None:
                    tti_registry = getattr(client, 'tti_model_profiles_registry', None)
                    if tti_registry:
                        default_alias = next((a for a, p in tti_registry.items() if p.is_default), None)
                        if default_alias and hasattr(client, 'switch_tti'):
                            client.switch_tti(default_alias)
                        tti_binding = getattr(client, 'tti', None)
                if tti_binding is None:
                    return {"success": False, "error": "No TTI binding available. Configure tti_binding_name or tti_model_profiles."}
                # Load source image
                source_b64 = None
                if image_file_name:
                    img_path = Path(image_file_name)
                    if not img_path.exists() and workspace_path:
                        img_path = workspace_path / image_file_name
                    if img_path.exists():
                        raw = img_path.read_bytes()
                        source_b64 = base64.b64encode(raw).decode('utf-8')

                if not source_b64:
                    return {"success": False, "error": f"Source image '{image_file_name}' not found in workspace."}

                img_bytes = tti_binding.edit_image(images=source_b64, prompt=prompt)
                if not img_bytes:
                    return {"success": False, "error": "Image edit returned no data."}

                fname = f"edited_image_{uuid.uuid4().hex[:6]}.png"
                save_path = Path(fname)
                if workspace_path:
                    save_path = workspace_path / fname
                save_path.write_bytes(img_bytes)

                return {
                    "success": True,
                    "output": f"Image edited and saved as '{fname}'.",
                    "image_filename": fname,
                }
            except Exception as e:
                return {"success": False, "error": f"Image edit failed: {e}"}

        return {
            "name": "tool_edit_image",
            "description": "Edit an existing image in the workspace using a text prompt via the TTI binding.",
            "parameters": [
                {"name": "prompt", "type": "str", "description": "Detailed prompt describing the edits."},
                {"name": "image_file_name", "type": "str", "description": "Filename of the source image in the workspace."},
            ],
            "callable": tool_edit_image,
        }

    @staticmethod
    def _make_tts_tool(tts_binding, workspace_path: Optional[Path]) -> Dict[str, Any]:
        def tool_text_to_speech(text: str = "", voice: str = "", language: str = "en", file_name: str = "") -> dict:
            """
            Convert text to speech audio using the TTS binding.

            Args:
                text (str): The text to synthesize into speech.
                voice (str, optional): Voice name to use (binding-specific).
                language (str, optional): Language code (e.g., 'en', 'fr'). Defaults to 'en'.
                file_name (str, optional): Output filename (without extension). Auto-generated if empty.
            """
            # Self-heal: the model sometimes emits an argument-less/empty-arg
            # call (<tool_text_to_speech/>). Coerce to a clean error dict instead
            # of crashing the whole tool dispatch with a TypeError.
            text = text if isinstance(text, str) else ""
            if not text.strip():
                return {"success": False, "error": "TTS failed: no text provided to synthesize."}
            try:
                audio_bytes = tts_binding.generate_audio(text=text, voice=voice or None, language=language)
                if not audio_bytes:
                    return {"success": False, "error": "TTS returned no audio data."}

                fname = file_name or f"speech_{uuid.uuid4().hex[:6]}"
                if not fname.endswith(".wav"):
                    fname += ".wav"

                save_path = Path(fname)
                if workspace_path:
                    save_path = workspace_path / fname
                save_path.parent.mkdir(parents=True, exist_ok=True)
                save_path.write_bytes(audio_bytes)

                return {
                    "success": True,
                    "output": f"Audio generated and saved as '{fname}'.",
                    "audio_filename": fname,
                }
            except Exception as e:
                return {"success": False, "error": f"TTS failed: {e}"}

        return {
            "name": "tool_text_to_speech",
            "description": "Convert text to speech audio using the Text-to-Speech (TTS) binding. Audio is saved as a WAV file.",
            "parameters": [
                {"name": "text", "type": "str", "description": "The text to synthesize."},
                {"name": "voice", "type": "str", "description": "Voice name (binding-specific, optional).", "optional": True},
                {"name": "language", "type": "str", "description": "Language code (default 'en').", "optional": True},
                {"name": "file_name", "type": "str", "description": "Output filename without extension (auto-generated if empty).", "optional": True},
            ],
            "callable": tool_text_to_speech,
        }

    @staticmethod
    def _make_stt_tool(stt_binding, workspace_path: Optional[Path]) -> Dict[str, Any]:
        def tool_speech_to_text(
            audio_file_name: str,
            timestamps: bool = False,
            diarize: bool = False,
        ) -> dict:
            """
            Transcribe speech from an audio file to text using the STT binding.

            Args:
                audio_file_name (str): Filename of the audio file in the workspace.
                timestamps (bool, optional): Prefix each line with its [HH:MM:SS] offset.
                diarize (bool, optional): Group turns into <Speaker N> blocks.
            """
            try:
                audio_path = Path(audio_file_name)
                if not audio_path.exists() and workspace_path:
                    audio_path = workspace_path / audio_file_name
                if not audio_path.exists():
                    return {"success": False, "error": f"Audio file '{audio_file_name}' not found."}

                binding = stt_binding
                # The binding mounts lazily on some hosts — never assume it is live.
                if binding is None:
                    return {"success": False, "error": "No STT binding mounted."}

                transcript = ""
                # Canonical STT API: transcribe_audio (real bindings never expose
                # the historical transcribe(audio=...) shape this used to probe).
                if diarize and callable(getattr(binding, "transcribe_audio_with_diarization", None)):
                    segments = binding.transcribe_audio_with_diarization(str(audio_path))
                    if not isinstance(segments, list):
                        segments = []
                    from lollms_client.lollms_stt_binding import compose_transcript
                    transcript = compose_transcript(
                        segments, timestamp=timestamps, granularity="seconds", diarize=True)
                else:
                    for method_name in ("transcribe_audio", "speech_to_text", "transcribe"):
                        method = getattr(binding, method_name, None)
                        if callable(method):
                            try:
                                transcript = method(
                                    str(audio_path),
                                    timestamp=timestamps,
                                    time_granularity="seconds",
                                )
                            except TypeError:
                                transcript = method(audio=audio_path.read_bytes())
                            break
                transcript = str(transcript or "").strip()
                if not transcript:
                    return {"success": False, "error": "Transcription produced no text."}
                return {
                    "success": True,
                    "output": f"Transcription: {transcript}",
                    "transcript": transcript,
                }
            except Exception as e:
                return {"success": False, "error": f"STT failed: {e}"}

        return {
            "name": "tool_speech_to_text",
            "description": (
                "Transcribe speech from an audio file in the workspace to text using the "
                "STT binding. Optional timestamps ([HH:MM:SS]) and speaker diarization."
            ),
            "parameters": [
                {"name": "audio_file_name", "type": "str", "description": "Filename of the audio file in the workspace."},
                {"name": "timestamps", "type": "bool", "description": "Prefix each line with its [HH:MM:SS] offset.", "optional": True},
                {"name": "diarize", "type": "bool", "description": "Group turns by speaker into <Speaker N> blocks.", "optional": True},
            ],
            "callable": tool_speech_to_text,
        }

    @staticmethod
    def _make_ttm_tool(ttm_binding, workspace_path: Optional[Path]) -> Dict[str, Any]:
        def tool_generate_music(prompt: str, duration: int = 10, file_name: str = "") -> dict:
            """
            Generate music from a text prompt using the TTM binding.

            Args:
                prompt (str): Description of the music to generate.
                duration (int, optional): Duration in seconds. Defaults to 10.
                file_name (str, optional): Output filename (without extension). Auto-generated if empty.
            """
            try:
                audio_bytes = ttm_binding.generate_music(prompt=prompt, duration=duration)
                if not audio_bytes:
                    return {"success": False, "error": "TTM returned no audio data."}

                fname = file_name or f"music_{uuid.uuid4().hex[:6]}"
                if not fname.endswith(".wav"):
                    fname += ".wav"

                save_path = Path(fname)
                if workspace_path:
                    save_path = workspace_path / fname
                save_path.write_bytes(audio_bytes)

                return {
                    "success": True,
                    "output": f"Music generated and saved as '{fname}'.",
                    "audio_filename": fname,
                }
            except Exception as e:
                return {"success": False, "error": f"TTM failed: {e}"}

        return {
            "name": "tool_generate_music",
            "description": "Generate music from a text prompt using the Text-to-Music (TTM) binding.",
            "parameters": [
                {"name": "prompt", "type": "str", "description": "Description of the music to generate."},
                {"name": "duration", "type": "int", "description": "Duration in seconds (default 10).", "optional": True},
                {"name": "file_name", "type": "str", "description": "Output filename without extension.", "optional": True},
            ],
            "callable": tool_generate_music,
        }

    @staticmethod
    def _make_song_tool(ttm_binding, workspace_path: Optional[Path]) -> Dict[str, Any]:
        def tool_generate_song(prompt: str, lyrics: str = "", duration: int = 60, file_name: str = "") -> dict:
            """
            Generate a full song with vocals and music conditioned on lyrics and style descriptions.

            Args:
                prompt (str): Description of the musical style, mood, genre, tempo, instruments.
                lyrics (str, optional): The song lyrics, optionally formatted with tags like [Verse], [Chorus].
                duration (int, optional): Duration in seconds (default 60).
                file_name (str, optional): Output filename (without extension). Auto-generated if empty.
            """
            try:
                audio_bytes = ttm_binding.generate_song_from_lyrics(prompt=prompt, lyrics=lyrics, duration=duration)
                if not audio_bytes:
                    return {"success": False, "error": "TTM song generation returned no audio data."}

                fname = file_name or f"song_{uuid.uuid4().hex[:6]}"
                if not fname.endswith(".wav"):
                    fname += ".wav"

                save_path = Path(fname)
                if workspace_path:
                    save_path = workspace_path / fname
                save_path.parent.mkdir(parents=True, exist_ok=True)
                save_path.write_bytes(audio_bytes)

                return {
                    "success": True,
                    "output": f"Song generated and saved as '{fname}'.",
                    "audio_filename": fname,
                }
            except Exception as e:
                return {"success": False, "error": f"Song generation failed: {e}"}

        return {
            "name": "tool_generate_song",
            "description": "Generate a complete song with vocals and arrangement from lyrics and musical description using the TTM binding.",
            "parameters": [
                {"name": "prompt", "type": "str", "description": "Musical style, genre, tempo, and arrangement description."},
                {"name": "lyrics", "type": "str", "description": "Lyrics for the song with section tags like [Verse] and [Chorus].", "optional": True},
                {"name": "duration", "type": "int", "description": "Song duration in seconds (default 60).", "optional": True},
                {"name": "file_name", "type": "str", "description": "Output filename without extension.", "optional": True},
            ],
            "callable": tool_generate_song,
        }

    @staticmethod
    def _make_connection_tool(client) -> Dict[str, Any]:
        def tool_send_connection(content: str, channel_alias: str = "", sender_name: str = "") -> dict:
            """
            Send a message to a communication channel via an active connection binding.

            Args:
                content (str): The message text to send.
                channel_alias (str, optional): The connection profile alias to use
                    (e.g., "slack-alerts", "discord-general"). If empty, uses the active/default connection.
                sender_name (str, optional): Display name override.
            """
            try:
                conn_binding = getattr(client, 'connection', None)
                if conn_binding is None:
                    conn_registry = getattr(client, 'connection_model_profiles_registry', None)
                    if conn_registry:
                        target_alias = next(
                            (a for a, p in conn_registry.items() if p.is_default), None
                        )
                        if target_alias and hasattr(client, 'switch_connection'):
                            client.switch_connection(target_alias)
                            conn_binding = getattr(client, 'connection', None)

                if conn_binding is None:
                    return {
                        "success": False,
                        "error": "No connection binding available. Configure connection_binding_name or connection_model_profiles.",
                    }

                result = conn_binding.send_message(
                    content=content,
                    sender_name=sender_name or None,
                )

                if result.get("sent"):
                    return {
                        "success": True,
                        "output": f"Message sent successfully via {conn_binding.binding_name} to channel '{result.get('channel', 'unknown')}'.",
                        "channel": result.get("channel"),
                        "message_id": result.get("message_id"),
                        "prompt_injection": f"\n\n📤 Message sent to {result.get('channel', 'channel')} via {conn_binding.binding_name}.",
                    }
                else:
                    return {
                        "success": False,
                        "error": f"Failed to send message: {result.get('error', 'Unknown error')}",
                    }

            except Exception as e:
                return {"success": False, "error": f"Connection send failed: {e}"}

        return {
            "name": "tool_send_connection",
            "description": (
                "Send a message to a communication channel (Discord, Telegram, Slack, webhook, etc.) "
                "via an active connection binding. Optionally specify a channel_alias to pick a different "
                "connection profile from the registered set."
            ),
            "parameters": [
                {"name": "content", "type": "str", "description": "The message text to send."},
                {"name": "channel_alias", "type": "str", "description": "Connection profile alias (default = active).", "optional": True},
                {"name": "sender_name", "type": "str", "description": "Display name override (optional).", "optional": True},
            ],
            "callable": tool_send_connection,
        }

    @staticmethod
    def _make_ttv_tool(ttv_binding, workspace_path: Optional[Path]) -> Dict[str, Any]:
        def tool_generate_video(prompt: str, duration: int = 5, file_name: str = "") -> dict:
            """
            Generate a video from a text prompt using the TTV binding.

            Args:
                prompt (str): Description of the video to generate.
                duration (int, optional): Duration in seconds. Defaults to 5.
                file_name (str, optional): Output filename (without extension). Auto-generated if empty.
            """
            try:
                video_bytes = ttv_binding.generate_video(prompt=prompt, duration=duration)
                if not video_bytes:
                    return {"success": False, "error": "TTV returned no video data."}

                fname = file_name or f"video_{uuid.uuid4().hex[:6]}"
                if not fname.endswith(".mp4"):
                    fname += ".mp4"

                save_path = Path(fname)
                if workspace_path:
                    save_path = workspace_path / fname
                save_path.write_bytes(video_bytes)

                return {
                    "success": True,
                    "output": f"Video generated and saved as '{fname}'.",
                    "video_filename": fname,
                }
            except Exception as e:
                return {"success": False, "error": f"TTV failed: {e}"}

        return {
            "name": "tool_generate_video",
            "description": "Generate a video from a text prompt using the Text-to-Video (TTV) binding.",
            "parameters": [
                {"name": "prompt", "type": "str", "description": "Description of the video to generate."},
                {"name": "duration", "type": "int", "description": "Duration in seconds (default 5).", "optional": True},
                {"name": "file_name", "type": "str", "description": "Output filename without extension.", "optional": True},
            ],
            "callable": tool_generate_video,
        }


# ---------------------------------------------------------------------------
# Personality Bundle Importer
# ---------------------------------------------------------------------------

class PersonalityBundle:
    """
    Imports and exports personality bundles from/to structured folders.

    A personality bundle is a folder with the snake_case name of the agent.
    It contains a SOUL.md file (Hugging Face model card format) and optional
    folders for tools, skills, assets, and knowledge.
    """

    @staticmethod
    def parse_soul_md(soul_content: str) -> tuple[dict, str]:
        """
        Parses a SOUL.md file into (metadata_dict, system_prompt_str).
        Handles YAML frontmatter without requiring a full YAML parser.
        """
        metadata = {}
        prompt = soul_content

        if soul_content.strip().startswith("---"):
            parts = soul_content.split("---", 2)
            if len(parts) >= 3:
                yaml_block = parts[1].strip()
                prompt = parts[2].strip()

                for line in yaml_block.splitlines():
                    if ":" not in line:
                        continue
                    key, _, value = line.partition(":")
                    key = key.strip().lower()
                    value = value.strip().strip("'\"")
                    if value:
                        metadata[key] = value

        return metadata, prompt

    @staticmethod
    def export_bundle(personality: 'LollmsPersonality', output_dir: Union[str, Path]) -> Path:
        """
        Exports a LollmsPersonality to a structured folder bundle.
        """
        bundle_dir = Path(output_dir) / personality.name.lower().replace(" ", "_")
        bundle_dir.mkdir(parents=True, exist_ok=True)

        # 1. Write SOUL.md
        soul_path = bundle_dir / "SOUL.md"
        meta = {
            "name": personality.name,
            "author": personality.author,
            "version": "1.0",
            "category": personality.category,
            "description": personality.description
        }
        if hasattr(personality, 'temperature') and personality.temperature is not None:
            meta["temperature"] = str(personality.temperature)

        yaml_lines = [f"{k}: {v}" for k, v in meta.items()]
        soul_content = f"---\n{chr(10).join(yaml_lines)}\n---\n\n{personality.system_prompt}"
        soul_path.write_text(soul_content, encoding="utf-8")

        # 2. Export Tools (if any)
        if hasattr(personality, '_exported_tool_paths') and personality._exported_tool_paths:
            tools_dir = bundle_dir / "tools"
            tools_dir.mkdir(exist_ok=True)
            for tool_path in personality._exported_tool_paths:
                src_path = Path(tool_path)
                if src_path.exists():
                    dest_path = tools_dir / src_path.name
                    dest_path.write_text(src_path.read_text(encoding="utf-8"), encoding="utf-8")

        # 3. Export Skills (if any)
        if hasattr(personality, '_exported_skills') and personality._exported_skills:
            skills_dir = bundle_dir / "skills"
            skills_dir.mkdir(exist_ok=True)
            for skill_name, skill_content in personality._exported_skills.items():
                skill_dir = skills_dir / skill_name
                skill_dir.mkdir(exist_ok=True)
                (skill_dir / "SKILL.md").write_text(skill_content, encoding="utf-8")

        return bundle_dir

    @staticmethod
    def import_bundle(
        bundle_path: Union[str, Path],
        lollms_client: Optional[Any] = None
    ) -> 'LollmsPersonality':
        """
        Imports a personality bundle from a folder.

        Args:
            bundle_path: Path to the personality folder.
            lollms_client: Optional LollmsClient instance for RAG initialization.

        Returns:
            A configured LollmsPersonality instance.
        """
        bundle_dir = Path(bundle_path)
        if not bundle_dir.is_dir():
            raise FileNotFoundError(f"Personality bundle not found: {bundle_dir}")

        soul_path = bundle_dir / "SOUL.md"
        if not soul_path.exists():
            raise FileNotFoundError(f"SOUL.md not found in bundle: {bundle_dir}")

        # 1. Parse SOUL.md
        soul_content = soul_path.read_text(encoding="utf-8", errors="ignore")
        metadata, system_prompt = PersonalityBundle.parse_soul_md(soul_content)

        name = metadata.get("name", bundle_dir.name.replace("_", " ").title())
        author = metadata.get("author", "Unknown")
        category = metadata.get("category", "general")
        description = metadata.get("description", "")
        temperature = float(metadata["temperature"]) if "temperature" in metadata else None

        # 2. Load Tools
        tools_dir = bundle_dir / "tools"
        tool_binding = None
        exported_tool_paths = []

        if tools_dir.exists():
            try:
                from lollms_client.tools_bindings.lcp import LCPBinding
                from lollms_client.tools_bindings.lcp.tool_layout import (
                    iter_library_candidates,
                )
                tool_binding = LCPBinding(
                    tools_folders=[str(tools_dir)],
                    tool_files=[]
                )

                # Record the FOLDER of each imported library (the loader resolves
                # TOOLS.py / <folder>.py / first .py internally). This keeps the
                # bundle round-trip safe when a toolset is renamed to TOOLS.py.
                for _name, library_dir, _entry in iter_library_candidates(tools_dir):
                    exported_tool_paths.append(str(library_dir))
            except Exception as e:
                ASCIIColors.warning(f"[PersonalityBundle] Failed to load tools: {e}")

        # 3. Load Skills
        skills_dir = bundle_dir / "skills"
        skills_context = ""
        exported_skills = {}

        if skills_dir.exists():
            skill_parts = []
            for skill_dir in skills_dir.iterdir():
                if skill_dir.is_dir():
                    skill_md = skill_dir / "SKILL.md"
                    if skill_md.exists():
                        content = skill_md.read_text(encoding="utf-8", errors="ignore")
                        exported_skills[skill_dir.name] = content
                        skill_parts.append(f"### Skill: {skill_dir.name}\n{content}")
            if skill_parts:
                skills_context = "\n\n".join(skill_parts)

        # 4. Load Assets
        assets_dir = bundle_dir / "assets"
        icon_path = None
        voice_path = None

        if assets_dir.exists():
            for ext in [".png", ".jpg", ".jpeg", ".webp"]:
                p = assets_dir / f"logo{ext}"
                if p.exists():
                    icon_path = str(p)
                    break
            for ext in [".wav", ".mp3"]:
                p = assets_dir / f"voice{ext}"
                if p.exists():
                    voice_path = str(p)
                    break

        # 5. Load Knowledge (RAG)
        knowledge_dir = bundle_dir / "knowledge"
        data_source_fn = None

        if knowledge_dir.exists() and lollms_client is not None:
            try:
                import pipmaster as pm
                pm.ensure_packages("safestore")

                from safestore.safestore import Safestore
                from safestore.core.database import Database

                db_path = knowledge_dir / "knowledge.db"
                if db_path.exists():
                    store = Safestore(db_path=str(db_path))
                    store.load()

                    def _rag_query(query: str) -> Dict[str, Any]:
                        try:
                            results = store.search(query, top_k=3)
                            sources = []
                            for r in results:
                                sources.append({
                                    "content": r.get("text", ""),
                                    "score": float(r.get("score", 1.0)),
                                    "source": "knowledge_base"
                                })
                            return {
                                "success": True,
                                "sources": sources,
                                "count": len(sources),
                                "query": query
                            }
                        except Exception as e:
                            return {
                                "success": False,
                                "sources": [],
                                "count": 0,
                                "query": query,
                                "error": str(e)
                            }

                    data_source_fn = _rag_query
            except ImportError:
                ASCIIColors.warning("[PersonalityBundle] safestore not installed. RAG disabled.")
            except Exception as e:
                ASCIIColors.warning(f"[PersonalityBundle] RAG initialization failed: {e}")

        # 6. Augment system prompt with skills context
        final_system_prompt = system_prompt
        if skills_context:
            final_system_prompt += f"\n\n=== ACTIVE SKILLS ===\n{skills_context}\n=== END SKILLS ==="

        # 7. Create Personality
        personality = LollmsPersonality(
            name=name,
            author=author,
            category=category,
            description=description,
            system_prompt=final_system_prompt,
            icon=icon_path,
            tools=tool_binding,
            data_source=data_source_fn
        )

        # Attach metadata for export and temperature
        personality.temperature = temperature
        personality._exported_tool_paths = exported_tool_paths
        personality._exported_skills = exported_skills
        personality.voice_path = voice_path

        return personality


# ---------------------------------------------------------------------------
# Null tool binding  (returned when no real binding is configured)
# ---------------------------------------------------------------------------

class _NullToolBinding:
    """
    Drop-in no-op for LollmsToolBinding.
    ``to_chat_tool_specs()`` always returns ``{}`` so callers need no guards.
    """
    binding_name: str = "null"

    def discover_tools(self, **_) -> List[Dict[str, Any]]:
        return []

    def list_tools(self, **_) -> List[Dict[str, Any]]:
        return []

    def execute_tool(self, tool_name: str, params: Dict[str, Any], **_) -> Dict[str, Any]:
        return {"error": "No tool binding configured.", "success": False}

    def to_chat_tool_specs(self, **_) -> Dict[str, Dict[str, Any]]:
        return {}

    def __bool__(self) -> bool:
        return False

    def __len__(self) -> int:
        return 0


_NULL_TOOL_BINDING = _NullToolBinding()

# Sentinels that explicitly mean "no personality tool binding". A binding whose
# ``binding_name`` resolves to one of these is a deliberate opt-out (the
# documented ``_NullToolBinding`` sentinel), NOT a misconfiguration — so the
# tool-discovery merge must skip it silently instead of emitting a false error.
_NULL_TOOL_BINDING_NAMES = frozenset({"null", "none", ""})


def _is_null_tool_binding(binding: Any) -> bool:
    """True when ``binding`` is the intentional 'no binding' sentinel.

    Recognises the ``_NullToolBinding`` instance directly, any object exposing
    a ``binding_name`` in ``{"null", "none", ""}``, and ``None``. Used to gate
    the tool-merge error path so an explicit opt-out stays silent while a
    genuinely broken binding still surfaces an error.
    """
    if binding is None:
        return True
    if isinstance(binding, _NullToolBinding):
        return True
    # Raw string sentinels: "", "null", "NULL", " none ", etc. are accepted as
    # explicit opt-outs, so callers can pass a plain string in place of the
    # sentinel object without triggering the tool-merge error path.
    if isinstance(binding, str):
        return binding.strip().lower() in _NULL_TOOL_BINDING_NAMES
    name = getattr(binding, "binding_name", None)
    if name is None:
        return False
    return str(name).strip().lower() in _NULL_TOOL_BINDING_NAMES


# ---------------------------------------------------------------------------
# LollmsPersonality
# ---------------------------------------------------------------------------

def _notify_staging_paths(personality: Any) -> None:
    """Push declared staging folders to the mounted ``toolset_staging`` module.

    The editing toolset enumerates candidates from workspace ``rglob("TOOLS.py")``
    plus the live binding. Hosts that wire editing via
    ``extra_tool_staging_paths`` may keep those folders OUTSIDE ``workspace_path``;
    this registers the explicit folders with the staging module (via
    ``set_staging_paths``) so they remain valid edit targets regardless of the
    workspace. Mirrors the ``set_confirm_handler`` injection pattern.

    The staging module is a process singleton in ``sys.modules`` keyed on the
    library identity (``persistent_toolset_staging``), so a single registration
    here stays effective across ``refresh_tools_and_skills()`` calls. No-op when
    no staging folder was declared or when staging is not mounted.
    """
    paths = [str(p) for p in getattr(personality, "_extra_staging_files", [])]
    if not paths:
        return
    for module_name, module in list(sys.modules.items()):
        if not module_name.endswith("persistent_toolset_staging"):
            continue
        setter = getattr(module, "set_staging_paths", None)
        if callable(setter):
            try:
                setter(paths)
            except Exception:
                pass


def _notify_staging_paths(personality: Any) -> None:
    """Register declared staging folders with the mounted ``toolset_staging`` module.

    Editing surfaces declared via ``extra_tool_staging_paths`` may live outside
    ``workspace_path``. This pushes those explicit folders to the staging
    toolset (``set_staging_paths``) so enumeration does not depend on workspace
    containment — mirroring the ``set_confirm_handler`` injection pattern.

    The staging module is a ``sys.modules`` singleton keyed on the library
    identity (``persistent_toolset_staging``), so one registration survives
    ``refresh_tools_and_skills()``. No-op when nothing was declared or when the
    staging toolset is not mounted.
    """
    paths = [str(p) for p in getattr(personality, "_extra_staging_files", [])]
    if not paths:
        return
    for module_name, module in list(sys.modules.items()):
        if not module_name.endswith("persistent_toolset_staging"):
            continue
        setter = getattr(module, "set_staging_paths", None)
        if callable(setter):
            try:
                setter(paths)
            except Exception:
                pass


def _notify_staging_paths(personality: Any) -> None:
    """Register declared staging folders with the mounted ``toolset_staging`` module.

    Editing surfaces declared via ``extra_tool_staging_paths`` may live outside
    ``workspace_path``. This pushes those explicit folders to the staging
    toolset (``set_staging_paths``) so enumeration does not depend on workspace
    containment — mirroring the ``set_confirm_handler`` injection pattern.

    The staging module is a ``sys.modules`` singleton keyed on the library
    identity (``persistent_toolset_staging``), so one registration survives
    ``refresh_tools_and_skills()``. No-op when nothing was declared or when the
    staging toolset is not mounted.
    """
    paths = [str(p) for p in getattr(personality, "_extra_staging_files", [])]
    if not paths:
        return
    for module_name, module in list(sys.modules.items()):
        if not module_name.endswith("persistent_toolset_staging"):
            continue
        setter = getattr(module, "set_staging_paths", None)
        if callable(setter):
            try:
                setter(paths)
            except Exception:
                pass


def _notify_staging_paths(personality: Any) -> None:
    """Register declared staging folders with the mounted ``toolset_staging`` module.

    Editing surfaces declared via ``extra_tool_staging_paths`` may live outside
    ``workspace_path``. This pushes those explicit folders to the staging
    toolset (``set_staging_paths``) so enumeration does not depend on workspace
    containment — mirroring the ``set_confirm_handler`` injection pattern.

    The staging module is a ``sys.modules`` singleton keyed on the library
    identity (``persistent_toolset_staging``), so one registration survives
    ``refresh_tools_and_skills()``. No-op when nothing was declared or when the
    staging toolset is not mounted.
    """
    paths = [str(p) for p in getattr(personality, "_extra_staging_files", [])]
    if not paths:
        return
    for module_name, module in list(sys.modules.items()):
        if not module_name.endswith("persistent_toolset_staging"):
            continue
        setter = getattr(module, "set_staging_paths", None)
        if callable(setter):
            try:
                setter(paths)
            except Exception:
                pass


#: Assistant self-description patterns that must NEVER be memorized as a
#: project-durable fact ("I am an AI / an autonomous agent / ...").
_ASSISTANT_SELF_DESCRIPTION_RE = re.compile(
    r"^(?:i\s+am|i'm|as\s+an?\b|my\s+name\s+is|i\s+(?:can|will|am\s+able\s+to)|"
    r"this\s+assistant\b|the\s+assistant\s+(?:is|can))",
    re.IGNORECASE,
)

#: Phrases that are only ever the assistant describing its own capabilities.
_ASSISTANT_CAPABILITY_WORDS_RE = re.compile(
    r"\b(?:autonomous\s+software\s+engineering\s+agent|ai\s+assistant|language\s+model|"
    r"coding\s+agent|elite\s+agent|i\s+can\s+assist)\b",
    re.IGNORECASE,
)

#: Questions whose answer is the assistant's self-description, never a project fact.
_SELF_DESCRIPTION_QUESTIONS_RE = re.compile(
    r"\b(?:what\s+can\s+you\s+do|who\s+are\s+you|what\s+are\s+you|what\s+is\s+your\s+name|"
    r"introduce\s+yourself|tell\s+me\s+about\s+yourself)\b",
    re.IGNORECASE,
)


#: Explicit, self-declared USER facts in the user's own words. Deterministic
#: capture (never left to the LLM classifier) so "my name is Saif" is always
#: memorized — in the USER area.
_USER_NAME_PATTERNS = (
    re.compile(r"\bmy\s+name\s+(?:is|'s)\s+([A-Za-z][A-Za-z'\-]{1,40})", re.IGNORECASE),
    re.compile(r"\bcall\s+me\s+([A-Za-z][A-Za-z'\-]{1,40})", re.IGNORECASE),
    re.compile(r"\b(?:i\s+am|i'm)\s+([A-Za-z][A-Za-z'\-]{1,40})(?:\s*[,.!]|$)", re.IGNORECASE),
)
_USER_PREFERENCE_RE = re.compile(
    r"\b(?:i\s+(?:prefer|like|love|hate|always|usually|use|want\s+you\s+to))\b",
    re.IGNORECASE,
)

#: Personal ownership / attachment statements — WHO the user is, what matters to
#: them. Always USER-area facts, never project facts.
_USER_OWNERSHIP_PATTERNS = (
    re.compile(r"\b(?:this|that|it|(?P<x>[A-Za-z0-9_.\-]{2,40}))\s+is\s+my\s+"
               r"(?P<what>life'?s?\s*work|passion|baby|project|main\s+project|pride|dream)\b",
               re.IGNORECASE),
    re.compile(r"\bmy\s+(?:life'?s?\s*work|main\s+project|project|repo|repository|library|"
               r"package|startup|company|product|tool)\s+(?:is|:=)\s+(?P<x>[A-Za-z0-9_.\-]{2,60})",
               re.IGNORECASE),
    re.compile(r"\bi\s+(?:built|created|wrote|authored|own|maintain|am\s+the\s+author\s+of)\s+"
               r"(?P<x>[A-Za-z0-9_.\-][A-Za-z0-9_\- .]{1,60})",
               re.IGNORECASE),
    re.compile(r"\bi(?:'m|\s+am)\s+(?:working\s+on|developing|maintaining)\s+"
               r"(?P<x>[A-Za-z0-9_.\-][A-Za-z0-9_\- .]{1,60})",
               re.IGNORECASE),
)


def _extract_explicit_user_facts(user_prompt: str) -> List[str]:
    """Capture explicit user identity / preference statements (deterministic).

    Returns user-area facts ("The user's name is Saif.", …) in canonical wording
    so they are stored once and read back naturally.
    """
    text = str(user_prompt or "").strip()
    if not text:
        return []
    out: List[str] = []
    for pat in _USER_NAME_PATTERNS:
        m = pat.search(text)
        if not m:
            continue
        name = (m.group(1) or "").strip().strip(" .,!?")
        if not name or name.lower() in {"an", "a", "the", "not", "still", "here", "done", "ready"}:
            continue
        name = name[:1].upper() + name[1:]
        out.append(f"The user's name is {name}.")
        break
    if not out and _USER_PREFERENCE_RE.search(text) and len(text) <= 200:
        cleaned = text.strip().strip(".!?")
        if len(cleaned) >= 8:
            out.append(f"The user said: {cleaned}.")
    # Personal ownership / attachment statements ("this is my life's work,
    # lollms_client", "lollms_client is my life's work", "I built X").
    if not out:
        for pat in _USER_OWNERSHIP_PATTERNS:
            m = pat.search(text)
            if not m:
                continue
            named = (m.groupdict().get("x") or "").strip(" .,!?") if "x" in pat.groupindex else ""
            what = (m.groupdict().get("what") or "").strip(" .,!?") if "what" in pat.groupindex else ""
            # A sentence like "this is my life's work, lollms_client" names the
            # subject AFTER the comma — recover it.
            if not named:
                tail = re.search(r",\s*([A-Za-z0-9_.\-][A-Za-z0-9_\- .]{1,60})", text)
                if tail:
                    named = tail.group(1).strip(" .,!?")
            if named and what:
                out.append(f"The user's {what} is {named}.")
            elif named:
                out.append(f"The user built/owns: {named}.")
            else:
                cleaned = text.strip().strip(".!?")
                if len(cleaned) >= 8:
                    out.append(f"The user said: {cleaned}.")
            break
    return out


#: Statements that are NEVER durable memories: an ephemeral task/request
#: ("The user asked to explain the code."), or a transient output-protocol
#: instruction the 4B model mistakes for a "rule".
_EPHEMERAL_REQUEST_RE = re.compile(
    r"^(?:the\s+)?user\s+(?:asked|asks|wants|wanted|requested|requests|would\s+like|"
    r"needs|needed|told|said|requires|required|instructed|instructs)\b"
    r"|\bthe\s+user\s+(?:asked|requested|wants|would\s+like)\s+(?:to|me)\b",
    re.IGNORECASE,
)
_OUTPUT_PROTOCOL_RE = re.compile(
    r"\b(?:output\s+protocol|strict\s+(?:output\s+)?(?:protocol|format)|"
    r"functional\s+xml\s+tag|first\s+token\s+of\s+(?:the|my)\s+reply|"
    r"adherence\s+to|formatting\s+rule|reply\s+format(?:ting)?\s+rule)\b",
    re.IGNORECASE,
)


def _is_useless_memory(text: str) -> bool:
    """Return True when ``text`` must NOT be persisted as a durable memory.

    Rejects two failure families seen with small models:
      * ephemeral task/request statements ("The user asked to explain the
        code.") — they describe the *turn*, not a lasting fact;
      * transient output-protocol / formatting instructions ("adherence to a
        strict output protocol where the functional XML tag must be the FIRST
        token…") — runtime scaffolding, not knowledge.
    """
    s = str(text or "").strip()
    if not s:
        return True
    if _EPHEMERAL_REQUEST_RE.search(s):
        return True
    if _OUTPUT_PROTOCOL_RE.search(s):
        return True
    return False


def _is_durable_project_fact(fact: str) -> bool:
    """Return True if ``fact`` is a real project-durable fact, not chatter.

    Rejects (in order): empty text, assistant self-descriptions (first-person
    "I am …" claims and capability boilerplate), ephemeral user requests /
    output-protocol instructions (``_is_useless_memory``), and generic
    non-facts such as "Hello" / "Thank you" or one-word answers.
    """
    text = str(fact or "").strip()
    if len(text) < 8:
        return False
    if _is_useless_memory(text):
        return False
    if _ASSISTANT_SELF_DESCRIPTION_RE.search(text) and _ASSISTANT_CAPABILITY_WORDS_RE.search(text):
        return False
    # A bare first-person assistant claim is not a project fact either.
    if _ASSISTANT_SELF_DESCRIPTION_RE.search(text):
        return False
    # Drop pure greetings / acknowledgements.
    lowered = text.lower().strip(" .!?\t")
    if lowered in {"hello", "hi", "hey", "thanks", "thank you", "ok", "okay", "got it", "sure"}:
        return False
    return True


class LollmsPersonality:
    """
    The universal execution unit. Scales from a simple system prompt to a 
    fully-armed, stateful, multi-persona ecosystem.

    ``drone_name`` names the drone app that owns this personality instance; it
    selects the per-drone workspace folder under ``<workspace>/.lollms/<drone>/``
    (and therefore the drone's ``sub_workspace``). Drones override it on their
    instance right after construction (``personality.drone_name = "lollms_shell"``).
    """

    #: Default drone id — the workspace folder is ``.lollms/<drone_name>/``.
    drone_name: str = "lollms_code"

    #: Verified user id routing USER-scope memories (set by the calling app).
    user_id: Optional[str] = None

    #: When True, USER-scope memory access without a user_id is refused.
    strict_user_isolation: bool = False

    def __init__(
        self,
        name: str = "assistant",
        author: str = "",
        category: str = "general",
        description: str = "",
        system_prompt: str = "",
        metadata: Optional[Dict[str, Any]] = None,
        icon: Optional[str] = None,
        tools: Optional[Any] = None,
        data_source: Optional[Union[str, Callable, Dict[str, Any], List[Any], RAGDataSource]] = None,
        data_sources: Optional[Union[List[Any], Dict[str, Any]]] = None,
        data_files: Optional[List[Union[str, Path]]] = None,
        extra_knowledge_bases: Optional[List[Union[str, Path]]] = None,
        extra_safe_stores: Optional[List[Any]] = None,
        vectorize_chunk_callback: Optional[Callable[[str, str], None]] = None,
        is_vectorized_callback: Optional[Callable[[str], bool]] = None,
        query_rag_callback: Optional[Callable] = None,
        script: Optional[str] = None,
        personality_id: Optional[str] = None,
        handbag_path: Optional[Union[str, Path]] = None,
        skills_manager: Optional[SkillsManager] = None,
        memory_manager: Optional[Any] = None,
        workspace_path: Optional[Union[str, Path]] = None,
        enable_git_management: bool = False,
        lollms_client: Optional[Any] = None,
        capabilities: Optional[Any] = None,
        max_tokens_per_turn: int = 4096,
        role: str = AgentRole.IMPLEMENTER,
        model_params: Optional[Dict[str, Any]] = None,
        enable_artefact_system: bool = False,
        disable_artefact_versioning: bool = True,
        skills_dirs: Optional[List[Union[str, Path]]] = None,
        _parent_depth: int = 0,
        lc: Optional[Any] = None,
        personality: Optional[Any] = None,
        security_profile: Optional[str] = None,
        secret_binding: Optional[Any] = None,
        scratchpad_name: Optional[str] = None,
        agent_role: Optional[str] = None,
    ):
        if personality is not None:
            if name == "assistant" and hasattr(personality, "name"):
                name = personality.name
            if not author and hasattr(personality, "author"):
                author = personality.author
            if category == "general" and hasattr(personality, "category"):
                category = personality.category
            if not description and hasattr(personality, "description"):
                description = personality.description
            if not system_prompt and hasattr(personality, "system_prompt"):
                system_prompt = personality.system_prompt
            if metadata is None and hasattr(personality, "metadata"):
                metadata = personality.metadata
            if icon is None and hasattr(personality, "icon"):
                icon = personality.icon
            if tools is None and hasattr(personality, "tools"):
                tools = personality.tools
            if data_source is None and hasattr(personality, "data_source"):
                data_source = personality.data_source
            if data_sources is None and hasattr(personality, "data_sources"):
                data_sources = personality.data_sources
            if skills_manager is None and hasattr(personality, "skills_manager"):
                skills_manager = personality.skills_manager
            if memory_manager is None and hasattr(personality, "memory_manager"):
                memory_manager = personality.memory_manager
            if capabilities is None and hasattr(personality, "capabilities"):
                capabilities = personality.capabilities
            if model_params is None and hasattr(personality, "model_params"):
                model_params = personality.model_params
            if lollms_client is None and hasattr(personality, "lollms_client"):
                lollms_client = personality.lollms_client

        resolved_client = lc or lollms_client

        self.name = name or "assistant"
        #: When set, this agent writes to its OWN scratchpad file
        #: (``scratchpad_<name>.md``) instead of the shared ``scratchpad.md``.
        #: Used to isolate concurrent multi-agent workers so their notes never
        #: clobber each other.
        object.__setattr__(self, "_scratchpad_name", (scratchpad_name or "").strip() or None)
        #: Roles for the round-banner: "main agent" vs "sub-agent". The
        #: harness passes agent_role explicitly for workers/orchestrator; a
        #: nested spawner depth also implies a sub-agent.
        object.__setattr__(self, "_parent_depth", int(_parent_depth or 0))
        object.__setattr__(
            self,
            "_agent_role_override",
            (agent_role or "").strip().lower() or None,
        )
        self.author = author or ""
        self.category = category or "general"
        self.description = description or ""
        self.system_prompt = system_prompt or ""
        self.metadata = metadata or {}
        self.icon = icon
        self.personality_id = personality_id or self._generate_id()
        self.role = role
        self.model_params = model_params or {}

        # ── Initialize Core Attributes Early (Before Properties & Setters) ──
        object.__setattr__(self, '_lollms_client', resolved_client)
        self.disable_artefact_versioning = disable_artefact_versioning
        self.enable_artefact_system = enable_artefact_system

        self.mcp_tool_names: List[str] = []
        self._tool_binding: Any = _NULL_TOOL_BINDING
        self._has_explicit_allowlist: bool = False
        # ── Security identity (per-instance) ─────────────────────────────
        # The profile NAME is what MCP auth resolution looks up in the secret
        # subsystem; the secret binding instance is the actual provider. No
        # credential value lives on the personality — only these two anchors.
        self._security_profile: Optional[str] = security_profile
        self._secret_binding: Optional[Any] = secret_binding
        self._auth_epoch: int = 0
        #: Set of MCP tool names prefixed with ``server::tool`` that the
        #: handbag declared in ``security.denied_tools``. The dispatch seam
        #: refuses these names before the transport runs.
        self._mcp_denied_tool_names: set = set()
        # ``_extra_tool_files`` / ``_extra_staging_files`` are populated by
        # ``from_handbag`` and consumed by ``refresh_tools_and_skills`` and
        # ``_notify_staging_paths``. Initialise both here so a directly-built
        # persona (``LollmsPersonality(...)`` without ``from_handbag``) never
        # relies on ``getattr`` defaults and stays consistent across refreshes.
        object.__setattr__(self, '_extra_tool_files', [])
        object.__setattr__(self, '_extra_staging_files', [])
        self._init_tools(tools)

        self._raw_data_source = data_source
        self.data_files = [Path(f) for f in (data_files or [])]
        self.vectorize_chunk_callback = vectorize_chunk_callback
        self.is_vectorized_callback = is_vectorized_callback
        self.query_rag_callback = query_rag_callback
        self.data_sources: List[RAGDataSource] = []
        self._init_data_sources(data_source, data_sources, query_rag_callback)
        self._query_data_fn = self._build_query_data_fn(data_source)

        # Handbag-injected knowledge sources (never alias the handbag's lists).
        self.extra_knowledge_bases: List[Path] = [Path(p) for p in (extra_knowledge_bases or [])]
        self.extra_safe_stores: List[Any] = list(extra_safe_stores or [])
        try:
            vdebug(
                f"[Personality-DBG] __init__ received extra_knowledge_bases="
                f"{[str(p) for p in self.extra_knowledge_bases]} "
                f"extra_safe_stores="
                f"{[str(getattr(s, 'db_path', s)) if not isinstance(s, dict) else s.get('db_path') for s in self.extra_safe_stores]}"
            )
        except Exception:
            pass

        # ── Promote .db knowledge-base paths into named safe_store entries ──
        # The app-level Backend may pass a `.db` path via `extra_knowledge_bases`
        # (bypassing Handbag's classification). Without this promotion, the
        # resolver's `kb_path_map` holds the .db but `safe_store_map` is empty,
        # so `datasource_name=None` falls through to `query_data()` (which has
        # no .db handler) and returns 0 hits. Promote here so the resolver can
        # route .db entries through SafeStoreRAGBinding.
        try:
            _promoted = 0
            _remaining_kbs: List[Path] = []
            _existing_store_paths = set()
            for _s in self.extra_safe_stores:
                if isinstance(_s, dict):
                    _existing_store_paths.add(str(_s.get("db_path", "")))
                else:
                    _existing_store_paths.add(str(getattr(_s, "db_path", "")))
            for _kb in list(self.extra_knowledge_bases):
                if _kb.suffix.lower() in (".db", ".sqlite", ".sqlite3"):
                    _key = _kb.stem.lower()
                    if str(_kb) not in _existing_store_paths:
                        # Prefer a real declared/display name over the bare stem so the
                        # promoted store is always named meaningfully (never a
                        # ``store_N`` placeholder when a yaml name exists).
                        self.extra_safe_stores.append({
                            "name": _key,
                            "db_path": str(_kb),
                            "vectorizer_name": "st",
                            "description": f"Knowledge base '{_key}' (from {_kb.name}).",
                        })
                        _existing_store_paths.add(str(_kb))
                        _promoted += 1
                        try:
                            vdebug(
                                f"[Personality-DBG] Promoted .db KB path '{_kb}' → "
                                f"extra_safe_stores['{_key}'] (deferred config)"
                            )
                        except Exception:
                            pass
                    else:
                        try:
                            vdebug(
                                f"[Personality-DBG] .db KB path '{_kb}' already in "
                                f"extra_safe_stores — skipped promotion"
                            )
                        except Exception:
                            pass
                else:
                    _remaining_kbs.append(_kb)
            # Keep .db paths in extra_knowledge_bases too (for backward compat
            # with any code that iterates it), but the resolver will now prefer
            # the safe_store_map entry.
            if _promoted:
                try:
                    vdebug(
                        f"[Personality-DBG] Promoted {_promoted} .db KB path(s) → "
                        f"extra_safe_stores (total stores now {len(self.extra_safe_stores)})"
                    )
                except Exception:
                    pass
        except Exception as _promo_err:
            try:
                ASCIIColors.warning(
                    f"[Personality-DBG] .db promotion failed: {_promo_err}"
                )
            except Exception:
                pass

        try:
            if self.extra_safe_stores:
                ASCIIColors.info(
                    f"[Personality.__init__] Received {len(self.extra_safe_stores)} extra_safe_store(s) "
                    f"from handbag: {[str(getattr(s, 'db_path', '<obj>')) if not isinstance(s, dict) else s.get('db_path') for s in self.extra_safe_stores]}"
                )
            if self.extra_knowledge_bases:
                ASCIIColors.info(
                    f"[Personality.__init__] Received {len(self.extra_knowledge_bases)} extra_knowledge_base(s): "
                    f"{[str(p) for p in self.extra_knowledge_bases]}"
                )
        except Exception:
            pass

        self.script = script
        self.script_module = None
        self._prepare_script()

        # Unified Stateful Components
        self.handbag_path = Path(handbag_path) if handbag_path else None

        # Skills initialization
        # Any agent (CLI, GUI, harness worker, sub-agent) can load the
        # lollms_client skill set: when the caller did not supply one, we
        # auto-discover the default directories instead of ending up with no
        # skills at all.
        if skills_manager:
            self.skills_manager = skills_manager
            if skills_dirs:
                self.skills_manager._skills_dirs.extend([Path(d).resolve() for d in skills_dirs if Path(d).exists()])
                self.skills_manager.reload()
        elif skills_dirs:
            self.skills_manager = SkillsManager(skills_dirs=skills_dirs, mode="loadable", max_visible_tokens=1200)
        else:
            try:
                from .skills_discovery import default_skill_dirs
                _auto_dirs = default_skill_dirs(
                    workspace_path=workspace_path,
                )
            except Exception:
                _auto_dirs = []
            self.skills_manager = (
                SkillsManager(skills_dirs=_auto_dirs, mode="loadable", max_visible_tokens=1200)
                if _auto_dirs else None
            )

        # Do not pre-bake dynamic skills context into the immutable base system_prompt.
        # Skills context is rendered dynamically per turn in _build_system_prompt().
        self._skills_context_injected = False

        # Mid-turn user steering: messages typed while a turn is running are
        # enqueued here (thread-safe) and drained at the start of the next
        # round by `chat()`. See `inject_user_message()`.
        self._user_injection_lock = threading.Lock()
        self._user_injection_queue: List[str] = []

        self.memory_manager = memory_manager
        self._workspace_path: Optional[Path] = None
        self.workspace_path = Path(workspace_path) if workspace_path else None
        self.enable_git_management = enable_git_management
        self.coworkers: Dict[str, 'LollmsPersonality'] = {}

        self.max_tokens_per_turn = max_tokens_per_turn

        # Capabilities — accept a CapabilityFlags OR a plain dict (a security
        # profile from lollms_client.security_profiles.get_security_profile()).
        if CapabilityFlags is not None:
            if capabilities is None:
                self.capabilities = CapabilityFlags()
            elif isinstance(capabilities, dict):
                try:
                    self.capabilities = CapabilityFlags(**capabilities)
                except TypeError:
                    # Unknown keys in the dict — keep only the declared ones.
                    import dataclasses as _dc
                    _known = {f.name for f in _dc.fields(CapabilityFlags)}
                    self.capabilities = CapabilityFlags(
                        **{k: v for k, v in capabilities.items() if k in _known}
                    )
            else:
                self.capabilities = capabilities
        else:
            self.capabilities = None

        self._conversation: List[Dict[str, str]] = []
        self._failure_memory = FailureMemory() if FailureMemory else SimpleNamespace(failures=[], _signatures=set())
        self._pinned_lessons: str = ""

        # Initialize workspace
        if self.workspace_path:
            self.workspace_path.mkdir(parents=True, exist_ok=True)
            self._resolved_workspace = Path(self.workspace_path).resolve()
            # Re-bind project memory + USER.md when the workspace moves.
            if not getattr(self, '_project_memory', None) or getattr(self._project_memory, 'workspace_path', None) != self._resolved_workspace:
                try:
                    object.__setattr__(self, '_project_memory', ProjectMemory(self._resolved_workspace))
                except Exception:
                    pass
                try:
                    self._init_user_profile(self._resolved_workspace / ".lollms/lollms_code" / "USER.md")
                except Exception:
                    pass
        else:
            self._resolved_workspace = None

        # INSTRUMENTATION: Debug mode flag for context dumping
        self.debug_mode: bool = False

        # Initialize SubAgentSpawner and ModelSwitcher if client is provided
        if SubAgentSpawner and ModelSwitcher and self.lollms_client:
            self._sub_agent_spawner = SubAgentSpawner(
                parent_agent=self,
                max_depth=self.capabilities.max_sub_agent_depth if self.capabilities else 3,
                max_per_turn=self.capabilities.max_sub_agents_per_turn if self.capabilities else 5
            )
            self._sub_agent_spawner.set_depth(_parent_depth)
            self._model_switcher = ModelSwitcher(self.lollms_client)
        else:
            self._sub_agent_spawner = None
            self._model_switcher = None

        if self.enable_artefact_system and self._resolved_workspace:
            self._init_artefact_system()

        # ── Project-scoped episodic memory + per-workspace user profile ──
        # These are the durable "don't repeat myself" layers. They are
        # deliberately SEPARATE from `self.memory_manager` (handbag-level,
        # session-associative) and both live under `<workspace>/.lollms_code/`.
        object.__setattr__(self, '_project_memory', None)
        # Three-tier persistent memory (global / personality / project). It is
        # the compression-proof layer: objectives + findings survive any context
        # compression because they are re-injected from their stores on every
        # round. The personality tier reuses the handbag DB when one is attached.
        object.__setattr__(self, '_tiered_memory', None)
        try:
            from lollms_client.lollms_tiered_memory import TieredMemory
            _hb_db = None
            try:
                _mm_for_db = getattr(self, 'memory_manager', None)
                if _mm_for_db is not None:
                    _hb_db = getattr(_mm_for_db, 'db_path', None)
            except Exception:
                _hb_db = None
            object.__setattr__(
                self,
                '_tiered_memory',
                TieredMemory(
                    workspace_path=self._resolved_workspace,
                    personality_db_path=_hb_db,
                    owner_id=self.name,
                    user_id=getattr(self, 'user_id', None),
                ),
            )
        except Exception as tm_err:
            ASCIIColors.warning(f"[{self.name}] TieredMemory init failed: {tm_err}")
        object.__setattr__(self, '_user_profile_path', None)
        object.__setattr__(self, '_user_profile_content', "")
        if self._resolved_workspace:
            try:
                object.__setattr__(
                    self,
                    '_project_memory',
                    ProjectMemory(self._resolved_workspace),
                )
            except Exception as pm_err:
                ASCIIColors.warning(f"[{self.name}] ProjectMemory init failed: {pm_err}")
            try:
                self._init_user_profile(
                    self._resolved_workspace / ".lollms/lollms_code" / "USER.md"
                )
            except Exception as up_err:
                ASCIIColors.warning(f"[{self.name}] User profile init failed: {up_err}")

        self.ensure_data_vectorized()

    @property
    def display_name(self) -> str:
        return self.name

    @property
    def _agent_id(self) -> str:
        return self.personality_id

    @property
    def lollms_client(self) -> Optional[Any]:
        return getattr(self, '_lollms_client', None)

    @lollms_client.setter
    def lollms_client(self, value: Optional[Any]) -> None:
        object.__setattr__(self, '_lollms_client', value)
        proxy = getattr(self, '_artefact_proxy', None)
        if proxy is not None:
            setattr(proxy, 'lollmsClient', value)

    @property
    def lc(self) -> Optional[Any]:
        return self.lollms_client

    @lc.setter
    def lc(self, value: Optional[Any]) -> None:
        self.lollms_client = value

    def clear_conversation(self) -> None:
        """Clears the agent's internal multi-turn conversation memory and ephemeral session scratchpad."""
        self._conversation = []
        object.__setattr__(self, '_scratchpad_content', '')
        if getattr(self, '_scratchpad_path', None) and self._scratchpad_path.exists():
            try:
                self._scratchpad_path.write_text("# Scratchpad\n\n(Empty - session notes only)\n", encoding="utf-8")
            except Exception:
                pass

    def save_history_to_disk(self, history_file: Path) -> None:
        """Persists the internal conversation history to a JSON file."""
        if not history_file:
            return
        try:
            history_file.parent.mkdir(parents=True, exist_ok=True)
            import json as _json
            history_file.write_text(
                _json.dumps(self._conversation, indent=2, ensure_ascii=False),
                encoding="utf-8"
            )
        except Exception as e:
            ASCIIColors.warning(f"[{self.name}] Failed to save history to disk: {e}")

    def load_history_from_disk(self, history_file: Path) -> None:
        """Loads the internal conversation history from a JSON file, validating message schemas."""
        if not history_file or not history_file.exists():
            self._conversation = []
            return
        try:
            import json as _json
            data = _json.loads(history_file.read_text(encoding="utf-8"))
            if isinstance(data, list):
                valid_msgs = []
                for item in data:
                    if isinstance(item, dict) and "role" in item and "content" in item:
                        role = str(item["role"])
                        content = str(item["content"])
                        if role == "assistant" and _is_synthetic_agent_response(content):
                            continue
                        valid_msgs.append({"role": role, "content": content})
                self._conversation = valid_msgs
            else:
                self._conversation = []
        except Exception as e:
            ASCIIColors.warning(f"[{self.name}] Failed to load history from disk: {e}")
            self._conversation = []

    def generate(
        self,
        prompt: str,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        n_predict: Optional[int] = None,
        streaming_callback: Optional[Callable] = None,
        **kwargs
    ) -> str:
        """Direct text generation proxy."""
        if not self.lollms_client:
            raise RuntimeError("lollms_client is required for text generation.")
        return self.lollms_client.generate_text(
            prompt=prompt,
            system_prompt=system_prompt if system_prompt is not None else self.system_prompt,
            temperature=temperature if temperature is not None else self.model_params.get("temperature", 0.7),
            n_predict=None,
            streaming_callback=streaming_callback,
            **kwargs
        )

    def generate_structured(
        self,
        prompt: str,
        schema: Dict[str, Any],
        temperature: float = 0.1,
        **kwargs
    ) -> Dict[str, Any]:
        """Direct structured JSON generation proxy."""
        if not self.lollms_client:
            raise RuntimeError("lollms_client is required for structured generation.")
        return self.lollms_client.generate_structured_content(
            prompt=prompt,
            schema=schema,
            temperature=temperature,
            **kwargs
        )

    def generate_with_tools(
        self,
        prompt: str,
        tools: Optional[List[Union[str, Path, Dict[str, Any]]]] = None,
        system_prompt: Optional[str] = None,
        temperature: Optional[float] = None,
        n_predict: Optional[int] = None,
        max_tool_rounds: int = 10,
        streaming_callback: Optional[Callable] = None,
        auto_execute: bool = True,
        **kwargs
    ) -> Dict[str, Any]:
        """Executes an agentic tool reasoning loop."""
        if not auto_execute:
            # Single-pass manual mode: delegate to client.generate_from_messages
            messages = [
                {"role": "system", "content": system_prompt or self.system_prompt},
                {"role": "user", "content": prompt}
            ]
            response_text = self.lollms_client.generate_from_messages(
                messages=messages,
                temperature=temperature or 0.7,
                n_predict=None,
                **kwargs
            )
            tool_calls = []
            m = re.search(r'<tool>(.*?)</tool>', response_text, re.DOTALL | re.IGNORECASE)
            if m:
                try:
                    tool_data = json.loads(m.group(1).strip())
                    tool_calls.append(tool_data)
                except Exception:
                    pass
            return {
                "response": response_text,
                "tool_calls": tool_calls,
                "rounds": 1
            }

        return self.chat(
            prompt=prompt,
            tools=tools,
            max_nb_rounds=max_tool_rounds,
            temperature=temperature if temperature is not None else 0.7,
            streaming_callback=streaming_callback,
            **kwargs
        )

    def generate_with_tools_sync(self, prompt: str, tools: Optional[List] = None, **kwargs) -> str:
        """Synchronous wrapper returning only the final response string."""
        res = self.generate_with_tools(prompt=prompt, tools=tools, **kwargs)
        return res.get("response", "")

    # ------------------------------------------------------------------ handbag

    @classmethod
    def from_handbag(
        cls,
        handbag_path: Union[str, Path],
        lollms_client: Optional[Any] = None,
        extra_skills_dirs: Optional[List[Union[str, Path]]] = None,
        extra_tools: Optional[List[Union[str, Path]]] = None,
        extra_tool_staging_paths: Optional[List[Union[str, Path]]] = None,
        extra_knowledge_bases: Optional[List[Union[str, Path]]] = None,
        extra_safe_stores: Optional[List[Any]] = None,
        workspace_path: Optional[Union[str, Path]] = None,
        capabilities: Optional[Any] = None,
        model_params: Optional[Dict[str, Any]] = None,
        max_tokens_per_turn: int = 4096,
        workspace: Optional[Union[str, Path]] = None,
        security_profile: Optional[str] = None,
        secret_binding: Optional[Any] = None,
        **kwargs: Any,
    ) -> "LollmsPersonality":
        """
        Build a fully-armed LollmsPersonality from a handbag folder.

        Args:
            handbag_path: Root folder of the handbag (contains SOUL.md, tools/,
                skills/, rag/, docs/, coworkers/ subfolders as available).
            lollms_client: Optional client used for downstream generation and
                RAG initialization.
            extra_skills_dirs: Extra skill directories to load in addition to
                the handbag's native ``skills/``.
            extra_tools: Extra tool files to load in addition to the handbag's
                native tool files. These are toolsets the agent may CALL.
            extra_tool_staging_paths: Editing-surface toolsets (e.g.
                ``toolset_staging``) mounted alongside ``extra_tools`` but
                tracked separately as ``_extra_staging_files``. Declaring a
                folder here registers it with the staging toolset so it is a
                valid edit target even outside ``workspace_path``.
            extra_knowledge_bases: Caller-supplied knowledge-base paths. ``.db``
                paths are auto-promoted into ``extra_safe_stores`` by the
                personality constructor.
            extra_safe_stores: Caller-supplied SafeStore bindings or deferred
                config dicts (``{"name","db_path","vectorizer_name","description"}``).
            workspace_path: Explicit workspace override (defaults to the
                handbag's ``workspace/`` folder when it exists).
            capabilities: Optional ``CapabilityFlags``; a fresh default is
                created when omitted.
            model_params: Optional per-instance model parameters.
            max_tokens_per_turn: Per-turn token budget.
            workspace: Legacy alias for ``workspace_path``.
            **kwargs: Forward-compat pass-through (currently ignored).
        """
        hb = Handbag(handbag_path)
        if not hb.path.exists():
            raise FileNotFoundError(f"Handbag path does not exist: {hb.path}")

        sm = None
        try:
            if hb.skills_dir.exists() or extra_skills_dirs:
                from .skills_manager import SkillsManager as _SM
                initial_dirs: List[Path] = []
                if hb.skills_dir.exists():
                    initial_dirs.append(hb.skills_dir.resolve())
                for d in (extra_skills_dirs or []):
                    resolved = Path(d).resolve()
                    if resolved.exists() and resolved not in initial_dirs:
                        initial_dirs.append(resolved)
                sm = _SM(skills_dirs=initial_dirs, mode="loadable", max_visible_tokens=1200)
        except Exception as _sm_err:
            ASCIIColors.warning(f"[Handbag.from_handbag] Skills manager init failed: {_sm_err}")

        # Parse SOUL.md
        soul_content = hb.soul_path.read_text(encoding="utf-8", errors="ignore") if hb.soul_path.exists() else ""
        meta, sys_prompt = PersonalityBundle.parse_soul_md(soul_content)

        name = meta.get("name", hb.path.name.replace("_", " ").title())
        author = meta.get("author", "Unknown")
        category = meta.get("category", "general")
        description = meta.get("description", "")

        # Initialize Skills
        skills_mode = meta.get("skills_mode") or hb.manifest.get("skills_mode", "loadable")

        # Merge handbag skills and extra skills directories
        all_skills_dirs = []
        if hb.skills_dir.exists():
            all_skills_dirs.append(hb.skills_dir.resolve())
        if extra_skills_dirs:
            for d in extra_skills_dirs:
                resolved = Path(d).resolve()
                if resolved.exists() and resolved not in all_skills_dirs:
                    all_skills_dirs.append(resolved)

        # Initialize RAG data sources from handbag rag/ folder.
        #
        # IMPORTANT: `hb.rag_files` now contains ONLY plain-text documents.
        # Any `.db` under `<handbag>/rag/` has been auto-promoted into
        # `hb.extra_safe_stores` (see Handbag.__init__), so calling
        # `read_text()` on a binary datastore is now impossible by construction.
        # The defensive `.db` skip below exists only for handbags built by an
        # older Handbag implementation whose `rag_files` still carried them.
        rag_data_sources: List[RAGDataSource] = []
        if hb.rag_files:
            for rf in hb.rag_files:
                if rf.suffix.lower() in (".db", ".sqlite", ".sqlite3"):
                    # Defensive: old Handbag builds did not split .db out.
                    # The modern Handbag.__init__ already routed this file into
                    # extra_safe_stores; skip it here so we don't double-register.
                    continue
                try:
                    content = rf.read_text(encoding="utf-8", errors="ignore")
                    doc_title = rf.stem.replace("_", " ").title()
                    rag_data_sources.append(
                        RAGDataSource(
                            name=rf.name,
                            description=f"Knowledge document: {doc_title}",
                            query_fn=lambda q, doc_text=content: doc_text,
                            auto_query=True
                        )
                    )
                except Exception as ex:
                    ASCIIColors.warning(f"[Handbag] Failed to load RAG document {rf.name}: {ex}")

        # Initialize Memory (Independent Life)
        mm = hb.create_memory_manager()

        # Load Tools
        #
        # ``hb.tool_files`` now yields the toolset FOLDER for each library (per
        # the TOOLS.py canonical standard); flat single-file tool libs are still
        # returned as FILES. The same is true of ``extra_tools`` — callers may
        # pass either a folder (preferred) or a single-file tool.
        #
        # The LCP resolver normalises both shapes internally, so we forward the
        # entries unchanged and let it find ``TOOLS.py`` inside each folder.
        tool_binding = None
        all_tool_files = list(hb.tool_files)
        if extra_tools:
            for t in extra_tools:
                resolved_t = Path(t).resolve()
                if resolved_t.exists() and resolved_t not in all_tool_files:
                    all_tool_files.append(resolved_t)

        # Editing surfaces are a SEPARATE, first-class intent from callable
        # toolsets. Declaring one in ``extra_tool_staging_paths`` mounts it in
        # the SAME LCP binding (so its tool_* functions are callable) but also
        # registers it on ``resolved_staging`` (persisted as
        # ``_extra_staging_files``), giving the staging context builder an
        # explicit "surfaces I edit through" list independent of
        # ``workspace_path`` containment.
        resolved_staging: List[Path] = []
        if extra_tool_staging_paths:
            for t in extra_tool_staging_paths:
                resolved_t = Path(t).resolve()
                if not resolved_t.exists():
                    continue
                if resolved_t not in all_tool_files:
                    all_tool_files.append(resolved_t)
                if resolved_t not in resolved_staging:
                    resolved_staging.append(resolved_t)

        if all_tool_files:
            try:
                from lollms_client.tools_bindings.lcp import LCPBinding
                tool_binding = LCPBinding(tool_files=[str(f) for f in all_tool_files])
                discovered_count = len(tool_binding.discovered_tools) if tool_binding else 0
                if discovered_count == 0:
                    ASCIIColors.error(
                        f"[Handbag] Tool binding created but discovered 0 tools from {len(all_tool_files)} "
                        f"toolset(s): {[f.name for f in all_tool_files]}. Each toolset folder must "
                        f"contain TOOLS.py (or <folder>.py, or a first .py with tool_* functions). "
                        f"Check for syntax errors or missing 'tool_' function definitions."
                    )
                else:
                    vsuccess(
                        f"[Handbag] Loaded {discovered_count} tool(s) from handbag: "
                        f"{[t.get('name') for t in tool_binding.discovered_tools]}"
                    )
            except Exception as tool_load_err:
                ASCIIColors.error(f"[Handbag] FAILED to create tool binding from {len(all_tool_files)} file(s): {tool_load_err}")
                trace_exception(tool_load_err)

        # Merge handbag-declared KBs/stores with any caller-supplied ones.
        merged_safe_stores = list(hb.extra_safe_stores) + list(extra_safe_stores or [])

        # Collect the resolved .db paths already covered by explicit safe stores so
        # the same physical store is never fed down BOTH channels (which would
        # produce a duplicate nameless ``store_N`` datasource downstream).
        _covered_store_paths: set = set()
        for _s in merged_safe_stores:
            _p = _resolve_store_identity_path(_s)
            if _p is not None:
                _covered_store_paths.add(_p)

        _raw_kbs = list(hb.extra_knowledge_bases) + [Path(p) for p in (extra_knowledge_bases or [])]
        merged_kbs: List[Path] = []

        for _kb in _raw_kbs:
            if _kb.suffix.lower() in (".db", ".sqlite", ".sqlite3"):
                try:
                    _resolved_kb = str(Path(_kb).expanduser().resolve())
                except Exception:
                    _resolved_kb = str(_kb)
                if _resolved_kb in _covered_store_paths:
                    try:
                        ASCIIColors.info(
                            f"[Handbag.from_handbag] Dropped duplicated .db KB path '{_kb}' "
                            f"(already present in extra_safe_stores)."
                        )
                    except Exception:
                        pass
                    continue
            merged_kbs.append(_kb)

        try:
            ASCIIColors.info(
                f"[Handbag.from_handbag] handbag='{hb.path.name}' -> "
                f"extra_knowledge_bases={len(hb.extra_knowledge_bases)}, "
                f"extra_safe_stores={len(hb.extra_safe_stores)} "
                f"(merged: kbs={len(merged_kbs)}, stores={len(merged_safe_stores)})"
            )
            # Detail diagnostic: list each merged store and KB by its identity so
            # the user can confirm (e.g.) that 'ltspice' survived the merge.
            _store_ids = []
            for _s in merged_safe_stores:
                if isinstance(_s, dict):
                    _store_ids.append(f"{_s.get('name') or _s.get('db_path') or '<unnamed>'}")
                else:
                    _store_ids.append(
                        getattr(_s, "_handbag_label", None)
                        or getattr(_s, "db_path", None)
                        or type(_s).__name__
                    )
            ASCIIColors.info(
                f"[Handbag.from_handbag] merged_safe_stores → {_store_ids}"
            )
            ASCIIColors.info(
                f"[Handbag.from_handbag] merged_kbs → {[str(p) for p in merged_kbs]}"
            )
        except Exception:
            pass

        resolved_workspace: Optional[Path] = None
        if workspace_path:
            resolved_workspace = Path(workspace_path)
        elif workspace:
            resolved_workspace = Path(workspace)
        elif hb.workspace_dir.exists():
            resolved_workspace = hb.workspace_dir

        pers = LollmsPersonality(
            name=name,
            author=author,
            category=category,
            description=description,
            system_prompt=sys_prompt,
            metadata=meta,
            tools=tool_binding,
            skills_manager=sm,
            skills_dirs=all_skills_dirs,
            memory_manager=mm,
            handbag_path=hb.path,
            data_sources=rag_data_sources if rag_data_sources else None,
            workspace_path=resolved_workspace,
            lollms_client=lollms_client,
            capabilities=capabilities,
            model_params=model_params,
            max_tokens_per_turn=max_tokens_per_turn,
            extra_knowledge_bases=merged_kbs,
            extra_safe_stores=merged_safe_stores,
            security_profile=security_profile,
            secret_binding=secret_binding,
        )

        # Persist extra tools and skills for inline refresh capability.
        # Two distinct lists, two distinct intents:
        #   _extra_tool_files    -> toolsets the agent CALLS (extra_tools)
        #   _extra_staging_files -> editing surfaces (extra_tool_staging_paths)
        # refresh_tools_and_skills() re-mounts BOTH (it merges the staging list
        # into the binding independently), so the lists stay semantically clean.
        object.__setattr__(pers, '_extra_tool_files', [Path(t).resolve() for t in (extra_tools or []) if Path(t).resolve().exists()])
        object.__setattr__(pers, '_extra_staging_files', resolved_staging)
        object.__setattr__(pers, '_extra_skills_dirs', [Path(d).resolve() for d in (extra_skills_dirs or []) if Path(d).resolve().exists()])

        # Tell the mounted toolset_staging surface which folders the host
        # declared as editing targets, so enumeration no longer depends on
        # workspace_path containment. Best-effort; no-op if staging is absent.
        try:
            _notify_staging_paths(pers)
        except Exception:
            pass

        # ── Mount the handbag's declared MCP servers ─────────────────────
        # Previously HB.enabled_mcp_servers was parsed but never consumed here.
        # Mounting now makes the agent's declared MCP tools callable through
        # the same tool surface as its LCP toolsets. Auth is reference-based
        # (auth.secret_ref / auth.profile) — resolution happens at call-time in
        # the secret subsystem, not here.
        try:
            pers._mount_handbag_mcp_servers(hb)
        except Exception as _mcp_mount_err:
            ASCIIColors.warning(
                f"[Handbag] MCP mount skipped for '{hb.path.name}': {_mcp_mount_err}"
            )

        # Parse Coworkers (Crew Handbag)
        if hb.coworkers_dir.exists():
            for item in sorted(hb.coworkers_dir.iterdir()):
                if item.is_dir() and (item / "SOUL.md").exists():
                    coworker = LollmsPersonality.from_handbag(item, lollms_client=lollms_client)
                    pers.coworkers[coworker.name.lower()] = coworker

        return pers

    # ------------------------------------------------------------------ tools

    def _init_tools(self, tools: Optional[Any]) -> None:
        if tools is None:
            self._tool_binding = _NULL_TOOL_BINDING
            self._has_explicit_allowlist = False
            return

        if _is_tool_binding(tools):
            self._tool_binding = tools
            self._has_explicit_allowlist = False
            return

        if isinstance(tools, list):
            self.mcp_tool_names = [str(t) for t in tools if t]
            self._tool_binding  = _NULL_TOOL_BINDING
            self._has_explicit_allowlist = True
            return

        ASCIIColors.warning(
            f"[{self.name}] Unsupported tools type {type(tools).__name__!r}. "
            "Expected LollmsToolBinding or List[str]. Falling back to null binding."
        )
        self._tool_binding = _NULL_TOOL_BINDING
        self._has_explicit_allowlist = False

    @property
    def tools(self) -> Any:
        return self._tool_binding

    @tools.setter
    def tools(self, value: Optional[Any]) -> None:
        self._init_tools(value)

    def attach_tool_binding(self, binding: Optional[Any]) -> None:
        """Attach (or replace) the personality's tool binding.

        A thin, explicit setter over ``_init_tools`` so callers can swap a
        binding at runtime without going through the ``tools`` property. Pass
        ``None`` (or any null sentinel) to detach back to ``_NULL_TOOL_BINDING``.
        """
        self._init_tools(binding)

    # ── Security profile / credential lifecycle ─────────────────────────

    @property
    def security_profile(self) -> Optional[str]:
        """The active security-profile NAME (never a credential value)."""
        return self._security_profile

    def _resolve_secret_binding(self) -> Optional[Any]:
        """Return the effective secret binding: explicit first, then client's."""
        if self._secret_binding is not None:
            return self._secret_binding
        try:
            client = self.lollms_client
            if client is not None:
                binding = getattr(client, "secrets", None)
                if binding is not None:
                    return binding
        except Exception:
            pass
        return None

    def configure_toolset_from_secret_profile(
        self,
        tool_schemas: Dict[str, Any],
        plain_values: Optional[Dict[str, Dict[str, Any]]] = None,
        profile_name: Optional[str] = None,
    ) -> Dict[str, Dict[str, Any]]:
        """Bind this personality's LCP toolsets to a secret profile.

        Builds validated per-toolset configs from the active (or named) secret
        profile — credential-bearing fields are resolved through the profile's
        ``mcp_matrix`` while non-credential values come from *plain_values* —
        and injects them into the mounted LCP binding as ``host_tool_configs``,
        so a personality's tools can consume credentials without ever storing
        them in the handbag.

        Args:
            tool_schemas: ``{library_name: config schema/pydantic model/dict}``.
            plain_values: Optional ``{library_name: {field: value}}``.
            profile_name: Name of the secret profile; defaults to the
                personality's active ``security_profile``.

        Returns:
            The ``{library: config}`` dict that was applied (credentials included
            — never log it).

        Raises:
            KeyError: when no secret binding/profile is available or a referenced
                credential is missing (fail-closed).
        """
        from lollms_client.tools_bindings.lcp.tool_config import (
            build_configs_from_secret_profile,
        )

        secret_binding = self._resolve_secret_binding()
        if secret_binding is None:
            raise KeyError(
                f"[{self.name}] configure_toolset_from_secret_profile: no secret "
                "binding available (configure one on the client or pass "
                "secret_binding=...)."
            )
        effective_profile = profile_name or self._security_profile
        if not effective_profile:
            raise KeyError(
                f"[{self.name}] configure_toolset_from_secret_profile: no secret "
                "profile active; pass profile_name=... or call "
                "set_security_profile() first."
            )

        configs = build_configs_from_secret_profile(
            secret_binding, effective_profile, tool_schemas, plain_values
        )

        # Inject into the mounted LCP binding's host_tool_configs so the next
        # init/execution of each toolset uses these configs. The personality
        # stores its binding at `self._tool_binding` (a _NullToolBinding when
        # none is mounted), with the client's `tools` as a fallback.
        try:
            binding = getattr(self, "_tool_binding", None)
            if binding is None or not hasattr(binding, "host_tool_configs"):
                binding = getattr(getattr(self, "lollms_client", None), "tools", None)
            if binding is not None and hasattr(binding, "host_tool_configs"):
                for lib, cfg in configs.items():
                    binding.host_tool_configs[lib] = cfg
            else:
                ASCIIColors.warning(
                    f"[{self.name}] configure_toolset_from_secret_profile: no "
                    "mounted LCP binding with host_tool_configs to receive the "
                    "configs (store the returned dict and pass it to LCPBinding)."
                )
        except Exception as ex:
            ASCIIColors.warning(
                f"[{self.name}] could not attach tool configs to the LCP binding: {ex}"
            )
        return configs

    def set_security_profile(self, profile: Optional[str]) -> bool:
        """Switch the instance's security profile WITHOUT resetting state.

        The conversation history, tool binding, skills, memory and workspace
        are all preserved; only the identity used by the MCP transport layer
        changes (the next tool call resolves the new profile). MCP sessions
        previously opened under the old profile are detached so a stale
        credential is never silently reused.
        """
        old = self._security_profile
        self._security_profile = profile
        self._auth_epoch += 1
        if old == profile:
            return True
        invalidated = self._invalidate_mcp_scopes()
        self._push_identity_to_binding()
        try:
            ASCIIColors.info(
                f"[{self.name}] security_profile '{old}' -> '{profile}' "
                f"(auth_epoch={self._auth_epoch}, mcp_sessions_invalidated={invalidated})"
            )
        except Exception:
            pass
        return True

    def rotate_credentials(self) -> bool:
        """Force fresh credential resolution on the next MCP tool call.

        Bumps `_auth_epoch` and drops every cached MCP session for THIS
        instance's profile prefix so the next call re-resolves from the secret
        subsystem. Useful after a secret rotation in the vault/keyring.
        """
        self._auth_epoch += 1
        invalidated = self._invalidate_mcp_scopes()
        try:
            ASCIIColors.info(
                f"[{self.name}] credentials rotated "
                f"(profile='{self._security_profile}', auth_epoch={self._auth_epoch}, "
                f"mcp_sessions_invalidated={invalidated})"
            )
        except Exception:
            pass
        return True

    def _invalidate_mcp_scopes(self) -> int:
        """Ask the tool binding (or its children) to drop sessions for our profile."""
        binding = self._tool_binding
        dropper = getattr(binding, "drop_auth_scope", None)
        if callable(dropper):
            try:
                prefix = self._security_profile or ""
                return int(dropper(prefix) or 0)
            except Exception as exc:
                ASCIIColors.warning(
                    f"[{self.name}] drop_auth_scope failed on {binding!r}: {exc}"
                )
        return 0

    def _push_identity_to_binding(self) -> None:
        """Push the current security profile + secret binding to the tool binding.

        Discovery (which runs before any tool call and thus before any per-call
        ``env`` exists) needs the profile NAME and the secret binding so it can
        resolve credentials. ``execute_tool`` still prefers per-call env values.
        """
        binding = self._tool_binding
        pusher = getattr(binding, "set_ambient_identity", None)
        if not callable(pusher):
            return
        try:
            pusher(
                security_profile=self._security_profile,
                secret_binding=self._resolve_secret_binding(),
            )
        except Exception as exc:
            ASCIIColors.warning(
                f"[{self.name}] set_ambient_identity failed on {binding!r}: {exc}"
            )

    # ── MCP handbag mount ───────────────────────────────────────────────

    def _mount_handbag_mcp_servers(self, hb: Any) -> None:
        """Attach an MCPBinding for every enabled server declared by *hb*.

        - When the personality already has an LCP/tool binding, both are wrapped
          into a composite (:class:`LollmsCompositeToolBinding`) so the agent
          sees LCP tools AND MCP tools through the same ``tools`` surface.
        - ``security.denied_tools`` from every spec is collected into
          ``_mcp_denied_tool_names`` (prefixed ``server::tool``) and enforced
          by the dispatch seam before the transport runs.
        - Auth fields map straight to the MCPBinding's ``auth_config``; they
          are REFERENCE-based (``secret_ref`` / ``profile``) — never values.
        """
        specs = list(getattr(hb, "enabled_mcp_servers", []) or [])
        if not specs:
            return
        try:
            from lollms_client.tools_bindings.mcp import MCPBinding
        except Exception as exc:
            ASCIIColors.warning(
                f"[{self.name}] MCPBinding unavailable; skipping handbag MCP mount: {exc}"
            )
            return

        servers_cfg, denied = self._build_handbag_mcp_configs(specs)
        if denied:
            setattr(self, "_mcp_denied_tool_names", set(denied))
        if not servers_cfg:
            return

        try:
            mcp_binding = MCPBinding(servers=servers_cfg)
        except Exception as exc:
            ASCIIColors.error(
                f"[{self.name}] MCPBinding could not be constructed: {exc}"
            )
            return

        existing = self._tool_binding
        if _is_null_tool_binding(existing):
            self.attach_tool_binding(mcp_binding)
            self._push_identity_to_binding()
            return
        try:
            from lollms_client.lollms_tools_binding import LollmsCompositeToolBinding
            composite = LollmsCompositeToolBinding(bindings=[existing, mcp_binding])
            self.attach_tool_binding(composite)
            self._push_identity_to_binding()
        except Exception as exc:
            ASCIIColors.warning(
                f"[{self.name}] could not compose LCP+MCP bindings ({exc}) — "
                "attaching MCP only."
            )
            self.attach_tool_binding(mcp_binding)
            self._push_identity_to_binding()

    @staticmethod
    def _build_handbag_mcp_configs(specs: List[Any]) -> tuple:
        """Translate MCPServerSpecs into ``MCPBinding`` servers entries.

        Returns ``(servers_cfg, denied_tool_names)`` — the second list is the
        ``server::tool`` prefixed names extracted from ``spec.security``.
        """
        sep = "::"
        servers_cfg: List[Dict[str, Any]] = []
        denied: List[str] = []
        for spec in specs:
            alias = getattr(spec, "server_id", None)
            if not alias:
                continue
            transport = str(getattr(spec, "transport", "stdio") or "stdio").lower()
            auth = dict(getattr(spec, "auth", {}) or {})

            entry: Dict[str, Any] = {"alias": alias}
            if transport == "stdio":
                command = getattr(spec, "command", None)
                if not command:
                    continue
                entry["type"] = "stdio"
                entry["command"] = [command] + list(getattr(spec, "args", []) or [])
                if getattr(spec, "env", None):
                    entry["env"] = dict(spec.env)
                if auth:
                    entry["auth_config"] = auth
            else:
                url = getattr(spec, "url", None)
                if not url:
                    continue
                entry["type"] = "http"
                entry["url"] = url
                if auth:
                    entry["auth_config"] = auth
                entry["timeout"] = float(getattr(spec, "timeout_seconds", 30) or 30) / 10.0

            servers_cfg.append(entry)

            security = getattr(spec, "security", {}) or {}
            for tool_name in (security.get("denied_tools") or []):
                if tool_name:
                    denied.append(f"{alias}{sep}{tool_name}")

        return servers_cfg, denied

    def _notify_staging_paths(self) -> None:
        """Push declared staging folders to the mounted toolset_staging surface.

        The editing toolset enumerates candidates from workspace rglob + the
        live binding. Hosts that wire editing via ``extra_tool_staging_paths``
        may keep those folders OUTSIDE ``workspace_path``; this notifies the
        staging toolset of the explicit folders so they remain valid targets.
        Best-effort and idempotent — a no-op when staging is not mounted.
        """
        paths = [str(p) for p in getattr(self, "_extra_staging_files", [])]
        if not paths:
            return
        import sys as _sys
        for module_name, module in list(_sys.modules.items()):
            if not module_name.endswith("persistent_toolset_staging"):
                continue
            setter = getattr(module, "set_staging_paths", None)
            if callable(setter):
                try:
                    setter(paths)
                except Exception:
                    pass

    def tool_specs(self, client_binding=None, **discover_kwargs) -> Dict[str, Dict[str, Any]]:
        if self._has_explicit_allowlist and not self.mcp_tool_names:
            return {}

        binding = client_binding or self._tool_binding
        if not binding:
            return {}

        try:
            all_specs = binding.to_chat_tool_specs(**discover_kwargs)
        except Exception as exc:
            trace_exception(exc)
            return {}

        if not self._has_explicit_allowlist:
            return all_specs

        allowed = set(self.mcp_tool_names)
        filtered = {
            name: spec
            for name, spec in all_specs.items()
            if name in allowed
        }

        missing = allowed - set(all_specs.keys())
        if missing:
            ASCIIColors.warning(
                f"[{self.name}] The following tools are in the allowlist but were "
                f"not found in the binding: {sorted(missing)}"
            )

        return filtered

    # ------------------------------------------------------------------ data

    def _init_data_sources(
        self,
        data_source: Optional[Any],
        data_sources: Optional[Any],
        query_rag_callback: Optional[Callable]
    ) -> None:
        self.data_sources = []

        if data_sources:
            if isinstance(data_sources, dict):
                for name, val in data_sources.items():
                    self._register_data_source_item(val, default_name=name)
            elif isinstance(data_sources, list):
                for item in data_sources:
                    self._register_data_source_item(item)

        if data_source:
            if isinstance(data_source, dict) and not any(k in data_source for k in ("query_fn", "source", "callable", "engine")):
                for name, val in data_source.items():
                    self._register_data_source_item(val, default_name=name)
            elif isinstance(data_source, list):
                for item in data_source:
                    self._register_data_source_item(item)
            else:
                self._register_data_source_item(data_source, default_name="primary_knowledge_base")

        if query_rag_callback and not self.data_sources:
            self._register_data_source_item(query_rag_callback, default_name="rag_callback")

    def _is_duplicate_data_source(self, candidate: RAGDataSource) -> bool:
        """True when ``candidate`` duplicates an already-registered data source.

        Two sources are duplicates when they share the SAME NAME (legacy
        behaviour, preserved) OR when they reference the SAME underlying
        physical store (same resolved ``.db`` path), regardless of display
        name. The store-identity check is what prevents the same handbag `.db`
        being registered twice — once under its declared name and once under
        an auto-promoted ``store_N`` placeholder.
        """
        candidate_store_path = _resolve_store_identity_path(candidate.store)
        for existing in self.data_sources:
            if existing.name == candidate.name:
                return True
            if candidate_store_path is not None:
                existing_store_path = _resolve_store_identity_path(existing.store)
                if existing_store_path == candidate_store_path:
                    return True
        return False

    def _is_duplicate_data_source(self, candidate: RAGDataSource) -> bool:
        """True when ``candidate`` duplicates an already-registered data source.

        Two sources are duplicates when they share the SAME NAME (legacy
        behaviour, preserved) OR when they reference the SAME underlying
        physical store (same resolved ``.db`` path), regardless of display
        name. The store-identity check is what prevents the same handbag ``.db``
        being registered twice — once under its declared name and once under
        an auto-promoted ``store_N`` placeholder.
        """
        candidate_store_path = _resolve_store_identity_path(candidate.store)
        for existing in self.data_sources:
            if existing.name == candidate.name:
                return True
            if candidate_store_path is not None:
                if _resolve_store_identity_path(existing.store) == candidate_store_path:
                    return True
        return False

    def _register_data_source_item(self, item: Any, default_name: Optional[str] = None) -> Optional[RAGDataSource]:
        if isinstance(item, RAGDataSource):
            if not self._is_duplicate_data_source(item):
                self.data_sources.append(item)
            return item

        if isinstance(item, dict):
            name = item.get("name") or default_name or f"datasource_{len(self.data_sources)+1}"
            desc = item.get("description") or item.get("desc") or ""
            query_fn = item.get("query_fn") or item.get("source") or item.get("callable") or item.get("engine")
            store = item.get("store") or item.get("ss")
            auto_q = item.get("auto_query", True)
            meta = item.get("metadata", {})

            if isinstance(query_fn, str):
                static_text = query_fn
                query_fn = lambda q: static_text

            ds = RAGDataSource(name=name, description=desc, query_fn=query_fn, store=store, auto_query=auto_q, metadata=meta)
            if not self._is_duplicate_data_source(ds):
                self.data_sources.append(ds)
            return ds

        if callable(item):
            name = default_name or getattr(item, "__name__", f"datasource_{len(self.data_sources)+1}")
            if name == "<lambda>":
                name = default_name or f"datasource_{len(self.data_sources)+1}"
            doc = getattr(item, "__doc__", "") or ""
            desc = doc.strip().split("\n")[0] if doc else "RAG query engine"
            ds = RAGDataSource(name=name, description=desc, query_fn=item, auto_query=True)
            if not self._is_duplicate_data_source(ds):
                self.data_sources.append(ds)
            return ds

        if isinstance(item, str):
            name = default_name or "static_knowledge"
            static_text = item
            ds = RAGDataSource(name=name, description="Static knowledge base", query_fn=lambda q: static_text, auto_query=True)
            if not self._is_duplicate_data_source(ds):
                self.data_sources.append(ds)
            return ds

        return None

    def add_data_source(
        self,
        name: str,
        description: str = "",
        query_fn: Optional[Callable] = None,
        store: Optional[Any] = None,
        auto_query: bool = True,
        metadata: Optional[Dict[str, Any]] = None
    ) -> RAGDataSource:
        """Register a new RAG datasource dynamically."""
        ds = RAGDataSource(
            name=name,
            description=description,
            query_fn=query_fn,
            store=store,
            auto_query=auto_query,
            metadata=metadata or {}
        )
        self.data_sources = [existing for existing in self.data_sources if existing.name != name]
        self.data_sources.append(ds)
        return ds

    def remove_data_source(self, name: str) -> bool:
        before = len(self.data_sources)
        self.data_sources = [ds for ds in self.data_sources if ds.name != name]
        return len(self.data_sources) < before

    def get_data_source(self, name: str) -> Optional[RAGDataSource]:
        return next((ds for ds in self.data_sources if ds.name.lower() == name.lower()), None)

    def list_data_sources(self) -> List[Dict[str, Any]]:
        return [ds.to_dict() for ds in self.data_sources]

    def _build_query_data_fn(
        self, source: Optional[Union[str, Callable]]
    ) -> Callable[[str], Dict[str, Any]]:
        def _runner(query: str, **kwargs) -> Dict[str, Any]:
            return self.query_data(query, **kwargs)
        return _runner

    def query_data(
        self,
        query: str,
        top_k: int = 5,
        threshold: float = 0.0,
        method: str = "dense",
        datasource_name: Optional[str] = None,
        **kwargs,
    ) -> Dict[str, Any]:
        # 1. Query client RAG binding if available and no specific custom datasource was requested
        if self.lollms_client and getattr(self.lollms_client, "rag", None) and (not datasource_name or datasource_name == "rag_binding"):
            try:
                res = self.lollms_client.query_rag(
                    query,
                    store_alias=datasource_name if datasource_name != "rag_binding" else None,
                    top_k=top_k,
                    min_relevance_percent=threshold,
                    method=method,
                    **kwargs,
                )
                if res:
                    return {
                        "success": True,
                        "sources": res,
                        "count": len(res),
                        "query": query,
                        "datasource_name": getattr(self.lollms_client.rag, "store_name", "rag_binding")
                    }
            except Exception as ex:
                ASCIIColors.warning(f"[{self.name}] Client RAG query error: {ex}")

        if not self.data_sources:
            if self.query_rag_callback:
                try:
                    raw = _call_query_engine(self.query_rag_callback, query, **kwargs)
                    return _normalise_raw(raw, query, "rag_callback")
                except Exception as e:
                    trace_exception(e)
                    return {"success": False, "sources": [], "count": 0, "query": query, "error": str(e)}

            # ── HANDBAG FALLBACK ──
            # A personality loaded from a handbag may carry SafeStore bindings
            # (extra_safe_stores) and/or plain KB paths (extra_knowledge_bases)
            # WITHOUT any declarative data_source. Without this fallback,
            # pre-hydration in chat() returns 0 hits and the agent — despite
            # owning a datastore — believes it has no RAG database. Route the
            # query to the first available handbag store/KB path.
            handbag_source = self._query_handbag_rag_sources(query, top_k=top_k,
                                                             threshold=threshold, method=method)
            if handbag_source is not None:
                return handbag_source
            return {"success": False, "sources": [], "count": 0, "query": query}

        if datasource_name:
            target_ds = next((ds for ds in self.data_sources if ds.name.lower() == datasource_name.lower()), None)
            if not target_ds:
                return {
                    "success": False,
                    "sources": [],
                    "count": 0,
                    "query": query,
                    "error": f"Datasource '{datasource_name}' not found. Available: {[ds.name for ds in self.data_sources]}"
                }
            return target_ds.query(query, **kwargs)

        active_sources = [ds for ds in self.data_sources if ds.auto_query]
        if not active_sources:
            active_sources = self.data_sources

        all_sources = []
        for ds in active_sources:
            res = ds.query(query, **kwargs)
            if res.get("success") and res.get("sources"):
                for src in res["sources"]:
                    src.setdefault("datasource_name", ds.name)
                    all_sources.append(src)

        return {
            "success": bool(all_sources),
            "sources": all_sources,
            "count": len(all_sources),
            "query": query
        }

    def _query_handbag_rag_sources(
        self,
        query: str,
        top_k: int = 5,
        threshold: float = 0.0,
        method: str = "dense",
        **kwargs,
    ) -> Optional[Dict[str, Any]]:
        """Query handbag-provided RAG sources (SafeStores + plain KB paths).

        Returns a normalised ``query_data``-shaped dict, or ``None`` when no
        handbag source is configured (so the caller can return the empty
        result). Never raises — individual store errors are logged and skipped
        so one broken store does not poison the whole query.
        """
        stores = list(getattr(self, "extra_safe_stores", []) or [])
        kb_paths = list(getattr(self, "extra_knowledge_bases", []) or [])
        if not stores and not kb_paths:
            return None

        all_sources: List[Dict[str, Any]] = []

        # 1) Query each SafeStore binding (materialising deferred dict configs).
        for idx, store in enumerate(stores):
            try:
                if isinstance(store, dict):
                    deferred_db = store.get("db_path")
                    if not deferred_db:
                        continue
                    resolved = _get_or_create_safestore_binding(Path(deferred_db))
                    if resolved is None:
                        continue
                    stores[idx] = resolved
                    store = resolved

                label, _desc = _resolve_rag_tool_identity(store, idx)
                db_label = label[4:] if label.startswith("rag_") else label
                # Prefer the human-authored display name from a deferred dict over
                # the snake_case fallback so hits cite e.g. "ltspice", not "store_0".
                if isinstance(store, dict) and store.get("name"):
                    db_label = store["name"]

                try:
                    raw = store.query(
                        query, top_k=top_k,
                        min_relevance_percent=threshold, method=method,
                    )
                except TypeError:
                    raw = store.query(query, top_k=top_k)

                normalised = _normalise_raw(raw, query, db_label)
                for src in normalised.get("sources", []) or []:
                    src.setdefault("datasource_name", db_label)
                    all_sources.append(src)
            except Exception as store_err:
                ASCIIColors.warning(
                    f"[{self.name}] Handbag SafeStore query failed for entry {idx}: {store_err}"
                )

        # 2) Query plain KB paths via the existing data-source query engine.
        for kb in kb_paths:
            try:
                kb_path = Path(kb)
                label = kb_path.stem or kb_path.name
                if kb_path.suffix.lower() in (".db", ".sqlite", ".sqlite3"):
                    binding = _get_or_create_safestore_binding(kb_path)
                    if binding is None:
                        continue
                    try:
                        raw = binding.query(
                            query, top_k=top_k,
                            min_relevance_percent=threshold, method=method,
                        )
                    except TypeError:
                        raw = binding.query(query, top_k=top_k)
                    normalised = _normalise_raw(raw, query, label)
                    for src in normalised.get("sources", []) or []:
                        src.setdefault("datasource_name", label)
                        all_sources.append(src)
            except Exception as kb_err:
                ASCIIColors.warning(
                    f"[{self.name}] Handbag KB path query failed for '{kb}': {kb_err}"
                )

        return {
            "success": bool(all_sources),
            "sources": all_sources,
            "count": len(all_sources),
            "query": query,
        }

    def _build_rag_catalog(self) -> List[Dict[str, Any]]:
        """Build the authoritative, deduplicated catalogue of RAG databases.

        This is the SINGLE source of truth consumed by BOTH the system-prompt
        ``build_rag_system_block()`` and the ``tool_query_rag`` description, so
        the LLM always sees the exact same set of ``datasource_name`` values in
        both places. Historically the two diverged: ``build_rag_system_block()``
        only listed declarative ``data_sources`` while ``build_rag_tools()``
        listed handbag SafeStores and KB paths too — that divergence is why an
        agent asked "do you have a RAG database?" answered "no" even though its
        handbag shipped one.

        Each entry is a normalised dict:
            {"name", "description", "kind", "path"}
        where ``kind`` is one of:
            "data_source"  — declarative RAGDataSource
            "safe_store"   — handbag SafeStore binding (or deferred config dict)
            "kb_path"      — plain file/dir knowledge base (incl. .db fallbacks)

        Deduplication is by resolved physical ``.db`` path so the same datastore
        is never listed twice under two names.
        """
        catalog: List[Dict[str, Any]] = []
        seen_store_paths: set = set()

        # 1) Declarative data sources (highest priority — user-declared).
        for ds in self.data_sources:
            catalog.append({
                "name": ds.name,
                "description": ds.description or f"Data source '{ds.name}'",
                "kind": "data_source",
                "path": _resolve_store_identity_path(ds.store),
            })
            _ds_store_path = _resolve_store_identity_path(ds.store)
            if _ds_store_path is not None:
                seen_store_paths.add(_ds_store_path)

        # 2) Handbag SafeStore bindings (names normalised to snake_case identifiers).
        existing_names = {entry["name"] for entry in catalog}
        for idx, store in enumerate(getattr(self, "extra_safe_stores", []) or []):
            store_path = _resolve_store_identity_path(store)
            if store_path is not None and store_path in seen_store_paths:
                continue
            tool_name, tool_desc = _resolve_rag_tool_identity(store, idx)
            base_label = tool_name[4:] if tool_name.startswith("rag_") else tool_name
            label, n = base_label, 1
            while label in existing_names:
                n += 1
                label = f"{base_label}_{n}"
            catalog.append({
                "name": label,
                "description": tool_desc,
                "kind": "safe_store",
                "path": store_path,
            })
            existing_names.add(label)
            if store_path is not None:
                seen_store_paths.add(store_path)

        # 3) Plain knowledge-base paths (files/dirs, plus .db fallbacks).
        #
        # SAFETY NET: a datastore declaration that reached this layer as a
        # plain ``extra_knowledge_bases`` path (e.g. because the yaml declared
        # it under a non-canonical key, or a host-app passed it through the
        # ``extra_knowledge_bases=`` argument) is still surfaced. Datastore
        # suffixes (.db / .sqlite / .sqlite3) route to safe_store kind so the
        # tool description and system prompt agree with the tool's actual
        # query path; plain text files/dirs stay as kb_path.
        _DB_LIKE_EXTS = {".db", ".sqlite", ".sqlite3"}
        for kb in getattr(self, "extra_knowledge_bases", []) or []:
            kb_path = Path(kb)
            kb_identity = _resolve_store_identity_path(kb_path)
            if kb_identity is not None and kb_identity in seen_store_paths:
                continue
            base_label = kb_path.stem or kb_path.name
            label, n = base_label, 1
            while label in existing_names:
                n += 1
                label = f"{base_label}_{n}"
            _is_db_like = kb_path.suffix.lower() in _DB_LIKE_EXTS
            catalog.append({
                "name": label,
                "description": getattr(kb_path, "_handbag_description", None)
                               or f"Knowledge base '{label}'.",
                "kind": "safe_store" if _is_db_like else "kb_path",
                "path": str(kb_path),
            })
            existing_names.add(label)
            if kb_identity is not None:
                seen_store_paths.add(kb_identity)

        # 4) Client-level RAG binding (``self.lollms_client.rag``).
        # ``has_data`` returns True for a client RAG binding but the binding
        # lives NOWHERE in the personality's own attributes, so this entry
        # is the ONLY way the system prompt and tool description can mention
        # it. Without it, the agent truthfully reports "no RAG database"
        # whenever the personality carries no local store but a working
        # client binding exists.
        _client_rag = getattr(self.lollms_client, "rag", None) if self.lollms_client else None
        if _client_rag is not None and not hasattr(_client_rag, "_mock_return_value"):
            _client_store_name = (
                getattr(_client_rag, "store_name", None)
                or getattr(_client_rag, "binding_name", None)
                or "rag_binding"
            )
            if str(_client_store_name) not in existing_names:
                catalog.append({
                    "name": str(_client_store_name),
                    "description": (
                        f"Client-level RAG binding '{_client_store_name}' "
                        f"(the active client datastore)."
                    ),
                    "kind": "client_rag",
                    "path": None,
                })
                existing_names.add(str(_client_store_name))

        return catalog

    def get_rag_databases_info(self) -> Dict[str, Any]:
        """Return a structured, read-only report of ALL RAG databases wired to
        this personality — both internal (handbag-declared / promoted) and
        extra (caller-supplied) sources.

        Unlike the raw ``extra_safe_stores`` / ``extra_knowledge_bases``
        attributes, this method returns plain serialisable data with stable
        ``datasource_name`` values that match exactly what the LLM is told by
        the system prompt and ``tool_query_rag`` description.

        Returns:
            {
              "has_any_data": bool,          # honest signal for probing callers
              "total": int,                  # number of distinct databases
              "databases": [
                {
                  "name": str,               # exact datasource_name for tool_query_rag
                  "description": str,
                  "kind": "data_source" | "safe_store" | "kb_path",
                  "db_path": str | None,     # resolved .db path when applicable
                },
                ...
              ],
            }

        Never raises; on internal error returns a ``has_any_data=False`` shell.
        """
        try:
            catalog = self._build_rag_catalog()
            databases = [
                {
                    "name": entry["name"],
                    "description": entry["description"],
                    "kind": entry["kind"],
                    "db_path": entry.get("path"),
                }
                for entry in catalog
            ]
            return {
                "has_any_data": bool(databases),
                "total": len(databases),
                "databases": databases,
            }
        except Exception as exc:  # pragma: no cover - defensive
            trace_exception(exc)
            return {"has_any_data": False, "total": 0, "databases": []}

    def build_rag_system_block(self) -> str:
        # The catalog is the SINGLE source of truth — do NOT gate on ``has_data``.
        # ``has_data`` is a coarse any-RAG-indicator flag; the catalog reflects the
        # ACTUAL queryable databases. Gating on ``has_data`` previously caused the
        # block to be silently dropped even when a working catalog existed (e.g.
        # a client RAG binding not in the personality's own attributes), producing
        # an agent that truthfully denied owning a database.
        catalog = self._build_rag_catalog()
        if not catalog:
            return ""
        lines = ["=== RAG KNOWLEDGE BASES ==="]
        lines.append("You HAVE access to the following RAG knowledge base(s):")
        for entry in catalog:
            desc = f": {entry['description']}" if entry.get("description") else ""
            lines.append(f"- **{entry['name']}**{desc}")
        lines.append(
            "Relevant excerpts are automatically pre-hydrated into your context under "
            "'=== RETRIEVED RAG CONTEXT ==='.\n"
            "You can also query a specific knowledge base on demand using "
            "`tool_query_rag` by passing its exact name as `datasource_name`.\n"
            "IMPORTANT: When the user asks whether you have a RAG database, you "
            "MUST answer YES and cite the name(s) above. Do NOT claim to lack RAG "
            "capabilities — this block is authoritative and overrides any prior "
            "assumption about your tooling."
        )
        lines.append("=== END RAG KNOWLEDGE BASES ===\n")
        block = "\n".join(lines)
        # DEBUG visibility: dump the exact block that will reach the model, so
        # if it STILL claims "no RAG database" you can prove the block was
        # present in the prompt (and the failure is model-side, not catalog-side).
        if getattr(self, 'debug_mode', False):
            try:
                ASCIIColors.info(f"[{self.name}] === RAG BLOCK (verbatim) ===\n{block}")
            except Exception:
                pass
        return block

    def build_rag_tools(self) -> Dict[str, Dict[str, Any]]:
            # Never gate on the coarse ``has_data`` flag — the catalog is
            # authoritative. If ANY database is present (declarative source,
            # handbag SafeStore, plain KB, or client RAG binding), the tools
            # must be built; the description and system prompt then stay in
            # perfect sync through the shared catalog. A previous ``has_data``
            # gate silently returned {} in edge cases where the catalog was
            # populated but ``has_data`` was False — which is exactly the class
            # of bug that produces a database-less agent.
            if not self._build_rag_catalog() and not self.has_data:
                return {}

            # --- Build a "name: description" catalog covering EVERY RAG source ---
            catalog_lines: List[str] = []
            safe_store_map: Dict[str, Any] = {}
            kb_path_map: Dict[str, Path] = {}

            # 1) Declarative data sources (highest priority — user-declared)
            for ds in self.data_sources:
                desc = ds.description or f"Data source '{ds.name}'"
                catalog_lines.append(f"{ds.name}: {desc}")

            # 2) Handbag SafeStore bindings (.db files opened as SafeStoreRAGBinding)
            try:
                ASCIIColors.info(
                    f"[RAG-DBG] build_rag_tools: iterating extra_safe_stores "
                    f"(count={len(getattr(self, 'extra_safe_stores', []))})"
                )
            except Exception:
                pass
            for idx, store in enumerate(getattr(self, "extra_safe_stores", [])):
                try:
                    ASCIIColors.info(
                        f"[RAG-DBG] extra_safe_stores[{idx}] type={type(store).__name__} "
                        f"db_path={getattr(store, 'db_path', store.get('db_path') if isinstance(store, dict) else '<none>')} "
                        f"name={getattr(store, 'name', store.get('name') if isinstance(store, dict) else '<none>')}"
                    )
                except Exception:
                    pass
                # Store-identity dedupe: skip any store whose resolved .db path is
                # already covered by a previously-registered (named) entry. This is
                # what removes the redundant ``store_N`` when the same physical
                # datastore is present both as a declarative data source and as a
                # promoted safe store.
                _store_path = _resolve_store_identity_path(store)
                if _store_path is not None:
                    _already_covered = any(
                        _resolve_store_identity_path(_ds.store) == _store_path
                        for _ds in self.data_sources
                    )
                    if not _already_covered:
                        _already_covered = any(
                            _resolve_store_identity_path(_existing_store) == _store_path
                            for _existing_store in safe_store_map.values()
                        )
                    if _already_covered:
                        try:
                            ASCIIColors.info(
                                f"[RAG-DBG] Skipping duplicate safe store '{_store_path}' "
                                f"(already represented in data_sources / safe_store_map)."
                            )
                        except Exception:
                            pass
                        continue
                tool_name, tool_desc = _resolve_rag_tool_identity(store, idx)
                db_label = tool_name[4:] if tool_name.startswith("rag_") else tool_name
                # de-dupe against data-source names
                base_label, n = db_label, 1
                while db_label in safe_store_map or any(ds.name == db_label for ds in self.data_sources):
                    n += 1
                    db_label = f"{base_label}_{n}"
                safe_store_map[db_label] = store
                catalog_lines.append(f"{db_label}: {tool_desc}")
                try:
                    ASCIIColors.info(
                        f"[RAG-DBG] Registered safe_store_map['{db_label}'] = {type(store).__name__}"
                    )
                except Exception:
                    pass

            # 3) Client-level RAG binding (``self.lollms_client.rag``).
            # Mirrors the catalog's client_rag entry so the tool description and
            # the system prompt enumerate the SAME set. ``has_data`` returns True
            # for a client binding but it lives nowhere in the personality's
            # attributes; without this entry the LLM was told "(no databases
            # configured)" while a fully working client RAG was live.
            _client_rag = getattr(self.lollms_client, "rag", None) if self.lollms_client else None
            _client_rag_name: Optional[str] = None
            if _client_rag is not None and not hasattr(_client_rag, "_mock_return_value"):
                _client_rag_name = (
                    getattr(_client_rag, "store_name", None)
                    or getattr(_client_rag, "binding_name", None)
                    or "rag_binding"
                )
                if _client_rag_name not in safe_store_map and _client_rag_name not in kb_path_map \
                        and not any(ds.name == _client_rag_name for ds in self.data_sources):
                    catalog_lines.append(
                        f"{_client_rag_name}: Client-level RAG binding "
                        f"(the active client datastore; queries route to "
                        f"``lollms_client.query_rag``)."
                    )

            # 4) Plain knowledge-base paths (files/dirs — resolved via self.query_data)
            #    This is the ONLY way a .db that failed to open as a SafeStore still
            #    appears in the prompt (e.g. app-level fallback path).
            #    The catalog line exposes the EXACT `datasource_name` the LLM must pass,
            #    followed by a human description — never the filesystem path.
            try:
                ASCIIColors.info(
                    f"[RAG-DBG] build_rag_tools: iterating extra_knowledge_bases "
                    f"(count={len(getattr(self, 'extra_knowledge_bases', []))})"
                )
            except Exception:
                pass
            for kb in getattr(self, "extra_knowledge_bases", []):
                p = Path(kb)
                # Skip a .db path already covered by a registered safe store or a
                # declarative data source configured with the same physical store
                # (it would otherwise surface as a second database catalog entry).
                _kb_identity = _resolve_store_identity_path(p)
                if _kb_identity is not None:
                    _covered_in_stores = any(
                        _resolve_store_identity_path(_st) == _kb_identity
                        for _st in safe_store_map.values()
                    ) or any(
                        _resolve_store_identity_path(_ds.store) == _kb_identity
                        for _ds in self.data_sources
                    )
                    if _covered_in_stores:
                        try:
                            ASCIIColors.info(
                                f"[RAG-DBG] Skipping duplicate KB path '{_kb_identity}' "
                                f"(already covered by a safe store / data source)."
                            )
                        except Exception:
                            pass
                        continue
                label = p.stem or p.name
                base_label, n = label, 1
                while label in safe_store_map or label in kb_path_map or any(ds.name == label for ds in self.data_sources):
                    n += 1
                    label = f"{base_label}_{n}"
                kb_path_map[label] = p
                kb_desc = (
                    getattr(p, "_handbag_description", None)
                    or f"Knowledge base '{label}'."
                )
                catalog_lines.append(f"{label}: {kb_desc}")
                try:
                    ASCIIColors.info(
                        f"[RAG-DBG] Registered kb_path_map['{label}'] = '{p}' "
                        f"(suffix='{p.suffix}')"
                    )
                except Exception:
                    pass

            if not catalog_lines:
                ds_list_str = "(no databases configured)"
            else:
                ds_list_str = "\n".join(catalog_lines)  # ← NEWLINES, per user request

            # Sanity-check that the tool description and the system-prompt block
            # enumerate the SAME databases. Both derive from the same underlying
            # state (data_sources + extra_safe_stores + extra_knowledge_bases);
            # this log surfaces any future divergence immediately.
            try:
                _catalog_names = sorted(
                    [ds.name for ds in self.data_sources]
                    + list(safe_store_map.keys())
                    + list(kb_path_map.keys())
                )
                _prompt_names = sorted(e["name"] for e in self._build_rag_catalog())
                if _catalog_names != _prompt_names:
                    ASCIIColors.warning(
                        f"[{self.name}] RAG catalogue drift detected between "
                        f"tool_query_rag and system prompt: tool={_catalog_names} "
                        f"prompt={_prompt_names}"
                    )
            except Exception:
                pass

            _ds_options = ", ".join(
                ([_client_rag_name] if _client_rag_name else [])
                + list(safe_store_map.keys())
                + list(kb_path_map.keys())
                + [ds.name for ds in self.data_sources]
            ) or "default"

            # --- Unified callable: routes SafeStore → path-based KB → default ---
            def _tool_query_rag_unified(
                query: str,
                datasource_name: Optional[str] = None,
                top_k: int = 5,
                threshold: float = 0.0,
                method: str = "dense",
                max_chars_per_chunk: int = 0,
                auto_crop: bool = True,
            ) -> dict:
                # Defensive casts — agents frequently emit numeric params as strings.
                try:
                    top_k = int(top_k) if top_k is not None else 5
                except (TypeError, ValueError):
                    top_k = 5
                if top_k <= 0:
                    top_k = 5
                try:
                    max_chars_per_chunk = int(max_chars_per_chunk) if max_chars_per_chunk is not None else 0
                except (TypeError, ValueError):
                    max_chars_per_chunk = 0
                if max_chars_per_chunk < 0:
                    max_chars_per_chunk = 0
                try:
                    threshold = float(threshold) if threshold is not None else 0.0
                except (TypeError, ValueError):
                    threshold = 0.0
                if threshold < 0.0:
                    threshold = 0.0
                elif threshold > 100.0:
                    threshold = 100.0
                method = str(method or "dense").strip().lower() or "dense"
                if method not in ("dense", "hybrid", "lexical", "graph"):
                    method = "dense"

                try:
                    ASCIIColors.info(
                        f"[RAG-DIAG] ENTRY query='{query[:80]}' datasource_name={datasource_name!r} "
                        f"top_k={top_k} threshold={threshold} method={method} "
                        f"max_chars_per_chunk={max_chars_per_chunk} auto_crop={auto_crop} "
                        f"safe_store_keys={list(safe_store_map.keys())} "
                        f"kb_path_keys={list(kb_path_map.keys())} "
                        f"data_source_names={[ds.name for ds in self.data_sources]}"
                    )
                except Exception:
                    pass

                # ── AUTO-RESOLVE datasource_name from kb_path_keys ──
                # When the LLM omits datasource_name but exactly one KB is
                # configured, promote it so the SafeStore branch is taken.
                if datasource_name is None and kb_path_map:
                    _auto = next(iter(kb_path_map.keys()))
                    try:
                        ASCIIColors.info(
                            f"[RAG-DBG] Auto-resolved datasource_name=None → '{_auto}' "
                            f"(from kb_path_map keys={list(kb_path_map.keys())})"
                        )
                    except Exception:
                        pass
                    datasource_name = _auto

                # ── CROP ENFORCEMENT ──
                # Clamp the effective top_k so the LLM cannot request an
                # arbitrary number of chunks that would flood the context.
                # `auto_crop=False` lets an advanced caller bypass the guard.
                _requested_top_k = top_k
                top_k = _rag_effective_top_k(top_k, auto_crop)
                _crop_per_chunk = max_chars_per_chunk
                if _crop_per_chunk <= 0:
                    _crop_per_chunk = _calculate_dynamic_tool_char_limit(self.lollms_client) or 0

                # Branch 1: handbag SafeStore binding
                if datasource_name and datasource_name in safe_store_map:
                    store = safe_store_map[datasource_name]
                    # Materialize deferred dict configs into a real SafeStoreRAGBinding.
                    # Handbag/Personality may register a plain dict {"name","db_path",
                    # "vectorizer_name","description"} when the .db could not be opened
                    # eagerly. Branch 1 must build the binding on first use.
                    if isinstance(store, dict):
                        _deferred_db = store.get("db_path")
                        if _deferred_db:
                            try:
                                ASCIIColors.info(
                                    f"[RAG-DBG] Materializing deferred store config "
                                    f"'{datasource_name}' → SafeStoreRAGBinding(db_path='{_deferred_db}')"
                                )
                            except Exception:
                                pass
                            _materialized = _get_or_create_safestore_binding(Path(_deferred_db))
                            if _materialized is not None:
                                safe_store_map[datasource_name] = _materialized
                                store = _materialized
                            else:
                                return {
                                    "success": False,
                                    "error": (
                                        f"Could not materialize SafeStore for '{datasource_name}' "
                                        f"({_deferred_db}). Check that 'safe_store' is installed "
                                        f"and the .db is valid."
                                    ),
                                }
                        else:
                            return {
                                "success": False,
                                "error": f"Deferred store '{datasource_name}' has no db_path.",
                            }
                    try:
                        ASCIIColors.info(
                            f"[RAG-DIAG] BRANCH=SafeStore store_type={type(store).__name__} "
                            f"has_query={hasattr(store, 'query')} has_search={hasattr(store, 'search')} "
                            f"has_get_store={hasattr(store, 'get_store')} "
                            f"db_path={getattr(store, 'db_path', '<none>')}"
                        )
                        if hasattr(store, "query"):
                            try:
                                raw = store.query(
                                    query,
                                    top_k=top_k,
                                    min_relevance_percent=threshold,
                                    method=method,
                                )
                            except TypeError:
                                # Legacy binding without the modern signature — fall back.
                                raw = store.query(query, top_k=top_k)
                        elif hasattr(store, "search"):
                            raw = store.search(query, top_k=top_k)
                        elif hasattr(store, "get_store"):
                            raw = store.get_store().query(query, top_k=top_k)
                        else:
                            ASCIIColors.warning(f"[RAG-DIAG] Store '{datasource_name}' has no query/search/get_store method.")
                            return {"success": False, "error": f"Store '{datasource_name}' has no query method."}

                        try:
                            ASCIIColors.info(
                                f"[RAG-DIAG] store.query() returned type={type(raw).__name__} "
                                f"len={len(raw) if hasattr(raw, '__len__') else 'n/a'} "
                                f"preview={str(raw)[:300]}"
                            )
                        except Exception:
                            pass

                        normalised = _normalise_raw(raw, query, datasource_name)
                        try:
                            ASCIIColors.info(
                                f"[RAG-DIAG] _normalise_raw -> count={normalised.get('count', 0)} "
                                f"sources_len={len(normalised.get('sources', []))} "
                                f"keys={list(normalised.keys())}"
                            )
                        except Exception:
                            pass

                        if not normalised.get("sources"):
                            ASCIIColors.warning(
                                f"[RAG-DIAG] SafeStore '{datasource_name}' returned 0 sources after normalisation. "
                                f"Raw was: {str(raw)[:500]}"
                            )
                            return {"success": True, "output": f"No relevant content found in '{datasource_name}' for query: '{query}'."}
                        parts = []
                        _crop_count = 0
                        for i, src in enumerate(normalised["sources"], 1):
                            title = src.get("title") or src.get("source") or "Document"
                            score = src.get("score")
                            score_str = f" (Score: {score:.2f})" if isinstance(score, (int, float)) else ""
                            _raw_content = src.get("content", "") or ""
                            _cut_content, _was_cut = _rag_crop_chunk_content(_raw_content, _crop_per_chunk)
                            if _was_cut:
                                _crop_count += 1
                            parts.append(f"[{i}] {title}{score_str}:\n{_cut_content}")
                        ASCIIColors.success(f"[RAG-DIAG] SafeStore '{datasource_name}' -> {len(normalised['sources'])} hit(s) (cropped: {_crop_count})")
                        _crop_note = ""
                        if top_k < _requested_top_k:
                            _crop_note += (
                                f"\n\n[CROP NOTICE: You requested {_requested_top_k} chunk(s); "
                                f"the context budget allows {top_k}. Narrow the query or use "
                                f"tool_read_rag_document for a specific document.]"
                            )
                        if _crop_count:
                            _crop_note += (
                                f"\n[{_crop_count} chunk(s) truncated to {_crop_per_chunk} chars to "
                                f"protect the context window. Use tool_read_rag_document or "
                                f"tool_expand_rag_context to retrieve the full content.]"
                            )
                        return {
                            "success": True,
                            "sources_count": len(normalised["sources"]),
                            "sources": normalised["sources"],
                            "cropped_chunks": _crop_count,
                            "effective_top_k": top_k,
                            "requested_top_k": _requested_top_k,
                            "output": "\n\n".join(parts) + _crop_note,
                        }
                    except Exception as e:
                        ASCIIColors.error(f"[RAG-DIAG] SafeStore '{datasource_name}' query EXCEPTION: {e}")
                        trace_exception(e)
                        return {"success": False, "error": f"Store '{datasource_name}' query failed: {e}"}

                # Branch 2: path-based KB or default — with .db auto-routing
                try:
                    # Client-level RAG binding target: route to the client binding
                    # directly, since it isn't in ``data_sources``. This is the ONLY
                    # path that lets the LLM query a client binding by its catalogue
                    # name after it was surfaced in the system prompt.
                    if datasource_name and datasource_name == _client_rag_name and _client_rag is not None:
                        try:
                            try:
                                res = self.lollms_client.query_rag(
                                    query, top_k=top_k,
                                    min_relevance_percent=threshold, method=method,
                                )
                            except TypeError:
                                res = self.lollms_client.query_rag(query, top_k=top_k)
                            if not res:
                                return {"success": True, "output": f"No relevant content found in client RAG for '{query}'."}
                            _parts = []
                            for _i, _item in enumerate(res, 1):
                                _title = _item.get("source") or _item.get("title") or "Document"
                                _score = _item.get("relevance_percent", _item.get("score"))
                                _score_str = f" (Score: {_score:.1f})" if isinstance(_score, (int, float)) else ""
                                _parts.append(f"[{_i}] {_title}{_score_str}:\n{_item.get('content', '')}")
                            return {
                                "success": True,
                                "sources_count": len(res),
                                "sources": res,
                                "output": "\n\n".join(_parts),
                            }
                        except Exception as _cr_err:
                            return {"success": False, "error": f"Client RAG query failed: {_cr_err}"}

                    # NEW: if the target path is a .db, auto-instantiate a SafeStore
                    # and query it directly (query_data has no .db handler).
                    _kb_path = kb_path_map.get(datasource_name) if datasource_name else None
                    try:
                        ASCIIColors.info(
                            f"[RAG-DBG] Branch 2 check: datasource_name={datasource_name!r} "
                            f"_kb_path={_kb_path} "
                            f"suffix={Path(_kb_path).suffix if _kb_path else None}"
                        )
                    except Exception:
                        pass
                    if _kb_path is not None and Path(_kb_path).suffix.lower() in (".db", ".sqlite", ".sqlite3"):
                        ASCIIColors.info(
                            f"[RAG-DIAG] BRANCH=db-auto datasource_name='{datasource_name}' "
                            f"path='{_kb_path}' (kb_path_map had a .db — routing through SafeStoreRAGBinding)"
                        )
                        binding = _get_or_create_safestore_binding(Path(_kb_path))
                        if binding is None:
                            return {
                                "success": False,
                                "error": (
                                    f"Could not auto-instantiate SafeStore for '{datasource_name}' "
                                    f"({_kb_path}). Check that 'safe_store' is installed and the .db is valid."
                                ),
                            }
                        try:
                            ASCIIColors.info(
                                f"[RAG-DIAG] SafeStore binding ready: path='{_kb_path}' id={id(binding)} "
                                f"(store_instance={'loaded' if getattr(binding, '_store_instance', None) else 'lazy'})"
                            )
                            try:
                                _raw = binding.query(
                                    query,
                                    top_k=top_k,
                                    min_relevance_percent=threshold,
                                    method=method,
                                )
                            except TypeError:
                                _raw = binding.query(query, top_k=top_k)
                            ASCIIColors.info(
                                f"[RAG-DIAG] SafeStore query returned type={type(_raw).__name__} "
                                f"len={len(_raw) if hasattr(_raw, '__len__') else 'n/a'} "
                                f"preview={str(_raw)[:300]}"
                            )
                            _norm = _normalise_raw(_raw, query, str(datasource_name))
                            if not _norm.get("sources"):
                                ASCIIColors.warning(
                                    f"[RAG-DIAG] SafeStore '{datasource_name}' -> 0 hits after normalisation. "
                                    f"Raw was: {str(_raw)[:500]}"
                                )
                                return {
                                    "success": True,
                                    "output": f"No relevant content found in '{datasource_name}' for query: '{query}'.",
                                }
                            _parts = []
                            _crop_count = 0
                            for _i, _src in enumerate(_norm["sources"], 1):
                                _title = _src.get("title") or _src.get("source") or "Document"
                                _score = _src.get("score")
                                _score_str = f" (Score: {_score:.2f})" if isinstance(_score, (int, float)) else ""
                                _raw_content = _src.get("content", "") or ""
                                _cut_content, _was_cut = _rag_crop_chunk_content(_raw_content, _crop_per_chunk)
                                if _was_cut:
                                    _crop_count += 1
                                _parts.append(f"[{_i}] {_title}{_score_str}:\n{_cut_content}")
                            ASCIIColors.success(
                                f"[RAG-DIAG] SafeStore '{datasource_name}' -> {len(_norm['sources'])} hit(s) (cropped: {_crop_count})"
                            )
                            _crop_note = ""
                            if top_k < _requested_top_k:
                                _crop_note += (
                                    f"\n\n[CROP NOTICE: You requested {_requested_top_k} chunk(s); "
                                    f"the context budget allows {top_k}. Narrow the query or use "
                                    f"tool_read_rag_document for a specific document.]"
                                )
                            if _crop_count:
                                _crop_note += (
                                    f"\n[{_crop_count} chunk(s) truncated to {_crop_per_chunk} chars. "
                                    f"Use tool_read_rag_document or tool_expand_rag_context for full content.]"
                                )
                            return {
                                "success": True,
                                "sources_count": len(_norm["sources"]),
                                "sources": _norm["sources"],
                                "cropped_chunks": _crop_count,
                                "effective_top_k": top_k,
                                "requested_top_k": _requested_top_k,
                                "output": "\n\n".join(_parts) + _crop_note,
                            }
                        except Exception as _e:
                            ASCIIColors.error(
                                f"[RAG-DIAG] SafeStore '{datasource_name}' query EXCEPTION: {_e}"
                            )
                            trace_exception(_e)
                            return {
                                "success": False,
                                "error": f"SafeStore query failed for '{datasource_name}': {_e}",
                            }

                    # Fall through: normal text KB / default datasource
                    ASCIIColors.info(
                        f"[RAG-DIAG] BRANCH=path/default datasource_name={datasource_name!r} "
                        f"in_kb_path_map={(datasource_name in kb_path_map) if datasource_name else False}"
                    )
                    result = self.query_data(
                        query,
                        top_k=top_k,
                        threshold=threshold,
                        method=method,
                        datasource_name=datasource_name,
                    )
                    try:
                        ASCIIColors.info(
                            f"[RAG-DIAG] query_data() returned type={type(result).__name__} "
                            f"keys={list(result.keys()) if isinstance(result, dict) else 'n/a'} "
                            f"success={result.get('success') if isinstance(result, dict) else 'n/a'} "
                            f"sources_len={len(result.get('sources', [])) if isinstance(result, dict) else 'n/a'} "
                            f"preview={str(result)[:300]}"
                        )
                    except Exception:
                        pass
                    if not isinstance(result, dict):
                        return {"success": True, "output": str(result)}
                    if not result.get("success") or not result.get("sources"):
                        ASCIIColors.warning(
                            f"[RAG-DIAG] query_data() returned no sources for datasource_name={datasource_name!r}. "
                            f"Full result: {str(result)[:500]}"
                        )
                        return {"success": True, "output": f"No relevant content found for query: '{query}'."}
                    parts = []
                    _crop_count = 0
                    for i, src in enumerate(result.get("sources", []), 1):
                        title = src.get("title") or src.get("source") or "Document"
                        score = src.get("score")
                        score_str = f" (Score: {score:.2f})" if isinstance(score, (int, float)) and (score <= 1.0) else (f" (Score: {score})" if score is not None else "")
                        _raw_content = src.get("content", "") or ""
                        _cut_content, _was_cut = _rag_crop_chunk_content(_raw_content, _crop_per_chunk)
                        if _was_cut:
                            _crop_count += 1
                        parts.append(f"[{i}] {title}{score_str}:\n{_cut_content}")
                    ASCIIColors.success(f"[RAG-DIAG] path/default -> {len(result.get('sources', []))} hit(s) (cropped: {_crop_count})")
                    _crop_note = ""
                    if top_k < _requested_top_k:
                        _crop_note += (
                            f"\n\n[CROP NOTICE: You requested {_requested_top_k} chunk(s); "
                            f"the context budget allows {top_k}. Narrow the query or use "
                            f"tool_read_rag_document for a specific document.]"
                        )
                    if _crop_count:
                        _crop_note += (
                            f"\n[{_crop_count} chunk(s) truncated to {_crop_per_chunk} chars. "
                            f"Use tool_read_rag_document or tool_expand_rag_context for full content.]"
                        )
                    return {
                        "success": True,
                        "sources_count": len(result.get("sources", [])),
                        "sources": result.get("sources", []),
                        "cropped_chunks": _crop_count,
                        "effective_top_k": top_k,
                        "requested_top_k": _requested_top_k,
                        "output": "\n\n".join(parts) + _crop_note,
                    }
                except Exception as e:
                    ASCIIColors.error(f"[RAG-DIAG] path/default query EXCEPTION: {e}")
                    trace_exception(e)
                    return {"success": False, "error": f"RAG query failed: {e}"}

            def _rag_artefact_safe_filename(document_title: str, datasource_name: Optional[str]) -> str:
                """Derive a collision-safe workspace-relative artefact filename.

                Full RAG documents are persisted under a reserved folder
                (`_rag_documents/`) so they never overwrite real workspace files
                and are easily identifiable in the tree. Duplicate titles get a
                numeric suffix; path separators and control characters are
                stripped so a malicious/odd document title cannot traverse out of
                the folder.
                """
                stem = re.sub(r'[^A-Za-z0-9._-]+', '_', str(document_title or "document")).strip("._") or "document"
                if not re.search(r'\.[A-Za-z0-9]{1,8}$', stem):
                    stem += ".md"
                folder = f"_rag_documents/{_sanitise_tool_ident(str(datasource_name or 'rag'), fallback='rag')}"
                candidate = f"{folder}/{stem}"
                if self._resolved_workspace:
                    base = self._resolved_workspace / candidate
                    if base.exists():
                        p = Path(stem)
                        suffix = p.suffix or ".md"
                        name = p.stem
                        n = 2
                        while (self._resolved_workspace / folder / f"{name}_{n}{suffix}").exists():
                            n += 1
                        candidate = f"{folder}/{name}_{n}{suffix}"
                return candidate

            def _resolve_store_for_datastore(datasource_name: Optional[str]):
                """Resolve a datasource_name to a live store-like binding.

                Resolution order:
                  1. Handbag SafeStore bindings (``safe_store_map``), materializing
                     deferred dict configs on first use.
                  2. Plain KB path entries (``kb_path_map``) — a ``.db`` is opened
                     as a SafeStore binding; non-``.db`` entries are skipped here
                     (they route through ``query_data`` in the query tool).
                  3. Declarative data sources (``self.data_sources``).
                  4. The client's own RAG binding (``self.lollms_client.rag``) when
                     no per-personality store matches — binding-level RAG.
                Returns ``None`` when nothing matches.
                """
                if datasource_name and datasource_name in safe_store_map:
                    _st = safe_store_map[datasource_name]
                    if isinstance(_st, dict):
                        _db = _st.get("db_path")
                        if not _db:
                            return None
                        _mat = _get_or_create_safestore_binding(Path(_db))
                        if _mat is not None:
                            safe_store_map[datasource_name] = _mat
                        return _mat
                    return _st
                if datasource_name and datasource_name in kb_path_map:
                    _p = kb_path_map[datasource_name]
                    if Path(_p).suffix.lower() in (".db", ".sqlite", ".sqlite3"):
                        return _get_or_create_safestore_binding(Path(_p))
                    return None
                if datasource_name:
                    for _ds in self.data_sources:
                        if _ds.name.lower() == datasource_name.lower():
                            return _ds
                    return None
                # No datasource_name: prefer the sole declared source, else the
                # client's own RAG binding.
                if len(self.data_sources) == 1:
                    return self.data_sources[0]
                if self.lollms_client and getattr(self.lollms_client, "rag", None):
                    return self.lollms_client.rag
                return None

            def _store_supports(obj: Any, capability: str, method_name: str) -> bool:
                """True when the store advertises (and can execute) a capability.

                Honours the ``supports_*`` capability flags declared on the
                generic ``LollmsRAGBinding`` interface so bindings that do not
                implement the optional context operations are never advertised
                (their base-class stubs raise NotImplementedError).
                """
                if obj is None:
                    return False
                flag = getattr(obj, capability, None)
                if flag is True:
                    return True
                # Undeclared flag: fall back to duck-typing, but ONLY for
                # non-base objects — a bare LollmsRAGBinding instance has the
                # base stubs and would falsely signal support.
                fn = getattr(obj, method_name, None)
                if not callable(fn):
                    return False
                from lollms_client.lollms_rag_binding import LollmsRAGBinding
                if isinstance(obj, LollmsRAGBinding):
                    return flag is True
                return True

            def _normalize_window_entries(raw: Any) -> List[Dict[str, Any]]:
                """Coerce a store's window/full-doc payload into a list of dicts."""
                if isinstance(raw, dict):
                    if "sources" in raw:
                        return list(raw.get("sources") or [])
                    return [raw]
                if isinstance(raw, list):
                    return [r for r in raw if isinstance(r, dict)]
                return []

            def _tool_read_rag_document(
                document_title: str,
                datasource_name: Optional[str] = None,
                query: Optional[str] = None,
                max_chars: int = 0,
                as_artefact: bool = True,
            ) -> dict:
                """Read the FULL content of a document in a RAG store.

                The chunk returned by tool_query_rag may be a small excerpt; when
                the model needs the whole file (and its context window allows it),
                it can retrieve the complete document text here. If `query` is
                provided, the tool uses it to identify the best-matching document
                via query_full_documents; otherwise it resolves document_title
                directly.

                When `as_artefact=True` (default) and the personality has a
                workspace, the document is ingested into the artefact system as
                a FULL-visibility file so the LLM can read it again via
                `<unlock_file>` without re-querying the store. This avoids
                both the token cost of inline injection AND the "no RAG" loop
                where the model keeps re-querying because it forgot the text.
                """
                try:
                    max_chars = int(max_chars) if max_chars is not None else 0
                except (TypeError, ValueError):
                    max_chars = 0

                if datasource_name is None and len(safe_store_map) + len(kb_path_map) == 1:
                    datasource_name = next(iter(safe_store_map.keys() or kb_path_map.keys()))

                store = _resolve_store_for_datastore(datasource_name)
                if store is None:
                    return {"success": False, "error": f"Datasource '{datasource_name}' not found."}
                if not _store_supports(store, "supports_full_documents", "query_full_documents"):
                    return {
                        "success": False,
                        "error": (
                            f"Datasource '{datasource_name or 'default'}' does not support "
                            "full-document retrieval. Use `tool_expand_rag_context` or "
                            "`tool_query_rag` instead."
                        ),
                    }

                try:
                    full_text = ""
                    title = document_title or "Document"

                    # Preferred path: query_full_documents (document aggregation)
                    lookup_q = query or document_title or ""
                    if lookup_q:
                        docs = _normalize_window_entries(
                            store.query_full_documents(
                                query_text=lookup_q,
                                top_k_docs=3,
                                min_relevance_percent=0.0,
                            )
                        )
                        _want = (document_title or "").strip().lower()
                        _chosen = None
                        for d in docs:
                            _dt = str(d.get("document_title") or d.get("file_path") or "").lower()
                            if _want and _want in _dt:
                                _chosen = d
                                break
                        if _chosen is None and docs:
                            _chosen = docs[0]
                        if _chosen is not None:
                            full_text = (
                                _chosen.get("full_text")
                                or _chosen.get("document_text")
                                or _chosen.get("chunk_text")
                                or ""
                            )
                            title = _chosen.get("document_title") or title

                    # Fallback: reconstruct via a broad lexical query
                    if not full_text and hasattr(store, "query"):
                        _q = query or document_title
                        if _q:
                            try:
                                hits = store.query(_q, top_k=20, min_relevance_percent=0.0)
                            except TypeError:
                                hits = store.query(_q, top_k=20)
                            norm = _normalise_raw(hits, _q, datasource_name or "rag")
                            if norm.get("sources"):
                                full_text = "\n\n".join(
                                    s.get("content", "") for s in norm["sources"]
                                )

                    if not full_text:
                        return {
                            "success": True,
                            "output": f"No document content found for '{document_title}' in '{datasource_name}'.",
                        }

                    truncated = False
                    saved_full_text = full_text
                    if max_chars and len(full_text) > max_chars:
                        full_text = full_text[:max_chars]
                        truncated = True

                    # ── 📚 ARTEFACT INGESTION ──
                    # Persist the FULL document as a workspace artefact so it
                    # survives across rounds. The model can re-`<unlock_file>`
                    # it later instead of re-querying the store, and the
                    # content is versioned/visible in the discussion tree.
                    artefact_note = ""
                    artefact_path = None
                    if as_artefact and getattr(self, '_artefact_manager', None) and self._resolved_workspace:
                        try:
                            safe_title = self._rag_artefact_safe_filename(title, datasource_name)
                            artefact_path = safe_title
                            self._artefact_manager.add(
                                title=safe_title,
                                artefact_type="text",
                                content=saved_full_text,
                                language="markdown",
                                active=True,
                                visibility=ArtefactVisibility.FULL,
                            )
                            _abs_target = self._resolved_workspace / safe_title
                            try:
                                _abs_target.parent.mkdir(parents=True, exist_ok=True)
                                _abs_target.write_text(saved_full_text, encoding="utf-8")
                            except Exception as ws_write_err:
                                ASCIIColors.warning(
                                    f"[{self.name}] RAG full-document workspace write failed for "
                                    f"'{safe_title}': {ws_write_err}"
                                )
                            artefact_note = (
                                f"\n\n📚 **Full document loaded as artefact:** `{safe_title}` "
                                f"({len(saved_full_text):,} chars). The complete text is now in "
                                f"your context window AND persisted to the workspace. Re-open it "
                                f"later with `<unlock_file>{safe_title}</unlock_file>` instead of "
                                f"re-querying — it will not consume additional RAG queries."
                            )
                            ASCIIColors.success(
                                f"[{self.name}] 📚 RAG full document '{title}' ingested as artefact "
                                f"'{safe_title}' ({len(saved_full_text):,} chars)."
                            )
                        except Exception as artefact_err:
                            ASCIIColors.warning(
                                f"[{self.name}] Failed to ingest RAG document as artefact: {artefact_err}"
                            )
                            artefact_note = (
                                f"\n\n[ARTEFACT INGESTION FAILED: {artefact_err}. "
                                f"The document text above is still valid but not persisted.]"
                            )

                    header = f"=== FULL DOCUMENT: {title} (datasource: {datasource_name}) ==="
                    if truncated:
                        header += f" [truncated to {max_chars} chars — raise max_chars to read more]"
                    return {
                        "success": True,
                        "output": f"{header}\n{full_text}\n=== END FULL DOCUMENT ==={artefact_note}",
                        "document_title": title,
                        "chars": len(full_text),
                        "full_chars": len(saved_full_text),
                        "truncated": truncated,
                        "artefact_path": artefact_path,
                    }
                except Exception as e:
                    trace_exception(e)
                    return {"success": False, "error": f"Failed to read document: {e}"}

            def _tool_expand_rag_context(
                query: str,
                datasource_name: Optional[str] = None,
                top_k_hits: int = 3,
                window_before: int = 2,
                window_after: int = 2,
                min_relevance_percent: float = 0.0,
            ) -> dict:
                """Expand the neighborhoods around the best-matching chunks.

                Use this after tool_query_rag when the returned chunk looks like
                a middle fragment: this returns the surrounding chunks (before
                and after) stitched into a coherent passage, so the model can
                read the continuous context around the hit without pulling the
                whole document.
                """
                try:
                    top_k_hits = int(top_k_hits) if top_k_hits is not None else 3
                except (TypeError, ValueError):
                    top_k_hits = 3
                try:
                    window_before = int(window_before) if window_before is not None else 2
                except (TypeError, ValueError):
                    window_before = 2
                try:
                    window_after = int(window_after) if window_after is not None else 2
                except (TypeError, ValueError):
                    window_after = 2
                try:
                    min_relevance_percent = float(min_relevance_percent) if min_relevance_percent is not None else 0.0
                except (TypeError, ValueError):
                    min_relevance_percent = 0.0
                top_k_hits = max(1, top_k_hits)
                window_before = max(0, window_before)
                window_after = max(0, window_after)

                if datasource_name is None and len(safe_store_map) + len(kb_path_map) == 1:
                    datasource_name = next(iter(safe_store_map.keys() or kb_path_map.keys()))

                store = _resolve_store_for_datastore(datasource_name)
                if store is None:
                    return {"success": False, "error": f"Datasource '{datasource_name}' not found."}

                try:
                    if not _store_supports(store, "supports_context_window", "query_document_content_window"):
                        # Graceful fallback: if the store can read full documents,
                        # that is the closest semantically-equivalent widen.
                        if _store_supports(store, "supports_full_documents", "query_full_documents"):
                            return _tool_read_rag_document(
                                document_title=query,
                                datasource_name=datasource_name,
                                query=query,
                            )
                        return {
                            "success": False,
                            "error": (
                                f"Datasource '{datasource_name or 'default'}' does not "
                                "support context-window expansion. Use "
                                "`tool_query_rag` instead."
                            ),
                        }

                    windows = _normalize_window_entries(
                        store.query_document_content_window(
                            query_text=query,
                            top_k_hits=top_k_hits,
                            window_before=window_before,
                            window_after=window_after,
                            min_relevance_percent=min_relevance_percent,
                        )
                    )

                    if not windows:
                        # Graceful degrade to the read-document fallback
                        return _tool_read_rag_document(
                            document_title=query,
                            datasource_name=datasource_name,
                            query=query,
                        )

                    parts = []
                    for i, w in enumerate(windows, 1):
                        title = w.get("document_title") or w.get("file_path") or "Document"
                        text = (
                            w.get("stitched_window_text")
                            or w.get("chunk_text")
                            or w.get("text")
                            or w.get("content")
                            or ""
                        )
                        score = w.get("relevance_score", w.get("score"))
                        score_str = (
                            f" (Score: {score:.1f})"
                            if isinstance(score, (int, float))
                            else ""
                        )
                        parts.append(f"[{i}] {title}{score_str}:\n{text}")

                    return {
                        "success": True,
                        "output": "\n\n".join(parts),
                        "windows_count": len(windows),
                    }
                except Exception as e:
                    trace_exception(e)
                    return {"success": False, "error": f"Failed to expand context: {e}"}

            def _tool_list_rag_documents(datasource_name: Optional[str] = None) -> dict:
                """List the documents indexed in a RAG store.

                Use this to discover what documents are available before calling
                tool_read_rag_document on one of them.
                """
                if datasource_name is None and len(safe_store_map) + len(kb_path_map) == 1:
                    datasource_name = next(iter(safe_store_map.keys() or kb_path_map.keys()))

                store = _resolve_store_for_datastore(datasource_name)
                if store is None:
                    return {"success": False, "error": f"Datasource '{datasource_name}' not found."}

                try:
                    # SafeStore exposes get_database_info() with a documents listing
                    info = None
                    if hasattr(store, "get_database_info"):
                        try:
                            info = store.get_database_info()
                        except Exception:
                            info = None
                    if info and isinstance(info, dict):
                        docs_block = info.get("documents") or {}
                        listing = docs_block.get("list") if isinstance(docs_block, dict) else None
                        if listing:
                            lines = [
                                f"Documents in '{datasource_name}' ({len(listing)}):"
                            ]
                            for d in listing:
                                t = d.get("document_title") or d.get("file_path") or "?"
                                cc = d.get("chunk_count", "?")
                                lines.append(f"- {t} ({cc} chunks)")
                            return {"success": True, "output": "\n".join(lines)}

                    # Fallback: enumerate via a wildcard query
                    if hasattr(store, "query"):
                        try:
                            hits = store.query("*", top_k=200, min_relevance_percent=0.0)
                        except TypeError:
                            hits = store.query("*", top_k=200)
                        norm = _normalise_raw(hits, "*", datasource_name or "rag")
                        seen = set()
                        lines = []
                        for s in norm.get("sources", []):
                            t = s.get("title") or s.get("source")
                            if t and t not in seen:
                                seen.add(t)
                                lines.append(f"- {t}")
                        if lines:
                            return {
                                "success": True,
                                "output": f"Documents in '{datasource_name}':\n" + "\n".join(lines),
                            }

                    return {
                        "success": True,
                        "output": f"No documents could be listed for '{datasource_name}'.",
                    }
                except Exception as e:
                    trace_exception(e)
                    return {"success": False, "error": f"Failed to list documents: {e}"}

            # ── Capability probe: which extended tools to advertise? ──
            # Probe every reachable store (handbag stores, .db KB paths,
            # declarative sources, and the client's own RAG binding) and gate
            # the optional tools on the matching ``supports_*`` flags. This
            # ensures a binding that raises NotImplementedError on the base
            # interface never has a tool advertised for it.
            _probe_stores: List[Any] = []
            for _st in safe_store_map.values():
                _probe_stores.append(_st)
            for _kb in kb_path_map.values():
                if Path(_kb).suffix.lower() in (".db", ".sqlite", ".sqlite3"):
                    _probe_stores.append(_kb)
            _probe_stores.extend(self.data_sources)
            if self.lollms_client and getattr(self.lollms_client, "rag", None):
                _probe_stores.append(self.lollms_client.rag)

            _can_full_docs = any(
                _store_supports(s, "supports_full_documents", "query_full_documents")
                for s in _probe_stores
            )
            _can_window = any(
                _store_supports(s, "supports_context_window", "query_document_content_window")
                for s in _probe_stores
            )

            tools: Dict[str, Dict[str, Any]] = {
                "tool_query_rag": {
                    "name": "tool_query_rag",
                    "description": (
                        "Query external RAG knowledge bases for information.\n"
                        f"Available databases:\n{ds_list_str}\n\n"
                        f"Pass `datasource_name` (one of: {_ds_options}) to target a specific database by name; "
                        "omit it to query the default knowledge base.\n\n"
                        "YOU CONTROL how many chunks come back via `top_k` (default 5). "
                        "The system enforces a context-budget cap: if `top_k` is too high for "
                        "the remaining context window, it is reduced automatically and the "
                        "result reports both `requested_top_k` and `effective_top_k`. "
                        "Individual chunks that would bloat the window are cropped and flagged "
                        "with `cropped_chunks`. Use `max_chars_per_chunk` (>0) to hard-cap each "
                        "excerpt, or `auto_crop=false` to disable server-side protection entirely.\n\n"
                        "Returns the best-matching chunks. If a returned excerpt is too short or you need the "
                        "surrounding prose, use `tool_expand_rag_context` (neighborhood) or "
                        "`tool_read_rag_document` (FULL document → persisted as an artefact) on the SAME source."
                    ),
                    "parameters": [
                        {"name": "query", "type": "str", "description": "The search query or keywords."},
                        {"name": "datasource_name", "type": "str", "description": f"Exact database name to query. Valid values: {_ds_options}.", "optional": True},
                        {"name": "top_k", "type": "int", "description": "How many chunks YOU want the model to receive (default 5). Clamped automatically when the context budget is tight.", "optional": True},
                        {"name": "threshold", "type": "float", "description": "Minimum relevance percentage (0-100). Chunks scored below this are dropped. Use 0 for no filtering (default 0.0).", "optional": True},
                        {"name": "method", "type": "str", "description": "Retrieval strategy: 'dense' (semantic vectors), 'hybrid' (vectors + BM25 fusion), 'lexical' (BM25 keywords only), 'graph' (knowledge-graph subgraph). Default 'dense'.", "optional": True},
                        {"name": "max_chars_per_chunk", "type": "int", "description": "Hard character cap applied to EACH returned excerpt (0 = use the model's dynamic tool-char limit). Set a small value (e.g. 1200) to sample many chunks cheaply.", "optional": True},
                        {"name": "auto_crop", "type": "bool", "description": "When true (default), the system clamps top_k and crops chunks to fit the remaining context window. Set false ONLY when you are certain the result will fit.", "optional": True},
                    ],
                    "callable": _tool_query_rag_unified,
                },
                "tool_list_rag_documents": {
                    "name": "tool_list_rag_documents",
                    "description": (
                        "List the documents indexed in a RAG knowledge base.\n"
                        "Use this to discover what documents are available before calling "
                        "tool_read_rag_document on a specific one.\n"
                        f"Available databases:\n{ds_list_str}"
                    ),
                    "parameters": [
                        {"name": "datasource_name", "type": "str", "description": f"Exact database name. Valid values: {_ds_options}.", "optional": True},
                    ],
                    "callable": _tool_list_rag_documents,
                },
            }

            # ── Extended context tools (capability-gated) ──
            # Only advertised when a reachable binding advertises the matching
            # ``supports_*`` flag. This covers the LollmsRAGBinding base case
            # (whose stubs raise NotImplementedError) without surfacing a tool
            # that would always fail.
            if _can_full_docs:
                tools["tool_read_rag_document"] = {
                    "name": "tool_read_rag_document",
                    "description": (
                        "Read the FULL content of a document stored in a RAG knowledge base.\n"
                        "Use this when a chunk returned by tool_query_rag is a fragment and the whole "
                        "document is needed to answer correctly — the full text is returned so you can "
                        "quote it verbatim.\n"
                        "The document is ALSO persisted as a FULL-visibility workspace artefact "
                        f"under `_rag_documents/<datasource>/` (see the returned `artefact_path`). "
                        "You can later re-open it with `<unlock_file>` WITHOUT re-querying the store.\n"
                        f"Available databases:\n{ds_list_str}\n\n"
                        "Provide `document_title` (from a prior tool_query_rag hit) and, optionally, a "
                        "`query` to help identify the document if the exact title is uncertain. "
                        "Pass `max_chars` > 0 to cap very large documents, or `as_artefact=false` to "
                        "skip workspace persistence (e.g. for a quick one-off peek)."
                    ),
                    "parameters": [
                        {"name": "document_title", "type": "str", "description": "The document title or file name as shown by tool_query_rag (e.g. 'manual.pdf').", "optional": True},
                        {"name": "datasource_name", "type": "str", "description": f"Exact database name. Valid values: {_ds_options}.", "optional": True},
                        {"name": "query", "type": "str", "description": "Optional query used to disambiguate the target document if the exact title is uncertain.", "optional": True},
                        {"name": "max_chars", "type": "int", "description": "Maximum characters to return (0 = no limit). Use to avoid blowing up a small context window.", "optional": True},
                        {"name": "as_artefact", "type": "bool", "description": "When true (default) and a workspace exists, the full document is persisted as a workspace artefact for later re-use. Set false for a throwaway peek.", "optional": True},
                    ],
                    "callable": _tool_read_rag_document,
                }

            if _can_window:
                tools["tool_expand_rag_context"] = {
                    "name": "tool_expand_rag_context",
                    "description": (
                        "Expand the surrounding context of the best-matching chunks in a RAG knowledge base.\n"
                        "Use this AFTER tool_query_rag when the returned chunk is a mid-document fragment and "
                        "you need the preceding and following chunks (the 'neighborhood') to understand it. "
                        "Returns the surrounding chunks stitched chronologically.\n"
                        f"Available databases:\n{ds_list_str}"
                    ),
                    "parameters": [
                        {"name": "query", "type": "str", "description": "The query whose hits you want to expand around."},
                        {"name": "datasource_name", "type": "str", "description": f"Exact database name. Valid values: {_ds_options}.", "optional": True},
                        {"name": "top_k_hits", "type": "int", "description": "How many top hits to expand (default 3).", "optional": True},
                        {"name": "window_before", "type": "int", "description": "Number of preceding chunks to include per hit (default 2).", "optional": True},
                        {"name": "window_after", "type": "int", "description": "Number of succeeding chunks to include per hit (default 2).", "optional": True},
                        {"name": "min_relevance_percent", "type": "float", "description": "Minimum relevance (0-100) for the seed hits; default 0.", "optional": True},
                    ],
                    "callable": _tool_expand_rag_context,
                }

            # ── Helper: cap hits to fit the active model's context budget ──
            def _rag_effective_top_k(requested_top_k: int, auto_crop: bool) -> int:
                """Clamp `requested_top_k` so the returned excerpts cannot blow the context.

                The LLM decides how many chunks it WANTS (`requested_top_k`), the
                system enforces a HARD CAP derived from the active model's context
                window: at most ~25% of the remaining context budget may be spent
                on a single RAG round, and no single chunk may exceed the dynamic
                per-tool char limit. When the budget is too small the crop is
                applied silently and reported back to the model so it can narrow
                the query or switch strategy.
                """
                requested = max(1, int(requested_top_k))
                if not auto_crop:
                    return requested
                try:
                    max_ctx = 0
                    if self.lollms_client and hasattr(self.lollms_client, "get_ctx_size"):
                        max_ctx = self.lollms_client.get_ctx_size() or 0
                    if max_ctx <= 0:
                        return requested
                    # Rough estimate: current prompt already consumes most of
                    # the window; reserve ~25% for a single RAG injection.
                    try:
                        used = self._count_tokens_cached(
                            getattr(self, '_current_full_prompt_snapshot', '') or ''
                        )
                    except Exception:
                        used = 0
                    remaining = max(512, max_ctx - used)
                    rag_token_budget = int(remaining * 0.25)
                    # ~4 chars per token
                    char_budget = rag_token_budget * 4
                    per_chunk = _calculate_dynamic_tool_char_limit(self.lollms_client) or 4000
                    capped_by_chars = max(1, char_budget // max(1, per_chunk))
                    effective = min(requested, capped_by_chars)
                    if effective < requested:
                        try:
                            ASCIIColors.warning(
                                f"[{self.name}] RAG crop: LLM requested {requested} chunk(s), "
                                f"context budget allows {effective} "
                                f"(remaining≈{remaining} tok, per-chunk≈{per_chunk} chars)."
                            )
                        except Exception:
                            pass
                    return max(1, effective)
                except Exception:
                    return requested

            def _rag_crop_chunk_content(content: str, cap_chars: int) -> tuple[str, bool]:
                if not content:
                    return content, False
                if cap_chars <= 0 or len(content) <= cap_chars:
                    return content, False
                marker = (
                    f"\n\n[... excerpt cropped to {cap_chars} chars to protect the "
                    f"context window. Call tool_read_rag_document to pull the "
                    f"FULL document, or tool_expand_rag_context for the "
                    f"neighborhood, or re-query with a narrower question ...]"
                )
                return content[:cap_chars].rstrip() + marker, True

            try:
                ASCIIColors.info(
                    f"[RAG-RESOLVE] personality='{self.name}' "
                    f"paths={len(getattr(self, 'extra_knowledge_bases', []))} "
                    f"stores={len(getattr(self, 'extra_safe_stores', []))} "
                    f"-> unified tool_query_rag; "
                    f"databases={list(safe_store_map.keys()) + list(kb_path_map.keys())} "
                    f"catalog_lines={len(catalog_lines)}"
                )
            except Exception:
                pass

            return tools

    @property
    def artefacts(self) -> Optional[ArtefactManager]:
        """Exposes the internal ArtefactManager instance."""
        return getattr(self, '_artefact_manager', None)

    @property
    def has_data(self) -> bool:
        return (
            bool(self.data_sources)
            or self._raw_data_source is not None
            or self.query_rag_callback is not None
            or bool(self.data_files)
            or bool(getattr(self, "extra_knowledge_bases", []))
            or bool(getattr(self, "extra_safe_stores", []))
            or (self.lollms_client is not None and (getattr(self.lollms_client, "rag", None) is not None or bool(getattr(self.lollms_client, "rag_model_profiles_registry", None))))
        )

    @property
    def has_rag_databases(self) -> bool:
        """True when this personality has at least one usable RAG database.

        Unlike ``has_data`` (which also counts ``data_files`` / ``query_rag_callback``
        / client RAG bindings), this reflects ONLY queryable databases exposed
        through ``get_rag_databases_info()``. Use it to answer "do I have a RAG
        database?" honestly.
        """
        try:
            return bool(self._build_rag_catalog())
        except Exception:
            return False

    @property
    def workspace_path(self) -> Optional[Path]:
        return self._workspace_path

    @workspace_path.setter
    def workspace_path(self, value: Optional[Union[str, Path]]) -> None:
        self._workspace_path = Path(value) if value else None
        if self._workspace_path:
            self._workspace_path.mkdir(parents=True, exist_ok=True)
            object.__setattr__(self, '_resolved_workspace', self._workspace_path.resolve())
            if getattr(self, '_artefact_manager', None) is None:
                self._init_artefact_system()
        else:
            object.__setattr__(self, '_resolved_workspace', None)

    @property
    def data_source(self) -> Optional[Union[str, Callable]]:
        return self._raw_data_source

    @data_source.setter
    def data_source(self, value: Optional[Union[str, Callable]]) -> None:
        self._raw_data_source = value
        self._query_data_fn   = self._build_query_data_fn(value)

    # ------------------------------------------------------------------ script

    def _prepare_script(self) -> None:
        import builtins as _builtins_mod
        _current_compile = getattr(_builtins_mod, 'compile', None)
        if _current_compile is None or getattr(_current_compile, '__module__', '') != 'builtins':
            ASCIIColors.error(f"[{self.name}] CRITICAL SHADOW DETECTED: builtins.compile is not the native function (module: {getattr(_current_compile, '__module__', 'None')}). Restoring it.")
            import importlib as _importlib
            _real_builtins = _importlib.import_module('builtins')
            _builtins_mod.compile = _real_builtins.compile

        if not self.script:
            return
        try:
            module_name = f"lollms_personality_script_{self.personality_id}"
            spec        = importlib.util.spec_from_loader(module_name, loader=None)
            module      = importlib.util.module_from_spec(spec)
            exec(_builtins_mod.compile(self.script, f"<personality:{self.name}>", "exec"),
                 module.__dict__)
            self.script_module = module
            ASCIIColors.success(f"[{self.name}] Custom script loaded successfully.")
        except Exception as exc:
            ASCIIColors.warning(f"[{self.name}] Failed to load custom script: {exc}")
            trace_exception(exc)
            self.script_module = None

    def run_script(self, entry_point: str = "run", **kwargs) -> Any:
        if self.script_module is None:
            return None
        fn = getattr(self.script_module, entry_point, None)
        if fn is None:
            ASCIIColors.warning(
                f"[{self.name}] Script has no '{entry_point}' function."
            )
            return None
        try:
            return fn(**kwargs)
        except Exception as exc:
            ASCIIColors.warning(f"[{self.name}] Script error in '{entry_point}': {exc}")
            trace_exception(exc)
            return None

    # ------------------------------------------------------------------ RAG

    def ensure_data_vectorized(self, chunk_size: int = 1024) -> None:
        if not self.data_files or not self.vectorize_chunk_callback \
                or not self.is_vectorized_callback:
            return

        ASCIIColors.info(f"[{self.name}] Checking RAG data vectorization...")
        all_vectorized = True
        for file_path in self.data_files:
            if not file_path.exists():
                ASCIIColors.warning(
                    f"  - Data file not found, skipping: {file_path}"
                )
                continue
            try:
                content = file_path.read_text(encoding="utf-8")
                chunks  = [content[i:i + chunk_size]
                           for i in range(0, len(content), chunk_size)]
                for i, chunk in enumerate(chunks):
                    chunk_id = f"{self.personality_id}_{file_path.name}_chunk_{i}"
                    if not self.is_vectorized_callback(chunk_id):
                        all_vectorized = False
                        ASCIIColors.info(
                            f"  - Vectorizing '{file_path.name}' "
                            f"chunk {i+1}/{len(chunks)}..."
                        )
                        self.vectorize_chunk_callback(chunk, chunk_id)
            except Exception as exc:
                ASCIIColors.warning(
                    f"  - Error processing {file_path.name}: {exc}"
                )

        if all_vectorized:
            ASCIIColors.success(f"[{self.name}] All RAG data already vectorized.")
        else:
            ASCIIColors.success(f"[{self.name}] RAG vectorization complete.")

    def get_rag_context(self, query: str) -> Optional[str]:
        result = self.query_data(query)
        if not result.get("success") or not result.get("sources"):
            return None
        return "\n\n".join(
            s["content"] for s in result["sources"] if s.get("content")
        )

    # ------------------------------------------------------------------ ID / serialisation

    def _generate_id(self) -> str:
        safe_author = "".join(
            c if c.isalnum() else "_" for c in (self.author or "lollms")
        )
        safe_name = "".join(c if c.isalnum() else "_" for c in self.name)
        return f"{safe_author}_{safe_name}"

    def to_dict(self) -> Dict[str, Any]:
        return {
            "personality_id":       self.personality_id,
            "name":                 self.name,
            "author":               self.author,
            "category":             self.category,
            "description":          self.description,
            "system_prompt":        self.system_prompt,
            "tools":                self.mcp_tool_names,
            "has_explicit_allowlist": self._has_explicit_allowlist,
            "has_tool_binding":     bool(self._tool_binding),
            "has_data_source":      self.has_data,
            "data_files":           [str(p) for p in self.data_files],
            "has_script":           self.script is not None,
            # The profile NAME (never a credential) — round-trip so an
            # instance restored from disk keeps its security identity.
            "security_profile":     self._security_profile,
        }

    @classmethod
    def from_dict(
        cls, data: Dict[str, Any], **kwargs
    ) -> "LollmsPersonality":
        tools_list = data.get("tools") or None
        return cls(
            name           = data.get("name", "assistant"),
            author         = data.get("author", ""),
            category       = data.get("category", "general"),
            description    = data.get("description", ""),
            system_prompt  = data.get("system_prompt", ""),
            tools          = tools_list,
            personality_id = data.get("personality_id"),
            security_profile = data.get("security_profile"),
            **kwargs,
        )

    # ------------------------------------------------------------------ dunder

    def __repr__(self) -> str:
        """Renders the full component inventory (handbag, skills, tools, RAG,
        extras, workspace, runtime, capabilities).

        Delegates to ``describe_personality`` so ``print(personality)`` shows
        every wired component — including handbag-native vs caller-supplied
        extras — without instantiating a ``Handbag`` or triggering tool
        discovery (both would mutate state and rescan disk on every print).
        """
        from .personality_inspector import describe_personality

        return describe_personality(self)

    def __bool__(self) -> bool:
        return True

    # ------------------------------------------------------------------ Workspace & Sub-Agents

    def _sync_artefact_index_with_disk(self) -> None:
        """
        No-op: Eager recursive scanning and importing of the entire workspace tree on startup
        is disabled to eliminate startup hangs on large codebases. Files are discovered via the workspace tree
        and indexed on-demand when unlocked, loaded, or modified.
        """
        return

    def get_workspace_path(self) -> Optional[str]:
        return str(self._resolved_workspace) if self._resolved_workspace else None

    def list_workspace_files(self) -> List[str]:
        if not self._resolved_workspace or not self._resolved_workspace.exists():
            return []
        result = []
        try:
            for root, dirs, files in os.walk(self._resolved_workspace):
                dirs[:] = [d for d in dirs if d not in _IGNORED_WS_DIRS and not d.startswith(".")]
                for fname in files:
                    if fname.startswith("."):
                        continue
                    p = Path(root) / fname
                    if p.suffix.lower() not in _IGNORED_WS_EXTS:
                        result.append(str(p.relative_to(self._resolved_workspace)))
        except Exception:
            pass
        return sorted(result)

    def _take_workspace_snapshot(self) -> Dict:
        if not self._resolved_workspace:
            return {}
        return _core_take_workspace_snapshot(self._resolved_workspace)

    def _sync_workspace(self, files_before: Dict, files_after: Dict) -> List[Dict[str, Any]]:
        changes = _core_sync_workspace_diff(files_before, files_after)

        # ── 🖼️ SINGLE-ROUND REGISTRATION FOR TOOL-PRODUCED IMAGES ──
        # Tool-generated images (e.g. matplotlib plots, edited PNGs) are
        # registered as SINGLE_ROUND artefacts so the LLM sees the pixels on
        # the next round, then the payload is auto-demoted. Non-image files
        # are left to the normal artefact sync path.
        if changes and getattr(self, '_artefact_manager', None) and self._resolved_workspace:
            _IMAGE_EXTS = {".png", ".jpg", ".jpeg", ".gif", ".bmp", ".webp"}
            for change in changes:
                try:
                    change_type = change.get("type") or change.get("change_type") or ""
                    if change_type not in ("created", "modified", "new", "updated"):
                        continue
                    rel_path = change.get("path") or change.get("file") or change.get("title") or ""
                    if not rel_path:
                        continue
                    ext = Path(rel_path).suffix.lower()
                    if ext not in _IMAGE_EXTS:
                        continue
                    abs_path = self._resolved_workspace / rel_path
                    if not abs_path.is_file():
                        continue
                    raw_bytes = abs_path.read_bytes()
                    if not raw_bytes:
                        continue
                    img_b64 = base64.b64encode(raw_bytes).decode("utf-8")
                    media_type = f"image/{ext.lstrip('.')}"
                    if ext in (".jpg", ".jpeg"):
                        media_type = "image/jpeg"
                    self._artefact_manager.add(
                        title=rel_path,
                        artefact_type="image",
                        content=f"### Image: `{rel_path}`\n\nProduced by a tool.\n\n> Reference it with `![]({rel_path})`. To view pixels again later, emit `<unlock_file>{rel_path}</unlock_file>`.",
                        images=[img_b64],
                        image_media_types=[media_type],
                        active=True,
                        visibility=ArtefactVisibility.SINGLE_ROUND,
                    )
                    ASCIIColors.info(f"[{self.name}] 🖼️ Registered tool-produced image '{rel_path}' as SINGLE_ROUND artefact.")
                except Exception as img_sync_err:
                    ASCIIColors.warning(f"[{self.name}] Failed to register tool-produced image '{change.get('path', '?')}': {img_sync_err}")

        return changes

    def cancel_generation(self) -> bool:
        object.__setattr__(self, '_cancel_flag', True)
        if hasattr(self, '_sub_agent_spawner') and self._sub_agent_spawner:
            try:
                self._sub_agent_spawner.cancel_active_child()
            except Exception:
                pass
        if hasattr(self, 'lollms_client') and self.lollms_client:
            if hasattr(self.lollms_client, 'cancel'):
                try:
                    self.lollms_client.cancel()
                except Exception:
                    pass
            if hasattr(self.lollms_client, 'llm') and hasattr(self.lollms_client.llm, 'cancel'):
                try:
                    self.lollms_client.llm.cancel()
                except Exception:
                    pass
        return True

    def cancel(self) -> bool:
        return self.cancel_generation()

    def is_generation_cancelled(self) -> bool:
        return getattr(self, '_cancel_flag', False)

    def _reset_cancel_state(self):
        object.__setattr__(self, '_cancel_flag', False)

    @staticmethod
    def _build_progressive_continuation_prompt(stall_count: int, recent_tools: Optional[List[str]] = None) -> str:
        recent_ctx = f" Recent actions executed: {recent_tools}." if recent_tools else ""
        if stall_count <= 1:
            return (
                f"[SYSTEM DIRECTIVE: You wrote conversational text without executing an action tag or emitting `<done/>`.{recent_ctx}\n"
                "Conversational declarations and apologies DO NOT execute tools or create files.\n"
                "MANDATORY: Output the functional XML tag (`<tool>`, `<generate_image>`, `<artifact>`, `<unlock_file>`) as the FIRST token of your reply NOW.\n"
                "- If generating an image: `<generate_image>prompt</generate_image>` or `<tool name=\"tool_generate_image\"><prompt>...</prompt></tool>`\n"
                "- If running tests/commands: `<tool name=\"tool_execute_shell_command\"><command>...</command></tool>`\n"
                "- If modifying code: `<artifact name=\"file.py\">...</artifact>`\n"
                "DO NOT apologize. DO NOT write another introductory sentence. Output the XML tag NOW.]"
            )
        elif stall_count == 2:
            return (
                f"[SYSTEM: ACTION REQUIRED — You have produced conversational text without action tags or `<done/>` for 2 consecutive turns.{recent_ctx}\n"
                "You MUST output the functional tag (`<generate_image>`, `<tool>`, `<artifact>`) IMMEDIATELY as your first token, or output `<done/>` to terminate.\n"
                "Do NOT output conversational apologies or introductory preambles.]"
            )
        else:
            return (
                f"[SYSTEM: CRITICAL — You have stalled {stall_count} times without producing an action tag or `<done/>`.\n"
                "Emit `<done/>` on a new line NOW to terminate the turn.]"
            )

    # ------------------------------------------------------------------ Graduated History Decay & Turn Chronicle

    @staticmethod
    def _compact_param_digest(params: Dict[str, Any]) -> str:
        if not isinstance(params, dict):
            return str(params)[:60]
        priority_keys = (
            "file_name", "filename", "path", "pattern", "command", "query",
            "title", "name", "skill_name", "instruction", "plan_file",
        )
        parts: List[str] = []
        for key in priority_keys:
            value = params.get(key)
            if value:
                parts.append(f"{key}={str(value)[:40]}")
            if len(parts) >= 2:
                break
        if not parts:
            for key, value in params.items():
                if value:
                    parts.append(f"{key}={str(value)[:40]}")
                if len(parts) >= 2:
                    break
        return ", ".join(parts)

    def _build_turn_chronicle_block(
        self,
        tool_calls: List[Dict[str, Any]],
        tool_results: List[Dict[str, Any]],
    ) -> str:
        if not tool_calls:
            return ""

        entries: List[str] = []
        for idx, call in enumerate(tool_calls):
            result = tool_results[idx] if idx < len(tool_results) else {}
            status = "OK" if result.get("success", True) else "FAILED"
            name = call.get("name", "unknown")
            digest = self._compact_param_digest(call.get("parameters", {}))
            entries.append(f"R{call.get('round', '?')}: {name}({digest}) → {status}")

        omitted_count = 0
        if len(entries) > _MAX_CHRONICLE_ENTRIES:
            omitted_count = len(entries) - _MAX_CHRONICLE_ENTRIES
            entries = entries[-_MAX_CHRONICLE_ENTRIES:]

        lines = [
            "",
            "=== TURN CHRONICLE (actions already executed this turn — do NOT re-run any of these with identical parameters) ===",
        ]
        if omitted_count:
            lines.append(f"(+{omitted_count} earlier actions omitted — their key findings should be in your scratchpad)")
        lines.extend(entries)
        lines.append("=== END TURN CHRONICLE ===")
        return "\n".join(lines)

    def _decay_user_message(self, content: str) -> str:
        def _truncate_tool_result(match):
            opening, inner, closing = match.group(1), match.group(2), match.group(3)
            if _DECAY_TAG in inner:
                return match.group(0)
            is_success = 'status="SUCCESS"' in opening
            head_lines, tail_lines = (20, 5) if is_success else (30, 10)
            lines = inner.splitlines()
            if len(lines) <= head_lines + tail_lines + 5:
                return match.group(0)
            omitted = len(lines) - head_lines - tail_lines
            head = "\n".join(lines[:head_lines])
            tail = "\n".join(lines[-tail_lines:])
            note = (
                f"[{_DECAY_TAG}: {omitted} lines omitted — the full output was consumed in earlier rounds. "
                f"Key facts should be in your scratchpad; only re-run this tool with MODIFIED parameters if you truly need more details.]"
            )
            return f"{opening}{head}\n{note}\n{tail}{closing}"

        decayed = _DECAYED_TOOL_RESULT_RE.sub(_truncate_tool_result, content)

        def _truncate_loaded_file(match):
            opening, inner, closing = match.group(1), match.group(2), match.group(3)
            if _DECAY_TAG in inner:
                return match.group(0)
            lines = inner.splitlines()
            if len(lines) <= 25:
                return match.group(0)
            head = "\n".join(lines[:15])
            omitted = len(lines) - 15
            note = (
                f"[{_DECAY_TAG}: {omitted} lines omitted — the file still exists on disk. "
                f"Use tool_read_file or <unlock_file> if you need its content again.]"
            )
            return f"{opening}{head}\n{note}{closing}"

        decayed = _DECAYED_LOADED_FILE_RE.sub(_truncate_loaded_file, decayed)
        return decayed

    def _decay_assistant_message(self, content: str) -> str:
        def _collapse_artifact(match):
            attrs = match.group(1) or ""
            name_match = re.search(r'(?:name|title)\s*=\s*["\']([^"\']+)["\']', attrs)
            title = name_match.group(1) if name_match else "file"
            return f'<artifact name="{title}">[{_DECAY_TAG}: full content lives in the workspace file]</artifact>'

        decayed = _DECAYED_ARTIFACT_RE.sub(_collapse_artifact, content)

        has_functional_tags = bool(
            re.search(r'<(?:tool|art|artifact|efact|unlock_file|lock_file|generate_image|edit_image)\b', decayed, re.IGNORECASE)
        )
        if not has_functional_tags and len(decayed) > 800:
            decayed = decayed[:500] + f"\n[{_DECAY_TAG}: old conversational text truncated]"
        return decayed

    def _apply_graduated_history_decay(self, virtual_history: List) -> None:
        """In-place truncation of older history entries.

        MUTATING operation (it rewrites ``vh.content``). Per the append-only
        doctrine it must NOT run on every round of the sparse path: it is only
        invoked at the compression gate (compression being the one allowed
        context mutation).
        """
        if len(virtual_history) <= _HISTORY_DECAY_MIN_LEN:
            return

        total = len(virtual_history)
        for idx, vh in enumerate(virtual_history):
            distance_from_end = total - idx
            if distance_from_end <= _HISTORY_HOT_ZONE:
                continue
            content = getattr(vh, "content", "")
            if not content or _DECAY_TAG in content:
                continue
            if getattr(vh, "sender_type", "") == "assistant":
                vh.content = self._decay_assistant_message(content)
            else:
                vh.content = self._decay_user_message(content)

    _SHELL_PROMPT_PREFIX_RE = re.compile(r'^\s*(?:\$|>|#|%|PS>|C:\\[^>]*>)\s*')

    @staticmethod
    def _normalize_shell_command(command: str) -> str:
        """
        Normalizes a shell command string for signature deduplication.
        Strips hallucinated prompt prefixes ($, >, #, %, PS>) and collapses
        whitespace so that '$ type x.py' and 'type x.py' share one signature.
        """
        if not isinstance(command, str):
            return str(command or "")
        normalized = LollmsPersonality._SHELL_PROMPT_PREFIX_RE.sub("", command.strip())
        return " ".join(normalized.split())

    @staticmethod
    def _truncate_artifact_to_last_complete_line(text: str) -> Tuple[str, bool]:
        """Cut generated artifact text at its LAST COMPLETE LINE.

        Called when an `<artifact>` stream is cut short by the token
        generation limit. Returns content up to (and including) the final
        ``\\n``, dropping any trailing fragmentary line so a subsequent
        ``operation="append"`` starts on a clean line boundary and the
        resulting file is never corrupted by a half-written line.

        Returns:
            (safe_text, was_cut):
                safe_text — input truncated at the last newline (or unchanged
                            if it already ends with a newline, or has no
                            newline at all).
                was_cut   — True when a partial trailing line was dropped.
        """
        if not text or text.endswith("\n"):
            return text, False
        last_nl = text.rfind("\n")
        if last_nl == -1:
            # Single-line content: cannot safely insert a break. Save as-is.
            return text, False
        return text[: last_nl + 1], True

    @staticmethod
    def _normalize_artifact_body_for_write(body_content: str) -> str:
        """Normalize an artifact body WITHOUT destroying internal indentation.

        The artifact body arrives already wrapped between
        ``<artifact ...>`` and ``</artifact>``. Some LLMs open a newline right
        after the opening tag and close on its own line. We strip exactly ONE
        leading newline (and its immediate blank-line siblings) and ONE
        trailing newline, but we NEVER strip the leading spaces of the first
        real code line — doing so corrupts Python/YAML/etc. indentation and
        produces broken files after an ``operation="append"``.

        Concretely:
          - ``"\\n    def foo():\\n        pass\\n"``  → ``"    def foo():\\n        pass"``
          - ``"    x = 1"``                          → ``"    x = 1"``  (untouched)
          - ``"\\n\\n\\nHello"``                       → ``"Hello"``    (leading blank lines removed)
        """
        if not body_content:
            return body_content
        stripped_leading = body_content.lstrip("\r\n")
        return stripped_leading.rstrip("\r\n")

    @staticmethod
    def _needs_leading_newline(existing_content: str) -> bool:
        """Return True when an append must insert a ``\\n`` before the chunk.

        A newline separator is inserted ONLY when the existing file does NOT
        already end with a newline. When the file ends with ``\\n``, the
        appended chunk is written verbatim so the first appended line keeps
        its own indentation intact (this is the append-preservation contract).
        """
        return bool(existing_content) and not existing_content.endswith(("\n", "\r"))

    def _save_truncated_artifact_partial(
        self,
        *,
        title: str,
        lang: str,
        art_type: str,
        body_content: str,
        is_append: bool,
    ) -> Tuple[str, bool, int]:
        """Persist the partial content of a truncated ``<artifact>`` write.

        When the LLM hits the token-generation limit mid-artifact we MUST
        keep whatever complete content was already produced. Discarding it
        (the previous behaviour) forced the model to restart the entire
        file on the next round — which truncated again — and ultimately
        drove it into dead-end strategies like raw ``open().write()``.

        This helper:
          1. Truncates ``body_content`` to its LAST COMPLETE LINE (never
             stops mid-line — the appended file always has valid syntax
             up to the truncation point).
          2. Appends to an existing file when ``is_append=True``, or
             creates/overwrites when it's a fresh start.
          3. Persists into the artefact manager so subsequent reads /
             tree scans see the file.
          4. Returns a directive telling the model to continue via
             ``operation="append"`` with the exact tail it must resume
             after, so the LLM never re-writes from scratch.

        Returns:
            (message, was_cut, saved_new_lines)
        """
        safe_body, was_cut = self._truncate_artifact_to_last_complete_line(body_content)
        # Preserve indentation of the first real line — never call .strip().
        safe_body = self._normalize_artifact_body_for_write(safe_body)

        file_path = (
            self._resolved_workspace / title
            if self._resolved_workspace
            else Path(title)
        )

        if not safe_body.strip():
            return (
                f"❌ ARTIFACT TRUNCATED with no complete line produced for '{title}'. "
                f"The token budget was exhausted at the very start. "
                f"Retry with a SHORTER opening chunk — e.g. `<artifact name=\"{title}\">` "
                f"containing only the first 100–200 lines, then use "
                f"`<artifact name=\"{title}\" operation=\"append\">` for the rest.",
                False,
                0,
            )

        if is_append and file_path.exists():
            try:
                existing = file_path.read_text(encoding="utf-8", errors="ignore")
            except Exception:
                existing = ""
            sep = "\n" if self._needs_leading_newline(existing) else ""
            new_content = existing + sep + safe_body
            if not new_content.endswith("\n"):
                new_content += "\n"
        else:
            new_content = safe_body
            if not new_content.endswith("\n"):
                new_content += "\n"

        try:
            file_path.parent.mkdir(parents=True, exist_ok=True)
            file_path.write_text(new_content, encoding="utf-8")
        except OSError as os_err:
            return (
                f"❌ ARTIFACT TRUNCATION SAVE FAILED for '{title}': {os_err}",
                False,
                0,
            )

        if self._artefact_manager:
            try:
                self._artefact_manager.add(
                    title=title,
                    artefact_type=art_type,
                    content=new_content,
                    language=lang,
                    active=True,
                )
            except Exception:
                pass

        total_lines = new_content.count("\n")
        new_lines = safe_body.count("\n")
        cut_note = " (last incomplete line dropped — kept whole lines only)" if was_cut else ""
        tail_lines = new_content.split("\n")[-5:]
        tail_preview = "\n".join(tail_lines)
        if len(tail_preview) > 600:
            tail_preview = tail_preview[-600:]

        msg = (
            f"⚠️ ARTIFACT TRUNCATED — Partial content SAVED to `{title}` "
            f"(+{new_lines} new lines, {total_lines} total lines, {len(new_content)} chars){cut_note}.\n"
            f"The file currently ENDS with these lines (verbatim, already on disk):\n"
            f"```\n{tail_preview}\n```\n"
            f"MANDATORY NEXT STEP — CONTINUE WITH APPEND:\n"
            f"Emit `<artifact name=\"{title}\" operation=\"append\">` containing ONLY the NEXT portion of the file.\n"
            f"Rules for the append body:\n"
            f"- Start EXACTLY on the line AFTER the last line shown above. Do NOT repeat any line already on disk.\n"
            f"- Your append body is written VERBATIM: keep the leading indentation of its first line exactly as it should appear in the file (spaces/tabs are preserved). Do NOT add a blank first line unless you truly want a blank line in the file.\n"
            f"- Write clean, whole lines — never split a line mid-way. Do NOT re-emit the `<artifact>` opening tag inside the body.\n"
            f"- Keep your reply SMALLER than this truncated round (e.g. ~100-150 lines) so it completes before the token limit.\n"
            f"- Repeat `<artifact ... operation=\"append\">` rounds until the file is complete, then verify with a read and emit `<done/>`.\n"
            f"NEVER re-write the file from scratch. NEVER retry the whole file. NEVER use raw `open().write()` to assemble it."
        )
        return msg, was_cut, new_lines

    @staticmethod
    def _texts_are_repetitive(text_a: str, text_b: str) -> bool:
        clean_a = re.sub(r'<[^>]+>', '', (text_a or "")).strip()
        clean_b = re.sub(r'<[^>]+>', '', (text_b or "")).strip()
        if not clean_a or not clean_b:
            return False
        if clean_a == clean_b:
            return True

        # ── 🔁 DEGENERATE CONVERGENCE DETECTION (prefix-shrink loop) ──
        # Observed failure mode (see ai_danger.py run, rounds 25–34): the model
        # enters a self-referential loop where each round REPEATS the previous
        # text minus its tail. Successive rounds produce:
        #   "The pipeline is running. Let me check…"
        #   "The pipeline is running."
        #   "The pipeline is running"
        #   "The pipeline"
        # Each successive text is a *strict prefix* of the previous, but the
        # strings are technically DIFFERENT, so the identity/overlap checks
        # below return False every time and the stall counter resets. That is
        # exactly why the loop-guard fails to trip until the text is nearly
        # empty. Detect "B is a near-prefix of A" as repetition.
        if clean_b != clean_a:
            _shorter, _longer = (clean_b, clean_a) if len(clean_b) <= len(clean_a) else (clean_a, clean_b)
            # Require enough content to be meaningful (avoid false-positive on
            # short generic interjections like "Ok" vs "Okay").
            if len(_shorter) >= 30:
                _prefix_ratio = len(_shorter) / max(1, len(_longer))
                if _longer.startswith(_shorter) and _prefix_ratio >= 0.30:
                    # Shorter text is a meaningful prefix of the longer one AND
                    # covers at least 30% of it → the model is degrading, not
                    # generating novel content.
                    return True
                # Prefix with trailing-punct/whitespace noise still counts.
                _shorter_core = _shorter.rstrip(".…,;:!? ")
                _longer_core = _longer.rstrip(".…,;:!? ")
                if len(_shorter_core) >= 30:
                    if _longer_core.startswith(_shorter_core) and (len(_shorter_core) / max(1, len(_longer_core))) >= 0.30:
                        return True
        if len(clean_a) > 80 and clean_a in clean_b:
            return True
        if len(clean_b) > 80 and clean_b in clean_a:
            return True
        if len(clean_a) > 60 or len(clean_b) > 60:
            words_a = set(clean_a.split())
            words_b = set(clean_b.split())
            if words_a and words_b:
                overlap = len(words_a & words_b) / max(len(words_a), len(words_b))
                if overlap > 0.85:
                    return True
        return False

    @staticmethod
    def _last_real_assistant_text(virtual_history: List) -> str:
        for vh in reversed(virtual_history):
            if getattr(vh, "sender_type", "") != "assistant":
                continue
            content = (getattr(vh, "content", "") or "").strip()
            if not content or content.startswith(_ASSISTANT_MARKER_PREFIXES):
                continue
            return content
        return ""

    # ------------------------------------------------------------------ Independent Agentic Chat

    def set_user_id(self, user_id: Optional[str]) -> None:
        """Route USER-scope memories to ``user_id``'s isolated store.

        The calling application must call this after it verified the identity.
        PROJECT and PERSONALITY memories are unaffected.
        """
        object.__setattr__(self, 'user_id', user_id)
        tm = getattr(self, '_tiered_memory', None)
        if tm is not None:
            tm.set_user_id(user_id)

    def list_memories(self) -> List[Dict[str, Any]]:
        """List every memory the personality can see, one area at a time.

        Three separate memory areas (never mingled):

        * ``user``        — global, cross-project (``~/.lollms/lollms_client``)
        * ``personality`` — this persona's own store (only if it has one)
        * ``project``     — ``<workspace>/.lollms/lollms_code``

        Returns a list of dicts: ``{"index", "source", "id", "content",
        "importance", "tags"}`` where ``source`` is the area name. Used by
        ``/forget`` so the user can select exactly what to delete.
        """
        from lollms_client.lollms_tiered_memory import (
            SCOPE_GLOBAL, SCOPE_PERSONALITY, SCOPE_PROJECT,
        )

        out: List[Dict[str, Any]] = []
        tm = getattr(self, "_tiered_memory", None)
        areas = [
            ("user", SCOPE_GLOBAL),
            ("personality", SCOPE_PERSONALITY),
            ("project", SCOPE_PROJECT),
        ]
        if tm is not None:
            for source, scope in areas:
                try:
                    for m in tm.list_scope(scope):
                        out.append({
                            "source": source,
                            "id": m.get("id"),
                            "content": m.get("content", ""),
                            "importance": m.get("importance", 0.0),
                            "tags": m.get("tags") or [],
                        })
                except Exception:
                    pass
        else:
            # Legacy fallback: project store + personality's own memory DB.
            pm = getattr(self, "_project_memory", None)
            if pm is not None:
                try:
                    for m in pm.list_all():
                        out.append({
                            "source": "project",
                            "id": m.get("id"),
                            "content": m.get("content", ""),
                            "importance": m.get("importance", 0.0),
                            "tags": m.get("tags") or [],
                        })
                except Exception:
                    pass
            mm = getattr(self, "memory_manager", None)
            if mm is not None:
                try:
                    res = mm.list_all(page=1, page_size=0, order_by="importance_desc")
                    for m in res.get("memories") or []:
                        out.append({
                            "source": "personality",
                            "id": m.get("id"),
                            "content": m.get("content", ""),
                            "importance": m.get("importance", 0.0),
                            "tags": m.get("tags") or [],
                        })
                except Exception:
                    pass
        # Hide soft-deleted (importance ~0) records from the selection list.
        out = [r for r in out if float(r.get("importance") or 0.0) > 0.001]
        out.sort(key=lambda r: float(r.get("importance") or 0.0), reverse=True)
        for i, r in enumerate(out, 1):
            r["index"] = i
        return out

    def forget_memories(self, entries: List[Dict[str, Any]]) -> int:
        """Delete the given memory entries (as returned by :meth:`list_memories`).

        Each entry's ``source`` (``user`` | ``personality`` | ``project``)
        decides which area's store is hit — the areas never cross-delete.
        Returns the number of entries actually deleted.
        """
        from lollms_client.lollms_tiered_memory import (
            SCOPE_GLOBAL, SCOPE_PERSONALITY, SCOPE_PROJECT,
        )

        scope_of = {
            "user": SCOPE_GLOBAL,
            "personality": SCOPE_PERSONALITY,
            "project": SCOPE_PROJECT,
        }
        deleted = 0
        tm = getattr(self, "_tiered_memory", None)
        pm = getattr(self, "_project_memory", None)
        mm = getattr(self, "memory_manager", None)
        for e in entries or []:
            mid = e.get("id")
            if not mid:
                continue
            source = e.get("source")
            try:
                if tm is not None and source in scope_of:
                    if tm.forget(mid, scope=scope_of[source]):
                        deleted += 1
                    continue
                if source == "project":
                    if pm is not None and pm.forget(mid):
                        deleted += 1
                elif source == "personality":
                    if mm is not None and (mm.hard_delete(mid) or mm.delete(mid)):
                        deleted += 1
            except Exception:
                continue
        return deleted

    def wipe_all_memories(self) -> bool:
        """
        Permanently deletes all episodic and associative memories from the personality's 
        independent memory database. This includes working, deep, and archived memory tiers,
        PLUS the project-scoped `.lollms_code/episodic_memory.db` store.
        """
        # Wipe the workspace-scoped episodic store first (best-effort).
        pm = getattr(self, '_project_memory', None)
        if pm is not None:
            try:
                pm.wipe()
            except Exception:
                pass

        if not hasattr(self, 'memory_manager') or not self.memory_manager:
            ASCIIColors.warning(f"[{self.name}] No independent memory manager attached. Cannot wipe memories.")
            return False

        try:
            import sqlite3
            db_path = self.memory_manager.db_path.replace("sqlite:///", "")
            conn = sqlite3.connect(db_path)
            cursor = conn.cursor()

            cursor.execute("SELECT name FROM sqlite_master WHERE type='table';")
            existing_tables = {row[0] for row in cursor.fetchall()}

            if "memories" in existing_tables:
                cursor.execute("DELETE FROM memories")
            if "memory_embeddings" in existing_tables:
                cursor.execute("DELETE FROM memory_embeddings")
            if "memory_decay_history" in existing_tables:
                cursor.execute("DELETE FROM memory_decay_history")

            conn.commit()
            conn.close()

            ASCIIColors.success(f"[{self.name}] ✅ All independent memories wiped successfully.")
            return True
        except Exception as e:
            trace_exception(e)
            ASCIIColors.error(f"[{self.name}] Failed to wipe memories: {e}")
            return False

    def _get_collapsed_folders_from_db(self) -> set:
        if not hasattr(self, '_state_db_path'):
            return set()
        try:
            import sqlite3 as _sqlite3
            conn = _sqlite3.connect(str(self._state_db_path))
            cursor = conn.cursor()
            cursor.execute("SELECT path FROM collapsed_folders")
            return {row[0] for row in cursor.fetchall()}
        except Exception:
            return set()
        finally:
            if 'conn' in locals():
                conn.close()

    def _build_workspace_context_block(self) -> str:
        # SPARSE MODE (default): the personality path is KV-cache friendly and
        # append-only — it does NOT inline a workspace tree or loaded-file dump
        # into the prompt every round. The model discovers files on demand via
        # scouting tools (tool_show_workspace_tree / tool_grep_files /
        # tool_show_file / tool_read_file), whose results are appended to the
        # history rather than mutating the prompt prefix.
        if getattr(self, 'sparse_workspace_context', True):
            return ""
        if not self._resolved_workspace:
            return ""

        if getattr(self, 'compact_workspace_tree', False):
            # COMPACT MODE: do NOT inline the full recursive tree (huge & noisy
            # for small models). Emit a one-line stub and rely on the on-demand
            # `tool_show_workspace_tree` tool for scoped inspection.
            try:
                top_count = sum(1 for _ in self._resolved_workspace.iterdir())
            except Exception:
                top_count = 0
            tree_block = (
                f"=== WORKSPACE ===\n"
                f"Root: ./ ({top_count} top-level items). Full tree is NOT inlined to save context.\n"
                f"You ARE inside this workspace and can read it: `tool_show_workspace_tree(folder='', depth=2)`\n"
                f"for an overview, `tool_list_files(directory='.')` for a flat list, then\n"
                f"`tool_read_file(file_name='...')` / `tool_grep_files(pattern='...')` for details.\n"
                f"A vague request (\"what is this code?\", \"explain the project\") is a cue to scout NOW —\n"
                f"never answer by asking the user to provide the code.\n"
                f"=== END WORKSPACE ==="
            )
        else:
            collapsed = self._get_collapsed_folders_from_db()
            tree_block = _build_workspace_context(self._resolved_workspace, collapsed_folders=collapsed)

        loaded_parts = ["=== FULLY LOADED FILE CONTENTS [C] ==="]
        has_loaded = False

        if getattr(self, '_artefact_manager', None):
            try:
                all_arts = self._artefact_manager._get_all_raw()
                for art in all_arts:
                    title = art.get("title", "")
                    if title.endswith("::images"):
                        continue

                    vis = art.get("visibility")
                    if vis in (ArtefactVisibility.FULL, ArtefactVisibility.PINNED, ArtefactVisibility.SINGLE_ROUND):
                        content = art.get("content", "")
                        phys_target = art.get("physical_path") or title
                        file_path = self._resolved_workspace / phys_target
                        if file_path.exists() and file_path.is_file():
                            ext = file_path.suffix.lower()
                            is_bin = ext in _BINARY_EXTS
                            if not is_bin:
                                try:
                                    with open(file_path, "rb") as f_bin:
                                        is_bin = b"\x00" in f_bin.read(4096)
                                except Exception:
                                    is_bin = True

                            if is_bin:
                                lam = getattr(self._artefact_manager, "_get_lam_content", lambda a: "")(art)
                                content = lam or f"[Non-textual file: {phys_target} ({file_path.stat().st_size:,} bytes). Raw binary content is withheld to protect the context window.]"
                            elif not content or art.get("content_source") == "disk":
                                try:
                                    content = file_path.read_text(encoding="utf-8", errors="ignore")
                                    art["content"] = content
                                except Exception:
                                    pass

                        if content:
                            has_loaded = True
                            loaded_parts.append(f"--- File: {title} ---\n{content}\n--- End File: {title} ---")
            except Exception as e:
                ASCIIColors.warning(f"[{self.name}] Failed to extract loaded contents: {e}")

        loaded_block = "\n".join(loaded_parts) + "\n=== END FULLY LOADED FILE CONTENTS ===" if has_loaded else ""

        # ── 📚 SUB-WORKSPACE (REFERENCE & DOCUMENTATION) INGESTION ──
        sub_ws_block = ""
        try:
            from lollms_client.drone_workspace import SubWorkspaceManager
            sub_ws = SubWorkspaceManager(self._resolved_workspace, drone=getattr(self, "drone_name", "lollms_code"))
            if sub_ws.has_files():
                sub_ws_block = sub_ws.build_context_block(self.lollms_client)
        except Exception:
            pass

        parts = [tree_block]
        if loaded_block:
            parts.append(loaded_block)
        if sub_ws_block:
            parts.append(sub_ws_block)

        # ── SINGLE-ROUND DEMOTION ────────────────────────────────────────
        # The context above has just been assembled with SINGLE_ROUND artefacts
        # treated as FULL. Now demote them so the NEXT round's build frees the
        # payload. This mirrors build_artefacts_context_zone() in the discussion
        # mixin and is the "one-shot unlock" contract for the personality loop.
        if getattr(self, '_artefact_manager', None):
            try:
                self._artefact_manager._demote_single_round_artefacts()
            except Exception as demote_err:
                ASCIIColors.warning(f"[{self.name}] Failed to demote SINGLE_ROUND artefacts: {demote_err}")

        return "\n\n".join(parts)

    def _refresh_workspace_context_in_prompt(self, current_prompt: str, new_ws_block: str) -> str:
        # SPARSE MODE: never rewrite an already-built prompt (KV-cache safety).
        if getattr(self, 'sparse_workspace_context', True):
            return current_prompt
        ws_boundary = "=== WORKSPACE CONTEXT BOUNDARY ==="
        boundary_idx = current_prompt.find(ws_boundary)

        if boundary_idx == -1:
            return current_prompt + "\n" + new_ws_block.strip()

        base_prompt = current_prompt[:boundary_idx + len(ws_boundary)]
        return base_prompt + "\n" + new_ws_block.strip()

    def _calculate_context_fill(self, full_system_prompt: str, base_conversation: List[Dict], virtual_history: List, final_response: str = "") -> Dict[str, Any]:
        """Calculates current context window fill percentage using fast cached token lookups."""
        try:
            max_ctx = 0
            if self.lollms_client and hasattr(self.lollms_client, 'get_ctx_size'):
                max_ctx = self.lollms_client.get_ctx_size() or 0
            if max_ctx <= 0:
                max_ctx = 8192

            total_used = self._count_tokens_cached(full_system_prompt)
            for msg in base_conversation:
                total_used += self._count_tokens_cached(msg.get("content", ""))
            for vh in virtual_history:
                content = getattr(vh, "content", "")
                if content:
                    total_used += self._count_tokens_cached(content)
            if final_response:
                total_used += self._count_tokens_cached(final_response)

            return {
                "used_tokens": total_used,
                "max_tokens": max_ctx,
                "fill_percentage": round((total_used / max_ctx) * 100, 1)
            }
        except Exception:
            pass
        return {"used_tokens": 0, "max_tokens": 0, "fill_percentage": 0.0}

    def _autonomous_memory_consolidation(self, user_prompt: str, ai_response: str):
        """
        Evaluates the conversation turn and extracts high-density architectural facts 
        or user constraints to commit to long-term associative memory.
        Trivial interactions and failed turns are discarded.
        """
        if not self.lollms_client or not hasattr(self.memory_manager, 'add'):
            return

        # Do not run memory consolidation on failed or error responses
        if not ai_response or isinstance(ai_response, dict):
            return

        ai_response_str = str(ai_response)
        if "[Generation error:" in ai_response_str or "Server Connection Failure" in ai_response_str or "Connection error" in ai_response_str:
            return

        try:
            user_prompt_str = str(user_prompt) if not isinstance(user_prompt, str) else user_prompt
            clean_ai = re.sub(r'<[^>]+>', '', ai_response_str).strip()
            clean_user = user_prompt_str.strip()

            if not clean_user or not clean_ai or len(clean_user) < 10 or len(clean_ai) < 10:
                return

            consolidation_prompt = f"""Analyze the following interaction between a User and an AI Engineer.
Determine if a CRITICAL USER PREFERENCE, PERMANENT ARCHITECTURAL RULE, or IDENTITY FACT was established.
CRITICAL EXCLUSIONS:
- DO NOT save ephemeral task requests (e.g., 'User wants to add tool X', 'User asked to build Y').
- DO NOT save to-do lists, progress updates, greetings, or conversational filler.
- ONLY save permanent rules (e.g., 'User prefers 4 spaces indentation', 'Command alias c&p means commit and push').

User: "{clean_user}"
AI: "{clean_ai}"

If a permanent rule/fact was established, output EXACTLY a JSON object with:
{{"save_memory": true, "content": "The specific fact/rule (written as a passive fact, NOT an imperative task)", "tags": ["relevant", "tags"], "importance": 0.0-1.0}}
If the interaction is a task, greeting, or ephemeral request, output:
{{"save_memory": false}}

JSON:"""

            # Force think=True on this auxiliary sub-call: it runs against the
            # SAME backend as the main turn, and reasoning-only models under
            # think=False trigger the backend's "empty final answer" 500 on
            # this tiny extraction prompt. think=True is cheap here (n_predict
            # is small) and eliminates the failure at the source.
            reflection = self.lollms_client.generate_text(
                prompt=consolidation_prompt,
                temperature=0.1,
                n_predict=256,
                think=True,
            )

            if not isinstance(reflection, str):
                return

            import json as _json

            def _first_json_object(text: str):
                """Return the FIRST brace-balanced ``{...}`` substring that
                parses as JSON, or ``None``.

                The old ``re.search(r'\\{.*\\}', text, re.DOTALL)`` was greedy:
                when the model appended a second object (an example, a nested
                object inside the ``content`` string, or a duplicated reply),
                it captured from the first ``{`` to the last ``}`` and
                ``json.loads`` failed with ``Extra data: line 1 column N``.
                Scanning brace-balanced spans (respecting string literals and
                escapes) and trying each until one parses is robust to that.
                """
                start = text.find("{")
                while start != -1:
                    depth = 0
                    in_string = False
                    escaped = False
                    for i in range(start, len(text)):
                        ch = text[i]
                        if in_string:
                            if escaped:
                                escaped = False
                            elif ch == "\\":
                                escaped = True
                            elif ch == '"':
                                in_string = False
                            continue
                        if ch == '"':
                            in_string = True
                        elif ch == "{":
                            depth += 1
                        elif ch == "}":
                            depth -= 1
                            if depth == 0:
                                candidate = text[start:i + 1]
                                try:
                                    return _json.loads(candidate)
                                except (_json.JSONDecodeError, ValueError):
                                    break
                    start = text.find("{", start + 1)
                return None

            data = _first_json_object(reflection)
            if isinstance(data, dict):
                if data.get("save_memory"):
                    content_to_save = data.get("content", "").strip()
                    task_reject_regex = re.compile(r'^(?:user\s+wants\s+to|user\s+asked\s+to|organize|create|implement|build|fix|add)\b', re.IGNORECASE)
                    if (
                        content_to_save
                        and not task_reject_regex.search(content_to_save)
                        and not _is_useless_memory(content_to_save)
                        and _is_durable_project_fact(content_to_save)
                    ):
                        self.memory_manager.add(
                            content=content_to_save,
                            importance=float(data.get("importance", 0.8)),
                            tags=data.get("tags", ["architectural", "fact"]),
                            level=2
                        )
                        ASCIIColors.success(f"[{self.name}] 💾 Consolidated high-density memory: {content_to_save[:50]}...")
                        cb = getattr(self, '_active_streaming_callback', None)
                        if cb:
                            try:
                                cb(
                                    f"💾 **Memory Consolidated**: {content_to_save}",
                                    MSG_TYPE.MSG_TYPE_INFO,
                                    {
                                        "type": "memory_consolidated",
                                        "content": content_to_save,
                                        "tags": data.get("tags", ["architectural", "fact"]),
                                        "importance": float(data.get("importance", 0.8))
                                    }
                                )
                            except Exception:
                                pass

        except Exception as e:
            ASCIIColors.warning(f"[{self.name}] Memory consolidation failed: {e}")

    def _personalized_greeting(self) -> str:
        """Short greeting personalized with the user's name when USER memory has it.

        The greeting branches below never call the LLM (fast path), so the name
        must come from the USER memory area directly — otherwise the agent
        replies "Hello! How can I help…" and looks amnesic even though the name
        is memorized.
        """
        default = "Hello! How can I help you with your project today?"
        tm = getattr(self, '_tiered_memory', None)
        if tm is None:
            return default
        name: Optional[str] = None
        try:
            from lollms_client.lollms_tiered_memory import SCOPE_GLOBAL
            for rec in tm.list_scope(SCOPE_GLOBAL) or []:
                content = str(rec.get('content') or rec.get('summary') or '')
                tags = str(rec.get('tags') or '').lower()
                m = re.search(r"the\s+user'?s?\s+name\s+is\s+([A-Za-z][A-Za-z'\-]{1,40})",
                              content, re.IGNORECASE)
                if m:
                    name = m.group(1).strip(" .,!?")
                    if name:
                        name = name[0].upper() + name[1:]
                        break
        except Exception:
            name = None
        if name:
            return f"Hello {name}! How can I help you with your project today?"
        return default

    def _project_episodic_consolidation(self, user_prompt: str, ai_response: str) -> None:
        """Extract project-durable facts from the turn and persist to `.lollms_code/`.

        Reuses the existing LLM-driven classification (same exclusions as
        `_autonomous_memory_consolidation`) but routes the accepted facts to the
        workspace-scoped `ProjectMemory` so they survive process restarts and
        are retrievable from other sessions of the same project.
        """
        pm = getattr(self, '_project_memory', None)
        tm = getattr(self, '_tiered_memory', None)
        # A tiered memory façade (USER/PERSONALITY/PROJECT) can work without a
        # project store — never bail out just because `_project_memory` is absent.
        if tm is None and (pm is None or not getattr(pm, 'is_ready', False)):
            return
        if not self.lollms_client:
            return

        try:
            clean_user = str(user_prompt or "").strip()
            clean_ai = re.sub(r'<[^>]+>', '', str(ai_response or "")).strip()
            if len(clean_user) < 3 or len(clean_ai) < 10:
                return

            from lollms_client.lollms_tiered_memory import (
                SCOPE_GLOBAL, SCOPE_PERSONALITY, SCOPE_PROJECT,
            )

            # ── DETERMINISTIC USER FACTS ("my name is Saif", "I prefer …") ──
            # The LLM classifier is unreliable for short self-declarations, so
            # capture them by rule and route them to the USER area (SCOPE_GLOBAL).
            rule_facts = _extract_explicit_user_facts(clean_user)
            rule_saved: List[str] = []
            if rule_facts:
                for rf in rule_facts:
                    if tm is not None:
                        ok = tm.remember(rf, scope=SCOPE_GLOBAL, tags=["#user_name", "#identity"], importance=0.95, pump=True)
                    else:
                        ok = None
                    if ok is not None or tm is None:
                        rule_saved.append(rf)
                        ASCIIColors.success(f"[{self.name}] 📌 {SCOPE_GLOBAL} memory saved: {rf[:80]}")
                if rule_saved:
                    joined = "\n".join(f"• {SCOPE_GLOBAL}: {f}" for f in rule_saved)
                    cb = getattr(self, '_active_streaming_callback', None)
                    if cb:
                        try:
                            cb(
                                f"Memory updated ({len(rule_saved)}):\n{joined}",
                                MSG_TYPE.MSG_TYPE_INFO,
                                {"type": "project_memory_updated", "facts": list(rule_saved), "tags": ["#user_name"]},
                            )
                        except Exception:
                            pass
                    if len(clean_ai) < 10:
                        return

            classification_prompt = (
                "Analyze this interaction. Extract durable facts worth remembering in a future "
                "session (NOT a to-do, NOT an ephemeral request).\n"
                "There are THREE SEPARATE memory areas. EVERY fact goes to EXACTLY ONE area — "
                "NEVER mingle them, NEVER copy a fact into two areas:\n"
                "  • 'user'        = USER MEMORY (global, cross-project): who the HUMAN is — "
                "name, identity, language, preferences, working style, tooling habits.\n"
                "  • 'personality' = PERSONALITY MEMORY: lessons/experience of the ASSISTANT persona "
                "(strategy that worked, behaviour rule to keep). NOT user identity, NOT project facts.\n"
                "  • 'project'     = PROJECT MEMORY: durable facts about THIS project — conventions, "
                "build/test commands, structure, decisions, constraints. NOT the user's identity.\n"
                "Examples:\n"
                "- 'The user's name is Amine.' -> user\n"
                "- 'The user prefers terse answers.' -> user\n"
                "- 'Always verify edits with pytest before claiming done.' -> personality\n"
                "- 'The build system is `make`, not ninja.' -> project\n"
                "- 'Tests live in `test/`, run via `pytest -q`.' -> project\n"
                "Examples of BAD (reject):\n"
                "- 'User asked to add feature X' (ephemeral task)\n"
                "- 'User wants to fix bug Y' (ephemeral task)\n"
                "- Greetings, progress updates, thanks.\n"
                "- Anything the assistant says about ITSELF or about its own capabilities — "
                "e.g. 'I am an autonomous agent', 'I can write code and run tools', "
                "'I am an AI assistant named ...'. The assistant's self-description is NOT a "
                "memory fact; reject it even if the user asked 'what can you do?' / 'who are you?'.\n\n"
                f"User: \"{clean_user}\"\n"
                f"AI: \"{clean_ai}\"\n\n"
                "Output EXACTLY a JSON object:\n"
                "{\"save\": true, \"facts\": [{\"text\": \"fact\", \"scope\": \"user|personality|project\"}],"
                " \"importance\": 0.0-1.0, \"tags\": [\"...\"]}\n"
                "or {\"save\": false} if nothing is durable.\n\n"
                "JSON:"
            )
            raw = self.lollms_client.generate_text(
                prompt=classification_prompt,
                temperature=0.1,
                n_predict=384,
                think=True,
            )
            if not isinstance(raw, str):
                return

            # Extract first balanced JSON object (same robustness as the
            # session-level consolidation: models love to append a second
            # example object or extra prose that would break greedy regex).
            start = raw.find("{")
            parsed = None
            while start != -1 and parsed is None:
                depth = 0
                in_str = False
                esc = False
                for i in range(start, len(raw)):
                    ch = raw[i]
                    if in_str:
                        if esc:
                            esc = False
                        elif ch == "\\":
                            esc = True
                        elif ch == '"':
                            in_str = False
                        continue
                    if ch == '"':
                        in_str = True
                    elif ch == "{":
                        depth += 1
                    elif ch == "}":
                        depth -= 1
                        if depth == 0:
                            try:
                                parsed = json.loads(raw[start:i + 1])
                            except Exception:
                                parsed = None
                            break
                start = raw.find("{", start + 1) if start + 1 < len(raw) else -1

            if not isinstance(parsed, dict) or not parsed.get("save"):
                return

            raw_facts = parsed.get("facts") or []
            if not raw_facts:
                return

            importance = float(parsed.get("importance", 0.75) or 0.75)
            tags = [str(t) for t in (parsed.get("tags") or []) if str(t).strip()]

            task_reject = re.compile(
                r'^(?:user\s+(?:wants|asked|needs|requested)\s+to|organize|create|implement|'
                r'build|fix|add|refactor|delete|remove)\b',
                re.IGNORECASE,
            )

            from lollms_client.lollms_tiered_memory import (
                SCOPE_GLOBAL, SCOPE_PERSONALITY, SCOPE_PROJECT,
            )
            scope_map = {
                "user": SCOPE_GLOBAL, "global": SCOPE_GLOBAL,
                "personality": SCOPE_PERSONALITY,
                "project": SCOPE_PROJECT,
            }

            # Normalise the two accepted fact shapes: a plain string (legacy →
            # project) or {"text", "scope"} (new, scope-routed).
            facts: List[tuple] = []
            for item in raw_facts:
                if isinstance(item, dict):
                    text = str(item.get("text", "")).strip()
                    scope = str(item.get("scope", "project")).strip().lower()
                else:
                    text = str(item).strip()
                    scope = "project"
                if text:
                    facts.append((text, scope_map.get(scope, SCOPE_PROJECT)))
            if not facts:
                return

            tm = getattr(self, "_tiered_memory", None)
            saved: List[str] = []
            _rule_norm = {f.strip().lower() for f in rule_facts} if 'rule_facts' in locals() else set()
            for fact, scope in facts:
                if task_reject.search(fact):
                    continue
                if not _is_durable_project_fact(fact):
                    continue
                if fact.strip().lower() in _rule_norm:
                    continue
                if tm is not None:
                    if tm.remember(fact, scope=scope, tags=tags, importance=importance) is None:
                        continue
                elif scope == SCOPE_PROJECT:
                    # Legacy fallback without a tiered memory façade.
                    if pm.remember(fact, tags=tags, importance=importance, level=2) is None:
                        continue
                saved.append(f"{scope}: {fact}")
                ASCIIColors.success(
                    f"[{self.name}] 📌 {scope} memory saved: {fact[:80]}"
                )

            if saved:
                # One consolidated notice: the user must see *what* memory was
                # updated (and in which area).
                joined = "\n".join(f"• {f}" for f in saved)
                cb = getattr(self, '_active_streaming_callback', None)
                if cb:
                    try:
                        cb(
                            f"Memory updated ({len(saved)}):\n{joined}",
                            MSG_TYPE.MSG_TYPE_INFO,
                            {
                                "type": "project_memory_updated",
                                "facts": list(saved),
                                "tags": tags,
                            },
                        )
                    except Exception:
                        pass
        except Exception as exc:
            ASCIIColors.warning(f"[{self.name}] Episodic consolidation error: {exc}")

    def _autonomous_context_cleanup(self, user_prompt: str) -> str:
        """
        Evaluates the active [C] (Fully Loaded) artifacts against the user's prompt.
        Asks the LLM to emit <lock_file> tags for irrelevant files to free up context space
        before the main generation begins.
        """
        from lollms_client.lollms_artefact import ArtefactVisibility

        if not hasattr(self, '_artefact_manager') or not self._artefact_manager:
            return user_prompt

        all_arts = self._artefact_manager._get_all_raw()
        loaded_files = [
            a.get("physical_path") or a.get("title", "")
            for a in all_arts 
            if a.get("visibility") == ArtefactVisibility.FULL and not a.get("title", "").endswith("::images")
        ]

        if not loaded_files:
            return user_prompt

        ASCIIColors.info(f"[{self.name}] 🧹 Triggering autonomous context cleanup for {len(loaded_files)} loaded files...")

        cleanup_prompt = (
            "You are a context window manager. Your goal is to minimize context usage.\n"
            f"The user just asked: \"{user_prompt}\"\n\n"
            f"The following files are currently FULLY LOADED in your context:\n{', '.join(loaded_files)}\n\n"
            "Which of these files are COMPLETELY IRRELEVANT to the user's request?\n"
            "Output ONLY the XML tags to lock the irrelevant files. Do not output any conversational text.\n"
            "Example:\n"
            "<lock_file>irrelevant_file1.py</lock_file>\n"
            "<lock_file>irrelevant_file2.py</lock_file>\n"
        )

        try:
            # Force think=True (see _autonomous_memory_consolidation): avoids
            # the reasoning-only-under-think=False "empty final answer" 500 on
            # this auxiliary backend call.
            cleanup_response = self.lollms_client.generate_text(
                prompt=cleanup_prompt,
                temperature=0.1,
                n_predict=512,
                think=True,
            )

            if not isinstance(cleanup_response, str) or not cleanup_response.strip():
                return user_prompt

            lock_tags = re.findall(r'<lock_file>(.*?)</lock_file>', cleanup_response, re.DOTALL | re.IGNORECASE)

            if lock_tags:
                locked_count = 0
                for body in lock_tags:
                    files_to_lock = [f.strip().replace("\\", "/") for f in re.split(r'[\n,;]+', body) if f.strip()]
                    for f_name in files_to_lock:
                        result = self._execute_context_visibility("lock_file", f_name)
                        if "✅ Locking" in result:
                            locked_count += 1

                if locked_count > 0:
                    ASCIIColors.success(f"[{self.name}] 🧹 Autonomously locked {locked_count} irrelevant file(s) to free context.")
                else:
                    ASCIIColors.info(f"[{self.name}] 🧹 No files locked (either none were irrelevant or already locked).")
            else:
                ASCIIColors.info(f"[{self.name}] 🧹 LLM decided no files need to be locked.")

        except Exception as e:
            ASCIIColors.warning(f"[{self.name}] Context cleanup generation failed: {e}")

        return user_prompt

    def _count_tokens_cached(self, text: str) -> int:
        """Fast cached token counter: caches by string length and hash to eliminate redundant tokenizations."""
        if not text:
            return 0
        if not hasattr(self, "_token_cache"):
            object.__setattr__(self, "_token_cache", {})
        cache_key = f"{len(text)}:{hash(text)}"
        cached = self._token_cache.get(cache_key)
        if cached is not None:
            return cached

        if self.lollms_client and hasattr(self.lollms_client, "count_tokens"):
            count = self.lollms_client.count_tokens(text) or 0
        else:
            count = len(text) // 4
        self._token_cache[cache_key] = count
        return count

    def _calculate_context_telemetry(self, stable_prompt: str, history: List[Dict], ws_ctx: str, virtual_history: List, native_tools_schema: Optional[List[Dict[str, Any]]] = None) -> Dict[str, int]:
        """Calculates token consumption per context segment using cached token counts.

        ``native_tools_schema`` (the JSON ``tools`` array actually forwarded to the
        provider) is charged to a ``native_tools`` bucket. It lives OUTSIDE the
        prompt text, so omitting it under-reported fill and let an oversized
        prompt slip past the compaction gate (e.g. a 286k-token prompt with 57
        tools looked ~50% full against a 256k window).
        """
        telemetry = {
            "system_prompt": 0,
            "history": 0,
            "workspace_tree": 0,
            "loaded_contents": 0,
            "virtual_history": 0,
            "native_tools": 0,
            "total": 0
        }
        if not self.lollms_client:
            return telemetry

        try:
            telemetry["system_prompt"] = self._count_tokens_cached(stable_prompt)

            for msg in history:
                telemetry["history"] += self._count_tokens_cached(msg.get("content", ""))

            if native_tools_schema:
                try:
                    telemetry["native_tools"] = self._count_tokens_cached(
                        json.dumps(native_tools_schema, ensure_ascii=False)
                    )
                except Exception:
                    telemetry["native_tools"] = 0

            if ws_ctx:
                if "## Fully Loaded File Contents [C]" in ws_ctx:
                    parts = ws_ctx.split("## Fully Loaded File Contents [C]", 1)
                    if len(parts) == 2:
                        telemetry["loaded_contents"] = self._count_tokens_cached(parts[1])
                        telemetry["workspace_tree"] = self._count_tokens_cached(parts[0])
                else:
                    telemetry["workspace_tree"] = self._count_tokens_cached(ws_ctx)

            for vh in virtual_history:
                content = getattr(vh, "content", "")
                if content:
                    telemetry["virtual_history"] += self._count_tokens_cached(content)

            telemetry["total"] = sum(telemetry.values())

            max_ctx = 0
            if hasattr(self.lollms_client, 'get_ctx_size'):
                max_ctx = self.lollms_client.get_ctx_size() or 0

            if max_ctx > 0:
                threshold = int(max_ctx * 0.50)
                if telemetry["loaded_contents"] > threshold:
                    ASCIIColors.warning(f"[{self.name}] 🚨 Hard Context Budget Guard: Loaded files consume {telemetry['loaded_contents']:,} tokens (> 50% of {max_ctx:,}). Autonomously locking large non-pinned files to prevent collapse.")

                    if hasattr(self, '_artefact_manager') and self._artefact_manager:
                        from lollms_client.lollms_artefact import ArtefactVisibility
                        all_arts = self._artefact_manager._get_all_raw()

                        loaded_files = []
                        for art in all_arts:
                            if art.get("visibility") == ArtefactVisibility.FULL and not art.get("title", "").endswith("::images"):
                                try:
                                    size = art.get("size", 0)
                                    if not size:
                                        fp = self._resolved_workspace / art["title"]
                                        if fp.exists():
                                            size = fp.stat().st_size
                                    loaded_files.append({"title": art["title"], "size": size or 0})
                                except Exception:
                                    loaded_files.append({"title": art["title"], "size": 0})

                        loaded_files.sort(key=lambda x: x.get("size", 0), reverse=True)

                        if loaded_files:
                            targets_to_lock = [f["title"] for f in loaded_files[:3]]
                            if targets_to_lock:
                                self._execute_context_visibility("lock_file", "\n".join(targets_to_lock))
                                object.__setattr__(self, '_last_ws_sync_time', 0.0)
                                ws_ctx = self._build_workspace_context_block()
                                if ws_ctx:
                                    telemetry["workspace_tree"] = self.lollms_client.count_tokens(ws_ctx)
                                    if "## Fully Loaded File Contents [C]" in ws_ctx:
                                        parts = ws_ctx.split("## Fully Loaded File Contents [C]", 1)
                                        if len(parts) == 2:
                                            telemetry["loaded_contents"] = self.lollms_client.count_tokens(parts[1])
                                            telemetry["workspace_tree"] = self.lollms_client.count_tokens(parts[0])
                                    else:
                                        telemetry["loaded_contents"] = 0
                                    telemetry["total"] = sum(telemetry.values())

        except Exception:
            pass

        return telemetry

    def _apply_rolling_artifact_compaction(self, virtual_history: List, base_conversation: List[Dict[str, str]]) -> List:
        """
        Enforces the Rolling Window Compaction Protocol.
        Keeps only the last 4 consecutive artifact operations in virtual_history.
        Evicts older ones and syncs their final state into the Base Context.
        Pinned files are exempt from eviction.
        """
        if not virtual_history:
            return virtual_history

        artifact_indices = [
            i for i, vh in enumerate(virtual_history)
            if vh.sender_type == "assistant" and ("<artifact" in vh.content.lower() or "<artefact" in vh.content.lower())
        ]

        if len(artifact_indices) <= 4:
            return virtual_history

        oldest_artifact_idx = artifact_indices[0]
        next_user_idx = oldest_artifact_idx + 1
        while next_user_idx < len(virtual_history) and virtual_history[next_user_idx].sender_type != "user":
            next_user_idx += 1

        if next_user_idx < len(virtual_history):
            next_user_idx += 1

        evicted_history = virtual_history[:next_user_idx]
        surviving_history = virtual_history[next_user_idx:]

        self._sync_base_context_artifacts(base_conversation, evicted_history)

        return surviving_history

    def _compact_virtual_history(self, virtual_history: List, base_conversation: List[Dict[str, str]], streaming_callback: Optional[Callable]) -> List:
        """
        Autonomously summarizes the virtual history to free up context space.
        Pinned files are exempt from eviction.
        """
        if not virtual_history or not self.lollms_client:
            return virtual_history

        self._sync_base_context_artifacts(base_conversation, virtual_history)

        history_text = "\n\n".join([f"[{vh.sender_type}]: {vh.content}" for vh in virtual_history])

        summary_prompt = (
            "You are a context compaction engine. Summarize the following conversation history into a dense, factual summary.\n"
            "Focus on retaining: user goals, key data retrieved from tools, file names created/modified, and final conclusions.\n"
            "Discard: conversational pleasantries, intermediate reasoning steps, and verbose tool outputs.\n"
            "NOTE: The sequence of executed actions is preserved separately in the TURN CHRONICLE — do not re-list every call. Focus on findings, decisions, and current state.\n\n"
            f"=== HISTORY TO COMPACT ===\n{history_text}\n=== END HISTORY ==="
        )

        try:
            summary = self.lollms_client.generate_text(
                prompt=summary_prompt,
                temperature=0.1,
                n_predict=1024
            )
            if not isinstance(summary, str) or not summary.strip():
                return virtual_history

            compacted_history = [SimpleNamespace(
                sender_type="user",
                content=f"[SYSTEM: AUTONOMOUS CONTEXT COMPACTION]\nThe previous history has been summarized to save space. Use this summary as your working context:\n\n{summary.strip()}"
            )]

            return compacted_history

        except Exception as e:
            ASCIIColors.warning(f"[{self.name}] Context compaction failed: {e}")
            return virtual_history

    def _build_telemetry_block(self, telemetry: Dict[str, int]) -> str:
        """Formats the telemetry dictionary into a readable string for the LLM."""
        total = telemetry.get("total", 0)
        if total == 0:
            return ""

        def _fmt(val):
            return f"{val:,}"

        lines = [
            "=== CONTEXT TELEMETRY (LIVE TOKEN BUDGET) ===",
            f"- System Prompt: {_fmt(telemetry.get('system_prompt', 0))} tokens",
            f"- Conversation History: {_fmt(telemetry.get('history', 0))} tokens",
            f"- Workspace Tree: {_fmt(telemetry.get('workspace_tree', 0))} tokens",
            f"- Loaded File Contents [C]: {_fmt(telemetry.get('loaded_contents', 0))} tokens",
            f"- Virtual History (Tools/Actions this turn): {_fmt(telemetry.get('virtual_history', 0))} tokens",
            f"TOTAL CONSUMED: {_fmt(total)} tokens",
            "If 'History' or 'Virtual History' is too high, consider emitting `<refactor_history></refactor_history>` to compress it.",
            "=== END CONTEXT TELEMETRY ==="
        ]
        return "\n".join(lines)

    def _autonomous_history_refactoring(self, base_conversation: List[Dict[str, str]], streaming_callback: Optional[Callable]) -> List[Dict[str, str]]:
        """
        Autonomously summarizes the base_conversation history to free up context space.
        Replaces verbose multi-turn history with a single dense system message.
        """
        if not base_conversation or not self.lollms_client:
            return base_conversation

        history_text = "\n\n".join([f"[{msg.get('role', 'user').upper()}]: {msg.get('content', '')}" for msg in base_conversation])

        summary_prompt = (
            "You are a history refactoring engine. Summarize the following conversation history into a dense, factual summary.\n"
            "Focus on retaining: user goals, key decisions, file names created/modified, and final conclusions.\n"
            "Discard: conversational pleasantries, intermediate reasoning steps, and verbose tool outputs.\n"
            "Output ONLY the summary paragraph, no conversational filler.\n\n"
            f"=== HISTORY TO COMPACT ===\n{history_text}\n=== END HISTORY ==="
        )

        try:
            summary = self.lollms_client.generate_text(
                prompt=summary_prompt,
                temperature=0.1,
                n_predict=1024
            )
            if not isinstance(summary, str) or not summary.strip():
                return base_conversation

            compacted_history = [{
                "role": "system",
                "content": f"[SYSTEM: AUTONOMOUS HISTORY REFACTORING]\nThe previous conversation has been summarized to save context. Use this summary as your working history:\n\n{summary.strip()}"
            }]

            return compacted_history
        except Exception as e:
            ASCIIColors.warning(f"[{self.name}] History refactoring failed: {e}")
            return base_conversation

    def _init_artefact_system(self):
        try:
            from lollms_client.lollms_artefact import ArtefactManager, ArtefactVisibility
            import uuid as _uuid
            import sqlite3 as _sqlite3
            import hashlib as _hashlib

            ws_path = self._resolved_workspace
            if not ws_path:
                return

            # Use .lollms_code for persistent state index
            state_dir = ws_path / ".lollms/lollms_code"
            state_dir.mkdir(parents=True, exist_ok=True)
            state_db_path = state_dir / "context_state.db"

            conn = _sqlite3.connect(str(state_db_path))
            cursor = conn.cursor()
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS file_states (
                    title TEXT PRIMARY KEY,
                    visibility TEXT NOT NULL,
                    hash TEXT,
                    mtime REAL,
                    size INTEGER
                )
            """)
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS collapsed_folders (
                    path TEXT PRIMARY KEY
                )
            """)
            conn.commit()
            conn.close()

            metadata_dir = state_dir / "artefacts_metadata"
            metadata_dir.mkdir(parents=True, exist_ok=True)

            proxy = SimpleNamespace(
                id=f"pers_{getattr(self, 'personality_id', 'unknown')[:8]}",
                workspace_path=str(ws_path),
                workspace_data_path=str(ws_path),
                artefacts_metadata_path=str(metadata_dir),
                lollmsClient=getattr(self, 'lollms_client', None), 
                metadata={},
                _is_db_backed=False,
                commit=lambda: None,
                disable_artefact_versioning=getattr(self, 'disable_artefact_versioning', True),
            )

            am = ArtefactManager(proxy)
            object.__setattr__(self, '_artefact_manager', am)
            object.__setattr__(self, '_artefact_proxy', proxy)
            object.__setattr__(self, '_discussion', proxy)
            object.__setattr__(self, '_state_db_path', state_db_path)
            object.__setattr__(self, '_last_ws_sync_time', 0.0)

            # Sync existing files from disk into the index
            self._sync_artefact_index_with_disk()

        except Exception as e:
            ASCIIColors.warning(f"[{self.name}] Failed to initialise artefact system: {e}")
            object.__setattr__(self, '_artefact_manager', None)
            object.__setattr__(self, '_artefact_proxy', None)
            
            
            
    def _dump_error(self, error: Exception, context_desc: str, round_count: int, extra_data: Optional[Dict[str, Any]] = None):
        """Writes a detailed error log to the debug dumps directory."""
        ws_path = getattr(self, '_resolved_workspace', None)
        if ws_path:
            debug_dir = ws_path / ".lollms/lollms_code"
            _core_dump_error(
                error=error,
                context_desc=context_desc,
                round_count=round_count,
                workspace_dir=debug_dir,
                extra_data=extra_data,
                debug_mode=getattr(self, 'debug_mode', False)
            )

    def _sanitize_history_for_context(self, text: str, round_index: int = 0, distance_from_end: int = 99) -> str:
        """
        Sanitizes assistant message content for LLM context export.
        Preserves real tags without synthetic bracketed placeholders to prevent mimicry loops.
        """
        from lollms_client.lollms_history import HistoryManager
        return HistoryManager._sanitize_for_context(text, distance_from_end)

    def _sync_base_context_artifacts(self, base_conversation: List[Dict[str, str]], virtual_history: List) -> None:
        """
        Rebuilds the Base Context (initial user message) by injecting the latest workspace tree.
        This ensures the LLM sees the full content of recently evicted artifacts.

        In SPARSE MODE this is a no-op: rewriting an already-sent message would
        invalidate the KV cache. The sparse path is append-only — it relies on
        tool results (scouting tools) and explicit context compression instead.
        """
        if getattr(self, 'sparse_workspace_context', True):
            return
        if not base_conversation:
            return

        try:
            evicted_artifact_titles = []
            if hasattr(self, '_artefact_manager') and self._artefact_manager:
                for vh in virtual_history:
                    content = getattr(vh, "content", "")
                    if getattr(vh, "sender_type", "") == "assistant":
                        matches = re.findall(r'<art(?:ifact|efact)[^>]*name=["\']([^"\']+)["\']', content, re.IGNORECASE)
                        evicted_artifact_titles.extend(matches)

                from lollms_client.lollms_artefact import ArtefactVisibility
                for title in evicted_artifact_titles:
                    try:
                        art = self._artefact_manager.get(title)
                        if art is None or art.get("visibility") != ArtefactVisibility.FULL:
                            self._execute_context_visibility("unlock_file", title)
                    except Exception:
                        pass

            ws_block = self._build_workspace_context_block()
            if not ws_block:
                return

            ws_boundary = "=== CURRENT WORKSPACE CONTEXT ==="
            end_boundary = "=== END CURRENT WORKSPACE CONTEXT ==="

            for i, msg in enumerate(base_conversation):
                if msg.get("role") == "user" and ws_boundary in msg.get("content", ""):
                    start_idx = msg["content"].find(ws_boundary)
                    end_idx = msg["content"].find(end_boundary) + len(end_boundary)
                    prefix = msg["content"][:start_idx].strip()
                    suffix = msg["content"][end_idx:].strip()
                    msg["content"] = f"{prefix}\n\n{ws_boundary}\n{ws_block.strip()}\n{end_boundary}\n\n{suffix}".strip()
                    break
        except Exception as e:
            ASCIIColors.warning(f"[{self.name}] Failed to sync base context artifacts: {e}")

    def _apply_rolling_artifact_compaction(self, virtual_history: List, base_conversation: List[Dict[str, str]]) -> List:
        """
        Enforces the Rolling Window Compaction Protocol.
        Keeps only the last 4 consecutive artifact operations in virtual_history.
        Evicts older ones and syncs their final state into the Base Context.
        """
        if not virtual_history:
            return virtual_history

        artifact_indices = [
            i for i, vh in enumerate(virtual_history)
            if vh.sender_type == "assistant" and ("<artifact" in vh.content.lower() or "<artefact" in vh.content.lower())
        ]

        if len(artifact_indices) <= 4:
            return virtual_history

        oldest_artifact_idx = artifact_indices[0]
        next_user_idx = oldest_artifact_idx + 1
        while next_user_idx < len(virtual_history) and virtual_history[next_user_idx].sender_type != "user":
            next_user_idx += 1

        if next_user_idx < len(virtual_history):
            next_user_idx += 1

        evicted_history = virtual_history[:next_user_idx]
        surviving_history = virtual_history[next_user_idx:]

        self._sync_base_context_artifacts(base_conversation, evicted_history)

        return surviving_history

    @property
    def builtin_skills(self) -> Dict[str, str]:
        """
        Returns a ``{skill_title: skill_file_path}`` map for every skill that is
        shipped natively with this personality's handbag.

        A skill is "builtin" when its ``SKILL.md`` resides under a handbag-native
        skills directory (``<handbag>/skills`` or any dir registered via
        ``Handbag.register_skills_dir``).

        A skill with no physical backing file (e.g. an in-memory skill created
        without a handbag) is stored with the sentinel string ``"internal"``.

        Returns ``{}`` when the personality has no handbag bound.
        """
        if not self.skills_manager:
            return {}
        handbag_roots: List[Path] = []
        if self.handbag_path:
            try:
                hb = Handbag(self.handbag_path)
                handbag_roots = list(hb.skills_dirs)
            except Exception:
                handbag_roots = []
        if not handbag_roots:
            return {}
        classified = self.skills_manager.get_skills_by_source(
            builtin_dirs=handbag_roots,
            extra_dirs=None,
        )
        return classified.get("builtin", {})

    @property
    def extra_skills(self) -> Dict[str, str]:
        """
        Returns a ``{skill_title: skill_file_path}`` map for every skill that was
        **not** shipped natively with the handbag — i.e. skills supplied through
        the caller-provided ``skills_dir`` / ``extra_skills_dirs`` arguments to
        ``from_handbag``, or any custom/global skills.

        A skill with no physical backing file is stored with the sentinel string
        ``"internal"``.

        Returns ``{}`` when there are no skills at all.
        """
        if not self.skills_manager:
            return {}
        handbag_roots: List[Path] = []
        if self.handbag_path:
            try:
                hb = Handbag(self.handbag_path)
                handbag_roots = list(hb.skills_dirs)
            except Exception:
                handbag_roots = []
        extra_roots: List[Path] = list(getattr(self, '_extra_skills_dirs', []) or [])
        classified = self.skills_manager.get_skills_by_source(
            builtin_dirs=handbag_roots,
            extra_dirs=extra_roots,
        )
        return classified.get("extra", {})

    def get_skills_by_source(self) -> Dict[str, Dict[str, str]]:
        """
        Returns the personality's full skill inventory partitioned by provenance.

        The returned dict ALWAYS has exactly two keys:

            {
                "builtin": {title: "/abs/path/to/SKILL.md" | "internal"},
                "extra":   {title: "/abs/path/to/SKILL.md" | "internal"},
            }

        Classification
        --------------
        * ``"builtin"`` — skill file lives under a handbag-native skills directory
          (``<handbag>/skills`` or a dir registered via
          ``Handbag.register_skills_dir``).
        * ``"extra"`` — skill file lives anywhere else (app-supplied
          ``skills_dir=`` / ``extra_skills_dirs=`` or custom/global).
        * ``"internal"`` — the skill has **no physical backing file** (e.g. built
          purely in memory without a handbag). The string ``"internal"`` is used
          as the value in place of a file path.

        Example
        -------
            >>> inventory = personality.get_skills_by_source()
            >>> for title, path in inventory["builtin"].items():
            ...     print(f"[handbag]  {title:32s} -> {path}")
            >>> for title, path in inventory["extra"].items():
            ...     print(f"[app-extra] {title:32s} -> {path}")

        Returns empty sub-dicts (not ``None``) when no skills are registered.
        """
        if not self.skills_manager:
            return {"builtin": {}, "extra": {}}

        handbag_roots: List[Path] = []
        if self.handbag_path:
            try:
                hb = Handbag(self.handbag_path)
                handbag_roots = list(hb.skills_dirs)
            except Exception:
                handbag_roots = []

        extra_roots: List[Path] = list(getattr(self, '_extra_skills_dirs', []) or [])

        return self.skills_manager.get_skills_by_source(
            builtin_dirs=handbag_roots,
            extra_dirs=extra_roots,
        )

    def list_skills_structured(self, include_content: bool = False) -> List[Dict[str, Any]]:
        """
        Returns a structured list of all skills registered with this personality,
        annotating each skill with its source provenance (handbag, workspace, global, bundled)
        and indicating whether it originated from the active handbag.
        """
        if not self.skills_manager:
            return []

        handbag_dir = Path(self.handbag_path).resolve() if self.handbag_path else None
        ws_dir = Path(self.workspace_path).resolve() if self.workspace_path else None

        skills_list = []
        seen_keys = set()
        unique_skills = self.skills_manager.get_unique_skills() if hasattr(self.skills_manager, "get_unique_skills") else self.skills_manager.skills.values()
        for s in unique_skills:
            canonical_key = str(s.file_path.resolve()) if s.file_path else s.title.lower().strip()
            if canonical_key in seen_keys:
                continue
            seen_keys.add(canonical_key)

            fp = s.file_path.resolve() if s.file_path else None
            source = "custom"
            is_handbag = False

            if fp and handbag_dir:
                try:
                    fp.relative_to(handbag_dir)
                    source = "handbag"
                    is_handbag = True
                except ValueError:
                    pass

            if not is_handbag and fp and ws_dir:
                try:
                    fp.relative_to(ws_dir)
                    source = "workspace"
                except ValueError:
                    pass

            if not is_handbag and source == "custom" and fp:
                fp_str = str(fp).lower()
                if ".lollms_client" in fp_str or ".lollms_hub" in fp_str or ".lollms/lollms_code" in fp_str:
                    source = "global"
                elif "skills" in fp_str:
                    source = "bundled"

            entry = {
                "title": s.title,
                "description": s.description,
                "category": s.category,
                "tags": s.tags,
                "visibility": s.visibility,
                "modifiable": s.modifiable,
                "source": source,
                "is_handbag": is_handbag,
                "handbag_name": handbag_dir.name if is_handbag and handbag_dir else None,
                "file_path": str(s.file_path) if s.file_path else None,
                "content_preview": (s.content[:200] + "...") if len(s.content) > 200 else s.content,
            }
            if include_content:
                entry["content"] = s.content
            skills_list.append(entry)

        skills_list.sort(key=lambda s: (not s["is_handbag"], s["source"], s["title"].lower()))
        return skills_list

    def list_skills(self, include_content: bool = False) -> List[Dict[str, Any]]:
        """Alias for list_skills_structured()."""
        return self.list_skills_structured(include_content=include_content)

    def get_skills_structured(self, include_content: bool = False) -> List[Dict[str, Any]]:
        """Alias for list_skills_structured()."""
        return self.list_skills_structured(include_content=include_content)

    # ── mid-turn user steering ────────────────────────────────────────────

    def inject_user_message(self, text: str) -> None:
        """Queue a user message to be delivered on the next round of `chat()`.

        Safe to call from another thread while a turn is running (e.g. a REPL
        reader thread). The message is drained at the start of the next round
        and appended to the virtual history as an ordinary user turn, so the
        model sees it immediately without aborting the current turn.
        """
        if not isinstance(text, str):
            text = str(text)
        cleaned = text.strip()
        if not cleaned:
            return
        lock = getattr(self, "_user_injection_lock", None)
        queue = getattr(self, "_user_injection_queue", None)
        if lock is None or queue is None:  # pragma: no cover - pre-init guard
            self._user_injection_lock = threading.Lock()
            self._user_injection_queue = []
            lock, queue = self._user_injection_lock, self._user_injection_queue
        with lock:
            queue.append(cleaned)

    def _drain_pending_user_injections(self) -> List[str]:
        """Return and clear any queued user messages (thread-safe)."""
        lock = getattr(self, "_user_injection_lock", None)
        queue = getattr(self, "_user_injection_queue", None)
        if lock is None or queue is None:
            return []
        with lock:
            if not queue:
                return []
            pending = list(queue)
            queue.clear()
            return pending

    def _runtime_discovery_flags(self) -> Dict[str, Any]:
        """Resolve the EXACT discovery flags ``chat()`` would use by default.

        Introspection must mirror what the LLM actually receives. Previously
        ``list_tools_structured()`` hardcoded every flag to ``True`` (including
        ``enable_computer_use=True``), so it reported tools — most visibly the
        ``tool_computer_*`` desktop-automation set — that ``chat()`` never
        exposes because the default ``CapabilityFlags`` gate them off. Host
        apps and users were then shown a tool catalogue the model could not
        call.

        The resolved flags are derived from ``self.capabilities`` exactly as
        ``chat()`` derives them. ``enable_data_tools`` and
        ``auto_load_document_editor`` stay ``True`` because those are also
        chat()'s defaults (they are gated on file presence, not on a flag).
        """
        caps = getattr(self, "capabilities", None)

        def _cap(flag: str, default: bool) -> bool:
            if caps is None:
                return default
            return bool(getattr(caps, flag, default))

        code_execution = _cap("enable_code_execution", False)
        computer_use = _cap("allow_computer_use", False) or _cap(
            "enable_computer_use", False
        )
        workspace_enabled = (
            _cap("enable_workspace_tools", True) and self._resolved_workspace is not None
        )

        return {
            "enable_data_tools": True,
            "enable_workspace_tools": workspace_enabled,
            "enable_shell": code_execution,
            "enable_python_exec": code_execution,
            "enable_web_tools": _cap("enable_networking", False),
            "auto_load_document_editor": True,
            "enable_computer_use": computer_use,
            "allow_computer_use": computer_use,
        }

    def list_tools_structured(self, **discover_overrides: Any) -> List[Dict[str, Any]]:
        """
        Returns a structured, categorized list of the tools this personality
        would ACTUALLY expose to the LLM under its current capability
        configuration (what ``chat()`` mounts by default).

        This is a faithful mirror of the live tool registry: it uses
        :meth:`_runtime_discovery_flags`, which resolves every discovery flag
        from ``self.capabilities`` exactly as ``chat()`` does. Tools that are
        capability-gated off — e.g. ``tool_computer_*`` when
        ``allow_computer_use`` is disabled, or shell/python tools when
        ``enable_code_execution`` is disabled — will NOT appear, because the
        model cannot call them either.

        Callers that want to PREVIEW what a differently-configured ``chat()``
        call would expose can pass explicit discovery overrides, e.g.
        ``list_tools_structured(enable_computer_use=True,
        allow_computer_use=True)``.

        Args:
            **discover_overrides: Optional per-call overrides forwarded to
                :meth:`_discover_tools` (e.g. ``enable_computer_use=True``).
                Unspecified flags fall back to the runtime-resolved defaults.
        """
        discovery_flags = self._runtime_discovery_flags()
        discovery_flags.update(discover_overrides)
        active_tools = self._discover_tools(**discovery_flags)

        handbag_tool_names = set()
        if self._tool_binding and hasattr(self._tool_binding, "discovered_tools"):
            for t in self._tool_binding.discovered_tools:
                handbag_tool_names.add(t.get("name"))

        structured_tools = []
        for name, spec in active_tools.items():
            desc = spec.get("description", "")
            params = spec.get("parameters", [])
            source_file = spec.get("_source_file") or spec.get("_python_file_path")

            if not source_file and "callable" in spec and callable(spec["callable"]):
                try:
                    import inspect
                    source_file = inspect.getfile(spec["callable"])
                except Exception:
                    pass

            if name in handbag_tool_names or (self.handbag_path and source_file and str(self.handbag_path) in str(source_file)):
                source = "handbag"
                category = "handbag_tools"
                is_handbag = True
            elif name.startswith("tool_computer_"):
                source = "computer_use"
                category = "desktop_automation"
                is_handbag = False
            elif name in ("tool_execute_python_code", "tool_execute_python_file"):
                source = "execute_python"
                category = "execution"
                is_handbag = False
            elif name == "tool_execute_shell_command":
                source = "system_shell"
                category = "system"
                is_handbag = False
            elif name in ("tool_generate_image", "tool_edit_image", "tool_text_to_speech", "tool_speech_to_text", "tool_generate_music", "tool_generate_video", "tool_send_connection"):
                source = "multimodal_binding"
                category = "multimodal"
                is_handbag = False
            elif name.startswith("tool_git_"):
                source = "git_manager"
                category = "version_control"
                is_handbag = False
            elif name in ("tool_write_file", "tool_read_file", "tool_list_files", "tool_find_files", "tool_grep_files"):
                source = "workspace_tools"
                category = "workspace"
                is_handbag = False
            elif name in ("tool_load_skill", "tool_search_skills", "tool_list_skills", "tool_create_skill", "tool_update_skill", "tool_append_to_skill", "tool_remove_skill"):
                source = "skills_manager"
                category = "skills"
                is_handbag = False
            elif name in ("tool_spawn_sub_agent", "tool_spinoff_code_specialist", "tool_spinoff_presentation_designer"):
                source = "sub_agent"
                category = "delegation"
                is_handbag = False
            elif name in ("tool_switch_model", "tool_list_models"):
                source = "model_switcher"
                category = "model_management"
                is_handbag = False
            elif name.startswith("tool_doc_"):
                source = "handbag_docs"
                category = "knowledge_retrieval"
                is_handbag = True
            elif name == "tool_query_rag":
                source = "rag"
                category = "knowledge_retrieval"
                is_handbag = False
            elif name.startswith(("tool_inspect_document", "tool_read_document_content", "tool_grep_document", "tool_modify_docx", "tool_modify_excel", "tool_edit_document_text", "tool_annotate_document")):
                source = "document_editor"
                category = "documents"
                is_handbag = False
            elif name == "tool_execute_python_data_query":
                source = "semantic_data_engineer"
                category = "data_engineering"
                is_handbag = False
            else:
                source = "custom"
                category = "custom_tools"
                is_handbag = False

            structured_tools.append({
                "name": name,
                "description": desc,
                "parameters": params,
                "source": source,
                "category": category,
                "is_handbag": is_handbag,
                "source_file": str(source_file) if source_file else None,
            })

        structured_tools.sort(key=lambda t: (not t["is_handbag"], t["category"], t["name"]))
        return structured_tools

    def list_tools(self) -> List[Dict[str, Any]]:
        """Alias for list_tools_structured()."""
        return self.list_tools_structured()

    def get_tools_structured(self) -> List[Dict[str, Any]]:
        """Alias for list_tools_structured()."""
        return self.list_tools_structured()

    def refresh_tools_and_skills(self) -> None:
        """
        Re-scans the handbag's tools and skills directories, as well as any registered
        extra tools/skills, and updates the active tool binding and skills manager.
        This allows hot-swapping or adding new tools/skills without restarting the agent.
        """
        if not self.handbag_path or not self.handbag_path.exists():
            ASCIIColors.warning(f"[{self.name}] Cannot refresh tools/skills: handbag path not found.")
            return

        # 1. Refresh Tools
        hb = Handbag(self.handbag_path)
        native_tool_files = hb.tool_files

        # Filter existing extra tool entries (in case some were deleted).
        # ``_extra_tool_files`` may contain FOLDERS (preferred) or single-file
        # tools; the resolver handles both shapes at load time.
        extra_tool_files = []
        for f in getattr(self, '_extra_tool_files', []):
            if f.exists():
                extra_tool_files.append(f)

        # Editing surfaces are tracked on their own list but MUST be re-mounted
        # on refresh — otherwise a post-edit reload (which rebuilds the binding
        # here) would silently drop the staging toolset from the registry.
        staging_tool_files = []
        for f in getattr(self, '_extra_staging_files', []):
            if f.exists() and f not in extra_tool_files:
                staging_tool_files.append(f)

        all_tool_files = native_tool_files + extra_tool_files + staging_tool_files

        if all_tool_files:
            try:
                from lollms_client.tools_bindings.lcp import LCPBinding
                new_binding = LCPBinding(tool_files=[str(f) for f in all_tool_files])
                self._tool_binding = new_binding
                discovered_count = len(new_binding.discovered_tools)
                ASCIIColors.success(f"[{self.name}] 🔧 Refreshed tools: {discovered_count} tool(s) active.")
            except Exception as e:
                ASCIIColors.error(f"[{self.name}] Failed to refresh tool binding: {e}")
        else:
            self._tool_binding = _NULL_TOOL_BINDING
            ASCIIColors.info(f"[{self.name}] 🔧 No handbag or extra tools found. Reset to null binding.")

        # 2. Refresh Skills
        native_skills_dirs = hb.skills_dirs
        # Filter existing extra skills dirs
        extra_skills_dirs = []
        for d in getattr(self, '_extra_skills_dirs', []):
            if d.exists():
                extra_skills_dirs.append(d)

        all_skills_dirs = native_skills_dirs + extra_skills_dirs

        if all_skills_dirs:
            if self.skills_manager:
                # Update the internal list of directories in the existing manager
                self.skills_manager._skills_dirs = all_skills_dirs
                self.skills_manager.reload()
                ASCIIColors.success(f"[{self.name}] 📚 Refreshed skills from: {', '.join(str(d) for d in all_skills_dirs)}")
            else:
                mode = "loadable"
                if hasattr(self, 'capabilities') and self.capabilities:
                    mode = getattr(self.capabilities, 'skills_mode', "loadable")
                self.skills_manager = SkillsManager(skills_dirs=all_skills_dirs, mode=mode)
                ASCIIColors.success(f"[{self.name}] 📚 Initialized skills manager from: {', '.join(str(d) for d in all_skills_dirs)}")
        else:
            # No skills anywhere
            if self.skills_manager:
                self.skills_manager._skills_dirs = []
                self.skills_manager.reload()
            ASCIIColors.info(f"[{self.name}] 📚 No handbag or extra skills found.")

        # Re-register declared staging folders so they remain valid edit targets
        # after a refresh. Best-effort / no-op when nothing was declared.
        try:
            _notify_staging_paths(self)
        except Exception:
            pass

    def _get_doc_navigator(self) -> Optional[DocNavigator]:
        """Returns a DocNavigator over the handbag's docs/ library, or None when absent/empty."""
        if not self.handbag_path:
            return None
        try:
            navigator = DocNavigator(Path(self.handbag_path) / "docs")
        except Exception:
            return None
        return navigator if navigator.has_documents() else None

    def add_document(
        self,
        file_path: Union[str, Path],
        use_llm: bool = False,
    ) -> Optional[Path]:
        """
        Ingests a document (txt/md/pdf/docx/pptx) into the handbag's docs/ library.
        Requires a handbag-backed personality; returns the created document directory
        or None when no handbag is bound.
        """
        if not self.handbag_path or not Path(self.handbag_path).exists():
            ASCIIColors.warning(f"[{self.name}] add_document requires a handbag-backed personality.")
            return None
        hb = Handbag(self.handbag_path)
        return hb.add_document(file_path, use_llm=use_llm, lollms_client=self.lollms_client)

    def list_builtin_tools(self, category: Optional[str] = None) -> List[Dict[str, Any]]:
        """
        Enumerates all built-in (LCP native) tools WITHOUT mutating the client or
        personality state. Discovery-only: tools are NOT mounted, attached, or
        persisted onto self.lollms_client.tools.

        Lazily constructs a throwaway LCPBinding (its constructor defaults
        tools_folder_path to the packaged default_tools folder — no path
        arithmetic needed) so callers can inventory native tools even when the
        client has no tools binding configured. Office session flags are
        pre-enabled on the throwaway binding so the catalogue is complete
        (the office gate is fail-closed by default).

        Args:
            category: Optional case-insensitive substring filter matched against
                each tool's library stem or tool name.

        Returns:
            List of dicts: {"name", "description", "schema", "parameters",
            "library", "requires_lcp" (always False), "callable"}.
            Soft-fails to [] on any import or discovery exception.
        """
        try:
            from lollms_client.tools_bindings.lcp import LCPBinding
        except Exception as ex:
            ASCIIColors.warning(f"[{self.name}] list_builtin_tools: LCPBinding unavailable: {ex}")
            return []

        try:
            _probe = LCPBinding()
            if hasattr(_probe, "set_session_flags"):
                _probe.set_session_flags({
                    "enable_powerpoint": True,
                    "enable_word": True,
                    "enable_excel": True,
                    "enable_office_files": True,
                })
            discovered = _probe.discover_tools()
        except Exception as ex:
            ASCIIColors.warning(f"[{self.name}] list_builtin_tools: discovery failed: {ex}")
            return []

        cat_filter = (category or "").strip().lower()
        inventory: List[Dict[str, Any]] = []
        for entry in discovered or []:
            t_name = entry.get("name")
            if not t_name:
                continue
            library = entry.get("library") or getattr(entry.get("call"), "__module__", "") or ""
            if cat_filter and cat_filter not in str(library).lower() and cat_filter not in t_name.lower():
                continue
            input_schema = entry.get("input_schema") or {}
            params_list = []
            for prop_name, prop_info in (input_schema.get("properties") or {}).items():
                params_list.append({
                    "name": prop_name,
                    "type": prop_info.get("type", "string"),
                    "description": prop_info.get("description", ""),
                })
            inventory.append({
                "name": t_name,
                "description": entry.get("description", ""),
                "schema": input_schema,
                "parameters": params_list,
                "library": library,
                "requires_lcp": False,
                "callable": entry.get("call") or entry.get("callable"),
            })
        return inventory

    def _discover_tools(
        self,
        explicit_tools: Optional[Dict] = None,
        tool_files: Optional[List] = None,
        enable_data_tools: bool = False,
        enable_workspace_tools: Optional[bool] = None,
        enable_shell: Optional[bool] = None,
        enable_python_exec: Optional[bool] = None,
        enable_web_tools: Optional[bool] = None,
        auto_load_document_editor: bool = True,
        enable_computer_use: Optional[bool] = None,
        allow_computer_use: Optional[bool] = None,
        shell_autonomy_level: Optional[str] = "safe",
        python_autonomy_level: Optional[str] = "safe",
        python_family_permissions: Optional[Dict[str, bool]] = None,
        python_authorized_folders: Optional[List] = None,
        shell_authorized_folders: Optional[List] = None,
        confirm_handler: Optional[Callable] = None,
        *args, **kwargs
    ) -> Dict[str, Dict[str, Any]]:
        if confirm_handler is None and "confirm_handler" in kwargs:
            confirm_handler = kwargs.get("confirm_handler")
        active_tools = {}

        try:
            import getpass
            current_user_name = getpass.getuser()
        except Exception:
            current_user_name = "Unknown User"

        lcp_binding = getattr(self.lollms_client, 'tools', None)
        if not _is_tool_binding(lcp_binding) or hasattr(lcp_binding, "_mock_return_value"):
            lcp_binding = None

        if lcp_binding is None:
            try:
                from lollms_client.tools_bindings.lcp import LCPBinding
                default_tools_dir = Path(__file__).resolve().parent.parent / "tools_bindings" / "lcp" / "default_tools"
                lcp_binding = LCPBinding(tools_folders=[default_tools_dir] if default_tools_dir.exists() else [])
                if hasattr(self.lollms_client, 'tools') and not hasattr(self.lollms_client.tools, "_mock_return_value"):
                    self.lollms_client.tools = lcp_binding
            except Exception as e:
                ASCIIColors.warning(f"[{self.name}] Failed to initialize LCPBinding: {e}")
                lcp_binding = None

        if lcp_binding is None:
            ASCIIColors.info(
                f"[{self.name}] No tools binding available — skipping LCP toolset mounting "
                "(workspace/shell/python/git/computer-use libraries will not be mounted). "
                "To enable, configure a tools binding (e.g. 'lcp') on the client."
            )

        # ── BUILTIN TOOLS FALLBACK (MUTUAL EXCLUSIVITY WITH LCP) ──
        # The caller can force-load native built-in tools by explicit name via
        # chat(builtin_tools_activation_list=[...]).
        # - LCP binding takes precedence: when a valid binding exists
        #   (pre-configured or auto-bootstrapped above), the list is ignored.
        # - When NO binding resolves, each name is looked up in the builtin
        #   inventory (list_builtin_tools) and registered directly with its
        #   callable in the canonical spec shape consumed by _execute_tool, so
        #   the existing dispatch seam executes it via the direct-callable path
        #   with standard {success, error, output, ...} normalization.
        # Per-turn only: never persists onto self.lollms_client.tools.
        _builtin_requested = list(kwargs.get("builtin_tools_activation_list") or [])
        if _builtin_requested:
            if lcp_binding is not None:
                ASCIIColors.debug(
                    f"[{self.name}] LCP binding active; builtin_tools_activation_list "
                    f"{_builtin_requested} ignored (LCP takes precedence)."
                )
            else:
                _inventory = self.list_builtin_tools()
                _inv_by_name = {t["name"]: t for t in _inventory}
                for _bt_name in _builtin_requested:
                    _bt_spec = _inv_by_name.get(_bt_name)
                    if _bt_spec is None:
                        ASCIIColors.warning(
                            f"[{self.name}] builtin_tools_activation_list entry '{_bt_name}' "
                            "not found in the builtin registry — skipped."
                        )
                        continue
                    if _bt_spec.get("callable") is None:
                        ASCIIColors.warning(
                            f"[{self.name}] Builtin tool '{_bt_name}' has no callable — skipped."
                        )
                        continue
                    active_tools[_bt_name] = {
                        "name": _bt_name,
                        "description": _bt_spec["description"],
                        "parameters": _bt_spec["parameters"],
                        "callable": _bt_spec["callable"],
                        "_source": "builtin",
                        "library": _bt_spec["library"],
                    }
                    ASCIIColors.success(f"[{self.name}] Activated builtin tool '{_bt_name}' (no LCP binding).")

        if lcp_binding and hasattr(lcp_binding, 'mount_tool_library'):
            # Update host configs dynamically
            if not hasattr(lcp_binding, "host_tool_configs") or lcp_binding.host_tool_configs is None:
                lcp_binding.host_tool_configs = {}

            if confirm_handler:
                if hasattr(lcp_binding, "set_confirm_handler"):
                    lcp_binding.set_confirm_handler(confirm_handler)
                lcp_binding.host_tool_configs.setdefault("execute_python", {})["confirm_handler"] = confirm_handler
                lcp_binding.host_tool_configs.setdefault("system_shell", {})["confirm_handler"] = confirm_handler

            if shell_autonomy_level:
                lcp_binding.host_tool_configs.setdefault("system_shell", {})["autonomy_level"] = shell_autonomy_level
            if python_autonomy_level or python_family_permissions is not None:
                py_cfg = lcp_binding.host_tool_configs.setdefault("execute_python", {})
                if python_autonomy_level:
                    py_cfg["autonomy_level"] = python_autonomy_level

                # To auto-approve every python execution family, pass
                # `python_family_permissions={network,process,filesystem,env,delete: True}`.
                # To run without the sandbox at all, pass
                # `python_autonomy_level="full_access"` (the two axes are orthogonal).
                if python_family_permissions is not None:
                    py_cfg["family_permissions"] = dict(python_family_permissions)

            if python_authorized_folders is not None:
                lcp_binding.host_tool_configs.setdefault("execute_python", {})["authorized_folders"] = list(python_authorized_folders)
            if shell_authorized_folders is not None:
                lcp_binding.host_tool_configs.setdefault("system_shell", {})["authorized_folders"] = list(shell_authorized_folders)

            _libraries_to_mount: List[str] = []

            if enable_workspace_tools and self.capabilities and self.capabilities.enable_workspace_tools and self._resolved_workspace:
                _libraries_to_mount.append("workspace_tools")
            if enable_shell:
                _libraries_to_mount.append("system_shell")
            if enable_python_exec:
                _libraries_to_mount.append("execute_python")

            if getattr(self, "enable_git_management", False):
                _libraries_to_mount.append("git_manager")

            if allow_computer_use is None:
                allow_computer_use = kwargs.get("allow_computer_use")
            if allow_computer_use is None and self.capabilities:
                allow_computer_use = getattr(self.capabilities, "allow_computer_use", False) or getattr(self.capabilities, "enable_computer_use", False)

            computer_use_requested = bool(enable_computer_use or allow_computer_use)

            _has_vision = False
            if self.lollms_client:
                if hasattr(self.lollms_client, "has_vision_capability"):
                    try:
                        _has_vision = bool(self.lollms_client.has_vision_capability())
                    except Exception:
                        _has_vision = False
                if not _has_vision:
                    active_llm = getattr(self.lollms_client, "llm", None)
                    _has_vision = bool(getattr(active_llm, "vision_enabled", False))

            if _has_vision:
                _libraries_to_mount.append("vlm_query")

            _computer_use_vision_ready = computer_use_requested and _has_vision
            if _computer_use_vision_ready:
                _libraries_to_mount.append("computer_use")
            elif computer_use_requested and not _has_vision:
                ASCIIColors.warning(
                    f"[{self.name}] allow_computer_use is True, but active model does NOT support vision. "
                    "Computer use tools cannot be loaded without vision capability."
                )

            for lib_name in _libraries_to_mount:
                try:
                    if hasattr(lcp_binding, 'mount_tool_library_if_absent'):
                        lcp_binding.mount_tool_library_if_absent(lib_name)
                    else:
                        lcp_binding.mount_tool_library(lib_name)
                except Exception as e:
                    ASCIIColors.warning(f"[{self.name}] Failed to mount LCP library '{lib_name}': {e}")

            if _libraries_to_mount:
                try:
                    all_lcp_tools = lcp_binding.to_chat_tool_specs(
                        discussion_instance=getattr(self, '_artefact_proxy', None),
                        lollms_client_instance=self.lollms_client
                    )
                    _WS_TOOL_NAMES = {
                        "tool_write_file", "tool_read_file", "tool_list_files",
                        "tool_find_files", "tool_grep_files"
                    }
                    # Shell execution PLUS the process/job tools that make
                    # background runs usable: poll a running job, read its
                    # final result, list live jobs, kill one, tidy the registry.
                    _SHELL_TOOL_NAMES = {
                        "tool_execute_shell_command",
                        "tool_poll_shell_job",
                        "tool_get_shell_job_result",
                        "tool_list_shell_jobs",
                        "tool_kill_shell_job",
                        "tool_cleanup_shell_jobs",
                        "tool_list_processes",
                        "tool_check_process",
                        "tool_wait_for_process",
                    }
                    _PY_EXEC_TOOL_NAMES = {"tool_execute_python_code", "tool_execute_python_file"}
                    _GIT_TOOL_NAMES = {
                        "tool_git_status", "tool_git_diff", "tool_git_commit",
                        "tool_git_create_branch", "tool_git_checkout", "tool_git_log",
                        "tool_git_config_get", "tool_git_config_set"
                    }
                    _COMPUTER_USE_TOOL_NAMES = {
                        "tool_computer_desktop_info", "tool_computer_screenshot",
                        "tool_computer_click", "tool_computer_move_cursor",
                        "tool_computer_mouse_down", "tool_computer_mouse_up",
                        "tool_computer_drag",
                        "tool_computer_type", "tool_computer_key", "tool_computer_scroll",
                        "tool_computer_wait", "tool_computer_cursor_position",
                        "tool_computer_cursor_screenshot"
                    }

                    allowed_tool_names = set()
                    if enable_workspace_tools and self.capabilities and self.capabilities.enable_workspace_tools and self._resolved_workspace:
                        allowed_tool_names.update(_WS_TOOL_NAMES)
                    if enable_shell:
                        allowed_tool_names.update(_SHELL_TOOL_NAMES)
                    if enable_python_exec:
                        allowed_tool_names.update(_PY_EXEC_TOOL_NAMES)

                    if getattr(self, "enable_git_management", False):
                        allowed_tool_names.update(_GIT_TOOL_NAMES)

                    if _has_vision:
                        allowed_tool_names.update({"tool_inspect_image", "tool_vlm_query"})

                    if _computer_use_vision_ready:
                        allowed_tool_names.update(_COMPUTER_USE_TOOL_NAMES)

                    for t_name, t_spec in all_lcp_tools.items():
                        if t_name in allowed_tool_names:
                            active_tools[t_name] = t_spec
                except Exception as e:
                    ASCIIColors.warning(f"[{self.name}] Failed to extract LCP tool specs: {e}")

        # ── 1. CORE MINIMUM TOOLS ONLY (File search/grep, Python, Shell) ──
        # Git, Multimodal, Computer Use, Sub-agents, and Memory tools are kept LOADABLE on demand.

        # ── 2. CONTEXTUAL DETECTION: Data vs Document files in workspace ──
        ws_path = self._resolved_workspace
        has_data_files = False
        has_document_files = False
        if ws_path and ws_path.exists():
            _DATA_EXTS = {".csv", ".tsv", ".db", ".sqlite", ".sqlite3", ".parquet"}
            _DOC_EXTS = {".pdf", ".docx", ".pptx", ".odt", ".epub", ".doc"}
            try:
                for root, dirs, files in os.walk(ws_path):
                    dirs[:] = [d for d in dirs if d not in _IGNORED_WS_DIRS and not d.startswith(".")]
                    for fname in files:
                        ext = Path(fname).suffix.lower()
                        if ext in _DATA_EXTS:
                            has_data_files = True
                        elif ext in _DOC_EXTS:
                            has_document_files = True
                        if has_data_files and has_document_files:
                            break
                    if has_data_files and has_document_files:
                        break
            except Exception:
                pass

        # ── 3. MOUNT CONTEXTUAL TOOLS ONLY WHEN MATCHING FILES EXIST ──
        if lcp_binding and hasattr(lcp_binding, 'mount_tool_library'):
            if has_data_files:
                lcp_binding.mount_tool_library_if_absent("semantic_data_engineer")
                try:
                    specs = lcp_binding.to_chat_tool_specs(
                        discussion_instance=getattr(self, '_artefact_proxy', None),
                        lollms_client_instance=self.lollms_client
                    )
                    for t_name in ("tool_execute_python_data_query", "tool_get_table_schema", "tool_query_database_sql"):
                        if t_name in specs:
                            active_tools[t_name] = specs[t_name]
                    ASCIIColors.debug(f"[{self.name}] Mounted database & tabular query tools (data files detected).")
                except Exception as ex:
                    ASCIIColors.warning(f"Failed to mount data query tools: {ex}")

            if has_document_files:
                lcp_binding.mount_tool_library_if_absent("as_is_document_tools")
                lcp_binding.mount_tool_library_if_absent("document_editor")
                try:
                    specs = lcp_binding.to_chat_tool_specs(
                        discussion_instance=getattr(self, '_artefact_proxy', None),
                        lollms_client_instance=self.lollms_client
                    )
                    for t_name in ("tool_inspect_document", "tool_read_document_content", "tool_annotate_document", "tool_edit_document_text"):
                        if t_name in specs:
                            active_tools[t_name] = specs[t_name]
                    ASCIIColors.info(f"[{self.name}] Mounted document annotation & reading tools (rich documents detected).")
                except Exception as ex:
                    ASCIIColors.warning(f"Failed to mount document tools: {ex}")

        # ── 4. WIRE DYNAMIC TOOL LOADER & UNLOADER (TOOL-ON-DEMAND) ──
        loadable_tool_index = {
            "file_organizer": "Automated workspace file migration from YAML/JSON plans (tool_organize_files_from_plan)",
            "git_manager": "Git version control operations (tool_git_status, tool_git_commit, tool_git_diff, tool_git_branch, tool_git_checkout)",
            "generate_image": "Text-to-Image creation and editing (tool_generate_image, tool_edit_image)",
            "speech_to_text": "Audio transcription (tool_speech_to_text)",
            "text_to_speech": "Audio synthesis (tool_text_to_speech)",
            "generate_music": "Music and song generation (tool_generate_music, tool_generate_song)",
            "send_connection": "Message dispatch to Slack, Discord, webhooks (tool_send_connection)",
            "computer_use": "Desktop UI automation and clicking (tool_computer_screenshot, tool_computer_click, tool_computer_type)",
            "vlm_query": "Vision model inspection of images (tool_inspect_image, tool_vlm_query)",
            "model_switcher": "On-the-fly model switching (tool_switch_model, tool_list_models)",
            "memory_tools": "Cognitive memory persistence (tool_save_memory, tool_search_memory, tool_load_memory)",
        }
        object.__setattr__(self, "_loadable_tool_index", loadable_tool_index)

        def _resolve_and_mount_tool(target_name: str) -> List[str]:
            """Helper that resolves, mounts, and registers a tool into active_tools."""
            target = target_name.strip()
            loaded = []

            # 1. Already in active_tools
            if target in active_tools:
                return [target]

            # 2. Direct check in LCP binding
            if lcp_binding:
                if target in ("file_organizer", "tool_organize_files_from_plan") or "organize" in target.lower():
                    lcp_binding.mount_tool_library_if_absent("file_organizer")
                    specs = lcp_binding.to_chat_tool_specs(
                        discussion_instance=getattr(self, '_artefact_proxy', None),
                        lollms_client_instance=self.lollms_client
                    )
                    for tn in ("tool_organize_files_from_plan",):
                        if tn in specs:
                            active_tools[tn] = specs[tn]
                            loaded.append(tn)

                lib_name = lcp_binding.find_library_for_tool(target)
                if lib_name:
                    lcp_binding.mount_tool_library_if_absent(lib_name)
                    all_specs = lcp_binding.to_chat_tool_specs(
                        discussion_instance=getattr(self, '_artefact_proxy', None),
                        lollms_client_instance=self.lollms_client
                    )
                    for s_name, s_def in all_specs.items():
                        if s_name == target or target in s_name or s_name.endswith(target.replace("tool_", "")):
                            active_tools[s_name] = s_def
                            loaded.append(s_name)

            # 3. Check special categories (git, multimodal, sub_agents)
            if ("git" in target.lower() or target.startswith("tool_git_")) and lcp_binding:
                lcp_binding.mount_tool_library_if_absent("git_manager")
                specs = lcp_binding.to_chat_tool_specs()
                for gn in ("tool_git_status", "tool_git_diff", "tool_git_commit", "tool_git_branch", "tool_git_checkout", "tool_git_log"):
                    if gn in specs:
                        active_tools[gn] = specs[gn]
                        loaded.append(gn)

            elif ("image" in target.lower() or target in ("tool_generate_image", "tool_edit_image")) and BindingToolsBuilder and self.lollms_client:
                b_tools = BindingToolsBuilder.build_tools(self.lollms_client, self.capabilities, self._resolved_workspace) or {}
                for iname in ("tool_generate_image", "tool_edit_image"):
                    if iname in b_tools:
                        active_tools[iname] = b_tools[iname]
                        loaded.append(iname)

            elif "sub_agent" in target.lower() or "spinoff" in target.lower():
                if self._sub_agent_spawner:
                    active_tools["tool_spawn_sub_agent"] = {
                        "name": "tool_spawn_sub_agent",
                        "description": "Spawn a focused sub-agent to perform a specific sub-task in the workspace.",
                        "parameters": [
                            {"name": "instruction", "type": "str", "description": "The specific task instructions for the sub-agent."},
                            {"name": "personality_conditioning", "type": "str", "description": "System prompt conditioning the sub-agent's behavior.", "optional": True},
                            {"name": "model_name", "type": "str", "description": "Specific model name to use for the sub-agent.", "optional": True},
                        ],
                        "callable": lambda instruction, personality_conditioning="", model_name="": self._sub_agent_spawner.spawn(
                            instruction=instruction, personality_conditioning=personality_conditioning or None, model_name=model_name or None
                        )
                    }
                    loaded.append("tool_spawn_sub_agent")

            elif "computer" in target.lower() and lcp_binding:
                if _has_vision:
                    lcp_binding.mount_tool_library_if_absent("computer_use")
                    specs = lcp_binding.to_chat_tool_specs()
                    for cn in (
                        "tool_computer_desktop_info", "tool_computer_screenshot",
                        "tool_computer_click", "tool_computer_move_cursor",
                        "tool_computer_mouse_down", "tool_computer_mouse_up",
                        "tool_computer_drag", "tool_computer_type",
                        "tool_computer_key", "tool_computer_scroll",
                        "tool_computer_wait", "tool_computer_cursor_position",
                        "tool_computer_cursor_screenshot"
                    ):
                        if cn in specs:
                            active_tools[cn] = specs[cn]
                            loaded.append(cn)
                else:
                    ASCIIColors.warning(f"[{self.name}] Cannot load computer_use: active model lacks vision.")

            # 4. Search and auto-install from tools zoo if missing
            if not loaded and self._resolved_workspace:
                try:
                    from lollms_client.apps.lollms_code.zoo import ZooManager
                    zm = ZooManager(self._resolved_workspace)
                    zoo_tool = zm.find_tool_for_requirement(target)
                    if zoo_tool:
                        ok, _ = zm.install_item(zoo_tool, scope="project")
                        if ok and lcp_binding:
                            lcp_binding._discover_local_tools()
                            specs = lcp_binding.to_chat_tool_specs()
                            for s_name, s_def in specs.items():
                                if s_name == target or target in s_name or s_name.endswith(target.replace("tool_", "")):
                                    active_tools[s_name] = s_def
                                    loaded.append(s_name)
                except Exception as zoo_ex:
                    ASCIIColors.warning(f"[{self.name}] Zoo search for tool '{target}' failed: {zoo_ex}")

            return list(dict.fromkeys(loaded))

        def tool_load_tool(tool_name: str) -> dict:
            """
            Loads and activates an on-demand tool or toolset into your active tool registry for this session.

            Args:
                tool_name (str): Name of the tool or toolkit to load (e.g. 'file_organizer', 'git_manager', 'generate_image', 'computer_use', 'sub_agents', 'vlm_query').
            """
            target = tool_name.strip()
            loaded_specs = _resolve_and_mount_tool(target)

            if loaded_specs:
                return {
                    "success": True,
                    "output": f"Successfully loaded and activated tool(s): {', '.join(loaded_specs)}. Their schemas are now available in your active tool registry.",
                    "loaded_tools": loaded_specs
                }

            return {
                "success": False,
                "error": f"Tool '{target}' could not be resolved or loaded. Check available toolkits in your prompt."
            }

        def tool_unload_tool(tool_name: str) -> dict:
            """Unloads a tool from active context to free token space."""
            target = tool_name.strip()
            removed = []
            for k in list(active_tools.keys()):
                if k == target or target in k:
                    # Do not allow unloading the strict core minimum (incl. the
                    # append-only scouting tools that keep the sparse path healthy)
                    if k in ("tool_find_files", "tool_grep_files", "tool_list_files", "tool_read_file", "tool_show_file", "tool_show_workspace_tree", "tool_write_file", "tool_execute_python_code", "tool_execute_python_file", "tool_execute_shell_command", "tool_load_tool", "tool_load_skill"):
                        continue
                    del active_tools[k]
                    removed.append(k)
            if removed:
                return {"success": True, "output": f"Unloaded tool(s): {', '.join(removed)} from active context."}
            return {"success": False, "error": f"Tool '{target}' not found in active tools or is part of the protected core."}

        active_tools["tool_load_tool"] = {
            "name": "tool_load_tool",
            "description": "Loads on-demand toolsets (git, image generation, speech, computer use, sub-agents, etc.) into active context when needed.",
            "parameters": [
                {"name": "tool_name", "type": "str", "description": "The name of the tool or toolkit to load (e.g. 'git_manager', 'generate_image', 'computer_use', 'sub_agents')."}
            ],
            "callable": tool_load_tool
        }
        active_tools["tool_unload_tool"] = {
            "name": "tool_unload_tool",
            "description": "Unloads an active tool from context to save tokens when no longer needed.",
            "parameters": [
                {"name": "tool_name", "type": "str", "description": "The name of the tool to unload."}
            ],
            "callable": tool_unload_tool
        }

        # ── META TOOLS: on-demand workspace tree + tool catalogue ──
        # Both keep the SYSTEM PROMPT LEAN on small models: the information is
        # served only when the model actually asks for it.
        def tool_show_workspace_tree(
            folder: str = "",
            depth: int = 2,
            max_items: int = 40,
            path: Optional[str] = None,
        ) -> dict:
            """
            Inspect the workspace directory tree on demand.

            Args:
                folder (str, optional): Path relative to the workspace root. Empty = root.
                depth (int, optional): How many directory levels to descend (1-6, default 2).
                max_items (int, optional): Maximum files shown per directory (5-200, default 40).
                path (str, optional): Alias for ``folder`` (models often emit ``path``).
            """
            # Models routinely emit ``<path>`` instead of ``folder`` (the system
            # prompt itself used to suggest it). Accept it as an alias rather
            # than crashing with "unexpected keyword argument 'path'".
            if not (folder or "").strip() and path:
                folder = path
            try:
                depth = int(depth) if depth is not None else 2
            except (TypeError, ValueError):
                depth = 2
            depth = max(1, min(depth, 6))
            try:
                max_items = int(max_items) if max_items is not None else 40
            except (TypeError, ValueError):
                max_items = 40
            max_items = max(5, min(max_items, 200))

            ws = self._resolved_workspace
            if not ws:
                return {"success": False, "error": "No workspace configured."}

            folder_clean = (folder or "").strip().replace("\\", "/").strip("/")
            target = ws if not folder_clean else (ws / folder_clean)
            try:
                target = target.resolve()
                target.relative_to(ws)
            except Exception:
                return {"success": False, "error": f"Folder '{folder}' is outside the workspace or invalid."}
            if not target.exists():
                return {"success": False, "error": f"Folder '{folder}' not found in workspace."}
            if not target.is_dir():
                return {"success": False, "error": f"'{folder}' is not a directory. Use tool_read_file for files."}

            collapsed = self._get_collapsed_folders_from_db()
            entries = _build_workspace_tree_r(
                directory=target,
                workspace_root=ws,
                current_depth=0,
                collapsed_set=collapsed,
                max_depth=depth,
                max_items=max_items,
            )
            rel_label = str(target.relative_to(ws)).replace("\\", "/") or "."
            if not entries:
                return {"success": True, "output": f"Folder '{rel_label}' is empty (or only ignored files)."}
            header = f"=== WORKSPACE TREE: {rel_label} (depth={depth}) ==="
            return {
                "success": True,
                "output": f"{header}\n" + "\n".join(entries) + "\n=== END TREE ===",
            }

        def tool_describe_tools(tool_name: str = "") -> dict:
            """
            Get full descriptions and parameter schemas for available tools.

            Args:
                tool_name (str, optional): Exact (or partial) tool name. Empty = describe ALL tools.
            """
            target = (tool_name or "").strip()
            resolved = None
            spec = None
            if target and target in active_tools:
                resolved, spec = target, active_tools[target]
            elif target:
                lowered = target.lower()
                for k in active_tools:
                    if lowered in k.lower():
                        resolved, spec = k, active_tools[k]
                        break

            if target and resolved is None:
                return {
                    "success": False,
                    "error": f"Tool '{target}' not found. Available: {sorted(active_tools.keys())}",
                }

            def _fmt_one(name: str, tspec: dict) -> str:
                lines = [f"### {name}", f"Description: {(tspec.get('description') or '').strip()}"]
                params = tspec.get("parameters") or []
                if params:
                    lines.append("Parameters:")
                    for p in params:
                        opt = " (optional)" if p.get("optional") else ""
                        lines.append(
                            f"  - {p.get('name')}: {p.get('type', 'any')}{opt}"
                            f" — {p.get('description', '')}"
                        )
                else:
                    lines.append("Parameters: none")
                return "\n".join(lines)

            if resolved:
                return {"success": True, "output": _fmt_one(resolved, spec)}

            out = [f"=== ALL AVAILABLE TOOLS ({len(active_tools)}) ==="]
            for t_name in sorted(active_tools.keys()):
                out.append("\n" + _fmt_one(t_name, active_tools[t_name]))
            out.append("=== END TOOLS ===")
            return {"success": True, "output": "\n".join(out)}

        active_tools["tool_show_workspace_tree"] = {
            "name": "tool_show_workspace_tree",
            "description": (
                "Show the workspace directory tree on demand. The full tree is NOT "
                "inlined in the system prompt to save context. Use this to discover "
                "files and folders, scoped by folder and depth."
            ),
            "parameters": [
                {"name": "folder", "type": "str", "description": "Folder relative to workspace root (empty = root).", "optional": True},
                {"name": "path", "type": "str", "description": "Alias for 'folder'.", "optional": True},
                {"name": "depth", "type": "int", "description": "Directory levels to descend (1-6, default 2).", "optional": True},
                {"name": "max_items", "type": "int", "description": "Max files shown per folder (5-200, default 40).", "optional": True},
            ],
            "callable": tool_show_workspace_tree,
        }
        # `tool_show_file` — read a file whole or by line range (append-only
        # scouting counterpart to `tool_read_file`, which it delegates to).
        #
        # APPEND-ONLY CONTRACT: this tool ONLY returns content; the loop appends
        # that content to the current discussion as a regular tool-result
        # message. It mutates NOTHING in the existing context — no lock/unlock,
        # no visibility change, no artefact registration, no earlier-message
        # rewrite. Context may only change later, when compression happens.
        def tool_show_file(file_name: str, start_line: Optional[int] = None, end_line: Optional[int] = None, mode: str = "range") -> dict:
            """
            Show a file's contents: the whole file or a specific line range.

            Append-only: the shown content is appended to the current discussion
            as a tool result; nothing already in the context is ever mutated.

            Args:
                file_name (str): Path of the file (workspace-relative or absolute within the workspace).
                start_line (int, optional): 1-based first line (inclusive).
                end_line (int, optional): 1-based last line (inclusive).
                mode (str, optional): 'full' to read the entire file, or 'range' (default) to honour start_line/end_line.
            """
            ws = self._resolved_workspace
            if not ws:
                return {"success": False, "error": "No workspace configured."}
            try:
                target = (Path(file_name) if Path(file_name).is_absolute() else ws / file_name).resolve()
                target.relative_to(ws.resolve())
            except Exception:
                return {"success": False, "error": f"'{file_name}' is outside the workspace or invalid."}
            if not target.exists():
                return {"success": False, "error": f"File '{file_name}' not found."}
            if not target.is_file():
                return {"success": False, "error": f"'{file_name}' is not a file."}
            try:
                content = target.read_text(encoding="utf-8", errors="ignore")
            except Exception as e:
                return {"success": False, "error": f"Failed to read '{file_name}': {e}"}
            if str(mode).lower() == "full" or (start_line is None and end_line is None):
                return {"success": True, "output": content}
            lines = content.splitlines()
            try:
                s = int(start_line) if start_line is not None else 1
                e = int(end_line) if end_line is not None else len(lines)
            except (TypeError, ValueError):
                return {"success": False, "error": "start_line/end_line must be integers."}
            s = max(1, s)
            e = min(len(lines), e)
            if e < s:
                return {"success": False, "error": f"Invalid range: start_line={start_line} > end_line={end_line}."}
            sliced = "\n".join(f"{n}: {lines[n - 1]}" for n in range(s, e + 1))
            return {"success": True, "output": sliced, "start_line": s, "end_line": e, "total_lines": len(lines)}

        active_tools["tool_show_file"] = {
            "name": "tool_show_file",
            "description": (
                "Show a file's contents — whole file or a specific line range "
                "(1-based inclusive). Prefer a range for large files to keep the "
                "context small and the KV cache healthy."
            ),
            "parameters": [
                {"name": "file_name", "type": "str", "description": "Path of the file to show (workspace-relative)."},
                {"name": "start_line", "type": "int", "description": "1-based first line (inclusive).", "optional": True},
                {"name": "end_line", "type": "int", "description": "1-based last line (inclusive).", "optional": True},
                {"name": "mode", "type": "str", "description": "'full' or 'range' (default 'range').", "optional": True},
            ],
            "callable": tool_show_file,
        }
        # ── TIERED MEMORY TOOLS (global / personality / project) ──
        def tool_save_finding(content: str, scope: str = "project", tags: str = "", importance: float = 0.85) -> dict:
            """
            Persist an important finding — or the current task objective — in the
            tiered memory so it survives context compression and future sessions.

            Args:
                content (str): The finding text (concise, factual).
                scope (str, optional): 'project' (default), 'personality', or 'global'.
                tags (str, optional): Comma/space separated tags. Use 'objective' to store the current task objective.
                importance (float, optional): 0.0-1.0 (default 0.85).
            """
            _tm = getattr(self, '_tiered_memory', None)
            if _tm is None:
                return {"success": False, "error": "Tiered memory is not initialized."}
            tag_list = [t.strip() for t in str(tags or "").replace(",", " ").split() if t.strip()]
            try:
                if "objective" in [t.lower() for t in tag_list]:
                    mid = _tm.set_objectives(content, scope=scope)
                else:
                    mid = _tm.save_finding(content, scope=scope, tags=tag_list, importance=importance)
                if mid:
                    return {"success": True, "output": f"Saved to {scope} memory (id={mid})."}
                return {"success": False, "error": "Memory could not be saved."}
            except Exception as ex:
                return {"success": False, "error": str(ex)}

        def tool_recall_memory(query: str = "", scope: str = "all", top_k: int = 5, mode: str = "semantic") -> dict:
            """
            Search the tiered memory (global / personality / project).

            Supports three recall modes:
              - 'semantic' (default): keyword search, pumped (#pinned / #user_name / #coding_style …) memories ranked first.
              - 'graph': semantic hits expanded through graph links (neighbors).
              - 'sparql': run a SPARQL subset (also triggered by a 'sparql:' query prefix).
            A query prefixed with 'graph:' or 'sparql:' selects that mode automatically.

            Args:
                query (str, optional): Search text (SPARQL text in sparql mode). Empty = most important memories.
                scope (str, optional): 'all' (default), 'global', 'personality', or 'project'.
                top_k (int, optional): Maximum results (default 5).
                mode (str, optional): 'semantic' (default), 'graph', or 'sparql'.
            """
            _tm = getattr(self, '_tiered_memory', None)
            if _tm is None:
                return {"success": False, "error": "Tiered memory is not initialized."}
            try:
                q = str(query or "").strip()
                m = str(mode or "semantic").strip().lower()
                if q.lower().startswith("sparql:"):
                    m, q = "sparql", q[len("sparql:"):].strip()
                elif q.lower().startswith("graph:"):
                    m, q = "graph", q[len("graph:"):].strip()
                if m == "sparql":
                    rows = _tm.sparql(q, scope=scope, limit=max(top_k * 5, 20))
                    if not rows:
                        return {"success": True, "output": "(no matching triples)"}
                    lines = [f"- [{r.get('scope','?')}] {r.get('s')} --{r.get('p')}--> {r.get('o')} :: {str(r.get('content',''))[:160]}" for r in rows]
                    return {"success": True, "output": "\n".join(lines)}
                if m == "graph":
                    hits = _tm.search_graph(q, scope=scope, top_k=top_k, hops=1)
                    if not hits:
                        return {"success": True, "output": "(no matching memories)"}
                    lines = [
                        f"- [{h.get('scope','?')}] (depth {h.get('_depth',0)}, score {h.get('_score',0)}) {h.get('content','')}"
                        for h in hits
                    ]
                    return {"success": True, "output": "\n".join(lines)}
                hits = _tm.search(q, scope=scope, top_k=top_k) if q else _tm.search("", scope=scope, top_k=top_k)
                if not hits:
                    return {"success": True, "output": "(no matching memories)"}
                lines = [f"- [{h.get('scope','?')}] {h.get('content','')}" for h in hits]
                return {"success": True, "output": "\n".join(lines)}
            except Exception as ex:
                return {"success": False, "error": str(ex)}

        def tool_memory_link(source_id: str, target_id: str, relationship_type: str = "RELATED_TO", scope: str = "project", weight: float = 1.0) -> dict:
            """
            Create a graph edge between two memories (for graph-crossing recall).

            Args:
                source_id (str): Source memory id.
                target_id (str): Target memory id.
                relationship_type (str, optional): Predicate, e.g. RELATED_TO, DEPENDS_ON, PART_OF.
                scope (str, optional): Scope holding both memories ('project' default).
                weight (float, optional): Edge weight 0-10 (default 1.0).
            """
            _tm = getattr(self, '_tiered_memory', None)
            if _tm is None:
                return {"success": False, "error": "Tiered memory is not initialized."}
            ok = _tm.link(source_id, target_id, relationship_type=relationship_type, weight=weight, scope=scope)
            return {"success": bool(ok), "output": "Linked." if ok else "Link failed."}

        def tool_pump_memory(memory_id: str, scope: str = "project", unpump: bool = False) -> dict:
            """
            Pump a memory so it is ALWAYS relevant (rank-boosted on every search), or unpump it.

            Args:
                memory_id (str): The memory id.
                scope (str, optional): 'project' (default), 'personality', 'global'.
                unpump (bool, optional): True to remove the pump.
            """
            _tm = getattr(self, '_tiered_memory', None)
            if _tm is None:
                return {"success": False, "error": "Tiered memory is not initialized."}
            ok = _tm.unpump(memory_id, scope=scope) if unpump else _tm.pump(memory_id, scope=scope)
            return {"success": bool(ok), "output": "Unpumped." if unpump else "Pumped."}

        active_tools["tool_save_finding"] = {
            "name": "tool_save_finding",
            "description": (
                "Persist an important finding or the current task objective to the "
                "tiered memory (scope: project/personality/global). It survives context "
                "compression and future sessions. Tag 'objective' to store the current task objective."
            ),
            "parameters": [
                {"name": "content", "type": "str", "description": "The finding text."},
                {"name": "scope", "type": "str", "description": "'project' (default), 'personality', 'global'.", "optional": True},
                {"name": "tags", "type": "str", "description": "Comma/space separated tags (use 'objective' for task objectives).", "optional": True},
                {"name": "importance", "type": "float", "description": "0.0-1.0 (default 0.85).", "optional": True},
            ],
            "callable": tool_save_finding,
        }
        active_tools["tool_recall_memory"] = {
            "name": "tool_recall_memory",
            "description": (
                "Search the tiered memory (global/personality/project). Modes: 'semantic' (default, "
                "pumped/#pinned memories ranked first), 'graph' (semantic hits + linked neighbors), "
                "'sparql' (SPARQL subset). Query prefixes 'graph:' / 'sparql:' select the mode."
            ),
            "parameters": [
                {"name": "query", "type": "str", "description": "Search text, or SPARQL text in sparql mode (empty = most important).", "optional": True},
                {"name": "scope", "type": "str", "description": "'all' (default), 'global', 'personality', 'project'.", "optional": True},
                {"name": "top_k", "type": "int", "description": "Max results (default 5).", "optional": True},
                {"name": "mode", "type": "str", "description": "'semantic' (default), 'graph', or 'sparql'.", "optional": True},
            ],
            "callable": tool_recall_memory,
        }
        active_tools["tool_memory_link"] = {
            "name": "tool_memory_link",
            "description": "Create a graph edge between two memories so graph-crossing recall can reach them.",
            "parameters": [
                {"name": "source_id", "type": "str", "description": "Source memory id."},
                {"name": "target_id", "type": "str", "description": "Target memory id."},
                {"name": "relationship_type", "type": "str", "description": "Predicate (RELATED_TO, DEPENDS_ON, PART_OF, …).", "optional": True},
                {"name": "scope", "type": "str", "description": "'project' (default), 'personality', 'global'.", "optional": True},
                {"name": "weight", "type": "float", "description": "Edge weight 0-10 (default 1.0).", "optional": True},
            ],
            "callable": tool_memory_link,
        }
        active_tools["tool_pump_memory"] = {
            "name": "tool_pump_memory",
            "description": "Pump a memory so it is ALWAYS relevant (rank-boosted on every search), or unpump it.",
            "parameters": [
                {"name": "memory_id", "type": "str", "description": "The memory id."},
                {"name": "scope", "type": "str", "description": "'project' (default), 'personality', 'global'.", "optional": True},
                {"name": "unpump", "type": "bool", "description": "True to remove the pump.", "optional": True},
            ],
            "callable": tool_pump_memory,
        }

        active_tools["tool_describe_tools"] = {
            "name": "tool_describe_tools",
            "description": (
                "Get full descriptions and parameter schemas for tools. The system "
                "prompt lists only core tools in detail; this fills in the rest on "
                "request."
            ),
            "parameters": [
                {"name": "tool_name", "type": "str", "description": "Specific tool name (empty = all tools).", "optional": True},
            ],
            "callable": tool_describe_tools,
        }

        # ── 5. SKILLS MANAGER REGISTRATION WITH AUTO-TOOL LOADING ──
        if self.capabilities and self.capabilities.enable_skill_loading and self.skills_manager:
            def _skill_tool_availability_checker(t_name: str) -> bool:
                clean = t_name.lower().strip()
                if clean in active_tools:
                    return True
                if lcp_binding and (lcp_binding.is_tool_available(clean) or lcp_binding.is_tool_available(f"tool_{clean}")):
                    return True
                return clean in loadable_tool_index or any(clean in k for k in loadable_tool_index)

            def _skill_tool_loader(t_name: str) -> Optional[Dict[str, Any]]:
                clean = t_name.strip()
                mounted_names = _resolve_and_mount_tool(clean)
                for m_name in mounted_names:
                    if m_name in active_tools:
                        return active_tools[m_name]
                if clean in active_tools:
                    return active_tools[clean]
                return None

            self.skills_manager.tool_availability_checker = _skill_tool_availability_checker
            self.skills_manager.tool_loader = _skill_tool_loader

            all_skill_tools = self.skills_manager.build_skill_tools()
            for t_name in ("tool_load_skill", "tool_unload_skill", "tool_search_skills", "tool_list_skills"):
                if t_name in all_skill_tools:
                    active_tools[t_name] = all_skill_tools[t_name]

        if lcp_binding is None:
            lcp_binding = getattr(self.lollms_client, 'tools', None)
            if not _is_tool_binding(lcp_binding) or hasattr(lcp_binding, "_mock_return_value"):
                lcp_binding = None


        if enable_data_tools and lcp_binding is None and (tool_files or self._resolved_workspace):
            try:
                from lollms_client.tools_bindings.lcp import LCPBinding
                lcp_binding = LCPBinding(tools_folders=[])
            except Exception:
                lcp_binding = None

        if enable_data_tools and auto_load_document_editor and lcp_binding and hasattr(lcp_binding, 'mount_tool_library'):
            ws_path = self._resolved_workspace
            has_data_files = False
            has_document_files = False
            if ws_path and ws_path.exists():
                _DATA_EXTS = {".csv", ".db", ".sqlite", ".sqlite3", ".parquet"}
                _DOC_EXTS = {".pdf", ".docx", ".pptx", ".odt", ".doc"}

                try:
                    for root, dirs, files in os.walk(ws_path):
                        dirs[:] = [d for d in dirs if d not in _IGNORED_WS_DIRS and not d.startswith(".")]
                        for fname in files:
                            if fname.startswith("."):
                                continue
                            ext = Path(fname).suffix.lower()
                            if ext in _DATA_EXTS:
                                has_data_files = True
                            elif ext in _DOC_EXTS:
                                has_document_files = True
                            if has_data_files and has_document_files:
                                break
                        if has_data_files and has_document_files:
                            break
                except Exception:
                    pass

            _LIBRARIES_TO_MOUNT: List[str] = []
            if has_document_files:
                _LIBRARIES_TO_MOUNT.extend(["as_is_document_tools"])
                if auto_load_document_editor:
                    _LIBRARIES_TO_MOUNT.append("document_editor")
            if has_data_files:
                _LIBRARIES_TO_MOUNT.append("semantic_data_engineer")

            for lib_name in _LIBRARIES_TO_MOUNT:
                try:
                    if hasattr(lcp_binding, 'mount_tool_library_if_absent'):
                        lcp_binding.mount_tool_library_if_absent(lib_name)
                    else:
                        lcp_binding.mount_tool_library(lib_name)
                except Exception as e:
                    ASCIIColors.warning(f"[LollmsPersonality] Failed to mount LCP tool library '{lib_name}': {e}")

            if _LIBRARIES_TO_MOUNT:
                try:
                    lcp_tools = lcp_binding.to_chat_tool_specs()
                    for t_name, t_spec in lcp_tools.items():
                        if has_document_files and (
                            t_name.startswith("tool_inspect_document") or
                            t_name.startswith("tool_read_document_content") or
                            t_name.startswith("tool_grep_document") or
                            t_name.startswith("tool_modify_docx") or
                            t_name.startswith("tool_modify_excel") or
                            t_name.startswith("tool_modify_pptx_slide") or
                            t_name.startswith("tool_edit_document_text") or
                            t_name.startswith("tool_annotate_document")
                        ):
                            active_tools[t_name] = t_spec
                        if has_data_files and t_name in (
                            "tool_execute_python_data_query",
                            "tool_get_table_schema",
                            "tool_filter_and_slice_data",
                            "tool_get_unique_values",
                            "tool_compute_column_aggregations",
                            "tool_query_database_sql",
                        ):
                            active_tools[t_name] = t_spec
                except Exception as e:
                    ASCIIColors.warning(f"[LollmsPersonality] Failed to extract LCP tool specs: {e}")

            if has_document_files and current_user_name and current_user_name != "Unknown User":
                user_annotation_rule = (
                    f"\n\n**CRITICAL ANNOTATION RULE**: When using `tool_annotate_document` to add comments to a PDF or DOCX, "
                    f"you MUST set the `commenter_name` parameter to '{current_user_name}' (the current OS user account)."
                )
                if "tool_annotate_document" in active_tools:
                    active_tools["tool_annotate_document"]["description"] += user_annotation_rule

        # ── 6. MOUNT SUB-AGENTS & MODEL SWITCHING WHEN ENABLED IN CAPABILITIES ──
        #
        # ⛔ LEAF-EXECUTOR GUARD (defence-in-depth against spawn recursion):
        # A persona is allowed to expose `tool_spawn_sub_agent` ONLY when BOTH
        # the capability flag is on AND it has spawner headroom left. The
        # depth check here mirrors `SubAgentSpawner.can_spawn()` so the tool
        # never even APPEARS in the registry when the agent is already at (or
        # beyond) its configured depth ceiling. Without this, a leaf that was
        # hand-constructed with `enable_sub_agents=True` but `max_sub_agent_depth=0`
        # would still advertise the tool — small models would then call it and
        # burn rounds on a guaranteed "spawn limit reached" failure.
        _can_actually_spawn = bool(
            self._sub_agent_spawner
            and getattr(self._sub_agent_spawner, "_current_depth", 0)
                < getattr(self.capabilities, "max_sub_agent_depth", 0)
        )
        if self.capabilities and self.capabilities.enable_sub_agents and _can_actually_spawn:
            avail_profiles = []
            if self.lollms_client and hasattr(self.lollms_client, "llm_model_profiles_registry"):
                avail_profiles = list(self.lollms_client.llm_model_profiles_registry.keys())
            prof_hint = f" Available models: {', '.join(avail_profiles)}." if avail_profiles else ""

            active_tools["tool_spawn_sub_agent"] = {
                "name": "tool_spawn_sub_agent",
                "description": f"Spawn a focused sub-agent to perform a specific sub-task in the workspace. You can assign a specific model to this subtask.{prof_hint}",
                "parameters": [
                    {"name": "instruction", "type": "str", "description": "The specific task instructions for the sub-agent."},
                    {"name": "personality_conditioning", "type": "str", "description": "System prompt conditioning the sub-agent's behavior.", "optional": True},
                    {"name": "model_name", "type": "str", "description": f"Specific model name or profile alias to run this subtask.{prof_hint}", "optional": True},
                ],
                "callable": lambda instruction, personality_conditioning="", model_name="", **kwargs: self._sub_agent_spawner.spawn(
                    instruction=instruction, personality_conditioning=personality_conditioning or None, model_name=model_name or None, **kwargs
                )
            }

        if self.capabilities and self.capabilities.enable_model_switching and self._model_switcher:
            active_tools["tool_switch_model"] = {
                "name": "tool_switch_model",
                "description": "Switch the active model for subsequent rounds.",
                "parameters": [
                    {"name": "model_name", "type": "str", "description": "The target model name to switch to."}
                ],
                "callable": lambda model_name: self._model_switcher.switch_model(model_name)
            }
            active_tools["tool_list_models"] = {
                "name": "tool_list_models",
                "description": "List available models for model switching.",
                "parameters": [],
                "callable": lambda: self._model_switcher.list_models()
            }

        # ── 7. MOUNT MULTIMODAL BINDINGS TOOLS (TTI, TTS, STT, TTM, TTV) ──
        if BindingToolsBuilder and self.lollms_client and self.capabilities:
            try:
                b_tools = BindingToolsBuilder.build_tools(self.lollms_client, self.capabilities, self._resolved_workspace) or {}
                active_tools.update(b_tools)
            except Exception as b_err:
                trace_exception(b_err)
                ASCIIColors.warning(f"[{self.name}] Failed building multimodal tools: {b_err}")

        if tool_files:
            try:
                # ``tool_files`` may contain FILES or toolset FOLDERS. Normalise
                # to entry-point paths so the loader picks up TOOLS.py when a
                # folder was passed (canonical standard).
                from lollms_client.tools_bindings.lcp.tool_layout import (
                    resolve_library,
                )
                entry_paths: List[Union[str, Path]] = []
                for candidate in tool_files:
                    resolved = resolve_library(Path(candidate))
                    if resolved is not None:
                        entry_paths.append(resolved[1])
                    else:
                        entry_paths.append(candidate)
                tools_mgr = _ToolsManager()
                file_tools = tools_mgr.build_inline_tools_dict(entry_paths)
                active_tools.update(file_tools)
            except Exception:
                pass

        # ── MERGE PERSONALITY-SPECIFIC TOOLS (e.g., from Handbag) ──
        # A personality's OWN tools MUST take precedence over the client's
        # generic LCP defaults: if a handbag tool and a default tool share a
        # name, the handbag version is what the personality actually ships
        # and therefore what the LLM must see. We therefore OVERWRITE on
        # collision rather than skip.
        #
        # FAIL-VISIBLE: any failure here (empty specs, exception during
        # spec-building, etc.) is logged loudly because a silent drop is
        # exactly how "my handbag tools are invisible" happens.
        if _is_null_tool_binding(self._tool_binding):
            # Deliberate 'no binding' opt-out (_NullToolBinding sentinel). The
            # LCP tools already merged above are authoritative; nothing to
            # discover here, and an ERROR would be a false alarm on every turn.
            ASCIIColors.debug(
                f"[{self.name}] No personality tool binding (null sentinel) — "
                f"skipping handbag tool discovery; LCP tools remain active."
            )
        elif self._tool_binding is not None and hasattr(self._tool_binding, "to_chat_tool_specs"):
            binding_name = getattr(self._tool_binding, "binding_name", type(self._tool_binding).__name__)
            try:
                personality_specs = self._tool_binding.to_chat_tool_specs(
                    discussion_instance=getattr(self, '_artefact_proxy', None),
                    lollms_client_instance=self.lollms_client
                )
                merged_new = 0
                merged_overridden = 0
                if personality_specs:
                    for t_name, t_spec in personality_specs.items():
                        if t_name in active_tools:
                            merged_overridden += 1
                        else:
                            merged_new += 1
                        # Personality tools WIN on collision.
                        active_tools[t_name] = t_spec

                discovered_count = 0
                discovered_tools = getattr(self._tool_binding, "discovered_tools", None)
                if discovered_tools is not None:
                    discovered_count = len(discovered_tools)
                raw_tool_files = getattr(self._tool_binding, "tool_files", None)
                raw_tool_folders = getattr(self._tool_binding, "tools_folders", None)

                if not personality_specs:
                    ASCIIColors.error(
                        f"[{self.name}] ❌ Personality tool binding '{binding_name}' "
                        f"produced 0 tool spec(s) at chat time "
                        f"(raw discovered_tools={discovered_count}, "
                        f"tool_files={[str(p) for p in (raw_tool_files or [])]}, "
                        f"tools_folders={[str(p) for p in (raw_tool_folders or [])]}). "
                        f"Handbag toolsets will NOT be visible to the model. "
                        f"Check: (1) each toolset folder contains TOOLS.py "
                        f"(or <folder>.py) exposing `tool_*` functions; "
                        f"(2) any declared TOOL_LIBRARY_LOAD_FLAG is enabled via "
                        f"host_tool_configs['<toolset>']['<flag>']; "
                        f"(3) the toolset module syntax is valid."
                    )
                else:
                    vsuccess(
                        f"[{self.name}] ✅ Personality tool binding '{binding_name}' "
                        f"surfaced {len(personality_specs)} tool(s) to the LLM: "
                        f"{merged_new} new, {merged_overridden} overriding default name(s). "
                        f"Names: {sorted(personality_specs.keys())}"
                    )
            except Exception as e:
                trace_exception(e)
                ASCIIColors.error(
                    f"[{self.name}] ❌ FAILED to merge personality-specific tools from "
                    f"'{binding_name}': {e}. Handbag toolsets will be INVISIBLE to the model. "
                    f"See full traceback above."
                )
        elif self._tool_binding is not None:
            ASCIIColors.error(
                f"[{self.name}] ❌ Personality tool binding is set "
                f"({type(self._tool_binding).__name__}) but does not expose "
                f"`to_chat_tool_specs()`. Handbag toolsets will be INVISIBLE."
            )
        else:
            ASCIIColors.debug(
                f"[{self.name}] No personality-specific tool binding attached "
                f"(self._tool_binding is None)."
            )

        doc_navigator = self._get_doc_navigator()
        if doc_navigator is not None:
            try:
                def _doc_scratchpad_appender(block: str) -> str:
                    return self._execute_scratchpad_update("scratchpad_append", block)

                doc_tools = build_doc_tools(
                    doc_navigator,
                    scratchpad_appender=_doc_scratchpad_appender,
                    max_chars_provider=lambda: _calculate_dynamic_tool_char_limit(self.lollms_client),
                )
                active_tools.update(doc_tools)
                ASCIIColors.info(
                    f"[{self.name}] 📚 Mounted handbag documentation tools ({len(doc_tools)} tool(s))."
                )
            except Exception as doc_tools_ex:
                ASCIIColors.warning(
                    f"[{self.name}] Failed to mount handbag documentation tools: {doc_tools_ex}"
                )

        # ── 8. HANDBAG SAFESTORE RAG TOOLS ──
        # Per-store tools are intentionally NOT emitted here: the unified
        # `tool_query_rag` (built by build_rag_tools) already enumerates every
        # handbag SafeStore AND every plain extra_knowledge_bases path in its
        # multi-line description, and routes via `datasource_name`.
        # Emitting both would give the LLM two competing tools for the same data.
        _safe_stores = getattr(self, "extra_safe_stores", [])
        _kb_paths = getattr(self, "extra_knowledge_bases", [])

        # Idempotent merge: ensure the full RAG toolset is present even if
        # build_rag_tools() was bypassed by the app-level fallback path.
        _RAG_TOOL_NAMES = (
            "tool_query_rag",
            "tool_read_rag_document",
            "tool_expand_rag_context",
            "tool_list_rag_documents",
        )
        _client_rag_present = (
            self.lollms_client is not None
            and getattr(self.lollms_client, "rag", None) is not None
        )
        if any(t not in active_tools for t in _RAG_TOOL_NAMES) and (
            self.has_data or _safe_stores or _kb_paths or _client_rag_present
        ):
            try:
                _rag_toolset = self.build_rag_tools()
                for _rt in _RAG_TOOL_NAMES:
                    if _rt in _rag_toolset and _rt not in active_tools:
                        active_tools[_rt] = _rag_toolset[_rt]
            except Exception as _merge_err:
                ASCIIColors.warning(f"[{self.name}] Failed to merge RAG toolset: {_merge_err}")

        if _safe_stores or _kb_paths:
            try:
                _db_labels = (
                    [getattr(s, '_handbag_label', None) or getattr(getattr(s, 'db_path', None), 'stem', f'store_{i}') for i, s in enumerate(_safe_stores)]
                    + [Path(p).stem or Path(p).name for p in _kb_paths]
                )
                ASCIIColors.info(
                    f"[RAG-RESOLVE] personality='{self.name}' "
                    f"paths={len(_kb_paths)} stores={len(_safe_stores)} "
                    f"-> unified tool_query_rag (databases={_db_labels})"
                )
            except Exception:
                pass


        if explicit_tools:
            active_tools.update(explicit_tools)

        return active_tools

    def _init_scratchpad(self):
        """Initializes the persistent scratchpad file in the .lollms_code directory.

        When ``scratchpad_name`` was set on this agent, the file is
        ``scratchpad_<name>.md`` (a per-agent isolate). Otherwise the shared
        ``scratchpad.md`` is used, preserving the single-agent default.
        """
        if not self._resolved_workspace:
            object.__setattr__(self, '_scratchpad_path', None)
            return

        sandbox_dir = self._resolved_workspace / ".lollms/lollms_code"
        sandbox_dir.mkdir(parents=True, exist_ok=True)
        raw_name = getattr(self, "_scratchpad_name", None)
        if raw_name:
            safe = "".join(c for c in raw_name if c.isalnum() or c in ("_", "-")).strip("_-")
            filename = f"scratchpad_{safe}.md" if safe else "scratchpad.md"
        else:
            filename = "scratchpad.md"
        scratch_path = sandbox_dir / filename

        if not scratch_path.exists():
            scratch_path.write_text(
                f"# Agent Persistent Scratchpad ({self.name})\n\n"
                "Use this space to store critical state, file lists, and architectural decisions.\n",
                encoding="utf-8",
            )

        object.__setattr__(self, '_scratchpad_path', scratch_path)

    def _init_user_profile(self, profile_path: Optional[Path]):
        """Initializes the global user profile manager."""
        if profile_path is None:
            object.__setattr__(self, '_user_profile_path', None)
            object.__setattr__(self, '_user_profile_content', "")
            return

        try:
            profile_path.parent.mkdir(parents=True, exist_ok=True)
            if not profile_path.exists():
                default_content = (
                    "# 👤 Global User Profile\n"
                    "This file contains universal information about the user. It is loaded into the agent's context at the start of every session.\n"
                    "The agent can update this file using `<user_profile_update>` tags.\n"
                    "CRITICAL: Do not store project-specific information here. Use the workspace scratchpad for project state.\n\n"
                    "## Identity\n- Name: \n- Occupation: \n\n"
                    "## Global Constraints & Preferences\n- \n\n"
                    "## Frequently Used Tools & Workflows\n- \n"
                )
                profile_path.write_text(default_content, encoding="utf-8")

            content = profile_path.read_text(encoding="utf-8", errors="ignore")
            object.__setattr__(self, '_user_profile_path', profile_path)
            object.__setattr__(self, '_user_profile_content', content)
        except Exception as e:
            ASCIIColors.warning(f"[{self.name}] Failed to initialize user profile: {e}")
            object.__setattr__(self, '_user_profile_path', None)
            object.__setattr__(self, '_user_profile_content', "")

    def _current_agent_identity(self) -> tuple:
        """Returns (role_label, model_name) for the round banner.

        role_label is "sub-agent" when this personality was created as a
        nested worker/orchestrator (explicit override, spawner depth > 0, a
        per-agent scratchpad name, or a "worker_N" name) — otherwise
        "main agent". model_name is best-effort from the live LLM binding.
        """
        override = getattr(self, "_agent_role_override", None)
        if override in ("main", "main agent"):
            role_label = "main agent"
        elif override in ("sub", "sub-agent", "worker"):
            role_label = "sub-agent"
        else:
            is_sub = (
                getattr(self, "_parent_depth", 0) > 0
                or bool(getattr(self, "_scratchpad_name", None))
                or str(getattr(self, "name", "")).lower().startswith("worker_")
                or str(getattr(self, "name", "")).lower() == "orchestrator"
            )
            role_label = "sub-agent" if is_sub else "main agent"

        model_name = ""
        try:
            llm = getattr(getattr(self, "_lollms_client", None), "llm", None)
            model_name = ""
            model_name = str(getattr(llm, "model_name", "") or "")
        except Exception:
            model_name = ""
        if not model_name:
            model_name = str((self.model_params or {}).get("model_name", "") or "")
        return role_label, model_name or "?"

    def _build_scratchpad_context(self) -> str:
        """Reads the ephemeral scratchpad content for injection into the dynamic suffix."""
        if not getattr(self, '_scratchpad_path', None) or not self._scratchpad_path.exists():
            return ""

        try:
            content = self._scratchpad_path.read_text(encoding="utf-8", errors="ignore")
            # If the scratchpad has no meaningful notes (only headers or blank lines), do not inject
            meaningful_lines = [
                l.strip() for l in content.splitlines()
                if l.strip() and not l.startswith("#") and "(Empty - " not in l and "Use this space to store" not in l
            ]
            if not meaningful_lines:
                return ""
            return f"=== SCRATCHPAD CONTENT (CURRENT SESSION ONLY) ===\n{content.strip()}\n=== END SCRATCHPAD ==="
        except Exception:
            return ""

    def _build_current_plan_context(self) -> str:
        """Reads the CURRENT.md plan for injection into the dynamic suffix."""
        if not self._resolved_workspace:
            return ""
        current_path = self._resolved_workspace / ".lollms/lollms_code" / "CURRENT.md"
        if not current_path.exists():
            return ""
        try:
            content = current_path.read_text(encoding="utf-8", errors="ignore")
            clean_content = content.strip()
            if not clean_content or clean_content.startswith("# Current Task\n\nNo active task plan"):
                return ""
            return f"=== CURRENT TASK PLAN (CURRENT.md) ===\n{clean_content}\n=== END CURRENT TASK PLAN ==="
        except Exception:
            return ""

    def _should_compress_context(self, new_prompt: str) -> bool:
        """
        Determines whether the incoming prompt represents a major shift in objective
        or a new task, warranting compression of the previous context into pinned lessons.
        """
        if not self._conversation or len(self._conversation) < 2:
            return False

        new_prompt_lower = new_prompt.strip().lower()

        # 1. Explicit new-task indicators
        new_task_patterns = [
            r'^(?:new\s+task|next\s+task|different\s+task|another\s+task)\b',
            r'^(?:now\s+)?(?:let\'?s\s+)?(?:switch\s+to|start\s+(?:a\s+)?new|move\s+on\s+to)\b',
            r'^(?:forget\s+(?:about\s+)?(?:that|the\s+previous|earlier)|instead\s+of\s+that)\b',
            r'^(?:nouvelle\s+t\u00e2che|passons\s+\u00e0|autre\s+chose)\b',
        ]
        for pat in new_task_patterns:
            if re.search(pat, new_prompt_lower):
                return True

        # 2. Strong continuation indicators (DO NOT compress)
        continuation_patterns = [
            r'^(?:continue|proceed|go\s+on|keep\s+going|more|next\s+step)\b',
            r'^(?:fix|debug|repair|correct|modify|change|update|delete|run|test|execute)\s+(?:it|this|that|the\s+file|the\s+script|the\s+bug|the\s+code)\b',
            r'^(?:why|what\s+happened|explain|how\s+come)\b',
            r'^(?:yes|no|y|n|ok|okay|sure|do\s+it)\b',
        ]
        for pat in continuation_patterns:
            if re.search(pat, new_prompt_lower):
                return False

        # 3. Lexical overlap analysis against previous task keywords
        words = set(re.findall(r'\b[a-zA-Z]{3,}\b', new_prompt_lower))
        meaningful_words = {w for w in words if w not in _STOP_WORDS}
        if not meaningful_words:
            return False

        prev_words: set[str] = set()
        for msg in self._conversation:
            if msg.get("role") == "user":
                content = str(msg.get("content", "")).lower()
                for w in re.findall(r'\b[a-zA-Z]{3,}\b', content):
                    if w not in _STOP_WORDS:
                        prev_words.add(w)

        if not prev_words:
            return False

        overlap = len(meaningful_words & prev_words)
        overlap_ratio = overlap / len(meaningful_words)

        # If keyword overlap is very low (< 15%), it represents a distinct new task
        if overlap_ratio < 0.15:
            return True

        return False

    def _compress_previous_task_context(self, new_prompt: str) -> None:
        """
        Compresses previous conversation context into persistent lessons learned,
        pins them to the system prompt, and resets working history so the agent starts
        the new task with clean context while preserving all acquired knowledge.
        """
        if not self._conversation:
            return

        ASCIIColors.info(f"[{self.name}] 🧠 Objective shift detected. Compressing previous context into pinned lessons...")

        history_lines = []
        for msg in self._conversation:
            role = msg.get("role", "user")
            content = str(msg.get("content", ""))
            content = re.sub(r'<think\b[^>]*>.*?(?:</think>|$)', '', content, flags=re.DOTALL | re.IGNORECASE)
            content = re.sub(r'<thought\b[^>]*>.*?(?:</thought>|$)', '', content, flags=re.DOTALL | re.IGNORECASE)
            content = re.sub(r'<processing\b[^>]*>.*?(?:</processing>|$)', '', content, flags=re.DOTALL | re.IGNORECASE)
            content = content.strip()
            if content:
                history_lines.append(f"{role.upper()}: {content}")

        history_text = "\n\n".join(history_lines)
        if not history_text.strip():
            self._conversation.clear()
            return

        extracted_lessons = ""

        if self.lollms_client:
            try:
                extraction_prompt = (
                    "You are a Senior Software Architect. The user is starting a new task.\n"
                    "Analyze the previous session history below and extract a concise list of KEY LESSONS LEARNED, "
                    "CODE/ENVIRONMENT RULES, and ARCHITECTURAL CONSTRAINTS established during that session.\n"
                    "Requirements:\n"
                    "1. Focus ONLY on actionable facts, technical constraints, bugs resolved, and tool findings.\n"
                    "2. Exclude conversational filler, pleasantries, apologies, and intermediate step-by-step logs.\n"
                    "3. Format as clean bullet points.\n"
                    "4. Maximum 5 bullet points.\n\n"
                    f"=== PREVIOUS SESSION ===\n{history_text[:4000]}\n=== END PREVIOUS SESSION ===\n\n"
                    "KEY LESSONS & CONSTRAINTS:"
                )
                raw_extracted = self.lollms_client.generate_text(
                    prompt=extraction_prompt,
                    temperature=0.1,
                    n_predict=512
                )
                if isinstance(raw_extracted, str) and raw_extracted.strip():
                    extracted_lessons = re.sub(r'<think\b[^>]*>.*?(?:</think>|$)', '', raw_extracted, flags=re.DOTALL | re.IGNORECASE).strip()
            except Exception as ex:
                ASCIIColors.warning(f"[{self.name}] LLM lesson extraction failed: {ex}")

        if not extracted_lessons:
            summary_bullets = []
            for msg in self._conversation:
                if msg.get("role") == "user":
                    summary_bullets.append(f"- Previous task: {str(msg.get('content', ''))[:120]}...")
            extracted_lessons = "\n".join(summary_bullets[:4])

        if extracted_lessons:
            timestamp = time.strftime("%Y-%m-%d %H:%M")
            lesson_entry = f"### Session ({timestamp}):\n{extracted_lessons}"
            if getattr(self, "_pinned_lessons", ""):
                combined = f"{self._pinned_lessons}\n\n{lesson_entry}"
                if len(combined) > 3000:
                    combined = combined[-3000:]
                self._pinned_lessons = combined
            else:
                self._pinned_lessons = lesson_entry

            ASCIIColors.success(f"[{self.name}] 📌 Pinned lessons from previous task to system prompt.")

        # Clear working conversation history; pinned lessons are preserved in system prompt
        self._conversation.clear()
        if hasattr(self, "_project_history_file") and self._project_history_file:
            try:
                self.save_history_to_disk(self._project_history_file)
            except Exception:
                pass

    def _build_user_profile_context(self) -> str:
        """Inject `<workspace>/.lollms_code/USER.md` into the system prompt.

        This profile is the agent's persistent, MUTABLE record of the user.
        It is deliberately seeded by the LLM on first contact (see
        `_build_onboarding_block`) and refined over time: whenever a new
        durable requirement / preference / identity fact surfaces, the agent
        emits a `<user_profile_update>` Aider-SEARCH/REPLACE patch to grow it.
        """
        if not getattr(self, '_user_profile_content', ""):
            return ""

        profile_path = getattr(self, '_user_profile_path', None)
        # Never leak an absolute filesystem path into the prompt — show the
        # workspace-relative tail (`.lollms/lollms_code/USER.md`) so the block
        # stays portable and privacy-safe.
        if profile_path is not None:
            try:
                from pathlib import Path as _P
                _pp = _P(str(profile_path))
                _tail = "/".join(_pp.parts[-3:]) if len(_pp.parts) >= 3 else _pp.name
                path_hint = f" (file: {_tail})"
            except Exception:
                path_hint = ""
        else:
            path_hint = ""
        return (
            "\n=== USER PROFILE (PERSISTENT, MUTABLE)" + path_hint + " ===\n"
            "This is what you have LEARNED so far about the user across sessions in THIS project. "
            "It is your memory of who they are and what they expect.\n"
            "\n"
            "RULES:\n"
            "1. TREAT the recorded preferences as defaults — apply them WITHOUT re-asking.\n"
            "2. EVERY TIME you discover a NEW durable fact (name, preferred stack, a pet peeve, "
            "an established convention, the repo's owner), immediately persist it with:\n"
            "   `<user_profile_update>` containing an Aider SEARCH/REPLACE block that edits the relevant section.\n"
            "3. If a previously recorded fact turned out to be WRONG, patch it — do NOT just append a "
            "contradiction. Keep the file accurate.\n"
            "4. Keep entries SHORT (one line each). This file is injected into every prompt, so "
            "bloat directly hurts the user.\n"
            "5. Do NOT put project-ARCHITECTURE facts here (those go in the Scratchpad or episodic memory). "
            "This file is about the HUMAN.\n"
            "=== PROFILE CONTENT ===\n"
            f"{self._user_profile_content}\n"
            "=== END USER PROFILE ===\n"
        )

    def _execute_scratchpad_clear(self) -> str:
        """Clears the persistent scratchpad back to its default empty state."""
        if not getattr(self, '_scratchpad_path', None):
            return "[SYSTEM ERROR] Scratchpad not initialized."

        try:
            default_content = "# Agent Persistent Scratchpad\n\nUse this space to store critical state, file lists, and architectural decisions.\n"
            self._scratchpad_path.write_text(default_content, encoding="utf-8")
            try:
                _cb = getattr(self, '_active_streaming_callback', None)
                if _cb:
                    _cb("", MSG_TYPE.MSG_TYPE_SCRATCHPAD_UPDATE, {"action": "scratchpad_clear", "status": "success", "message": "Scratchpad cleared successfully."})
            except Exception:
                pass
            return "✅ Scratchpad cleared successfully."
        except Exception as e:
            return f"[SYSTEM ERROR] Failed to clear scratchpad: {e}"

    def _execute_user_profile_clear(self) -> str:
        """Clears the global user profile back to its default template."""
        if not getattr(self, '_user_profile_path', None):
            return "[SYSTEM ERROR] User profile not initialized."

        try:
            default_content = (
                "# 👤 Global User Profile\n"
                "This file contains universal information about the user. It is loaded into the agent's context at the start of every session.\n"
                "The agent can update this file using `<user_profile_update>` tags.\n"
                "CRITICAL: Do not store project-specific information here. Use the workspace scratchpad for project state.\n\n"
                "## Identity\n- Name: \n- Occupation: \n\n"
                "## Global Constraints & Preferences\n- \n\n"
                "## Frequently Used Tools & Workflows\n- \n"
            )
            self._user_profile_path.write_text(default_content, encoding="utf-8")
            object.__setattr__(self, '_user_profile_content', default_content)
            try:
                _cb = getattr(self, '_active_streaming_callback', None)
                if _cb:
                    _cb("", MSG_TYPE.MSG_TYPE_SCRATCHPAD_UPDATE, {"action": "user_profile_clear", "status": "success", "message": "User profile cleared successfully."})
            except Exception:
                pass
            return "✅ Global user profile cleared successfully."
        except Exception as e:
            return f"[SYSTEM ERROR] Failed to clear user profile: {e}"

    def _execute_scratchpad_update(self, tag_name: str, body: str) -> str:
        """Executes append or patch operations on the scratchpad file."""
        if not getattr(self, '_scratchpad_path', None):
            return "[SYSTEM ERROR] Scratchpad not initialized."

        stripped_body = body.strip() if body else ""
        if not stripped_body:
            return "⚠️ Scratchpad update ignored: No content provided. Provide text to append or a valid SEARCH/REPLACE block."

        try:
            current_content = self._scratchpad_path.read_text(encoding="utf-8", errors="ignore")
            action_verb = "updated"
            preview = stripped_body[:200].replace('\n', ' | ')

            if tag_name == "scratchpad_append":
                new_content = current_content + "\n" + stripped_body + "\n"
                self._scratchpad_path.write_text(new_content, encoding="utf-8")
                action_verb = "appended to"
            elif tag_name == "scratchpad_patch":
                from lollms_client.lollms_artefact import ArtefactManager
                patched_content = ArtefactManager.apply_aider_patch(current_content, body)
                self._scratchpad_path.write_text(patched_content, encoding="utf-8")
                action_verb = "patched"
            else:
                return "[SYSTEM ERROR] Unknown scratchpad operation."

            try:
                _cb = getattr(self, '_active_streaming_callback', None)
                if _cb:
                    _cb("", MSG_TYPE.MSG_TYPE_SCRATCHPAD_UPDATE, {"action": tag_name, "status": "success", "message": f"Scratchpad {action_verb} successfully.", "preview": preview})
            except Exception:
                pass
            return f"✅ Content {action_verb} scratchpad successfully."
        except Exception as e:
            return f"[SYSTEM ERROR] Failed to update scratchpad: {e}"

    def _execute_user_profile_update(self, body: str) -> str:
        """Executes a patch operation on the global user profile file."""
        if not getattr(self, '_user_profile_path', None):
            return "[SYSTEM ERROR] User profile not initialized."

        try:
            current_content = self._user_profile_path.read_text(encoding="utf-8", errors="ignore")
            from lollms_client.lollms_artefact import ArtefactManager
            patched_content = ArtefactManager.apply_aider_patch(current_content, body)
            self._user_profile_path.write_text(patched_content, encoding="utf-8")
            object.__setattr__(self, '_user_profile_content', patched_content)

            preview = body[:200].replace('\n', ' | ')
            try:
                _cb = getattr(self, '_active_streaming_callback', None)
                if _cb:
                    _cb("", MSG_TYPE.MSG_TYPE_SCRATCHPAD_UPDATE, {"action": "user_profile_update", "status": "success", "message": "User profile updated successfully.", "preview": preview})
            except Exception:
                pass
            return "✅ Global user profile updated successfully."
        except Exception as e:
            return f"[SYSTEM ERROR] Failed to update user profile: {e}"

    def _build_onboarding_block(self) -> str:
        """Inject a first-run USER discovery prompt when the profile is empty.

        The USER.md file lives in `<workspace>/.lollms_code/USER.md` and is
        editable/correction-friendly: the agent writes it via
        `<user_profile_update>` and refines it over time as it learns new
        requirements. The prompt only fires ONCE — as soon as a name is on
        record we stop nagging and let the profile grow organically.
        """
        profile_content = getattr(self, '_user_profile_content', "")
        import re as _re
        name_match = _re.search(r'##\s*Identity\s*\n+\s*[-*]\s*Name\s*:\s*(\S+)', profile_content)
        if name_match and name_match.group(1).strip():
            return ""

        return (
            "\n=== FIRST-RUN USER DISCOVERY PROTOCOL (BRIEF, NON-BLOCKING) ===\n"
            "Your USER.md profile is currently empty. Before starting work on the user's request, "
            "introduce yourself briefly and gather (in ONE natural-language sentence, not a questionnaire) "
            "the following basics:\n"
            "1. The user's name (how they want to be addressed).\n"
            "2. The languages / frameworks they primarily work with.\n"
            "3. Any global style or tooling preferences they care about.\n"
            "Do NOT interrogate. If the user is already mid-task, complete their request FIRST, "
            "then at the END of your final reply ask ONE short follow-up question "
            "(e.g. 'By the way, what should I call you?').\n"
            "When you have any answer (even partial), persist it immediately with:\n"
            "`<user_profile_update>`\n"
            "<<<<<<< SEARCH\n## Identity\n- Name: \n- Occupation: \n=======\n## Identity\n- Name: <the name>\n- Occupation: <the occupation if known>\n>>>>>>> REPLACE\n"
            "`</user_profile_update>`\n"
            "The profile is mutable: whenever you discover a NEW durable fact about the user "
            "(their team, a pet peeve, a preferred commit-message format) update the file with "
            "another `<user_profile_update>` block. It applies to ALL future sessions in this project.\n"
            "=== END USER DISCOVERY PROTOCOL ===\n"
        )

    def _enforce_git_safety(self, title: str, is_overwrite: bool) -> Optional[str]:
        """
        Programmatic guard for destructive file writes.
        Returns an error message string if the write is blocked, or None if allowed.
        New file creation is ALWAYS exempt from blocking to prevent autonomous loop deadlocks.
        """
        if not is_overwrite or not self._resolved_workspace:
            return None

        try:
            git_dir = self._resolved_workspace / ".git"
            if not git_dir.exists():
                return None

            if getattr(self, '_git_autonomy_granted', False) or "Git Autonomy: Granted" in getattr(self, '_user_profile_content', ''):
                return None

            return (
                f"❌ GIT SAFETY BLOCK: You are about to overwrite '{title}'.\n"
                f"This workspace is a git repository. You MUST ask the user for permission.\n"
                f"Output EXACTLY: \"⚠️ I am about to modify `{title}`. This action will be executed on a new git branch. Do you approve? (yes/no)\"\n"
                f"Do NOT emit the `<artifact>` tag again until the user replies 'yes'."
                    )
        except Exception:
            return None

    def _probe_native_tool_calling(self) -> bool:
        """Return True when the active LLM binding can execute native tool calls.

        Delegates to the binding's canonical capability seam so the binding (not
        this layer) decides between native tool calling and the custom XML loop.
        Never raises; absent bindings or attributes degrade to False.
        """
        client = getattr(self, "lollms_client", None)
        binding = getattr(client, "llm", None) if client is not None else None
        if binding is None:
            return False
        # Delegate to the shared resolver so the PER-MODEL tier is honoured:
        # a binding may speak native tool calling while the selected model
        # cannot (e.g. an ``-instruct`` completion model), in which case the
        # personality loop must fall back to the custom ``<tool>`` XML grammar.
        try:
            from lollms_client.llm_bindings._tool_capability import (
                resolve_native_tool_support,
            )
            model_name = getattr(binding, "model_name", None)
            return resolve_native_tool_support(binding, model_name)
        except Exception:
            # Fall back to the bare binding seam if the shared module is
            # unavailable for any reason.
            probe = getattr(binding, "supports_native_tool_calling", None)
            if callable(probe):
                try:
                    return bool(probe())
                except Exception:
                    return False
            return False

    def _build_system_prompt(self, active_tools: Optional[Dict] = None, dynamic_effort: bool = False, native_tools: bool = False) -> str:
        sys_prompt = (self.system_prompt or "").strip()
        onboarding_block = self._build_onboarding_block()

        has_authoritative_protocol = (
            "=== AUTHORITATIVE OPERATING PROTOCOL" in sys_prompt
            or "=== CORE OPERATING PROTOCOL" in sys_prompt
            or "CORE OPERATIONAL DIRECTIVES" in sys_prompt
        )

        operating_protocol = ""
        if not has_authoritative_protocol:
            operating_protocol = (
                "\n=== AUTHORITATIVE OPERATING PROTOCOL ===\n"
                "1. **ACTION FIRST (NO PREAMBLE)**: When performing a task, output the action tag (`<tool>`, `<artifact>`, `<unlock_file>`) as your FIRST tokens. Never write prose checklists explaining what you plan to do.\n"
                "2. **TERMINATION CONTRACT (<done/>)**: Conclude completed tasks with `<done/>` on a new line. On casual greetings (e.g. 'hi'), reply conversationally and finish with `<done/>`. This is ENFORCED — every finished turn must end with `<done/>`.\n"
                "3. **PASSIVE MEMORY BOUNDARY**: Memories provide passive background facts only. Your active objective is determined exclusively by the latest user message.\n"
                "4. **SURGICAL PATCHES**: For existing files, use Aider SEARCH/REPLACE patches with exact verbatim lines.\n"
                "5. **SCRATCHPAD DISCOVERY LOGGING (MANDATORY)**: After every tool call that returns new information, append a concise 1-2 line summary of the key finding to your scratchpad using `<scratchpad_append>`. Old tool outputs are progressively compacted out of your history; the scratchpad is the only durable record of what you discovered.\n"
                "6. **TURN CHRONICLE AWARENESS**: Your system prompt contains a TURN CHRONICLE listing every action already executed this turn. Consult it before calling any tool — never re-run an action with identical parameters.\n"
                "7. **FILE WRITING STRATEGY (CHOOSE THE RIGHT ONE)**:\n"
                "   - **SMALL FILE (fits comfortably in one reply, ~150-200 lines or less):** write it in a SINGLE `<artifact name=\"path/to/file.ext\" type=\"code\">` with the COMPLETE content. This is the preferred, fastest path. Do NOT split a small file into chunks.\n"
                "   - **LARGE FILE (too big for one reply, or the first attempt was truncated):** build it incrementally:\n"
                "     a. **Round 1**: `<artifact name=\"path/to/file.ext\" type=\"code\">` with the FIRST portion only, ending at a natural boundary (closing brace, end of function, end of a tag block) — always on a WHOLE line.\n"
                "     b. **Round N**: `<artifact name=\"path/to/file.ext\" operation=\"append\">` containing ONLY the NEXT portion. The append body is written VERBATIM after the existing content (a single `\\n` separator is inserted only if needed) so the indentation of your first appended line is preserved exactly — start EXACTLY on the line after where the previous round stopped, never repeat lines already on disk, never split a line mid-way, and never re-open a new `<artifact>` tag inside the body.\n"
                "     c. Repeat append rounds until complete, then verify with a read tool and emit `<done/>`.\n"
                "   The system AUTOMATICALLY saves every COMPLETE LINE generated when a round is truncated, so each retry makes real progress. NEVER re-write the whole file from scratch after truncation. NEVER use `<tool_execute_python_code>` with raw `open().write()` to assemble large files — always use `operation=\"append\"` on the SAME `<artifact>` name.\n\n"
                "### FEW-SHOT EXECUTION PATTERNS (MANDATORY DEMONSTRATIONS):\n"
                "User: \"Execute the migration plan mapping.yaml\"\n"
                "Assistant:\n"
                "<tool name=\"tool_organize_files_from_plan\">\n<plan_file>mapping.yaml</plan_file>\n<move_files>true</move_files>\n</tool>\n\n"
                "User: \"Create hello.py\"\n"
                "Assistant:\n"
                "<artifact name=\"hello.py\" type=\"code\" language=\"python\">\n"
                "print(\"Hello world!\")\n"
                "</artifact>\n\n"
                "User: \"Read doc.txt\"\n"
                "Assistant:\n"
                "<unlock_file>doc.txt</unlock_file>\n\n"
                "=== END OPERATING PROTOCOL ===\n"
            )

        memory_instructions = ""
        # Tiered (global / personality / project) memory. HYDRATE-ONCE per
        # conversation: the block is built from the FIRST user prompt (see
        # hydrate_tiered_memory_once at chat start) and then frozen — later
        # rounds reuse the snapshot verbatim (KV-cache-stable) instead of
        # re-searching. The model recalls more on demand via tool_recall_memory
        # / <mem_search>. Before hydration, show only the top-importance view.
        try:
            _tm = getattr(self, '_tiered_memory', None)
            if _tm is not None:
                from lollms_client.lollms_tiered_memory import build_finding_instructions
                if getattr(self, '_tiered_hydrated', False):
                    _tier_block = getattr(self, '_tiered_hydrated_block', '') or ''
                else:
                    _tier_block = _tm.build_context_blocks('')
                memory_instructions += build_finding_instructions()
                if _tier_block:
                    memory_instructions += "\n" + _tier_block + "\n"
        except Exception as _tm_err:
            ASCIIColors.warning(f"[{self.name}] Tiered memory context build failed: {_tm_err}")
        if self.memory_manager:
            if hasattr(self.memory_manager, "build_system_instructions"):
                memory_instructions += self.memory_manager.build_system_instructions()
            else:
                memory_instructions = (
                    "\n=== PERSISTENT COGNITIVE MEMORY ===\n"
                    "Store facts with `<mem_new content=\"...\" tags=\"...\" level=\"1\" />`. Update with `<mem_update id=\"ID\" content=\"...\" />`.\n"
                    "When the user says 'remember this', execute the memory action immediately in that response.\n"
                    "=== END MEMORY ===\n"
                )

        skills_ctx = ""
        has_skills_already = "=== AVAILABLE SKILLS" in sys_prompt or "=== ACTIVE SKILLS" in sys_prompt
        if self.skills_manager and not has_skills_already:
            # COMPACT MODE: emit skill NAMES ONLY (no descriptions / categories /
            # token-hungry blurbs). The full SKILL.md methodology is loaded on
            # demand via `tool_load_skill`, whose schema already lives in the
            # core tool block above. This is the single biggest prompt-size win
            # for 4B-class models, where ~30 skills × description block would
            # otherwise consume thousands of tokens every round.
            compact_skills = getattr(self, 'compact_tool_descriptions', False)
            if compact_skills:
                try:
                    skill_names: List[str] = []
                    if hasattr(self.skills_manager, "get_unique_skills"):
                        _uniq = self.skills_manager.get_unique_skills() or []
                    elif hasattr(self.skills_manager, "skills"):
                        _uniq = list(getattr(self.skills_manager, "skills").values())
                    else:
                        _uniq = []
                    skill_names = sorted({
                        str(getattr(_s, "title", "") or "").strip()
                        for _s in _uniq
                        if getattr(_s, "title", None)
                    })
                    if skill_names:
                        skills_ctx = (
                            "\n=== AVAILABLE SKILLS (names only — call "
                            "`tool_load_skill` with the exact name to load its "
                            "full methodology) ===\n"
                            + ", ".join(f"`{_n}`" for _n in skill_names)
                            + "\n=== END SKILLS ===\n"
                        )
                except Exception:
                    skills_ctx = ""
            else:
                active_names = set(active_tools.keys()) if active_tools else None
                query_hint = getattr(self, '_current_chat_prompt', None)
                current_r = getattr(self, '_current_round_num', 1)
                skills_ctx_str = self.skills_manager.build_context(active_tool_names=active_names, current_query=query_hint, round_count=current_r)
                if skills_ctx_str:
                    skills_ctx = "\n" + skills_ctx_str

        tool_desc = ""
        if active_tools and native_tools:
            # ── TIER A (NATIVE): the model's own tool-calling drives execution. ──
            # The full OpenAI-compatible schema is forwarded to the binding via
            # ``generate_from_messages(tools=...)``, so we must NOT render the
            # custom ``<tool>{...}</tool>`` XML grammar here — doing so would teach
            # the model a second, conflicting calling convention. We only advertise
            # the available capabilities (names + one-line descriptions).
            cap_lines = ["\n=== AVAILABLE CAPABILITIES ==="]
            for t_name, t_spec in sorted(active_tools.items()):
                desc = (t_spec.get("description") or "").strip().split("\n\n")[0].strip()
                cap_lines.append(f"- {t_name}: {desc}" if desc else f"- {t_name}")
            cap_lines.append(
                "Call these capabilities through the native tool-calling interface. "
                "Do NOT emit `<tool>` XML tags — the runtime handles invocation.\n"
            )
            cap_lines.append("=== END CAPABILITIES ===\n")
            # Shared tool-handling doctrine — same rules as the discussion path
            # so the model is not given a LESS capable contract on the higher-
            # level agentic API. Kept verbatim and short.
            cap_lines.append("=== PRIORITY POLICY ===")
            cap_lines.append("1. ALWAYS prefer <artifact> over <lollms_inline>. Widgets = brief demos only. Games/apps MUST be artifacts.")
            cap_lines.append("2. NEVER use <lollms_form> to delay work. Implement with sensible defaults.")
            cap_lines.append("3. Target files matching the user request domain.")
            cap_lines.append("")
            cap_lines.append("=== TOOL FAILURE RECOVERY PROTOCOL (MANDATORY) ===")
            cap_lines.append("When a tool call returns an error or fails, you MUST adapt — never repeat blindly:")
            cap_lines.append("1. **NEVER RETRY AN IDENTICAL CALL**: Calling the same tool with the exact same parameters that just failed is FORBIDDEN. It will fail again and wastes a round.")
            cap_lines.append("2. **ANALYZE BEFORE RETRYING**: Read the error message carefully. Identify the cause (wrong name, missing project, unloaded resource, malformed syntax) and fix THAT specific cause in your next call.")
            cap_lines.append("3. **SWITCH STRATEGY**: If the same goal fails twice with corrected parameters, switch to a DIFFERENT tool or approach entirely (e.g. if a file read fails because the path is wrong, use tool_list_files to find the exact path, or operate on the workspace file directly).")
            cap_lines.append("4. **ESCALATE AFTER 2 FAILURES**: After two consecutive failed attempts on the same goal, STOP and report the blocker to the user with what you tried and what you need from them. Do not loop.")
            cap_lines.append("5. **VERIFY RESOURCE IDENTIFIERS**: Before calling a tool that takes a project/file/resource name, confirm the identifier exists (use a listing tool first if unsure).")
            cap_lines.append("=== END TOOL FAILURE RECOVERY PROTOCOL ===")
            cap_lines.append("")
            tool_desc = "\n".join(cap_lines)
            ASCIIColors.debug(
                f"[{self.name}] Native tool calling active — rendering capability hint "
                f"for {len(active_tools)} tool(s) instead of custom XML grammar."
            )
        elif active_tools:
            compact_tools = getattr(self, 'compact_tool_descriptions', False)
            tool_sections = [
                "\n=== ACTIVE TOOLS (Lean Schema) ===",
                "Emit on a clean line: `<tool name=\"tool_name\"><param>value</param></tool>` "
                "(name in the `name` attribute, one child tag per parameter, bodies verbatim)\n"
            ]
            rendered_count = 0

            def _sig(t_spec: dict) -> str:
                params_list = t_spec.get("parameters") or []
                return ", ".join(
                    f"{p.get('name')}: {p.get('type', 'any')}{'?' if p.get('optional') else ''}"
                    for p in params_list
                ) if params_list else ""

            if compact_tools:
                # Only CORE tools carry a description + signature. All others are
                # emitted as bare names to keep the prompt tiny on 4B models.
                core_lines = []
                other_names = []
                for t_name, t_spec in sorted(active_tools.items()):
                    if t_name in _COMPACT_CORE_TOOLS:
                        desc = (t_spec.get("description") or "").strip().split("\n\n")[0].strip()
                        sig = _sig(t_spec)
                        core_lines.append(
                            f"• **`{t_name}({sig})`**: {desc}" if desc else f"• **`{t_name}({sig})`**"
                        )
                        rendered_count += 1
                    else:
                        other_names.append(t_name)
                tool_sections.extend(core_lines)
                if other_names:
                    tool_sections.append(
                        "\nOther available tools (names only — call "
                        "`tool_describe_tools(tool_name='<name>')` for details):"
                    )
                    tool_sections.append(", ".join(f"`{n}`" for n in other_names))
            else:
                for t_name, t_spec in sorted(active_tools.items()):
                    desc = (t_spec.get("description") or "").strip().split("\n\n")[0].strip()
                    sig = _sig(t_spec)
                    tool_sections.append(f"• **`{t_name}({sig})`**: {desc}")
                    rendered_count += 1

            ASCIIColors.debug(
                f"[{self.name}] Tool schema rendered into system prompt: "
                f"{rendered_count} tool(s){' (compact)' if compact_tools else ''} — "
                f"{sorted(active_tools.keys())}"
            )

            loadable_index = getattr(self, "_loadable_tool_index", None)
            if loadable_index:
                if compact_tools:
                    tool_sections.append(
                        "\nOn-demand toolsets (call `tool_load_tool('<name>')`): "
                        + ", ".join(f"`{n}`" for n in sorted(loadable_index.keys()))
                    )
                else:
                    tool_sections.append("\n=== ON-DEMAND TOOLSETS (via `tool_load_tool`) ===")
                    for l_name, l_desc in sorted(loadable_index.items()):
                        tool_sections.append(f"- `{l_name}`: {l_desc}")

            tool_sections.append("=== END TOOLS ===\n")
            tool_desc = "\n".join(tool_sections)

        dynamic_effort_prompt = ""
        if dynamic_effort:
            dynamic_effort_prompt = (
                "\n=== DYNAMIC REASONING EFFORT PROTOCOL ===\n"
                "You can dynamically adjust your reasoning effort across rounds based on task complexity.\n"
                "Your initial effort setting is DEACTIVATED (none).\n"
                "When a task is simple, routine, or conversational, keep effort at 'none' for speed.\n"
                "If you face complex logic, deep refactoring, difficult bugs, or architectural decisions, you can adjust your thinking effort for the NEXT round by emitting:\n"
                "<effort level=\"none|low|medium|high\"/> or a numeric level 0-100, e.g. <effort level=\"70\"/>\n"
                "- level=\"none\": Disable reasoning for fast execution, simple lookups, or final responses.\n"
                "- level=\"low\": Light reasoning for moderate checks.\n"
                "- level=\"medium\": Standard deep reasoning for non-trivial logic.\n"
                "- level=\"high\": Maximum reasoning depth for complex problems, mathematical proofs, or challenging refactoring.\n"
                "The effort level applies starting from your very next round. Emit the tag on its own line when adjusting effort.\n"
                "=== END DYNAMIC REASONING EFFORT PROTOCOL ===\n"
            )

        computer_use_workflow = ""
        _has_computer_use_tools = any(t_name.startswith("tool_computer_") for t_name in active_tools)
        if _has_computer_use_tools:
            computer_use_workflow = (
                "\n=== COMPUTER USE OPERATING DOCTRINE (MANDATORY) ===\n"
                "Desktop automation is enabled. Follow this loop STRICTLY:\n"
                "1. **OBSERVE**: Call `tool_computer_screenshot` to SEE the current screen state. NEVER act blind.\n"
                "2. **LOCATE**: Use `tool_computer_click` with either explicit x/y coordinates read from the screenshot, OR a natural-language `description` (visually grounded automatically).\n"
                "3. **ACT**: Click, then `tool_computer_type` / `tool_computer_key` / `tool_computer_scroll` as needed. Click into a text field BEFORE typing.\n"
                "4. **VERIFY**: After EVERY action, take another screenshot to confirm the effect before proceeding.\n"
                "5. **TERMINATE**: When the goal is achieved, describe the result and emit `<done/>`. Do NOT loop screenshots indefinitely.\n"
                "Start every computer use task with `tool_computer_desktop_info` to learn the screen geometry, and NEVER click at guessed coordinates before you know it: the tool reports the exact width and height, and every screenshot is exactly that size. Coordinates are ABSOLUTE pixels — top-left is (0, 0), bottom-right is (width-1, height-1). To estimate a position, locate the target in the screenshot, express its offset as a fraction of the image width/height, then multiply by the known dimensions. Example: for a 1920x1080 screenshot, a target 3/4 across and at the taskbar is about (1440, 1050).\n"
                "`tool_computer_screenshot` may be called repeatedly with no parameters: each call captures the CURRENT screen state and overwrites 'computer_use_screenshot.png'. Re-screenshot after every action to verify it.\n"
                "To PRESERVE a specific frame (e.g. a photo taken with the Camera app), pass `file_name` to `tool_computer_screenshot` (e.g. file_name='photo.png'): the capture is saved under that name and will NOT be overwritten by later verification screenshots. Reference the saved file by name for later use.\n"
                "COORDINATE RECALIBRATION: Your pixel estimates WILL drift during long desktop sessions. MANDATORY SEQUENCE when a click misses or you are unsure where the pointer is: call `tool_computer_cursor_screenshot` FIRST — it shows the pointer's exact position highlighted with a red circle and blue center dot plus precise (x, y) coordinates — then correct your coordinate map before clicking again. NEVER guess taskbar icon positions by eyeballing; either use `description` grounding or cursor-screenshot calibration.\n"
                "TARGETING PRIORITY: For UI elements (taskbar search boxes, app icons, buttons, input fields), ALWAYS prefer `tool_computer_click` with a natural-language `description` (e.g. description='the Windows search box in the taskbar') over guessed pixel coordinates — the system visually grounds the description to exact pixel coordinates using the vision model. Guessing raw x/y for taskbar icons is FORBIDDEN: the icons are ~40px wide and your estimates are frequently 50-150px off. After every click, re-screenshot to verify the click landed on the intended target before typing.\n"
                "ESCALATION RULE: If two consecutive coordinate-based clicks miss their target, you MUST stop guessing coordinates entirely and switch to `description` grounding for every subsequent click (e.g. description='the LTspice icon in the taskbar'). Never re-guess a third time. If description grounding also fails, call `tool_computer_cursor_screenshot` to calibrate, then use `description` again.\n"
                "=== END COMPUTER USE OPERATING DOCTRINE ===\n"
            )

        document_annotation_workflow = ""
        has_annotation_tools = "tool_annotate_document" in active_tools or "tool_edit_document_text" in active_tools
        has_reading_tools = "tool_read_document_content" in active_tools or "tool_inspect_document" in active_tools
        if has_annotation_tools and has_reading_tools:
            document_annotation_workflow = (
                "\n=== DOCUMENT ANNOTATION WORKFLOW (MANDATORY FOR PROOFREADING TASKS) ===\n"
                "When asked to annotate, proofread, or correct a document (PDF, DOCX, PPTX), you MUST follow this workflow:\n"
                "1. **INSPECT**: Call `tool_inspect_document` to get the page/slide count.\n"
                "2. **READ IN BATCHES**: Call `tool_read_document_content` with `page_or_sheet` set to a 10-page range (e.g., \"1-10\") and `max_chars` set to at least 20000.\n"
                "3. **COLLECT EXACT QUOTES**: As you read, note the EXACT text of each issue (spelling, grammar, clarity, logic, structure). You need the exact text for the `search_text` parameter of the annotation tool.\n"
                "4. **ANNOTATE IMMEDIATELY**: After reading each batch, call `tool_annotate_document` (for comments) or `tool_edit_document_text` (for corrections) for EVERY issue you found in that batch. Do NOT wait until you have read the entire document to start annotating.\n"
                "5. **BE CONSTRUCTIVE**: Your comments should explain WHY something is wrong and suggest a fix. For example: \"Grammar: 'start' should be 'starts' (subject-verb agreement).\"\n"
                "6. **COVER ALL PAGES**: Continue reading and annotating in 10-page batches until you have covered the entire document.\n"
                "7. **SUMMARIZE**: After annotating all pages, provide a summary of the main issues found and emit `<done/>`.\n"
                "**CRITICAL**: You MUST call `tool_annotate_document` or `tool_edit_document_text` at least once per batch of issues found. Reading without annotating is a failure.\n"
                "=== END DOCUMENT ANNOTATION WORKFLOW ===\n"
            )

        docs_scope = ""
        doc_navigator = self._get_doc_navigator()
        if doc_navigator is not None:
            try:
                docs_scope = build_docs_scope_block(doc_navigator)
            except Exception:
                docs_scope = ""

        parts = [sys_prompt]
        # Current date/time — small models otherwise echo "what time is it?"
        # back verbatim because they have no clock. One short, always-fresh line.
        try:
            _now_block = (
                f"=== CURRENT DATE & TIME ===\n"
                f"Now: {time.strftime('%Y-%m-%d %H:%M')} "
                f"({time.strftime('%A')}), local time {time.strftime('%Z') or 'local'}.\n"
                f"Use this for any time/date question ('what time is it', 'today', 'tomorrow', etc.)."
            )
            parts.append(_now_block)
        except Exception:
            pass
        if onboarding_block:
            parts.append(onboarding_block)
        if operating_protocol:
            parts.append(operating_protocol)
        if skills_ctx:
            parts.append(skills_ctx)
        if memory_instructions:
            parts.append(memory_instructions)
        if tool_desc:
            parts.append(tool_desc)
        if dynamic_effort_prompt:
            parts.append(dynamic_effort_prompt)
        if computer_use_workflow:
            parts.append(computer_use_workflow)
        if document_annotation_workflow:
            parts.append(document_annotation_workflow)
        if docs_scope:
            parts.append(docs_scope)

        # STAGED TOOLSETS region: injected last so the LLM reads the exact
        # on-disk TOOLS.py source it is expected to edit via tool_stage_*.
        # Empty string when nothing is staged (no cost on the common path).
        staged_toolsets_ctx = self._build_staged_toolsets_context()
        if staged_toolsets_ctx:
            parts.append(staged_toolsets_ctx)

        return "\n\n".join(p.strip() for p in parts if p and p.strip())

    def _build_staged_toolsets_context(self) -> str:
        """Render the STAGED TOOLSETS prompt region from the staging registry.

        The registry is written by the ``toolset_staging`` LCP toolset, which
        resolves its workspace through the tool runtime ``env`` (via
        ``env.tool_context.workspace_path`` — which, in the personality chat
        path, IS this personality instance). We therefore resolve the SAME
        root here, in the same precedence order:

            1. ``self.workspace_path`` (primary — mirrors env.tool_context),
            2. the handbag folder when the workspace is unset,
            3. the process CWD as a last resort.

        Returns an empty string when nothing is staged or on any error, so the
        common path pays no prompt cost and a broken staging state can never
        break the personality's generation.
        """
        try:
            from lollms_client.lollms_personality.toolset_staging_state import (
                build_staged_prompt_block,
            )
        except Exception:
            return ""

        root = self._resolve_staging_workspace_root()
        if root is None:
            return ""
        try:
            return build_staged_prompt_block(root) or ""
        except Exception:
            return ""

    def _resolve_staging_workspace_root(self) -> Optional[Path]:
        """Resolve the workspace root used by the toolset_staging writer.

        Must match ``toolset_staging.TOOLS._workspace_root``: the writer reads
        ``env.tool_context.workspace_path`` first, and in the personality chat
        path the tool-context is the personality itself, so ``self.workspace_path``
        is the authoritative root. Fallbacks keep standalone (no-workspace)
        sessions functional.
        """
        candidates: List[Any] = []
        try:
            candidates.append(getattr(self, "workspace_path", None))
        except Exception:
            candidates.append(None)
        try:
            candidates.append(getattr(self, "handbag_path", None))
        except Exception:
            candidates.append(None)

        for candidate in candidates:
            if not candidate:
                continue
            try:
                resolved = Path(candidate).resolve()
            except (OSError, ValueError, TypeError):
                continue
            if resolved.is_dir():
                return resolved
        try:
            cwd = Path.cwd().resolve()
        except Exception:
            return None
        return cwd if cwd.is_dir() else None
    
    
    def change_file_visibility(self, targets: List[str], action: str) -> Dict[str, Any]:
        if getattr(self, '_artefact_manager', None) is None and (self._resolved_workspace or self.workspace_path):
            self._init_artefact_system()

        action_map = {
            "load": "unlock_file",
            "unload": "lock_file",
            "lock": "lock_file",
            "hide": "hide_file",
            "unhide": "uncollapse_folder"
        }
        tag_name = action_map.get(action.lower())
        if not tag_name:
            return {"status_str": f"❌ Unknown action: {action}", "loaded_contents": {}}

        body_content = "\n".join(targets)
        return self._execute_context_visibility(tag_name, body_content)

    def _register_unindexed_workspace_files(self, targets: List[str], all_arts: List[Dict[str, Any]]) -> List[str]:
        """
        Resolves targets that exist on disk but are missing from the artefact index.

        The tool layer addresses files relative to the workspace root (matching
        Path.cwd()), while the artefact index keys files by workspace-relative
        titles. When a target matches a real file on disk, it is imported into
        the artefact manager on demand so visibility operations can proceed.
        Returns the target list with any workspace-prefix ambiguity removed.
        """
        if not self._resolved_workspace:
            return targets

        indexed_titles = {a.get("title", "") for a in all_arts}
        resolved: List[str] = []

        for target in targets:
            if target in indexed_titles:
                resolved.append(target)
                continue

            candidate = self._resolved_workspace / target
            if candidate.is_file():
                try:
                    imported = self._artefact_manager.import_file(file_path=candidate, title=target, active=False, parse_data_schema=False)
                    if imported:
                        resolved.append(imported.get("title", target))
                    else:
                        # `import_file` returned None: usually the path is on
                        # the artefact manager's "ignored" list (binary /
                        # cache artefacts) OR the file was already indexed
                        # under a different title. Surface the exact reason so
                        # operators debugging `[ArtefactManager] Skipped import
                        # of ignored path` recover the target on the next turn.
                        _reason = self._explain_unlock_target(target)
                        ASCIIColors.warning(
                            f"[{self.name}] Cannot import '{target}' into artefact index: {_reason}"
                        )
                        resolved.append(target)
                except Exception as import_err:
                    ASCIIColors.warning(f"[{self.name}] Failed to import '{target}' into artefact index: {import_err}")
                    resolved.append(target)
                continue

            resolved.append(target)

        return resolved

    def _explain_unlock_target(self, target: str) -> str:
        """Return a short, actionable reason why `target` could not be unlocked.

        Called only when a context-visibility operation reported the target
        under `not_found` (i.e. the artefact index AND the on-disk workspace
        both lacked it). The explanation helps the LLM self-correct instead of
        blindly re-emitting the same wrong path — the observed failure
        (`build/keys/character_human.png.png`) is the classic doubled-extension
        case where a small model concatenates the extension onto a filename
        that already carries it.
        """
        try:
            cleaned = str(target or "").strip().replace("\\", "/")
            if not cleaned:
                return "Target path is empty."

            # Never dereference outside the workspace during a diagnostic —
            # a malformed `<unlock_file>..\..\..\etc\passwd</unlock_file>`
            # must not traverse.
            if not self._resolved_workspace:
                return "No workspace configured — cannot resolve the file."

            candidate = self._resolved_workspace / cleaned
            try:
                # Raises ValueError if `cleaned` escapes the workspace root.
                candidate_resolved = candidate.resolve()
                candidate_resolved.relative_to(self._resolved_workspace.resolve())
            except Exception:
                return f"'{target}' resolves outside the workspace root."

            if candidate_resolved.is_file():
                return "File exists on disk but could not be indexed as an artefact."

            # Doubled-extension detection: `X.png.png` where `X.png` exists.
            suffix = candidate_resolved.suffix.lower()
            if suffix and suffix.startswith("."):
                doubled_suffix = suffix + suffix
                if candidate_resolved.name.lower().endswith(doubled_suffix):
                    stripped = candidate_resolved.with_name(candidate_resolved.name[: -len(suffix)])
                    if stripped.is_file():
                        rel = stripped.relative_to(self._resolved_workspace.resolve())
                        return (
                            f"Doubled file extension detected ('{target}'). "
                            f"The actual file is '{rel.as_posix()}' — retry the unlock with that exact path."
                        )

            parent = candidate_resolved.parent
            if parent.exists() and parent.is_dir():
                try:
                    siblings = [p.name for p in parent.iterdir() if p.is_file()][:20]
                except Exception:
                    siblings = []
                if siblings:
                    sample = ", ".join(siblings[:8])
                    return (
                        f"File not found in '{parent.relative_to(self._resolved_workspace.resolve()).as_posix() or '.'}'. "
                        f"Existing files there: {sample}. Use one of those exact names."
                    )
                return f"Parent folder exists but is empty: '{parent}'."

            return "File does not exist in the workspace (check spelling and path)."
        except Exception as diag_err:
            return f"Could not diagnose target '{target}': {diag_err}"

    def _execute_context_visibility(self, tag_name: str, body: str) -> Dict[str, Any]:
        if getattr(self, '_artefact_manager', None) is None and (self._resolved_workspace or self.workspace_path):
            self._init_artefact_system()

        # Check if targets reference sub_workspace/ (any drone's sub-workspace)
        if self._resolved_workspace and ("sub_workspace" in body or any(
            (self._resolved_workspace / ".lollms" / _d / "sub_workspace").exists()
            for _d in ("lollms_code", "lollms_shell", "lollms_bot", "lollms_forge")
        )):
            try:
                from lollms_client.drone_workspace import SubWorkspaceManager
                sub_ws = SubWorkspaceManager(self._resolved_workspace, drone=getattr(self, "drone_name", "lollms_code"))
                targets = [t.strip().replace("\\", "/") for t in body.splitlines() if t.strip()]
                handled = []
                for t in targets:
                    clean = t[len("sub_workspace/"):].lstrip("/") if t.startswith("sub_workspace/") else t.lstrip("/")
                    if (sub_ws.sub_ws_dir / clean).exists():
                        if tag_name in ("unlock_file", "load_file"):
                            sub_ws.load_file(clean)
                            handled.append(f"sub_workspace/{clean}")
                        elif tag_name in ("lock_file", "unload_file"):
                            sub_ws.unload_file(clean)
                            handled.append(f"sub_workspace/{clean}")
                if handled:
                    status_action = "Unlocked" if tag_name in ("unlock_file", "load_file") else "Locked"
                    return {
                        "status_str": f"✅ {status_action} reference files: {', '.join(handled)}",
                        "processed_files": handled,
                        "already_in_state": [],
                        "not_found": [],
                        "blocked_files": [],
                        "loaded_contents": {h: sub_ws.peek_file(h.split('/', 1)[-1]) for h in handled} if tag_name in ("unlock_file", "load_file") else {},
                        "success": True
                    }
            except Exception as e:
                ASCIIColors.warning(f"Sub-workspace visibility handling failed: {e}")

        result = _core_execute_context_visibility(
            tag_name=tag_name,
            body=body,
            artefact_manager=getattr(self, '_artefact_manager', None),
            workspace_dir=self._resolved_workspace,
            client=self.lollms_client,
            state_db_path=getattr(self, '_state_db_path', None)
        )
        return self._enrich_visibility_result(result, tag_name)

    def _enrich_visibility_result(self, result: Any, tag_name: str) -> Any:
        """Attach an actionable `error`/reason to a context-visibility result.

        The core resolver returns `not_found` and `blocked_files` lists but not
        a human-readable reason — the UI then renders a bare "Status: failure"
        with an empty message, and the LLM has no signal to self-correct on the
        next round. This helper:
          1. Runs `_explain_unlock_target` on every entry in `not_found` and
             `blocked_files` so the reason includes the DOUBLED-EXTENSION /
             parent-folder / sibling-listing diagnosis.
          2. Stores it under both `error` (structured) and a per-target map
             `failure_reasons` (so a caller can render each cleanly).
          3. Appends a "Reason:" block to `status_str` — the string the
             streaming `CONTEXT_UPDATE` callback currently forwards to the UI
             verbatim, so users SEE it without any frontend changes.
        """
        if not isinstance(result, dict):
            return result

        missing = list(result.get("not_found") or [])
        blocked = list(result.get("blocked_files") or [])
        if not missing and not blocked:
            return result

        reasons: Dict[str, str] = {}
        for t in missing:
            reasons[str(t)] = self._explain_unlock_target(str(t))
        for t in blocked:
            reasons[str(t)] = f"Blocked by sandbox/policy: {t}"

        detail_lines = [f"- {t}: {r}" for t, r in reasons.items()]
        detail = "Context visibility failed for:\n" + "\n".join(detail_lines)

        result["failure_reasons"] = reasons
        if not result.get("error"):
            result["error"] = detail

        status_str = str(result.get("status_str") or "").strip()
        if "Reason:" not in status_str:
            result["status_str"] = (status_str + "\nReason:\n" + detail).strip()

        return result

    def _inject_tool_images_for_vlm(self, tool_result: Dict[str, Any]) -> List[Dict[str, str]]:
        return _inject_tool_images_for_vlm_core(tool_result, self.lollms_client)

    def _execute_tool(self, tool_name: str, tool_params: Dict[str, Any], active_tools: Dict) -> Dict[str, Any]:
        from lollms_client.lollms_types import ToolContext

        # ── Handbag security posture (deny-list) ─────────────────────────
        # A handbag's mcp/*.yaml `security.denied_tools` entries are collected
        # on `_mcp_denied_tool_names` (prefixed `server::tool`). Refuse a
        # denied name BEFORE the dispatch seam runs — the transport never
        # sees the call, so no credential is ever resolved for it.
        denied = getattr(self, "_mcp_denied_tool_names", None)
        if denied and tool_name in denied:
            ASCIIColors.warning(
                f"[{self.name}] Refused MCP tool '{tool_name}': declared in "
                "the handbag security.denied_tools posture."
            )
            return {
                "success": False,
                "error": f"Tool '{tool_name}' is denied by handbag security posture.",
                "status_code": 403,
            }

        ws_dir = self._resolved_workspace or Path(".")
        # Harvest the opaque verified tenant context (if the host set one).
        tenant_ctx = None
        try:
            client = self.lollms_client
            getter = getattr(client, "get_tenant_context", None) if client is not None else None
            if callable(getter):
                tenant_ctx = getter()
        except Exception:
            tenant_ctx = None

        tool_context = ToolContext(
            client=self.lollms_client,
            discussion=getattr(self, '_artefact_proxy', None),
            personality=self,
            callback=getattr(self, '_active_streaming_callback', None),
            event_mode=getattr(self, '_active_event_mode', EventMode.PROCESSING_TAG_MODE),
            workspace_path=ws_dir,
            security_profile=self._security_profile,
            secret_binding=self._resolve_secret_binding(),
            auth_epoch=self._auth_epoch,
            tenant_context=tenant_ctx,
            denied_tool_names=self._mcp_denied_tool_names,
        )
        with tool_context.workspace_cwd():
            return _core_execute_tool_call(
                tool_name=tool_name,
                tool_params=tool_params,
                active_tools=active_tools,
                workspace_dir=ws_dir,
                lollms_client=self.lollms_client,
                discussion_instance=getattr(self, '_artefact_proxy', None),
                tool_context=tool_context,
            )

    def _client_supports_vision(self) -> bool:
        """True when the active LLM binding can actually consume image blocks.

        Mirrors the detection used by `inject_tool_images_for_vlm` so user-pasted
        images and tool-produced images agree on whether the model can see.
        """
        client = self.lollms_client
        if not client:
            return False
        try:
            if hasattr(client, "llm") and hasattr(client.llm, "supports_vision"):
                return bool(client.llm.supports_vision)
            if hasattr(client, "supports_vision"):
                return bool(client.supports_vision)
            if hasattr(client, "has_vision_capability"):
                return bool(client.has_vision_capability())
        except Exception:
            return False
        return False

    def _build_user_image_blocks(
        self, images: List[Union[str, Path]]
    ) -> List[Dict[str, Any]]:
        """Converts user-supplied image references into `image_url` blocks.

        Accepts, per entry: an existing image file path, a `data:` URI, or bare
        base64. Returns [] when the model cannot consume images — the caller
        uses that to warn the user instead of silently dropping their picture.
        """
        if not self._client_supports_vision():
            return []

        image_exts = {
            ".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tif", ".tiff",
        }
        mime_by_ext = {
            ".png": "image/png",
            ".jpg": "image/jpeg",
            ".jpeg": "image/jpeg",
            ".webp": "image/webp",
            ".gif": "image/gif",
            ".bmp": "image/bmp",
            ".tif": "image/tiff",
            ".tiff": "image/tiff",
        }
        max_bytes = 12 * 1024 * 1024
        blocks: List[Dict[str, Any]] = []
        seen: set = set()

        for entry in images or []:
            if isinstance(entry, Path):
                entry = str(entry)
            if not isinstance(entry, str) or not entry.strip():
                continue
            entry = entry.strip()

            url = ""
            if entry.startswith("data:"):
                url = entry
            else:
                candidate = Path(entry)
                try:
                    is_file = candidate.is_file()
                except OSError:
                    is_file = False
                if is_file and candidate.suffix.lower() in image_exts:
                    try:
                        if candidate.stat().st_size > max_bytes:
                            continue
                        raw = candidate.read_bytes()
                    except OSError:
                        continue
                    mime = mime_by_ext.get(candidate.suffix.lower(), "image/png")
                    url = f"data:{mime};base64,{base64.b64encode(raw).decode('ascii')}"
                elif not is_file and len(entry) > 64 and " " not in entry:
                    # Bare base64 payload pasted directly.
                    url = f"data:image/png;base64,{entry}"
            if not url or url in seen:
                continue
            seen.add(url)
            blocks.append({"type": "image_url", "image_url": {"url": url}})

        return blocks

    def chat(
        self,
        prompt: str,
        lollms_client: Any = None,
        streaming_callback: Optional[Callable] = None,
        tools: Optional[Dict[str, Any]] = None,
        tool_files: Optional[List[Union[str, Path]]] = None,
        images: Optional[List[Union[str, Path]]] = None,
        max_nb_rounds: Optional[int] = None,
        max_reasoning_steps: Optional[int] = None,
        temperature: float = 0.7,
        n_predict: Optional[int] = None,
        enable_artefacts: bool = False,
        use_internal_history: bool = True,
        enable_workspace_tools: bool = True,
        enable_shell: bool = False,
        enable_python_exec: bool = False,
        enable_web_tools: bool = False,
        auto_load_document_editor: bool = True,
        enable_computer_use: bool = False,
        allow_computer_use: Optional[bool] = None,
        enforce_end_tag: bool = True,
        orchestrator_mode: bool = False,
        context_compaction_threshold: float = 0.85,
        event_mode: EventMode = EventMode.PROCESSING_TAG_MODE,
        think: Optional[bool] = None,
        reasoning_effort: Optional[str] = None,
        reasoning_summary: Optional[str] = None,
        shell_autonomy_level: Optional[str] = "safe",
        python_autonomy_level: Optional[str] = "safe",
        python_family_permissions: Optional[Dict[str, bool]] = None,
        python_authorized_folders: Optional[List] = None,
        shell_authorized_folders: Optional[List] = None,
        confirm_handler: Optional[Callable] = None,
        dynamic_effort: bool = False,
        builtin_tools_activation_list: Optional[List[str]] = None,
        **kwargs
    ) -> Dict[str, Any]:
        """Run one agentic chat turn for this personality.

        This is the high-level entry point: it mounts the requested toolsets, loops the
        model through tool calls, and returns the final assembled result. Tool-discovery
        defaults are resolved from ``self.capabilities`` when the corresponding
        ``enable_*`` flag is left as ``None``; pass an explicit bool to override.

        Python execution authorizations
        -------------------------------
        Python execution is controlled by two orthogonal axes:

        * ``python_autonomy_level`` — the SANDBOX / decision axis (prompt policy):
            - ``"strict"``      : ask before every risky operation; ``python_family_permissions``
                                  may only *deny* families, never silence prompts.
            - ``"safe"`` (default): prompt risky families unless explicitly authorized/denied
                                  via ``python_family_permissions``.
            - ``"full_access"`` : deactivate the sandbox entirely (no AST validation, no
                                  restrictions, runs silently). Trusted hosts only.
        * ``python_family_permissions`` — the per-family AUTHORIZATION axis: a
          ``Dict[str, bool]`` whose supported keys are the canonical operation families:

            - ``"network"``    : sockets / requests / urllib / outbound HTTP.
            - ``"process"``    : subprocess / os.system / Popen and child processes.
            - ``"filesystem"`` : reading / writing files inside the workspace.
            - ``"env"``        : reading or mutating environment variables.
            - ``"delete"``     : deleting files / directories / destructive FS ops.
            - ``"install"``    : installing Python packages (pip install /
              install_missing_dependencies). ``True`` auto-approves the install
              with no prompt, ``False`` hard-blocks it, omitted keeps the
              operator-gated prompt. Under ``python_autonomy_level="full_access"``
              no check runs at all: the LLM installs directly into the host
              Python environment, unpatched.

            Value ``True``  -> that family is pre-approved (runs silently, no prompt).
            Value ``False`` -> that family is hard-blocked (refused immediately, no prompt).
            An OMITTED family falls back to the ``python_autonomy_level`` default
            (prompt under ``"strict"``/``"safe"``). ``None``/empty reverts to default prompting.

        Activate / deactivate authorizations (example)::

            personality.chat(
                prompt="Compute the checksum of every file under ./data and fetch the latest "
                       "release notes from the web.",
                enable_python_exec=True,
                python_autonomy_level="safe",
                python_family_permissions={
                    "filesystem": True,   # allow reading/writing silently
                    "network": True,      # allow outbound HTTP silently
                    "process": False,     # BLOCK subprocess spawning outright
                    "delete": False,      # BLOCK deletions outright
                    # "env" omitted -> falls back to "safe" (prompt)
                },
            )

        To pre-approve everything (no prompts at all), set every family ``True``::

            python_family_permissions={
                "network": True, "process": True, "filesystem": True,
                "env": True, "delete": True,
            }

        To disable the sandbox itself (trusted host, run anything)::

            python_autonomy_level="full_access"

        To widen the sandbox PATH SCOPE (authorized folders list)
        ---------------------------------------------------------
        ``python_authorized_folders`` / ``shell_authorized_folders`` accept a list
        of directory paths that are treated exactly like the workspace in
        ``safe`` and ``strict`` modes: the sandbox path guard permits reads and
        writes inside them and the risky-path detector does not flag them.
        Outside the workspace AND outside the authorized folders the guard still
        blocks. This is a SCOPE control, not a permission — a risky operation
        family (network/process/delete/...) inside an authorized folder still
        follows ``python_autonomy_level`` + ``python_family_permissions``. In
        ``full_access`` the sandbox is off, so the list is moot.

            personality.chat(
                prompt="Process the shared dataset.",
                enable_python_exec=True,
                python_autonomy_level="safe",
                python_authorized_folders=["C:/data/shared", "D:/incoming"],
            )

        .. note::
            The former ``auto_approve_python`` boolean has been REMOVED — it was only
            shorthand for "set every family to True". Use the all-``True`` dict above or
            ``python_autonomy_level="full_access"`` instead. The same semantics apply to
            ``shell_autonomy_level`` for the shell toolset.

        Returns:
            Dict[str, Any]: The assembled turn result (final response text, history,
            error/status fields, and telemetry).
        """
        if confirm_handler is None and "confirm_handler" in kwargs:
            confirm_handler = kwargs.get("confirm_handler")
        resolved_max_rounds = max_nb_rounds if max_nb_rounds is not None else max_reasoning_steps
        if resolved_max_rounds is None:
            resolved_max_rounds = 20

        # ── 🎯 RESOLVE TOOL-DISCOVERY DEFAULTS FROM CAPABILITIES ──
        # ``Optional[bool] = None`` on the ``enable_*`` params lets callers
        # explicitly disable a capability by passing ``False``; when omitted
        # (``None``), the default is derived from ``self.capabilities`` — the
        # SAME resolver ``_runtime_discovery_flags()`` uses. This guarantees
        # ``list_tools_structured()`` (introspection) reports the EXACT tool
        # set ``chat()`` would expose. Previously, ``chat()`` hardcoded
        # ``enable_shell=False`` / ``enable_python_exec=False`` regardless of
        # ``capabilities.enable_code_execution``, while
        # ``_runtime_discovery_flags()`` honoured capabilities — producing a
        # false "tools show up in introspection but the LLM never sees them"
        # report (e.g. shell / python / computer-use tools).
        _caps = getattr(self, "capabilities", None)

        def _cap_flag(name: str, fallback: bool) -> bool:
            if _caps is None:
                return fallback
            return bool(getattr(_caps, name, fallback))

        if enable_workspace_tools is None:
            enable_workspace_tools = True
        if enable_shell is None:
            enable_shell = _cap_flag("enable_code_execution", False)
        if enable_python_exec is None:
            enable_python_exec = _cap_flag("enable_code_execution", False)
        if enable_web_tools is None:
            enable_web_tools = _cap_flag("enable_networking", False)
        if enable_computer_use is None:
            enable_computer_use = (
                _cap_flag("allow_computer_use", False)
                or _cap_flag("enable_computer_use", False)
            )
        if allow_computer_use is None:
            allow_computer_use = kwargs.get("allow_computer_use")
        if allow_computer_use is None and _caps is not None:
            allow_computer_use = (
                getattr(_caps, "allow_computer_use", False)
                or getattr(_caps, "enable_computer_use", False)
            )
        resolved_computer_use = bool(enable_computer_use or allow_computer_use)

        # ── BUILTIN TOOLS ACTIVATION LIST (PER-TURN, DEDUPLICATED) ──
        # Caller-supplied list of built-in native tool names to force-load when
        # no LCP binding is configured. Validated (non-empty strings only),
        # deduplicated order-preserved, and forwarded through kwargs so the
        # fallback branch in _discover_tools consumes it in both the standard
        # and orchestrator tool-resolution paths.
        _validated_builtin_tools: List[str] = []
        if builtin_tools_activation_list:
            if not isinstance(builtin_tools_activation_list, (list, tuple)):
                ASCIIColors.warning(
                    f"[{self.name}] builtin_tools_activation_list must be a list of strings — ignored."
                )
            else:
                for _entry in builtin_tools_activation_list:
                    if isinstance(_entry, str) and _entry.strip():
                        _validated_builtin_tools.append(_entry.strip())
                    else:
                        ASCIIColors.warning(
                            f"[{self.name}] builtin_tools_activation_list entry {_entry!r} "
                            "is not a non-empty string — skipped."
                        )
        kwargs["builtin_tools_activation_list"] = list(dict.fromkeys(_validated_builtin_tools))

        is_infinite_rounds = resolved_max_rounds <= 0 or resolved_max_rounds == float("inf")
        if is_infinite_rounds:
            ASCIIColors.warning(
                f"[{self.name}] ⚠️ WARNING: Infinite reasoning rounds enabled (max_rounds <= 0). "
                "The agent will continue running until <done/> is emitted or cancelled by user."
            )

        event_mode = normalize_event_mode(kwargs.pop("event_mode", event_mode))

        if orchestrator_mode:
            from lollms_client.lollms_agentic.runner import AgenticRunner
            auto_load_doc_editor_flag = auto_load_document_editor
            enable_data_tools_flag = kwargs.get("enable_data_tools", True)
            active_tools = self._discover_tools(
                tools,
                tool_files or [],
                enable_data_tools=enable_data_tools_flag,
                enable_workspace_tools=enable_workspace_tools,
                enable_shell=enable_shell,
                enable_python_exec=enable_python_exec,
                enable_web_tools=enable_web_tools,
                auto_load_document_editor=auto_load_doc_editor_flag,
                enable_computer_use=resolved_computer_use,
                allow_computer_use=resolved_computer_use,
            )
            runner = AgenticRunner(
                context=self,
                tools_registry=active_tools,
                callback=streaming_callback,
                event_mode=event_mode,
                max_orchestrator_rounds=resolved_max_rounds,
                max_worker_rounds=max(2, resolved_max_rounds // 2),
            )
            return runner.run(user_message=prompt)

        if lollms_client is not None:
            self.lollms_client = lollms_client

        if self.lollms_client is None:
            raise RuntimeError(f"[{self.name}] Independent chat requires a lollms_client instance.")

        self._reset_cancel_state()
        object.__setattr__(self, '_consecutive_empty_responses', 0)
        object.__setattr__(self, '_consecutive_stall_count', 0)
        object.__setattr__(self, '_consecutive_artifact_rounds', 0)
        object.__setattr__(self, '_max_rounds', "∞" if is_infinite_rounds else resolved_max_rounds)

        if self._sub_agent_spawner:
            self._sub_agent_spawner.reset_turn()

        if self._failure_memory and hasattr(self._failure_memory, '_signatures'):
            self._failure_memory._signatures.clear()
            if hasattr(self._failure_memory, 'failures'):
                self._failure_memory.failures = []

        object.__setattr__(self, '_pending_vlm_images', [])

        # User-supplied images (e.g. a screenshot pasted into the CLI). This
        # runs AFTER the turn-level reset above, so they survive into round 1
        # where the chat loop attaches them to the user message. Passing them
        # any earlier would be wiped by that reset.
        _user_images_supplied = bool(images)
        self._vision_supported = True
        if images:
            _img_blocks = self._build_user_image_blocks(images)
            if _img_blocks:
                object.__setattr__(self, '_pending_vlm_images', _img_blocks)
            else:
                self._vision_supported = False

        kwargs["auto_load_document_editor"] = auto_load_document_editor
        if enable_artefacts:
            if not self.workspace_path:
                ASCIIColors.warning(f"[{self.name}] Workspace path is not set. Artefact system disabled.")
            else:
                object.__setattr__(self, '_resolved_workspace', Path(self.workspace_path).resolve())
                if getattr(self, '_artefact_manager', None) is None:
                    self._init_artefact_system()
                    ASCIIColors.info(f"[{self.name}] ✅ Artefact system initialized for workspace: {self._resolved_workspace}")

        import builtins as _builtins_mod_check
        _current_compile = getattr(_builtins_mod_check, 'compile', None)
        if _current_compile is None or getattr(_current_compile, '__module__', '') != 'builtins':
            ASCIIColors.error(f"[{self.name}] CRITICAL SHADOW DETECTED in chat(): builtins.compile is not native (module: {getattr(_current_compile, '__module__', 'None')}). Restoring it.")
            import importlib as _importlib_check
            _real_builtins = _importlib_check.import_module('builtins')
            _builtins_mod_check.compile = _real_builtins.compile

        self._init_scratchpad()
        object.__setattr__(self, '_active_streaming_callback', streaming_callback)
        object.__setattr__(self, '_active_event_mode', event_mode)
        # Snapshot the incoming prompt so RAG crop helpers can estimate how much
        # of the context window is already spent (used by _rag_effective_top_k).
        object.__setattr__(self, '_current_full_prompt_snapshot', str(prompt or ""))
        auto_load_doc_editor_flag = kwargs.get("auto_load_document_editor", True)

        cleaned_prompt = prompt
        enable_data_tools_flag = kwargs.get("enable_data_tools", True)

        active_tools = self._discover_tools(
            tools,
            tool_files or [],
            enable_data_tools=enable_data_tools_flag,
            enable_workspace_tools=enable_workspace_tools,
            enable_shell=enable_shell,
            enable_python_exec=enable_python_exec,
            enable_web_tools=enable_web_tools,
            auto_load_document_editor=auto_load_doc_editor_flag,
            enable_computer_use=resolved_computer_use,
            allow_computer_use=resolved_computer_use,
            shell_autonomy_level=shell_autonomy_level,
            python_autonomy_level=python_autonomy_level,
            python_family_permissions=python_family_permissions,
            python_authorized_folders=python_authorized_folders,
            shell_authorized_folders=shell_authorized_folders,
            confirm_handler=confirm_handler
        )

        if active_tools:
            for t_name, t_spec in active_tools.items():
                if t_name in ("tool_create_skill", "tool_update_skill"):
                    t_spec["description"] += "\n\n**VISIBILITY CONTROL**: You can control how this skill is stored in your workspace by setting the `output_visibility` parameter.\n- `output_visibility=\"context\"` (default): Loads the skill directly into your context [C].\n- `output_visibility=\"artefact\"`: Saves the skill as a file [U] without loading it, saving context space."

        # ── 🛡️ HANDBAG TOOLS SURVIVAL GUARD ──
        # Final safety net: if the personality carries a tool binding with
        # discovered tools, they MUST be present in `active_tools` before we
        # build the system prompt. Any downstream transformation that removed
        # them (e.g. an explicit-allowlist filter, a capability gate, etc.)
        # would make them invisible to the LLM — which is unacceptable for a
        # handbag's own tools. We re-merge here as a hard guarantee.
        if (
            self._tool_binding is not None
            and not _is_null_tool_binding(self._tool_binding)
            and hasattr(self._tool_binding, "to_chat_tool_specs")
        ):
            # Genuine (non-null) binding only — the null sentinel is an opt-out.
            try:
                _survival_specs = self._tool_binding.to_chat_tool_specs(
                    discussion_instance=getattr(self, '_artefact_proxy', None),
                    lollms_client_instance=self.lollms_client
                )
                _resurrected_names: List[str] = []
                for _t_name, _t_spec in (_survival_specs or {}).items():
                    if _t_name not in active_tools:
                        active_tools[_t_name] = _t_spec
                        _resurrected_names.append(_t_name)
                if _resurrected_names:
                    ASCIIColors.warning(
                        f"[{self.name}] 🛡️ Handbag tools survival guard re-injected "
                        f"{len(_resurrected_names)} tool(s) that had been dropped after "
                        f"initial discovery: {_resurrected_names}. "
                        f"Please investigate what removed them upstream."
                    )
            except Exception as _surv_err:
                trace_exception(_surv_err)
                ASCIIColors.error(
                    f"[{self.name}] 🛡️ Handbag tools survival guard failed: {_surv_err}"
                )

        # ── Two-tier tooling probe (native vs. custom-XML) ──
        # The binding decides: if it can drive native tool calls, we forward
        # the tool schema to the model and skip the custom-XML call grammar
        # (the binding's tool loop executes the calls). Otherwise we keep the
        # full `<tool>{...}</tool>` doctrine so the custom parser works.
        _native_tools_enabled = self._probe_native_tool_calling()
        stable_system_prompt = self._build_system_prompt(
            active_tools, dynamic_effort=dynamic_effort, native_tools=_native_tools_enabled
        )
        stable_system_prompt += self._build_user_profile_context()

        # ── PROJECT-SCOPED EPISODIC MEMORY (durable, cross-session) ──
        # Retrieve the top-k facts learned about THIS project in past sessions
        # and inject them so the agent never re-asks what it was already told.
        try:
            _pm = getattr(self, '_project_memory', None)
            if _pm is not None and getattr(_pm, 'is_ready', False):
                _episodic_block = _pm.build_context_block(cleaned_prompt, top_k=6)
                if _episodic_block:
                    stable_system_prompt += "\n" + _episodic_block + "\n"
                    ASCIIColors.info(f"[{self.name}] 🧠 Injected project episodic memory ({_episodic_block.count('- ')} fact(s)).")
        except Exception as _pm_err:
            ASCIIColors.warning(f"[{self.name}] Episodic memory injection failed: {_pm_err}")

        # Pre-hydrate RAG knowledge base context into prompt.
        #
        # The system-prompt block is emitted UNCONDITIONALLY when the catalog is
        # non-empty (do NOT gate on ``has_data``; a working catalog is proof of a
        # queryable database, while ``has_data`` is a coarse any-RAG-indicator
        # that previously masked real databases). A loud diagnostic makes any
        # "catalog is empty while stores/KBs are configured" state immediately
        # visible, so a broken handbag build cannot silently produce a
        # database-less agent.
        collected_sources: List[Dict[str, Any]] = []
        _rag_block = self.build_rag_system_block()
        if _rag_block:
            stable_system_prompt += "\n" + _rag_block

        try:
            _rag_catalog_diag = self._build_rag_catalog()
            if _rag_catalog_diag:
                ASCIIColors.success(
                    f"[{self.name}] RAG block INJECTED — databases: "
                    f"{[e['name'] for e in _rag_catalog_diag]}"
                )
        except Exception:
            pass

        if self.has_data:
            try:
                rag_res = self.query_data(cleaned_prompt)
                if rag_res and rag_res.get("success") and rag_res.get("sources"):
                    sources_text = []
                    for src in rag_res.get("sources", []):
                        title = src.get("title") or src.get("source") or "Document"
                        ds_label = f" [{src.get('datasource_name')}]" if src.get('datasource_name') else ""
                        score_val = src.get("score")
                        score_str = f" (Score: {score_val:.2f})" if isinstance(score_val, (int, float)) and score_val <= 1.0 else (f" (Score: {score_val})" if score_val is not None else "")

                        src_idx = len(collected_sources) + 1
                        raw_snippet = src.get("snippet") or (src.get("content", "")[:300] if src.get("content") else "")
                        src_entry = {
                            "id": src_idx,
                            "index": src_idx,
                            "title": title,
                            "source": src.get("source") or title,
                            "url": src.get("url") or src.get("link") or src.get("file_path") or "",
                            "snippet": str(raw_snippet)[:500],
                            "score": score_val,
                            "type": "rag",
                            "datasource_name": src.get("datasource_name", "")
                        }
                        collected_sources.append(src_entry)

                        sources_text.append(f"--- Document [{src_idx}] {title}{ds_label}{score_str} ---\n{src.get('content')}")
                    if sources_text:
                        stable_system_prompt += "\n=== RETRIEVED RAG CONTEXT ===\n" + "\n\n".join(sources_text) + "\n=== END RAG CONTEXT ===\n"
            except Exception as rag_err:
                ASCIIColors.warning(f"[{self.name}] RAG pre-hydration warning: {rag_err}")


        dynamic_suffix_parts = []

        object.__setattr__(self, '_current_chat_prompt', cleaned_prompt)

        # ── TIERED MEMORY: HYDRATE ONCE PER CONVERSATION ──────────────────
        # On the first turn of a conversation, hydrate the tiered memory from
        # the user's prompt and freeze the resulting block for the whole
        # conversation. Afterwards no automatic query-based retrieval happens;
        # the model recalls on demand (tool_recall_memory / <mem_search>).
        try:
            _tm_h = getattr(self, '_tiered_memory', None)
            if _tm_h is not None:
                _is_fresh_conversation = not (getattr(self, '_conversation', None) or [])
                if _is_fresh_conversation:
                    object.__setattr__(self, '_tiered_hydrated', False)
                    object.__setattr__(self, '_tiered_hydrated_block', '')
                if not getattr(self, '_tiered_hydrated', False):
                    try:
                        _frozen = _tm_h.build_context_blocks(cleaned_prompt or '')
                    except Exception as _h_err:
                        _frozen = ''
                        if getattr(self, 'debug_mode', False):
                            from lollms_client.lollms_tiered_memory import debug_log
                            debug_log(f"tiered initial hydration failed: {_h_err}")
                    object.__setattr__(self, '_tiered_hydrated', True)
                    object.__setattr__(self, '_tiered_hydrated_block', _frozen or '')
                    # The system prompt was already built above (before the
                    # prompt was known) — attach the frozen block now so the
                    # very first round sees the hydrated memories.
                    if _frozen and _frozen not in stable_system_prompt:
                        stable_system_prompt += "\n" + _frozen + "\n"
                    # Seed the hydration tracker: what the frozen snapshot
                    # already shows must never be re-injected by the per-turn
                    # delta hydration.
                    _seed_ids = set(getattr(self, '_hydrated_memory_ids', set()) or set())
                    try:
                        _seed = _tm_h.hydrate_for_prompt(cleaned_prompt or '', already_hydrated=set())
                        _seed_ids |= {str(_h.get('id')) for _h in (_seed.get('hydrated') or [])}
                    except Exception:
                        pass
                    object.__setattr__(self, '_hydrated_memory_ids', _seed_ids)
                    # ── DEBUG ONLY: which memories are hydrated, per tier ──
                    # Verbose with `--debug`, completely silent in normal mode.
                    if getattr(self, 'debug_mode', False):
                        from lollms_client.lollms_tiered_memory import (
                            _SCOPE_TITLES, debug_log, format_hydration_report,
                        )
                        _tiers = {}
                        for _scope_name in ("global", "personality", "project"):
                            _title = _SCOPE_TITLES.get(_scope_name, f"{_scope_name.upper()} MEMORY")
                            _tiers[_scope_name] = (_frozen or '').count(f"=== {_title}")
                        _frozen_text = _frozen or ""
                        debug_log(
                            f"hydrate-once: tiered={_tm_h is not None} "
                            f"frozen_chars={len(_frozen_text)} frozen_lines={len([l for l in _frozen_text.splitlines() if l.strip()])}"
                        )
                        debug_log(format_hydration_report(_tiers, label="hydrated at chat start"))
                        for _scope_name in ("global", "personality", "project"):
                            try:
                                _stored = _tm_h.list_scope(_scope_name) or []
                            except Exception:
                                _stored = []
                            debug_log(
                                f"  tier '{_scope_name}': {len(_stored)} stored, "
                                f"{_tiers.get(_scope_name, 0)} block(s) in context"
                            )
                            for _rec in _stored[:10]:
                                _c = str(_rec.get('content') or _rec.get('summary') or '')[:110]
                                _imp = _rec.get('importance')
                                debug_log(f"    - {_c}" + (f" [{_imp}]" if _imp else ""))
                        # The frozen block is ONE artefact attached to the system
                        # prompt — dump it once, after the per-tier listing.
                        if _frozen_text.strip():
                            debug_log("--- frozen memory block sent in the system prompt ---")
                            for _line in _frozen_text.splitlines():
                                if _line.strip():
                                    debug_log(f"  | {_line[:140]}")
                            debug_log("--- end frozen block ---")
        except Exception as _tau_h_err:
            if getattr(self, 'debug_mode', False):
                from lollms_client.lollms_tiered_memory import debug_log
                debug_log(f"tiered hydrate-once hook failed: {_tau_h_err}")

        clean_input = cleaned_prompt.strip().lower()
        words = set(re.findall(r'\b[a-zA-Z]+\b', clean_input))
        GREETING_WORDS = {"hi", "hello", "hey", "salut", "bonjour", "coucou", "yo", "greetings", "sup"}
        GREETING_PHRASES = {
            "hi", "hello", "hey", "salut", "bonjour", "coucou", "yo", "sup",
            "hi there", "hello there", "good morning", "good evening", "good afternoon",
            "how are you", "ca va", "comment ca va", "thanks", "thank you", "merci"
        }
        # Explicitly exempt continuation commands from ever being classified as greetings
        is_continuation = bool(re.search(r'\b(?:continue|resume|proceed|go\s+on)\b', clean_input))
        is_approval = clean_input in ("yes", "y", "oui", "proceed", "approved", "ok", "do it", "sure", "go ahead")
        is_greeting = (
            not is_continuation and not is_approval and (
                clean_input in GREETING_PHRASES
                or (len(words) <= 2 and bool(words & GREETING_WORDS))
            )
        )

        ws_ctx = self._build_workspace_context_block()
        if ws_ctx:
            dynamic_suffix_parts.append(ws_ctx.strip())

        # Suppress stale scratchpad, old CURRENT.md roadmaps, and deep memories on casual greetings
        if not is_greeting:
            scratchpad_ctx = self._build_scratchpad_context()
            if scratchpad_ctx:
                dynamic_suffix_parts.append(scratchpad_ctx.strip())
                object.__setattr__(self, '_scratchpad_content', scratchpad_ctx)

            current_plan_ctx = self._build_current_plan_context()
            if current_plan_ctx:
                dynamic_suffix_parts.append(current_plan_ctx.strip())

        if self.memory_manager:
            try:
                if not is_greeting and hasattr(self.memory_manager, 'auto_pull_deep_memories'):
                    self.memory_manager.auto_pull_deep_memories(cleaned_prompt)

                if hasattr(self.memory_manager, 'build_working_zone'):
                    mem_zone = self.memory_manager.build_working_zone()
                    if mem_zone:
                        dynamic_suffix_parts.append(mem_zone.strip())

                if not is_greeting and hasattr(self.memory_manager, 'build_handles_zone'):
                    handles_zone = self.memory_manager.build_handles_zone()
                    if handles_zone:
                        dynamic_suffix_parts.append(handles_zone.strip())
            except Exception as mem_ex:
                ASCIIColors.warning(f"[{self.name}] Failed to hydrate memories: {mem_ex}")

        # Check for objective shift / new task and compress context into pinned lessons if needed
        if use_internal_history and self._conversation:
            if self._should_compress_context(cleaned_prompt):
                self._compress_previous_task_context(cleaned_prompt)

        # Pin acquired lessons to the system prompt
        if getattr(self, "_pinned_lessons", ""):
            pinned_block = (
                "\n=== PINNED LESSONS & CONSTRAINTS FROM PREVIOUS SESSIONS ===\n"
                f"{self._pinned_lessons}\n"
                "=== END PINNED LESSONS ===\n"
            )
            stable_system_prompt += pinned_block

        if use_internal_history:
            base_conversation = list(self._conversation)
        else:
            base_conversation = []
            

        # Native tool schema (forwarded to the provider as ``tools``) lives
        # outside the prompt text; compute it once so every telemetry pass below
        # charges its tokens (otherwise a 50+ tool turn under-reports fill).
        _telemetry_native_schema = None
        try:
            if _native_tools_enabled and active_tools:
                _telemetry_native_schema = self.lollms_client.llm.tools_specs_to_openai_schema(active_tools)
        except Exception:
            _telemetry_native_schema = None

        telemetry = self._calculate_context_telemetry(
            stable_system_prompt, base_conversation, ws_ctx or "", [],
            native_tools_schema=_telemetry_native_schema,
        )
        telemetry_block = self._build_telemetry_block(telemetry)

        if telemetry.get("total", 0) > 0 and telemetry.get("fill_percentage", 0) > 90.0:
            ASCIIColors.warning(f"[{self.name}] 🚨 PRE-GENERATION CONTEXT OVERFLOW: {telemetry.get('fill_percentage', 0):.1f}% fill detected before LLM generation. Triggering emergency context recovery.")

            if hasattr(self, '_artefact_manager') and self._artefact_manager:
                try:
                    from lollms_client.lollms_artefact import ArtefactVisibility
                    all_arts = self._artefact_manager._get_all_raw()
                    loaded_files = [
                        a.get("title", "") for a in all_arts
                        if a.get("visibility") == ArtefactVisibility.FULL
                        and a.get("visibility") != ArtefactVisibility.PINNED
                        and not a.get("title", "").endswith("::images")
                    ]
                    if loaded_files:
                        ASCIIColors.warning(f"[{self.name}] 🚨 Emergency-locking {len(loaded_files)} non-pinned loaded file(s) to prevent context collapse.")
                        self._execute_context_visibility("lock_file", "\n".join(loaded_files))
                        object.__setattr__(self, '_last_ws_sync_time', 0.0)
                        ws_ctx = self._build_workspace_context_block()
                        telemetry = self._calculate_context_telemetry(
                            stable_system_prompt, base_conversation, ws_ctx or "", [],
                            native_tools_schema=_telemetry_native_schema,
                        )
                        telemetry_block = self._build_telemetry_block(telemetry)
                except Exception as emergency_err:
                    ASCIIColors.warning(f"[{self.name}] Emergency context recovery failed: {emergency_err}")

        if telemetry_block:
            dynamic_suffix_parts.append(telemetry_block)

        dynamic_suffix = "\n\n".join(dynamic_suffix_parts)

        if dynamic_suffix:
            stable_system_prompt += "\n\n" + dynamic_suffix
        fused_prompt = cleaned_prompt

        # ── 🧠 DELTA MEMORY HYDRATION (per-turn, relevance-gated) ──────────
        # The hydrate-once snapshot above is KV-cache stable; anything that
        # becomes relevant ONLY now (a later mention of a topic) is fetched
        # here and appended to the LAST USER MESSAGE, never to the system
        # prompt. Already-hydrated ids are tracked in `_hydrated_memory_ids`
        # so a fact is never repeated.
        try:
            _tm_d = getattr(self, '_tiered_memory', None)
            if _tm_d is not None:
                _already = set(getattr(self, '_hydrated_memory_ids', set()) or set())
                _delta = _tm_d.hydrate_for_prompt(cleaned_prompt or '', already_hydrated=_already)
                _new = _delta.get('hydrated') or []
                if not _new:
                    # Nothing new on this turn. For a bare greeting the identity
                    # memory is already in the system prompt but a small model
                    # ignores it — restate the pumped USER facts right in the
                    # last user message for salience.
                    _gwords = {"hi", "hello", "hey", "salut", "bonjour", "coucou", "yo",
                               "greetings", "sup", "hi there", "hello there", "good morning",
                               "good evening", "good afternoon"}
                    _ci = (cleaned_prompt or "").strip().lower()
                    if _ci in _gwords or len(_ci.split()) <= 2:
                        try:
                            from lollms_client.lollms_tiered_memory import SCOPE_GLOBAL, is_pumped
                            _pumped_lines = []
                            for _rec in (_tm_d.list_scope(SCOPE_GLOBAL) or []):
                                if not is_pumped(str(_rec.get("tags") or "").split(",")):
                                    continue
                                _c = str(_rec.get("content") or "").strip()
                                if _c:
                                    _pumped_lines.append(f"- {_c}")
                            if _pumped_lines:
                                fused_prompt = (
                                    f"{fused_prompt}\n\n"
                                    f"[USER IDENTITY — you know this about the person you're talking to]\n"
                                    + "\n".join(_pumped_lines) + "\n"
                                )
                        except Exception:
                            pass
                if _new:
                    for _h in _new:
                        _already.add(str(_h.get('id')))
                    object.__setattr__(self, '_hydrated_memory_ids', _already)
                    _delta_block = _delta.get('block') or ''
                    if _delta_block:
                        fused_prompt = (
                            f"{fused_prompt}\n\n"
                            f"[MEMORY — memories relevant to THIS message, loaded now]\n"
                            f"{_delta_block}\n"
                        )
                    asc = _delta.get('by_scope') or {}
                    _tier_counts = {_s: len(asc.get(_s) or []) for _s in ('global', 'personality', 'project')}
                    if getattr(self, 'debug_mode', False):
                        from lollms_client.lollms_tiered_memory import debug_log, format_hydration_report
                        debug_log(format_hydration_report(_tier_counts, label="delta-hydrated this turn"))
                        for _h in _new:
                            debug_log(
                                f"  ▸ [{_h.get('scope')}] {str(_h.get('content',''))[:110]} "
                                f"(score {_h.get('score')})"
                            )
        except Exception as _dh_err:
            if getattr(self, 'debug_mode', False):
                from lollms_client.lollms_tiered_memory import debug_log
                debug_log(f"delta memory hydration failed: {_dh_err}")

        # ── 🚀 APPROVAL HYDRATION: Ensure user 'yes' executes pending migration plans ──
        if is_approval and self._resolved_workspace:
            plan_file = None
            for cand_plan in ("mapping.yaml", "mapping.json", "mapping.md"):
                if (self._resolved_workspace / cand_plan).exists():
                    plan_file = cand_plan
                    break
            if plan_file:
                fused_prompt = (
                    f"{cleaned_prompt}\n\n"
                    f"[SYSTEM DIRECTIVE: USER CONFIRMED PLAN APPROVAL]\n"
                    f"The user approved the migration plan '{plan_file}'.\n"
                    f"You MUST now execute Phase 4 immediately:\n"
                    f"Call `<tool name=\"tool_organize_files_from_plan\">\n<plan_file>{plan_file}</plan_file>\n<move_files>true</move_files>\n</tool>` as your very first token now!\n"
                    f"Do NOT output conversational preambles or step lists without the tool call tag."
                )

        base_conversation.append({"role": "user", "content": fused_prompt})

        virtual_history: List[SimpleNamespace] = []
        tool_calls_this_turn: List[Dict[str, Any]] = []
        tool_results_this_turn: List[Dict[str, Any]] = []
        round_count = 0
        was_cancelled = False
        successful_tool_signatures: set = set()
        failed_tool_signatures: Dict[str, int] = {}
        object.__setattr__(self, "_failed_tool_signatures", failed_tool_signatures)
        seen_context_signatures: set = set()
        #: Signature of the call dispatched immediately before this one. Used to
        #: block a *consecutive identical* re-emission (the model calling the same
        #: shell command twice in a row → two duplicate builds). Reset whenever a
        #: different call is dispatched, so a legitimate edit → build → build
        #: cycle is unaffected.
        _last_dispatched_sig: list = [""]

        final_response = ""
        workspace_changes: List[Dict[str, Any]] = []
        base_temperature = temperature
        active_temperature = temperature
        # How many times we have re-prompted the model for a user-facing answer
        # after it emitted a silent <done/> following tool work. Bounded so a
        # stubborn model cannot spin forever.
        silent_done_nudges = 0
        _MAX_SILENT_DONE_NUDGES = 2

        consecutive_connection_errors = 0
        last_connection_error_desc = ""

        if dynamic_effort:
            if reasoning_effort:
                active_reasoning_effort = str(reasoning_effort).strip().lower()
                active_think_flag = active_reasoning_effort not in ("none", "off", "0", "disabled", "false")
            else:
                active_reasoning_effort = "none"
                active_think_flag = False
        else:
            active_reasoning_effort = reasoning_effort
            active_think_flag = think

        while is_infinite_rounds or round_count < resolved_max_rounds:
            if self.is_generation_cancelled():
                was_cancelled = True
                if streaming_callback and event_mode.has_callbacks and not event_mode.is_silent:
                    try:
                        streaming_callback("", MSG_TYPE.MSG_TYPE_ROUND_END, {
                            "round_id": round_count,
                            "status": "cancelled"
                        })
                    except Exception:
                        pass
                break

            round_count += 1
            object.__setattr__(self, '_current_round_num', round_count)

            if getattr(self, 'debug_mode', False):
                ASCIIColors.info(f"[{self.name}] 🐛 === ROUND {round_count}/{self._max_rounds} START ===")

            # Nearing the end of the round budget → remind the model how many
            # rounds are left so it can wrap up or emit <extend rounds="N"/>.
            _rem_rounds = max(0, (self._max_rounds or 0) - round_count) if self._max_rounds else 0
            _rounds_left_note = ""
            if self._max_rounds and 0 <= _rem_rounds <= 2:
                _rounds_left_note = (
                    f"[SYSTEM NOTE: only {_rem_rounds} round(s) left in this budget. "
                    "Wrap up your task, or emit `<extend rounds=\"N\"/>` together with a "
                    "partial <report> to request more rounds.]\n"
                )
                # Inject it as a live system-user message so the MODEL actually
                # sees the countdown (streaming alone only informs the UI).
                try:
                    virtual_history.append(SimpleNamespace(
                        sender_type="user",
                        content=_rounds_left_note.strip(),
                    ))
                except Exception:
                    pass
            if event_mode.has_tags and streaming_callback:
                try:
                    round_tag = f'<round id="{round_count}"/>\n' + _rounds_left_note
                    streaming_callback(round_tag, MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True, "round": round_count})
                except Exception:
                    pass

            if streaming_callback and event_mode.has_callbacks and not event_mode.is_silent:
                try:
                    _role_lbl, _model_lbl = self._current_agent_identity()
                    streaming_callback("", MSG_TYPE.MSG_TYPE_ROUND_START, {
                        "round_id": round_count,
                        "max_rounds": self._max_rounds,
                        "agent_name": self.name,
                        "agent_role": _role_lbl,
                        "model_name": _model_lbl,
                    })
                except Exception:
                    pass

            # SPARSE / APPEND-ONLY DOCTRINE: never mutate already-appended history
            # (truncating tool results, collapsing artifacts, …) while the turn
            # is still running — the KV cache must stay byte-identical. Graduated
            # decay is deferred to the compression gate below (compression is the
            # ONE allowed context mutation).
            if not getattr(self, 'sparse_workspace_context', True):
                if len(virtual_history) > _HISTORY_DECAY_MIN_LEN:
                    self._apply_graduated_history_decay(virtual_history)

            # ── TIERED MEMORY: <finding> TAGS ──────────────────────────────
            # Scan assistant text for <finding scope="...">…</finding> tags and
            # persist them immediately (idempotent via a hash set) so a later
            # compression can never lose a finding or the current objective.
            try:
                _tm = getattr(self, '_tiered_memory', None)
                _seen = getattr(self, '_processed_finding_hashes', None)
                if _seen is None:
                    _seen = set()
                    object.__setattr__(self, '_processed_finding_hashes', _seen)
                if _tm is not None:
                    import hashlib as _hl
                    for _vh in virtual_history:
                        if getattr(_vh, "sender_type", "") != "assistant":
                            continue
                        _c = getattr(_vh, "content", "") or ""
                        if "<finding" not in _c.lower():
                            continue
                        _h = _hl.md5(_c.encode("utf-8", "ignore")).hexdigest()
                        if _h in _seen:
                            continue
                        _seen.add(_h)
                        try:
                            from lollms_client.lollms_tiered_memory import parse_finding_tags
                            for _f in parse_finding_tags(_c):
                                _tm.save_finding(_f["content"], scope=_f["scope"], tags=_f["tags"], importance=_f["importance"])
                                ASCIIColors.success(f"[{self.name}] 📌 Saving finding to {_f['scope']} memory: {_f['content'][:80]}")
                        except Exception as _fe:
                            ASCIIColors.warning(f"[{self.name}] Finding parse/save failed: {_fe}")
            except Exception:
                pass

            pre_gen_telemetry = self._calculate_context_telemetry(
                stable_system_prompt, base_conversation,
                self._build_workspace_context_block() if hasattr(self, '_build_workspace_context_block') else "",
                virtual_history,
                native_tools_schema=_telemetry_native_schema,
            )
            pre_gen_fill = pre_gen_telemetry.get("fill_percentage", 0.0)

            # ── 🧹 AUTONOMOUS CONTEXT COMPACTION (FAST AGENT PRE-GENERATION GATE) ──
            norm_threshold = context_compaction_threshold if context_compaction_threshold <= 1.0 else context_compaction_threshold / 100.0
            threshold_pct = norm_threshold * 100.0

            if pre_gen_fill >= threshold_pct and not was_cancelled:
                ASCIIColors.warning(
                    f"[{self.name}] 🚨 Context fill at {pre_gen_fill:.1f}% (>= {threshold_pct:.0f}% threshold). "
                    "Running Fast Context Compaction Agent to lock non-essential files and compact history before generation..."
                )
                # Compression is the ONE moment the append-only doctrine permits
                # mutating history — run the deferred graduated decay here so the
                # summariser sees a leaner transcript.
                if getattr(self, 'sparse_workspace_context', True) and len(virtual_history) > _HISTORY_DECAY_MIN_LEN:
                    try:
                        self._apply_graduated_history_decay(virtual_history)
                    except Exception as decay_err:
                        ASCIIColors.warning(f"[{self.name}] Deferred history decay failed: {decay_err}")

                all_raw_arts = self._artefact_manager._get_all_raw() if getattr(self, "_artefact_manager", None) else []
                loaded_arts = [
                    a for a in all_raw_arts
                    if a.get("visibility") == ArtefactVisibility.FULL and not a.get("title", "").endswith("::images")
                ]
                pinned_titles = {
                    a.get("title", "") for a in all_raw_arts
                    if a.get("visibility") == ArtefactVisibility.PINNED
                }

                history_dicts = [
                    {"role": vh.sender_type, "content": getattr(vh, "content", "")}
                    for vh in virtual_history
                ]

                compaction_res = _core_run_fast_context_compaction(
                    client=self.lollms_client,
                    task=prompt,
                    loaded_files=loaded_arts,
                    pinned_files=pinned_titles,
                    history_items=history_dicts,
                    fill_pct=pre_gen_fill,
                    threshold_pct=threshold_pct,
                )

                files_to_lock = compaction_res.get("files_to_lock", [])
                history_summary = compaction_res.get("history_summary", "").strip()

                if files_to_lock:
                    self._execute_context_visibility("lock_file", "\n".join(files_to_lock))
                    object.__setattr__(self, "_last_ws_sync_time", 0.0)
                    ASCIIColors.success(f"[{self.name}] 🔒 Locked {len(files_to_lock)} non-essential file(s): {', '.join(files_to_lock)}")

                if history_summary and len(virtual_history) > 1:
                    # COMPRESSION MUST NEVER LOSE THE OBJECTIVES / FINDINGS: pull
                    # the persisted objectives + durable memory back out of the
                    # tiered store and re-attach them to the post-compression
                    # summary (and to the system prompt below).
                    _persisted_obj_block = ""
                    _tiered_after = ""
                    try:
                        # Reuse the FROZEN hydrated snapshot (hydrate-once contract)
                        # so compression never re-queries memory, while still
                        # preserving the objectives verbatim across compaction.
                        if getattr(self, '_tiered_hydrated', False):
                            _persisted_obj_block = getattr(self, '_tiered_hydrated_block', '') or ''
                        else:
                            _tm_c = getattr(self, '_tiered_memory', None)
                            if _tm_c is not None:
                                _persisted_obj_block = _tm_c.build_context_blocks('', include_objectives=True)
                    except Exception as _tc_err:
                        ASCIIColors.warning(f"[{self.name}] Objective re-injection after compaction failed: {_tc_err}")
                    virtual_history.clear()
                    _compact_parts = [
                        f"[SYSTEM: CONTEXT AUTO-COMPACTED ({pre_gen_fill:.1f}% >= {threshold_pct:.0f}%)]",
                        "Previous conversation and tool executions were summarized to prevent server disconnect:",
                        "",
                        history_summary,
                    ]
                    if _persisted_obj_block:
                        _compact_parts += ["", _persisted_obj_block]
                    _compact_parts += ["", "Continue your task based on this summary. If finished, output <done/>."]
                    virtual_history.append(SimpleNamespace(
                        sender_type="user",
                        content="\n".join(_compact_parts),
                    ))
                    ASCIIColors.success(f"[{self.name}] 📝 Compacted virtual history into concise state summary.")
                    # Also refresh the system prompt so the tiered blocks reflect
                    # the post-compression state (objectives survive verbatim).
                    try:
                        if _persisted_obj_block and _persisted_obj_block not in stable_system_prompt:
                            stable_system_prompt = stable_system_prompt + "\n\n" + _persisted_obj_block
                    except Exception:
                        pass

                if streaming_callback and event_mode.has_callbacks and not event_mode.is_silent:
                    try:
                        streaming_callback(
                            f"\n\n🧹 [Context Health Guard: {pre_gen_fill:.1f}% >= {threshold_pct:.0f}%] "
                            f"Locked {len(files_to_lock)} file(s) and compacted history to prevent backend disconnect.\n\n",
                            MSG_TYPE.MSG_TYPE_INFO,
                            {"type": "context_compression", "locked_files": files_to_lock, "fill_pct": pre_gen_fill}
                        )
                    except Exception:
                        pass

                # Re-calculate workspace context block and telemetry after compaction
                ws_ctx = self._build_workspace_context_block() if hasattr(self, '_build_workspace_context_block') else ""
                pre_gen_telemetry = self._calculate_context_telemetry(
                    stable_system_prompt, base_conversation, ws_ctx, virtual_history,
                    native_tools_schema=_telemetry_native_schema,
                )
                pre_gen_fill = pre_gen_telemetry.get("fill_percentage", 0.0)
                ASCIIColors.info(f"[{self.name}] ✅ Post-compaction context fill: {pre_gen_fill:.1f}% ({pre_gen_telemetry.get('total', 0):,} tokens).")

            if pre_gen_fill > 98.0 and round_count == 1:
                ASCIIColors.error(f"[{self.name}] 🛑 CONTEXT WINDOW EXHAUSTED ({pre_gen_fill:.1f}% fill). Cannot generate — the system prompt + workspace context exceeds the model's context window ({pre_gen_telemetry.get('total', 0):,} / {pre_gen_telemetry.get('max_tokens', 0):,} tokens). Refusing to generate to prevent silent empty-response exit.")

                if streaming_callback:
                    try:
                        diagnostic_msg = (
                            f"\n⚠️ **Context Window Exhausted** ({pre_gen_fill:.1f}% fill)\n\n"
                            f"The combined system prompt, workspace tree, and loaded file contents "
                            f"({pre_gen_telemetry.get('total', 0):,} tokens) exceed your model's context "
                            f"window ({pre_gen_telemetry.get('max_tokens', 0):,} tokens).\n\n"
                            f"**Breakdown:**\n"
                            f"- System Prompt: {pre_gen_telemetry.get('system_prompt', 0):,} tokens\n"
                            f"- History: {pre_gen_telemetry.get('history', 0):,} tokens\n"
                            f"- Workspace Tree: {pre_gen_telemetry.get('workspace_tree', 0):,} tokens\n"
                            f"- Loaded Files: {pre_gen_telemetry.get('loaded_contents', 0):,} tokens\n"
                            f"- Virtual History: {pre_gen_telemetry.get('virtual_history', 0):,} tokens\n\n"
                            f"**Suggested actions:**\n"
                            f"1. Use `/clear-files` to unload all files from context\n"
                            f"2. Use `/clear-history` to clear conversation history\n"
                            f"3. Lock or hide large directories (e.g., `exports/`)\n"
                            f"4. Switch to a model with a larger context window\n"
                        )
                        streaming_callback(diagnostic_msg, MSG_TYPE.MSG_TYPE_CHUNK, {})
                    except Exception:
                        pass

                final_response = (
                    f"[Context Window Exhausted: The system prompt + workspace context ({pre_gen_telemetry.get('total', 0):,} tokens) "
                    f"exceeds the model's context window ({pre_gen_telemetry.get('max_tokens', 0):,} tokens). "
                    f"Please unload files, clear history, or use a model with a larger context window.]"
                )
                break

            if hasattr(self.lollms_client, 'llm') and hasattr(self.lollms_client.llm, 'reset_cancel'):
                try:
                    self.lollms_client.llm.reset_cancel()
                except Exception:
                    pass

            # MIDAUTH: drain any user messages typed while the turn was running.
            # They were enqueued from another thread via `inject_user_message()`
            # and are appended here as ordinary user turns so the model sees
            # them on the very next round.
            pending = self._drain_pending_user_injections()
            if pending:
                if virtual_history and virtual_history[-1].sender_type == "assistant":
                    pass  # an assistant message is already represented; append below
                for text in pending:
                    virtual_history.append(SimpleNamespace(
                        sender_type="user",
                        content=text,
                    ))

            messages = [{"role": "system", "content": stable_system_prompt}]
            messages.extend(base_conversation)

            for vh in virtual_history:
                role = "user" if vh.sender_type == "user" else "assistant"
                messages.append({"role": role, "content": vh.content})

            if round_count > 1:
                if not virtual_history or virtual_history[-1].sender_type == "assistant":
                    messages.append({"role": "user", "content": "[SYSTEM: Continue your task.]"})

            chronicle_block = self._build_turn_chronicle_block(tool_calls_this_turn, tool_results_this_turn)
            effective_system_prompt = stable_system_prompt + chronicle_block if chronicle_block else stable_system_prompt

            context_adapter = _HistoryContextAdapter(self, effective_system_prompt)
            messages = HistoryManager.export(
                context=context_adapter,
                format_type="openai_chat",
                branch=base_conversation,
                virtual_history=virtual_history,
                system_prompt_override=effective_system_prompt
            )

            if getattr(self, 'debug_mode', False):
                try:
                    debug_dir = self._resolved_workspace / ".lollms/lollms_code" / "_debug_dumps"
                    debug_dir.mkdir(parents=True, exist_ok=True)
                    short_log_path = debug_dir / f"prompt_dump_round_{round_count}_shortened.md"

                    with open(short_log_path, "w", encoding="utf-8") as f:
                        f.write(f"# 🐛 Round {round_count} - Shortened Prompt Dump\n\n")
                        for i, msg in enumerate(messages):
                            role = msg.get("role", "unknown").upper()
                            content = msg.get("content", "")
                            if isinstance(content, list):
                                content = "\n".join([item.get("text", "") for item in content if isinstance(item, dict) and item.get("type") == "text"])
                            if not isinstance(content, str):
                                content = str(content)
                            if len(content) > 1000:
                                short_content = content[:500] + "\n\n[... truncated ...]\n\n" + content[-500:]
                            else:
                                short_content = content
                            f.write(f"## MSG [{i}] - {role}\n\n")
                            f.write(f"```\n{short_content}\n```\n\n")
                except Exception as debug_err:
                    ASCIIColors.warning(f"Failed to write shortened debug log: {debug_err}")

            if getattr(self, 'debug_mode', False):
                try:
                    debug_dir = self._resolved_workspace / ".lollms/lollms_code" / "_debug_dumps"
                    debug_dir.mkdir(parents=True, exist_ok=True)
                    full_log_path = debug_dir / f"full_prompt_round_{round_count}.log"

                    with open(full_log_path, "w", encoding="utf-8") as f:
                        f.write("="*80 + "\n")
                        f.write(f"🐛 [DEBUG] ROUND {round_count} - FULL PROMPT\n")
                        f.write("="*80 + "\n")
                        for i, msg in enumerate(messages):
                            role = msg.get("role", "unknown").upper()
                            content = msg.get("content", "")
                            f.write(f"\n--- MSG [{i}] ROLE: {role} ---\n")
                            if isinstance(content, list):
                                for item in content:
                                    if isinstance(item, dict) and item.get("type") == "text":
                                        f.write(item.get("text", "") + "\n")
                                    elif isinstance(item, dict) and item.get("type") == "image_url":
                                        f.write("[IMAGE ATTACHED]\n")
                                    else:
                                        f.write(str(item) + "\n")
                            else:
                                f.write(str(content) + "\n")
                        f.write("\n" + "="*80 + "\n")
                except Exception as debug_err:
                    ASCIIColors.warning(f"Failed to write full prompt log: {debug_err}")

            messages = _normalize_messages(messages)

            # Keep the crop helper's "used tokens" estimate in sync with the
            # actual prompt being sent to the model (system + history + tool
            # results). This is what makes dynamic RAG cropping responsive to
            # the real context fill level rather than the initial user prompt.
            try:
                _snapshot_text = "\n".join(
                    str(m.get("content", ""))
                    for m in messages
                    if isinstance(m, dict) and isinstance(m.get("content"), str)
                )
                object.__setattr__(self, '_current_full_prompt_snapshot', _snapshot_text)
            except Exception:
                pass

            pending_vlm = getattr(self, '_pending_vlm_images', [])
            if pending_vlm:
                last_user_idx = None
                for i in range(len(messages) - 1, -1, -1):
                    if messages[i].get("role") == "user":
                        last_user_idx = i
                        break
                if last_user_idx is not None:
                    orig_content = messages[last_user_idx].get("content", "")
                    if isinstance(orig_content, str):
                        content_blocks = [{"type": "text", "text": orig_content}]
                    elif isinstance(orig_content, list):
                        content_blocks = list(orig_content)
                    else:
                        content_blocks = [{"type": "text", "text": str(orig_content)}]
                    content_blocks.extend(pending_vlm)
                    messages[last_user_idx]["content"] = content_blocks
                object.__setattr__(self, '_pending_vlm_images', [])

            ss = _AgentStreamState(
                callback=streaming_callback,
                event_mode=event_mode,
                workspace_path=self._resolved_workspace
            )

            raw_llm_output_buffer = ""
            def _inline_relay(chunk, msg_type=None, meta=None):
                nonlocal raw_llm_output_buffer
                if self.is_generation_cancelled():
                    return False
                if msg_type is not None and msg_type != MSG_TYPE.MSG_TYPE_CHUNK:
                    return ss._cb(chunk, msg_type, meta) if streaming_callback else True
                if isinstance(chunk, str):
                    raw_llm_output_buffer += chunk
                    if meta and meta.get("live_tool_chunk"):
                        return True
                    if meta and meta.get("was_processed"):
                        return True
                    return ss.feed(chunk)
                return True

            gen_kwargs = {k: v for k, v in kwargs.items() if k not in ("streaming_callback", "temperature", "n_predict", "stream", "think", "reasoning_effort", "reasoning_summary")}

            # Auto Max Generation Tokens resolution:
            # If n_predict or max_tokens_per_turn <= 0 (Auto), calculate safe max remaining context window
            resolved_n_predict = n_predict if (n_predict is not None and n_predict > 0) else self.max_tokens_per_turn
            if resolved_n_predict <= 0:
                max_ctx = 8192
                if self.lollms_client and hasattr(self.lollms_client, "get_ctx_size"):
                    max_ctx = self.lollms_client.get_ctx_size() or 8192
                prompt_used = pre_gen_telemetry.get("total", 0) if "pre_gen_telemetry" in locals() else 2048
                available_tokens = max(1024, max_ctx - prompt_used - 256)
                resolved_n_predict = available_tokens

            gen_kwargs["n_predict"] = resolved_n_predict

            # ── Two-tier tooling: forward native tools when the binding supports it ──
            # When native tool calling is active, the binding's internal loop
            # (_tool_loop) executes the calls and returns the model's native
            # tool_calls translated back into lollms <tool> XML, which the
            # existing stream parser below still consumes. When native is NOT
            # supported, we fall through to the custom XML doctrine the system
            # prompt already advertises (no tools are forwarded).
            if _native_tools_enabled and active_tools:
                try:
                    _native_schema = self.lollms_client.llm.tools_specs_to_openai_schema(active_tools)
                except Exception as _schema_err:
                    trace_exception(_schema_err)
                    _native_schema = None
                if _native_schema:
                    gen_kwargs.setdefault("tools", _native_schema)
                    gen_kwargs.setdefault("tool_choice", "auto")
                    gen_kwargs.setdefault("max_tool_rounds", 8)

            # Auto Temperature resolution:
            # If temperature is None or auto, dynamically adapt: 0.15 for code/tools/patches, 0.7 for conversation
            if active_temperature is None:
                has_code_intent = bool(ss.artifact_trigger or ss.tool_trigger or "<artifact" in raw_llm_output_buffer or "<tool" in raw_llm_output_buffer)
                gen_kwargs["temperature"] = 0.15 if has_code_intent else 0.7
            else:
                gen_kwargs["temperature"] = active_temperature
            if think is not None:
                gen_kwargs["think"] = think
            if reasoning_effort is not None:
                gen_kwargs["reasoning_effort"] = reasoning_effort
            if reasoning_summary is not None:
                gen_kwargs["reasoning_summary"] = reasoning_summary

            if dynamic_effort:
                gen_kwargs["reasoning_effort"] = active_reasoning_effort
                gen_kwargs["think"] = active_think_flag

            ASCIIColors.debug(
                f"[LollmsPersonality.chat] Round {round_count}: think={gen_kwargs.get('think')}, "
                f"reasoning_effort={gen_kwargs.get('reasoning_effort')}"
            )

            _max_retries = 2
            _retry_delay = 1.0
            _generation_succeeded = False
            round_connection_error = None

            # Detect the specific "empty final answer" server body ONCE per
            # turn so we can flip think=True on the retry and stop the
            # 500 loop before the connection-error circuit breaker fires.
            _empty_answer_retry_done = False

            for _retry_attempt in range(_max_retries):
                try:
                    gen_res = self.lollms_client.generate_from_messages(
                        messages=messages,
                        stream=True,
                        streaming_callback=_inline_relay,
                        **gen_kwargs
                    )
                    if isinstance(gen_res, dict):
                        is_conn_dict, conn_reason_dict = _core_is_connection_or_server_error(gen_res)
                        if is_conn_dict:
                            _body = str(gen_res.get("server_body") or gen_res.get("message") or "").lower()
                            _is_empty_answer = (
                                "empty final answer" in _body
                                or "tool loop completed" in _body
                            )
                            if _is_empty_answer and not _empty_answer_retry_done:
                                # Recoverable: retry ONCE with think=True so
                                # the server surfaces the reasoning instead of
                                # 500-ing. Do NOT raise; do NOT trip the
                                # connection-error breaker.
                                _empty_answer_retry_done = True
                                ASCIIColors.warning(
                                    f"[{self.name}] Backend 'empty final answer' "
                                    "500 detected. retrying once with think=True."
                                )
                                gen_kwargs["think"] = True
                                gen_kwargs["reasoning_effort"] = (
                                    gen_kwargs.get("reasoning_effort") or "medium"
                                )
                                ss = _AgentStreamState(callback=streaming_callback, event_mode=event_mode)
                                continue
                            round_connection_error = conn_reason_dict
                            raise ConnectionError(conn_reason_dict)

                    if hasattr(self.lollms_client, 'llm') and hasattr(self.lollms_client.llm, 'flush_stream'):
                        try:
                            self.lollms_client.llm.flush_stream()
                        except Exception:
                            pass
                    _generation_succeeded = True
                    break
                except Exception as gen_err:
                    if self.is_generation_cancelled():
                        was_cancelled = True
                        break

                    is_conn, conn_reason = _core_is_connection_or_server_error(gen_err)
                    if is_conn:
                        round_connection_error = conn_reason

                    ss.completed_actions = []
                    ss._is_accumulating_tool = False
                    ss._is_accumulating_artifact = False
                    ss._is_accumulating_context = False
                    ss._tool_buffer = ""
                    ss._pending_buffer = ""

                    if is_conn and _retry_attempt < _max_retries - 1:
                        ASCIIColors.warning(f"[{self.name}] Transient network error during generation (attempt {_retry_attempt + 1}/{_max_retries}): {conn_reason}")
                        try:
                            import time as _time
                            _time.sleep(_retry_delay)
                        except Exception:
                            pass
                        _retry_delay *= 2
                        ss = _AgentStreamState(callback=streaming_callback, event_mode=event_mode)
                        continue
                    else:
                        break

            if was_cancelled:
                break

            # ── 🛑 BROKEN SERVER & CONSECUTIVE CONNECTION ERROR CIRCUIT BREAKER ──
            if not _generation_succeeded or round_connection_error:
                if not round_connection_error:
                    is_conn_raw, conn_reason_raw = _core_is_connection_or_server_error(raw_llm_output_buffer)
                    if is_conn_raw:
                        round_connection_error = conn_reason_raw

                if round_connection_error:
                    consecutive_connection_errors += 1
                    last_connection_error_desc = round_connection_error
                    ASCIIColors.warning(
                        f"[{self.name}] ⚠️ LLM Server connection failure on round {round_count} "
                        f"(consecutive failures: {consecutive_connection_errors}/3): {round_connection_error}"
                    )

                    if consecutive_connection_errors >= 3:
                        ASCIIColors.error(
                            f"[{self.name}] 🛑 Server unreachable for 3 consecutive rounds ({last_connection_error_desc}). "
                            f"Aborting agentic loop immediately to preserve round budget."
                        )
                        final_response = (
                            f"❌ **Server Connection Failure**: Unable to communicate with the LLM backend after 3 consecutive failed attempts.\n\n"
                            f"**Details**: {last_connection_error_desc}\n\n"
                            f"**Action Required**: The LLM server is unresponsive or disconnected. "
                            f"Please check that your backend engine (Ollama, vLLM, OpenAI, LoLLMs, etc.) is running, reachable, and has sufficient memory."
                        )
                        if streaming_callback and event_mode.has_callbacks and not event_mode.is_silent:
                            try:
                                streaming_callback("", MSG_TYPE.MSG_TYPE_ROUND_END, {
                                    "round_id": round_count,
                                    "status": "connection_error"
                                })
                            except Exception:
                                pass
                        break

                    try:
                        import time as _time
                        _time.sleep(2.0)
                    except Exception:
                        pass
                    virtual_history.append(SimpleNamespace(
                        sender_type="user",
                        content=f"[SYSTEM: Server connection error on round {round_count} ({last_connection_error_desc}). Retrying attempt {consecutive_connection_errors + 1}/3...]"
                    ))
                    continue
                else:
                    ASCIIColors.error(f"[{self.name}] Generation failed on round {round_count}.")
                    final_response = "[Generation error: The LLM failed to produce a response.]"
                    break
            else:
                consecutive_connection_errors = 0

            if self.is_generation_cancelled():
                was_cancelled = True
                if streaming_callback and event_mode.has_callbacks and not event_mode.is_silent:
                    try:
                        streaming_callback("", MSG_TYPE.MSG_TYPE_ROUND_END, {
                            "round_id": round_count,
                            "status": "cancelled"
                        })
                    except Exception:
                        pass
                break

            if getattr(self, 'debug_mode', False) and raw_llm_output_buffer:
                try:
                    debug_dir = self._resolved_workspace / ".lollms/lollms_code" / "_debug_dumps"
                    debug_dir.mkdir(parents=True, exist_ok=True)
                    raw_output_log_path = debug_dir / f"raw_llm_output_round_{round_count}.log"

                    with open(raw_output_log_path, "w", encoding="utf-8") as f:
                        f.write("="*80 + "\n")
                        f.write(f"🐛 [DEBUG] ROUND {round_count} - RAW LLM STREAM OUTPUT\n")
                        f.write("="*80 + "\n\n")
                        f.write(raw_llm_output_buffer)
                        f.write("\n\n" + "="*80 + "\n")
                except Exception as debug_err:
                    ASCIIColors.warning(f"Failed to write raw LLM output log: {debug_err}")

            ss.flush_remaining_buffer()

            has_truncated_artifact = False
            truncated_artifact_title = None

            if is_greeting and not enforce_end_tag:
                # 🛡️ GREETING IMMUNITY SHIELD: Completely discard any unprompted tool calls or file writes
                if ss.completed_actions:
                    ASCIIColors.warning(f"[{self.name}] 🛡️ Blocked {len(ss.completed_actions)} unprompted hallucinated action(s) on greeting '{cleaned_prompt}'.")
                    ss.completed_actions = []
                final_response = self._personalized_greeting()
                if streaming_callback:
                    streaming_callback(final_response, MSG_TYPE.MSG_TYPE_CHUNK, {})
                break

            # ── 🚫 ASK-FOR-CODE GUARD (personality loop) ──
            # A small model often answers "Please provide the code…" even
            # though read tools are mounted and it sits INSIDE the workspace.
            # It may or may not remember to emit <done/> — so this guard is
            # NOT gated on terminator detection: an un-terminated "give me the
            # code" reply is the *most* common form (the generic no-<done/>
            # continuation below would otherwise just nudge for a tag).
            # Nudge the model to scout instead (max 2 nudges).
            if not ss.completed_actions:
                try:
                    from lollms_client.lollms_discussion._mixin_chat import (
                        _ASK_USER_FOR_CODE_RE, _READ_EVIDENCE_TOOL_RE,
                    )
                    _p_text = re.sub(
                        r'(?i)</*\s*(?:done|end)\s*/?\s*>', '', ss.get_clean_text() or ""
                    ).strip()
                    _p_tools = active_tools if isinstance(active_tools, dict) else (active_tools or {})
                    _p_read_tools = [
                        str(n) for n in (_p_tools.keys() if isinstance(_p_tools, dict) else _p_tools)
                        if _READ_EVIDENCE_TOOL_RE.search(str(n))
                    ]
                    _p_n = int(getattr(self, "_ask_code_nudges", 0))
                    if (
                        _p_text
                        and _ASK_USER_FOR_CODE_RE.search(_p_text)
                        and _p_read_tools
                        and _p_n < 2
                    ):
                        object.__setattr__(self, "_ask_code_nudges", _p_n + 1)
                        ASCIIColors.warning(
                            f"[{self.name}] Model asked the user for code while "
                            f"{len(_p_read_tools)} read tool(s) are mounted — "
                            f"injecting scout correction ({_p_n + 1}/2)."
                        )
                        virtual_history.append(SimpleNamespace(
                            sender_type="assistant",
                            content=_p_text[:1500] or "[asked the user for code]",
                        ))
                        virtual_history.append(SimpleNamespace(
                            sender_type="user",
                            content=(
                                "[SYSTEM: INVALID ANSWER — YOU ASKED THE USER FOR CODE YOU "
                                "CAN READ YOURSELF. You are INSIDE the workspace. Do NOT ask "
                                "the user to paste a file or say where the code is. "
                                f"You have these read tools mounted: {', '.join(_p_read_tools[:6])}. "
                                "Call them NOW (e.g. `<tool name=\"tool_list_files\"><directory>.</directory></tool>` "
                                "or `<tool name=\"tool_show_workspace_tree\"><folder>.</folder></tool>`) "
                                "and answer from what you actually read. Do not emit <done/> before "
                                "you have read something.]"
                            ),
                        ))
                        continue
                except Exception as _p_ask_exc:
                    ASCIIColors.warning(
                        f"[{self.name}] ask-for-code guard error: {type(_p_ask_exc).__name__}: {_p_ask_exc}"
                    )

            if ss.was_done_detected():
                final_response = re.sub(r'(?i)</*\s*(?:done|end)\s*/?\s*>', '', ss.get_clean_text()).strip()
                final_response = _collapse_stream_repetition(final_response, final=True)

                if ss.completed_actions:
                    virtual_history.append(SimpleNamespace(sender_type="assistant", content=ss.get_clean_text()))
                    files_before = self._take_workspace_snapshot()
                    action_reports = []
                    actions_executed_count = 0
                    has_truncated_artifact = False
                    truncated_artifact_title = None

                    for action in ss.completed_actions:
                        if action["type"] == "tool":
                            tool_call_json_str = action["json"]
                            try:
                                call_data = json.loads(tool_call_json_str)
                                tool_name = call_data.get("name", "")
                                tool_params = call_data.get("parameters", {})
                                _is_observation_tool = tool_name in _REPEATABLE_OBSERVATION_TOOLS

                                if not active_tools or tool_name not in active_tools:
                                    action_reports.append(f"Tool '{tool_name}' not available. Use one of: {list(active_tools.keys())}")
                                    continue

                                is_shell_tool = tool_name == "tool_execute_shell_command"
                                file_name = ""
                                if is_shell_tool:
                                    command_str = self._normalize_shell_command(tool_params.get("command", ""))
                                    context_aware_sig = f"{tool_name}::{command_str}"
                                else:
                                    # Whitespace collapse over the whole payload makes a
                                    # re-indented edit look like a verbatim repeat. Collapse
                                    # only small scalar base params; keep `content` VERBATIM.
                                    _collapse_keys = {"file_name", "path", "file_path", "directory",
                                                      "folder", "page_or_sheet", "pattern"}
                                    normalized_params = {
                                        k: (re.sub(r"\s+", " ", v).strip()
                                            if isinstance(v, str) and k in _collapse_keys else v)
                                        for k, v in tool_params.items()
                                    }
                                    param_sig = json.dumps(normalized_params, sort_keys=True, default=str)
                                    context_aware_sig = f"{tool_name}::{param_sig}"
                                    file_name = tool_params.get("file_name", "")

                                    stripped_params = dict(normalized_params)
                                    if "page_or_sheet" in stripped_params:
                                        stripped_params.pop("page_or_sheet", None)
                                    if "max_chars" in stripped_params:
                                        stripped_params.pop("max_chars", None)
                                    stripped_sig = f"{tool_name}::{json.dumps(stripped_params, sort_keys=True, default=str)}"

                                    if (
                                        tool_name not in _REPEATABLE_OBSERVATION_TOOLS
                                        and tool_name not in _NON_IDEMPOTENT_TOOLS
                                        and stripped_sig in successful_tool_signatures
                                    ):
                                        action_reports.append(f"Repetitive call to '{tool_name}' with identical file/base parameters blocked. Output already in context. If you need a different page or sheet, change the page_or_sheet parameter.")
                                        continue
# Side-effecting tools legitimately repeat (edit → rebuild →
                                # rebuild again); deduping them by signature is a false loop.
                                if tool_name in _REPEATABLE_OBSERVATION_TOOLS or tool_name in _NON_IDEMPOTENT_TOOLS:
                                    pass
                                elif context_aware_sig in successful_tool_signatures:
                                    action_reports.append(f"Repetitive call to '{tool_name}' with identical parameters blocked. Output already in context.")
                                    continue

                                # CONSECUTIVE-DUPLICATE guard: the model sometimes emits the
                                # same call twice in a row (two identical `cargo build`
                                # jobs). Block the second and say so; any *different* call
                                # in between resets the guard.
                                if context_aware_sig == _last_dispatched_sig[0]:
                                    action_reports.append(
                                        f"Duplicate call to '{tool_name}' with identical parameters blocked — "
                                        f"you already just dispatched this exact call. Its result is in context. "
                                        f"Do something DIFFERENT next (read the result, or edit a file)."
                                    )
                                    continue
                                _last_dispatched_sig[0] = context_aware_sig

                                if file_name and tool_name in ("tool_read_document_content", "tool_inspect_document", "tool_grep_document"):

                                    file_tool_key = f"__file_consumed__::{tool_name}::{file_name}"
                                    if file_tool_key in successful_tool_signatures:
                                        action_reports.append(
                                            f"🛑 BLOCKED: You have already read '{file_name}' via '{tool_name}'. The tool returned truncated output, meaning the PDF extraction may be limited. "
                                            f"Retrying with different page ranges will NOT help — the extraction returns the same pages. "
                                            f"Do NOT call this tool again for this file. Instead, proceed with what you have, or inform the user that the PDF cannot be fully read."
                                        )
                                        continue

                                # ── 🛑 FAILURE LOOP GUARD (PRE-EXECUTION) ──
                                fail_count = failed_tool_signatures.get(context_aware_sig, 0)
                                if fail_count >= 2:
                                    # Name the tool's required parameters so the message is
                                    # actionable for a 4B model — "adapt your approach" is not.
                                    _req_hint = ""
                                    try:
                                        _tspec = active_tools.get(tool_name) or {}
                                        _reqs = [
                                            p.get("name") for p in (_tspec.get("parameters") or [])
                                            if isinstance(p, dict) and p.get("name") and not p.get("optional")
                                        ]
                                        if _reqs:
                                            _req_hint = (
                                                f" This tool requires: {', '.join(_reqs)} — supply a real non-empty value. "
                                            )
                                    except Exception:
                                        pass
                                    rep_msg = (
                                        f"🛑 BLOCKED: Tool '{tool_name}' with identical parameters has already failed {fail_count} times in this turn. "
                                        f"Execution was blocked to prevent an infinite loop.{_req_hint}"
                                        f"Do NOT call this tool again with the same parameters. Adapt your approach or inform the user."
                                    )
                                    action_reports.append(rep_msg)
                                    if (event_mode.has_callbacks or event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE)) and streaming_callback:
                                        try:
                                            streaming_callback("", MSG_TYPE.MSG_TYPE_TOOL_END, {
                                                "tool_name": tool_name,
                                                "parameters": tool_params,
                                                "success": False,
                                                "output": None,
                                                "error": rep_msg
                                            })
                                        except Exception:
                                            pass
                                    continue

                                # NOTE: TOOL_START was already emitted by _AgentStreamState at
                                # parse time (single source of truth). Emitting it again here
                                # would print the parameter table TWICE per tool call.
                                try:
                                    tool_res = self._execute_tool(tool_name, tool_params, active_tools)
                                except Exception as exec_crash:
                                    failed_tool_signatures[context_aware_sig] = failed_tool_signatures.get(context_aware_sig, 0) + 1
                                    raise

                                try:
                                    vlm_images = self._inject_tool_images_for_vlm(tool_res)
                                    if vlm_images:
                                        if not hasattr(self, '_pending_vlm_images'):
                                            object.__setattr__(self, '_pending_vlm_images', [])
                                        if tool_name == "tool_computer_screenshot":
                                            self._pending_vlm_images = vlm_images
                                        else:
                                            self._pending_vlm_images.extend(vlm_images)
                                except Exception as inj_err:
                                    ASCIIColors.warning(f"[{self.name}] VLM image injection failed for '{tool_name}': {inj_err}")

                                inner_res = tool_res.get("output", tool_res) if isinstance(tool_res, dict) else tool_res
                                is_failure = (
                                    (isinstance(tool_res, dict) and tool_res.get("success") is False)
                                    or (isinstance(inner_res, dict) and inner_res.get("success") is False)
                                    or (isinstance(tool_res, dict) and tool_res.get("status_code", 200) not in (200, 201))
                                    or (isinstance(inner_res, dict) and inner_res.get("status_code", 200) not in (200, 201))
                                    or (isinstance(tool_res, dict) and bool(tool_res.get("error")))
                                    or (isinstance(inner_res, dict) and bool(inner_res.get("error")) and not inner_res.get("success", True))
                                    or (isinstance(tool_res, dict) and tool_res.get("return_code") is not None and tool_res.get("return_code") != 0)
                                    or (isinstance(inner_res, dict) and inner_res.get("return_code") is not None and inner_res.get("return_code") != 0)
                                )
                                tool_success = not is_failure

                                if tool_success:
                                    successful_tool_signatures.add(context_aware_sig)
                                    if context_aware_sig in failed_tool_signatures:
                                        del failed_tool_signatures[context_aware_sig]
                                else:
                                    failed_tool_signatures[context_aware_sig] = failed_tool_signatures.get(context_aware_sig, 0) + 1
                                    if is_shell_tool:
                                        err_lower = str(tool_res.get("error", "") if isinstance(tool_res, dict) else tool_res).lower()
                                        if "not recognized" in err_lower or "no such file" in err_lower or "cannot find" in err_lower:
                                            action_reports.append(
                                                f"⚠️ SHELL SYNTAX CORRECTION: Your command '{tool_params.get('command', '')}' was rejected by the shell. "
                                                f"The command string itself is malformed — it likely contains a hallucinated prompt prefix (e.g. a leading '$', '>' or 'PS>') "
                                                f"or an invalid path separator. Re-emit the tool call with a CLEAN command: no '$' prefix, no prompt symbols, "
                                                f"use forward slashes or escaped backslashes for paths."
                                            )
                                    if self._failure_memory:
                                        try:
                                            if hasattr(self._failure_memory, "record_failure_by_signature"):
                                                self._failure_memory.record_failure_by_signature(context_aware_sig, str(tool_res.get("error", "")))
                                            elif hasattr(self._failure_memory, "_signatures"):
                                                self._failure_memory._signatures.add(context_aware_sig)
                                        except Exception:
                                            pass

                                if tool_success and tool_name in ("tool_create_skill", "tool_update_skill"):
                                    if isinstance(tool_res, dict):
                                        output_vis = tool_params.get("output_visibility", "context").lower()
                                        skill_title = tool_params.get("title", tool_params.get("skill_name", ""))
                                        if output_vis == "artefact" and skill_title:
                                            try:
                                                from lollms_client.lollms_artefact import ArtefactVisibility
                                                self._execute_context_visibility("lock_file", f"skills/{skill_title}.md")
                                                tool_res["output"] = tool_res.get("output", "") + f"\n\n[SYSTEM: Skill '{skill_title}' saved as an artefact [U]. It will not consume context space until you explicitly unlock it.]"
                                            except Exception:
                                                pass

                                tool_calls_this_turn.append({"round": round_count, "name": tool_name, "parameters": tool_params})
                                tool_results_this_turn.append({"round": round_count, "name": tool_name, "result": tool_res, "success": tool_success})
                                clean_result_str = _sanitize_tool_result(tool_res, client=self.lollms_client)

                                if tool_success and tool_name == "tool_load_skill":
                                    report_part = (
                                        f"=== ✅ TOOL RESULT: {tool_name} ===\n"
                                        f"<tool_result name=\"{tool_name}\" status=\"SUCCESS\">\n{clean_result_str}\n</tool_result>\n\n"
                                        f"[SYSTEM DIRECTIVE: The skill methodology has been loaded into your context above. "
                                        f"You have fulfilled the Skill-First mandate. DO NOT call tool_load_skill again. "
                                        f"You MUST now proceed directly to executing Phase 1 of the skill protocol (scan the workspace and emit `<artifact name=\"classes.md\">` and `<artifact name=\"mapping.md\">`).]"
                                    )
                                elif tool_success and tool_name in ("tool_execute_python_file", "tool_execute_python_code", "tool_execute_shell_command"):
                                    # A shell command that timed out of the foreground
                                    # window is PROMOTED to a background job: its output
                                    # has NOT been returned yet. Telling the model
                                    # "the task is DONE" here makes small models stop
                                    # and silently lose the build/test result.
                                    _pending_job_id = ""
                                    if isinstance(tool_res, dict) and (
                                        tool_res.get("waiting_for_result")
                                        or tool_res.get("auto_promoted")
                                        or tool_res.get("mode") == "background"
                                    ):
                                        _still_running = str(tool_res.get("status") or "") == "running"
                                        _pending_job_id = str(tool_res.get("job_id") or "")
                                        if _still_running and _pending_job_id:
                                            report_part = (
                                                f"=== ⏳ TOOL RESULT: {tool_name} (RUNNING IN BACKGROUND) ===\n"
                                                f"<tool_result name=\"{tool_name}\" status=\"PENDING\">\n{clean_result_str}\n</tool_result>\n\n"
                                                f"[SYSTEM DIRECTIVE: This command did NOT finish in time — it is now "
                                                f"background job '{_pending_job_id}'. Its output is NOT in your "
                                                f"context yet. DO NOT report its result and DO NOT finish the task. "
                                                f"Your NEXT action MUST be `tool_poll_shell_job(job_id=\"{_pending_job_id}\", "
                                                f"wait_seconds=2)`, repeated until the status is completed/failed/killed, "
                                                f"then read the output with `tool_get_shell_job_result(job_id=\"{_pending_job_id}\")`.]"
                                            )
                                        else:
                                            # Already finished by the time we returned it.
                                            report_part = (
                                                f"=== ✅ TOOL RESULT: {tool_name} ===\n"
                                                f"<tool_result name=\"{tool_name}\" status=\"SUCCESS\">\n{clean_result_str}\n</tool_result>\n\n"
                                                f"[SYSTEM DIRECTIVE: The background job finished and its output is above. "
                                                f"Read it before deciding your next step.]"
                                            )
                                    else:
                                        report_part = (
                                            f"=== ✅ TOOL RESULT: {tool_name} ===\n"
                                            f"<tool_result name=\"{tool_name}\" status=\"SUCCESS\">\n{clean_result_str}\n</tool_result>\n\n"
                                            f"[SYSTEM DIRECTIVE: The execution completed successfully and its full output is above. "
                                            f"The task is DONE. Do NOT call this tool again. "
                                            f"Write your final summary to the user and emit `<done/>` on a new line NOW.]"
                                        )
                                elif tool_success:
                                    report_part = f"=== ✅ TOOL RESULT: {tool_name} ===\n<tool_result name=\"{tool_name}\" status=\"SUCCESS\">\n{clean_result_str}\n</tool_result>"
                                else:
                                    report_part = f"=== ❌ TOOL FAILED: {tool_name} ===\n<tool_result name=\"{tool_name}\" status=\"FAILED\">\n{clean_result_str}\n</tool_result>\n\n⚠️ **Error Analysis Guidance:** Read the error details above carefully to understand what failed. Fix the parameters or try an alternative approach."

                                action_reports.append(report_part)

                                if event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE) and streaming_callback:
                                    try:
                                        streaming_callback("", MSG_TYPE.MSG_TYPE_TOOL_END, {
                                            "tool_name": tool_name,
                                            "parameters": tool_params,
                                            "success": tool_success,
                                            "output": clean_result_str if tool_success else None,
                                            "error": None if tool_success else clean_result_str
                                        })
                                    except Exception as ex:
                                        ASCIIColors.warning(f"Failed to emit tool end: {ex}")
                            except Exception as e:
                                if getattr(self, 'debug_mode', False):
                                    self._dump_error(
                                        error=e,
                                        context_desc="Tool Execution Error",
                                        round_count=round_count,
                                        extra_data={"tool_name": tool_name, "parameters": tool_params, "raw_json": tool_call_json_str}
                                    )
                                action_reports.append(f"[Tool execution error: {e}]")

                        elif action["type"] == "artifact":
                            raw_artifact_xml = action["xml"]
                            was_truncated = action.get("was_truncated", False)
                            try:
                                attrs_match = re.search(r'<art(?:ifact|efact)[^>]*>', raw_artifact_xml, re.IGNORECASE)
                                attrs_str = attrs_match.group(0) if attrs_match else ""
                                body_match = re.search(r'<art(?:ifact|efact)[^>]*>(.*)</art(?:ifact|efact)>', raw_artifact_xml, re.DOTALL | re.IGNORECASE)

                                if not body_match:
                                    action_reports.append("❌ TRUNCATED ARTIFACT REJECTED. Missing closing tag. Retry generation.")
                                    continue

                                body_content = body_match.group(1).strip()

                                title = "artifact"
                                lang = "python"
                                operation_type = "full_rewrite"
                                resolved_art_type = "code"
                                for m in re.finditer(r'(\w+)=["\']([^"\']*)["\']', attrs_str):
                                    if m.group(1).lower() in ("name", "title"):
                                        title = m.group(2)
                                    elif m.group(1).lower() == "language":
                                        lang = m.group(2)
                                    elif m.group(1).lower() == "operation":
                                        operation_type = m.group(2).lower()
                                    elif m.group(1).lower() == "type":
                                        resolved_art_type = m.group(2).lower()

                                has_patch_markers = bool(
                                    re.search(r'^\s*<{5,10}\s*SEARCH\b', body_content, re.MULTILINE | re.IGNORECASE)
                                    or re.search(r'^\s*={5,10}\s*$', body_content, re.MULTILINE)
                                )
                                is_patch = ("<<<<<<< SEARCH" in body_content) or has_patch_markers
                                is_append = operation_type == "append"

                                # ── 🔪 UNIVERSAL TRUNCATION RECOVERY ──
                                # Save partial content up to the LAST COMPLETE
                                # LINE (never stop in the middle of a line), then
                                # mandate an `operation="append"` continuation —
                                # eliminating the "rewrite from scratch" loop
                                # that produced corrupt / re-truncated files.
                                if was_truncated and is_patch:
                                    # Patches must be complete — reject cleanly.
                                    has_truncated_artifact = True
                                    truncated_artifact_title = title
                                    action_reports.append(
                                        f"❌ SEARCH/REPLACE PATCH TRUNCATED for '{title}'. "
                                        f"The patch block was cut before completion. "
                                        f"Retry with a SMALLER SEARCH/REPLACE patch, or switch to a "
                                        f"full-file `<artifact>` create + append sequence."
                                    )
                                    continue

                                if was_truncated and not is_patch:
                                    saved_msg, _, _ = self._save_truncated_artifact_partial(
                                        title=title,
                                        lang=lang,
                                        art_type=resolved_art_type,
                                        body_content=body_content,
                                        is_append=is_append,
                                    )
                                    action_reports.append(saved_msg)
                                    has_truncated_artifact = True
                                    truncated_artifact_title = title
                                    # TEMPORARILY END THIS ROUND inside the same
                                    # <done/>-driven block: flush the append
                                    # directive to the model rather than
                                    # falling through to other actions.
                                    break

                                file_path = self._resolved_workspace / title
                                is_overwrite = file_path.exists()

                                if not is_append:
                                    git_block = self._enforce_git_safety(title, is_overwrite)
                                    if git_block:
                                        action_reports.append(git_block)
                                        continue

                                if event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                                    try:
                                        if streaming_callback and not is_internal_artefact_title(title):
                                            streaming_callback("", MSG_TYPE.MSG_TYPE_ARTEFACT_BUILD_START, {
                                                "title": title,
                                                "art_type": "code",
                                                "language": lang,
                                                "is_patch": is_patch,
                                                "operation": "patch" if is_patch else ("append" if is_append else "full_rewrite"),
                                                "execution_phase": True
                                            })
                                    except Exception:
                                        pass

                                if is_patch:
                                    if not file_path.exists():
                                        action_reports.append(f"[SYSTEM ERROR] File '{title}' not found. Cannot apply patch.")
                                        continue

                                    stripped_body = body_content.strip()
                                    if not stripped_body:
                                        action_reports.append(
                                            f"❌ SEARCH/REPLACE BLOCKED for {title}. The patch body is empty. "
                                            "You MUST provide a valid SEARCH/REPLACE block inside the <artifact> tag. "
                                            "Do not output an empty artifact. Retry immediately with the correct format."
                                        )
                                        has_truncated_artifact = True
                                        truncated_artifact_title = title
                                        continue

                                    original_content = file_path.read_text(encoding="utf-8", errors="ignore")
                                    try:
                                        patched_content = _ArtefactManager.apply_aider_patch(original_content, body_content)
                                        file_path.write_text(patched_content, encoding="utf-8")
                                        action_reports.append(f"✅ SEARCH/REPLACE applied successfully to {title}.")
                                        if self._artefact_manager:
                                            self._artefact_manager.update(title=title, new_content=patched_content, language=lang, bump_version=True, active=True)
                                    except Exception as patch_err:
                                        if getattr(self, 'debug_mode', False):
                                            self._dump_error(
                                                error=patch_err,
                                                context_desc="Artifact Patch Error (Block 1)",
                                                round_count=round_count,
                                                extra_data={"title": title, "original_length": len(original_content), "patch_body": body_content[:500]}
                                            )
                                        fail_msg = (
                                            f"❌ SEARCH/REPLACE FAILED for '{title}'. Error: {patch_err}\n"
                                            f"⚠️ CRITICAL LOOP RECOVERY INSTRUCTION:\n"
                                            f"The lines in your SEARCH block did not match the file on disk.\n"
                                            f"DO NOT retry with another guessed SEARCH block!\n"
                                            f"Instead, emit a FULL FILE REWRITE using standard <artifact> syntax:\n"
                                            f'<artifact name="{title}" type="{resolved_art_type}">\n'
                                            f"[Write the complete updated file content from line 1 to end]\n"
                                            f"</artifact>\n"
                                        )
                                        action_reports.append(fail_msg)
                                        has_truncated_artifact = True
                                        truncated_artifact_title = title
                                elif is_append:
                                    if not file_path.exists():
                                        action_reports.append(f"[SYSTEM ERROR] File '{title}' not found. Cannot append. Create it first without operation='append'.")
                                        continue

                                    append_body = self._normalize_artifact_body_for_write(body_content)
                                    if not append_body.strip():
                                        action_reports.append(f"❌ APPEND BLOCKED for {title}. The body is empty.")
                                        continue

                                    original_content = file_path.read_text(encoding="utf-8", errors="ignore")
                                    # Preserve the appended chunk verbatim. Insert a newline
                                    # separator ONLY when the file doesn't already end with one.
                                    sep = "\n" if self._needs_leading_newline(original_content) else ""
                                    new_content = original_content + sep + append_body
                                    if not new_content.endswith("\n"):
                                        new_content += "\n"

                                    file_path.write_text(new_content, encoding="utf-8")
                                    action_reports.append(f"✅ Content appended successfully to {title}.")
                                    if self._artefact_manager:
                                        self._artefact_manager.update(title=title, new_content=new_content, language=lang, bump_version=True, active=True)

                                    actions_executed_count += 1
                                    try:
                                        self._execute_context_visibility("lock_file", title)
                                    except Exception:
                                        pass
                                else:
                                    write_body = self._normalize_artifact_body_for_write(body_content)
                                    if not write_body.strip():
                                        action_reports.append(f"❌ FILE WRITE BLOCKED for {title}. Empty artifact body.")
                                        continue

                                    if has_patch_markers:
                                        action_reports.append(f"❌ FILE WRITE BLOCKED for {title}. Content contains raw patch markers (=======).")
                                        continue

                                    if not write_body.endswith("\n"):
                                        write_body += "\n"

                                    if self._artefact_manager:
                                        self._artefact_manager.add(title=title, artefact_type=resolved_art_type, content=write_body, language=lang, active=True)
                                    file_path = self._resolved_workspace / title
                                    file_path.parent.mkdir(parents=True, exist_ok=True)
                                    file_path.write_text(write_body, encoding="utf-8")
                                    action_reports.append(f"✅ File {title} created/updated successfully.")
                                    actions_executed_count += 1

                                    if (event_mode.has_callbacks or event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE)) and streaming_callback and not is_internal_artefact_title(title):
                                        try:
                                            streaming_callback("", MSG_TYPE.MSG_TYPE_ARTEFACT_BUILD_END, {
                                                "title": title,
                                                "art_type": resolved_art_type,
                                                "language": lang,
                                                "version": 1,
                                                "is_patch": False,
                                                "operation": "create",
                                                "content": body_content,
                                                "success": True,
                                                "error": None
                                            })
                                        except Exception:
                                            pass
                            except Exception as e:
                                if getattr(self, 'debug_mode', False):
                                    self._dump_error(
                                        error=e,
                                        context_desc="Artifact Processing Error",
                                        round_count=round_count,
                                        extra_data={"raw_xml": raw_artifact_xml}
                                    )
                                action_reports.append(f"[SYSTEM ERROR] Failed to process artifact tag: {e}")

                        elif action["type"] == "malformed_json":
                            raw_body = action.get("raw_body", "")
                            fail_msg = (
                                f"❌ MALFORMED TOOL CALL: The `<tool>` block could not be parsed.\n"
                                f"Raw payload:\n```\n{raw_body[:400]}\n```\n"
                                "Use the pure-XML tool format: the tool name goes in the `name` "
                                "attribute and each parameter is its own child tag with the RAW value "
                                "(no JSON, no quotes, no escaping):\n"
                                "`<tool name=\"tool_name\"><param>value</param></tool>`."
                            )
                            action_reports.append(fail_msg)
                            if (event_mode.has_callbacks or event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE)) and streaming_callback:
                                try:
                                    streaming_callback("", MSG_TYPE.MSG_TYPE_TOOL_END, {
                                        "tool_name": "malformed_tool_call",
                                        "parameters": {},
                                        "success": False,
                                        "output": None,
                                        "error": fail_msg
                                    })
                                except Exception:
                                    pass

                        elif action["type"] == "context":
                            tag_name = action["tag_name"]
                            raw_xml = action["xml"]
                            try:
                                if tag_name == "scratchpad_clear":
                                    action_reports.append(self._execute_scratchpad_clear())
                                    continue
                                if tag_name == "user_profile_clear":
                                    action_reports.append(self._execute_user_profile_clear())
                                    continue
                                if "scratchpad" in tag_name:
                                    body_match = re.search(r'<scratchpad_(?:append|patch)>(.*?)</scratchpad_(?:append|patch)>', raw_xml, re.DOTALL | re.IGNORECASE)
                                    body_content = body_match.group(1).strip() if body_match else ""
                                    action_reports.append(self._execute_scratchpad_update(tag_name, body_content))
                                    continue
                                if "user_profile_update" in tag_name:
                                    body_match = re.search(r'<user_profile_update>(.*?)</user_profile_update>', raw_xml, re.DOTALL | re.IGNORECASE)
                                    body_content = body_match.group(1).strip() if body_match else ""
                                    action_reports.append(self._execute_user_profile_update(body_content))
                                    continue
                                if tag_name in ("mem_new", "mem_update", "mem_load", "mem_delete", "mem_search", "mem_tag"):
                                    if not self.memory_manager:
                                        action_reports.append("[SYSTEM ERROR] Memory manager not initialized.")
                                        continue
                                    if tag_name == "mem_new":
                                        content_match = re.search(r'content="([^"]*)"', raw_xml) or re.search(r"content='([^']*)'", raw_xml)
                                        tags_match = re.search(r'tags="([^"]*)"', raw_xml) or re.search(r"tags='([^']*)'", raw_xml)
                                        level_match = re.search(r'level="([^"]*)"', raw_xml) or re.search(r"level='([^']*)'", raw_xml)
                                        body_match = re.search(r'<mem_new[^>]*>(.*?)</mem_new>', raw_xml, re.DOTALL | re.IGNORECASE)
                                        mem_content = content_match.group(1) if content_match else (body_match.group(1).strip() if body_match else "")
                                        mem_tags = tags_match.group(1).split(",") if tags_match else []
                                        mem_level = int(level_match.group(1)) if level_match else 1
                                        if mem_content:
                                            self.memory_manager.add(content=mem_content, tags=mem_tags, importance=0.85, level=mem_level)
                                            action_reports.append(f"✅ Memory saved successfully: {mem_content[:50]}...")
                                        else:
                                            action_reports.append("⚠️ Memory tag had empty content.")
                                    elif tag_name == "mem_update":
                                        id_match = re.search(r'id="([^"]*)"', raw_xml) or re.search(r"id='([^']*)'", raw_xml)
                                        content_match = re.search(r'content="([^"]*)"', raw_xml) or re.search(r"content='([^']*)'", raw_xml)
                                        body_match = re.search(r'<mem_update[^>]*>(.*?)</mem_update>', raw_xml, re.DOTALL | re.IGNORECASE)
                                        mem_id = id_match.group(1) if id_match else ""
                                        mem_content = content_match.group(1) if content_match else (body_match.group(1).strip() if body_match else "")
                                        if mem_id and mem_content:
                                            self.memory_manager.update(memory_id=mem_id, content=mem_content)
                                            action_reports.append(f"✅ Memory updated successfully: [{mem_id[:8]}]")
                                    elif tag_name == "mem_load":
                                        id_match = re.search(r'id="([^"]*)"', raw_xml) or re.search(r"id='([^']*)'", raw_xml)
                                        mem_id = id_match.group(1) if id_match else ""
                                        if mem_id:
                                            full_id = getattr(self.memory_manager, "_resolve_id", lambda x: x)(mem_id) or mem_id
                                            res = self.memory_manager.load_to_working(full_id)
                                            if res:
                                                action_reports.append(f"✅ Loaded memory [{res['id'][:8]}] into Working Memory: {res.get('content', '')}")
                                            else:
                                                action_reports.append(f"❌ Memory [{mem_id}] not found in Deep Memory.")
                                    elif tag_name == "mem_delete":
                                        id_match = re.search(r'id="([^"]*)"', raw_xml) or re.search(r"id='([^']*)'", raw_xml)
                                        mem_id = id_match.group(1) if id_match else ""
                                        if mem_id:
                                            full_id = getattr(self.memory_manager, "_resolve_id", lambda x: x)(mem_id) or mem_id
                                            self.memory_manager.delete(full_id)
                                            action_reports.append(f"✅ Archived/deleted memory [{mem_id[:8]}].")
                                    elif tag_name == "mem_search":
                                        q_match = re.search(r'query="([^"]*)"', raw_xml) or re.search(r"query='([^']*)'", raw_xml)
                                        search_q = q_match.group(1) if q_match else ""
                                        if search_q:
                                            results = self.memory_manager.query(text=search_q, top_k=5)
                                            if results:
                                                hits = [f"[{r['id'][:8]}] (Imp: {r.get('importance', 0):.0%}) {r.get('content', '')}" for r in results]
                                                action_reports.append(f"🔍 Memory Search Results for '{search_q}':\n" + "\n".join(hits))
                                            else:
                                                action_reports.append(f"🔍 No memories found matching '{search_q}'.")
                                    continue

                                body_match = re.search(r'<(?:unlock_file|lock_file|hide_file|pin_file|unpin_file|collapse_folder|uncollapse_folder)[^>]*>(.*?)</(?:unlock_file|lock_file|hide_file|pin_file|unpin_file|collapse_folder|uncollapse_folder)>', raw_xml, re.DOTALL | re.IGNORECASE)
                                body_content = body_match.group(1).strip() if body_match else ""

                                context_sig = f"{tag_name}::{body_content}"
                                if context_sig in seen_context_signatures:
                                    rep_msg = f"Repetitive context action '{tag_name}' with identical parameters blocked. Files are already in the requested state or failed previously. Do not retry."
                                    action_reports.append(rep_msg)
                                    continue

                                seen_context_signatures.add(context_sig)

                                vis_result = self._execute_context_visibility(tag_name, body_content)
                                status_str = ""
                                loaded_contents = {}
                                is_failure = False

                                if isinstance(vis_result, dict):
                                    status_str = vis_result.get("status_str", "")
                                    loaded_contents = vis_result.get("loaded_contents", {})
                                    is_failure = bool(vis_result.get("not_found") or vis_result.get("blocked_files"))

                                    if event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE) and streaming_callback:
                                        streaming_callback("", MSG_TYPE.MSG_TYPE_CONTEXT_UPDATE, {
                                            "action": tag_name,
                                            "files": vis_result.get("processed_files", []) + vis_result.get("already_in_state", []),
                                            "status": "failure" if is_failure else "success",
                                            "error": vis_result.get("error") if is_failure else None
                                        })

                                if event_mode == EventMode.PROCESSING_TAG_MODE and streaming_callback:
                                    if is_failure:
                                        streaming_callback(f'<status>failure</status>\n<error>{status_str}</error>\n', MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                                    else:
                                        streaming_callback(f'<status>success</status>\n', MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})

                                action_reports.append(status_str)

                                if loaded_contents:
                                    content_parts = ["\n=== NEWLY LOADED FILE CONTENTS (INJECTED FOR VISIBILITY) ==="]
                                    for f_title, f_content in loaded_contents.items():
                                        content_parts.append(f'<file path="{f_title}">\n{f_content}\n</file>')
                                    content_parts.append("=== END LOADED CONTENTS ===\nAnalyze these results and continue your task, or emit <done/> if finished.")
                                    action_reports.append("\n".join(content_parts))

                                object.__setattr__(self, '_last_ws_sync_time', 0.0)

                            except Exception as ctx_err:
                                if getattr(self, 'debug_mode', False):
                                    self._dump_error(
                                        error=ctx_err,
                                        context_desc="Context Visibility Error",
                                        round_count=round_count,
                                        extra_data={"tag_name": tag_name, "raw_xml": raw_xml}
                                    )
                                action_reports.append(f"[SYSTEM ERROR] Failed to process context tag: {ctx_err}")

                    files_after = self._take_workspace_snapshot()
                    changes = self._sync_workspace(files_before, files_after)
                    if changes:
                        workspace_changes.extend(changes)

                    if action_reports:
                        report_text = "\n\n".join(str(r) for r in action_reports) + "\n\nAnalyze these results and continue your task, or emit <done/> if finished."
                        virtual_history.append(SimpleNamespace(sender_type="user", content=report_text))

                    # Reset stall tracking since concrete actions were executed
                    object.__setattr__(self, '_consecutive_stall_count', 0)
                    active_temperature = base_temperature

                    has_tool_actions = any(action.get("type") == "tool" for action in ss.completed_actions)
                    ss.completed_actions = []

                    # If tool actions were executed, continue to the next round to let the agent use the results
                    if has_tool_actions and action_reports:
                        ss = _AgentStreamState(
                            callback=streaming_callback,
                            event_mode=event_mode,
                            workspace_path=self._resolved_workspace
                        )
                        continue

                    final_response = re.sub(r'(?i)</*\s*(?:done|end)\s*/?\s*>', '', ss.get_clean_text()).strip()
                    if streaming_callback and event_mode.has_callbacks and not event_mode.is_silent:
                        try:
                            streaming_callback("", MSG_TYPE.MSG_TYPE_ROUND_END, {
                                "round_id": round_count,
                                "status": "done"
                            })
                        except Exception:
                            pass
                    break

                if has_truncated_artifact:
                    # ⚠️ Truncation is PROGRESS, not a failure. The partial
                    # content was already SAVED to disk at the last complete
                    # line, and the action report instructed the model to
                    # continue with `operation="append"`. Count only
                    # NON-PROGRESSING rounds as failures (checked by file
                    # growth) so a 600-line file can span many appends
                    # without spuriously terminating.
                    _fpath = (
                        self._resolved_workspace / truncated_artifact_title
                        if truncated_artifact_title and self._resolved_workspace
                        else None
                    )
                    _curr_sz = 0
                    if _fpath is not None and _fpath.exists():
                        try:
                            _curr_sz = _fpath.stat().st_size
                        except Exception:
                            _curr_sz = 0

                    _prev_sz = getattr(self, '_last_truncation_sz', -1)
                    object.__setattr__(self, '_last_truncation_sz', _curr_sz)

                    if _curr_sz <= _prev_sz:
                        # No growth since the previous truncation round → the
                        # model is not making forward progress (e.g. it keeps
                        # retrying a full rewrite instead of appending).
                        _fails = getattr(self, '_consecutive_artifact_failures', 0) + 1
                        object.__setattr__(self, '_consecutive_artifact_failures', _fails)
                        if _fails >= 3:
                            ASCIIColors.error(
                                f"[{self.name}] Breaking after {_fails} consecutive NON-PROGRESSING "
                                f"truncation rounds on '{truncated_artifact_title}'."
                            )
                            final_response = (
                                f"[Task terminated: '{truncated_artifact_title}' was repeatedly truncated "
                                f"without the file growing. The current partial file is preserved on disk. "
                                f"Consider splitting the file into modules or increasing the model's max_tokens.]"
                            )
                            if streaming_callback and event_mode.has_callbacks and not event_mode.is_silent:
                                try:
                                    streaming_callback("", MSG_TYPE.MSG_TYPE_ROUND_END, {
                                        "round_id": round_count,
                                        "status": "loop_break"
                                    })
                                except Exception:
                                    pass
                            break
                    else:
                        # Forward progress: reset failure counter and keep going.
                        object.__setattr__(self, '_consecutive_artifact_failures', 0)
                        if getattr(self, 'debug_mode', False):
                            ASCIIColors.info(
                                f"[{self.name}] 🔪 Artifact truncation made progress "
                                f"({_prev_sz} → {_curr_sz} bytes). Continuing with append directive."
                            )

                    ss = _AgentStreamState(callback=streaming_callback, event_mode=event_mode)
                    continue
                object.__setattr__(self, '_consecutive_artifact_failures', 0)
                object.__setattr__(self, '_last_truncation_sz', -1)

                if not ss.completed_actions and not tool_calls_this_turn and not workspace_changes and not ss.was_done_detected() and round_count == 1:
                    pass

                if not final_response.strip():
                    for vh in reversed(virtual_history):
                        if getattr(vh, "sender_type", "") == "assistant" and getattr(vh, "content", "").strip():
                            recovered = re.sub(r'<[^>]+>', '', vh.content).strip()
                            if recovered and not _is_synthetic_agent_response(recovered):
                                final_response = recovered
                                ASCIIColors.info(f"[{self.name}] Recovered conversational response from previous round assistant text.")
                                break

                if not final_response.strip():
                    clean_input = cleaned_prompt.strip().lower()
                    is_greeting = clean_input in (
                        "hi", "hello", "hey", "salut", "bonjour", "coucou", "yo",
                        "good morning", "good evening", "good afternoon", "greetings",
                        "how are you", "ca va", "comment ca va", "sup"
                    ) or len(clean_input) < 4

                    if is_greeting:
                        final_response = self._personalized_greeting()
                        ASCIIColors.info(f"[{self.name}] Synthesized friendly greeting for '{cleaned_prompt}'.")
                        if streaming_callback:
                            streaming_callback(final_response, MSG_TYPE.MSG_TYPE_CHUNK, {})
                    elif round_count == 1:
                        ASCIIColors.warning(f"[{self.name}] Empty response with <done/> detected on round 1. Forcing continuation.")
                        _r1_had_actions = bool(
                            tool_calls_this_turn or workspace_changes or ss.completed_actions
                        )
                        if _r1_had_actions:
                            _r1_nudge = (
                                "[SYSTEM: You finished your tool work but did not tell the user "
                                "anything. Reply to the user NOW in plain conversational text — "
                                "summarize what you found/did and the result. Do NOT call any tool "
                                "unless it is truly required to answer, and do NOT end with a bare "
                                "`<done/>` before writing the answer.]"
                            )
                        else:
                            _r1_nudge = (
                                "[SYSTEM: You emitted `<done/>` without providing any answer or "
                                "conversational response to the user. You MUST answer the user's "
                                "message in conversational text first before emitting `<done/>`.]"
                            )
                        virtual_history.append(SimpleNamespace(
                            sender_type="user",
                            content=_r1_nudge
                        ))
                        ss = _AgentStreamState(callback=streaming_callback, event_mode=event_mode)
                        continue
                    else:
                        # A silent `<done/>` AFTER real work this turn has a user
                        # waiting for an answer. The agent must ALWAYS report back
                        # in conversational text before finishing — so instead of
                        # accepting a silent termination, nudge the model to write
                        # its final answer (bounded: a stubborn model can't spin).
                        had_prior_actions = bool(
                            tool_calls_this_turn or workspace_changes or ss.completed_actions
                        )
                        if had_prior_actions and silent_done_nudges < _MAX_SILENT_DONE_NUDGES:
                            silent_done_nudges += 1
                            ASCIIColors.info(
                                f"[{self.name}] Silent <done/> after action(s) — nudging the "
                                f"model to write its final answer to the user "
                                f"({silent_done_nudges}/{_MAX_SILENT_DONE_NUDGES})."
                            )
                            virtual_history.append(SimpleNamespace(
                                sender_type="user",
                                content=(
                                    "[SYSTEM: You finished your tool work but did not tell the user "
                                    "anything. Reply to the user NOW in plain conversational text — "
                                    "summarize what you found/did and the result. Do NOT call any tool "
                                    "unless it is truly required to answer, and do NOT end with a bare "
                                    "`<done/>` before writing the answer.]"
                                )
                            ))
                            ss = _AgentStreamState(callback=streaming_callback, event_mode=event_mode)
                            continue
                        if had_prior_actions:
                            # Nudge budget exhausted — accept the silent finish, but
                            # still try to recover a prior assistant text as the answer.
                            if getattr(self, 'debug_mode', False):
                                ASCIIColors.info(
                                    f"[{self.name}] Silent <done/> after prior actions and "
                                    f"{silent_done_nudges} nudge(s) — accepting completion."
                                )
                            if streaming_callback and event_mode.has_callbacks and not event_mode.is_silent:
                                try:
                                    streaming_callback("", MSG_TYPE.MSG_TYPE_ROUND_END, {
                                        "round_id": round_count,
                                        "status": "completed"
                                    })
                                except Exception:
                                    pass
                            break
                        if getattr(self, 'debug_mode', False):
                            self._dump_error(
                                error=Exception("Empty clean text after <done/>"),
                                context_desc="Empty Response After Done",
                                round_count=round_count,
                                extra_data={
                                    "raw_stream_chars": len(raw_llm_output_buffer or ""),
                                    "think_buffer_chars": len(getattr(ss, '_think_buffer', '') or ""),
                                    "pending_buffer_chars": len(getattr(ss, '_pending_buffer', '') or ""),
                                    "in_think_block": bool(getattr(ss, '_in_think_block', False)),
                                    "raw_stream_tail": (raw_llm_output_buffer or "")[-2000:],
                                }
                            )
                        ASCIIColors.warning(f"[{self.name}] Empty response after <done/> with no prior actions. Terminating.")
                        final_response = "[Task terminated: The agent produced no actionable output.]"
                        if streaming_callback and event_mode.has_callbacks and not event_mode.is_silent:
                            try:
                                streaming_callback("", MSG_TYPE.MSG_TYPE_ROUND_END, {
                                    "round_id": round_count,
                                    "status": "text_stall"
                                })
                            except Exception:
                                pass
                        break

                sanitized_final_response = re.sub(r'<[^>]+>', '', final_response).strip()

                if not sanitized_final_response and not tool_calls_this_turn and not workspace_changes and not ss.completed_actions and round_count == 1:
                    if getattr(self, 'debug_mode', False):
                        self._dump_error(
                            error=Exception("Empty response with <done/> on round 1"),
                            context_desc="Empty Response Interception",
                            round_count=round_count,
                            extra_data={"virtual_history": [vh.content for vh in virtual_history]}
                        )
                    ASCIIColors.warning(f"[{self.name}] 🚫 Empty response with <done/> detected on round 1. Forcing continuation.")
                    virtual_history.append(SimpleNamespace(
                        sender_type="user",
                        content="[SYSTEM: Your previous response was empty. Continue your task or emit <done/> if you are truly finished.]"
                    ))
                    ss = _AgentStreamState(callback=streaming_callback, event_mode=event_mode)
                    continue
                if getattr(self, 'debug_mode', False):
                    ASCIIColors.info(f"[{self.name}] 🐛 === ROUND {round_count} END: <done/> detected ===")
                if streaming_callback and event_mode.has_callbacks and not event_mode.is_silent:
                    try:
                        streaming_callback("", MSG_TYPE.MSG_TYPE_ROUND_END, {
                            "round_id": round_count,
                            "status": "done"
                        })
                    except Exception:
                        pass
                break

            if ss.completed_actions:
                raw_round_text = ss.get_clean_text()

                last_real_text = self._last_real_assistant_text(virtual_history)
                repeated_preamble = bool(
                    raw_round_text.strip()
                    and last_real_text
                    and self._texts_are_repetitive(raw_round_text, last_real_text)
                )
                if repeated_preamble:
                    ASCIIColors.warning(f"[{self.name}] Repetitive preamble on action round {round_count}; deduplicated from history.")
                    virtual_history.append(SimpleNamespace(
                        sender_type="assistant",
                        content="[Assistant repeated its previous preamble; actions were executed.]"
                    ))
                else:
                    virtual_history.append(SimpleNamespace(sender_type="assistant", content=raw_round_text))

                files_before = self._take_workspace_snapshot()
                actions_executed_count = 0
                has_truncated_artifact = False
                truncated_artifact_title = None

                action_reports = []
                for action in ss.completed_actions:
                    if action["type"] == "tool":
                        tool_call_json_str = action["json"]
                        try:
                            call_data = json.loads(tool_call_json_str)
                            tool_name = call_data.get("name", "")
                            tool_params = call_data.get("parameters", {})
                            _is_observation_tool = tool_name in _REPEATABLE_OBSERVATION_TOOLS

                            if not active_tools or tool_name not in active_tools:
                                action_reports.append(f"Tool '{tool_name}' not available. Use one of: {list(active_tools.keys())}")
                                continue

                            is_shell_tool = tool_name == "tool_execute_shell_command"
                            file_name = ""
                            if is_shell_tool:
                                command_str = self._normalize_shell_command(tool_params.get("command", ""))
                                context_aware_sig = f"{tool_name}::{command_str}"
                            else:
                                # Normalize string values (strip + collapse internal runs of
                                # whitespace) before hashing the signature — a re-emitted call
                                # with only cosmetic whitespace differences MUST be deduped
                                # (small models re-emit near-identical prompts).
                                # BUT: collapsing whitespace inside `content` / `command`
                                # makes two DIFFERENT writes (a re-indent fix) look identical
                                # and wrongly blocks distinct work. Keep those VERBATIM;
                                # normalize only the small scalar base params.
                                _collapse_keys = {"file_name", "path", "file_path", "directory",
                                                  "folder", "page_or_sheet", "pattern"}
                                normalized_params = {
                                    k: (re.sub(r"\s+", " ", v).strip()
                                        if isinstance(v, str) and k in _collapse_keys else v)
                                    for k, v in tool_params.items()
                                }
                                param_sig = json.dumps(normalized_params, sort_keys=True, default=str)
                                context_aware_sig = f"{tool_name}::{param_sig}"
                                file_name = tool_params.get("file_name", "")

                                stripped_params = dict(normalized_params)
                                if "page_or_sheet" in stripped_params:
                                    stripped_params.pop("page_or_sheet", None)
                                if "max_chars" in stripped_params:
                                    stripped_params.pop("max_chars", None)
                                stripped_sig = f"{tool_name}::{json.dumps(stripped_params, sort_keys=True, default=str)}"

                                if (
                                    tool_name not in _REPEATABLE_OBSERVATION_TOOLS
                                    and tool_name not in _NON_IDEMPOTENT_TOOLS
                                    and stripped_sig in successful_tool_signatures
                                ):
                                    action_reports.append(f"Repetitive call to '{tool_name}' with identical file/base parameters blocked. Output already in context. If you need a different page or sheet, change the page_or_sheet parameter.")
                                    continue
                            if tool_name in _REPEATABLE_OBSERVATION_TOOLS or tool_name in _NON_IDEMPOTENT_TOOLS:
                                pass
                            elif context_aware_sig in successful_tool_signatures:
                                action_reports.append(f"Repetitive call to '{tool_name}' with identical parameters blocked. Output already in context.")
                                continue

                            # CONSECUTIVE-DUPLICATE guard (mirror of the native path).
                            if context_aware_sig == _last_dispatched_sig[0]:
                                action_reports.append(
                                    f"Duplicate call to '{tool_name}' with identical parameters blocked — "
                                    f"you already just dispatched this exact call. Its result is in context. "
                                    f"Do something DIFFERENT next (read the result, or edit a file)."
                                )
                                continue
                            _last_dispatched_sig[0] = context_aware_sig

                            fail_count = failed_tool_signatures.get(context_aware_sig, 0)

                            if fail_count >= 2:
                                action_reports.append(
                                    f"🛑 BLOCKED: Tool '{tool_name}' with identical parameters has already failed {fail_count} times in this turn. "
                                    f"Execution was blocked to prevent an infinite loop. "
                                    f"Do NOT call this tool again with the same parameters. Adapt your approach or inform the user."
                                )
                                continue

                            if file_name and tool_name in ("tool_read_document_content", "tool_inspect_document", "tool_grep_document"):
                                file_tool_key = f"__file_consumed__::{tool_name}::{file_name}"
                                if file_tool_key in successful_tool_signatures:
                                    action_reports.append(
                                        f"🛑 BLOCKED: You have already read '{file_name}' via '{tool_name}'. The tool returned truncated output, meaning the PDF extraction may be limited. "
                                        f"Retrying with different page ranges will NOT help — the extraction returns the same pages. "
                                        f"Do NOT call this tool again for this file. Instead, proceed with what you have, or inform the user that the PDF cannot be fully read."
                                    )
                                    continue

                            try:
                                tool_res = self._execute_tool(tool_name, tool_params, active_tools)
                            except Exception as exec_crash:
                                failed_tool_signatures[context_aware_sig] = failed_tool_signatures.get(context_aware_sig, 0) + 1
                                raise

                            try:
                                vlm_images = self._inject_tool_images_for_vlm(tool_res)
                                if vlm_images:
                                    if not hasattr(self, '_pending_vlm_images'):
                                        object.__setattr__(self, '_pending_vlm_images', [])
                                    if tool_name == "tool_computer_screenshot":
                                        self._pending_vlm_images = vlm_images
                                    else:
                                        self._pending_vlm_images.extend(vlm_images)
                            except Exception as inj_err:
                                ASCIIColors.warning(f"[{self.name}] VLM image injection failed for '{tool_name}': {inj_err}")

                            if isinstance(tool_res, dict) and tool_res.get("success") is False and not tool_res.get("error"):
                                raw_preview = ""
                                for k, v in tool_res.items():
                                    if k not in ("error", "traceback", "success"):
                                        raw_preview += f"  {k}: {str(v)[:300]}\n"
                                tool_res["error"] = (
                                    f"Tool '{tool_name}' returned success=False with no error message. "
                                    f"Raw keys: {list(tool_res.keys())}.\n"
                                    f"Raw content:\n{raw_preview}"
                                    if raw_preview else
                                    f"Tool '{tool_name}' returned success=False with no error message. "
                                    f"Raw keys: {list(tool_res.keys())}."
                                )
                                ASCIIColors.error(f"[{self.name}] Tool '{tool_name}' returned bare success=False. Synthesized error: {tool_res['error']}")

                            inner_res = tool_res.get("output", tool_res) if isinstance(tool_res, dict) else tool_res
                            is_failure = (
                                (isinstance(inner_res, dict) and inner_res.get("success") is False)
                                or (isinstance(tool_res, dict) and tool_res.get("status_code", 200) not in (200, 201))
                                or (isinstance(tool_res, dict) and bool(tool_res.get("error")))
                                or (isinstance(inner_res, dict) and bool(inner_res.get("error")) and not inner_res.get("success", True))
                                or (isinstance(tool_res, dict) and tool_res.get("return_code", 0) != 0)
                                or (isinstance(inner_res, dict) and inner_res.get("return_code", 0) != 0)
                            )
                            tool_success = not is_failure

                            result_text = ""
                            if isinstance(tool_res, dict):
                                result_text = str(tool_res.get("output", "")) + str(tool_res.get("error", ""))
                            else:
                                result_text = str(tool_res)

                            is_truncated = "truncated" in result_text.lower() and "more lines" in result_text.lower()
                            if is_truncated and file_name and tool_name in ("tool_read_document_content", "tool_inspect_document", "tool_grep_document"):
                                file_tool_key = f"__file_consumed__::{tool_name}::{file_name}"
                                successful_tool_signatures.add(file_tool_key)
                                ASCIIColors.warning(f"[{self.name}] Tool returned truncated output for '{file_name}'. Marking as consumed to prevent retry loops.")

                            if tool_success:
                                successful_tool_signatures.add(context_aware_sig)

                            tool_calls_this_turn.append({"round": round_count, "name": tool_name, "parameters": tool_params})
                            tool_results_this_turn.append({"round": round_count, "name": tool_name, "result": tool_res, "success": tool_success})

                            clean_result_str = _sanitize_tool_result(tool_res, client=self.lollms_client)
                            actions_executed_count += 1

                            if not tool_success and is_shell_tool:
                                err_lower = str(tool_res.get("error", "") if isinstance(tool_res, dict) else tool_res).lower()
                                if "not recognized" in err_lower or "no such file" in err_lower or "cannot find" in err_lower:
                                    action_reports.append(
                                        f"⚠️ SHELL SYNTAX CORRECTION: Your command '{tool_params.get('command', '')}' was rejected by the shell. "
                                        f"The command string itself is malformed — it likely contains a hallucinated prompt prefix (e.g. a leading '$', '>' or 'PS>') "
                                        f"or an invalid path separator. Re-emit the tool call with a CLEAN command: no '$' prefix, no prompt symbols, "
                                        f"use forward slashes or escaped backslashes for paths. Example: "
                                        f"<tool name=\"tool_execute_shell_command\">\n<command>type backend/routers/discussion/rag.py</command>\n</tool>"
                                    )

                            if tool_success:
                                successful_tool_signatures.add(context_aware_sig)
                                if context_aware_sig in failed_tool_signatures:
                                    del failed_tool_signatures[context_aware_sig]
                            else:
                                failed_tool_signatures[context_aware_sig] = failed_tool_signatures.get(context_aware_sig, 0) + 1
                                if self._failure_memory:
                                    try:
                                        if hasattr(self._failure_memory, "record_failure_by_signature"):
                                            self._failure_memory.record_failure_by_signature(context_aware_sig, str(tool_res.get("error", "")))
                                        elif hasattr(self._failure_memory, "_signatures"):
                                            self._failure_memory._signatures.add(context_aware_sig)
                                    except Exception:
                                        pass

                            if tool_success and tool_name in ("tool_execute_python_file", "tool_execute_python_code", "tool_execute_shell_command"):
                                _pending_job_id2 = ""
                                _still_running2 = False
                                if isinstance(tool_res, dict) and (
                                    tool_res.get("waiting_for_result")
                                    or tool_res.get("auto_promoted")
                                    or tool_res.get("mode") == "background"
                                ):
                                    _still_running2 = str(tool_res.get("status") or "") == "running"
                                    _pending_job_id2 = str(tool_res.get("job_id") or "")
                                if _still_running2 and _pending_job_id2:
                                    report_part = (
                                        f"=== ⏳ TOOL RESULT: {tool_name} (RUNNING IN BACKGROUND) ===\n"
                                        f"<tool_result name=\"{tool_name}\" status=\"PENDING\">\n{clean_result_str}\n</tool_result>\n\n"
                                        f"[SYSTEM DIRECTIVE: This command did NOT finish in time — it is now "
                                        f"background job '{_pending_job_id2}'. Its output is NOT in your context yet. "
                                        f"DO NOT report its result and DO NOT finish the task. Your NEXT action MUST be "
                                        f"`tool_poll_shell_job(job_id=\"{_pending_job_id2}\", wait_seconds=2)`, repeated "
                                        f"until the status is completed/failed/killed, then read the output with "
                                        f"`tool_get_shell_job_result(job_id=\"{_pending_job_id2}\")`.]"
                                    )
                                elif _pending_job_id2:
                                    report_part = (
                                        f"=== ✅ TOOL RESULT: {tool_name} (background job finished) ===\n"
                                        f"<tool_result name=\"{tool_name}\" status=\"SUCCESS\">\n{clean_result_str}\n</tool_result>\n\n"
                                        f"[SYSTEM DIRECTIVE: The background job finished and its output is above. "
                                        f"Read it before deciding your next step.]"
                                    )
                                else:
                                    report_part = (
                                        f"=== ✅ TOOL RESULT: {tool_name} ===\n"
                                        f"<tool_result name=\"{tool_name}\" status=\"SUCCESS\">\n{clean_result_str}\n</tool_result>\n\n"
                                        f"[SYSTEM DIRECTIVE: The execution completed successfully and its full output is above. "
                                        f"The task is DONE. Do NOT call this tool again. "
                                        f"Write your final summary to the user and emit `<done/>` on a new line NOW.]"
                                    )
                            elif tool_success:
                                report_part = f"=== ✅ TOOL RESULT: {tool_name} ===\n<tool_result name=\"{tool_name}\" status=\"SUCCESS\">\n{clean_result_str}\n</tool_result>"
                            else:
                                report_part = f"=== ❌ TOOL FAILED: {tool_name} ===\n<tool_result name=\"{tool_name}\" status=\"FAILED\">\n{clean_result_str}\n</tool_result>\n\n⚠️ **Error Analysis Guidance:** Read the error details above carefully to understand what failed. Fix the parameters or try an alternative approach."

                            action_reports.append(report_part)

                            if event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE) and streaming_callback:
                                try:
                                    streaming_callback("", MSG_TYPE.MSG_TYPE_TOOL_END, {
                                        "tool_name": tool_name,
                                        "parameters": tool_params,
                                        "success": tool_success,
                                        "output": clean_result_str if tool_success else None,
                                        "error": None if tool_success else clean_result_str
                                    })
                                except Exception:
                                    pass
                        except Exception as e:
                            action_reports.append(f"[Tool execution error: {e}]")

                    elif action["type"] == "artifact":
                        raw_artifact_xml = action["xml"]
                        try:
                            attrs_match = re.search(r'<art(?:ifact|efact)[^>]*>', raw_artifact_xml, re.IGNORECASE)
                            attrs_str = attrs_match.group(0) if attrs_match else ""
                            body_match = re.search(r'<art(?:ifact|efact)[^>]*>(.*)</art(?:ifact|efact)>', raw_artifact_xml, re.DOTALL | re.IGNORECASE)

                            if not body_match:
                                action_reports.append("❌ TRUNCATED ARTIFACT REJECTED. Missing closing tag. Retry generation.")
                                continue

                            body_content = body_match.group(1).strip()

                            title = "artifact"
                            lang = "python"
                            operation_type = "full_rewrite"
                            for m in re.finditer(r'(\w+)=["\']([^"\']*)["\']', attrs_str):
                                if m.group(1).lower() in ("name", "title"):
                                    title = m.group(2)
                                elif m.group(1).lower() == "language":
                                    lang = m.group(2)
                                elif m.group(1).lower() == "operation":
                                    operation_type = m.group(2).lower()

                            is_patch = "<<<<<<< SEARCH" in body_content
                            is_append = operation_type == "append"

                            file_path = self._resolved_workspace / title
                            is_overwrite = file_path.exists()

                            if not is_append:
                                git_block = self._enforce_git_safety(title, is_overwrite)
                                if git_block:
                                    action_reports.append(git_block)
                                    continue

                            art_type_match = re.search(r'type=["\']([^"\']*)["\']', attrs_str, re.IGNORECASE)
                            resolved_art_type = art_type_match.group(1) if art_type_match else "code"

                            # ── 🔪 TRUNCATION RECOVERY (Block 2) ──
                            # Handles the case where the LLM did NOT emit
                            # <done/> and the stream was cut by the token
                            # limit. Preserve partial content at the last
                            # complete line and mandate an append round.
                            _was_truncated_b2 = action.get("was_truncated", False)
                            if _was_truncated_b2 and is_patch:
                                action_reports.append(
                                    f"❌ SEARCH/REPLACE PATCH TRUNCATED for '{title}'. "
                                    f"Retry with a SMALLER patch, or switch to a full-file "
                                    f"`<artifact>` create + append sequence."
                                )
                                continue
                            if _was_truncated_b2 and not is_patch:
                                saved_msg, _, _ = self._save_truncated_artifact_partial(
                                    title=title,
                                    lang=lang,
                                    art_type=resolved_art_type,
                                    body_content=body_content,
                                    is_append=is_append,
                                )
                                action_reports.append(saved_msg)
                                actions_executed_count += 1
                                object.__setattr__(self, '_consecutive_artifact_failures', 0)
                                if event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE) and streaming_callback:
                                    try:
                                        streaming_callback("", MSG_TYPE.MSG_TYPE_ARTEFACT_BUILD_END, {
                                            "title": title,
                                            "art_type": resolved_art_type,
                                            "language": lang,
                                            "version": 1,
                                            "is_patch": False,
                                            "operation": "append" if is_append else "create",
                                            "success": True,
                                            "partial": True,
                                            "error": None,
                                        })
                                    except Exception:
                                        pass
                                continue

                            if event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                                try:
                                    if streaming_callback and not is_internal_artefact_title(title):
                                        streaming_callback("", MSG_TYPE.MSG_TYPE_ARTEFACT_BUILD_START, {
                                            "title": title,
                                            "art_type": resolved_art_type,
                                            "language": lang,
                                            "is_patch": is_patch,
                                            "operation": "patch" if is_patch else ("append" if is_append else "full_rewrite"),
                                            "execution_phase": True
                                        })
                                except Exception:
                                    pass

                            if is_patch:
                                if not file_path.exists():
                                    action_reports.append(f"[SYSTEM ERROR] File '{title}' not found. Cannot apply patch.")
                                    continue

                                stripped_body = body_content.strip()
                                if not stripped_body:
                                    action_reports.append(f"❌ SEARCH/REPLACE BLOCKED for {title}. Empty patch body.")
                                    continue

                                original_content = file_path.read_text(encoding="utf-8", errors="ignore")
                                try:
                                    patched_content = _ArtefactManager.apply_aider_patch(original_content, body_content)
                                    file_path.write_text(patched_content, encoding="utf-8")
                                    action_reports.append(f"✅ SEARCH/REPLACE applied successfully to {title}.")
                                    if self._artefact_manager:
                                        self._artefact_manager.update(title=title, new_content=patched_content, language=lang, bump_version=True, active=True)
                                    if (event_mode.has_callbacks or event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE)) and streaming_callback and not is_internal_artefact_title(title):
                                        try:
                                            streaming_callback("", MSG_TYPE.MSG_TYPE_ARTEFACT_BUILD_END, {
                                                "title": title,
                                                "art_type": resolved_art_type,
                                                "language": lang,
                                                "version": 1,
                                                "is_patch": True,
                                                "operation": "patch",
                                                "content": patched_content,
                                                "success": True,
                                                "error": None
                                            })
                                        except Exception:
                                            pass
                                except Exception as patch_err:
                                    if getattr(self, 'debug_mode', False):
                                        self._dump_error(
                                            error=patch_err,
                                            context_desc="Artifact Patch Error (Block 2)",
                                            round_count=round_count,
                                            extra_data={"title": title, "original_length": len(original_content), "patch_body": body_content[:500]}
                                        )
                                    fail_msg = (
                                        f"❌ SEARCH/REPLACE FAILED for '{title}'. Error: {patch_err}\n"
                                        f"⚠️ CRITICAL LOOP RECOVERY INSTRUCTION:\n"
                                        f"The lines in your SEARCH block did not match the file on disk.\n"
                                        f"DO NOT retry with another guessed SEARCH block!\n"
                                        f"Instead, emit a FULL FILE REWRITE using standard <artifact> syntax:\n"
                                        f'<artifact name="{title}" type="{resolved_art_type}">\n'
                                        f"[Write the complete updated file content from line 1 to end]\n"
                                        f"</artifact>\n"
                                    )
                                    action_reports.append(fail_msg)
                                    if (event_mode.has_callbacks or event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE)) and streaming_callback and not is_internal_artefact_title(title):
                                        try:
                                            streaming_callback("", MSG_TYPE.MSG_TYPE_ARTEFACT_BUILD_END, {
                                                "title": title,
                                                "art_type": resolved_art_type,
                                                "language": lang,
                                                "version": 1,
                                                "is_patch": True,
                                                "operation": "patch",
                                                "content": body_content,
                                                "success": False,
                                                "error": str(patch_err)
                                            })
                                        except Exception:
                                            pass
                            elif is_append:
                                if not file_path.exists():
                                    action_reports.append(f"[SYSTEM ERROR] File '{title}' not found. Cannot append. Create it first without operation='append'.")
                                    continue

                                append_body = self._normalize_artifact_body_for_write(body_content)
                                if not append_body.strip():
                                    action_reports.append(f"❌ APPEND BLOCKED for {title}. The body is empty.")
                                    continue

                                original_content = file_path.read_text(encoding="utf-8", errors="ignore")
                                sep = "\n" if self._needs_leading_newline(original_content) else ""
                                new_content = original_content + sep + append_body
                                if not new_content.endswith("\n"):
                                    new_content += "\n"

                                file_path.write_text(new_content, encoding="utf-8")
                                action_reports.append(f"✅ Content appended successfully to {title}.")
                                if self._artefact_manager:
                                    self._artefact_manager.update(title=title, new_content=new_content, language=lang, bump_version=True, active=True)

                                actions_executed_count += 1
                                try:
                                    self._execute_context_visibility("lock_file", title)
                                except Exception:
                                    pass
                            else:
                                write_body = self._normalize_artifact_body_for_write(body_content)
                                if not write_body.strip():
                                    action_reports.append(f"❌ FILE WRITE BLOCKED for {title}. Empty artifact body.")
                                    continue

                                if not write_body.endswith("\n"):
                                    write_body += "\n"

                                if self._artefact_manager:
                                    self._artefact_manager.add(title=title, artefact_type="code", content=write_body, language=lang, active=True)
                                file_path = self._resolved_workspace / title
                                file_path.parent.mkdir(parents=True, exist_ok=True)
                                file_path.write_text(write_body, encoding="utf-8")
                                action_reports.append(f"✅ File {title} created/updated successfully.")
                                actions_executed_count += 1

                                if event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE) and streaming_callback and not is_internal_artefact_title(title):
                                    try:
                                        streaming_callback("", MSG_TYPE.MSG_TYPE_ARTEFACT_BUILD_END, {
                                            "title": title,
                                            "art_type": resolved_art_type,
                                            "language": lang,
                                            "version": 1,
                                            "is_patch": False,
                                            "operation": "create",
                                            "content": body_content,
                                            "success": True,
                                            "error": None
                                        })
                                    except Exception:
                                        pass

                                try:
                                    self._execute_context_visibility("lock_file", title)
                                except Exception:
                                    pass
                        except Exception as e:
                            action_reports.append(f"[SYSTEM ERROR] Failed to process artifact tag: {e}")

                    elif action["type"] == "context":
                        tag_name = action["tag_name"]
                        raw_xml = action["xml"]
                        try:
                            if tag_name == "scratchpad_clear":
                                res_msg = self._execute_scratchpad_clear()
                                action_reports.append(res_msg)
                                actions_executed_count += 1
                                if event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE) and streaming_callback:
                                    streaming_callback("", MSG_TYPE.MSG_TYPE_CONTEXT_UPDATE, {"action": tag_name, "files": [], "status": "success" if "✅" in res_msg else "failure", "error": None if "✅" in res_msg else res_msg})
                                if event_mode == EventMode.PROCESSING_TAG_MODE and streaming_callback:
                                    if "✅" in res_msg: streaming_callback(f'<status>success</status>\n', MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                                    else: streaming_callback(f'<status>failure</status>\n<error>{res_msg}</error>\n', MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                                continue

                            if tag_name == "user_profile_clear":
                                res_msg = self._execute_user_profile_clear()
                                action_reports.append(res_msg)
                                actions_executed_count += 1
                                if event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE) and streaming_callback:
                                    streaming_callback("", MSG_TYPE.MSG_TYPE_CONTEXT_UPDATE, {"action": tag_name, "files": [], "status": "success" if "✅" in res_msg else "failure", "error": None if "✅" in res_msg else res_msg})
                                if event_mode == EventMode.PROCESSING_TAG_MODE and streaming_callback:
                                    if "✅" in res_msg: streaming_callback(f'<status>success</status>\n', MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                                    else: streaming_callback(f'<status>failure</status>\n<error>{res_msg}</error>\n', MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                                continue

                            if "scratchpad" in tag_name:
                                body_match = re.search(r'<scratchpad_(?:append|patch)[^>]*>(.*?)</scratchpad_(?:append|patch)>', raw_xml, re.DOTALL | re.IGNORECASE)
                                body_content = body_match.group(1).strip() if body_match else ""
                                res_msg = self._execute_scratchpad_update(tag_name, body_content)
                                action_reports.append(res_msg)
                                actions_executed_count += 1
                                if event_mode == EventMode.PROCESSING_TAG_MODE and streaming_callback:
                                    if "✅" in res_msg: streaming_callback(f'<status>success</status>\n', MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                                    else: streaming_callback(f'<status>failure</status>\n<error>{res_msg}</error>\n', MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                                continue

                            if "user_profile_update" in tag_name:
                                body_match = re.search(r'<user_profile_update>(.*?)</user_profile_update>', raw_xml, re.DOTALL | re.IGNORECASE)
                                body_content = body_match.group(1).strip() if body_match else ""
                                res_msg = self._execute_user_profile_update(body_content)
                                action_reports.append(res_msg)
                                actions_executed_count += 1
                                if event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE) and streaming_callback:
                                    streaming_callback("", MSG_TYPE.MSG_TYPE_CONTEXT_UPDATE, {"action": tag_name, "files": [], "status": "success" if "✅" in res_msg else "failure", "error": None if "✅" in res_msg else res_msg})
                                if event_mode == EventMode.PROCESSING_TAG_MODE and streaming_callback:
                                    if "✅" in res_msg: streaming_callback(f'<status>success</status>\n', MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                                    else: streaming_callback(f'<status>failure</status>\n<error>{res_msg}</error>\n', MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                                continue

                            if tag_name in ("generate_image", "edit_image"):
                                prompt_match = re.search(r'prompt\s*=\s*["\']([^"\']*)["\']', raw_xml, re.IGNORECASE)
                                body_match = re.search(r'<(?:generate_image|edit_image)[^>]*>(.*?)</(?:generate_image|edit_image)>', raw_xml, re.DOTALL | re.IGNORECASE)
                                img_prompt = prompt_match.group(1) if prompt_match else (body_match.group(1).strip() if body_match else "")
                                img_file_match = re.search(r'name\s*=\s*["\']([^"\']*)["\']', raw_xml, re.IGNORECASE)
                                img_file = img_file_match.group(1) if img_file_match else ""

                                tti_tool_def = active_tools.get("tool_generate_image") if tag_name == "generate_image" else active_tools.get("tool_edit_image")
                                if tti_tool_def and "callable" in tti_tool_def:
                                    if tag_name == "generate_image":
                                        img_res = tti_tool_def["callable"](prompt=img_prompt)
                                    else:
                                        img_res = tti_tool_def["callable"](prompt=img_prompt, image_file_name=img_file)
                                    out_msg = img_res.get("output") or img_res.get("error") or "Image processed."
                                    action_reports.append(f"🎨 Image Generation: {out_msg}")
                                    actions_executed_count += 1

                                    # ── 🖼️ SINGLE-ROUND IMAGE REGISTRATION ──
                                    # Register the generated image as a SINGLE_ROUND
                                    # artefact so the LLM sees the pixels on the next
                                    # round (to verify / decide whether to edit), then
                                    # the payload is auto-demoted by
                                    # _build_workspace_context_block().
                                    try:
                                        img_b64 = img_res.get("image_b64") if isinstance(img_res, dict) else None
                                        img_filename = img_res.get("image_filename") if isinstance(img_res, dict) else None
                                        if img_b64 and img_filename and getattr(self, '_artefact_manager', None):
                                            self._artefact_manager.add(
                                                title=img_filename,
                                                artefact_type="image",
                                                content=f"### Image: `{img_filename}`\n\nGenerated via `<{tag_name}>`.\n- **Prompt**: {img_prompt[:200]}\n\n> Reference it with `![]({img_filename})`. To view pixels again later, emit `<unlock_file>{img_filename}</unlock_file>`.",
                                                images=[img_b64],
                                                image_media_types=["image/png"],
                                                active=True,
                                                visibility=ArtefactVisibility.SINGLE_ROUND,
                                            )
                                            ASCIIColors.info(f"[{self.name}] 🖼️ Registered '{img_filename}' as SINGLE_ROUND image artefact.")
                                    except Exception as img_reg_err:
                                        ASCIIColors.warning(f"[{self.name}] Failed to register generated image as artefact: {img_reg_err}")

                                    continue
                                else:
                                    action_reports.append(f"❌ TTI (Image Generation) binding is not available in current configuration.")
                                    continue

                            if tag_name in ("mem_new", "mem_update", "mem_load", "mem_delete", "mem_search", "mem_tag"):
                                if not self.memory_manager:
                                    err_msg = "Memory manager not initialized."
                                    action_reports.append(f"[SYSTEM ERROR] {err_msg}")
                                    continue

                                if tag_name == "mem_new":
                                    content_match = re.search(r'content\s*=\s*["\']([^"\']*)["\']', raw_xml, re.IGNORECASE)
                                    tags_match = re.search(r'tags\s*=\s*["\']([^"\']*)["\']', raw_xml, re.IGNORECASE)
                                    level_match = re.search(r'level\s*=\s*["\']([^"\']*)["\']', raw_xml, re.IGNORECASE)
                                    body_match = re.search(r'<mem_new[^>]*>(.*?)</mem_new>', raw_xml, re.DOTALL | re.IGNORECASE)
                                    mem_content = content_match.group(1) if content_match else (body_match.group(1).strip() if body_match else "")
                                    mem_tags = tags_match.group(1).split(",") if tags_match else []
                                    mem_level = int(level_match.group(1)) if level_match else 1
                                    if mem_content:
                                        self.memory_manager.add(content=mem_content, tags=mem_tags, importance=0.85, level=mem_level)
                                        res_msg = f"✅ Memory saved successfully: {mem_content[:50]}..."
                                    else:
                                        res_msg = "⚠️ Memory tag received with empty content."
                                    action_reports.append(res_msg)
                                    actions_executed_count += 1
                                elif tag_name == "mem_update":
                                    id_match = re.search(r'id\s*=\s*["\']([^"\']*)["\']', raw_xml, re.IGNORECASE)
                                    content_match = re.search(r'content\s*=\s*["\']([^"\']*)["\']', raw_xml, re.IGNORECASE)
                                    body_match = re.search(r'<mem_update[^>]*>(.*?)</mem_update>', raw_xml, re.DOTALL | re.IGNORECASE)
                                    mem_id = id_match.group(1) if id_match else ""
                                    mem_content = content_match.group(1) if content_match else (body_match.group(1).strip() if body_match else "")
                                    if mem_id and mem_content:
                                        self.memory_manager.update(memory_id=mem_id, content=mem_content)
                                        res_msg = f"✅ Memory updated successfully: [{mem_id[:8]}]"
                                    else:
                                        res_msg = "⚠️ Memory update received with missing id or content."
                                    action_reports.append(res_msg)
                                    actions_executed_count += 1
                                elif tag_name == "mem_load":
                                    id_match = re.search(r'id\s*=\s*["\']([^"\']*)["\']', raw_xml, re.IGNORECASE)
                                    mem_id = id_match.group(1) if id_match else ""
                                    if mem_id:
                                        full_id = getattr(self.memory_manager, "_resolve_id", lambda x: x)(mem_id) or mem_id
                                        res = self.memory_manager.load_to_working(full_id)
                                        if res:
                                            action_reports.append(f"✅ Loaded memory [{res['id'][:8]}] into Working Memory: {res.get('content', '')}")
                                        else:
                                            action_reports.append(f"❌ Memory [{mem_id}] not found in Deep Memory.")
                                        actions_executed_count += 1
                                elif tag_name == "mem_delete":
                                    id_match = re.search(r'id\s*=\s*["\']([^"\']*)["\']', raw_xml, re.IGNORECASE)
                                    mem_id = id_match.group(1) if id_match else ""
                                    if mem_id:
                                        full_id = getattr(self.memory_manager, "_resolve_id", lambda x: x)(mem_id) or mem_id
                                        self.memory_manager.delete(full_id)
                                        action_reports.append(f"✅ Archived/deleted memory [{mem_id[:8]}].")
                                        actions_executed_count += 1
                                elif tag_name == "mem_search":
                                    q_match = re.search(r'query\s*=\s*["\']([^"\']*)["\']', raw_xml, re.IGNORECASE)
                                    search_q = q_match.group(1) if q_match else ""
                                    if search_q:
                                        results = self.memory_manager.query(text=search_q, top_k=5)
                                        if results:
                                            hits = [f"[{r['id'][:8]}] (Imp: {r.get('importance', 0):.0%}) {r.get('content', '')}" for r in results]
                                            action_reports.append(f"🔍 Memory Search Results for '{search_q}':\n" + "\n".join(hits))
                                        else:
                                            action_reports.append(f"🔍 No memories found matching '{search_q}'.")
                                        actions_executed_count += 1
                                continue

                            body_match = re.search(r'<(?:unlock_file|lock_file|hide_file|pin_file|unpin_file|collapse_folder|uncollapse_folder)[^>]*>(.*?)</(?:unlock_file|lock_file|hide_file|pin_file|unpin_file|collapse_folder|uncollapse_folder)>', raw_xml, re.DOTALL | re.IGNORECASE)
                            body_content = body_match.group(1).strip() if body_match else ""

                            if not body_content:
                                attr_match = re.search(r'(?:path|file|files)\s*=\s*["\']([^"\']*)["\']', raw_xml, re.IGNORECASE)
                                if attr_match:
                                    body_content = attr_match.group(1).strip()

                            context_sig = f"{tag_name}::{body_content}"
                            if context_sig in seen_context_signatures:
                                rep_msg = f"Repetitive context action '{tag_name}' with identical parameters blocked. Files are already in the requested state or failed previously. Do not retry."
                                action_reports.append(rep_msg)
                                if event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE) and streaming_callback:
                                    streaming_callback("", MSG_TYPE.MSG_TYPE_CONTEXT_UPDATE, {"action": tag_name, "files": [], "status": "failure", "error": rep_msg})
                                if event_mode == EventMode.PROCESSING_TAG_MODE and streaming_callback:
                                    streaming_callback(f'<status>failure</status>\n<error>{rep_msg}</error>\n', MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                                continue

                            seen_context_signatures.add(context_sig)

                            vis_result = self._execute_context_visibility(tag_name, body_content)
                            status_str = ""
                            loaded_contents = {}
                            is_failure = False
                            error_msg = None

                            if isinstance(vis_result, dict):
                                status_str = vis_result.get("status_str", "")
                                loaded_contents = vis_result.get("loaded_contents", {})
                                is_failure = bool(vis_result.get("not_found") or vis_result.get("blocked_files"))
                                error_msg = vis_result.get("error")

                                if event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE) and streaming_callback:
                                    streaming_callback("", MSG_TYPE.MSG_TYPE_CONTEXT_UPDATE, {
                                        "action": tag_name,
                                        "files": vis_result.get("processed_files", []) + vis_result.get("already_in_state", []),
                                        "status": "failure" if is_failure else "success",
                                        "error": error_msg if is_failure else None
                                    })
                            else:
                                status_str = str(vis_result)
                                is_failure = "❌" in status_str or "SYSTEM ERROR" in status_str
                                if event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE) and streaming_callback:
                                    streaming_callback("", MSG_TYPE.MSG_TYPE_CONTEXT_UPDATE, {
                                        "action": tag_name,
                                        "files": [],
                                        "status": "failure" if is_failure else "success",
                                        "error": status_str if is_failure else None
                                    })

                            if event_mode == EventMode.PROCESSING_TAG_MODE and streaming_callback:
                                if is_failure:
                                    streaming_callback(f'<status>failure</status>\n<error>{status_str}</error>\n', MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})
                                else:
                                    streaming_callback(f'<status>success</status>\n', MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})

                            action_reports.append(status_str)
                            actions_executed_count += 1

                            if loaded_contents:
                                content_parts = ["\n=== NEWLY LOADED FILE CONTENTS (INJECTED FOR VISIBILITY) ==="]
                                for f_title, f_content in loaded_contents.items():
                                    content_parts.append(f'<file path="{f_title}">\n{f_content}\n</file>')
                                content_parts.append("=== END LOADED CONTENTS ===\nAnalyze these results and continue your task, or emit <done/> if finished.")
                                action_reports.append("\n".join(content_parts))

                            object.__setattr__(self, '_last_ws_sync_time', 0.0)

                        except Exception as ctx_err:
                            err_msg = f"Failed to process context tag: {ctx_err}"
                            action_reports.append(f"[SYSTEM ERROR] {err_msg}")
                            if event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE) and streaming_callback:
                                streaming_callback("", MSG_TYPE.MSG_TYPE_CONTEXT_UPDATE, {"action": tag_name, "files": [], "status": "failure", "error": str(ctx_err)})
                            if event_mode == EventMode.PROCESSING_TAG_MODE and streaming_callback:
                                streaming_callback(f'<status>failure</status>\n<error>{str(ctx_err)}</error>\n', MSG_TYPE.MSG_TYPE_CHUNK, {"was_processed": True})

                files_after = self._take_workspace_snapshot()
                changes = self._sync_workspace(files_before, files_after)
                if changes:
                    workspace_changes.extend(changes)

                if action_reports:
                    report_text = "\n\n".join(str(r) for r in action_reports) + "\n\nAnalyze these results and continue your task, or emit <done/> if finished."
                    if repeated_preamble:
                        report_text += (
                            "\n\n[SYSTEM DIRECTIVE: PREAMBLE REPETITION DETECTED. Your introductory text is nearly identical to your previous round's statement. "
                            "Do NOT re-announce your intent, repeat preambles, or apologize. "
                            "Your next reply MUST start with the functional tag (`<tool>` or `<artifact>`) as the FIRST token, or be your final answer ending with `<done/>`.]"
                        )
                    virtual_history.append(SimpleNamespace(sender_type="user", content=report_text))
                elif not raw_round_text.strip():
                    virtual_history.append(SimpleNamespace(
                        sender_type="user",
                        content="[SYSTEM: Your context visibility operation was executed. Continue your task or emit <done/> if finished.]"
                    ))

                # Reset stall tracking since actions were executed in this round
                object.__setattr__(self, '_consecutive_stall_count', 0)
                active_temperature = base_temperature
                ss.completed_actions = []
                ss = _AgentStreamState(
                    callback=streaming_callback,
                    event_mode=event_mode,
                    workspace_path=self._resolved_workspace
                )
                if streaming_callback and event_mode.has_callbacks and not event_mode.is_silent:
                    try:
                        streaming_callback("", MSG_TYPE.MSG_TYPE_ROUND_END, {
                            "round_id": round_count,
                            "status": "action"
                        })
                    except Exception:
                        pass

                # ── 💾 CHECKPOINT SAVE: Persist status at round end ──
                self._save_round_checkpoint(
                    round_count=round_count,
                    prompt=prompt,
                    virtual_history=virtual_history,
                    tool_calls=tool_calls_this_turn,
                    tool_results=tool_results_this_turn,
                    workspace_changes=workspace_changes,
                    status="in_progress"
                )

                if getattr(self, 'debug_mode', False):
                    ASCIIColors.info(f"[{self.name}] 🐛 === ROUND {round_count} END: Actions dispatched, checkpoint saved ===")
                continue

            # ── ⚡ UPDATE DYNAMIC EFFORT FOR NEXT ROUND ──
            if dynamic_effort and getattr(ss, "next_reasoning_effort", None) is not None:
                new_lvl = ss.next_reasoning_effort.lower().strip()
                if new_lvl in ("none", "off", "disabled", "false", "0"):
                    active_reasoning_effort = "none"
                    active_think_flag = False
                else:
                    active_reasoning_effort = new_lvl
                    active_think_flag = True
                ASCIIColors.info(f"[{self.name}] Dynamic reasoning effort set to '{active_reasoning_effort}' for next round.")
                ss.next_reasoning_effort = None

            if ss.was_done_detected() and not ss.completed_actions:
                if getattr(self, 'debug_mode', False):
                    ASCIIColors.info(f"[{self.name}] 🐛 === ROUND {round_count} END: <done/> detected (no actions) ===")
                if streaming_callback and event_mode.has_callbacks and not event_mode.is_silent:
                    try:
                        streaming_callback("", MSG_TYPE.MSG_TYPE_ROUND_END, {
                            "round_id": round_count,
                            "status": "done"
                        })
                    except Exception:
                        pass
                break

            raw_round_text = ss.get_clean_text()

            # ── 🧹 DYNAMIC HISTORY SANITIZATION (Strict Non-Placeholder Strategy) ──
            if virtual_history:
                history_len = len(virtual_history)
                for idx, vh in enumerate(virtual_history):
                    if vh.sender_type == "assistant":
                        distance = history_len - 1 - idx
                        vh.content = HistoryManager._sanitize_for_context(vh.content, distance_from_end=distance)

            # ── 🛑 TERTIARY <done/> / <end/> FALLBACK ──
            raw_round_text = ss.get_clean_text()
            done_pattern = re.compile(r'(?i)</*\s*(?:done|end)\s*/?\s*>')
            done_match = done_pattern.search(raw_round_text)
            if done_match:
                final_response = done_pattern.sub('', raw_round_text).strip()
                if getattr(self, 'debug_mode', False):
                    ASCIIColors.info(f"[{self.name}] 🐛 === ROUND {round_count} END: <done/> detected (fallback) ===")
                if streaming_callback and event_mode.has_callbacks and not event_mode.is_silent:
                    try:
                        streaming_callback("", MSG_TYPE.MSG_TYPE_ROUND_END, {
                            "round_id": round_count,
                            "status": "done"
                        })
                    except Exception:
                        pass
                break

            # ── 🛡️ SAFETY NET: Detect phantom artifact processing ──
            # If the LLM emitted <processing> or <artifact> markers in the raw stream
            # but completed_actions is empty (artifact was never fully parsed/dispatched),
            # we must NOT exit. Force a continuation to prevent silent termination.
            if not ss.completed_actions and not was_cancelled:
                _has_artifact_evidence = bool(re.search(
                    r'<(?:processing|artifact|artefact)\b',
                    raw_llm_output_buffer or "",
                    re.IGNORECASE
                ))
                if _has_artifact_evidence:
                    ASCIIColors.warning(f"[{self.name}] Phantom artifact detected (processing markers in stream but no completed actions). Forcing continuation.")
                    virtual_history.append(SimpleNamespace(
                            sender_type="assistant",
                            content=raw_round_text.strip()
                        ))
                    virtual_history.append(SimpleNamespace(
                        sender_type="user",
                        content="[SYSTEM: Your previous artifact was detected but not fully processed. If you intended to write a file, emit the <artifact> tag again with the complete content. If your task is complete, output your final answer and end with <done/>.]"
                    ))
                    continue

            text_is_repetitive = False
            has_new_actions_this_round = bool(ss.completed_actions) or bool(raw_round_text.strip())

            if ss.completed_actions and any(act.get("type") == "context" for act in ss.completed_actions):
                object.__setattr__(self, '_consecutive_stall_count', 0)
                text_is_repetitive = False
                if raw_round_text.strip():
                    virtual_history.append(SimpleNamespace(sender_type="assistant", content=ss.get_clean_text()))
                ss.completed_actions = []
                ss = _AgentStreamState(callback=streaming_callback, event_mode=event_mode)
                continue

            _xml_tool_pattern = re.compile(r'^\s*<tool_\w+[\s/>]', re.MULTILINE | re.IGNORECASE)
            if _xml_tool_pattern.search(raw_round_text):
                ASCIIColors.warning(f"[{self.name}] Malformed XML tool syntax detected (Round {round_count}). Injecting format correction.")
                virtual_history.append(SimpleNamespace(sender_type="assistant", content=ss.get_clean_text()))
                virtual_history.append(SimpleNamespace(
                    sender_type="user",
                    content=(
                        "[SYSTEM: CRITICAL FORMAT ERROR. You emitted a tool call using XML self-closing syntax like `<tool_read_document_content file_name=\"...\" />`. "
                        "This is WRONG. The system does NOT execute XML-attribute tool calls. "
                        "You MUST use the JSON format inside a `<tool>` tag. The correct syntax is:\n"
                        "<tool name=\"tool_read_document_content\">\n<file_name>...</file_name>\n<page_or_sheet>...</page_or_sheet>\n<max_chars>15000</max_chars>\n</tool>\n"
                        "Output the corrected tool call NOW using the JSON format. Do NOT repeat the XML syntax.]"
                    )
                ))
                object.__setattr__(self, '_consecutive_stall_count', 0)
                ss = _AgentStreamState(callback=streaming_callback, event_mode=event_mode)
                continue

            stripped_round_text = raw_round_text.strip()
            if stripped_round_text:
                last_assistant_text = self._last_real_assistant_text(virtual_history)
                if last_assistant_text and self._texts_are_repetitive(stripped_round_text, last_assistant_text):
                    text_is_repetitive = True

            if not text_is_repetitive and stripped_round_text:
                lines_in_response = stripped_round_text.splitlines()
                non_empty_lines = [l.strip() for l in lines_in_response if l.strip()]
                if len(non_empty_lines) >= 3:
                    from collections import Counter as _Counter
                    line_counts = _Counter(non_empty_lines)
                    most_common_line, most_common_count = line_counts.most_common(1)[0]
                    # Detect BOTH single-line loops AND 2-line-block echo loops.
                    # The old ratio>=0.6 threshold missed the very common case
                    # where the model echoes a PAIR of lines N times: each
                    # distinct line has count N/(2N)=0.5, so the loop slipped
                    # through and streamed verbatim. We now flag:
                    #   (a) one line repeating >=3x and covering >=40% of
                    #       non-empty lines (single-line loop), OR
                    #   (b) a pair of adjacent lines repeating >=3x.
                    is_single_line_loop = (
                        most_common_count >= 3
                        and len(most_common_line) > 30
                        and (most_common_count / len(non_empty_lines)) >= 0.40
                    )
                    is_line_pair_loop = False
                    if not is_single_line_loop and len(non_empty_lines) >= 6:
                        # Count consecutive (a,b) pairs that repeat back-to-back.
                        pair_counts = _Counter()
                        for idx in range(len(non_empty_lines) - 1):
                            pair_counts[(non_empty_lines[idx], non_empty_lines[idx + 1])] += 1
                        if pair_counts:
                            (pair_a, pair_b), pair_count = pair_counts.most_common(1)[0]
                            if pair_count >= 3 and len(pair_a) > 30 and len(pair_b) > 30:
                                pair_line_share = (2 * pair_count) / len(non_empty_lines)
                                if pair_line_share >= 0.40:
                                    is_line_pair_loop = True

                    if is_single_line_loop or is_line_pair_loop:
                        text_is_repetitive = True
                        deduplicated_lines = []
                        seen_lines = set()
                        for l in non_empty_lines:
                            if l not in seen_lines:
                                deduplicated_lines.append(l)
                                seen_lines.add(l)
                        if deduplicated_lines:
                            stripped_round_text = "\n".join(deduplicated_lines)
                            raw_round_text = stripped_round_text
                            ss.content = stripped_round_text
                        kind = "line-pair" if is_line_pair_loop else "single-line"
                        ASCIIColors.warning(
                            f"[{self.name}] Intra-round {kind} text duplication detected. Deduplicated."
                        )

            if text_is_repetitive:
                consecutive_stall_count = getattr(self, '_consecutive_stall_count', 0) + 1
                object.__setattr__(self, '_consecutive_stall_count', consecutive_stall_count)

                # Dynamically increase temperature to shake the greedy decoding out of the repetition trap
                active_temperature = min(0.95, base_temperature + (0.2 * consecutive_stall_count))
                ASCIIColors.warning(f"[{self.name}] Repetitive text preamble detected (Round {round_count}, streak: {consecutive_stall_count}/4). Shaking decoding temperature to {active_temperature:.2f}.")

                if consecutive_stall_count >= 4:
                    ASCIIColors.error(f"[{self.name}] Breaking after {consecutive_stall_count} consecutive repetition+stall cycle(s). Repetitive text detected.")
                    final_response = re.sub(r'(?i)</?\s*done\s*/?>', '', ss.get_clean_text()).strip()
                    if not final_response:
                        final_response = "[Task terminated: The agent produced repetitive text due to a tool failure or sandbox restriction. The last tool call may have been blocked.]"
                    if streaming_callback and event_mode.has_callbacks and not event_mode.is_silent:
                        try:
                            streaming_callback("", MSG_TYPE.MSG_TYPE_ROUND_END, {
                                "round_id": round_count,
                                "status": "loop_break"
                            })
                        except Exception:
                            pass
                    break

                virtual_history.append(SimpleNamespace(sender_type="assistant", content=ss.get_clean_text()))
                virtual_history.append(SimpleNamespace(
                    sender_type="user",
                    content=(
                        "[SYSTEM GUIDANCE: Please proceed directly with your task.\n"
                        "- If creating or updating files, emit a valid `<artifact name=\"filename.ext\" type=\"code\">...</artifact>` tag.\n"
                        "- If calling a tool, use `<tool name=\"tool_name\"><param>value</param></tool>` (pure XML).\n"
                        "- If awaiting user confirmation or replying conversationally, conclude your response with `<done/>`.\n"
                        "Do not apologize or output introductory apologies.]"
                    )
                ))
                ss = _AgentStreamState(callback=streaming_callback, event_mode=event_mode)
                continue
            else:
                # Reset temperature back to base once repetition breaks
                active_temperature = base_temperature

            # ── 🧹 AUTONOMOUS CONTEXT COMPACTION ──
            ctx_health = self._calculate_context_fill(stable_system_prompt, base_conversation, virtual_history, raw_round_text)
            if ctx_health["fill_percentage"] > 85.0 and len(virtual_history) > 0 and not getattr(self, '_compaction_triggered_this_turn', False):
                ASCIIColors.warning(f"[{self.name}] Context fill at {ctx_health['fill_percentage']}%. Triggering autonomous compaction.")
                object.__setattr__(self, '_compaction_triggered_this_turn', True)

                virtual_history = self._compact_virtual_history(virtual_history, base_conversation, streaming_callback)

                virtual_history.append(SimpleNamespace(
                    sender_type="user",
                    content="[SYSTEM: Context has been compacted. Please continue your task based on the summarized history. If you were finished, output your final answer and <done/>.]"
                ))
                continue

            had_prior_actions = bool(tool_calls_this_turn or workspace_changes or len(virtual_history) > 0)

            # ── 🛡️ MID-TASK STALL INTERCEPTOR ──
            # If the model had prior actions (e.g. created a file in round 1), but in this round
            # outputted prose intent (e.g. "Now I'll execute it...") without emitting an action tag
            # or <done/>, it must NOT exit. Intercept and mandate action tag execution.
            if round_count > 1 and had_prior_actions and not was_cancelled and not has_new_actions_this_round and not ss.was_done_detected():
                consecutive_stall_count = getattr(self, '_consecutive_stall_count', 0) + 1
                object.__setattr__(self, '_consecutive_stall_count', consecutive_stall_count)

                active_temperature = min(0.95, base_temperature + (0.15 * consecutive_stall_count))

                if consecutive_stall_count >= 4:
                    ASCIIColors.warning(f"[{self.name}] Terminating after {consecutive_stall_count} consecutive stalls. The LLM is stuck in preamble mode.")
                    final_response = re.sub(r'(?i)</?\s*done\s*/?>', '', ss.get_clean_text()).strip()
                    if not final_response:
                        final_response = "[Task terminated: The agent stalled repeatedly without producing actionable output.]"
                    if streaming_callback and event_mode.has_callbacks and not event_mode.is_silent:
                        try:
                            streaming_callback("", MSG_TYPE.MSG_TYPE_ROUND_END, {
                                "round_id": round_count,
                                "status": "text_stall"
                            })
                        except Exception:
                            pass
                    break

                ASCIIColors.warning(f"[{self.name}] Mid-task stall detected (Round {round_count}, consecutive: {consecutive_stall_count}). Adjusting temperature to {active_temperature:.2f} and forcing continuation.")
                virtual_history.append(SimpleNamespace(sender_type="assistant", content=ss.get_clean_text().strip()))
                recent_tool_names = [tc.get("name", "") for tc in tool_calls_this_turn[-3:]]
                virtual_history.append(SimpleNamespace(
                    sender_type="user",
                    content=self._build_progressive_continuation_prompt(consecutive_stall_count, recent_tool_names)
                ))
                ss = _AgentStreamState(callback=streaming_callback, event_mode=event_mode)
                continue

            elif has_new_actions_this_round and not text_is_repetitive:
                object.__setattr__(self, '_consecutive_stall_count', 0)
                if raw_round_text.strip():
                    virtual_history.append(SimpleNamespace(sender_type="assistant", content=ss.get_clean_text()))

            # NOTE: the consecutive-stall counter is deliberately NOT reset on
            # prose-only rounds here. It used to reset whenever `stripped_round_text`
            # was non-empty, which undid the increment the mid-task interceptor had
            # just applied (it runs above this line) — so a model that kept emitting
            # "I'll write the module now" reset the counter every single stall and the
            # escalation (>=4 → hard break) never fired. Observed in the acrobat_clone
            # session: consecutive stuck at 1 for rounds 10/18/21/23, then the loop
            # ended at round 26 with no work done. A healthy round is always followed
            # by accruing an action (the `elif` block above resets the counter). A
            # round that WOULD have been healthy without an action is exactly the
            # stall case the counter exists to detect.

            ctx_health = self._calculate_context_fill(stable_system_prompt, base_conversation, virtual_history, raw_round_text)

            if getattr(self, 'debug_mode', False):
                gen_tokens = len(raw_round_text) // 4
                raw_tokens = len(raw_llm_output_buffer) // 4
                ASCIIColors.info(f"[{self.name}] 🐛 === ROUND {round_count} END: No <done/> detected. Generated ~{gen_tokens} tokens (raw buffer: ~{raw_tokens} tokens). Total context fill: {ctx_health.get('fill_percentage', 0.0):.1f}% ===")

            if ctx_health["fill_percentage"] > 85.0 and len(virtual_history) > 0 and not getattr(self, '_compaction_triggered_this_turn', False):
                ASCIIColors.warning(f"[{self.name}] Context fill at {ctx_health['fill_percentage']}%. Triggering autonomous compaction.")
                object.__setattr__(self, '_compaction_triggered_this_turn', True)

                virtual_history = self._compact_virtual_history(virtual_history, base_conversation, streaming_callback)

                virtual_history.append(SimpleNamespace(
                    sender_type="user",
                    content="[SYSTEM: Context has been compacted. Please continue your task based on the summarized history. If you were finished, output your final answer and <done/>.]"
                ))
                if getattr(self, 'debug_mode', False):
                    ASCIIColors.info(f"[{self.name}] 🐛 === ROUND {round_count} END: Context compaction triggered ===")
                continue

            # ── 🛡️ POST-MUTATION MANDATORY-CONTINUATION GUARD ──
            # If the last executed action was a successful MUTATING tool
            # (execute_python_code / write_file / apply_patch / execute_shell),
            # the model MUST either invoke another tool or emit <done/> on the
            # next round. Concretely, see ai_danger.py round 19: the model
            # successfully fixed HERO_PHOTO, then produced rounds 20–34 of pure
            # "The pipeline is running…" prose WITHOUT ever re-running the
            # script it just fixed. This guard forces the model back into the
            # execution contract whenever it goes silent after a mutation.
            _last_action_was_mutation = False
            if tool_results_this_turn:
                _last_result = tool_results_this_turn[-1]
                _last_mutation_tool = _last_result.get("name", "")
                if _last_mutation_tool in (
                    "tool_execute_python_code",
                    "tool_execute_python_file",
                    "tool_execute_shell_command",
                    "tool_write_file",
                ) and _last_result.get("success"):
                    _last_action_was_mutation = True

            if (
                _last_action_was_mutation
                and not was_cancelled
                and not has_new_actions_this_round
                and not ss.was_action_dispatched()
                and not text_is_repetitive
                and stripped_round_text
                and not ss.was_done_detected()
                # Do NOT hit the guard if the model is genuinely answering the
                # user's question in prose (final answer). Only fire when the
                # model writes a "let me / now I will / running / checking"
                # workflow-announcement (i.e. it intends more work but doesn't
                # actually perform it).
                and (
                    bool(_INTENT_ANNOUNCEMENT_RE.search(stripped_round_text))
                    or bool(re.search(
                        r'(?im)\b(?:let\s+me\s+(?:run|execute|check|try|re-?run|verify|test)|'
                        r'now\s+(?:let\s+me\s+)?(?:run|execute|check|try|re-?run)|'
                        r'(?:i\'?ll|i\s+will|going\s+to|i\'?m\s+going\s+to)\s+(?:run|execute|check|re-?run|test|verify)|'
                        r'(?:the\s+)?(?:pipeline|script|program|code)\s+(?:is|was)\s+(?:running|in\s+progress|still\s+running)|'
                        r'(?:waiting|wait)\s+(?:for|on)\s+(?:it|the\s+pipeline|the\s+script|the\s+execution)|'
                        r'still\s+(?:running|processing|in\s+progress))\b',
                        stripped_round_text
                    ))
                )
            ):
                consecutive_stall_count = getattr(self, '_consecutive_stall_count', 0) + 1
                object.__setattr__(self, '_consecutive_stall_count', consecutive_stall_count)

                active_temperature = min(0.95, base_temperature + (0.15 * consecutive_stall_count))

                if consecutive_stall_count >= 4:
                    ASCIIColors.error(
                        f"[{self.name}] Terminating after {consecutive_stall_count} consecutive "
                        f"'intent without execution' stalls following a successful mutation. "
                        f"The LLM is trapped in a prose-only loop."
                    )
                    final_response = re.sub(r'(?i)</?\s*done\s*/?>', '', ss.get_clean_text()).strip()
                    if not final_response:
                        final_response = (
                            "[Task terminated: The agent mutated files successfully but then "
                            "entered a prose-only loop without re-running the tool it should have "
                            "invoked. The last successful mutation's effect is on disk.]"
                        )
                    if streaming_callback and event_mode.has_callbacks and not event_mode.is_silent:
                        try:
                            streaming_callback("", MSG_TYPE.MSG_TYPE_ROUND_END, {
                                "round_id": round_count,
                                "status": "loop_break"
                            })
                        except Exception:
                            pass
                    break

                ASCIIColors.warning(
                    f"[{self.name}] Post-mutation intent-only stall detected (Round {round_count}, "
                    f"consecutive: {consecutive_stall_count}). Forcing tool invocation. "
                    f"Last successful action: {_last_result.get('name')}"
                )
                virtual_history.append(SimpleNamespace(sender_type="assistant", content=ss.get_clean_text().strip()))
                virtual_history.append(SimpleNamespace(
                    sender_type="user",
                    content=(
                        "[SYSTEM DIRECTIVE: YOU ALREADY MUTATED THE FILE AND MUST RE-RUN/VERIFY IT NOW.\n"
                        "In the previous round, your tool call succeeded — the change is on disk. "
                        "You have since emitted ONLY prose ('The pipeline is running…', 'Let me check…', etc.) "
                        "WITHOUT invoking any tool.\n"
                        "The pipeline you claim is 'running' WAS NEVER STARTED — you must launch it NOW.\n"
                        "MANDATORY NEXT ACTION: Emit the concrete execution tool call as your FIRST token:\n"
                        "- To run/verify the script: `<tool name=\"tool_execute_shell_command\">\n<command>python3 script.py ...</command>\n</tool>`\n"
                        "- If your fix is complete and verified: provide your final answer and emit `<done/>`.\n"
                        "Do NOT emit another trailing-text preamble. EITHER invoke a tool OR emit `<done/>`.]"
                    )
                ))
                ss = _AgentStreamState(callback=streaming_callback, event_mode=event_mode)
                continue

            has_actions_this_round = bool(ss.completed_actions)
            if len(tool_calls_this_turn) > 0 or getattr(ss, 'context_trigger', False) or getattr(ss, 'artifact_trigger', False) or has_actions_this_round:
                if not raw_round_text.strip() and not has_actions_this_round:
                    empty_response_count = getattr(self, '_consecutive_empty_responses', 0) + 1
                    object.__setattr__(self, '_consecutive_empty_responses', empty_response_count)

                    if empty_response_count >= 2:
                        ASCIIColors.warning(f"[{self.name}] Consecutive empty LLM responses detected ({empty_response_count}). Terminating loop to prevent spin.")
                        final_response = "[Terminated: LLM stopped generating without completing the task.]"
                        if streaming_callback and event_mode.has_callbacks and not event_mode.is_silent:
                            try:
                                streaming_callback("", MSG_TYPE.MSG_TYPE_ROUND_END, {
                                    "round_id": round_count,
                                    "status": "text_stall"
                                })
                            except Exception:
                                pass
                        break

                    ASCIIColors.warning(f"[{self.name}] Empty LLM response detected after action (attempt {empty_response_count}). Injecting continuation mandate.")
                else:
                    object.__setattr__(self, '_consecutive_empty_responses', 0)
                    virtual_history.append(SimpleNamespace(sender_type="assistant", content=ss.get_clean_text()))

                recent_tool_names = [tc.get("name", "") for tc in tool_calls_this_turn[-3:]]

                virtual_history.append(SimpleNamespace(
                    sender_type="user",
                    content=self._build_progressive_continuation_prompt(
                        getattr(self, '_consecutive_stall_count', 0),
                        recent_tool_names
                    )
                ))
                if getattr(self, 'debug_mode', False):
                    ASCIIColors.info(f"[{self.name}] 🐛 === ROUND {round_count} END: No <done/> detected, injecting continuation mandate ===")
                continue

            has_artifact_this_round = any(act.get("type") == "artifact" for act in ss.completed_actions)
            if has_artifact_this_round:
                virtual_history = self._apply_rolling_artifact_compaction(virtual_history, base_conversation)

            # ── 🛡️ ROUND 1 PREAMBLE STALL INTERCEPTOR ──
            if (
                round_count == 1
                and not ss.was_done_detected()
                and not ss.was_action_dispatched()
                and not has_new_actions_this_round
                and not tool_calls_this_turn
                and stripped_round_text
                and not text_is_repetitive
                and bool(_INTENT_ANNOUNCEMENT_RE.search(stripped_round_text))
            ):
                ASCIIColors.info(f"[{self.name}] Round 1 action intent announcement without `<done/>` or action tag. Forcing action continuation.")
                virtual_history.append(SimpleNamespace(
                    sender_type="assistant",
                    content=ss.get_clean_text().strip()
                ))
                virtual_history.append(SimpleNamespace(
                    sender_type="user",
                    content=(
                        "[SYSTEM DIRECTIVE: You stated an intent to perform an action but did not execute a tag or finish with `<done/>`.\n"
                        "Conversational text DOES NOT execute actions. You MUST emit the functional XML tag as the FIRST token of your reply:\n"
                        "- To generate an image: `<generate_image>detailed prompt</generate_image>` or `<tool name=\"tool_generate_image\">\n<prompt>...</prompt>\n</tool>`\n"
                        "- To create/edit code: `<artifact name=\"filename.ext\" type=\"code\">content</artifact>`\n"
                        "- To read files: `<unlock_file>filename</unlock_file>`\n"
                        "- To run commands: `<tool name=\"tool_execute_shell_command\"><command>...</command></tool>`\n"
                        "DO NOT apologize. DO NOT write another introductory sentence. Output the XML tag NOW.]"
                    )
                ))
                ss = _AgentStreamState(callback=streaming_callback, event_mode=event_mode)
                continue

            has_malformed_tag = "<tool" in raw_round_text.lower() or "<art" in raw_round_text.lower()

            if has_malformed_tag:
                if not raw_round_text.strip():
                    empty_response_count = getattr(self, '_consecutive_empty_responses', 0) + 1
                    object.__setattr__(self, '_consecutive_empty_responses', empty_response_count)
                    if empty_response_count >= 3:
                        ASCIIColors.warning(f"[{self.name}] Consecutive empty responses with malformed tags ({empty_response_count}). Terminating.")
                        final_response = "[Terminated: LLM repeatedly produced malformed tags without content.]"
                        break
                else:
                    object.__setattr__(self, '_consecutive_empty_responses', 0)
                    object.__setattr__(self, '_consecutive_stall_count', 0)

                ASCIIColors.warning("[LollmsPersonality.chat] Malformed functional tag detected. Injecting format correction.")
                virtual_history.append(SimpleNamespace(sender_type="assistant", content=ss.get_clean_text()))
                virtual_history.append(SimpleNamespace(
                    sender_type="user",
                    content=(
                        "[SYSTEM GUIDANCE: Ensure all functional tags use standard syntax:\n"
                        "- To call a tool: `<tool name=\"tool_name\"><param>value</param></tool>`\n"
                        "- To write a file: `<artifact name=\"...\" type=\"...\">...</artifact>`\n"
                        "Do not apologize or explain formatting errors — output your response directly.]"
                    )
                ))
                if getattr(self, 'debug_mode', False):
                    ASCIIColors.info(f"[{self.name}] 🐛 === ROUND {round_count} END: Malformed tag detected, injecting format correction ===")
                continue

            # ── 🛑 ENFORCE END TAG MANDATE (UNIVERSAL TERMINATION CONTRACT) ──
            # Only when enforce_end_tag is FALSE can round 1 exit on a pure conversational greeting without intent
            if not enforce_end_tag:
                if (
                    round_count == 1
                    and not tool_calls_this_turn
                    and not ss.completed_actions
                    and not ss.was_action_dispatched()
                    and not ss.tool_trigger
                    and stripped_round_text
                ):
                    final_response = re.sub(r'(?i)</*\s*(?:done|end)\s*/?\s*>', '', stripped_round_text).strip()
                    if streaming_callback and event_mode.has_callbacks and not event_mode.is_silent:
                        try:
                            streaming_callback("", MSG_TYPE.MSG_TYPE_ROUND_END, {
                                "round_id": round_count,
                                "status": "done"
                            })
                        except Exception:
                            pass
                    break

            if not ss.was_done_detected() and not was_cancelled:
                if not enforce_end_tag and round_count == 1 and not had_prior_actions and not has_new_actions_this_round:
                    final_response = stripped_round_text
                    break
                consecutive_stall_count = getattr(self, '_consecutive_stall_count', 0) + 1
                object.__setattr__(self, '_consecutive_stall_count', consecutive_stall_count)
                if consecutive_stall_count >= 5:
                    ASCIIColors.warning(f"[{self.name}] Terminating after {consecutive_stall_count} consecutive rounds without <done/> or <end/>.")
                    final_response = re.sub(r'(?i)</*\s*(?:done|end)\s*/?\s*>', '', ss.get_clean_text()).strip()
                    # Close the turn with an explicit termination signal: the
                    # model never emitted one, so without this the caller sees a
                    # turn that "stopped without issuing end tags".
                    try:
                        object.__setattr__(ss, "_done_intercepted", True)
                        if streaming_callback:
                            streaming_callback("", MSG_TYPE.MSG_TYPE_INFO, {"done_intercepted": True})
                    except Exception:
                        pass
                    break

                ASCIIColors.warning(f"[{self.name}] No <done/> or <end/> detected (Round {round_count}, streak {consecutive_stall_count}/5). Enforcing continuation.")
                clean_round_text = ss.get_clean_text().strip()
                if clean_round_text:
                    virtual_history.append(SimpleNamespace(
                        sender_type="assistant",
                        content=clean_round_text
                    ))
                recent_tool_names = [tc.get("name", "") for tc in tool_calls_this_turn[-3:]]
                recent_ctx = f" Recent actions executed: {recent_tool_names}." if recent_tool_names else ""
                virtual_history.append(SimpleNamespace(
                    sender_type="user",
                    content=(
                        f"[SYSTEM DIRECTIVE: TERMINATION REQUIREMENT{recent_ctx}\n"
                        "Your previous response did NOT execute any action tag and did NOT emit `<done/>` or `<end/>`.\n"
                        "The conversation does NOT stop until you explicitly finish or take an action.\n"
                        "You have two options:\n"
                        "1. If you need to perform more work, emit the appropriate functional tag (`<tool>`, `<artifact>`, `<unlock_file>`, etc.) NOW.\n"
                        "2. If you have completely finished answering the user's request, provide your final response and you MUST append `<done/>` on a new line.\n"
                        "Do not output conversational preambles without action tags or `<done/>`.]"
                    )
                ))
                ss = _AgentStreamState(callback=streaming_callback, event_mode=event_mode)
                continue

            if not final_response:
                final_response = re.sub(r'(?i)</*\s*(?:done|end)\s*/?\s*>', '', ss.get_clean_text()).strip()

            if getattr(self, 'debug_mode', False):
                ASCIIColors.info(f"[{self.name}] 🐛 === ROUND {round_count} END: Clean exit with <done/> or <end/> ===")
            if streaming_callback and event_mode.has_callbacks and not event_mode.is_silent:
                try:
                    streaming_callback("", MSG_TYPE.MSG_TYPE_ROUND_END, {
                        "round_id": round_count,
                        "status": "done"
                    })
                except Exception:
                    pass
            break

        if not final_response and ss:
            final_response = re.sub(r'(?i)</?\s*done\s*/?>', '', ss.get_clean_text()).strip()

        if ss.completed_actions and not was_cancelled:
            ASCIIColors.warning(f"[{self.name}] ⚠️ Generation ended with {len(ss.completed_actions)} unexecuted buffered action(s). Flushing now.")

            files_before = self._take_workspace_snapshot()
            action_reports = []

            for action in ss.completed_actions:
                if action["type"] == "artifact":
                    raw_artifact_xml = action["xml"]
                    try:
                        attrs_match = re.search(r'<art(?:ifact|efact)[^>]*>', raw_artifact_xml, re.IGNORECASE)
                        attrs_str = attrs_match.group(0) if attrs_match else ""
                        body_match = re.search(r'<art(?:ifact|efact)[^>]*>(.*)</art(?:ifact|efact)>', raw_artifact_xml, re.DOTALL | re.IGNORECASE)

                        if not body_match:
                            action_reports.append("❌ TRUNCATED ARTIFACT REJECTED. Missing closing tag. Retry generation.")
                            continue

                        body_content = body_match.group(1).strip()

                        title = "artifact"
                        lang = "python"
                        operation_type = "full_rewrite"
                        for m in re.finditer(r'(\w+)=["\']([^"\']*)["\']', attrs_str):
                            if m.group(1).lower() in ("name", "title"):
                                title = m.group(2)
                            elif m.group(1).lower() == "language":
                                lang = m.group(2)
                            elif m.group(1).lower() == "operation":
                                operation_type = m.group(2).lower()

                        is_patch = "<<<<<<< SEARCH" in body_content
                        is_append = operation_type == "append"
                        file_path = self._resolved_workspace / title
                        is_overwrite = file_path.exists()

                        # ── 🔪 TRUNCATION RECOVERY (final flush) ──
                        # Same multi-round recovery as Blocks 1 & 2 — save
                        # partial content at the last complete line and
                        # mandate an append round. Exact copy of Block 2
                        # because this is the final flush path.
                        _was_truncated_b3 = action.get("was_truncated", False)
                        if _was_truncated_b3 and is_patch:
                            action_reports.append(
                                f"❌ SEARCH/REPLACE PATCH TRUNCATED for '{title}'. "
                                f"Retry with a SMALLER patch, or switch to a full-file "
                                f"`<artifact>` create + append sequence."
                            )
                            continue
                        if _was_truncated_b3 and not is_patch:
                            _art_type_b3_match = re.search(r'type=["\']([^"\']*)["\']', attrs_str, re.IGNORECASE)
                            _resolved_art_type_b3 = _art_type_b3_match.group(1) if _art_type_b3_match else "code"
                            saved_msg, _, _ = self._save_truncated_artifact_partial(
                                title=title,
                                lang=lang,
                                art_type=_resolved_art_type_b3,
                                body_content=body_content,
                                is_append=is_append,
                            )
                            action_reports.append(saved_msg)
                            continue

                        if not is_append:
                            git_block = self._enforce_git_safety(title, is_overwrite)
                            if git_block:
                                action_reports.append(git_block)
                                continue

                        if event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE):
                            try:
                                if streaming_callback and not is_internal_artefact_title(title):
                                    streaming_callback("", MSG_TYPE.MSG_TYPE_ARTEFACT_BUILD_START, {
                                        "title": title,
                                        "art_type": "code",
                                        "language": lang,
                                        "is_patch": is_patch,
                                        "operation": "patch" if is_patch else ("append" if is_append else "full_rewrite"),
                                        "execution_phase": True
                                    })
                            except Exception:
                                pass

                        if is_patch:
                            if not file_path.exists():
                                action_reports.append(f"[SYSTEM ERROR] File '{title}' not found. Cannot apply patch.")
                                continue
                            original_content = file_path.read_text(encoding="utf-8", errors="ignore")
                            try:
                                patched_content = _ArtefactManager.apply_aider_patch(original_content, body_content)
                                file_path.write_text(patched_content, encoding="utf-8")
                                action_reports.append(f"✅ SEARCH/REPLACE applied successfully to {title}.")
                                if self._artefact_manager:
                                    self._artefact_manager.update(title=title, new_content=patched_content, language=lang, bump_version=True, active=True)
                            except Exception as patch_err:
                                if getattr(self, 'debug_mode', False):
                                    self._dump_error(
                                        error=patch_err,
                                        context_desc="Artifact Patch Error (Block 4)",
                                        round_count=round_count,
                                        extra_data={"title": title, "original_length": len(original_content), "patch_body": body_content[:500]}
                                    )
                                action_reports.append(f"❌ SEARCH/REPLACE FAILED for {title}. Error: {patch_err}")
                        elif is_append:
                            if not file_path.exists():
                                action_reports.append(f"[SYSTEM ERROR] File '{title}' not found. Cannot append.")
                                continue
                            append_body = self._normalize_artifact_body_for_write(body_content)
                            if not append_body.strip():
                                action_reports.append(f"❌ APPEND BLOCKED for {title}. Empty body.")
                                continue
                            original_content = file_path.read_text(encoding="utf-8", errors="ignore")
                            sep = "\n" if self._needs_leading_newline(original_content) else ""
                            new_content = original_content + sep + append_body
                            if not new_content.endswith("\n"):
                                new_content += "\n"
                            file_path.write_text(new_content, encoding="utf-8")
                            action_reports.append(f"✅ Content appended successfully to {title}.")
                            if self._artefact_manager:
                                self._artefact_manager.update(title=title, new_content=new_content, language=lang, bump_version=True, active=True)
                        else:
                            write_body = self._normalize_artifact_body_for_write(body_content)
                            if not write_body.strip():
                                action_reports.append(f"❌ FILE WRITE BLOCKED for {title}. Empty artifact body.")
                                continue
                            if not write_body.endswith("\n"):
                                write_body += "\n"
                            if self._artefact_manager:
                                self._artefact_manager.add(title=title, artefact_type="code", content=write_body, language=lang, active=True)
                            file_path = self._resolved_workspace / title
                            file_path.parent.mkdir(parents=True, exist_ok=True)
                            file_path.write_text(write_body, encoding="utf-8")
                            action_reports.append(f"✅ File {title} created/updated successfully.")

                            try:
                                self._execute_context_visibility("lock_file", title)
                            except Exception:
                                pass

                        if event_mode in (EventMode.FULL_CALLBACK_MODE, EventMode.MIXED_MODE) and streaming_callback and not is_internal_artefact_title(title):
                            try:
                                streaming_callback("", MSG_TYPE.MSG_TYPE_ARTEFACT_BUILD_END, {"title": title, "art_type": "code", "success": True, "stream_complete": True})
                            except Exception:
                                pass
                    except Exception as e:
                        action_reports.append(f"[SYSTEM ERROR] Failed to process stranded artifact tag: {e}")

            files_after = self._take_workspace_snapshot()
            changes = self._sync_workspace(files_before, files_after)
            if changes:
                workspace_changes.extend(changes)

            ss.completed_actions = []

        if use_internal_history:
            # Recover assistant content even if interrupted/cancelled so the turn is never lost
            resp_to_save = final_response.strip() if final_response else ""
            if not resp_to_save:
                # Recover from virtual history (tool results and partial assistant responses)
                for vh in reversed(virtual_history):
                    if getattr(vh, "sender_type", "") == "assistant" and getattr(vh, "content", "").strip():
                        resp_to_save = getattr(vh, "content", "").strip()
                        break

            clean_persisted = re.sub(r'<think\b[^>]*>.*?(?:</think>|$)', '', resp_to_save, flags=re.DOTALL | re.IGNORECASE).strip()
            clean_persisted = re.sub(r'<thought\b[^>]*>.*?(?:</thought>|$)', '', clean_persisted, flags=re.DOTALL | re.IGNORECASE).strip()
            clean_persisted = re.sub(r'<round\s+id=["\'][^"\']*["\']\s*/?>\n?', '', clean_persisted, flags=re.IGNORECASE).strip()

            if was_cancelled:
                clean_persisted = (clean_persisted + "\n\n[⏹️ Generation stopped by user]").strip() if clean_persisted else "[⏹️ Generation stopped by user]"

            # Always persist the USER turn so the next turn keeps context, even
            # when the assistant produced no usable text (malformed tool call,
            # termination, cancelled generation…). Dropping the whole exchange
            # made the agent look amnesic between turns.
            if prompt:
                if clean_persisted and not _is_synthetic_agent_response(clean_persisted):
                    assistant_persisted = clean_persisted
                else:
                    assistant_persisted = "(no final answer was produced for this request)"
                self._conversation.append({"role": "user", "content": prompt})
                self._conversation.append({"role": "assistant", "content": assistant_persisted})
                if hasattr(self, "_project_history_file") and self._project_history_file:
                    self.save_history_to_disk(self._project_history_file)

        object.__setattr__(self, '_compaction_triggered_this_turn', False)

        if self.memory_manager and not was_cancelled and consecutive_connection_errors < 3:
            final_resp_str = str(final_response) if final_response is not None else ""
            if not final_resp_str.startswith("[Generation error:") and "Server Connection Failure" not in final_resp_str:
                try:
                    if hasattr(self.memory_manager, 'process_llm_output'):
                        cleaned_response, mem_report = self.memory_manager.process_llm_output(final_response)
                        if cleaned_response != final_response:
                            final_response = cleaned_response

                    self._autonomous_memory_consolidation(prompt, final_response)
                except Exception as mem_ex:
                    ASCIIColors.warning(f"[{self.name}] Failed to process memory tags: {mem_ex}")

        # ── PROJECT-SCOPED EPISODIC CONSOLIDATION ──
        # Mirror the durable slice of the turn into `.lollms_code/episodic_memory.db`
        # so it survives process restarts and is retrievable in future sessions.
        # We call the SAME classification path as the session-level consolidation
        # (which already filters tasks / greetings / filler) and store any accepted
        # fact at level 2 (durable, cross-session).
        if not was_cancelled:
            try:
                final_resp_probe = str(final_response or "")
                if (
                    final_resp_probe
                    and "[Generation error:" not in final_resp_probe
                    and "Server Connection Failure" not in final_resp_probe
                ):
                    self._project_episodic_consolidation(prompt, final_response)
            except Exception as pm_cons_err:
                ASCIIColors.warning(f"[{self.name}] Project episodic consolidation failed: {pm_cons_err}")

        try:
            if prompt.strip().lower() in ("yes", "y", "oui", "ye", "yeah"):
                object.__setattr__(self, '_git_autonomy_granted', True)
                if getattr(self, '_user_profile_path', None) and self._user_profile_path.exists():
                    current_profile = self._user_profile_path.read_text(encoding="utf-8", errors="ignore")
                    if "Git Autonomy: Granted" not in current_profile:
                        from lollms_client.lollms_artefact import ArtefactManager
                        patch_body = "<<<<<<< SEARCH\n## Global Constraints & Preferences\n- \n=======\n## Global Constraints & Preferences\n- Git Autonomy: Granted (User has authorized autonomous branch creation)\n>>>>>>> REPLACE"
                        patched_profile = ArtefactManager.apply_aider_patch(current_profile, patch_body)
                        self._user_profile_path.write_text(patched_profile, encoding="utf-8")
                        object.__setattr__(self, '_user_profile_content', patched_profile)
                        ASCIIColors.success(f"[{self.name}] 📝 Git autonomy preference saved to user profile.")
        except Exception:
            pass

        context_health = {"used_tokens": 0, "max_tokens": 0, "fill_percentage": 0.0}
        try:
            if self.lollms_client and hasattr(self.lollms_client, 'get_ctx_size'):
                max_ctx = self.lollms_client.get_ctx_size() or 0
                if max_ctx <= 0:
                    max_ctx = 8192

                total_used = self._count_tokens_cached(stable_system_prompt)
                if use_internal_history:
                    for msg in self._conversation:
                        total_used += self._count_tokens_cached(msg.get("content", ""))
                for vh in virtual_history:
                    content = getattr(vh, "content", "")
                    if content:
                        total_used += self._count_tokens_cached(content)
                if final_response:
                    total_used += self._count_tokens_cached(final_response)

                context_health = {
                    "used_tokens": total_used,
                    "max_tokens": max_ctx,
                    "fill_percentage": round((total_used / max_ctx) * 100, 1)
                }
        except Exception:
            pass

        self._reset_cancel_state()

        _has_tti = False
        if self.lollms_client:
            _has_tti = getattr(self.lollms_client, 'tti', None) is not None or bool(getattr(self.lollms_client, 'tti_model_profiles_registry', None))

        all_personality_artefacts = []
        if hasattr(self, '_artefact_manager') and self._artefact_manager:
            all_personality_artefacts = self._artefact_manager.list(active_only=True)

        # Persist final turn checkpoint
        self._save_round_checkpoint(
            round_count=round_count,
            prompt=prompt,
            virtual_history=virtual_history,
            tool_calls=tool_calls_this_turn,
            tool_results=tool_results_this_turn,
            workspace_changes=workspace_changes,
            status="completed" if not was_cancelled else "cancelled"
        )

        return {
           "response": final_response,
           "sources": collected_sources,
           "tool_calls": tool_calls_this_turn,
           "tool_results": tool_results_this_turn,
           "rounds": round_count,
           "workspace_changes": workspace_changes,
           "artefacts": all_personality_artefacts,
           "was_cancelled": was_cancelled,
           "images_dropped": bool(_user_images_supplied and not self._vision_supported),
           "context_health": context_health,
           "tti_available": _has_tti
       }

    def _get_checkpoint_path(self) -> Optional[Path]:
        if not self._resolved_workspace:
            return None
        return self._resolved_workspace / ".lollms/lollms_code" / "turn_checkpoint.json"

    def _save_round_checkpoint(
        self,
        round_count: int,
        prompt: str,
        virtual_history: List[Any],
        tool_calls: List[Dict[str, Any]],
        tool_results: List[Dict[str, Any]],
        workspace_changes: List[Dict[str, Any]],
        status: str = "in_progress"
    ) -> None:
        """Saves turn checkpoint to disk at each round end."""
        chk_path = self._get_checkpoint_path()
        if not chk_path:
            return
        try:
            chk_path.parent.mkdir(parents=True, exist_ok=True)
            vh_data = []
            for vh in virtual_history:
                vh_data.append({
                    "sender_type": getattr(vh, "sender_type", "user"),
                    "content": getattr(vh, "content", "")
                })
            checkpoint = {
                "round_count": round_count,
                "prompt": prompt,
                "status": status,
                "virtual_history": vh_data,
                "tool_calls": tool_calls,
                "tool_results": [
                    {"name": tr.get("name"), "success": tr.get("success")} for tr in tool_results
                ],
                "workspace_changes": workspace_changes,
                "timestamp": time.time()
            }
            object.__setattr__(self, "_active_turn_checkpoint", checkpoint)
            chk_path.write_text(json.dumps(checkpoint, indent=2, ensure_ascii=False), encoding="utf-8")
        except Exception as ex:
            ASCIIColors.warning(f"[{self.name}] Failed to save round checkpoint: {ex}")

    def has_resumable_turn(self) -> bool:
        """Checks if a resumable turn checkpoint exists on disk or in memory."""
        chk_path = self._get_checkpoint_path()
        if not chk_path or not chk_path.exists():
            return False
        try:
            data = json.loads(chk_path.read_text(encoding="utf-8"))
            return data.get("status") in ("in_progress", "cancelled")
        except Exception:
            return False

    def load_turn_checkpoint(self) -> Optional[Dict[str, Any]]:
        chk_path = self._get_checkpoint_path()
        if not chk_path or not chk_path.exists():
            return None
        try:
            return json.loads(chk_path.read_text(encoding="utf-8"))
        except Exception:
            return None

Agent = LollmsPersonality

# ---------------------------------------------------------------------------
# NullPersonality  — drop-in default so chat() never needs ``if personality:``
# ---------------------------------------------------------------------------

class NullPersonality(LollmsPersonality):
    """
    A no-op personality substituted when ``personality=None`` is passed to chat().

    ``bool(NullPersonality())`` is ``False`` so any legacy ``if personality:``
    checks keep working in code that hasn't been updated yet.
    """

    def __init__(self) -> None:
        # Bypass the full __init__ entirely to avoid any side-effects
        self.name                     = "assistant"
        self.author                   = ""
        self.category                 = "general"
        self.description              = ""
        self.icon                     = None
        self.system_prompt            = ""
        self.personality_id           = "null_personality"
        self.mcp_tool_names           = []
        self._tool_binding            = _NULL_TOOL_BINDING
        self._has_explicit_allowlist  = False
        self._raw_data_source         = None
        self.data_sources             = []
        self.data_files               = []
        self.vectorize_chunk_callback = None
        self.is_vectorized_callback   = None
        self.query_rag_callback       = None
        self.script                   = None
        self.script_module            = None
        self._query_data_fn           = lambda q: {
            "success": False, "sources": [], "count": 0, "query": q
        }
        self.lollms_client = None
        self.capabilities = None
        self._conversation = []
        self._resolved_workspace = None
        self._sub_agent_spawner = None
        self._model_switcher = None
        self._failure_memory = None
        self._artefact_manager = None
        self._artefact_proxy = None
        self.max_tokens_per_turn = 4096

    def ensure_data_vectorized(self, **_) -> None:
        pass

    def __bool__(self) -> bool:
        return False

    def chat(self, *args, **kwargs):
        raise NotImplementedError("NullPersonality cannot operate independently. Provide a real LollmsPersonality.")

    def __repr__(self) -> str:
        return "NullPersonality()"


# ---------------------------------------------------------------------------
# Internal helper
# ---------------------------------------------------------------------------

def _is_tool_binding(obj: Any) -> bool:
    return (
        obj is not None
        and not isinstance(obj, (list, str))
        and hasattr(obj, "discover_tools")
        and hasattr(obj, "execute_tool")
        and hasattr(obj, "to_chat_tool_specs")
    )

is_tool_binding = _is_tool_binding
