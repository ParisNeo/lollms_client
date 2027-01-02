import sys
import os
import io
import types
import uuid
import importlib.util
import ast
import copy
import difflib
import inspect
import re
import traceback
from pathlib import Path
from typing import Optional, List, Dict, Any, Union, Callable, Tuple

from builtins import compile as _native_compile

from lollms_client.lollms_tools_binding import LollmsToolBinding
from ascii_colors import ASCIIColors, trace_exception

from .tool_layout import (
    TOOLS_ENTRYPOINT,
    iter_library_candidates,
    iter_sibling_modules,
    resolve_library,
    resolve_library_entry,
)

BindingName = "LCPBinding"

# Module-level cache of parsed tool schemas keyed by (resolved_path, mtime_ns, size).
# Discovery parses every TOOLS.py (+ siblings) on each client construction; this
# memoization makes repeated discovery (every project open) near-instant.
_AST_PARSE_CACHE: Dict[tuple, List[Dict[str, Any]]] = {}
# Cache of per-file function-name sets (for dynamic-prompt hook detection).
_FUNC_NAMES_CACHE: Dict[tuple, set] = {}
# Per-workspace-root cache of the detected file-extension set. The workspace scan
# walks the whole tree (thousands of stat calls) and dominated LCP init (~1.9s);
# caching it (short TTL) makes repeated client construction within a GUI session
# near-instant while still refreshing when the workspace changes.
_WORKSPACE_SCAN_TTL_S = 30.0
_WORKSPACE_FILE_TYPES_CACHE: Dict[str, tuple] = {}  # root_str -> (ts, set)
# Extensions whose presence decides the office/document gates. Once ALL of these
# have been found the scan can stop early (no need to stat the rest of the tree).
_SCAN_INTERESTING_EXTS = frozenset({
    ".docx", ".docm", ".xlsx", ".xlsm", ".pptx", ".pptm", ".pdf",
    ".pbip", ".bim", ".tmdl", ".eml", ".ics", ".vcf",
    ".md", ".markdown", ".txt", ".csv", ".rtf",
})

# ── OFFICE-FAMILY LIBRARY GATE (fail-closed) ──
# Per-software toolsets: without their explicit session flag they are EXCLUDED
# from discovery/mounting. This prevents office toolsets from auto-appearing in
# every session (the as_is leak class).
_OFFICE_LIBRARY_STEMS = frozenset({
    "pptx_builder", "docx_mastery", "pptx_mastery", "xlsx_mastery",
    "powerpoint_tools", "word_tools", "excel_tools",
    # PDF toolset — same explicit-flag gating contract as the OOXML toolsets.
    # Registration in both this set and _PER_SOFTWARE_GATES means the mount
    # is refused unless enable_pdf is delivered via set_session_flags().
    "pdf_tools",
    # Microsoft-ecosystem siblings beyond the OOXML trio: Power BI semantic
    # models and Outlook items. Same per-software contract — each declares
    # TOOL_LIBRARY_LOAD_FLAG and is additionally held closed by this
    # office-family session gate unless its own flag is delivered.
    "powerbi_tools", "outlook_tools",
})
# Per-software stems gate on their OWN flag only (fail-closed when absent).
_PER_SOFTWARE_GATES = {
    "powerpoint_tools": ("enable_powerpoint",),
    "word_tools": ("enable_word",),
    "excel_tools": ("enable_excel",),
    # PDF toolkit — same fail-closed per-software contract as the OOXML toolsets.
    # The chat layer drives enable_pdf from the explicit chat flag AND from
    # file-type auto-detection (.pdf found in workspace/artefacts).
    "pdf_tools": ("enable_pdf",),
    # Power BI (.bim/.tmdl/.pbip semantic models) and Outlook (.eml/.ics/.vcf)
    # toolsets — same fail-closed per-software contract as the OOXML toolsets.
    # The chat layer drives both from the explicit chat flag AND from
    # file-type auto-detection in the discussion workspace/artefacts.
    "powerbi_tools": ("enable_powerbi",),
    "outlook_tools": ("enable_outlook",),
}

# Per-software stems also auto-activate when a matching file type is present
# in the workspace. This lets the LLM handle existing office files "as is"
# even when the corresponding chat flag is off. When no matching file exists,
# the per-software flag remains the sole gate (fail-closed).
_PER_SOFTWARE_FILE_TYPES = {
    "word_tools": (".docx", ".docm"),
    "excel_tools": (".xlsx", ".xlsm"),
    "powerpoint_tools": (".pptx", ".pptm"),
    "pdf_tools": (".pdf",),
    "powerbi_tools": (".pbip", ".bim", ".tmdl"),
    "outlook_tools": (".eml", ".ics", ".vcf"),
}

# ── DOCUMENT-FAMILY LIBRARY GATE (file-type aware) ──
# Document-family toolsets (as_is_document_tools, document_editor) are admitted
# based on which file types are ACTUALLY PRESENT in the workspace. Dropping a
# PDF into the workspace mounts the PDF-capable document toolset automatically —
# no enable_office_files flag required. The library declares the extensions it
# handles via a module-level attribute:
#
#     TOOL_LIBRARY_FILE_TYPES = [".pdf", ".docx", ".xlsx", ".pptx"]
#
# When a stem in this family declares file types AND at least one of those
# extensions is found in the workspace, it is admitted. When a stem in this
# family does NOT declare file types, it falls back to the legacy office gate
# (enable_office_files), preserving backward compatibility.
_DOCUMENT_LIBRARY_STEMS = frozenset({
    "as_is_document_tools", "document_editor",
    # `pdf_tools` shares the file-type gate: declares TOOL_LIBRARY_FILE_TYPES
    # = [".pdf"] in step 2 and is admitted only when a PDF is present (or
    # enable_pdf / enable_office_files are set).
    "pdf_tools",
    # `classic_document_tools` (step 2) declares the classic text extensions
    # (.txt/.md/.py/.js/... etc.) and auto-mounts when any is present. No flag
    # is required — file presence is the entire admission criterion.
    "classic_document_tools",
    # `markdown_tools` declares TOOL_LIBRARY_FILE_TYPES = [".md", ".markdown"]
    # and auto-mounts whenever a Markdown file is present in the workspace.
    "markdown_tools",
})

# Directory names skipped while scanning the workspace for file-type detection.
_SKIP_SCAN_DIRS = frozenset({
    ".git", ".hg", ".svn", "node_modules", "__pycache__", ".venv",
    "venv", ".mypy_cache", ".pytest_cache", "dist", "build", ".tox",
})
# Ceiling on how deep the workspace scan goes (safety for very large trees).
_WORKSPACE_SCAN_MAX_DEPTH = 4


def _office_library_admitted(
    stem: str,
    session_flags: Optional[Dict[str, Any]],
    workspace_file_types: Optional[Any] = None,
) -> bool:
    """Resolves office-family admission for a per-software library stem.

    Per-software stems (powerpoint_tools/word_tools/excel_tools) are admitted
    when EITHER:
      1. Their own session flag is truthy (explicit opt-in), OR
      2. A file with a matching extension is present in the workspace
         (auto-activation so existing office files can be handled "as is").

    When neither condition holds, the stem is fail-closed (excluded).
    """
    if stem not in _OFFICE_LIBRARY_STEMS:
        return True
    flags = session_flags if isinstance(session_flags, dict) else {}
    own_gates = _PER_SOFTWARE_GATES.get(stem)
    if own_gates is not None:
        if any(bool(flags.get(g)) for g in own_gates):
            return True
        # File-presence auto-activation: a matching workspace file admits the
        # toolset even when the chat flag is off.
        declared = _PER_SOFTWARE_FILE_TYPES.get(stem, ())
        if declared:
            present = {str(t).lower() for t in (workspace_file_types or set())}
            if any(ext.lower() in present for ext in declared):
                return True
        return False
    office_enabled = bool(flags.get("enable_office_files")) or any(
        bool(flags.get(g)) for gates in _PER_SOFTWARE_GATES.values() for g in gates
    )
    return office_enabled


def _document_library_admitted(
    stem: str,
    session_flags: Optional[Dict[str, Any]],
    workspace_file_types: Optional[Any],
    declared_file_types: Optional[List[str]],
) -> bool:
    """Resolves document-family admission for a library stem.

    Admission rules (any one suffices):
      1. `enable_office_files` is truthy (backward-compat escape hatch).
      2. The library declares `TOOL_LIBRARY_FILE_TYPES` AND at least one of
         those extensions is present in the workspace.

    When the library does not declare any file types, this falls back to the
    legacy office gate so existing behaviour is preserved.
    """
    if stem not in _DOCUMENT_LIBRARY_STEMS:
        return True

    flags = session_flags if isinstance(session_flags, dict) else {}
    if bool(flags.get("enable_office_files")):
        return True

    declared = {
        f".{str(t).lower().lstrip('.')}"
        for t in (declared_file_types or [])
        if t
    }
    if not declared:
        return _office_library_admitted(stem, session_flags, workspace_file_types)

    present = {str(t).lower() for t in (workspace_file_types or set())}
    return bool(declared & present)


class LCPBinding(LollmsToolBinding):
    """
    Local LollmsCommunicationProtocol (LCP) Binding.
    
    PHILOSOPHY:
    - Tools are agnostic Python scripts.
    - Tools receive the unified host runtime via the reserved `env` parameter — a
never-None façade (`env.llm`, `env.tti`, `*_model_profiles`, `*_switch`,
`env.client`, `env.discussion`, `env.tool_context`, `env.custom`) whose
sub-attributes must be feature-checked for None.
    - Tools operate on files in the current working directory.
    - The Binding handles environment setup (CWD, sync) transparently.
    - Host-Configurable parameters are invisible to the LLM and enforced by the host app.
    """

    # ── Sandbox gated-task registry (single source of truth) ──
    # Every confirmation prompt a tool may raise MUST declare one of these
    # categories. "Always allow" answers are recorded per (discussion,
    # category) so a user accepting process execution in discussion A never
    # silently unlocks it in discussion B.
    GATED_TASK_CATEGORIES: Tuple[str, ...] = (
        "process_execution",   # running shells / subprocesses (system_shell, python kernel)
        "internet_access",     # HTTP(S) fetches, websearch, internet_import
        "file_write",          # writing/deleting files outside the safe workspace
        "filesystem_delete",   # destructive filesystem ops (rm, rmtree)
        "external_api",        # third-party authenticated API calls
        "computer_use",        # desktop/UI automation (clicks, keystrokes)
        "code_execution",      # executing LLM-authored code (execute_python)
    )

    def __init__(self, host_tool_configs: Optional[Dict[str, Dict[str, Any]]] = None, **kwargs: Any):
        super().__init__(binding_name="LCP")

        # Host-provided configurations for tools (e.g., {"system_shell": {"autonomy_level": "safe"}})
        self.host_tool_configs: Dict[str, Dict[str, Any]] = host_tool_configs or {}
        self.confirm_handler: Optional[Callable] = kwargs.get("confirm_handler")
        self.user_interaction_handler: Optional[Callable] = kwargs.get("user_interaction_handler")

        # Per-discussion "always allow" gate store.
        #   key   -> discussion id (hashable), or "__host__" when no discussion
        #           object is available (personality chat / bare tool calls)
        #   value -> set of GATED_TASK_CATEGORIES the user has permanently
        #           accepted for that discussion
        # This structure NEVER crosses discussion boundaries: a new discussion
        # starts with an empty set, and reset_discussion_gates() clears it.
        self._discussion_gates: Dict[Any, set] = {}
        self._no_discussion_scope: str = "__host__"

        # Last toolset init failure, keyed by module identity. When a toolset's
        # ``TOOLS.py`` fails during import/exec (e.g. ``ModuleNotFoundError``),
        # ``_get_or_load_tool_module`` returns ``None`` and ``execute_tool``
        # returns an error envelope. Storing the real formatted traceback here
        # lets ``execute_tool`` surface the true cause instead of the useless
        # generic "Tool initialization failed" message.
        self._last_tool_init_error: Dict[str, str] = {}

        # Resolve Direct Tool Files (must resolve first: explicit tool_files implies an empty folder scan)
        self.tool_files: List[Path] = []
        files_input = kwargs.get("tool_files")
        if files_input:
            if isinstance(files_input, (str, Path)):
                self.tool_files.append(Path(files_input))
            elif isinstance(files_input, list):
                for f in files_input:
                    self.tool_files.append(Path(f))

        # Resolve Multi-Folder Config
        self.tools_folders: List[Path] = []
        folders_input = kwargs.get("tools_folders") or kwargs.get("tools_folder_path")
        if folders_input:
            if isinstance(folders_input, (str, Path)):
                self.tools_folders.append(Path(folders_input))
            elif isinstance(folders_input, list):
                for f in folders_input:
                    self.tools_folders.append(Path(f))
        elif not self.tool_files:
            self.tools_folders.append(Path(__file__).parent / "default_tools")

        self._load_flag_kwargs: Dict[str, Any] = kwargs

        # Session flags (set by the host chat layer via set_session_flags).
        # Office-family and document-family libraries are gated against these;
        # absent flags are fail-closed.
        self.session_flags: Dict[str, Any] = {}

        # Workspace folders used for file-type detection. Document-family
        # toolsets mount themselves when a matching file is found (e.g.
        # as_is_document_tools auto-loads when a .pdf exists). Defaults to CWD,
        # overridable via `workspace_paths` / `workspace_path` kwargs.
        self.workspace_paths: List[Path] = self._resolve_workspace_paths(kwargs)

        # Cached set of lowercase extensions (".pdf", ".docx", ...) detected
        # in the workspace. Populated eagerly here and refreshed on every
        # set_session_flags() call.
        self._workspace_file_types: set = set()
        self._refresh_workspace_file_types()

        self.discovered_tools: List[Dict[str, Any]] = []
        self._dynamic_tool_modules: Dict[str, types.ModuleType] = {}
        self._discover_local_tools()

    def set_session_flags(self, flags: Optional[Dict[str, Any]]) -> None:
        """Registers session feature flags and re-runs discovery.

        On flag change we:
          * Re-scan the workspace (document-family gating is file-type-driven).
          * Re-run discovery so office-/document-family libraries mount/unmount.
          * Enforce the RSI toolsmith split: ``tool_maker`` is ALWAYS mounted
            so the vital tools-manipulation surface (read/write/test/revert/
            discard/list_versions) stays available without any flag. Only the
            heavy RSI act-phase tools (``tool_run_test_agent``) and the
            promotion tool (``tool_commit_toolset``) are hidden when
            ``enable_toolsmith`` is falsy — the tools themselves are still
            callable via ``execute_tool`` for tests and the GUI, they just
            never leak into the LLM's auto-discovered tool-spec list.

        Implementation detail: no more force-unmount on True→False. The
        visibility split happens inside ``discover_tools()`` based on
        ``session_flags["enable_toolsmith"]``.
        """
        self.session_flags = dict(flags) if isinstance(flags, dict) else {}
        self._refresh_workspace_file_types()
        self._discover_local_tools()
        # Spec memo must be dropped whenever flags change, since the visible
        # tool set can now be filtered by the toolsmith flag.
        try:
            self.invalidate_chat_specs_cache()
        except Exception:
            pass

    def _force_unmount_toolmaker(self) -> None:
        """Drops every ``tool_maker`` tool from ``discovered_tools`` (fail-closed).

        Called from set_session_flags when ``enable_toolsmith`` transitions
        from True to False, and from mount_tool_library when an explicit
        mount is attempted without the flag. Never raises.
        """
        try:
            self.discovered_tools = [
                t for t in self.discovered_tools
                if not (
                    t.get("_library_name") == "tool_maker"
                    or (t.get("_python_file_path") or "").replace("\\", "/").find("/tool_maker/") != -1
                )
            ]
            self.invalidate_chat_specs_cache()
        except Exception:
            pass

    def refresh_workspace_file_types(self) -> None:
        """Public hook: re-scans the workspace and re-runs discovery so newly
        added/removed files trigger mount/unmount of document-family toolsets
        without requiring a flag change."""
        self._refresh_workspace_file_types()
        self._discover_local_tools()

    @property
    def tools_folder_path(self) -> Optional[Path]:
        return self.tools_folders[0] if self.tools_folders else None

    def _parse_tool_via_ast(self, py_file_path: Path) -> List[Dict[str, Any]]:
        # Tool-file AST parsing is pure/deterministic per file content and is by
        # far the most expensive step of LCP discovery (each TOOLS.py + sibling is
        # read & AST-parsed). It ran on EVERY LollmsClient construction (~17s for
        # ~40 toolsets). Cache the parsed schemas keyed by (path, mtime_ns, size)
        # so unchanged tool files are parsed only once per process; callers get a
        # deep copy because discovered tool_defs are mutated downstream.
        try:
            key = self._ast_cache_key(py_file_path)
            if key is not None:
                cached = _AST_PARSE_CACHE.get(key)
                if cached is not None:
                    return copy.deepcopy(cached)
        except Exception:
            key = None
        try:
            code_text = py_file_path.read_text(encoding="utf-8")
            tree = ast.parse(code_text)

            def _iter_functions_ordered(node):
                for child in ast.iter_child_nodes(node):
                    if isinstance(child, ast.FunctionDef):
                        yield child
                    else:
                        yield from _iter_functions_ordered(child)

            tools = []
            for node in _iter_functions_ordered(tree):
                if node.name.startswith("tool_"):
                    tool_def = self._extract_single_tool_schema(node, py_file_path)
                    if tool_def:
                        tools.append(tool_def)

            result = tools if tools else None
            if key is not None and result is not None:
                try:
                    _AST_PARSE_CACHE[key] = copy.deepcopy(result)
                except Exception:
                    pass
            return result
        except Exception as e:
            ASCIIColors.warning(f"AST parse failed for '{py_file_path.name}': {e}. Attempting regex fallback.")
            return self._parse_tool_via_regex(py_file_path)

    def _ast_cache_key(self, py_file_path: Path):
        try:
            st = py_file_path.stat()
            return (str(py_file_path.resolve()), int(st.st_mtime_ns), int(st.st_size))
        except Exception:
            return None

    def _cached_function_names(self, py_file_path: Path) -> set:
        """Returns the set of top-level function names in a tool file, cached by
        (path, mtime_ns, size). Replaces a redundant per-file re-read + re-parse
        in _load_tool_file (used only to detect <tool>_prompt hooks)."""
        try:
            key = self._ast_cache_key(py_file_path)
            if key is not None:
                cached = _FUNC_NAMES_CACHE.get(key)
                if cached is not None:
                    return cached
        except Exception:
            key = None
        names: set = set()
        try:
            tree = ast.parse(py_file_path.read_text(encoding="utf-8"))
            names = {n.name for n in ast.walk(tree) if isinstance(n, ast.FunctionDef)}
        except Exception:
            names = set()
        if key is not None:
            try:
                _FUNC_NAMES_CACHE[key] = names
            except Exception:
                pass
        return names


    def _parse_tool_via_regex(self, py_file_path: Path) -> Optional[List[Dict[str, Any]]]:
        """
        Lightweight regex-based fallback when AST parsing fails (e.g., partially
        syntactically invalid files). Extracts 'tool_' function names, docstrings,
        and simple type-annotated parameters. Never raises.
        """
        try:
            code_text = py_file_path.read_text(encoding="utf-8", errors="ignore")
        except Exception as read_err:
            ASCIIColors.error(f"[LCP] Cannot read tool file '{py_file_path.name}': {read_err}")
            return None

        func_pattern = re.compile(
            r'^[ \t]*def\s+(tool_\w+)\s*\(([^)]*)\)\s*(?:->\s*[^:]+)?:',
            re.MULTILINE
        )
        tools: List[Dict[str, Any]] = []

        for func_match in func_pattern.finditer(code_text):
            tool_name = func_match.group(1)
            params_str = func_match.group(2)

            body_start = func_match.end()
            docstring = ""
            doc_match = re.search(
                r'"""(.*?)"""', code_text[body_start:body_start + 4000], re.DOTALL
            )
            if doc_match:
                docstring = doc_match.group(1).strip()
            description = docstring.split("\n\n")[0].strip() if docstring else f"Executes {tool_name}."

            properties: Dict[str, Any] = {}
            required: List[str] = []

            for param_raw in params_str.split(","):
                param = param_raw.strip()
                if not param or param.startswith("*") or ":" not in param:
                    if param and param.split("=")[0].strip() and param.split("=")[0].strip() not in ("args", "kwargs", "discussion_instance", "lollms_client_instance", "tool_context", "user_interaction_handler", "env"):
                        p_name = param.split("=")[0].strip()
                        properties[p_name] = {"type": "string", "description": f"Parameter '{p_name}'"}
                        if "=" not in param:
                            required.append(p_name)
                    continue

                p_name, p_type_raw = param.split(":", 1)
                p_name = p_name.strip()
                if not p_name or p_name in ("args", "kwargs", "discussion_instance", "lollms_client_instance", "tool_context", "user_interaction_handler", "env"):
                    continue

                p_type_raw = p_type_raw.strip().lower()
                p_type = "string"
                if "int" in p_type_raw:
                    p_type = "integer"
                elif "float" in p_type_raw or "number" in p_type_raw:
                    p_type = "number"
                elif "bool" in p_type_raw:
                    p_type = "boolean"
                elif "list" in p_type_raw or "array" in p_type_raw:
                    p_type = "array"
                elif "dict" in p_type_raw or "object" in p_type_raw:
                    p_type = "object"

                is_optional = "=" in param
                entry = {"type": p_type, "description": f"Parameter '{p_name}'"}
                if is_optional:
                    default_match = re.search(r'=\s*(.+)$', param)
                    if default_match:
                        entry["default"] = default_match.group(1).strip().strip("'\"")
                else:
                    required.append(p_name)
                properties[p_name] = entry

            tools.append({
                "name": tool_name,
                "description": description,
                "input_schema": {
                    "type": "object",
                    "properties": properties,
                    "required": required
                },
                "_python_file_path": str(py_file_path.resolve()),
                "_parsed_via_regex_fallback": True
            })

        return tools if tools else None

    def _extract_single_tool_schema(self, func_node: ast.FunctionDef, py_file_path) -> Optional[Dict[str, Any]]:
        tool_name = func_node.name
        docstring = ast.get_docstring(func_node) or ""
        description = docstring.strip().split("\n\n")[0].strip() if docstring else "No description provided."

        doc_params = {}
        if docstring:
            for line in docstring.splitlines():
                m = re.match(r'^(?:[-\*\d\.]+\s*)?([a-zA-Z0-9_]+)\s*(?:\(([^)]+)\))?\s*[:\-]\s*(.+)', line.strip())
                if m:
                    doc_params[m.group(1).strip()] = m.group(3).strip()

        properties = {}
        required = []
        args_list = func_node.args.args
        defaults_list = func_node.args.defaults
        defaults_offset = len(args_list) - len(defaults_list) if defaults_list else len(args_list)

        for idx, arg in enumerate(args_list):
            arg_name = arg.arg
            if arg.arg in ("args", "kwargs", "discussion_instance", "lollms_client_instance", "tool_context", "user_interaction_handler", "env"):
                continue

            arg_type = "string"
            if arg.annotation:
                anno_str = ast.unparse(arg.annotation).strip().lower()
                if "int" in anno_str: arg_type = "integer"
                elif "float" in anno_str or "number" in anno_str: arg_type = "number"
                elif "bool" in anno_str: arg_type = "boolean"
                elif "list" in anno_str or "array" in anno_str: arg_type = "array"
                elif "dict" in anno_str or "object" in anno_str: arg_type = "object"

            has_default = idx >= defaults_offset
            default_val = None
            if has_default and defaults_list:
                default_node = defaults_list[idx - defaults_offset]
                try:
                    default_val = ast.literal_eval(default_node)
                except:
                    default_val = ast.unparse(default_node).strip("'\"")

            desc = doc_params.get(arg_name, f"Parameter '{arg_name}'")
            properties[arg_name] = {"type": arg_type, "description": desc}
            if has_default:
                properties[arg_name]["default"] = default_val
            else:
                required.append(arg_name)

        if not properties and docstring:
            for line in docstring.splitlines():
                m = re.match(r'^(?:[-\*\d\.]+\s*)?([a-zA-Z0-9_]+)\s*(?:\(([^)]+)\))?\s*[:\-]\s*(.+)', line.strip())
                if m:
                    p_name = m.group(1).strip()
                    p_type_raw = (m.group(2) or "string").lower().strip()
                    p_desc = m.group(3).strip()
                    if p_name.lower() in ("args", "parameters", "returns", "example"): continue

                    p_type = "string"
                    if "int" in p_type_raw: p_type = "integer"
                    elif "float" in p_type_raw: p_type = "number"
                    elif "bool" in p_type_raw: p_type = "boolean"

                    properties[p_name] = {"type": p_type, "description": p_desc}
                    if "optional" not in p_type_raw and "default" not in p_type_raw:
                        required.append(p_name)

        # Record the ACTUAL source file. Earlier versions reconstructed
        # ``default_tools/<stem>/<stem>.py`` here, which breaks the canonical
        # ``TOOLS.py`` layout and custom tool folders. Passing the real entry
        # path lets the standard apply uniformly (folder-driven, not name-driven).
        return {
            "name": tool_name,
            "description": description,
            "input_schema": {
                "type": "object",
                "properties": properties,
                "required": required
            },
            "_python_file_path": str(Path(py_file_path).resolve()) if py_file_path else None,
            "_library_name": Path(py_file_path).parent.name if py_file_path else None,
        }

    def _library_load_flag(self, py_file: Path) -> Optional[str]:
        """
        Returns the TOOL_LIBRARY_LOAD_FLAG name declared by a library file,
        or None when the library is not gated.
        """
        try:
            code_text = py_file.read_text(encoding="utf-8")
        except Exception:
            return None

        match = re.search(
            r'^TOOL_LIBRARY_LOAD_FLAG\s*=\s*["\']([A-Za-z0-9_]+)["\']',
            code_text,
            re.MULTILINE,
        )
        return match.group(1) if match else None

    def _read_library_file_types(self, py_file: Path) -> List[str]:
        """Returns the extensions a library declares via TOOL_LIBRARY_FILE_TYPES.

        Example declaration inside a library module:

            TOOL_LIBRARY_FILE_TYPES = [".pdf", ".docx"]

        Returns an empty list when the library is not file-type-gated.
        """
        try:
            code_text = py_file.read_text(encoding="utf-8")
        except Exception:
            return []
        match = re.search(
            r'^TOOL_LIBRARY_FILE_TYPES\s*=\s*([\[\(].*?[\]\)])',
            code_text,
            re.MULTILINE | re.DOTALL,
        )
        if not match:
            return []
        return [ext.lower() for ext in re.findall(r'["\']([^"\']+)["\']', match.group(1))]

    def _resolve_workspace_paths(self, kwargs: Dict[str, Any]) -> List[Path]:
        """Resolves the folders to scan for workspace file-type detection."""
        raw = kwargs.get("workspace_paths") or kwargs.get("workspace_path")
        candidates: List[Path] = []
        if isinstance(raw, (str, Path)):
            candidates.append(Path(raw))
        elif isinstance(raw, (list, tuple)):
            for entry in raw:
                try:
                    candidates.append(Path(entry))
                except Exception:
                    continue
        if not candidates:
            candidates.append(Path.cwd())
        return [p.resolve() for p in candidates if p.exists() and p.is_dir()]

    def _refresh_workspace_file_types(self) -> None:
        """(Re-)populates `_workspace_file_types` by scanning workspace folders.

        Bounded by depth and VCS/cache-directory exclusions so huge trees do
        not slow down discovery. Results are cached per workspace root (short
        TTL) so repeated LCPBinding constructions within a session do not re-walk
        the whole tree every time (this scan dominated LCP init at ~1.9s).
        """
        import time as _t
        now = _t.time()
        detected: set = set()
        for root in self.workspace_paths:
            try:
                root_str = str(Path(root).resolve())
            except Exception:
                root_str = str(root)
            cached = _WORKSPACE_FILE_TYPES_CACHE.get(root_str)
            if cached is not None and (now - cached[0]) < _WORKSPACE_SCAN_TTL_S:
                detected |= cached[1]
                continue
            root_detected: set = set()
            try:
                self._scan_workspace_for_file_types(root, depth=0, detected=root_detected)
            except Exception:
                pass
            _WORKSPACE_FILE_TYPES_CACHE[root_str] = (now, set(root_detected))
            detected |= root_detected
        self._workspace_file_types = detected

    def _scan_workspace_for_file_types(self, folder: Path, depth: int, detected: set) -> None:
        """Recursive helper for `_refresh_workspace_file_types`. Never raises.

        Stops early once every gate-relevant extension has been found (the scan
        only feeds the office/document extension-presence gates)."""
        if depth > _WORKSPACE_SCAN_MAX_DEPTH:
            return
        if _SCAN_INTERESTING_EXTS.issubset(detected):
            return
        try:
            for entry in folder.iterdir():
                if _SCAN_INTERESTING_EXTS.issubset(detected):
                    return
                try:
                    if entry.is_dir():
                        if entry.name in _SKIP_SCAN_DIRS or entry.name.startswith("."):
                            continue
                        self._scan_workspace_for_file_types(entry, depth + 1, detected)
                    elif entry.is_file() and entry.suffix:
                        detected.add(entry.suffix.lower())
                except OSError:
                    continue
        except OSError:
            return

    def _is_library_admitted(self, py_file: Path) -> bool:
        """Combines office- and document-family admission for a single library
        file. Returns True when the library may be loaded/mounted.

        The stem used for gate resolution is the LIBRARY identity (folder name
        for the canonical ``TOOLS.py`` layout, file stem otherwise) — NOT
        ``py_file.stem`` which would always be ``"TOOLS"`` for that layout.
        """
        stem = self._library_identity(py_file)

        if not _office_library_admitted(
            stem, self.session_flags, self._workspace_file_types
        ):
            if stem in _OFFICE_LIBRARY_STEMS:
                ASCIIColors.debug(
                    f"[LCP] Library '{stem}' skipped: office session flag not "
                    f"enabled and no matching workspace file "
                    f"(detected={sorted(self._workspace_file_types)})."
                )
            return False

        if stem in _DOCUMENT_LIBRARY_STEMS:
            declared = self._read_library_file_types(py_file)
            if not _document_library_admitted(
                stem, self.session_flags, self._workspace_file_types, declared
            ):
                ASCIIColors.debug(
                    f"[LCP] Library '{stem}' skipped: no matching workspace "
                    f"file type (declared={declared}, "
                    f"detected={sorted(self._workspace_file_types)})."
                )
                return False
        return True

    @staticmethod
    def _library_identity(py_file: Path) -> str:
        """Return the LIBRARY name for a Python entry file.

        For the canonical ``TOOLS.py`` layout, the library name is the PARENT
        FOLDER (e.g. ``tools/websearch/TOOLS.py`` -> ``websearch``), because
        gate constants (``TOOL_LIBRARY_LOAD_FLAG``, ``_OFFICE_LIBRARY_STEMS``,
        ``_DOCUMENT_LIBRARY_STEMS``) are keyed by toolset folder name, not by
        the file basename. Using ``py_file.stem`` here would return ``"TOOLS"``
        and silently bypass every per-toolset gate — the exact bug class that
        causes handbag toolsets to disappear (or leak) from the LLM's tool
        registry.

        For legacy layouts (``websearch/websearch.py``) the stem is already the
        library name, so identity == stem.
        """
        name = py_file.name
        if name == TOOLS_ENTRYPOINT:
            return py_file.parent.name
        return py_file.stem

    @staticmethod
    def _normalize_name(raw: str) -> str:
        normalized = re.sub(r"[\s\-]+", "_", (raw or "").strip().lower())
        if normalized.startswith("tool_"):
            normalized = normalized[5:]
        return normalized

    def _library_aliases(self, py_file: Path) -> List[str]:
        try:
            code_text = py_file.read_text(encoding="utf-8")
        except Exception:
            return []
        match = re.search(
            r'^TOOL_LIBRARY_ALIASES\s*=\s*[\[(](.*?)[\])]',
            code_text,
            re.MULTILINE | re.DOTALL,
        )
        if not match:
            return []
        return [
            self._normalize_name(alias)
            for alias in re.findall(r'["\']([^"\']+)["\']', match.group(1))
        ]

    def _library_display_name(self, py_file: Path) -> str:
        try:
            code_text = py_file.read_text(encoding="utf-8")
        except Exception:
            return ""
        match = re.search(
            r'^TOOL_LIBRARY_NAME\s*=\s*["\']([^"\']+)["\']',
            code_text,
            re.MULTILINE,
        )
        return match.group(1) if match else ""

    def _iter_library_files(self):
        search_dirs = list(self.tools_folders)
        default_dir = Path(__file__).parent / "default_tools"
        if default_dir not in search_dirs:
            search_dirs.append(default_dir)
        for folder in search_dirs:
            if not folder.exists() or not folder.is_dir():
                continue
            # The canonical resolver applies TOOLS.py > <folder>.py > first .py
            # and yields both folder libraries and flat .py libraries uniformly.
            for name, _lib_dir, entry in iter_library_candidates(folder):
                yield name, entry

    def _resolve_library_name(self, raw: str) -> Optional[str]:
        """Resolves a user/LLM-provided toolkit name to a library stem,
        tolerating casing, separators, display names, declared aliases,
        and close misspellings."""
        clean = (raw or "").strip()
        if not clean:
            return None

        direct_dir = self._find_library_dir(clean)
        if direct_dir:
            return direct_dir.name

        normalized = self._normalize_name(clean)
        candidates: Dict[str, List[str]] = {}
        for stem, py_file in self._iter_library_files():
            variants = [self._normalize_name(stem)]
            variants.append(self._normalize_name(self._library_display_name(py_file)))
            variants.extend(self._library_aliases(py_file))
            candidates[stem] = [v for v in variants if v]
            if normalized in candidates[stem]:
                return stem

        all_variants = {v for variants in candidates.values() for v in variants}
        close = difflib.get_close_matches(normalized, all_variants, n=1, cutoff=0.75)
        if close:
            for stem, variants in candidates.items():
                if close[0] in variants:
                    return stem
        return None

    def _is_library_permitted(self, py_file: Path) -> bool:
        """
        Resolves a library's TOOL_LIBRARY_LOAD_FLAG declaration against host
        configuration. Returns True when the library has no gating flag or the
        flag is explicitly enabled, False when the flag exists and is disabled.

        The config lookup uses the LIBRARY identity (folder name for the
        canonical ``TOOLS.py`` layout) so that ``host_tool_configs["websearch"]``
        is honoured even when the entry file is ``TOOLS.py``. Using
        ``py_file.stem`` (== ``"TOOLS"``) here would silently drop gated
        handbag toolsets from the LLM's tool registry.
        """
        flag_name = self._library_load_flag(py_file)
        if not flag_name:
            return True
        library_key = self._library_identity(py_file)
        host_cfg = self.host_tool_configs.get(library_key, {})
        raw_value = host_cfg.get(flag_name, self._load_flag_kwargs.get(flag_name, False))

        if isinstance(raw_value, str):
            return raw_value.strip().lower() in ("true", "1", "yes", "on")
        return bool(raw_value)

    def _load_tool_file(self, py_file: Path) -> int:
        # The LIBRARY identity is the folder name for the canonical ``TOOLS.py``
        # layout (and the file stem for legacy layouts). All gate lookups MUST
        # use this identity — using ``py_file.stem`` would collapse to ``"TOOLS"``
        # and silently bypass every per-toolset gate/permission check.
        file_stem = self._library_identity(py_file)

        # ── OFFICE + DOCUMENT SESSION GATE (fail-closed) ──
        # Office per-software toolsets require their own flag. Document-family
        # toolsets are admitted when their declared file types are present in
        # the workspace (see _document_library_admitted).
        if not self._is_library_admitted(py_file):
            ASCIIColors.debug(
                f"[LCP] Library '{file_stem}' ({py_file.name}) skipped: "
                f"session gate not satisfied."
            )
            return 0

        if not self._is_library_permitted(py_file):
            ASCIIColors.debug(
                f"[LCP] Library '{file_stem}' ({py_file.name}) skipped: "
                "TOOL_LIBRARY_LOAD_FLAG not enabled in host configuration."
            )
            return 0

        tool_defs = self._parse_tool_via_ast(py_file)
        if not tool_defs:
            return 0

        # Reuse the cached function-name index instead of re-reading + re-parsing
        # the file a second time just to detect <tool>_prompt hooks.
        file_func_names = self._cached_function_names(py_file)

        count = 0
        for tool_def in tool_defs:
            tool_name = tool_def.get("name")
            tool_def['_python_file_path'] = str(py_file.resolve())

            if any(t.get("name") == tool_name for t in self.discovered_tools):
                continue

            base_tool_name = tool_name[5:] if tool_name.startswith("tool_") else tool_name
            dynamic_prompt_fn_name = f"tool_{base_tool_name}_prompt"
            has_dynamic_prompt = dynamic_prompt_fn_name in file_func_names

            if has_dynamic_prompt:
                tool_def["_has_dynamic_prompt"] = True
                tool_def["_dynamic_prompt_fn_name"] = dynamic_prompt_fn_name
                tool_def["_python_file_path"] = str(py_file.resolve())

            self.discovered_tools.append(tool_def)
            count += 1

        return count

    def _find_library_dir(self, library_name: str) -> Optional[Path]:
        """Resolves the directory path for a library across all configured tool folders."""
        clean_name = library_name.strip()
        search_dirs = list(self.tools_folders)
        default_dir = Path(__file__).parent / "default_tools"
        if default_dir not in search_dirs:
            search_dirs.append(default_dir)

        for folder in search_dirs:
            if not folder.exists() or not folder.is_dir():
                continue
            candidate = folder / clean_name
            if candidate.exists() and candidate.is_dir():
                return candidate
            if clean_name.startswith("tool_"):
                candidate_alt = folder / clean_name[5:]
                if candidate_alt.exists() and candidate_alt.is_dir():
                    return candidate_alt
        return None

    def iter_library_slugs(self) -> List[str]:
        """Returns sorted library folder names under ``tools_folder_path``.

        Read-only: no filesystem mutation, no mounting, no state change on
        ``self``. Each returned string is a "library slug" — the exact value
        accepted by :meth:`mount_tool_library` and by the persona-level
        ``builtin_tools_allowlist``.

        Both the configured ``tools_folder_path`` and the packaged
        ``default_tools`` folder are scanned so the caller sees the true
        catalogue (config folders first, sorted, deduplicated).
        """
        slugs: set = set()
        search_dirs: List[Path] = []
        primary = self.tools_folder_path
        if primary is not None and primary.is_dir():
            search_dirs.append(primary)
        default_dir = Path(__file__).parent / "default_tools"
        if default_dir not in search_dirs and default_dir.is_dir():
            search_dirs.append(default_dir)

        for folder in search_dirs:
            try:
                for entry in folder.iterdir():
                    try:
                        if entry.is_dir() and not entry.name.startswith("."):
                            slugs.add(entry.name)
                    except OSError:
                        continue
            except OSError:
                continue
        return sorted(slugs)

    def enumerate_tool_inventory(self, enable_office_flags: bool = True) -> List[Dict[str, Any]]:
        """Returns a read-only catalogue of every tool discoverable from disk.

        Each entry: ``{"name", "description", "library", "parameters"}`` where
        ``library`` is the immediate parent-folder slug (``"TOOLS.py"``-style
        layout) or the file stem (legacy flat layout). ``parameters`` is the
        ``input_schema.properties`` mapping (empty dict when absent).

        No mounting and no persistent mutation of ``self``: a temporary flag
        map is injected only when ``enable_office_flags`` is True so office
        toolsets appear in the inventory even before their gate is opened.
        Both ``session_flags`` AND ``discovered_tools`` are restored in the
        ``finally`` block so a mid-chat call cannot pollute the live persona
        tool set with the office-flag-injected snapshot.
        """
        prev_flags = self.session_flags
        prev_tools = self.discovered_tools
        try:
            if enable_office_flags:
                merged = dict(prev_flags or {})
                for gates in _PER_SOFTWARE_GATES.values():
                    for gate in gates:
                        merged.setdefault(gate, True)
                merged.setdefault("enable_office_files", True)
                self.session_flags = merged
            self._discover_local_tools()
            snapshot = list(self.discovered_tools)
        finally:
            self.session_flags = prev_flags
            self.discovered_tools = prev_tools

        inventory: List[Dict[str, Any]] = []
        for tool in snapshot:
            src = tool.get("_python_file_path")
            library = tool.get("_library_name")
            if not library and src:
                p = Path(src)
                library = p.parent.name if p.name == TOOLS_ENTRYPOINT else p.stem
            inventory.append({
                "name": tool.get("name"),
                "description": tool.get("description") or "",
                "library": library or "",
                "parameters": (tool.get("input_schema") or {}).get("properties", {}),
            })
        inventory.sort(key=lambda d: (d["library"], d["name"] or ""))
        return inventory

    def resolve_tool_to_library(self, tool_name: str) -> Optional[str]:
        """Returns the library slug for a single tool, or None when unknown.

        Read-only: tries the existing ``find_library_for_tool`` fast path, then
        falls back to a full :meth:`enumerate_tool_inventory` scan. Never
        mounts, never mutates ``self``.
        """
        clean = (tool_name or "").strip()
        if not clean:
            return None
        try:
            direct = self.find_library_for_tool(clean)
            if direct:
                return direct
        except Exception:
            pass
        for entry in self.enumerate_tool_inventory():
            if entry.get("name") == clean and entry.get("library"):
                return entry["library"]
        return None

    def find_library_for_tool(self, tool_name: str) -> Optional[str]:
        """Finds which library directory or file provides the specified tool or library name."""
        clean_name = tool_name.strip()

        # 1. Check if clean_name is directly an available library folder name
        direct_dir = self._find_library_dir(clean_name)
        if direct_dir:
            return direct_dir.name

        # 2. Check already discovered tools
        for t in self.discovered_tools:
            if t.get("name") == clean_name and t.get("_python_file_path"):
                p = Path(t["_python_file_path"])
                library_name = t.get("_library_name")
                if library_name:
                    return library_name
                return p.parent.name if p.parent.name not in ("default_tools", "tools") else p.stem

        # 3. Check AST function names inside all library files across all tools folders
        search_dirs = list(self.tools_folders)
        default_dir = Path(__file__).parent / "default_tools"
        if default_dir not in search_dirs:
            search_dirs.append(default_dir)

        for folder in search_dirs:
            if not folder.exists() or not folder.is_dir():
                continue
            for lib_name, lib_dir, entry in iter_library_candidates(folder):
                candidates_to_scan = [entry] + list(iter_sibling_modules(lib_dir, entry))
                for py_f in candidates_to_scan:
                    try:
                        extracted = self._extract_tool_names_from_file(py_f)
                        if clean_name in extracted and self._is_library_permitted(py_f):
                            return lib_name
                    except Exception:
                        pass
        return None

    def is_tool_available(self, tool_name: str) -> bool:
        """Checks if a tool is either already discovered or can be dynamically mounted."""
        clean_name = tool_name.strip()
        if any(t.get("name") == clean_name for t in self.discovered_tools):
            return True
        return self.find_library_for_tool(clean_name) is not None

    def load_tool_by_name(self, tool_name: str) -> Optional[Dict[str, Any]]:
        """Mounts the library containing tool_name if needed and returns its specification."""
        clean_name = tool_name.strip()
        match = next((t for t in self.discovered_tools if t.get("name") == clean_name), None)
        if match:
            return match

        lib_name = self.find_library_for_tool(clean_name) or self._resolve_library_name(clean_name)
        if lib_name:
            self.mount_tool_library(lib_name)
            tool_match = next((t for t in self.discovered_tools if t.get("name") == clean_name), None)
            if tool_match:
                return tool_match
            for t in self.discovered_tools:
                py_p = t.get("_python_file_path", "")
                if lib_name in py_p:
                    return t

        return None

    def is_library_mounted(self, library_name: str) -> bool:
        """Checks if a tool library is already fully mounted by verifying that
        all expected tool names from the library are present in discovered_tools."""
        lib_path = self._find_library_dir(library_name)
        if not lib_path or not lib_path.exists() or not lib_path.is_dir():
            return False

        entry = resolve_library_entry(lib_path)
        if entry is None:
            return False

        expected_tool_names: set = set()
        expected_tool_names.update(self._extract_tool_names_from_file(entry))
        for sibling in iter_sibling_modules(lib_path, entry):
            expected_tool_names.update(self._extract_tool_names_from_file(sibling))

        if not expected_tool_names:
            return False

        registered_names = {t.get("name") for t in self.discovered_tools}
        return expected_tool_names.issubset(registered_names)

    def mount_tool_library_if_absent(self, library_name: str) -> bool:
        """Mounts a tool library only if it is not already fully mounted.
        Prevents idempotent mount warnings on repeated calls."""
        if self.is_library_mounted(library_name):
            return True
        return self.mount_tool_library(library_name)

    def mount_tool_library(self, library_name: str) -> bool:
        # NOTE: ``tool_maker`` is intentionally NOT refused here. The basic
        # tools-manipulation surface (read / write / test / revert / discard /
        # list_versions) must always be mountable; only the heavy RSI tools
        # (run_test_agent / commit_toolset) are hidden when enable_toolsmith
        # is falsy. The hide/allow decision happens inside ``discover_tools``.
        resolved_name = self._resolve_library_name(library_name)
        _gate_dir = self._find_library_dir(resolved_name or library_name)
        _gate_entry = resolve_library_entry(_gate_dir) if _gate_dir and _gate_dir.is_dir() else None
        if _gate_entry and not self._is_library_admitted(_gate_entry):
            ASCIIColors.warning(
                f"[LCP Mount] Library '{library_name}' is gated and its "
                "session flag/file-type trigger is not satisfied. "
                "Mount refused (fail-closed)."
            )
            return False
        if resolved_name and resolved_name != library_name.strip():
            ASCIIColors.info(f"[LCP Mount] Resolving toolkit '{library_name}' -> '{resolved_name}'.")
        lib_path = self._find_library_dir(resolved_name or library_name)
        if not lib_path or not lib_path.exists() or not lib_path.is_dir():
            ASCIIColors.warning(f"[LCP Mount] Library '{library_name}' not found in search paths.")
            return False

        primary_py = resolve_library_entry(lib_path)
        if primary_py and not self._is_library_permitted(primary_py):
            flag_name = self._library_load_flag(primary_py)
            ASCIIColors.warning(
                f"[LCP Mount] Library '{library_name}' is gated by "
                f"TOOL_LIBRARY_LOAD_FLAG '{flag_name}' which is not enabled. "
                f"Enable it with tools_binding_config['{flag_name}']=True or "
                f"host_tool_configs['{primary_py.stem}']['{flag_name}']=True."
            )
            return False

        if self.is_library_mounted(library_name):
            return True

        expected_tool_names: set = set()
        if primary_py:
            expected_tool_names.update(self._extract_tool_names_from_file(primary_py))
        for sibling in iter_sibling_modules(lib_path, primary_py):
            expected_tool_names.update(self._extract_tool_names_from_file(sibling))

        if not expected_tool_names:
            ASCIIColors.warning(f"[LCP Mount] ⚠️ Library '{library_name}' contains no tool definitions.")
            return False

        already_registered = {
            t.get("name") for t in self.discovered_tools
            if t.get("name") in expected_tool_names
        }

        if lib_path not in self.tools_folders:
            self.tools_folders.append(lib_path)

        if len(already_registered) == len(expected_tool_names):
            ASCIIColors.info(f"[LCP Mount] ✅ Library '{library_name}' already registered ({len(already_registered)} tools). Idempotent mount.")
            return True

        initial_tool_count = len(self.discovered_tools)

        if primary_py:
            self._load_tool_file(primary_py)
        for sibling in iter_sibling_modules(lib_path, primary_py):
            self._load_tool_file(sibling)

        new_tool_count = len(self.discovered_tools) - initial_tool_count

        if new_tool_count > 0:
            ASCIIColors.success(f"[LCP Mount] ✅ Successfully mounted '{library_name}': {new_tool_count} tools registered (lazy init).")
            return True
        elif len(already_registered) > 0:
            ASCIIColors.info(f"[LCP Mount] ✅ Library '{library_name}' already registered ({len(already_registered)} tools). Idempotent mount.")
            return True
        else:
            ASCIIColors.warning(f"[LCP Mount] ⚠️ Library '{library_name}' mounted but no tools discovered.")
            return False

    def _remount_toolset_after_change(self, library_name: str) -> bool:
        """Hot-remounts a toolset after its on-disk source was mutated.

        Called by the RSI toolsmith (``tool_commit_toolset`` and any other
        caller) after:
          * Writing a new version of a toolset file.
          * Committing the change to git.

        Steps:
          1. Drop every currently-registered tool for that toolset from
             ``discovered_tools`` (so we don't accumulate stale names).
          2. Purge the toolset's module from ``sys.modules`` so Python
             re-imports the fresh source.
          3. Re-run discovery scoped to the toolset folder.
          4. Invalidate the chat-specs memo so the next prompt sees the
             updated set.

        Returns True when at least one tool was discovered after the reload.
        """
        clean = (library_name or "").strip()
        if not clean:
            return False

        # Resolve the toolset directory (must exist on disk).
        lib_dir = self._find_library_dir(clean)
        if lib_dir is None or not lib_dir.is_dir():
            ASCIIColors.warning(
                f"[LCP Remount] Toolset directory '{clean}' not found — remount aborted."
            )
            return False

        # 1. Drop stale tool entries for this toolset only.
        self.discovered_tools = [
            t for t in self.discovered_tools
            if not (
                t.get("_library_name") == clean
                or Path(t.get("_python_file_path") or "").parent.name == clean
            )
        ]

        # 2. Purge the cached toolset module(s). The module key is derived from
        #    the library identity (see _get_or_load_tool_module), NOT from the
        #    file stem — otherwise every ``TOOLS.py`` toolset collides on
        #    ``persistent_TOOLS`` and a hot-edit evicts the wrong module.
        entry = resolve_library_entry(lib_dir)
        module_key = f"lollms_client.tools_bindings.lcp.persistent_{clean}"
        stale_module_names = [
            m_name for m_name in list(sys.modules.keys())
            if m_name == module_key
        ]
        for mod_name in stale_module_names:
            try:
                del sys.modules[mod_name]
            except Exception:
                pass

        # 3. Re-run discovery for the reloaded toolset only.
        before = len(self.discovered_tools)
        if entry:
            self._load_tool_file(entry)
        for sibling in iter_sibling_modules(lib_dir, entry):
            self._load_tool_file(sibling)
        after = len(self.discovered_tools)

        # 4. Invalidate the spec cache.
        try:
            self.invalidate_chat_specs_cache()
        except Exception:
            pass

        reloaded = after > before
        if reloaded:
            ASCIIColors.success(
                f"[LCP Remount] ✅ Toolset '{clean}' remounted: "
                f"{after - before} tool(s) registered."
            )
        else:
            ASCIIColors.warning(
                f"[LCP Remount] Toolset '{clean}' reloaded but no tools found."
            )
        return reloaded

    def _extract_tool_names_from_file(self, py_file: Path) -> set:
        names: set = set()
        try:
            code_text = py_file.read_text(encoding="utf-8")
            tree = ast.parse(code_text)
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and node.name.startswith("tool_"):
                    names.add(node.name)
        except Exception:
            pass
        return names

    def _discover_local_tools(self):
        self.discovered_tools = []

        for folder in self.tools_folders:
            if not folder or not folder.is_dir():
                continue
            for _name, lib_dir, entry in iter_library_candidates(folder):
                self._load_tool_file(entry)
                for sibling in iter_sibling_modules(lib_dir, entry):
                    self._load_tool_file(sibling)

        # ``tool_files`` may contain FILES (flat single-file libs) or FOLDERS
        # (library directories). The resolver normalises both shapes, so
        # callers may safely pass the toolset FOLDER and let the loader find
        # ``TOOLS.py`` inside it.
        for candidate in self.tool_files:
            if not candidate or not candidate.exists():
                ASCIIColors.warning(
                    f"[LCP] Tool candidate does not exist and will be skipped: {candidate}"
                )
                continue
            resolved = resolve_library(candidate)
            if resolved is None:
                ASCIIColors.warning(
                    f"[LCP] Tool candidate '{candidate}' could not be resolved to a "
                    f"library entry (expected TOOLS.py, <folder>.py, or a *.py file "
                    f"inside it). This toolset will NOT be discovered. "
                    f"Fix the toolset folder layout or provide a valid entry file."
                )
                continue
            lib_dir, entry = resolved
            self._load_tool_file(entry)
            for sibling in iter_sibling_modules(lib_dir, entry):
                self._load_tool_file(sibling)

    # ── Sandbox gating helpers (per category, per discussion) ──

    def _discussion_scope(self, env: Any = None, discussion_instance: Any = None) -> Any:
        """Returns the current discussion's gate-scope key.

        Resolution order:
            1. `env.discussion` (unified Env passed by the dispatch seam).
            2. Explicit `discussion_instance` argument.
            3. Fallback to the host-wide scope (never crosses into a durable
               per-discussion store).
        """
        candidate = None
        if env is not None:
            candidate = getattr(env, "discussion", None)
        if candidate is None:
            candidate = discussion_instance
        if candidate is None:
            return self._no_discussion_scope
        # Prefer stable ids over object identity (discussion may be reloaded).
        for attr in ("id", "discussion_id", "uid"):
            val = getattr(candidate, attr, None)
            if val is not None:
                return f"discussion:{val}"
        return f"discussion_obj:{id(candidate)}"

    def _is_gate_open(self, scope: Any, category: Optional[str]) -> bool:
        """True when `category` is already allow-listed for `scope`."""
        if not category:
            return False
        return category in self._discussion_gates.get(scope, set())

    def _open_gate(self, scope: Any, category: Optional[str]) -> None:
        """Mark `category` as "always allowed" for `scope` only."""
        if not category:
            return
        self._discussion_gates.setdefault(scope, set()).add(category)

    def revoke_gate(self, discussion_id: Any, category: str) -> bool:
        """Clears one category for one discussion. Returns True if revoked."""
        scope = f"discussion:{discussion_id}"
        cats = self._discussion_gates.get(scope)
        if not cats or category not in cats:
            return False
        cats.discard(category)
        if not cats:
            self._discussion_gates.pop(scope, None)
        return True

    def reset_discussion_gates(self, discussion_id: Any) -> None:
        """Drops the entire gate set for a discussion (call on discussion end)."""
        self._discussion_gates.pop(f"discussion:{discussion_id}", None)

    def list_open_gates(self, discussion_id: Any) -> List[str]:
        """Read-only snapshot of the currently open gates for a discussion."""
        return sorted(self._discussion_gates.get(f"discussion:{discussion_id}", set()))

    @staticmethod
    def _confirm_answer_is_approval(answer: Any) -> bool:
        """Single source of truth for interpreting a host confirm-handler answer.

        Contract (permissive on shape, strict on meaning):
          - True                                → APPROVE (once)
          - False / None                        → DENY
          - str:  "allow" | "yes" | "approve" | "always" | "all" | "permanent"
                                                  → APPROVE (persistent if always/all/permanent)
          - tuple/list: head ∈ {allow, always, allow_always, yes, true} with
                        tail not explicitly False → APPROVE
          - dict: {"approved": True} | {"allow": True} | {"always": True}
                                                  → APPROVE (persistent if always)
        Anything else → DENY. Never "silently approves" on ambiguous input.
        """
        if answer is True:
            return True
        if answer is None or answer is False:
            return False

        if isinstance(answer, str):
            token = answer.strip().lower()
            return token in (
                "allow", "yes", "y", "approve", "approved",
                "always", "all", "permanent", "forever", "allow_always",
            )

        if isinstance(answer, (tuple, list)) and answer:
            head = str(answer[0]).strip().lower()
            tail = answer[1] if len(answer) > 1 else None
            if head in ("allow", "always", "allow_always", "yes", "true"):
                return tail is not False
            return False

        if isinstance(answer, dict):
            if answer.get("always") is True or answer.get("permanent") is True:
                return True
            if answer.get("approved") is True or answer.get("allow") is True:
                return True
            return False

        return False

    @classmethod
    def _confirm_answer_is_always(cls, answer: Any) -> bool:
        """Detects a *persistent* approval signal (subset of approvals)."""
        if answer is True:
            return False  # plain True is once-only
        if isinstance(answer, str):
            return answer.strip().lower() in ("always", "all", "permanent", "forever", "allow_always")
        if isinstance(answer, (tuple, list)) and answer:
            head = str(answer[0]).strip().lower()
            tail = answer[1] if len(answer) > 1 else None
            return head in ("always", "allow_always") and tail is not False
        if isinstance(answer, dict):
            return bool(answer.get("always") is True or answer.get("permanent") is True)
        return False

    def _gated_confirm(
        self,
        message: str,
        task_category: Optional[str] = None,
        env: Any = None,
        discussion_instance: Any = None,
        **extra: Any,
    ) -> bool:
        """Sandbox-aware confirmation entry point.

        Order of operations:
        1. If the category is already open for the current discussion,
           short-circuit to True WITHOUT calling the host UI.
        2. Otherwise delegate to the host `confirm_handler`.
        3. If the host answered "always", persist the category in the
           per-discussion gate set ONLY (never globally).
        """
        if task_category and task_category not in self.GATED_TASK_CATEGORIES:
            # Unknown categories are still routed through the host UI but
            # never permanently persisted — prevents typo-driven leaks.
            task_category = None

        scope = self._discussion_scope(env=env, discussion_instance=discussion_instance)

        if task_category and self._is_gate_open(scope, task_category):
            ASCIIColors.debug(
                f"[LCP Gate] Auto-approved '{task_category}' for '{scope}' "
                "(gate open for this discussion)."
            )
            return True

        if self.confirm_handler is None:
            # Fail-closed: without a host handler, only pre-approved gates pass.
            return False

        try:
            answer = self.confirm_handler(message, **extra)
        except TypeError:
            # Some host handlers accept only the message positional arg.
            try:
                answer = self.confirm_handler(message)
            except Exception as exc:
                ASCIIColors.error(f"[LCP Gate] Confirm handler failed: {exc}")
                return False
        except Exception as exc:
            ASCIIColors.error(f"[LCP Gate] Confirm handler failed: {exc}")
            return False

        # HOST-CONTRACT NORMALIZATION
        # The confirm_handler return shape is permissive: bool | str | tuple | dict.
        # Only these exact shapes mean APPROVE:
        #   - True                          → this-time-only yes
        #   - "allow" / "yes" / "approve"   → this-time-only yes
        #   - "always" / tuple[0]=="always" → persistent yes (records the gate)
        #   - {"approved": True, ...}       → explicit dict YES
        # Everything else (None, False, "reject", ("reject", "..."), ("cancel", ...),
        # malformed payloads) means DENY.
        approved = self._confirm_answer_is_approval(answer)
        if not approved:
            # ── HARD-HALT PROPAGATION ──
            # Any "reject" answer must irrevocably set a per-invocation halt
            # flag on the current tool module so downstream dispatch layers can
            # short-circuit the whole agentic turn — not just the one tool.
            # The GUI handler additionally embeds "[HALT]" in the reason string;
            # we honour BOTH signals so no handler implementation can bypass.
            reason_text = ""
            if isinstance(answer, (tuple, list)) and len(answer) > 1:
                reason_text = str(answer[1] or "")
            elif isinstance(answer, str):
                reason_text = answer
            self._raise_per_invocation_halt(reason_text)
            return False

        if task_category and self._confirm_answer_is_always(answer):
            self._open_gate(scope, task_category)
            ASCIIColors.info(
                f"[LCP Gate] User accepted '{task_category}' ALWAYS for '{scope}' "
                "(discussion-scoped)."
            )

        return True

    def _raise_per_invocation_halt(self, reason_text: str) -> None:
        """Best-effort propagation of a HALT signal to every already-loaded tool module.

        Toolsets that opt-in by reading ``_HALT_REQUESTED`` (execute_python,
        system_shell, workspace_tools, ...) will immediately short-circuit.
        Toolsets that don't read it are unaffected — nothing worse happens
        than the normal "tool returned an error" flow. The point is to give
        the agentic dispatcher, the toolset, and the operator a shared
        invariant: after a rejected confirmation, the turn must NOT continue
        as if nothing happened.
        """
        try:
            should_halt = "[HALT]" in (reason_text or "")
        except Exception:
            should_halt = True  # defensive: any reject is a halt
        if not should_halt:
            # Even without the explicit sentinel, a reject means the specific
            # tool call must not proceed. Record it so tools that check the
            # flag after `confirm(...)` returns False see it too.
            should_halt = True
        for mod_name, mod in list(sys.modules.items()):
            if mod is None:
                continue
            if not (
                "execute_python" in mod_name
                or "system_shell" in mod_name
                or "workspace_tools" in mod_name
                or "document_editor" in mod_name
                or "git_manager" in mod_name
                or "file_organizer" in mod_name
            ):
                continue
            try:
                setattr(mod, "_HALT_REQUESTED", True)
            except Exception:
                pass

    def set_confirm_handler(self, handler: Optional[Callable]) -> None:
        """Registers a confirmation callback on LCPBinding and propagates it to all loaded tool modules."""
        self.confirm_handler = handler
        for lib_cfg in self.host_tool_configs.values():
            if isinstance(lib_cfg, dict):
                lib_cfg["confirm_handler"] = handler
        for mod_name, mod in list(sys.modules.items()):
            if "execute_python" in mod_name or "system_shell" in mod_name:
                if hasattr(mod, "set_confirm_handler") and callable(mod.set_confirm_handler):
                    try:
                        mod.set_confirm_handler(handler)
                    except Exception:
                        pass
                if hasattr(mod, "_CONFIRM_HANDLER"):
                    try:
                        mod._CONFIRM_HANDLER = handler
                    except Exception:
                        pass

    def set_user_interaction_handler(self, handler: Optional[Callable]) -> None:
        """Registers a user-interaction callback and propagates it to all loaded tool modules."""
        self.user_interaction_handler = handler
        for lib_cfg in self.host_tool_configs.values():
            if isinstance(lib_cfg, dict):
                lib_cfg["user_interaction_handler"] = handler
        for mod_name, mod in list(sys.modules.items()):
            if mod_name.startswith("lollms_client.tools_bindings.lcp.persistent_"):
                if hasattr(mod, "set_user_interaction_handler") and callable(mod.set_user_interaction_handler):
                    try:
                        mod.set_user_interaction_handler(handler)
                    except Exception:
                        pass

    def _get_or_load_tool_module(self, python_file_path: Path) -> Optional[types.ModuleType]:
        # Module identity MUST be collision-proof. The canonical layout puts
        # every toolset entry point at ``<toolset>/TOOLS.py``, so ``.stem`` is
        # ``"TOOLS"`` for ALL of them. Keying ``sys.modules`` on the stem alone
        # makes two mounted toolsets (e.g. ``unit_converter`` and
        # ``toolset_editor``) collide on ``persistent_TOOLS``: the first loaded
        # wins, and every call into the second returns
        # "Function '<name>' not found in module." Derive the key from the
        # library identity (parent folder for TOOLS.py, stem otherwise) so each
        # toolset owns a distinct module object.
        module_name = f"lollms_client.tools_bindings.lcp.persistent_{self._library_identity(python_file_path)}"
        if module_name in sys.modules:
            tool_mod = sys.modules[module_name]
            # RE-APPLY host configuration on cache-hit. Without this, a
            # toolset that was first loaded under one autonomy level (e.g.
            # "safe") stays frozen at that level forever — even when the
            # operator later flips the runtime setting to "full_access" and
            # the loop re-populates ``host_tool_configs["execute_python"]``.
            # The result was the reported bug: full_access mode still
            # prompted for privileged-action authorization because the
            # already-imported module's ``AUTONOMY_LEVEL`` global was never
            # refreshed. Re-running ``init_tools_library(host_config)`` here
            # honours the current config (autonomy, pip policy, confirm
            # handler) exactly as the fresh-load path does.
            self._apply_host_config_to_module(tool_mod, python_file_path)
            self._last_tool_init_error.pop(module_name, None)
            return tool_mod

        try:
            spec = importlib.util.spec_from_file_location(module_name, str(python_file_path.resolve()))
            if not spec or not spec.loader:
                return None

            tool_module = importlib.util.module_from_spec(spec)
            sys.modules[module_name] = tool_module
            spec.loader.exec_module(tool_module)

            # ── 🔌 HOST CONFIGURATION & CONFIRMATION INJECTION ──
            self._apply_host_config_to_module(tool_module, python_file_path)
            self._last_tool_init_error.pop(module_name, None)
            return tool_module
        except Exception as init_ex:
            ASCIIColors.error(f"[LCP] ❌ Toolset '{self._library_identity(python_file_path)}' FAILED lazy init: {init_ex}")
            # Persist the REAL traceback so execute_tool can surface it to the
            # caller instead of a useless generic message. This is the single
            # most valuable diagnostic when a toolset's imports are broken
            # (e.g. missing optional dependency or Python-version mismatch).
            _tb = traceback.format_exc()
            if isinstance(init_ex, ModuleNotFoundError):
                _missing = getattr(init_ex, "name", None) or str(init_ex)
                _tb = (
                    f"Missing Python dependency detected: '{_missing}'.\n"
                    f"Install it into the SAME interpreter that runs lollms_client "
                    f"(e.g. `pip install {_missing}`) and retry.\n\n" + _tb
                )
            self._last_tool_init_error[module_name] = _tb
            if module_name in sys.modules:
                del sys.modules[module_name]
            return None

    def _validate_tool_config(
        self,
        library_name: str,
        tool_module: types.ModuleType,
        host_config: Dict[str, Any],
    ) -> Dict[str, Any]:
        """Validate *host_config* against the toolset's declared CONFIG schema.

        The schema is optional: a toolset that declares ``CONFIG_SCHEMA`` /
        ``CONFIG_MODEL`` / ``get_config_schema()`` gets its host config checked;
        one that declares nothing is returned unchanged (full backward compat).

        Host-injected handler keys (``confirm_handler`` /
        ``user_interaction_handler``) are stripped before validation so a schema
        never has to declare them. On a validation error we WARN and pass the
        original dict through — a config typo must never break discovery.

        Returns the (possibly default-populated / coerced) config dict.
        """
        try:
            from .tool_config import schema_from_module
            schema = schema_from_module(library_name, tool_module)
        except Exception:
            schema = None
        if schema is None:
            return host_config

        _handlers = ("confirm_handler", "user_interaction_handler")
        _candidate = {k: v for k, v in host_config.items() if k not in _handlers}
        try:
            validated = schema.validate(_candidate)
        except Exception as val_ex:
            ASCIIColors.warning(
                f"[LCP] Config for '{library_name}' failed schema validation: "
                f"{val_ex}. Passing the raw host config through unchanged."
            )
            return host_config
        # Re-attach handlers so init_tools_library still receives them.
        for _hk in _handlers:
            if _hk in host_config:
                validated[_hk] = host_config[_hk]
        return validated

    def _apply_host_config_to_module(self, tool_module: types.ModuleType, python_file_path: Path) -> None:
        """Injects the host's per-toolset configuration into a loaded tool module.

        Called both on FRESH load (right after ``exec_module``) and on CACHE-HIT
        (when the module already exists in ``sys.modules``). Re-running this on
        every hit is what makes runtime configuration changes — notably the
        autonomy level written to ``host_tool_configs["execute_python"]`` when
        the operator toggles Python/shell autonomy mid-session — actually reach
        an already-imported toolset. Without it, the module's ``AUTONOMY_LEVEL``
        global stayed frozen at whatever the FIRST ``init_tools_library()`` call
        set, so "full access" mode still prompted for privileged actions.

        The library identity (folder name for ``TOOLS.py`` layouts, not the file
        stem) is used as the config key so per-toolset settings never collapse
        onto the shared ``"TOOLS"`` key.

        This method MUST NOT raise — a broken toolset init cannot be allowed to
        crash the discovery/mount pipeline.
        """
        library_name = self._library_identity(python_file_path)
        host_config = self.host_tool_configs.get(library_name, {})
        # A host may hand us a `ToolConfigBuilder` (or any object exposing
        # `.build()`) instead of a plain dict — build it here so construction
        # via the builder is a first-class path.
        if not isinstance(host_config, dict):
            _build_fn = getattr(host_config, "build", None)
            if callable(_build_fn):
                try:
                    host_config = _build_fn()
                except Exception as _bc_ex:
                    ASCIIColors.warning(
                        f"[LCP] building ToolConfigBuilder for '{library_name}' "
                        f"failed: {_bc_ex}. Falling back to empty config."
                    )
                    host_config = {}
            if not isinstance(host_config, dict):
                host_config = {}

        # Decorative/pydantic config declared by the toolset: validate the raw
        # host config against it so misconfiguration surfaces as a clear warning
        # (soft — never blocks init). Toolset without a schema keeps behaving
        # exactly as before.
        host_config = self._validate_tool_config(library_name, tool_module, host_config)

        # Confirm / interaction handlers: auto-inject only when the host config
        # did not already supply an explicit one (explicit wins).
        if self.confirm_handler and "confirm_handler" not in host_config:
            host_config["confirm_handler"] = self.confirm_handler
        if self.user_interaction_handler and "user_interaction_handler" not in host_config:
            host_config["user_interaction_handler"] = self.user_interaction_handler

        if hasattr(tool_module, "set_confirm_handler") and callable(tool_module.set_confirm_handler):
            try:
                tool_module.set_confirm_handler(host_config.get("confirm_handler", self.confirm_handler))
            except Exception:
                pass

        if hasattr(tool_module, "set_user_interaction_handler") and callable(tool_module.set_user_interaction_handler):
            try:
                tool_module.set_user_interaction_handler(
                    host_config.get("user_interaction_handler", self.user_interaction_handler)
                )
            except Exception:
                pass

        if hasattr(tool_module, "init_tools_library") and callable(tool_module.init_tools_library):
            import inspect as _lcp_inspect
            try:
                _init_sig = _lcp_inspect.signature(tool_module.init_tools_library)
                _init_params = _init_sig.parameters
                _accepts_positional = any(
                    p.kind in (_lcp_inspect.Parameter.POSITIONAL_ONLY, _lcp_inspect.Parameter.POSITIONAL_OR_KEYWORD)
                    for p in _init_params.values()
                )
                _accepts_var_positional = any(
                    p.kind == _lcp_inspect.Parameter.VAR_POSITIONAL
                    for p in _init_params.values()
                )
                if _accepts_positional or _accepts_var_positional:
                    tool_module.init_tools_library(host_config)
                else:
                    tool_module.init_tools_library()
            except Exception as init_ex:
                ASCIIColors.warning(
                    f"[LCP] init_tools_library(host_config) failed for "
                    f"'{library_name}': {init_ex}. Module stays at its "
                    f"post-import defaults."
                )
            else:
                if getattr(ASCIIColors, '_force_debug', False):
                    ASCIIColors.success(f"[LCP Lazy Init] ✅ Initialized library for '{library_name}' with host configs.")
                else:
                    ASCIIColors.debug(f"[LCP Lazy Init] ✅ Initialized library for '{library_name}' with host configs.")

    def get_dynamic_tool_description(self, tool_def: Dict[str, Any]) -> Optional[str]:
        """
        Executes the dynamic prompt function if defined for this tool,
        returning the dynamic description string.
        """
        if not tool_def.get("_has_dynamic_prompt"):
            return None
        fn_name = tool_def.get("_dynamic_prompt_fn_name")
        if not fn_name:
            return None

        python_file_path = Path(tool_def["_python_file_path"]) if tool_def.get("_python_file_path") else None
        if python_file_path and python_file_path.exists():
            tool_module = self._get_or_load_tool_module(python_file_path)
        else:
            tool_module = tool_def.get("_dynamic_module")

        if tool_module and hasattr(tool_module, fn_name):
            try:
                fn = getattr(tool_module, fn_name)
                if callable(fn):
                    return str(fn())
            except Exception as e:
                ASCIIColors.warning(f"[LCP] Failed to execute dynamic prompt function '{fn_name}': {e}")
        return None

    def to_chat_tool_specs(self, **discover_kwargs) -> Dict[str, Dict[str, Any]]:
        specs = super().to_chat_tool_specs(**discover_kwargs)
        for tool_name, spec in specs.items():
            tool_def = next((t for t in self.discovered_tools if t.get("name") == tool_name), None)
            if tool_def and tool_def.get("_has_dynamic_prompt"):
                dynamic_desc = self.get_dynamic_tool_description(tool_def)
                if dynamic_desc:
                    spec["description"] = dynamic_desc
                    tool_def["description"] = dynamic_desc
        return specs

    # RSI act-phase tools hidden from auto-discovery when the respective flag is off.
    _TOOLSMITH_FLAG_GATED_TOOL_NAMES: frozenset = frozenset({
        "tool_run_test_agent",
        "tool_commit_toolset",
    })

    # Skill RSI act-phase tools (same split pattern, separate flag).
    _SKILLMAKER_FLAG_GATED_TOOL_NAMES: frozenset = frozenset({
        "tool_run_skill_test_agent",
        "tool_commit_skill",
    })

    def _is_toolsmith_flag_on(self) -> bool:
        try:
            return bool(self.session_flags.get("enable_toolsmith"))
        except Exception:
            return False

    def _is_skillmaker_flag_on(self) -> bool:
        try:
            return bool(self.session_flags.get("enable_skillmaker"))
        except Exception:
            return False

    def _filter_toolsmith_visibility(self, tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Drops RSI-gated tools from the auto-discovery list when the flag is off.

        Rationale: ``tool_maker`` is ALWAYS mounted so the basic manipulation
        surface (read/write/test/revert/discard/list_versions) stays available.
        The heavy act-phase tool (``tool_run_test_agent`` — child subprocess
        spawn with a model) and the promotion tool (``tool_commit_toolset``)
        are the parts that actually consume non-trivial operator resources and
        therefore justify the flag. They are still callable via ``execute_tool``
        directly (for tests, GUI paths), they just never appear in the LLM's
        tool-spec list without enable_toolsmith=True.

        Uses ``_python_file_path`` to detect tools that live inside the
        ``tool_maker`` folder — no hardcoded path matching, uses the
        discovered metadata the loader already records.
        """
        if self._is_toolsmith_flag_on():
            return tools
        filtered: List[Dict[str, Any]] = []
        for t in tools:
            name = t.get("name") or ""
            if name not in self._TOOLSMITH_FLAG_GATED_TOOL_NAMES:
                filtered.append(t)
                continue
            # Only filter RSI tools that actually live inside tool_maker — this
            # keeps any future toolset that legitimately reuses those names
            # (unlikely, but possible) mountable. The discovery loader already
            # records _library_name for TOOLS.py layouts.
            lib = t.get("_library_name") or ""
            if lib == "tool_maker":
                continue
            filtered.append(t)
        return filtered

    def _filter_skillmaker_visibility(self, tools: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Drops skill RSI act-phase tools from auto-discovery when the flag is off.

        ``skill_maker`` is ALWAYS mounted (basic read/write/test/list/revert/
        discard tier), so skills can be manipulated without any flag. The heavy
        child-agent test tool and the promotion tool require
        ``enable_skillmaker`` to be visible to the LLM.
        """
        if self._is_skillmaker_flag_on():
            return tools
        filtered: List[Dict[str, Any]] = []
        for t in tools:
            name = t.get("name") or ""
            if name not in self._SKILLMAKER_FLAG_GATED_TOOL_NAMES:
                filtered.append(t)
                continue
            lib = t.get("_library_name") or ""
            if lib == "skill_maker":
                continue
            filtered.append(t)
        return filtered

    def discover_tools(self, specific_tool_names: Optional[List[str]] = None, **kwargs) -> List[Dict[str, Any]]:
        if kwargs.get("force_refresh", False) or not self.discovered_tools:
             self._discover_local_tools()
        tools = self._filter_toolsmith_visibility(self.discovered_tools)
        tools = self._filter_skillmaker_visibility(tools)
        if specific_tool_names:
            tools = [t for t in tools if t.get("name") in specific_tool_names]
        for t in tools:
            if t.get("_has_dynamic_prompt"):
                dyn_desc = self.get_dynamic_tool_description(t)
                if dyn_desc:
                    t["description"] = dyn_desc
        return tools

    def list_tools(self, **kwargs) -> List[Dict[str, Any]]:
        return self.discover_tools(**kwargs)

    def register_tool_from_code(self, tool_name_prefix: str, code: str) -> bool:
        try:
            module_name = f"dynamic_tool_{tool_name_prefix}_{uuid.uuid4().hex[:8]}"
            module = types.ModuleType(module_name)
            exec(_native_compile(code, "<dynamic_tool>", "exec"), module.__dict__)
            tree = ast.parse(code)
            registered_count = 0
            
            for node in ast.walk(tree):
                if isinstance(node, ast.FunctionDef) and node.name.startswith("tool_"):
                    tool_name = node.name
                    self.discovered_tools = [t for t in self.discovered_tools if t.get("name") != tool_name]
                    tool_def = self._extract_single_tool_schema(node, tool_name_prefix)
                    if tool_def:
                        tool_def["_dynamic_module"] = module
                        tool_def["_python_file_path"] = None
                        self.discovered_tools.append(tool_def)
                        registered_count += 1
                        ASCIIColors.success(f"[LCP Dynamic] Registered tool '{tool_name}' from artefact '{tool_name_prefix}'")
            return registered_count > 0
        except Exception as e:
            ASCIIColors.error(f"[LCP Dynamic] Failed to register tool from code: {e}")
            trace_exception(e)
            return False

    def _resolve_context_files(self, context_files: Any) -> List[str]:
        """Coerces a tool's context_files payload into absolute, existing file paths."""
        if isinstance(context_files, (str, Path)):
            entries: List[Any] = [context_files]
        elif isinstance(context_files, (list, tuple)):
            entries = list(context_files)
        else:
            return []

        resolved: List[str] = []
        for entry in entries:
            try:
                entry_path = Path(str(entry))
                if not entry_path.is_absolute():
                    entry_path = Path.cwd() / entry_path
                entry_path = entry_path.resolve()
                if entry_path.is_file():
                    resolved.append(str(entry_path))
                else:
                    ASCIIColors.debug(f"[LCP execute_tool] Dropped missing context file: {entry}")
            except Exception:
                continue
        return resolved

    def unregister_tools_by_prefix(self, tool_name_prefix: str) -> int:
        initial_count = len(self.discovered_tools)
        self.discovered_tools = [
            t for t in self.discovered_tools 
            if not (t.get("name", "").startswith(f"tool_{tool_name_prefix}") or t.get("name", "") == tool_name_prefix)
        ]
        removed = initial_count - len(self.discovered_tools)
        if removed > 0:
            ASCIIColors.info(f"[LCP Dynamic] Unregistered {removed} tool(s) for prefix '{tool_name_prefix}'")
        return removed

    def execute_tool(self, tool_name: str, params: Dict[str, Any], discussion_instance=None, **kwargs) -> Dict[str, Any]:
        ASCIIColors.debug(f"[LCP execute_tool] Calling: '{tool_name}' with params: {params}")

        tool_def = next((t for t in self.discovered_tools if t.get("name") == tool_name), None)
        if not tool_def:
            return {"error": f"Tool '{tool_name}' not found.", "status_code": 404}

        python_file_path = Path(tool_def.get('_python_file_path')) if tool_def.get('_python_file_path') else None

        # Resolve the discussion scope once so the sandbox gate wrapper below
        # sees the exact same key the call-shortcut path will consult.
        _scope_env = kwargs.get("env")
        _discussion_scope_kw = discussion_instance
        if _scope_env is not None and getattr(_scope_env, "discussion", None) is not None:
            _discussion_scope_kw = getattr(_scope_env, "discussion")

        input_schema = tool_def.get("input_schema", {})
        for prop_name, prop_info in input_schema.get("properties", {}).items():
            if prop_name not in params and isinstance(prop_info, dict) and "default" in prop_info:
                params[prop_name] = prop_info["default"]

        try:
            if python_file_path:
                tool_module = self._get_or_load_tool_module(python_file_path)
                if not tool_module:
                    stem = python_file_path.stem
                    # The traceback is stashed under the module's canonical
                    # identity key (``<module_name>``), not the bare file stem.
                    # Resolve the same key, then fall back to a scan so a stale
                    # or differently-keyed entry can still be surfaced.
                    _init_errors = getattr(self, "_last_tool_init_error", {}) or {}
                    _init_key = f"lollms_client.tools_bindings.lcp.persistent_{self._library_identity(python_file_path)}"
                    init_tb = _init_errors.get(_init_key, "") or ""
                    if not init_tb:
                        for _k, _v in _init_errors.items():
                            if _k.endswith(f"_{self._library_identity(python_file_path)}") or _k == stem:
                                init_tb = _v or ""
                                break
                    hint = ""
                    if "ModuleNotFoundError" in init_tb or "No module named" in init_tb:
                        hint = (
                            " This looks like a missing dependency: install the reported "
                            "package into the interpreter running this toolset, then retry."
                        )
                    message = (
                        f"Tool initialization failed for '{stem}'."
                        + (f" Root cause:\n{init_tb}" if init_tb else
                           " No traceback was captured (the module import may have failed silently).")
                        + hint
                    )
                    return {"error": message, "status_code": 500, "traceback": init_tb}
                if self.confirm_handler and hasattr(tool_module, "set_confirm_handler") and callable(tool_module.set_confirm_handler):
                    try:
                        tool_module.set_confirm_handler(self.confirm_handler)
                    except Exception:
                        pass
                if self.user_interaction_handler and hasattr(tool_module, "set_user_interaction_handler") and callable(tool_module.set_user_interaction_handler):
                    try:
                        tool_module.set_user_interaction_handler(self.user_interaction_handler)
                    except Exception:
                        pass
            else:
                tool_module = tool_def.get("_dynamic_module")
                if not tool_module:
                    return {"error": f"Dynamic module missing for '{tool_name}'.", "status_code": 500}

            if not hasattr(tool_module, tool_name):
                return {"error": f"Function '{tool_name}' not found in module.", "status_code": 500}

            execute_function = getattr(tool_module, tool_name)

            import inspect
            sig = inspect.signature(execute_function)
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())

            # Alias normalization: models frequently emit a payload under a
            # near-miss key (e.g. "patch"/"edits"/"diff" instead of "patches",
            # or "cmd"/"shell_command"/"text" instead of "command"). The
            # signature-based filter below would silently DROP such a key,
            # leaving the declared parameter unsupplied and crashing with a
            # TypeError. Remap known aliases onto missing params BEFORE filtering.
            _COMMON_SCALAR_ALIASES = (
                "patch", "edits", "edit", "diff", "diffs", "blocks",
                "replacements", "changes", "content", "text", "code",
                "body", "patch_text", "patch_content", "search_replace",
                "cmd", "command_line", "command_text", "shell_command",
                "shell", "script", "input", "query", "value", "string",
            )
            _PARAM_ALIASES = {
                "patches": _COMMON_SCALAR_ALIASES,
                "command": ("cmd", "command_line", "command_text",
                            "shell_command", "shell", "script", "input",
                            "text", "code", "query"),
                "name": ("tool_name", "program", "binary", "exe",
                         "executable", "target", "query", "cmd", "command"),
                "path": ("file", "filepath", "file_path", "target", "filename"),
                # Directory-scoped tools declare `directory` or `folder`, but
                # the model habitually emits `path` / `dir` / `folder_name`.
                "directory": ("path", "dir", "folder", "folder_name",
                              "file", "filepath", "file_path", "target"),
                "folder": ("path", "dir", "directory", "folder_name",
                           "file", "filepath", "file_path", "target"),
                # File-scoped tools declare `file_name`; models emit `file`,
                # `path` or `filename`. Mapping these avoids relying on the
                # greedy lone-payload fallback (which silently guesses).
                "file_name": ("file", "path", "filepath", "file_path",
                              "filename", "target"),
            }
            for _pname, _aliases in _PARAM_ALIASES.items():
                if _pname in params:
                    continue
                if _pname not in sig.parameters:
                    continue
                for _alias in _aliases:
                    _av = params.get(_alias)
                    if isinstance(_av, str) and _av.strip():
                        params = dict(params)
                        params[_pname] = _av
                        ASCIIColors.warning(
                            f"[LCP execute_tool] Remapped parameter alias '{_alias}' -> '{_pname}' for tool '{tool_name}'."
                        )
                        break

            clean_params = {}
            for k, v in params.items():
                if k in sig.parameters or has_var_kw:
                    clean_params[k] = v

            env = kwargs.get("env") or params.get("env")
            clean_params.pop("env", None)
            if env is not None and ("env" in sig.parameters or has_var_kw):
                clean_params["env"] = env

            host_tool_context = getattr(env, "tool_context", None) if env is not None else None
            if host_tool_context is None:
                host_tool_context = kwargs.get("tool_context")
            clean_params.pop("tool_context", None)
            if host_tool_context is not None and ("tool_context" in sig.parameters or has_var_kw):
                clean_params["tool_context"] = host_tool_context

            host_client = getattr(env, "client", None) if env is not None else None
            clean_params.pop("lollms_client_instance", None)
            if host_client is not None and ("lollms_client_instance" in sig.parameters or has_var_kw):
                clean_params["lollms_client_instance"] = host_client

            if self.user_interaction_handler is not None and ("user_interaction_handler" in sig.parameters or has_var_kw):
                clean_params["user_interaction_handler"] = self.user_interaction_handler

            clean_params.pop("discussion_instance", None)
            host_discussion = getattr(env, "discussion", None) if env is not None else discussion_instance
            if host_discussion is not None and ("discussion_instance" in sig.parameters or has_var_kw):
                clean_params["discussion_instance"] = host_discussion

            # ── SANDBOX CATEGORY PROPAGATION ──
            # If a tool declares a ``GATED_TASK_CATEGORY`` module constant, we
            # surface it on the invocation env so that any ``confirm_handler``
            # call the tool performs can be matched against the current
            # discussion's gate set. This makes "always allow" discussion-scoped
            # without every toolset reimplementing the logic.
            tool_category: Optional[str] = None
            try:
                if python_file_path and getattr(tool_module, "GATED_TASK_CATEGORY", None):
                    declared = getattr(tool_module, "GATED_TASK_CATEGORY")
                    if isinstance(declared, str) and declared in self.GATED_TASK_CATEGORIES:
                        tool_category = declared
            except Exception:
                tool_category = None

            # Wrap the tool's confirm handler for the duration of the call so
            # short-circuited categories never reach the host UI.
            if tool_category and hasattr(tool_module, "set_confirm_handler"):
                def _scoped_confirm(message, _cat=tool_category, _scope_env=env, _disc=_discussion_scope_kw, **_kw):
                    return self._gated_confirm(
                        message,
                        task_category=_cat,
                        env=_scope_env,
                        discussion_instance=_disc,
                        **_kw,
                    )
                try:
                    tool_module.set_confirm_handler(_scoped_confirm)
                except Exception:
                    pass

            # ── REQUIRED-PARAMETER SAFETY NET ──
            # The model may emit malformed payloads (wrong key names, missing
            # fields). ``clean_params`` only keeps keys that match the signature,
            # so a required parameter with no matching key would make
            # ``execute_function(**clean_params)`` raise a raw TypeError
            # (e.g. "missing 1 required positional argument: 'command'").
            #
            # We CANNOT simply fill missing required params with ``None``: tools
            # immediately operate on scalars (e.g. ``command.strip()``), so a
            # ``None`` value crashes the tool with an AttributeError instead.
            # The correct behavior is to FAIL FAST with a clean, actionable error
            # telling the model exactly which parameters it omitted, so the model
            # can retry with a well-formed payload.
            #
            # Host-injected params (``env``, ``discussion_instance`` ...) are
            # always legitimately fillable with ``None`` because tools accept
            # them as optional context, never as scalars to operate on.
            _HOST_INJECTED = {
                "env", "tool_context", "lollms_client_instance",
                "user_interaction_handler", "discussion_instance",
            }
            _missing_required = []
            for _pname, _pparam in sig.parameters.items():
                if _pname in clean_params:
                    continue
                if _pparam.kind in (inspect.Parameter.VAR_POSITIONAL, inspect.Parameter.VAR_KEYWORD):
                    continue
                if _pparam.default is not inspect.Parameter.empty:
                    continue
                if _pname in _HOST_INJECTED:
                    # Context params only: fill with None, they are optional.
                    clean_params[_pname] = None
                else:
                    # Model-supplied scalar param the model failed to emit.
                    _missing_required.append(_pname)

            # ── GREEDY POSITIONAL FALLBACK ─────────────────
            # If exactly ONE required scalar param is missing, try to salvage a
            # lone unrecognized string value from the raw payload (e.g. the model
            # emitted {"value": "dir"} or {"cmd_text": "dir"} and none of our
            # known aliases matched). Binding it is far better than a 400-loop.
            #
            # Markup guard: a value that is *itself* a smuggled tool-call (an
            # embedded <tool .../> or <parameter>...</parameter> fragment) is
            # NEVER a legitimate scalar argument. We must NOT reject any `<`/`>`
            # though — real code content (Rust generics `Vec<T>`, arrows `->`,
            # HTML/XML sources…) legitimately contains them. So detect only the
            # concrete tool-call markup shapes, not the characters themselves.
            import re as _re
            _MARKUP_RE = _re.compile(
                r"</?(?:tool\b|parameter\b|arguments\b|invoke\b|function_calls?\b)",
                _re.IGNORECASE,
            )

            def _looks_like_tool_markup(_s: str) -> bool:
                return bool(_MARKUP_RE.search(_s or ""))

            # Name-class heuristics for the "wrapped blob, several required
            # params" write-file failure (the model collapses the whole payload
            # into ONE generic tag like <parameter>…file…</parameter> while the
            # tool declares file_name + content separately).
            _NAME_LIKE = {
                "file_name", "filename", "file", "path", "file_path",
                "output_path", "input_path", "target", "target_path", "name",
            }
            _CONTENT_LIKE = {
                "content", "code", "text", "data", "body", "source",
                "recipe", "payload", "markdown", "html", "xml", "json",
                "script", "text_content", "new_content",
            }

            if len(_missing_required) == 1:
                _target = _missing_required[0]
                _consumed = set(clean_params.keys()) | _HOST_INJECTED
                _candidates = [
                    (k, v) for k, v in params.items()
                    if k not in _consumed
                    and isinstance(v, str)
                    and v.strip()
                    and not _looks_like_tool_markup(v)
                ]
                if len(_candidates) == 1:
                    _src_key, _src_val = _candidates[0]
                    clean_params[_target] = _src_val
                    _missing_required = []
                    ASCIIColors.warning(
                        f"[LCP execute_tool] Greedy-bound lone payload key "
                        f"'{_src_key}' -> required param '{_target}' for tool '{tool_name}'."
                    )

            # ── WRAPPED-BLOB MULTI-PARAM SALVAGE ─────────────────
            # Small models frequently collapse an ENTIRE multi-argument payload
            # into ONE generic tag (e.g. <parameter>…full file…</parameter>) while
            # the tool declares several required params (file_name + content…).
            # When ≥2 required params are still missing AND there is exactly ONE
            # unconsumed stray value that is a long/multi-line blob, bind it to
            # the content-like required param (if one exists). The name-like
            # param is left unfilled so the model still gets a precise retry —
            # we never invent a filename. This converts a hopeless "<none>" loop
            # into at most one clean retry.
            if len(_missing_required) >= 2:
                _consumed = set(clean_params.keys()) | _HOST_INJECTED
                _blob_candidates = [
                    (k, v) for k, v in params.items()
                    if k not in _consumed
                    and isinstance(v, str)
                    and v.strip()
                    and not _looks_like_tool_markup(v)
                    and ("\n" in v or len(v) >= 200)
                ]
                if len(_blob_candidates) == 1:
                    _src_key, _src_val = _blob_candidates[0]
                    _content_targets = [
                        p for p in _missing_required
                        if p.lower() in _CONTENT_LIKE
                    ]
                    if len(_content_targets) == 1:
                        _target = _content_targets[0]
                        clean_params[_target] = _src_val
                        _missing_required = [
                            p for p in _missing_required if p != _target
                        ]
                        ASCIIColors.warning(
                            f"[LCP execute_tool] Wrapped-blob salvage: bound lone "
                            f"payload key '{_src_key}' ({len(_src_val)} chars) -> "
                            f"content-like required param '{_target}' for tool "
                            f"'{tool_name}'."
                        )

            # ── TYPO-TOLERANT KEY MATCH ─────────────────
            # Models routinely misspell a required parameter name
            # ("backgroound" for "background", "comand" for "command").
            # When a required key is still missing and an unconsumed
            # payload key is a near-match by name, bind it instead of
            # bouncing the call back for a one-letter typo.
            if _missing_required:
                import difflib as _difflib
                _consumed = set(clean_params.keys()) | _HOST_INJECTED
                _loose = [
                    k for k in params
                    if k not in _consumed
                ]
                _still_missing = []
                for _p in _missing_required:
                    # exact case-insensitive hit first, then fuzzy
                    _hit = next(
                        (k for k in _loose
                         if k.lower() == _p.lower()
                         or _difflib.SequenceMatcher(None, k.lower(), _p.lower()).ratio() >= 0.78),
                        None,
                    )
                    if _hit is not None:
                        clean_params[_p] = params[_hit]
                        _loose.remove(_hit)
                        ASCIIColors.warning(
                            f"[LCP execute_tool] Typo-matched payload key "
                            f"'{_hit}' -> required param '{_p}' for tool '{tool_name}'."
                        )
                    else:
                        _still_missing.append(_p)
                _missing_required = _still_missing

            if _missing_required:
                _declared = ", ".join(
                    f"{n}: {getattr(sig.parameters[n].annotation, '__name__', sig.parameters[n].annotation)}"
                    for n in _missing_required
                )
                _emitted = ", ".join(sorted(clean_params.keys())) or "<none>"
                # An EMPTY string value under an alias key (e.g. {"file": ""}) is
                # the classic small-model failure: it emits the key but no value.
                # Name the empty keys too, so the model knows its payload was
                # present-but-blank rather than absent.
                _blank = [k for k, v in params.items()
                          if k not in clean_params
                          and isinstance(v, str) and not v.strip()]
                _blank_note = (
                    f" (empty value(s) supplied for: {', '.join(sorted(_blank))})"
                    if _blank else ""
                )
                # Unrecognized keys actually supplied (common small-model bug: it
                # wraps the WHOLE payload in a single generic tag such as
                # <parameter>…</parameter> instead of one tag per argument).
                _stray = [k for k in params if k not in clean_params]
                _stray_note = ""
                if _stray:
                    _desc = ", ".join(
                        f"'{k}' ({len(str(params[k]))} chars)"
                        for k in sorted(_stray)
                    )
                    _stray_note = f" Instead you supplied unrecognized key(s): {_desc}."
                _msg = (
                    f"Tool '{tool_name}' was called without required parameter(s): "
                    f"{_declared}{_blank_note}. You supplied: {_emitted}.{_stray_note} "
                    f"Emit EACH parameter as its OWN child tag, e.g. "
                    f'<tool name="{tool_name}">'
                    + "".join(f"<{n}>…</{n}>" for n in _missing_required)
                    + f"</tool>"

                    " — never wrap the whole payload in one <parameter> tag. "
                    f"Re-issue the call with ALL required parameters populated with a real value "
                    f"(an empty string is not a valid value)."
                )
                # A shell call that carries only background/wait_timeout knobs and
                # no command is the model "polling" a job it already started. Tell
                # it plainly — otherwise it repeats the same command-less call.
                if "command" in _missing_required and any(
                    k in params for k in ("background", "wait_timeout_seconds")
                ):
                    _msg += (
                        " NOTE: this looks like a status poll — that is not possible "
                        "here. Re-send the full command (e.g. the build command) to "
                        "get its output; do not call the tool with only background/"
                        "wait_timeout_seconds."
                    )
                # Console notice is DELIBERATELY compact: the full `_msg` is a
                # model-facing instruction (with an XML example that renders as
                # escaped markup and used to flood the terminal). The model
                # still receives the complete text in the tool result below.
                _console = (
                    f"[LCP execute_tool] ⚠️ {tool_name}: missing required "
                    f"parameter(s) {', '.join(_missing_required)}"
                )
                if _stray:
                    _console += (
                        f" (payload wrapped in {', '.join(repr(k) for k in sorted(_stray))})"
                    )
                ASCIIColors.warning(_console)
                return {
                    "output": {"success": False, "error": _msg},
                    "error": _msg,
                    "success": False,
                    "status_code": 400,
                }


            try:
                result = execute_function(**clean_params)
            except BaseException as exec_bex:
                import traceback as _exec_tb
                tb_str = _exec_tb.format_exc()
                ASCIIColors.error(f"[LCP execute_tool] ❌ Tool '{tool_name}' crashed with {type(exec_bex).__name__}: {exec_bex}\n{tb_str}")
                return {
                    "output": {"success": False, "error": f"Tool '{tool_name}' crashed: {exec_bex}"},
                    "error": f"Tool '{tool_name}' crashed: {exec_bex}",
                    "traceback": tb_str,
                    "success": False,
                    "status_code": 500
                }

            ASCIIColors.debug(f"[LCP execute_tool] Tool '{tool_name}' returned: {str(result)[:500] if result is not None else 'None'}")

            # ── UNIFIED RESULT NORMALIZATION ──
            # The harness must be flexible to different tool conventions.
            # We define a result as "Failed" if any of these are true:
            # 1. Explicit success=False
            # 2. Explicit status="error" or "failure"
            # 3. return_code is not None and != 0
            # 4. An "error" key exists with a truthy value
            # Otherwise, it is "Success". We ensure "output" is always present.
            
            is_failure = False
            error_msg = None
            
            if not isinstance(result, dict):
                # Primitive or List: Always success, wrap in output
                result = {"success": True, "output": result}
            else:
                # Check Failure Signals
                if result.get("success") is False:
                    is_failure = True
                    error_msg = result.get("error") or result.get("message") or "Tool reported failure."
                
                status_val = str(result.get("status", "")).lower()
                if status_val in ("error", "failure", "failed"):
                    is_failure = True
                    error_msg = result.get("error") or result.get("message") or f"Tool status was '{status_val}'."
                
                rc = result.get("return_code")
                if rc is not None and rc != 0:
                    is_failure = True
                    error_msg = result.get("error") or result.get("stderr") or f"Non-zero return code: {rc}"
                
                if "error" in result and result["error"]:
                    if not is_failure:
                        # If we haven't failed yet, but there's an error key, it might be a soft error
                        # But usually "error" implies failure. Let's treat presence of truthy error as failure 
                        # unless success is explicitly True (which is a conflict, but success=True is stronger).
                        if result.get("success") is not True:
                            is_failure = True
                            error_msg = result["error"]

                # Ensure "output" exists for the LLM
                if "output" not in result:
                    # Look for common payload keys
                    payload = None
                    for key in ("result", "data", "response", "papers", "content", "text"):
                        if key in result:
                            payload = result[key]
                            break
                    if payload is None:
                        # If no specific payload key, dump the whole dict minus meta keys
                        meta_keys = {"success", "status", "error", "message", "return_code", "stderr"}
                        clean_dict = {k: v for k, v in result.items() if k not in meta_keys}
                        if clean_dict:
                            payload = clean_dict
                        else:
                            payload = result.get("output", "Tool executed successfully.")
                    result["output"] = payload

            if is_failure:
                # Standardize failure output
                if not result.get("output"):
                    result["output"] = result.get("error", "Tool failed.")
                
                ASCIIColors.error(f"[LCP Error Tracking] Tool '{tool_name}' reported failure: {error_msg}")
                return {
                    "output": result.get("output"),
                    "error": error_msg,
                    "success": False,
                    "status_code": 500
                }
            
            # Success Path
            if not result.get("output"):
                result["output"] = "Tool executed successfully (no output)."

            final_result: Dict[str, Any] = {
                "output": result.get("output"),
                "status_code": 200,
                "success": True
            }

            for passthrough_key in (
                "image_filename",
                "image_b64",
                "images",
                "image_media_types",
                "prompt_injection",
            ):
                passthrough_value = result.get(passthrough_key)
                if passthrough_value is not None:
                    final_result[passthrough_key] = passthrough_value

            if result.get("context_files") is not None:
                final_result["context_files"] = self._resolve_context_files(result.get("context_files"))

            return final_result

        except Exception as e:
            tb_str = traceback.format_exc()
            trace_exception(e)
            ASCIIColors.error(f"[LCP Error Tracking] Unexpected crash executing '{tool_name}':\n{tb_str}")
            return {
                "error": f"Error executing '{tool_name}': {str(e)}",
                "traceback": tb_str,
                "status_code": 500
            }