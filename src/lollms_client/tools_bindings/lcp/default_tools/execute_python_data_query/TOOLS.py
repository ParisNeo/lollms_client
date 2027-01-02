import os
import sys
import io
import re
import json
import uuid
import zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple
from ascii_colors import ASCIIColors


# ──────────────────────────────────────────────────────────────────────────────
# Dependency inventory — declarative, sandbox-safe.
#
# Why this exists: the previous `init_tools_library()` called
# `pipmaster.ensure_packages([...])` at import time. `pipmaster` internally
# imports subprocess/pip/importlib/reload and triggers network + host-process
# activity. When the LCP toolset is initialized *after* a sandboxed child has
# touched process globals (or when the host wraps tool init in a scoped
# sandbox), the filtered importer rejects pipmaster's imports and the TOOL
# ITSELF fails to initialize — permanently blocking every later data-query call.
#
# The declarative model below is importable under ANY sandbox: it only uses
# importlib.util.find_spec() (pure metadata lookup, no code execution). Tools
# and hosts decide what to do with the result explicitly.
# ──────────────────────────────────────────────────────────────────────────────

# Required packages (import_name → pip_package_name). A package is "available"
# iff its import_name resolves via importlib.util.find_spec().
_REQUIRED_PACKAGES: Dict[str, str] = {
    "pandas":      "pandas",
    "numpy":       "numpy",
    "matplotlib":  "matplotlib",
    "openpyxl":    "openpyxl",
    "docx":        "python-docx",
    "pptx":        "python-pptx",
    "sqlalchemy":  "sqlalchemy",
}

# ──────────────────────────────────────────────────────────────────────────────
# Trust levels for LCP tool initialization.
#
# The LCP `init_tools_library()` hook is the *trusted* place where a toolset
# declares and ensures its dependencies. For first-party (builtin) tools, we
# trust the tool code itself — it ships with the package and its only job here
# is to make the tool usable. The security boundary is the *code the tool
# executes from its parameters*, not the tool's own initialization.
#
# Therefore: pip installation is allowed at init *when the toolset is trusted*,
# and refused at init *when the toolset is user-supplied/untrusted*. Runtime
# code (tool parameters) NEVER auto-installs under any trust level.
# ──────────────────────────────────────────────────────────────────────────────

TRUSTED_BUILTIN: str = "trusted_builtin"   # shipped with lollms_client
TRUSTED_SIGNED: str = "trusted_signed"     # third-party but cryptographically signed
UNTRUSTED_USER: str = "untrusted_user"     # user-supplied toolset — no auto-install

_TRUSTED_LEVELS: frozenset[str] = frozenset({TRUSTED_BUILTIN, TRUSTED_SIGNED})

# This tool ships with the package — it is a builtin, first-party toolset.
TOOLSET_TRUST_LEVEL: str = TRUSTED_BUILTIN


def _resolve_trust_level(config: Optional[dict]) -> str:
    """Determines the effective trust level for this toolset's init call.

    Precedence: explicit `config["trust_level"]` > module constant >
    trusted default. Unknown values are coerced to UNTRUSTED_USER so a typo
    or hostile caller can never *raise* trust accidentally.
    """
    if isinstance(config, dict):
        declared = config.get("trust_level")
        if isinstance(declared, str) and declared in (TRUSTED_BUILTIN, TRUSTED_SIGNED, UNTRUSTED_USER):
            return declared
        if declared is not None:
            # Unknown value → fail-closed (do not auto-install).
            return UNTRUSTED_USER
    return TOOLSET_TRUST_LEVEL


class MissingDependency(RuntimeError):
    """Raised by tool code when user code needs a library that is not installed.

    The message is actionable (names the pip package) and never mentions
    the host's filesystem layout — it's safe to surface verbatim to the LLM.
    """


def check_dependencies() -> Dict[str, List[str]]:
    """Returns {"available": [...import_names], "missing": [...pip_names]}.

    Sandbox-safe: uses `importlib.util.find_spec` only — no module code is
    executed. This can be called at any time, from any context, without
    triggering imports of the target libraries.
    """
    import importlib.util as _ilu
    available: List[str] = []
    missing: List[str] = []
    for import_name, pip_name in _REQUIRED_PACKAGES.items():
        try:
            spec = _ilu.find_spec(import_name)
        except (ImportError, ValueError):
            spec = None
        if spec is not None:
            available.append(import_name)
        else:
            missing.append(pip_name)
    return {"available": available, "missing": missing}


def install_missing_dependencies(packages: Optional[List[str]] = None) -> Dict[str, Any]:
    """Explicit, host-side installation of missing packages. **NEVER** called automatically.

    Contract:
      - Runs OUTSIDE any sandbox. The host invokes this only when it decides
        that auto-installing is acceptable (a user opts in, an installer runs,
        CI provisions the env, etc.).
      - `packages` (optional) selects a subset of pip names; when omitted, all
        packages from `_REQUIRED_PACKAGES` that are currently missing are
        installed.
      - Returns a structured report: {"ok": bool, "installed": [...], "missing": [...], "error": str|None}.
      - If pipmaster is unavailable, an actionable error is returned (never
        raised) so callers can log and continue with degraded functionality.

    This separation is the security property that matters: the tool's *runtime
    surface* (what runs in the sandbox) never triggers a package install.
    Only an explicit host call does.
    """
    report: Dict[str, Any] = {"ok": False, "installed": [], "missing": [], "error": None}
    inventory = check_dependencies()
    report["missing"] = list(inventory["missing"])
    if not report["missing"] and packages is None:
        report["ok"] = True
        return report

    target_packages = list(packages) if packages is not None else list(report["missing"])
    # Normalize: accept either import or pip names, map to pip names.
    normalized: List[str] = []
    for name in target_packages:
        normalized.append(_REQUIRED_PACKAGES.get(name, name))
    report["missing"] = normalized

    try:
        import pipmaster as pm
    except ImportError as exc:
        report["error"] = (
            f"pipmaster is not installed ({exc}). Install it in the host "
            "environment: `pip install pipmaster`. The data-query tool itself "
            "still works for packages that are already present."
        )
        return report

    try:
        pm.ensure_packages(normalized)
        report["ok"] = True
        report["installed"] = list(normalized)
        report["missing"] = [p for p in check_dependencies()["missing"]]
        return report
    except Exception as exc:
        report["error"] = f"pipmaster failed to install {normalized}: {exc}"
        return report


def init_tools_library(config: dict = None) -> None:
    """Ensures the tool's dependencies and configures the plotting backend.

    LCP contract: `init_tools_library()` is the *trusted* place where a toolset
    declares and ensures what it needs. For a trusted toolset (builtin first-
    party, or signed third-party), missing dependencies are installed here via
    pipmaster — this is what makes a fresh `pip install lollms-client` just work
    on first tool use. For an untrusted (user-supplied) toolset, we do NOT
    install: missing libraries surface as a per-call `MissingDependency` error
    instead, so the host operator stays in control.

    HARD INVARIANTS (unchanged from the earlier hardening):
      1. This function MUST NOT raise, whatever pipmaster/matplotlib does.
      2. This function MUST be idempotent (`ensure_packages` no-ops on present
         packages; matplotlib.use is idempotent per backend).
      3. This function MUST NOT be called from inside a `SandboxContext`
         (see `_inside_sandbox()` guard below); the runtime path never calls it.

    The security boundary is the *code the tool executes from its parameters*,
    not the tool's own initialization. Runtime code never auto-installs, at any
    trust level — that separation is enforced by the execution path, which
    contains no pipmaster reference at all.
    """
    trust_level = _resolve_trust_level(config)

    # Configure the non-interactive matplotlib backend if present. Guarded so
    # a missing matplotlib never breaks initialization.
    try:
        global matplotlib
        import matplotlib
        matplotlib.use("Agg", force=False)
    except Exception:
        pass

    # Guard against a caller misusing the hook inside a sandbox. Tool init must
    # never fire inside a sandbox — it is a *host* responsibility, executed with
    # full host permissions at tool-load time. When this invariant is violated
    # (e.g. a caller wraps init in a SandboxContext for defence-in-depth), we
    # refuse to install and log — never raise, never trigger pip in that scope.
    if _inside_sandbox():
        try:
            inventory = check_dependencies()
            if inventory["missing"]:
                ASCIIColors.warning(
                    "[execute_python_data_query] init_tools_library() invoked "
                    "inside an active SandboxContext. Skipping dependency "
                    "installation (that is a host responsibility, not a "
                    f"sandbox one). Missing: {', '.join(inventory['missing'])}. "
                    "Call `install_missing_dependencies()` from host code."
                )
        except Exception:
            pass
        return

    if trust_level not in _TRUSTED_LEVELS:
        # Untrusted toolset: respect the host boundary. Do NOT auto-install.
        try:
            inventory = check_dependencies()
            if inventory["missing"]:
                ASCIIColors.warning(
                    "[execute_python_data_query] Untrusted toolset "
                    f"(trust_level={trust_level!r}): missing dependencies "
                    f"{', '.join(inventory['missing'])} were NOT installed. "
                    "A trusted toolset (trusted_builtin/trusted_signed) would "
                    "install them; the operator can install explicitly via "
                    "`install_missing_dependencies([...])`."
                )
        except Exception:
            pass
        return

    # Trusted toolset: install missing deps. `install_missing_dependencies`
    # already swallows pipmaster errors and returns a structured report — the
    # only failure surface left is `check_dependencies`, which we guard below.
    try:
        report = install_missing_dependencies()
        if not report.get("ok") and report.get("error"):
            ASCIIColors.warning(
                f"[execute_python_data_query] Dependency installation failed: "
                f"{report['error']}"
            )
    except Exception as exc:
        # Defense-in-depth: init must never raise, whatever pipmaster does.
        # Do NOT swallow the fact that we failed to install — just log it.
        ASCIIColors.warning(
            f"[execute_python_data_query] init_tools_library() caught an "
            f"unexpected error while ensuring dependencies: {exc}"
        )


def _inside_sandbox() -> bool:
    """True iff a `SandboxContext` is currently active in this process.

    Detected by checking the builtins sentinels written by the kernel's
    `_install()` — the sandbox patches `builtins.exec`/`compile` to stubs that
    are tagged with `__lollms_blocked_builtin__`. We never call sandbox internals
    or import them; the sentinel attribute is the stable contract.
    """
    try:
        import builtins as _b
        for name in ("exec", "compile"):
            fn = getattr(_b, name, None)
            if fn is not None and getattr(fn, "__lollms_blocked_builtin__", False):
                return True
    except Exception:
        return False
    return False


def _require(import_name: str) -> Any:
    """Import a required package or raise a scene-appropriate MissingDependency.

    Used by the execution path when user code references a library that is
    not installed — the error names the pip package and never leaks host paths.
    Note: for a trusted toolset the missing package would normally already be
    installed by `init_tools_library()`; this path therefore only fires when
    init was refused (untrusted toolset, sandbox scope, or install failure).
    """
    try:
        return __import__(import_name, fromlist=["_"])
    except ImportError as exc:
        pip_name = _REQUIRED_PACKAGES.get(import_name, import_name)
        trust_note = (
            "This toolset is trusted; init normally installs it. Re-run "
            "`init_tools_library()` in a host context (not inside a sandbox), "
            "or install via `pip install " + pip_name + "`."
            if TOOLSET_TRUST_LEVEL in _TRUSTED_LEVELS
            else "This toolset is untrusted; the operator must install it."
        )
        raise MissingDependency(
            f"Package '{import_name}' is required for this call but is not "
            f"installed. {trust_note} "
            f"Underlying error: {exc}"
        ) from exc


def _sanitize_host_paths(text: str, workspace_root: Path) -> str:
    """Strips absolute host filesystem paths from tool outputs.

    The operator's physical layout (user folders, install dirs, temp dirs)
    must never leak to the LLM. The workspace root is rendered as '.';
    anything else under the user's profile / system dirs becomes '<host-path>'.
    """
    if not text:
        return text
    sanitized = text.replace(str(workspace_root), ".")
    return re.sub(
        r'[A-Za-z]:\\(?:Users|home|Program|Windows|AppData)[\\/][^\s"\'\n]*',
        '<host-path>',
        sanitized,
    )

# Import the shared sandbox kernel from `execute_python/sandbox_kernel.py`.
#
# Resolution strategy (robust across all load contexts):
#   1. Relative `..execute_python.sandbox_kernel` — works when this module is
#                          loaded as part of the package (normal LCP load).
#   2. Absolute `lollms_client.*` — works when the toolset is loaded by file
#                          path via importlib without a registered parent
#                          package, but `lollms_client` is installed.
#   3. `src.lollms_client.*` — dev-checkout fallback for repos where the
#                          package is NOT pip-installed and `src/` is on sys.path.
def _import_sandbox_kernel():
    """Resolves the shared `sandbox_kernel` across all load contexts."""
    errors = []
    # Tier 1: relative (canonical package load).
    try:
        from ..execute_python import sandbox_kernel as _sk  # type: ignore
        return _sk
    except ImportError as exc:
        errors.append(f"relative: {exc}")
    # Tier 2: canonical installed path.
    try:
        from lollms_client.tools_bindings.lcp.default_tools.execute_python import (  # type: ignore
            sandbox_kernel as _sk,
        )
        return _sk
    except ImportError as exc:
        errors.append(f"lollms_client: {exc}")
    # Tier 3: dev-checkout fallback.
    try:
        from src.lollms_client.tools_bindings.lcp.default_tools.execute_python import (  # type: ignore
            sandbox_kernel as _sk,
        )
        return _sk
    except ImportError as exc:
        errors.append(f"src.lollms_client: {exc}")
    raise ImportError(
        "Could not import sandbox_kernel from any known location. "
        f"Attempts: {'; '.join(errors)}"
    )


_sandbox_kernel = _import_sandbox_kernel()
validate_source = _sandbox_kernel.validate_source
SandboxViolation = _sandbox_kernel.SandboxViolation
run_in_sandboxed_child = _sandbox_kernel.run_in_sandboxed_child

TOOL_LIBRARY_NAME = "Execute Python Data Query"
TOOL_LIBRARY_DESC = "Executes sandboxed Python code to analyze or modify datasets in the workspace."
TOOL_LIBRARY_ICON = "📊"

# --- Office OOXML transactional guard: format registry ---
# All Microsoft Office content shares the same ZIP + XML container structure;
# only the required root parts and the Layer-3 re-opener library differ per family.
OOXML_VALIDATORS = {
    ".xlsx": {"required_parts": ("[Content_Types].xml", "xl/workbook.xml", "xl/_rels/workbook.xml.rels"), "reopener": "openpyxl"},
    ".xlsm": {"required_parts": ("[Content_Types].xml", "xl/workbook.xml", "xl/_rels/workbook.xml.rels"), "reopener": "openpyxl"},
    ".docx": {"required_parts": ("[Content_Types].xml", "word/document.xml", "word/_rels/document.xml.rels"), "reopener": "python-docx"},
    ".docm": {"required_parts": ("[Content_Types].xml", "word/document.xml", "word/_rels/document.xml.rels"), "reopener": "python-docx"},
    ".pptx": {"required_parts": ("[Content_Types].xml", "ppt/presentation.xml", "ppt/_rels/presentation.xml.rels"), "reopener": "python-pptx"},
    ".pptm": {"required_parts": ("[Content_Types].xml", "ppt/presentation.xml", "ppt/_rels/presentation.xml.rels"), "reopener": "python-pptx"},
}
GUARDED_EXTENSIONS = tuple(OOXML_VALIDATORS.keys())

# Default wall-clock budget for the sandboxed child. Raised from 120s to 3600s
# because analytical workloads (large-file processing, model fitting, plot
# rendering) routinely exceed 2 minutes. On expiry the operator is prompted
# (when a handler is registered) instead of the child being silently killed.
_DEFAULT_DATA_QUERY_TIMEOUT_SECONDS: float = 3600.0

OFFICE_FAILURE_CODES = {
    ".xlsx": "xlsx_failed_excel_validation",
    ".xlsm": "xlsx_failed_excel_validation",
    ".docx": "docx_failed_word_validation",
    ".docm": "docx_failed_word_validation",
    ".pptx": "pptx_failed_powerpoint_validation",
    ".pptm": "pptx_failed_powerpoint_validation",
}
OFFICE_GUARD_FAILURE_CODE = "office_file_failed_validation"

OFFICE_SNAPSHOT_MAX_BYTES = 50 * 1024 * 1024

OFFICE_GUARD_GUIDANCE = (
    "Likely causes: chart anchored over data/helper ranges, chart width/height mutated after add_chart(), "
    "dropped native parts (richData/VBA/slicers) when re-saving a native workbook, formulas written "
    "without cached values, or python-docx/python-pptx re-saves dropping parts desktop Word/PowerPoint "
    "requires (styles.xml, numbering rels, theme rels). Do NOT re-issue identical code. Rebuild the "
    "content: set chart width/height BEFORE add_chart(), anchor charts away from data/helper ranges, "
    "precompute aggregation values in Python (write literals) instead of SUMIF formulas feeding the "
    "chart, and prefer building fresh documents over round-tripping desktop-authored files."
)

# --- Backward-compatibility aliases (existing tests import these names) ---
XLSX_REQUIRED_PARTS = OOXML_VALIDATORS[".xlsx"]["required_parts"]
XLSX_SNAPSHOT_MAX_BYTES = OFFICE_SNAPSHOT_MAX_BYTES
XLSX_GUARD_FAILURE_CODE = OFFICE_FAILURE_CODES[".xlsx"]
XLSX_GUARD_GUIDANCE = OFFICE_GUARD_GUIDANCE


def _lazy_import_libs():
    """Best-effort import of numpy/matplotlib/pandas; missing libs return None.

    Libraries that are absent are simply unavailable — user code that needs
    them will raise MissingDependency only when it references them, keeping
    unrelated executions (e.g. docx-only code) working in a minimal env.
    """
    _np = None
    _pd = None
    _plt = None
    try:
        import numpy as _np_mod
        _np = _np_mod
    except Exception:
        pass
    try:
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as _plt_mod
        _plt = _plt_mod
    except Exception:
        pass
    try:
        import pandas as _pd_mod
        _pd = _pd_mod
    except Exception:
        ASCIIColors.warning(
            "[execute_python_data_query] pandas unavailable — df auto-load and "
            "CSV persistence disabled. Install with: `pip install pandas`, or "
            "call `install_missing_dependencies(['pandas'])` from host code."
        )
    return _np, _pd, _plt

def _annotate_traceback(raw_traceback: str, source_code: str) -> str:
    """Appends the exact failing source line(s) to a traceback raised by sandboxed code.

    Frame file names matching "<execute_python_data_query>" carry line numbers relative
    to the submitted snippet; the model otherwise has to re-count lines in its own code
    to locate the failure. This shows the line directly so fixes stay surgical."""
    code_lines = source_code.splitlines()
    annotated_lines = []
    for line in raw_traceback.splitlines():
        annotated_lines.append(line)
        match = re.search(
            r'File "<execute_python_data_query>", line (\d+)', line
        )
        if match:
            failing_line_no = int(match.group(1))
            if 1 <= failing_line_no <= len(code_lines):
                annotated_lines.append(
                    f"    >>> LINE {failing_line_no}: {code_lines[failing_line_no - 1]}"
                )
    return "\n".join(annotated_lines)


def _reopen_office_file(path: Path, suffix: str) -> Tuple[bool, str]:
    """Layer-3 format-aware re-open. Returns (ok, reason). Never raises."""
    try:
        if suffix in (".xlsx", ".xlsm"):
            from openpyxl import load_workbook
            if suffix == ".xlsm":
                load_workbook(path, keep_vba=True)
            else:
                load_workbook(path)
        elif suffix in (".docx", ".docm"):
            from docx import Document
            Document(path)
        elif suffix in (".pptx", ".pptm"):
            from pptx import Presentation
            Presentation(path)
        else:
            return True, "ok (layers 1-2 only; no reopener for this format)"
        return True, "ok"
    except ImportError:
        reopener_name = OOXML_VALIDATORS.get(suffix, {}).get("reopener", "reopener")
        return True, f"ok (layers 1-2 only; {reopener_name} unavailable)"
    except Exception as reopen_err:
        return False, f"re-open failed: {reopen_err}"


def _validate_office_file(path) -> Tuple[bool, str]:
    """Three-layer Office OOXML integrity validation. Never raises.

    Layer 1: ZIP container integrity + presence of the format's required OOXML parts.
    Layer 2: strict XML parse of every .xml/.rels member.
    Layer 3: format-aware re-open (openpyxl / python-docx / python-pptx) — catches
             orphaned chart/style/theme references the lenient ZIP+XML layers miss.

    Desktop Office acceptance is the goal, not merely a library re-read: these
    libraries are lenient and will happily re-read OOXML that Word/Excel/PowerPoint's
    strict schema validators reject ("unreadable content" repair prompt).
    """
    office_path = Path(path)
    try:
        if not office_path.is_file():
            return False, "file does not exist"
        suffix = office_path.suffix.lower()
        validator = OOXML_VALIDATORS.get(suffix, {})
        required_parts = validator.get("required_parts", ("[Content_Types].xml",))
        with zipfile.ZipFile(office_path) as z:
            bad_member = z.testzip()
            if bad_member:
                return False, f"corrupt zip member: {bad_member}"
            names = z.namelist()
            for required in required_parts:
                if required not in names:
                    return False, f"missing required part: {required}"
            for member_name in names:
                if member_name.endswith((".xml", ".rels")):
                    try:
                        ET.fromstring(z.read(member_name))
                    except ET.ParseError as xml_err:
                        return False, f"malformed XML in part '{member_name}': {xml_err}"
        reopen_ok, reopen_reason = _reopen_office_file(office_path, suffix)
        if not reopen_ok:
            return False, reopen_reason
        return True, reopen_reason
    except zipfile.BadZipFile:
        return False, "not a valid zip container (BadZipFile)"
    except Exception as e:
        return False, f"validation error: {e}"


def _snapshot_office_files() -> Dict[Path, bytes]:
    """Captures in-memory byte snapshots of every guarded Office file in the CWD.

    Files larger than OFFICE_SNAPSHOT_MAX_BYTES are skipped (with a warning) to
    avoid memory blowups; they remain unguarded by the transactional wrapper.
    """
    snapshot: Dict[Path, bytes] = {}
    for entry in Path(".").iterdir():
        try:
            if not entry.is_file() or entry.suffix.lower() not in GUARDED_EXTENSIONS:
                continue
            resolved = entry.resolve()
            if resolved in snapshot:
                continue
            if entry.stat().st_size > OFFICE_SNAPSHOT_MAX_BYTES:
                ASCIIColors.warning(
                    f"[Office Guard] {entry.name} exceeds {OFFICE_SNAPSHOT_MAX_BYTES // (1024 * 1024)}MB — skipped from snapshot (unguarded)."
                )
                continue
            snapshot[resolved] = entry.read_bytes()
        except Exception as snap_err:
            ASCIIColors.warning(f"[Office Guard] Failed to snapshot {entry.name}: {snap_err}")
    return snapshot


def _has_registered_confirm_handler(env: Optional[Any] = None) -> bool:
    """True iff THIS tool call has a confirmation handler available.

    Only considers (a) `env.confirm_handler` (the standard host injection path)
    and (b) a handler registered directly on this module. We deliberately do
    NOT scan sibling modules: another test, GUI component, or unrelated LCP
    toolset in the same process registering a handler is NOT the same as "the
    operator wants to be prompted for THIS call". The previous `sys.modules`
    scan caused a session-wide cascade where one test's handler forced every
    subsequent data-query call into the "operator present" branch — which
    refuses in headless CI and broke 16+ unrelated tests.
    """
    if env is not None and callable(getattr(env, "confirm_handler", None)):
        return True
    own_mod = sys.modules.get(__name__)
    if own_mod is not None and callable(getattr(own_mod, "_CONFIRM_HANDLER", None)):
        return True
    return False


def _confirm_data_query_execution(source: str, env: Optional[Any] = None) -> Tuple[str, str]:
    """Prompts the operator before running code in the strict data-query sandbox.

    Honors `confirm_handler` set on the parent `execute_python` tool module if
    the host has registered one. Returns ("allow"|"reject", reason).
    """
    handler = None
    try:
        import sys as _sys
        for mod_name, mod in list(_sys.modules.items()):
            if "execute_python" in mod_name and mod.__name__ != __name__:
                handler = getattr(mod, "_CONFIRM_HANDLER", None)
                if handler:
                    break
        if handler is None and env is not None:
            handler = getattr(env, "confirm_handler", None)
    except Exception:
        handler = None

    if handler is not None and callable(handler):
        try:
            res = handler({
                "tool_name": "execute_python_data_query",
                "action_type": "data_query_execution",
                "source": source,
                "content": source,
                "label": "data_query",
                "metadata": {"profile": "strict-data"},
            })
            if isinstance(res, tuple):
                return str(res[0]).lower(), str(res[1]) if len(res) > 1 else ""
            if isinstance(res, bool):
                return ("allow", "") if res else ("reject", "Declined by operator.")
            return str(res).lower(), ""
        except Exception as exc:
            return "reject", f"Confirmation handler failed: {exc}"

    if sys.stdin and sys.stdin.isatty():
        ASCIIColors.panel(
            source[:4000] + ("\n…" if len(source) > 4000 else ""),
            title="🛡️ Execute Python Data Query Authorization (strict data sandbox)",
            border_style="yellow",
        )
        try:
            choice = input("  Authorize execution? [y]es / [n]o (default: y): ").strip().lower()
        except (EOFError, KeyboardInterrupt):
            return "reject", "Execution interrupted."
        if choice in ("", "y", "yes"):
            return "allow", ""
        return "reject", "Operator declined execution."

    # Non-interactive fallback: refuse. There is no way to safely auto-authorize
    # analytical code in a headless context.
    return "reject", (
        "No interactive channel is available. The strict data-query sandbox "
        "requires an explicit operator approval or a registered confirm_handler. "
        "Register a handler via LollmsDiscussion.chat(confirm_handler=...) before "
        "using this tool."
    )


def _build_office_guard_failure(file_name: str, reason: str, restoration_note: str, captured_output: str) -> Dict[str, Any]:
    """Builds the structured failure payload returned when Office file validation fails."""
    failure_code = OFFICE_FAILURE_CODES.get(Path(file_name).suffix.lower(), OFFICE_GUARD_FAILURE_CODE)
    error_text = (
        f"Office Document Integrity Failure [{failure_code}]: the updated document "
        f"failed strict validation and was rolled back to its previous version.\n"
        f"File: {file_name}\n"
        f"Reason: {reason}\n"
        f"{restoration_note}\n"
        f"{OFFICE_GUARD_GUIDANCE}"
    )
    guard_note = f"\n[Office Guard] Rolled back {file_name} ({reason})."
    output_text = (captured_output + guard_note) if captured_output else guard_note.lstrip("\n")
    return {
        "success": False,
        "error": error_text,
        "output": output_text,
    }


def _validate_and_maybe_rollback(snapshot: Dict[Path, bytes], captured_output: str = "") -> Optional[Dict[str, Any]]:
    """Validates mutated/new Office documents; restores or deletes corrupt files.

    Returns None when every guarded document on disk is structurally valid, otherwise
    returns the structured failure payload after restoring all corrupted files:
    - Snapshot files that were mutated and fail validation → byte-identical restore.
    - Files legitimately deleted by user code are respected (not resurrected).
    - New guarded files (absent from the snapshot) that fail validation → deleted.
    """
    failures: List[Tuple[Path, str, str]] = []

    for snap_path, snap_bytes in snapshot.items():
        try:
            if not snap_path.is_file():
                continue
            if snap_path.read_bytes() == snap_bytes:
                continue
            ok, reason = _validate_office_file(snap_path)
            if not ok:
                snap_path.write_bytes(snap_bytes)
                failures.append((snap_path, reason, f"Restored from pre-execution in-memory snapshot."))
                ASCIIColors.error(f"[Office Guard] {snap_path.name} failed validation ({reason}) — restored from snapshot.")
        except Exception as guard_err:
            ASCIIColors.warning(f"[Office Guard] Could not validate/restore {snap_path.name}: {guard_err}")

    snapshot_keys = set(snapshot.keys())
    for entry in Path(".").iterdir():
        try:
            if entry.suffix.lower() not in GUARDED_EXTENSIONS or not entry.is_file():
                continue
            resolved = entry.resolve()
            if resolved in snapshot_keys:
                continue
            ok, reason = _validate_office_file(entry)
            if not ok:
                entry.unlink(missing_ok=True)
                failures.append((entry, reason, "New file deleted (no previous version to restore)."))
                ASCIIColors.error(f"[Office Guard] New file {entry.name} failed validation ({reason}) — deleted.")
        except Exception as guard_err:
            ASCIIColors.warning(f"[Office Guard] Could not validate new file {entry.name}: {guard_err}")

    if not failures:
        return None

    primary_path, primary_reason, primary_note = failures[0]
    failure = _build_office_guard_failure(primary_path.name, primary_reason, primary_note, captured_output)
    if len(failures) > 1:
        extra = "; ".join(f"{p.name} ({r})" for p, r, _ in failures[1:])
        failure["error"] += f"\nAdditional rolled-back files: {extra}"
        failure["output"] += f"\n[Office Guard] Additional rolled-back files: {extra}"
    return failure


# --- Backward-compatibility aliases (existing tests import these names) ---
_validate_xlsx = _validate_office_file
_snapshot_xlsx_files = _snapshot_office_files
_build_xlsx_guard_failure = _build_office_guard_failure


def tool_execute_python_data_query(
    code: str = "",
    env: Optional[Any] = None,
    discussion_instance: Optional[Any] = None,
    lollms_client_instance: Optional[Any] = None,
    **kwargs: Any,
) -> Dict[str, Any]:
    """
    DATA-QUERY TOOL ONLY — run pandas/numpy/sqlalchemy code against structured DATA sources (CSV, XLSX, JSON, SQLite/SQL via a .sqlconn connection). **NOT a file reader or editor.** Do NOT use this tool to read, inspect, or modify source code, configs, docs, log, HTML/CSS/JS, binaries, or any project file — for those use the dedicated file/workspace/document tools (e.g. `tool_read_file`, `tool_list_directory`, `tool_search_files`, `tool_write_file`, `tool_office_read`, ...). The tool auto-loads `df` from the first *.csv/*.xlsx in the workspace and `conn` from the first *.sqlconn, so query them directly (`df.groupby(...)`, `pd.read_sql(...)`) instead of hand-reading files.

    The code may reference workspace data files with relative paths, e.g.:
      - df = pd.read_csv("sales.csv")          # structured data file — OK
      - df = pd.read_excel("report.xlsx")      # structured data file — OK
    Reading source code with `open("main.py")` is a misuse of this tool.

    Office document safety: every .xlsx/.xlsm/.docx/.docm/.pptx/.pptm file in the
    workspace is snapshotted before execution. After execution, any mutated or
    newly created Office document must pass strict three-layer validation (ZIP
    integrity, strict XML parse of every part, format-aware re-open via
    openpyxl/python-docx/python-pptx). Files that would be rejected by
    Word/Excel/PowerPoint are rolled back to their pre-execution state (or
    deleted if newly created) and the tool returns a structured failure instead
    of committing corruption to the workspace.

    Args:
        code (str, optional): The Python data-query code to execute, or the name of a Python file in the workspace. Defaults to empty.
        env (Any, optional): Host-injected unified runtime context (env.discussion, env.client). Defaults to None.
    """
    disc = discussion_instance or (getattr(env, "discussion", None) if env else None)
    client = lollms_client_instance or (getattr(env, "client", None) if env else None)  # parity; may be unused
    tool_ctx = getattr(env, "tool_context", None) if env else None

    # Emit an initial status so the UI shows a "processing" indicator the
    # instant the tool is invoked — before AST validation, before the child
    # spawns. Without this, long-running analytical code leaves the UI silent.
    if tool_ctx is not None and hasattr(tool_ctx, "emit_progress"):
        try:
            tool_ctx.emit_progress(
                "⏳ Executing Python data query…",
                {"stream": "status", "phase": "starting"},
            )
        except Exception:
            pass

    if isinstance(code, dict):
        ASCIIColors.warning("[execute_python_data_query] Unwrapping nested dictionary parameter.")
        code = code.get("code") or code.get("sql_query") or next((v for v in code.values() if isinstance(v, str)), "")

    code = str(code).strip()

    if not code:
        return {
            "success": False,
            "error": "No code provided for execution.",
            "output": ""
        }

    # ── LAYER 1: static AST validation (strict data-query allowlist) ──
    violation = validate_source(code, profile="data_query")
    if violation is not None:
        ASCIIColors.error(f"[execute_python_data_query] Static sandbox rejection: {violation.reason}")
        return {
            "success": False,
            "error": (
                f"🛑 BLOCKED BY DATA-QUERY SANDBOX (line {violation.line}): "
                f"{violation.reason}\n"
                f"Offending construct: {violation.snippet}\n"
                "This sandbox only permits pandas/numpy/matplotlib/openpyxl/"
                "python-docx/python-pptx/sqlalchemy and pure stdlib data helpers. "
                "No subprocess, no os.system, no network, no eval/exec, no imports "
                "outside the approved list."
            ),
            "output": "",
        }

    # ── LAYER 0 (OPTIONAL): operator authorization ──
    # The strict static + runtime sandbox is the authoritative guarantee: source
    # that survives `validate_source(profile="data_query")` AND the runtime
    # `SandboxContext` can only touch approved data-analysis libraries and the
    # workspace perimeter. Human authorization is therefore an *opt-in* UX layer:
    # we only prompt when the host has registered a confirm_handler. Headless
    # environments (CI, servers, notebooks) run without a prompt because the
    # sandbox itself is the control — not the operator.
    _handler_present = _has_registered_confirm_handler(env)
    if _handler_present:
        decision, reason = _confirm_data_query_execution(code, env=env)
        if decision not in ("allow", "always"):
            return {
                "success": False,
                "error": (
                    "🛑 BLOCKED BY OPERATOR: the data-query execution was not "
                    f"authorized ({reason or 'rejected'})."
                ),
                "output": "",
            }

    _saved_utf8_env = {}
    for _env_key in ("PYTHONIOENCODING", "PYTHONUTF8"):
        _saved_utf8_env[_env_key] = os.environ.get(_env_key)
        os.environ[_env_key] = "utf-8" if _env_key == "PYTHONIOENCODING" else "1"

    if code.endswith(".py") and Path(code).exists():
        filename = code
        code = Path(code).read_text(encoding="utf-8")
        ASCIIColors.info(f"[execute_python_data_query] Loaded code from file: {filename}")

    office_snapshot = _snapshot_office_files()
    if office_snapshot:
        ASCIIColors.info(f"[Office Guard] Snapshot of {len(office_snapshot)} document(s) taken.")

    # Prefer the host-injected workspace (parity with execute_python); fall
    # back to CWD. The sandbox boundary is exactly this path.
    workspace_root = Path.cwd().resolve()
    if env is not None:
        _ctx_ws = getattr(getattr(env, "tool_context", None), "workspace_path", None)
        if _ctx_ws:
            try:
                _ws = Path(_ctx_ws).resolve()
                if _ws.exists() and _ws.is_dir():
                    workspace_root = _ws
            except Exception:
                pass
    import base64

    _np, _pd, _plt = _lazy_import_libs()

    class _NoReconfigureStringIO(io.StringIO):
        """StringIO that silently ignores reconfigure() calls from user code."""
        def reconfigure(self, *args, **kwargs):
            pass

    # Defense-in-depth: install the runtime sandbox patch BEFORE exposing any
    # builtins to user code. User code only sees an explicitly reduced surface.
    safe_builtins = {
        # Essential pure operations
        "abs": abs, "all": all, "any": any, "bool": bool, "bytearray": bytearray,
        "bytes": bytes, "callable": callable, "chr": chr, "complex": complex,
        "dict": dict, "dir": dir, "divmod": divmod, "enumerate": enumerate,
        "filter": filter, "float": float, "format": format, "frozenset": frozenset,
        "getattr": getattr, "hasattr": hasattr, "hash": hash, "id": id,
        "int": int, "isinstance": isinstance, "issubclass": issubclass,
        "iter": iter, "len": len, "list": list, "map": map,
        "max": max, "min": min, "next": next, "object": object,
        "oct": oct, "ord": ord, "pow": pow, "range": range,
        "repr": repr, "reversed": reversed, "round": round, "set": set,
        "setattr": setattr, "slice": slice, "sorted": sorted, "str": str,
        "sum": sum, "tuple": tuple, "type": type, "zip": zip,
        # Exceptions
        "Exception": Exception, "ValueError": ValueError, "TypeError": TypeError,
        "KeyError": KeyError, "IndexError": IndexError, "AttributeError": AttributeError,
        "RuntimeError": RuntimeError, "StopIteration": StopIteration,
        "ZeroDivisionError": ZeroDivisionError, "FileNotFoundError": FileNotFoundError,
        "PermissionError": PermissionError, "IOError": OSError, "OSError": OSError,
        # Print only (no stdout hijack helpers)
        "print": print,
        # Import is installed LAST below, after the SandboxContext patches it.
        "__import__": None,
        "__build_class__": __build_class__,
    }

    local_vars = {
        "Path": Path,
        "pd": _pd,
        "np": _np,
        "plt": _plt,
        "__builtins__": safe_builtins,
    }

    uses_df = re.search(r'\bdf\b', code) is not None
    # Used ONLY for the persistence decision further down: if the user code
    # brings its own `df = pd.read_*(...)` load, we must NOT persist their
    # derived DataFrame back to the auto-loaded source file (that would
    # silently overwrite an unrelated CSV/XLSX). It does NOT gate auto-load.
    defines_own_df = re.search(
        r'\bdf\s*=\s*(?:pd|pandas|dq)\.read_', code
    ) is not None
    auto_loaded_df_file = None
    auto_loaded_sep = ","

    # Auto-load `df` from the first workspace *.csv / *.xlsx whenever user
    # code references `df` at all. Prior heuristics tried to guess whether the
    # code "already declares df" and only auto-load when it does not — every
    # variant was wrong on some legitimate pattern and produced a hard
    # `NameError: name 'df' is not defined` on line 1:
    #   - `\bdf\s*=\s*`         matched `df = df.sort_values(...)` (mutation,
    #                           needs the seeded value) AND `df['col'] = ...`
    #   - `df\s*=\s*pd\.read_`  missed aliased loads, `pd.DataFrame(...)`,
    #                           parquet/json/html readers, user helpers.
    # The SAFE and simple rule: if `df` appears in code and pandas is present,
    # seed it. A user who loads their own df on line 1 rebinds the name and
    # discards the seeded value — no observable effect. There is no pathology
    # where seeding "df" harms a legitimate caller, and every "skip" scenario
    # risks a NameError.
    if uses_df and _pd is not None:
        data_files = list(Path(".").glob("*.csv")) + list(Path(".").glob("*.xlsx"))
        if data_files:
            first_file = data_files[0]
            auto_loaded_df_file = first_file
            ASCIIColors.info(f"[execute_python_data_query] Auto-loading df from {first_file.name}")
            # NA POLICY — `keep_default_na=False, na_values=[""]`:
            # pandas' DEFAULT NA list remaps the literal strings 'NA', 'N/A',
            # 'NULL', 'None', 'NaN', 'NULL', 'nan', 'null', ... to NaN. In
            # practice this SILENTLY CORRUPTS real data: a North-America region
            # column written as `NA` becomes NaN, and `df.groupby('region')`
            # then drops that group entirely (observed: 3 regions → 2 after
            # filter+groupby). The tool auto-loads on the user's behalf, so it
            # must NOT reinterpret their data. The only string that
            # legitimately means "missing" in a CSV/Excel sheet is the EMPTY
            # cell — that is re-added via `na_values=[""]` so `.fillna(0)`
            # workflows keep working. Explicit user code that calls
            # `pd.read_csv(...)` itself is NOT affected (they own their NA
            # policy end-to-end).
            na_kwargs = {"keep_default_na": False, "na_values": [""]}
            try:
                if first_file.suffix.lower() == ".csv":
                    first_line = first_file.read_text(encoding="utf-8", errors="ignore").splitlines()[0] if first_file.stat().st_size > 0 else ""
                    auto_loaded_sep = ";" if ";" in first_line else ","
                    local_vars["df"] = _pd.read_csv(
                        first_file,
                        sep=auto_loaded_sep,
                        encoding="utf-8-sig",
                        **na_kwargs,
                    )
                elif first_file.suffix.lower() in (".xlsx", ".xls"):
                    local_vars["df"] = _pd.read_excel(first_file, **na_kwargs)
            except Exception as load_err:
                ASCIIColors.warning(f"[execute_python_data_query] Failed to auto-load df: {load_err}")
    elif uses_df and _pd is None:
        ASCIIColors.warning("[execute_python_data_query] Code references 'df' but pandas is unavailable. User must load data manually.")

    uses_conn = re.search(r'\bconn\b', code) is not None
    defines_conn = re.search(r'\bconn\s*=\s*', code) is not None
    auto_loaded_engine = None
    auto_loaded_conn_url: Optional[str] = None

    if uses_conn and not defines_conn:
        sqlconn_files = list(Path(".").glob("*.sqlconn"))
        if sqlconn_files:
            first_sqlconn = sqlconn_files[0]
            ASCIIColors.info(f"[execute_python_data_query] Auto-loading conn from {first_sqlconn.name}")
            try:
                from sqlalchemy import create_engine
                conn_info = json.loads(first_sqlconn.read_text(encoding="utf-8"))
                dialect = conn_info.get("dialect", "sqlite").lower()
                connection_url = conn_info.get("url", "")
                if not connection_url:
                    if dialect == "sqlite":
                        db_path = conn_info.get('database', '')
                        db_path = db_path.replace("\\", "/")
                        connection_url = f"sqlite:///{db_path}"
                    else:
                        host = conn_info.get("host", "localhost")
                        port = conn_info.get("port", "")
                        username = conn_info.get("username", "")
                        password = conn_info.get("password", "")
                        database = conn_info.get("database", "")
                        port_str = f":{port}" if port else ""
                        if dialect == "mysql":
                            connection_url = f"mysql+pymysql://{username}:{password}@{host}{port_str}/{database}"
                        elif dialect == "postgresql":
                            connection_url = f"postgresql+psycopg2://{username}:{password}@{host}{port_str}/{database}"

                # Fail-fast connectivity check in the parent. We do NOT detach
                # a raw DBAPI connection here: it would escape the pool, be
                # immune to `engine.dispose()`, and hold a Windows file lock on
                # the underlying SQLite file for the rest of the process — the
                # source of PermissionError[WinError 32] during teardown and
                # repeated runs. The child process (which actually executes the
                # user code) re-opens its own connection from the URL via the
                # trusted `conn_bootstrap` below, and dies with it.
                auto_loaded_engine = create_engine(connection_url)
                auto_loaded_conn_url = connection_url
            except Exception as load_err:
                ASCIIColors.warning(f"[execute_python_data_query] Failed to auto-load conn: {load_err}")

    # ── PROCESS ISOLATION: run user code in a sandboxed child ──
    # The parent process state is NEVER patched. All sandbox behavior — the
    # filtered importer, path guards, blocked builtins — lives inside the child
    # and dies with it. This is the strongest guarantee the sandbox can make:
    # no state leaks between tool calls, no cascade risk, no module-load-order
    # hazard.
    ASCIIColors.info(f"⚡ Executing Python code in isolated sandbox child (CWD: {os.getcwd()})")

    # Seed the child's local namespace with the parent-side auto-loaded df and
    # the guaranteed-available libraries. The child cannot see parent objects,
    # so we ship df as a pickled payload via seed_locals — the child unpickles
    # it into its own namespace under the name "df".
    child_seed: Dict[str, Any] = {}
    df_present_at_start = "df" in local_vars
    # Persist ONLY when the seeded auto-loaded df is the one the user operated
    # on. If the user code starts with `df = pd.read_*(...)`, that's THEIR df —
    # writing it back to the auto-loaded source would corrupt an unrelated file.
    persist_df = (auto_loaded_df_file is not None) and (not defines_own_df)
    persist_df_target = auto_loaded_df_file

    # Modules MUST NOT go through the pickle seed transport: pickling a module
    # stores it "by reference" (module_name + qualname), and unpickling in the
    # child re-imports it through the stdlib. For extension modules (numpy's
    # `_multiarray_umath`, pandas' C extensions, matplotlib's compiled backend)
    # that round-trip is fragile — it either silently drops the binding
    # (NameError: name 'pd' is not defined) or, worse, crashes the child mid-
    # import on Windows (exit code 0xFFFFFFFF / ACCESS_VIOLATION). The honest
    # contract is: modules are IMPORTED by the child from its own interpreter,
    # before the sandbox is entered, at the exact module path the parent
    # succeeded with. Only data VALUES (the DataFrame) travel via pickle.
    #
    # `seed_imports` is that declarative map: {alias_in_namespace: module_path}.
    # The kernel resolves it in the child with a plain `__import__` — no
    # pickle, no module identity games — which is deterministic on every
    # platform.
    seed_imports: Dict[str, str] = {}
    if local_vars.get("pd") is not None:
        seed_imports["pd"] = "pandas"
    if local_vars.get("np") is not None:
        seed_imports["np"] = "numpy"
    if local_vars.get("plt") is not None:
        seed_imports["plt"] = "matplotlib.pyplot"
    if "df" in local_vars:
        child_seed["df"] = local_vars["df"]

    # Raw DBAPI connections cannot be pickled across process boundaries.
    # Ship the connection URL (picklable string) and let the child re-open its
    # own connection. The bootstrap is trusted tool code, not user input, so it
    # is injected AFTER static validation. Line numbers stay aligned because
    # the SAME `exec_source` is used for traceback annotation further down.
    exec_source = code
    if auto_loaded_conn_url is not None:
        conn_bootstrap = (
            "from sqlalchemy import create_engine as _lollms_ce\n"
            f"_lollms_conn_url = {auto_loaded_conn_url!r}\n"
            "conn = _lollms_ce(_lollms_conn_url).raw_connection()"
        )
        exec_source = conn_bootstrap + "\n" + code

    # ── Timeout policy: operator-prompted, extended budget ──
    # The child runs up to `_DEFAULT_DATA_QUERY_TIMEOUT_SECONDS` (1 hour). On
    # expiry, if this call has a confirmation handler (the standard operator
    # channel), the operator is asked "keep waiting or stop?". Without a
    # handler (headless/CI) the child is terminated — the strict sandbox is
    # the control and there is no human to consent to a longer wait.
    def _on_dq_timeout(elapsed: float) -> str:
        if not _has_registered_confirm_handler(env):
            return "stop"
        decision, _reason = _confirm_data_query_execution(
            f"[timeout after {elapsed:.0f}s] keep waiting on data-query child?",
            env=env,
        )
        return "continue" if decision in ("allow", "always") else "stop"

    envelope = run_in_sandboxed_child(
        source=exec_source,
        workspace_root=workspace_root,
        profile="data_query",
        script_label="<execute_python_data_query>",
        argv=["<execute_python_data_query>"],
        seed_locals=child_seed,
        seed_imports=seed_imports,
        persist_df_name="df" if persist_df else None,
        hard_timeout=_DEFAULT_DATA_QUERY_TIMEOUT_SECONDS,
        timeout_decision_cb=_on_dq_timeout,
    )

    # Restore the parent-side UTF-8 env (the child had its own copies).
    for _env_key, _saved_val in _saved_utf8_env.items():
        if _saved_val is None:
            os.environ.pop(_env_key, None)
        else:
            os.environ[_env_key] = _saved_val

    if auto_loaded_engine is not None:
        try:
            auto_loaded_engine.dispose()
        except Exception:
            pass

    raw_output = envelope.get("stdout", "") or ""
    raw_stderr = envelope.get("stderr", "") or ""
    child_traceback = envelope.get("traceback", "") or ""
    error_type = envelope.get("error_type", "") or ""

    # ── Child reported an error: shape it like before, run Office rollback ──
    if not envelope.get("success"):
        if envelope.get("sandbox_violation"):
            rollback_failure = _validate_and_maybe_rollback(office_snapshot, raw_output)
            annotated_traceback = (
                f"SandboxViolation: {child_traceback.strip()}\n"
                f"(This operation is not permitted in the strict data-query sandbox.)"
            )
            if rollback_failure is not None:
                annotated_traceback += (
                    f"\n[Office Guard] {OFFICE_GUARD_FAILURE_CODE}: corrupted documents were rolled back "
                    f"to their pre-execution state. {rollback_failure['output']}"
                )
            return {
                "success": False,
                "error": f"🛑 SANDBOX BLOCK: {annotated_traceback}",
                "output": raw_output,
            }
        rollback_failure = _validate_and_maybe_rollback(office_snapshot, raw_output)
        annotated_traceback = _annotate_traceback(child_traceback, exec_source)
        # One compact console line only — the traceback belongs in the result
        # `error` field handed back to the agent, not in the user's stream.
        _last_line = next(
            (ln.strip() for ln in reversed(child_traceback.splitlines()) if ln.strip()),
            "unknown error",
        )
        ASCIIColors.error(f"❌ Execution Failed: {_last_line[:200]}")
        if rollback_failure is not None:
            annotated_traceback += (
                f"\n[Office Guard] {OFFICE_GUARD_FAILURE_CODE}: corrupted documents were rolled back "
                f"to their pre-execution state. {rollback_failure['output']}"
            )
        return {
            "success": False,
            "error": f"Execution Error:\n{annotated_traceback}",
            "output": raw_output,
        }

    # ── Success path: parent-side post-execution processing ──
    guard_failure = _validate_and_maybe_rollback(office_snapshot, raw_output)
    if guard_failure is not None:
        return guard_failure

    # Rehydrate the child's df (if user modified it) for parent-side persistence.
    df_from_child = None
    if envelope.get("df_pickle") and _pd is not None:
        try:
            import pickle as _pickle
            df_from_child = _pickle.loads(envelope["df_pickle"])
        except Exception as reload_err:
            ASCIIColors.warning(f"[execute_python_data_query] Failed to rehydrate df from child: {reload_err}")

    if persist_df_target and df_from_child is not None and isinstance(df_from_child, _pd.DataFrame):
        try:
            ASCIIColors.info(f"[execute_python_data_query] Persisting modified df back to {persist_df_target.name}")
            if persist_df_target.suffix.lower() == ".csv":
                df_from_child.to_csv(persist_df_target, sep=auto_loaded_sep, index=False, encoding="utf-8-sig")
            elif persist_df_target.suffix.lower() in (".xlsx", ".xls"):
                df_from_child.to_excel(persist_df_target, index=False)

            if persist_df_target.suffix.lower() in (".xlsx", ".xls"):
                df_ok, df_reason = _validate_office_file(persist_df_target)
                if not df_ok:
                    resolved_df_path = persist_df_target.resolve()
                    if resolved_df_path in office_snapshot:
                        persist_df_target.write_bytes(office_snapshot[resolved_df_path])
                        restoration_note = "Restored from pre-execution in-memory snapshot."
                    else:
                        persist_df_target.unlink(missing_ok=True)
                        restoration_note = "New file deleted (no previous version to restore)."
                    ASCIIColors.error(
                        f"[Office Guard] df persistence produced an invalid spreadsheet ({df_reason}) — rolled back."
                    )
                    return _build_office_guard_failure(
                        persist_df_target.name, df_reason, restoration_note, raw_output
                    )

            if disc and hasattr(disc, "artefacts"):
                art_title = persist_df_target.name
                existing_art = disc.artefacts.get(art_title)
                if not existing_art and persist_df_target.stem != persist_df_target.name:
                    existing_art = disc.artefacts.get(persist_df_target.stem)
                    if existing_art:
                        art_title = persist_df_target.stem

                if existing_art:
                    disc.artefacts.update(
                        title=art_title,
                        new_content=df_from_child.to_csv(
                            index=False,
                            sep=auto_loaded_sep if persist_df_target.suffix.lower() == ".csv" else ",",
                        ),
                        bump_version=True,
                        active=True,
                    )
                    disc.commit()
        except Exception as save_err:
            ASCIIColors.warning(f"[execute_python_data_query] Failed to persist df: {save_err}")

    # Rehydrate plot figures — the child captured them as PNG bytes. The parent
    # writes them to the workspace and syncs artefacts; no matplotlib state
    # cross-process.
    figures = envelope.get("figures") or []
    if figures:
        ASCIIColors.success(f"[Sandbox] Intercepted {len(figures)} generated plot figure(s)!")
        for png_bytes in figures:
            plot_b64 = base64.b64encode(png_bytes).decode("utf-8")
            plot_filename = f"custom_analysis_plot_{uuid.uuid4().hex[:6]}.png"
            plot_path = Path(".") / plot_filename
            try:
                plot_path.write_bytes(png_bytes)
            except Exception as write_err:
                ASCIIColors.warning(f"[execute_python_data_query] Failed to write plot {plot_filename}: {write_err}")
                continue

            if disc and hasattr(disc, "artefacts"):
                try:
                    art_title = plot_filename
                    comp_title = f"{art_title}::images"
                    existing_comp = disc.artefacts.get(comp_title)

                    if existing_comp:
                        existing_imgs = existing_comp.get("images", [])
                        existing_mtypes = existing_comp.get("image_media_types", [])
                        existing_imgs.append(plot_b64)
                        existing_mtypes.append("image/png")
                        disc.artefacts.update(
                            title=comp_title,
                            new_images=existing_imgs,
                            new_image_media_types=existing_mtypes,
                            active=True,
                        )
                    else:
                        disc.artefacts.add(
                            title=art_title,
                            artefact_type="image",
                            content=f"![{art_title}]({art_title})",
                            images=[plot_b64],
                            image_media_types=["image/png"],
                            active=True,
                            file_ext=".png",
                        )
                    disc.commit()
                    ASCIIColors.info(f"[execute_python_data_query] Synced plot '{art_title}' to artefact system.")
                except Exception as sync_err:
                    ASCIIColors.warning(f"[execute_python_data_query] Failed to sync plot to artefact system: {sync_err}")

    out_str = raw_output
    if not out_str.strip():
        out_str = "Code executed successfully (no stdout prints)."

    # Preserve host-path opacity: the LLM must only ever see the workspace
    # root represented as '.', never absolute paths under the operator's profile.
    out_str = _sanitize_host_paths(out_str, workspace_root)

    return {
        "success": True,
        "output": out_str,
    }