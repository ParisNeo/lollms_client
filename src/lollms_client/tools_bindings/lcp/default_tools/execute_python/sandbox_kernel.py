"""
sandbox_kernel.py

Shared defense-in-depth sandbox for LCP Python execution tools.

Provides two complementary engines:

1. `validate_source(source, profile)` — AST-based static analysis. Rejects code
   BEFORE any byte is executed if it imports or calls a forbidden symbol.
   Two profiles exist:
     - "data_query": strict allowlist (pandas/numpy/matplotlib/office/sqlalchemy).
     - "standard":   denylist-based (blocks the dangerous surface only).

2. `SandboxContext(...)` — a `with`-scoped runtime patcher. During `exec()` it:
     - installs a filtered `builtins.__import__`,
     - patches `importlib.import_module` / `reload`,
     - blocks `eval` / `exec` / `compile` / `__import__` / `getattr` escape chains
       when the profile requires it,
     - wraps `open`, `io.open`, pathlib mutations, and `os.*` path ops so any
       path resolving outside the workspace root raises `PermissionError`,
     - blocks `os.system/popen/spawn*/exec*/remove/unlink/rmdir/rename/replace/
       chmod/chown/mkdir/makedirs/symlink/kill/killpg/putenv/setenv/unsetenv`,
     - blocks `shutil.rmtree/move/copy*`,
     - blocks `subprocess.*`, `socket.socket.connect*`, `socket.create_connection`,
       `socket.getaddrinfo`, `urllib.request.urlopen`, `http.client.HTTP*`,
     - blocks `ctypes` entirely (both import and `CDLL`).

Every patch is restored on exit — even if user code raises.

behavior on block:
- AST layer  → returns a `SandboxViolation` the caller turns into a tool error.
- Runtime     → raises `SandboxPermissionError` (subclass of PermissionError) so
                user code can catch and continue.

Operator consent for external paths:
-------------------------------
The path guard permits reads/writes ONLY under `workspace_root` (plus the
sandbox cache and the interpreter's own install tree). When the operator
authorizes the `filesystem` risk category at a `execute_python` prompt, the
calling module publishes the consented roots via `set_extra_read_roots(...)`
and `set_extra_write_roots(...)`. Both are process-wide, mirrored on `sys`,
and rehydrated on every child import so the spawned sandbox child sees the
same consent. This is what turns the operator's "always" into an actually
working action (venv probing, site-packages listing) instead of a silent
runtime block with no prompt.

This module is stateful only during `SandboxContext.__enter__/__exit__`; it holds
no cross-request state and is safe under recursive / nested use because each
context snapshots the originals for its lifetime and restores them symmetrically.
"""

from __future__ import annotations

import ast
import builtins
import io
import os
import re
import sys
import shutil
import socket
import importlib
import subprocess
import glob
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable, Dict, Iterable, List, Optional, Tuple


# ──────────────────────────────────────────────────────────────────────────────
# True (unpatched) builtins captured at module import time.
#
# Tool plumbers need compile/exec to actually run user code inside the sandbox.
# Reading them from `builtins.compile` / `builtins.exec` at call time is
# fragile: if ANY prior SandboxContext leaked (e.g. due to a mid-install
# failure on exotic platforms) the module-level name resolves to our blocking
# stub. These module-level constants are the single source of truth and are
# guaranteed to be the real builtins — immune to any leak, any prior test.
# ──────────────────────────────────────────────────────────────────────────────
_BLOCKED_STUB_MARKER = "__lollms_blocked_builtin__"


def _make_block_stub():
    """Factory so the marker attribute can be attached to a fresh function.

    The marker is how `_capture_true_builtins()` recognizes its OWN block stub
    when re-entering module import under an active `SandboxContext`. Without
    this marker, the module-load-order corruption bug (importing
    `sandbox_kernel` for the FIRST time inside a live sandbox) would silently
    capture the block stub as the "true exec", and every subsequent data-query
    tool call would fail with "dynamic code execution is forbidden" — the
    exact regression observed in test_agent_cognitive_decisions."""
    def _blocked_builtin(*args, **kwargs):
        raise SandboxPermissionError(
            "🛑 BLOCKED BY SANDBOX: dynamic code execution "
            "(eval/exec/compile) is forbidden."
        )
    setattr(_blocked_builtin, _BLOCKED_STUB_MARKER, True)
    return _blocked_builtin


def _is_block_stub(fn: Any) -> bool:
    """True if `fn` is one of our own block stubs (not a real builtin)."""
    return bool(fn is not None and getattr(fn, _BLOCKED_STUB_MARKER, False))


def _recover_true_builtin(name: str) -> Any:
    """Obtains a genuine `compile`/`exec`/`eval` even if `builtins.<name>` is
    currently the block stub.

    Strategy (each step validated by `_is_block_stub`):
      1. Frozen sentinel `builtins.__lollms_true_<name>__` — validated.
      2. Snapshot leaked on the sentinel tuple — validated.
      3. Recover from a fresh dict/instance builtin source via `type.__dict__`
         lookups on known holders (`__builtins__` may be a module OR a dict).
      4. Last resort: `builtins.__dict__[name]` — will still be a real builtin
         if all sandbox instances have been correctly torn down.
    """
    sentinel_attr = f"__lollms_true_{name}__"
    candidate = getattr(builtins, sentinel_attr, None)
    # CRITICAL: `_is_block_stub(None)` is False, so a bare `not _is_block_stub(...)`
    # check would return None as if it were genuine. Guard explicitly on None.
    if candidate is not None and not _is_block_stub(candidate):
        return candidate
    # Sentinel is itself corrupted (module was first imported under a live
    # sandbox without the sentinel yet set). Try to reach the real builtin.
    holder_dict = builtins.__dict__
    dict_candidate = holder_dict.get(name)
    if dict_candidate is not None and not _is_block_stub(dict_candidate):
        return dict_candidate
    # Last-resort recovery from the frozen import bootstrap. When this module is
    # imported for the VERY FIRST time inside a live sandbox (the multiprocessing
    # `spawn` child re-import path), the sentinel was never written and
    # `builtins.__dict__[name]` is the block stub — the frozen bootstrap still
    # holds the genuine `compile`/`exec`/`eval` targets.
    try:
        import _frozen_importlib  # noqa: F401 (ensures the builtins module is fully loaded)
        frozen_builtins = __import__("builtins", fromlist=[name])
        frozen_candidate = getattr(frozen_builtins, name, None)
        if frozen_candidate is not None and not _is_block_stub(frozen_candidate):
            return frozen_candidate
    except Exception:
        pass
    # Nothing genuine available — raise so callers see a clear failure rather
    # than silently calling the block stub (or, worse, calling `None`).
    raise SandboxPermissionError(
        f"Sandbox kernel lost the true builtin '{name}' — a prior sandbox "
        "context likely leaked. This indicates a bug; refusing to run user "
        "code with a corrupted exec harness."
    )


# Process-wide, session-stable snapshot of the REAL builtins. This tuple MUST
# be captured exactly once, before any `SandboxContext` can possibly be active.
# Because `sandbox_kernel` is imported by `execute_python` / `execute_python_data_query`
# at process startup, that "first import" always happens outside any sandbox.
#
# The snapshot lives on `sys` (module reloads cannot clear it) with per-slot
# `_is_block_stub` validation so a leaked block stub can never be cached here.
_SYS_TRUE_BUILTINS_ATTR = "__lollms_true_builtins__"


def _store_true_builtins_in_sys(tc: Any, te: Any, tv: Any) -> None:
    """Persists the true builtins on `sys` so re-imports cannot lose them.

    CRITICAL: NEVER overwrite an existing *valid* cache, and NEVER store a
    tuple containing a None slot — a None slot would later be read back by
    `_load_true_builtins_from_sys` as a genuine builtin and crash the child
    worker with `'NoneType' object is not callable`.
    """
    if tc is None or te is None or tv is None:
        return  # partial snapshot is worthless; keep whatever real cache exists
    try:
        existing = getattr(sys, _SYS_TRUE_BUILTINS_ATTR, None)
        if isinstance(existing, tuple) and len(existing) == 3:
            etc, ete, etv = existing
            if (etc is not None and ete is not None and etv is not None
                    and not _is_block_stub(etc) and not _is_block_stub(ete)
                    and not _is_block_stub(etv)):
                return  # first-genuine snapshot wins; never downgrade it
        setattr(sys, _SYS_TRUE_BUILTINS_ATTR, (tc, te, tv))
    except Exception:
        pass


def _load_true_builtins_from_sys() -> Tuple[Any, Any, Any]:
    """Returns the sys-cached true builtins, or (None, None, None) if absent.

    A cache entry is only valid when ALL three slots are genuine (non-None and
    not block stubs). Rejecting a partial/None-poisoned tuple here is what keeps
    `_capture_true_builtins()` from ever handing a `None` exec to the child.
    """
    cached = getattr(sys, _SYS_TRUE_BUILTINS_ATTR, None)
    if isinstance(cached, tuple) and len(cached) == 3:
        tc, te, tv = cached
        if (tc is not None and te is not None and tv is not None
                and not _is_block_stub(tc) and not _is_block_stub(te)
                and not _is_block_stub(tv)):
            return tc, te, tv
    return None, None, None


def _capture_true_builtins() -> Tuple[Any, Any, Any]:
    """Capture the real builtins; safe under any module-load-order scenario.

    Resolution order (each step validated by `_is_block_stub`):
      1. `sys.__lollms_true_builtins__` — written on the FIRST genuine import
         (guaranteed pre-sandbox since tools import the kernel at startup).
      2. Per-slot frozen sentinel `builtins.__lollms_true_<name>__`.
      3. `builtins.__dict__[name]` — genuine only if no sandbox is active.
      4. `_recover_true_builtin(name)` — last resort, raises if impossible.

    The single source of truth becomes the sys-cache: once populated it is
    never overwritten, so re-importing this module inside a live sandbox
    returns the cached genuine functions instead of raising.
    """
    # Fast path: sys-cache already populated (this is the normal case after
    # the very first process import).
    cached_tc, cached_te, cached_tv = _load_true_builtins_from_sys()
    if cached_tc is not None and cached_te is not None and cached_tv is not None:
        return cached_tc, cached_te, cached_tv

    def _resolve(name: str, sentinel_attr: str) -> Any:
        """Resolve one genuine builtin, guarding against None contamination.

        `_is_block_stub(None)` is False, so a naive `not _is_block_stub(x)`
        check would accept None as genuine. Every branch therefore requires an
        explicit `is not None` guard before returning.
        """
        sentinel = getattr(builtins, sentinel_attr, None)
        if sentinel is not None and not _is_block_stub(sentinel):
            return sentinel
        candidate = builtins.__dict__.get(name)
        if candidate is not None and not _is_block_stub(candidate):
            return candidate
        # Last resort: `_recover_true_builtin` raises if it cannot find a
        # genuine builtin, so this never returns None.
        return _recover_true_builtin(name)

    tc = _resolve("compile", "__lollms_true_compile__")
    te = _resolve("exec", "__lollms_true_exec__")
    tv = _resolve("eval", "__lollms_true_eval__")
    _store_true_builtins_in_sys(tc, te, tv)
    return tc, te, tv


def _recover_import_builtin() -> Any:
    """Returns a genuine `__import__` if `builtins.__import__` is currently a
    sandbox gated stub. Used narrowly by `run_in_sandboxed_child` to guarantee
    that `multiprocessing.spawn`'s pickle-by-reference import step succeeds.

    Never raises; returns None if no genuine importer can be located.
    """
    current = builtins.__dict__.get("__import__")
    if current is not None and not _is_block_stub(current) and not getattr(current, "__name__", "") == "_filtered_import":
        return current
    # Sentinels are not written for __import__ by design; recover from any
    # live `sys.modules` snapshot of a previous true importer if one exists.
    sentinel = getattr(builtins, "__lollms_true_import__", None)
    if sentinel is not None and not _is_block_stub(sentinel) and sentinel is not current:
        return sentinel
    # Last resort: rebuild from the frozen bootstrap that Python always has.
    try:
        import _frozen_importlib
        candidate = _frozen_importlib.__import__
        if not _is_block_stub(candidate):
            return candidate
    except Exception:
        pass
    import importlib as _importlib_mod
    candidate = importlib._bootstrap.__import__  # type: ignore[attr-defined]
    if not _is_block_stub(candidate):
        return candidate
    return None


TRUE_COMPILE, TRUE_EXEC, TRUE_EVAL = _capture_true_builtins()
# Publish frozen markers so ANY future import of this module (or a `_snapshot()`
# in a nested SandboxContext, or a restore after a leak) can recover the true
# builtins even if `builtins.exec`/`compile`/`eval` are currently stubs.
# Each sentinel write is validated: a block stub is NEVER frozen as a sentinel.
try:
    existing_tc = getattr(builtins, "__lollms_true_compile__", None)
    if existing_tc is None or _is_block_stub(existing_tc):
        builtins.__lollms_true_compile__ = TRUE_COMPILE  # type: ignore[attr-defined]
    existing_te = getattr(builtins, "__lollms_true_exec__", None)
    if existing_te is None or _is_block_stub(existing_te):
        builtins.__lollms_true_exec__ = TRUE_EXEC  # type: ignore[attr-defined]
    existing_tv = getattr(builtins, "__lollms_true_eval__", None)
    if existing_tv is None or _is_block_stub(existing_tv):
        builtins.__lollms_true_eval__ = TRUE_EVAL  # type: ignore[attr-defined]
except Exception:
    pass


# ──────────────────────────────────────────────────────────────────────────────
# Exceptions
# ──────────────────────────────────────────────────────────────────────────────

class SandboxPermissionError(PermissionError):
    """Raised at runtime when user code attempts a forbidden operation."""


@dataclass
class SandboxViolation:
    """A static-analysis rejection returned by `validate_source`.

    `requested_packages` is set (possibly to an empty list when the exact specs
    could not be recovered) when the violation is a GATEABLE pip-install
    request rather than an unconditional block. The tool layer recognises it,
    asks the operator, and — on approval only — performs the install through
    its trusted host path before re-running the code.
    """
    reason: str
    snippet: str
    line: int
    requested_packages: Optional[List[str]] = None


# ──────────────────────────────────────────────────────────────────────────────
# Symbol tables
# ──────────────────────────────────────────────────────────────────────────────

# --- Hard-forbidden in BOTH profiles ---
# These modules give direct host-process, network, or OS-escape primitives.
FORBIDDEN_MODULES: frozenset[str] = frozenset({
    "subprocess", "pty", "commands", "multiprocessing", "concurrent",
    "socket", "ssl", "requests", "urllib", "urllib2", "urllib3",
    "http", "httpx", "aiohttp", "ftplib", "smtplib", "telnetlib",
    "paramiko", "fabric", "cryptography", "cffi", "ctypes",
    "importlib", "imp", "pkgutil", "runpy", "zipimport",
    "webbrowser", "antigravity", "this",
    "psutil", "winreg", "win32api", "win32con", "win32com", "pythoncom",
    "signal", "resource",
})

# Modules that are FORBIDDEN in "standard" but PERMITTED in "authorized".
# The "authorized" profile is selected ONLY after the user explicitly approves
# a risky operation (via the confirm handler / TTY prompt) in "safe" mode, or
# under "full_access". It represents "the operator consented to this specific
# class of operation" — network access, subprocess spawning, package-manager
# helpers — while STILL blocking the primitives that can escape the sandbox
# entirely at the C level (ctypes, winreg, os.exec*, os.system).
#
# Rationale: a user who says "yes, ping google" has authorized *network I/O
# and process spawning*. They have NOT authorized "arbitrary host code
# execution via ctypes" or "escape the sandbox via os.exec*". The two sets are
# deliberately disjoint from `AUTHORIZED_STILL_FORBIDDEN_MODULES` below.
AUTHORIZED_MODULES: frozenset[str] = frozenset({
    "subprocess", "pty", "commands", "multiprocessing", "concurrent",
    "socket", "ssl", "requests", "urllib", "urllib2", "urllib3",
    "http", "httpx", "aiohttp", "ftplib", "smtplib", "telnetlib",
    "paramiko", "fabric", "psutil", "webbrowser",
    "importlib", "imp", "pkgutil", "runpy", "zipimport",
})

# Modules that remain FORBIDDEN even under the "authorized" profile. These
# primitives can escape the sandbox at the C level (ctypes), corrupt the host
# registry (winreg), or interact with OS signals/resources in ways that no
# user-consent gate can make safe. If a user genuinely needs these, they must
# use a different tool (system_shell, or a host script) — not execute_python.
AUTHORIZED_STILL_FORBIDDEN_MODULES: frozenset[str] = frozenset({
    "ctypes", "cffi", "cryptography",
    "winreg", "win32api", "win32con", "win32com", "pythoncom",
    "signal", "resource",
    "antigravity", "this",
})

# Modules explicitly allowed in the strict data-query profile.
DATA_QUERY_ALLOWED_MODULES: frozenset[str] = frozenset({
    # Analysis core
    "pandas", "numpy", "scipy", "sklearn", "statsmodels", "seaborn",
    # Plotting
    "matplotlib", "matplotlib.pyplot",
    # Office round-trip
    "openpyxl", "docx", "pptx", "xlrd", "xlsxwriter",
    # Databases (read/write local .db only enforced by path guard)
    "sqlalchemy", "sqlite3",
    # Pure stdlib helpers commonly used in data work
    "json", "csv", "math", "statistics", "datetime", "decimal",
    "fractions", "re", "itertools", "functools", "collections",
    "typing", "string", "textwrap", "base64", "hashlib",
    "pathlib", "io", "os", "uuid",
})

# `os` attributes safe to expose in the strict profile. Everything else blocked.
DATA_QUERY_SAFE_OS_ATTRS: frozenset[str] = frozenset({
    "path", "getcwd", "listdir", "sep", "linesep", "curdir", "pardir",
    "environ",  # read-only usage is normal; we still block mutation calls
})

# ──────────────────────────────────────────────────────────────────────────────
# Pip-install gating (package installation) — a *gateable* violation class.
#
# Package installation is a legitimate, recurring agent need ("install pandas",
# "add plotly", "pip install torch"), yet it is genuinely risky: it runs an
# external process, touches the network, and mutates the interpreter's
# site-packages. The previous behaviour folded it into the blanket
# `subprocess`/`os.system` block, so it was 100% refused with the same generic
# "process execution is forbidden" message and no operator prompt.
#
# The correct contract mirrors the rest of the sandbox's risk model: a
# structured, operator-gated violation. `_pip_install_packages(source)` returns
# the package specs when the source attempts a pip install, or None otherwise.
# It is a PROMPTING/ROUTING heuristic — NOT the runtime boundary: the parent
# tool asks the operator, then (only on approval) runs pip through its trusted
# host path OUTSIDE the sandboxed child. The static validators below convert a
# positive match into a `SandboxViolation` carrying `requested_packages`, which
# the tool layer recognises and gates instead of hard-refusing.
#
# Only the "standard"/"authorized" profiles (general execute_python) surface
# this gateable violation. The "data_query" profile is intentionally strict and
# keeps hard-blocking whatever its allowlist rejects.
# ──────────────────────────────────────────────────────────────────────────────

_PIP_MODULE_NAMES: frozenset[str] = frozenset({"pip", "pip3"})
# Shell-level pip-capable entry points a subprocess/os.system call may invoke.
_PIP_SHELL_TOKENS: frozenset[str] = frozenset({"pip", "pip3", "py", "python", "python3"})

# Package-spec safety: a pip requirement spec is `name[extra]==ver` etc. Reject
# anything with whitespace control, shell metacharacters, or path traversal — a
# gated install must never become a command-injection or file-write vector. The
# install always runs with a LIST argv (never `shell=True`), but validating the
# spec here keeps the contract explicit and auditable.
_PIP_SPEC_UNSAFE_RE = re.compile(r"[\s;&|`$<>\"'\\]|\.\.")


def _is_safe_pip_spec(spec: Any) -> bool:
    """True iff `spec` looks like a single, safe pip requirement token."""
    if not isinstance(spec, str):
        return False
    s = spec.strip()
    if not s or len(s) > 200:
        return False
    return _PIP_SPEC_UNSAFE_RE.search(s) is None


def _packages_from_pip_argv(argv: List[str]) -> Optional[List[str]]:
    """Returns the package specs from a pip argv list, or None when it is not an install.

    Recognises the canonical forms:
      [python, -m, pip, install, pkg ...] / [pip, install, pkg ...] /
      [pip3, install, -U, pkg ...]. Only `install` is a gated package operation;
    other pip subcommands (`list`, `show`, `--version`, `uninstall`) are NOT
    auto-gated here — they are handled by the normal process policy.
    """
    if not argv:
        return None
    tokens = [str(a) for a in argv if isinstance(a, (str, int, float))]
    if not tokens:
        return None
    lowered = [t.lower() for t in tokens]
    if "install" not in lowered:
        return None
    install_idx = lowered.index("install")
    has_pip_context = False
    for i, tok in enumerate(lowered):
        if tok in _PIP_MODULE_NAMES:
            has_pip_context = True
            break
        if tok in _PIP_SHELL_TOKENS and i + 2 < len(lowered) and lowered[i + 2] in _PIP_MODULE_NAMES:
            has_pip_context = True
            break
    if not has_pip_context:
        return None
    specs: List[str] = []
    for tok in tokens[install_idx + 1:]:
        if tok.startswith("-"):
            # Options (``-U``, ``--upgrade``, ``-q``) are dropped: the operator
            # authorises package NAMES, not pip flags. Requirements files
            # (``-r req.txt``) resolve to a local file the operator did not
            # review — refuse the gate rather than install unseen packages.
            if tok.lower() in ("-r", "--requirement", "-e", "--editable"):
                return None
            continue
        specs.append(tok)
    specs = [s for s in specs if _is_safe_pip_spec(s)]
    return specs or None


def _split_shell_command(command: str) -> List[str]:
    """Splits a shell command line into tokens without invoking a shell."""
    if not isinstance(command, str):
        return []
    return [tok for tok in re.split(r"\s+", command.strip()) if tok]


def _pip_install_packages(source: str) -> Optional[List[str]]:
    """Returns pip-install package specs the source requests, or None.

    Detects the realistic, statically-visible install surfaces:
      - ``subprocess.run/call/check_call/check_output/Popen([...pip...install...])``
      - ``os.system("pip install pkg")`` / ``os.popen("python -m pip install pkg")``
      - ``subprocess.run("pip install pkg", shell=True)``  (string command form)
      - ``__import__("pip")`` / ``importlib.import_module("pip")`` +
        subsequent ``pip``-API usage (``pip.main(...)`` / ``pip._internal``)

    Returns a de-duplicated, order-preserving list of safe package specs, or
    None when the source performs no pip install (or only an unsafe/unknown
    install we refuse to gate — requirements files, shell redirections).

    Never raises; a syntax error returns None (there is nothing to gate on
    source that cannot compile, and the runtime will surface the SyntaxError).
    """
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return None

    def _consume_argv_strings(node: Optional[ast.AST]) -> Optional[List[str]]:
        if node is None:
            return None
        # List/tuple literal of string constants: the canonical safe form.
        if isinstance(node, (ast.List, ast.Tuple)):
            values: List[str] = []
            for elt in node.elts:
                if isinstance(elt, ast.Constant) and isinstance(elt.value, str):
                    values.append(elt.value)
                elif isinstance(elt, ast.Constant) and isinstance(elt.value, (int, float)):
                    values.append(str(elt.value))
                elif isinstance(elt, ast.JoinedStr):
                    # f-string: resolve constant fragments, else refuse (unknown).
                    fragments: List[str] = []
                    for piece in elt.values:
                        if isinstance(piece, ast.Constant) and isinstance(piece.value, str):
                            fragments.append(piece.value)
                        else:
                            return None
                    values.append("".join(fragments))
                else:
                    return None
            return values
        # String literal command: split on whitespace (shell form).
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            return _split_shell_command(node.value)
        # Concatenation of literals is a common generated-code pattern.
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Add):
            left = _consume_argv_strings(node.left)
            right = _consume_argv_strings(node.right)
            if left is None or right is None:
                return None
            return left + right
        return None

    found_specs: List[str] = []
    pip_api_imported = False
    importlib_aliases: set = set()
    for node in ast.walk(tree):
        # Track import aliases so `import pip as p; p.main(...)` and
        # `import importlib as il; il.import_module("pip")` are recognised.
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0].lower()
                if root in _PIP_MODULE_NAMES:
                    pip_api_imported = True
                if root == "importlib" and alias.asname:
                    importlib_aliases.add(alias.asname)
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0].lower() in _PIP_MODULE_NAMES:
                pip_api_imported = True
        elif isinstance(node, ast.Call):
            func = node.func
            func_name = ""
            func_attr = ""
            if isinstance(func, ast.Attribute):
                func_attr = func.attr
                if isinstance(func.value, ast.Name):
                    func_name = func.value.id
            elif isinstance(func, ast.Name):
                func_name = func.id

            # Dynamic pip import: __import__("pip") / importlib.import_module("pip")
            if func_name == "__import__" and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    if arg0.value.split(".")[0].lower() in _PIP_MODULE_NAMES:
                        pip_api_imported = True
            if func_attr == "import_module" and node.args:
                arg0 = node.args[0]
                if isinstance(arg0, ast.Constant) and isinstance(arg0.value, str):
                    if arg0.value.split(".")[0].lower() in _PIP_MODULE_NAMES:
                        pip_api_imported = True

            # subprocess.<run|call|check_call|check_output|Popen>(...)
            if func_name in (subprocess.__name__, "__import__"):
                pass  # handled below by attribute branch
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                mod_name = func.value.id.lower()
                if mod_name in (subprocess.__name__, "verbose_subprocess"):
                    # Best-effort: accept the first positional arg OR the
                    # common keywords `args`/`command`.
                    argv_node: Optional[ast.AST] = None
                    if node.args:
                        argv_node = node.args[0]
                    for kw in node.keywords:
                        if kw.arg in ("args", "command", "cmd"):
                            argv_node = kw.value
                            break
                    argv = _consume_argv_strings(argv_node)
                    if argv:
                        specs = _packages_from_pip_argv(argv)
                        if specs:
                            found_specs.extend(specs)

            # os.system("...") / os.popen("...")
            if isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name):
                if func.value.id == "os" and func.attr in ("system", "popen", "startfile"):
                    if node.args:
                        argv = _consume_argv_strings(node.args[0])
                        if argv:
                            specs = _packages_from_pip_argv(argv)
                            if specs:
                                found_specs.extend(specs)

    # If pip was imported and used through its API, but we could not extract the
    # exact specs, do not invent packages — return an empty list so the caller
    # can still surface a gateable violation whose package set is unknown.
    if found_specs:
        seen: set = set()
        ordered: List[str] = []
        for spec in found_specs:
            if spec not in seen:
                seen.add(spec)
                ordered.append(spec)
        return ordered
    if pip_api_imported:
        return []
    return None

# Builtins that escape the AST sandbox if exposed to user code.
DANGEROUS_BUILTINS: frozenset[str] = frozenset({
    "eval", "exec", "compile", "__import__", "input", "breakpoint",
    "help", "exit", "quit",
})

# `os` attributes that provide a PROCESS-LEVEL escape surface. These are hard-
# blocked at the AST layer in EVERY profile — no path containment can make them
# safe, since they hand control to the host OS process table directly.
#
# Keep this set TIGHT. Only primitives whose ONLY meaningful purpose is to
# escape the sandbox live here. Ordinary filesystem mutation is covered by
# `MUTATING_OS_ATTRS` below — those are PATH-BOUNDED and runtime-guarded, so
# blocking them at AST time was the source of the "refuses to create a folder
# inside the workspace" bug.
PROCESS_ESCAPE_OS_ATTRS: frozenset[str] = frozenset({
    "system", "popen", "spawnl", "spawnle", "spawnlp", "spawnlpe",
    "spawnv", "spawnve", "spawnvp", "spawnvpe",
    "execl", "execle", "execlp", "execlpe", "execv", "execve", "execvp", "execvpe",
    "kill", "killpg", "setsid", "fork", "forkpty",
    "startfile", "abort",
})

# Columns of `os` that spawn an EXTERNAL PROCESS. Under `authorized` — i.e.
# AFTER the operator explicitly approved `process_execution` — these are
# permitted, because they are the exact same class of operation the profile
# already allows via `subprocess`. Blocking them here while permitting
# `subprocess` was the source of the PySpice failure: PySpice shells out to the
# `ngspice` binary through `os.popen`/`os.system`, so a "process execution"
# grant that only unlocked `subprocess` still left PySpice dead ("BLOCKED BY
# SANDBOX: this OS operation is not permitted"). These are SPAWN primitives,
# not ESCAPE primitives.
AUTHORIZED_PERMITTED_PROCESS_OS_ATTRS: frozenset[str] = frozenset({
    "system", "popen",
    "spawnl", "spawnle", "spawnlp", "spawnlpe",
    "spawnv", "spawnve", "spawnvp", "spawnvpe",
    "execl", "execle", "execlp", "execlpe",
    "execv", "execve", "execvp", "execvpe",
    "startfile",
})

# The process-escape columns that STAY blocked even under `authorized` — these
# manipulate the CURRENT process / signals rather than spawning a child, so no
# consent can make them safe inside the parent sandbox. `os.system`/`popen`/
# `spawn*`/`exec*` are deliberately EXCLUDED (they belong to
# AUTHORIZED_PERMITTED_PROCESS_OS_ATTRS above).
AUTHORIZED_STILL_FORBIDDEN_OS_ATTRS: frozenset[str] = (
    PROCESS_ESCAPE_OS_ATTRS - AUTHORIZED_PERMITTED_PROCESS_OS_ATTRS
)

# `os` attributes that MUTATE the filesystem within a bounded path. These are
# SAFE inside the workspace because the runtime `SandboxContext` wraps them
# (`_bounded_makedirs`, `_bounded_remove`, `_bounded_rename`, ...) and calls
# `_resolve_within(root, target)` on EVERY path argument. The AST layer MUST
# NOT pre-reject them: doing so was the exact bug where `os.makedirs(d)`
# (inside the workspace) was refused at compile time even though the runtime
# would have allowed it.
#
# Deletion-flavoured operations (`remove`, `unlink`, `rmdir`, `removedirs`)
# are further gated by the *deletion confirmation* prompt in `execute_python`
# — the AST lets them through, the runtime path-checks them, and the user is
# asked before the child executes (see `_classify_risk_categories` below).
MUTATING_OS_ATTRS: frozenset[str] = frozenset({
    "remove", "unlink", "rmdir", "removedirs",
    "rename", "renames", "replace",
    "chmod", "chown", "lchown",
    "symlink", "link", "mknod",
    "mkdir", "makedirs",
    "putenv", "unsetenv",
    "truncate",
})

# Backwards-compatible union: anything that used to be considered "dangerous".
# External code (tests, plugins) that imported the old name keeps seeing the
# full set — but the AST validators below now consult the two split sets so
# legitimate filesystem operations are permitted.
DANGEROUS_OS_ATTRS: frozenset[str] = (
    PROCESS_ESCAPE_OS_ATTRS | MUTATING_OS_ATTRS | frozenset({"open", "close", "walk"})
)

# Sub-attributes on shutil that mutate filesystem. ALL of these are path-bound
# (each takes explicit src/dst/target arguments that the runtime guard checks
# via `_bounded_shutil_*`). Like `MUTATING_OS_ATTRS`, the AST layer permits
# them; the RUNTIME layer is the boundary.
#
# `rmtree` and `unpack_archive` are additionally flagged as destructive by the
# deletion-confirmation classifier in `execute_python` (see
# `_DELETION_SIGNAL_PATTERNS`).
DANGEROUS_SHUTIL_ATTRS: frozenset[str] = frozenset({
    "rmtree", "move", "copy", "copy2", "copyfile", "copyfileobj",
    "copymode", "copystat", "copytree", "make_archive", "unpack_archive",
})

# shutil attributes that must STILL be AST-blocked — these spawn subprocesses
# internally (`shutil.which` is safe; `shutil.chown` reaches os.chown which
# the runtime path-guards). Nothing currently in this set — reserved for
# future hardening if a shutil path is ever found that bypasses the runtime
# guard.
FORBIDDEN_SHUTIL_ATTRS: frozenset[str] = frozenset()

# `pathlib.Path` methods that mutate the filesystem (path-guarded at runtime).
MUTATING_PATH_METHODS: frozenset[str] = frozenset({
    "write_text", "write_bytes", "open", "touch", "mkdir", "rmdir",
    "unlink", "rename", "replace", "chmod", "lchmod", "symlink_to",
    "hardlink_to", "link_to",
})

# Cache/temp env vars redirected into `<workspace>/.sandbox_cache/<subdir>` on
# SandboxContext enter and restored on exit. This is what allows legitimate
# library cache writes (matplotlib font cache, pandas/scikit-learn config,
# pip wheel cache, mkstemp() temp files) to succeed while keeping every write
# strictly inside the workspace perimeter — the correct sandbox boundary.
_SANDBOX_CACHE_ENV_MAP: Dict[str, str] = {
    "XDG_CACHE_HOME":      "xdg_cache",
    "XDG_CONFIG_HOME":     "xdg_config",
    "XDG_DATA_HOME":       "xdg_data",
    "MPLCONFIGDIR":        "matplotlib",
    "PIP_CACHE_DIR":       "pip",
    "HF_HOME":             "huggingface",
    "TORCH_HOME":          "torch",
    "KERAS_HOME":          "keras",
    "NUMBA_CACHE_DIR":     "numba",
    # NOTE: `PYTHONPYCACHEPREFIX` is deliberately NOT redirected.
    # Redirecting it into `<workspace>/.sandbox_cache/pycache/` forces the
    # interpreter — AND every subprocess the user code spawns — to cold-compile
    # every imported module from source on first use, because the sandbox
    # path has no reusable `.pyc` files. For import-heavy libraries (torch,
    # pandas, matplotlib) this creates thousands of pyc writes on every tool
    # call, floods the artefact-sync layer, and turns a 30-second import into a
    # 10-minute hang. The interpreter's own `__pycache__` locations are trusted
    # read/write roots (`_TRUSTED_READ_ROOTS` covers the install prefix), so
    # allowing normal pyc caching is both faster and equally sandboxed — the
    # sources cannot escape the read guard, and the pyc write lands in the
    # interpreter's own tree, which is already a trusted root.
    "TMPDIR":              "tmp",
    "TEMP":                "tmp",
    "TMP":                 "tmp",
}

# PERF: memoize sandbox-cache directories already confirmed to exist, keyed by
# the resolved workspace path. Without this, every tool call recreates 13
# subdirectories (13 × mkdir syscalls) — the source of the 600s regression.
_SANDBOX_CACHE_READY: set = set()

# Roots (outside the workspace) that the sandbox's path guard permits WRITES
# into. Populated by `SandboxContext._redirect_cache_env()` so that library
# caches (matplotlib fontlist, pip wheel cache, tempfile) can land in a real
# writable directory WITHOUT polluting the user's workspace. Cleared on
# `_restore_cache_env()` — the set only ever contains directories belonging to
# currently-active sandbox contexts.
#
# Why not use the workspace itself? The user's project tree must stay pristine:
# a visible `.sandbox_cache/` folder in the workspace is a UX bug (it shows up
# in file trees, gets committed, and the artefact-sync layer mistakes its
# matplotlib fontlist for a user artefact). Redirecting to a system temp dir
# keeps library caches functional and invisible.
_SANDBOX_WRITE_ROOTS: set = set()

# Operator-consented extra READ roots. Populated by `execute_python` when the
# operator answers "always" for the `filesystem` risk category, via the public
# `set_extra_read_roots(...)` API. Once set, the runtime path guard
# (`_resolve_within`) permits READS that resolve under any of these roots —
# the operator explicitly consented to host filesystem inspection (venv
# probing, site-packages listing, package-manager introspection).
#
# The set is process-wide so it survives the parent/child boundary and module
# reloads identically to the approved-category registry (which mirrors on
# `sys`). It is cleared by `set_extra_read_roots(frozenset())` or by the
# operator-side `_reset_approved_categories()` path.
#
# SECURITY: this widens only the READ surface. Writes remain governed by
# `_SANDBOX_WRITE_ROOTS` (which is scoped to the sandbox cache lifetime).
# Directory enumeration (scandir/listdir/glob) uses the read path, so an
# operator can enable "list site-packages" without thereby enabling
# "delete /etc/passwd".
_SANDBOX_EXTRA_READ_ROOTS: set = set()
_SANDBOX_EXTRA_WRITE_ROOTS: set = set()


def set_extra_read_roots(roots: "frozenset | set | tuple | list") -> None:
    """Publishes operator-consented READ roots outside the workspace.

    Called by `execute_python._sync_approved_path_roots()` when the operator
    answers "always" on a snippet whose risk category includes `filesystem`.
    Passing an empty collection revokes the consent (symmetric with
    `set_extra_write_roots`).

    The set is process-wide so the spawned sandbox child (which re-imports
    this module) sees it identically. The parent writes it BEFORE spawning
    the child (the child's own re-import will re-read `sys`-mirrored state if
    present; otherwise this set is the parent's authoritative source).
    """
    _SANDBOX_EXTRA_READ_ROOTS.clear()
    for r in roots or ():
        try:
            _SANDBOX_EXTRA_READ_ROOTS.add(str(Path(r).resolve()))
        except Exception:
            continue
    # Mirror to sys so a freshly-imported child module sees the same roots.
    try:
        setattr(sys, "__lollms_sandbox_extra_read_roots__",
                frozenset(_SANDBOX_EXTRA_READ_ROOTS))
    except Exception:
        pass


def set_extra_write_roots(roots: "frozenset | set | tuple | list") -> None:
    """Publishes operator-consented WRITE roots outside the workspace.

    Symmetric with `set_extra_read_roots`, and reserved for future tools that
    legitimately need to mutate an external directory (e.g. venv management).
    The current `filesystem` risk category grants reads only — `execute_python`
    calls this today with the same trusted roots as reads so that a `filesystem`
    approval does not immediately re-block on a write the operator clearly
    intends (e.g., "install torch into the venv" after approving filesystem).
    """
    _SANDBOX_EXTRA_WRITE_ROOTS.clear()
    for r in roots or ():
        try:
            _SANDBOX_EXTRA_WRITE_ROOTS.add(str(Path(r).resolve()))
        except Exception:
            continue
    try:
        setattr(sys, "__lollms_sandbox_extra_write_roots__",
                frozenset(_SANDBOX_EXTRA_WRITE_ROOTS))
    except Exception:
        pass


def _rehydrate_extra_roots_from_sys() -> None:
    """Restores extra roots from the sys mirror (child process bootstrap)."""
    for kind, target in (
        ("read", _SANDBOX_EXTRA_READ_ROOTS),
        ("write", _SANDBOX_EXTRA_WRITE_ROOTS),
    ):
        cached = getattr(sys, f"__lollms_sandbox_extra_{kind}_roots__", None)
        if isinstance(cached, frozenset):
            target.clear()
            target.update(cached)


# Immediately attempt rehydration: if a parent process published roots before
# spawning this child (via `set_extra_read_roots`), we see them now.
_rehydrate_extra_roots_from_sys()


def _get_approved_categories_from_sys() -> frozenset:
    """Returns the operator-approved risk categories leaked to this process.

    Mirrors `execute_python._get_approved_categories()`. The categories are
    published on `sys.__lollms_execute_python_approved_categories__` by the
    parent process, then transported through the spawn config (`sandbox_state`)
    so the child (a fresh process) can honour the operator's consent the same
    way the parent does.

    Only the `env` category changes RUNTIME behaviour today: it lifts the
    hard block on `os.putenv` / `os.unsetenv` / `os.environ[...]`. The
    `filesystem` widening is handled through the extra-roots API instead;
    every other category is prompt-only.
    """
    cached = getattr(sys, "__lollms_execute_python_approved_categories__", None)
    if isinstance(cached, frozenset):
        return cached
    if isinstance(cached, (set, list, tuple)):
        return frozenset(cached)
    return frozenset()


def _compute_sandbox_cache_root(workspace_root: Path) -> Path:
    """Returns the per-workspace sandbox cache directory: `<workspace>/.sandbox_cache/`.

    The sandbox cache MUST live inside the workspace perimeter so that the
    path guard's single invariant — "everything the sandbox writes is under
    `workspace_root`" — holds without needing to widen `_SANDBOX_WRITE_ROOTS`.
    This is what makes `tempfile.NamedTemporaryFile()` and every XDG/matplotlib/
    pip cache write land inside the workspace, allowing them to succeed while
    keeping the escape boundary strict.

    The caches remain invisible to user tooling via their well-known names
    (`.sandbox_cache/`, hidden on POSIX by the leading dot, and excluded from
    workspace-level scans by tooling that already filters dot-directories).

    IMPORTANT for callers doing artefact scanning: this directory is a
    TRANSIENT cache, not user content. Any "workspace artefacts" scanner
    MUST skip this directory AND everything beneath it (matplotlib fontlist,
    pip wheels, pyc fragments). The main `execute_python` tools already route
    captures to `logs/` (not here) for the same reason.
    """
    return Path(workspace_root).resolve() / ".sandbox_cache"


# Canonical directory name for the sandbox cache. Exported so artefact-sync
# callers can filter it: `if SANDBOX_CACHE_DIRNAME in Path(p).parts: continue`.
SANDBOX_CACHE_DIRNAME: str = ".sandbox_cache"


def _compute_trusted_read_roots() -> frozenset:
    """Directories whose contents may be READ by any frame without a path check.

    Library assets — `matplotlib/mpl-data/matplotlibrc`, `matplotlib` font
    `.ttf` files, `numpy` data files, `pandas` template data — live under the
    interpreter's installation tree. Blocking reads of those breaks
    `import matplotlib.pyplot` inside the sandbox (its rcParams load) and
    font loading during plotting, while providing no real safety: the user's
    home directory and arbitrary files remain fully sandboxed. The trusted
    read whitelist is what distinguishes "the interpreter's own installation"
    from "some file on the operator's disk".
    """
    roots: set = set()
    for attr in ("prefix", "base_prefix", "exec_prefix"):
        p = getattr(sys, attr, None)
        if p:
            try:
                roots.add(Path(p).resolve())
            except Exception:
                pass
    try:
        import sysconfig as _sysconfig
        for key in ("purelib", "platlib", "stdlib", "platstdlib"):
            try:
                p = _sysconfig.get_path(key)
                if p:
                    roots.add(Path(p).resolve())
            except Exception:
                pass
    except Exception:
        pass
    roots.update(_dependency_cache_read_roots())
    return frozenset(roots)


def _dependency_cache_read_roots() -> "set[Path]":
    """Well-known **read-only** package caches (cargo, pip, npm, go, nuget, maven).

    Reading these is the same class of operation as reading the interpreter's
    own installation: the agent inspects a third-party library's source to use
    it correctly. They are caches, never the operator's documents - writes are
    still blocked (only `allow_trusted_read` consults this set).
    """
    home = Path.home()
    candidates = [
        # Rust / Cargo
        home / ".cargo" / "registry",
        home / ".cargo" / "git",
        # Python / pip / uv
        home / ".cache" / "pip",
        home / ".cache" / "uv",
        home / "AppData" / "Local" / "pip" / "cache",
        home / "AppData" / "Local" / "uv" / "cache",
        # Node / npm / yarn / pnpm
        home / ".npm",
        home / ".cache" / "npm",
        home / "AppData" / "Local" / "npm-cache",
        home / "AppData" / "npm-cache",
        home / ".cache" / "yarn",
        home / ".pnpm-store",
        # Go module cache
        home / "go" / "pkg" / "mod",
        # .NET NuGet
        home / ".nuget" / "packages",
        # Java Maven / Gradle
        home / ".m2" / "repository",
        home / ".gradle" / "caches",
    ]
    roots: "set[Path]" = set()
    for candidate in candidates:
        try:
            if candidate.is_dir():
                roots.add(candidate.resolve())
        except Exception:
            pass
    return roots


_TRUSTED_READ_ROOTS: frozenset = _compute_trusted_read_roots()


def _is_read_only_open_mode(mode: Any) -> bool:
    """True iff `mode` is a pure read (`r`, `rb`, `rt`, ...) — no write/append/+."""
    if not isinstance(mode, str):
        return False
    m = mode.lower()
    if any(c in m for c in ("w", "a", "x", "+")):
        return False
    return "r" in m


_GLOB_MAGIC_CHARS: frozenset[str] = frozenset({"*", "?", "["})


def _glob_static_root(pattern: Any) -> str:
    """Returns the longest magic-free leading path prefix of a glob pattern.

    For ``'/etc/**/*.py'`` returns ``'/etc'``; for ``'data/*.csv'`` returns
    ``'data'``; for ``'*'`` returns ``'.'`` (the pattern enumerates the CWD,
    which the sandbox pins to the workspace root). This is exactly the
    directory ``glob`` will scan, so resolving it against the workspace root
    is the correct, minimal guard on the ``glob`` surface.

    Handles bytes patterns (decoded for path checking only) and Windows
    drives/roots via ``Path.parts`` — e.g. ``'C:\\\\Users\\\\x\\\\*'`` yields
    ``'C:\\\\Users\\\\x'``.
    """
    if isinstance(pattern, (bytes, bytearray)):
        try:
            text = bytes(pattern).decode("utf-8", "surrogateescape")
        except Exception:
            return "."
    else:
        try:
            text = os.fspath(pattern)
        except TypeError:
            return "."
        if isinstance(text, bytes):
            text = text.decode("utf-8", "surrogateescape")
    if not text:
        return "."
    static_parts: List[str] = []
    for part in Path(text).parts:
        if any(c in _GLOB_MAGIC_CHARS for c in part):
            break
        static_parts.append(part)
    if not static_parts:
        return "."
    return os.sep.join(static_parts) or "."


# ──────────────────────────────────────────────────────────────────────────────
# Layer A — AST static validation
# ──────────────────────────────────────────────────────────────────────────────

def _describe(node: ast.AST) -> str:
    try:
        return ast.unparse(node)  # py>=3.9
    except Exception:
        return node.__class__.__name__


def _module_allowed_in_data_query(module_name: str) -> bool:
    """True if `module_name` (dotted) starts with an allowed data-query root."""
    root = module_name.split(".")[0]
    return (
        root in DATA_QUERY_ALLOWED_MODULES
        or module_name in DATA_QUERY_ALLOWED_MODULES
    )


def _validate_data_query(tree: ast.AST) -> Optional[SandboxViolation]:
    """Strict allowlist profile: only data-analysis surface permitted."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                if not _module_allowed_in_data_query(alias.name):
                    return SandboxViolation(
                        reason=(
                            f"Import of '{alias.name}' is not permitted in the "
                            "data-query sandbox. Only data-analysis libraries "
                            "(pandas, numpy, matplotlib, openpyxl, python-docx, "
                            "python-pptx, sqlalchemy) and pure stdlib data helpers "
                            "are allowed."
                        ),
                        snippet=_describe(node),
                        line=getattr(node, "lineno", 0),
                    )
        elif isinstance(node, ast.ImportFrom):
            mod = node.module or ""
            if not mod:
                return SandboxViolation(
                    reason="Relative or empty-module imports are not permitted.",
                    snippet=_describe(node),
                    line=getattr(node, "lineno", 0),
                )
            if not _module_allowed_in_data_query(mod):
                return SandboxViolation(
                    reason=(
                        f"'from {mod} import ...' is not permitted in the "
                        "data-query sandbox. Use only the approved data-analysis "
                        "libraries."
                    ),
                    snippet=_describe(node),
                    line=getattr(node, "lineno", 0),
                )
            # Restrict `from os import ...` to safe attributes only.
            if mod.split(".")[0] == "os":
                for alias in node.names:
                    if alias.name not in DATA_QUERY_SAFE_OS_ATTRS:
                        return SandboxViolation(
                            reason=(
                                f"'from os import {alias.name}' is not permitted. "
                                "Only path-joining and read helpers are allowed in the "
                                "data-query sandbox."
                            ),
                            snippet=_describe(node),
                            line=getattr(node, "lineno", 0),
                        )
        elif isinstance(node, ast.Call):
            func = node.func
            # os.<dangerous_attr>(...)
            if isinstance(func, ast.Attribute):
                attr = func.attr
                target = func.value
                if isinstance(target, ast.Name) and target.id == "os":
                    # Process-escape surface remains forbidden (no path
                    # containment can make `os.system` safe). Filesystem
                    # MUTATIONS are permitted here; the strict runtime path
                    # guard (`_bounded_makedirs` / `_bounded_remove` / ...)
                    # rejects any target outside `workspace_root`, which is
                    # the real boundary. Blocking mutations at AST time was
                    # the "can't even make a folder" bug.
                    if attr in PROCESS_ESCAPE_OS_ATTRS:
                        return SandboxViolation(
                            reason=(
                                f"Call to 'os.{attr}' is not permitted in the "
                                "data-query sandbox."
                            ),
                            snippet=_describe(node),
                            line=getattr(node, "lineno", 0),
                        )
                if isinstance(target, ast.Name) and target.id == "shutil":
                    if attr in FORBIDDEN_SHUTIL_ATTRS:
                        return SandboxViolation(
                            reason=(
                                f"Call to 'shutil.{attr}' is not permitted in the "
                                "data-query sandbox."
                            ),
                            snippet=_describe(node),
                            line=getattr(node, "lineno", 0),
                        )
            # Bare dangerous builtin(…)
            if isinstance(func, ast.Name) and func.id in DANGEROUS_BUILTINS:
                return SandboxViolation(
                    reason=(
                        f"Call to builtin '{func.id}' is not permitted in the "
                        "data-query sandbox."
                    ),
                    snippet=_describe(node),
                    line=getattr(node, "lineno", 0),
                )
            # eval/exec/getattr chains via attribute access
            if isinstance(func, ast.Attribute) and func.attr in ("eval", "exec"):
                return SandboxViolation(
                    reason=f"Call to '.{func.attr}()' is not permitted.",
                    snippet=_describe(node),
                    line=getattr(node, "lineno", 0),
                )
    return None


def _validate_standard(tree: ast.AST) -> Optional[SandboxViolation]:
    """Denylist profile: block the dangerous surface only."""
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0].lower()
                if root in FORBIDDEN_MODULES:
                    return SandboxViolation(
                        reason=(
                            f"Import of '{alias.name}' is forbidden in the "
                            "sandboxed Python runtime."
                        ),
                        snippet=_describe(node),
                        line=getattr(node, "lineno", 0),
                    )
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0].lower()
            if mod in FORBIDDEN_MODULES:
                return SandboxViolation(
                    reason=(
                        f"'from {node.module} import ...' is forbidden in the "
                        "sandboxed Python runtime."
                    ),
                    snippet=_describe(node),
                    line=getattr(node, "lineno", 0),
                )
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute):
                attr = func.attr
                target = func.value
                if isinstance(target, ast.Name) and target.id == "os":
                    # Process-escape keeps AST rejection; filesystem mutations
                    # are PATH-BOUNDED at runtime and therefore permitted here.
                    # Rationale: `os.makedirs(d, exist_ok=True)` where `d` is
                    # inside the workspace is a completely legitimate operation
                    # for a coding agent. The runtime `_bounded_makedirs`
                    # rejects any `d` outside `workspace_root`. Blocking it at
                    # compile time (the previous behavior) produced the exact
                    # "🛑 BLOCKED BY SANDBOX (line 6): Call to 'os.makedirs' is
                    # forbidden in the sandbox" bug and made the sandbox
                    # unusable for ordinary work.
                    if attr in PROCESS_ESCAPE_OS_ATTRS:
                        return SandboxViolation(
                            reason=f"Call to 'os.{attr}' is forbidden in the sandbox.",
                            snippet=_describe(node),
                            line=getattr(node, "lineno", 0),
                        )
                if isinstance(target, ast.Name) and target.id == "shutil":
                    if attr in FORBIDDEN_SHUTIL_ATTRS:
                        return SandboxViolation(
                            reason=f"Call to 'shutil.{attr}' is forbidden in the sandbox.",
                            snippet=_describe(node),
                            line=getattr(node, "lineno", 0),
                        )
                if isinstance(target, ast.Name) and target.id == "__import__":
                    return SandboxViolation(
                        reason="Dynamic '__import__()' calls are forbidden.",
                        snippet=_describe(node),
                        line=getattr(node, "lineno", 0),
                    )
            if isinstance(func, ast.Name) and func.id in ("eval", "exec"):
                return SandboxViolation(
                    reason=f"Call to builtin '{func.id}' is forbidden in the sandbox.",
                    snippet=_describe(node),
                    line=getattr(node, "lineno", 0),
                )
    return None


def _validate_authorized(tree: ast.AST) -> Optional[SandboxViolation]:
    """Authorized profile: permit user-approved network/process primitives.

    This profile is selected ONLY after the user explicitly authorized a risky
    operation. It permits `subprocess`, `socket`, `urllib`, `requests`, etc. —
    the classes of operation the user consented to. It ALSO permits the
    process-SPAWN columns of `os` (`os.system`, `os.popen`, `os.spawn*`,
    `os.exec*`, `os.startfile`) because they are the same "process execution"
    class the operator approved — this is what unblocks libraries like PySpice
    that shell out to an external binary (`ngspice`). It STILL blocks:

      - `ctypes`, `winreg`, `win32*`, `signal`, `resource` — C-level sandbox
        escapes that consent cannot make safe.
      - The process-ESCAPE columns of `os` (`os.kill`, `os.killpg`,
        `os.fork`, `os.forkpty`, `os.setsid`, `os.abort`) — they act on the
        CURRENT process/signals, not on a child, so no consent makes them safe.
      - `eval` / `exec` / `compile` / `__import__` — dynamic code execution.
    """
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                root = alias.name.split(".")[0].lower()
                if root in AUTHORIZED_STILL_FORBIDDEN_MODULES:
                    return SandboxViolation(
                        reason=(
                            f"Import of '{alias.name}' is forbidden even under "
                            "user authorization — this primitive can escape the "
                            "sandbox at the native level. Use a dedicated tool "
                            "(e.g. system_shell) for legitimate host access."
                        ),
                        snippet=_describe(node),
                        line=getattr(node, "lineno", 0),
                    )
        elif isinstance(node, ast.ImportFrom):
            mod = (node.module or "").split(".")[0].lower()
            if mod in AUTHORIZED_STILL_FORBIDDEN_MODULES:
                return SandboxViolation(
                    reason=(
                        f"'from {node.module} import ...' is forbidden even under "
                        "user authorization — this primitive can escape the "
                        "sandbox at the native level."
                    ),
                    snippet=_describe(node),
                    line=getattr(node, "lineno", 0),
                )
        elif isinstance(node, ast.Call):
            func = node.func
            if isinstance(func, ast.Attribute):
                attr = func.attr
                target = func.value
                if isinstance(target, ast.Name) and target.id == "os":
                    # Under `authorized`, spawn/exec primitives (system, popen,
                    # spawn*, exec*, startfile) are PERMITTED — they are the
                    # same "process execution" class the operator already
                    # approved for `subprocess`, and libraries such as PySpice
                    # shell out to external binaries through `os.popen`/
                    # `os.system`. Only the true process-ESCAPE columns (kill,
                    # fork, setsid, ...) remain blocked.
                    if attr in AUTHORIZED_STILL_FORBIDDEN_OS_ATTRS:
                        return SandboxViolation(
                            reason=(
                                f"Call to 'os.{attr}' (process-escape primitive) "
                                "is forbidden even under user authorization. These "
                                "operate on the CURRENT process/signals and cannot "
                                "be made safe inside the sandbox."
                            ),
                            snippet=_describe(node),
                            line=getattr(node, "lineno", 0),
                        )
                if isinstance(target, ast.Name) and target.id == "shutil":
                    if attr in FORBIDDEN_SHUTIL_ATTRS:
                        return SandboxViolation(
                            reason=f"Call to 'shutil.{attr}' is forbidden in the sandbox.",
                            snippet=_describe(node),
                            line=getattr(node, "lineno", 0),
                        )
            if isinstance(func, ast.Name) and func.id in ("eval", "exec", "compile"):
                return SandboxViolation(
                    reason=f"Call to builtin '{func.id}' is forbidden in the sandbox.",
                    snippet=_describe(node),
                    line=getattr(node, "lineno", 0),
                )
    return None


def validate_source(source: str, profile: str) -> Optional[SandboxViolation]:
    """Parses `source` and returns a `SandboxViolation` if it fails the profile.

    Profiles:
      - "data_query": strict allowlist (pandas/numpy/matplotlib/office/sqlalchemy).
      - "standard":   denylist (blocks the dangerous surface only).
      - "authorized": denylist minus the user-approved surface (subprocess,
                      socket, urllib, requests, etc. are permitted; ctypes,
                      winreg, os.system/exec* remain blocked). Selected ONLY
                      after the user explicitly authorizes a risky operation.
    """
    # "full_access" = sandbox deactivated by the operator: no static validation.
    if profile == "full_access":
        return None
    if profile not in ("data_query", "standard", "authorized"):
        raise ValueError(f"Unknown sandbox profile: {profile!r}")
    try:
        tree = ast.parse(source)
    except SyntaxError:
        # Let the runtime raise the proper SyntaxError with traceback.
        return None
    if profile == "data_query":
        return _validate_data_query(tree)
    # ── Gateable pip-install: a structured, operator-gated violation ──
    # Run this BEFORE the denylist checks so an install surface is reported as
    # "gated pip install" (carrying requested packages) instead of the generic
    # "process execution is forbidden" that the subprocess/os.system rules would
    # otherwise raise. The tool layer turns this into an operator prompt; only
    # an approval reaches pip, and only through the trusted host path.
    requested = _pip_install_packages(source)
    if requested is not None:
        pkg_display = ", ".join(requested) if requested else "(unspecified packages)"
        return SandboxViolation(
            reason=(
                "This code performs a package installation via pip. "
                "Package installs are operator-gated: the host must approve "
                f"installing [{pkg_display}] before this code runs."
            ),
            snippet=(source.strip().splitlines()[0][:160] if source.strip() else "pip install"),
            line=1,
            requested_packages=list(requested),
        )
    if profile == "authorized":
        return _validate_authorized(tree)
    return _validate_standard(tree)


# ──────────────────────────────────────────────────────────────────────────────
# Layer C — Process isolation
#
# `run_in_sandboxed_child()` executes user code in a *separate process* whose
# only job is to install `SandboxContext` around a single `exec()`, capture the
# resulting stdout/stderr/locals, and ship the payload back over a pipe.
#
# This is the ONLY supported way to run user code in a sensitive tool. It makes
# a stronger guarantee than any in-process mitigation ever could:
#
#   - The parent process's `builtins.exec` / `builtins.compile` / `builtins.open`
#     / `os.*` / `shutil.*` / `socket.*` / `pathlib.Path.*` are **never touched**.
#     No `_make_block_stub`, no `_is_block_stub`, no `_recover_true_builtin`,
#     no module-load-order hazard, no 190-test cascade.
#   - The child is the sandbox: it dies when the tool call ends, and every
#     patched attribute dies with it. There is no state to leak.
#   - Nested tool calls are trivially safe: a spawned child cannot see, mutate,
#     or influence the parent's process state in any way.
# ──────────────────────────────────────────────────────────────────────────────

# Public re-export list for tool callers.
__all__ = [
    "validate_source",
    "SandboxContext",
    "SandboxViolation",
    "SandboxPermissionError",
    "run_in_sandboxed_child",
    "set_extra_read_roots",
    "set_extra_write_roots",
    "_pip_install_packages",
    "_is_safe_pip_spec",
    "DANGEROUS_OS_ATTRS",
    "PROCESS_ESCAPE_OS_ATTRS",
    "MUTATING_OS_ATTRS",
    "DANGEROUS_SHUTIL_ATTRS",
    "FORBIDDEN_SHUTIL_ATTRS",
    "AUTHORIZED_PERMITTED_PROCESS_OS_ATTRS",
    "AUTHORIZED_STILL_FORBIDDEN_OS_ATTRS",
    "TRUE_COMPILE",
    "TRUE_EXEC",
    "TRUE_EVAL",
    "_is_block_stub",
    "_recover_true_builtin",
    "_make_block_stub",
]


# Serializable envelope contracts. Everything travelling parent→child or
# child→parent must be picklable. `bytes` for df pickles and PNG images;
# JSON-safe primitives for scalar outputs; `str` for text.
_CHILD_HARD_TIMEOUT_DEFAULT = 120.0


# ──────────────────────────────────────────────────────────────────────────────
# Subprocess-based child bootstrap.
#
# The child is launched with `subprocess.Popen([sys.executable, "-c", BOOTSTRAP])`,
# NOT with `multiprocessing.Process`. This deliberately eliminates the entire
# `pickle.save_global` class of failures (`PicklingError: import of module ...
# failed`) that poisons every spawn-based approach when the kernel module has
# been reloaded mid-sandbox (a legitimate scenario exercised by
# `test_sandbox_module_load_order.py`).
#
# The child:
#   1. reads a JSON config from stdin (parent's sys.path + payload),
#   2. imports sandbox_kernel **freshly** from disk (its own `sys.modules` starts
#      empty of the kernel — no reload shadows, no stale sentinels),
#   3. calls `_sandbox_child_worker` with a shim `conn` object that JSON-encodes
#      envelopes with base64-transported bytes.
#
# The parent never mutates its own `builtins.__import__`, never touches its
# process globals during spawn, and never depends on `sys.modules[__name__]`
# identity. Byte-for-byte deterministic on Windows and POSIX alike.
# ──────────────────────────────────────────────────────────────────────────────
_CHILD_BOOTSTRAP_SOURCE = r'''
import sys, json, base64, os

_CONFIG = json.loads(sys.stdin.buffer.read().decode("utf-8"))
sys.path[:] = _CONFIG["sys_path"]

# ── Publish operator-consent state BEFORE importing the kernel ──
# `_rehydrate_extra_roots_from_sys()` runs at kernel import time and reads
# `sys.__lollms_sandbox_extra_*_roots__`; the approved-category set is read
# by `_get_approved_categories_from_sys()` inside `_gated_putenv` /
# `_gated_unsetenv`. Both must be present on `sys` BEFORE the import below,
# because the child is a *fresh* process that never saw the parent's mirror.
# `_CONFIG` is the canonical name for the parsed spawn config in this
# bootstrap (assigned a few lines above). Use it directly and consistently;
# a lowercase `_config` reference here previously raised NameError in every
# spawned child.
_SANDBOX_STATE = _CONFIG.get("sandbox_state") or {}
try:
    setattr(sys, "__lollms_execute_python_approved_categories__",
            frozenset(_SANDBOX_STATE.get("approved_categories") or ()))
except Exception:
    pass
try:
    setattr(sys, "__lollms_sandbox_extra_read_roots__",
            frozenset(_SANDBOX_STATE.get("extra_read_roots") or ()))
except Exception:
    pass
try:
    setattr(sys, "__lollms_sandbox_extra_write_roots__",
            frozenset(_SANDBOX_STATE.get("extra_write_roots") or ()))
except Exception:
    pass

# Fresh import in the child: no reload shadows, no stale sys.modules entries.
from lollms_client.tools_bindings.lcp.default_tools.execute_python import sandbox_kernel as _sk

_payload = _CONFIG["payload"]

# ── Bind seed modules by IMPORT, never by pickle ──
#    `seed_imports = {alias: import_path}`. Modules are imported through the
#    child's own stdlib `__import__` BEFORE `SandboxContext` is entered — no
#    pickle-by-reference (which is fragile for extension modules and crashes
#    the child on Windows for numpy/pandas/matplotlib), no module-identity
#    games. Optional deps (e.g. `plt` when matplotlib is absent) fail
#    non-fatally: the user code will simply not see the alias.
_seed = _payload.get("seed_locals") or {}
_seed_imports = _payload.get("seed_imports") or {}
for _alias, _modpath in _seed_imports.items():
    try:
        _seed[_alias] = __import__(_modpath)
        # `__import__("matplotlib.pyplot")` returns the top-level `matplotlib`
        # package, not `.pyplot`. Resolve the leaf explicitly.
        if "." in _modpath:
            _leaf = _modpath.rsplit(".", 1)[1]
            _seed[_alias] = getattr(_seed[_alias], _leaf, _seed[_alias])
    except Exception:
        # Non-fatal: leave the alias unbound. User code that references it
        # gets a clean NameError (or, in strict mode, the AST + runtime
        # filter will have already produced a more precise diagnostic).
        pass

# ── Force matplotlib Agg backend in the child ──
# CRITICAL: this must happen in the child process, BEFORE Pyplot is first
# rendered. The parent process may have loaded a GUI-capable Qt binding
# (PySide6/PyQt/Playwright), and matplotlib's auto-backend-picker can pick
# QtAgg or another interactive backend even in a headless subprocess. A
# `savefig` on a non-Agg backend in a headless child crashes the interpreter
# at the C level (`AccessViolation`, exit code 0xFFFFFFFF on Windows) BEFORE
# the worker can send its envelope — the exact failure mode this block fixes.
#
# `force=True` rebinds the backend even if `matplotlib.pyplot` was already
# imported (which it has been, via `seed_imports` above). Guarded so a
# missing/broken matplotlib never blocks execution.
try:
    import matplotlib as _mpl_child
    _mpl_child.use("Agg", force=True)
except Exception:
    pass
_payload["seed_locals"] = _seed

# ── Unpack seed values that the parent encoded for JSON transport ──
#    `{"__b64__": "..."}`    → bytes (fast path, used for df pickles)
#    `{"__pickle__": "..."}` → picklable VALUES only (DataFrames, instances of
#                              pure-Python classes). Extension modules MUST
#                              travel via `seed_imports` above, not here.
import pickle as _pickle_child
for _k, _v in list(_seed.items()):
    if isinstance(_v, dict) and set(_v.keys()) == {"__b64__"}:
        try:
            _seed[_k] = base64.b64decode(_v["__b64__"])
        except Exception:
            _seed.pop(_k, None)
    elif isinstance(_v, dict) and set(_v.keys()) == {"__pickle__"}:
        try:
            _seed[_k] = _pickle_child.loads(base64.b64decode(_v["__pickle__"]))
        except Exception:
            _seed.pop(_k, None)
_payload["seed_locals"] = _seed


class _StdoutConn:
    """Shim connection that JSON-serialises the envelope to stdout."""
    def send(self, envelope):
        out = dict(envelope)
        if out.get("df_pickle"):
            try:
                out["df_pickle"] = base64.b64encode(out["df_pickle"]).decode("ascii")
            except Exception:
                out["df_pickle"] = None
        out["figures"] = [
            base64.b64encode(f).decode("ascii") for f in (out.get("figures") or [])
        ]
        try:
            sys.stdout.write(json.dumps(out))
            sys.stdout.flush()
        except Exception:
            pass

    def close(self):
        try:
            sys.stdout.flush()
        except Exception:
            pass


try:
    _sk._sandbox_child_worker(_StdoutConn(), _payload)
except BaseException as _exc:
    import traceback as _tb
    _fallback = {
        "success": False, "stdout": "", "stderr": "",
        "traceback": _tb.format_exc(),
        "error_type": type(_exc).__name__,
        "sandbox_violation": False, "figures": [],
        "df_pickle": None, "scalars": {},
    }
    try:
        sys.stdout.write(json.dumps(_fallback))
        sys.stdout.flush()
    except Exception:
        pass
'''


def _sandbox_child_worker(conn, payload: Dict[str, Any]) -> None:
    """Runs in the child process ONLY. Executes user code under SandboxContext.

    Sends exactly one envelope through `conn` then closes it. Any internal
    failure is converted to a structured error envelope so the parent never
    sees a bare `EOFError` from a silent child death.
    """
    import io as _io
    import traceback
    import json as _json

    # The child re-imports this module on `spawn` start; capture the true
    # builtins here BEFORE `SandboxContext` clobbers them. This is the very
    # first thing the child does, so `_capture_true_builtins()` sees genuine
    # builtins and populates the sys-cache.
    #
    # Defence-in-depth: `_capture_true_builtins` is hardened to never return a
    # None slot, but if a future regression ever does, we must NOT reach
    # `child_te(compiled, local_vars)` with `None` (which surfaces to the user
    # as the opaque `TypeError: 'NoneType' object is not callable` at line 1 of
    # their code). Instead we record the degradation and bail out below with a
    # structured, diagnosable error envelope.
    child_tc, child_te, _ = _capture_true_builtins()
    _builtins_capture_error = None
    if child_tc is None or child_te is None:
        _builtins_capture_error = (
            f"Sandbox kernel failed to recover genuine builtins "
            f"(compile={child_tc!r}, exec={child_te!r}). This indicates a "
            f"corrupted/leaked sandbox context in the parent process."
        )

    source = payload["source"]
    workspace_root = Path(payload["workspace_root"])
    profile = payload["profile"]
    script_label = payload.get("script_label", "<sandboxed>")
    argv = payload.get("argv") or [script_label]
    seed_locals = payload.get("seed_locals") or {}
    persist_df_name = payload.get("persist_df_name")  # df variable to ship back

    class _ChildStringIO(_io.StringIO):
        def reconfigure(self, *a, **kw):
            pass

    out_buf = _ChildStringIO()
    err_buf = _ChildStringIO()

    sys.stdout = out_buf
    sys.stderr = err_buf
    old_argv = sys.argv[:]
    sys.argv = argv

    envelope: Dict[str, Any] = {
        "success": False,
        "stdout": "",
        "stderr": "",
        "traceback": "",
        "error_type": "",
        "sandbox_violation": False,
        "figures": [],
        "df_pickle": None,
        "scalars": {},
    }

    try:
        # Fail loud (but structured) on a degraded builtins capture, BEFORE we
        # enter the sandbox context. This turns an opaque None-call in user code
        # into a clear kernel-level diagnostic the parent can surface verbatim.
        if _builtins_capture_error is not None:
            envelope["error_type"] = "SandboxKernelInternalError"
            envelope["stderr"] = _builtins_capture_error
            raise RuntimeError(_builtins_capture_error)

        # NOTE: the sandbox's cache-env redirection into `<workspace>/.sandbox_cache`
        # is *also* process-local; the child scrub resets everything on exit
        # because it dies before the parent resumes.
        with SandboxContext(
            workspace_root=workspace_root,
            profile=profile,
            user_frame_label=script_label,
        ) as _sbx:
            local_vars: Dict[str, Any] = dict(seed_locals)
            local_vars.setdefault("__builtins__", __builtins__)
            local_vars.setdefault("__file__", script_label)
            local_vars.setdefault("__name__", "__main__")

            # If the caller pre-built a reduced builtins dict (data_query tool),
            # honour it but graft the sandbox-filtered importer on top.
            if isinstance(local_vars.get("__builtins__"), dict):
                local_vars["__builtins__"] = dict(local_vars["__builtins__"])
                # Only graft a CALLABLE importer. `filtered_import` is None for
                # any profile whose _install() short-circuited (full_access) or
                # failed before assigning it; grafting None turns every `import`
                # into "'NoneType' object is not callable".
                _grafted_import = getattr(_sbx, "filtered_import", None)
                if callable(_grafted_import):
                    local_vars["__builtins__"]["__import__"] = _grafted_import

            try:
                compiled = child_tc(source, script_label, "exec")
                child_te(compiled, local_vars)
            except SystemExit as se:
                raise RuntimeError(
                    f"User code called sys.exit() with code {se.code}. "
                    "This is not permitted in sandboxed execution."
                ) from se
            except KeyboardInterrupt:
                raise RuntimeError("Execution interrupted by KeyboardInterrupt.")
            except SandboxPermissionError:
                envelope["sandbox_violation"] = True
                envelope["traceback"] = traceback.format_exc()
                envelope["error_type"] = "SandboxPermissionError"
                raise
            except BaseException:
                envelope["traceback"] = traceback.format_exc()
                envelope["error_type"] = sys.exc_info()[0].__name__ if sys.exc_info()[0] else ""
                raise

            # ── Success path: harvest dataframe + figures + JSON scalars ──
            if persist_df_name and persist_df_name in local_vars:
                try:
                    import pickle as _pickle
                    envelope["df_pickle"] = _pickle.dumps(local_vars[persist_df_name])
                except Exception:
                    envelope["df_pickle"] = None

            # JSON-safe scalars from user locals (bounded set) — used by the
            # parent to render final response without re-importing the objects.
            for _k, _v in list(local_vars.items()):
                if _k.startswith("__") or _k in ("pd", "np", "plt", "sns",
                                                 "sklearn", "scipy", "Path"):
                    continue
                if isinstance(_v, (int, float, str, bool, type(None))):
                    envelope["scalars"][_k] = _v
                if len(envelope["scalars"]) > 200:  # bound payload size
                    break

            try:
                # Defensive re-bind: even if user code switched backends or
                # this module somehow bypassed the bootstrap force (edge
                # cases, exotic loads), rendering MUST go through the
                # non-interactive Agg backend — anything else crashes the
                # child natively on headless systems.
                import matplotlib as _mpl_harvest
                _mpl_harvest.use("Agg", force=True)
                import matplotlib.pyplot as _plt_child
                for _fnum in _plt_child.get_fignums():
                    _fig = _plt_child.figure(_fnum)
                    _buf = _io.BytesIO()
                    _fig.savefig(_buf, format="png", bbox_inches='tight',
                                 facecolor=_fig.get_facecolor())
                    envelope["figures"].append(_buf.getvalue())
                _plt_child.close('all')
            except Exception:
                pass

        envelope["success"] = True
    except BaseException as exc:
        envelope["traceback"] = envelope["traceback"] or traceback.format_exc()
        envelope["error_type"] = envelope["error_type"] or type(exc).__name__
        if isinstance(exc, SandboxPermissionError):
            envelope["sandbox_violation"] = True
    finally:
        sys.stdout = sys.__stdout__
        sys.stderr = sys.__stderr__
        sys.argv = old_argv
        envelope["stdout"] = out_buf.getvalue()
        envelope["stderr"] = err_buf.getvalue()
        try:
            conn.send(envelope)
        except Exception:
            pass
        try:
            conn.close()
        except Exception:
            pass


# Pin the picklable identity of the spawn worker to THIS module's canonical
# name. Windows `spawn` resolves the target by `(module_name, qualname)`; an
# explicit pin prevents pickling from ever disagreeing with `sys.modules`.
_sandbox_child_worker.__module__ = __name__
_sandbox_child_worker.__qualname__ = "_sandbox_child_worker"


def run_in_sandboxed_child(
    source: str,
    workspace_root: Path,
    profile: str,
    script_label: str = "<sandboxed>",
    argv: Optional[List[Any]] = None,
    seed_locals: Optional[Dict[str, Any]] = None,
    persist_df_name: Optional[str] = None,
    hard_timeout: Optional[float] = _CHILD_HARD_TIMEOUT_DEFAULT,
    seed_imports: Optional[Dict[str, str]] = None,
    timeout_decision_cb: Optional[Callable[[float], str]] = None,
    approved_categories: Optional[Iterable[str]] = None,
    progress_cb: Optional[Callable[[float], None]] = None,
    heartbeat_seconds: float = 30.0,
) -> Dict[str, Any]:
    """Executes `source` in a sandboxed child process. Returns the envelope.

    `approved_categories` is the operator-consent set granted to *this*
    execution. It is serialized into the spawn config and re-published on the
    child's `sys.__lollms_execute_python_approved_categories__` before the
    kernel is imported, so `_gated_putenv`/`_gated_unsetenv` can honour the
    consent that was solicited in the parent process. Without this, every
    authorized environment mutation would still be blocked in the child
    ("I clicked yes but it still says BLOCKED BY SANDBOX").

    `seed_imports` is a `{alias: import_path}` map: for each entry the child
    imports `import_path` via its own raw `__import__` (before the sandbox is
    entered) and binds the result under `alias` in the user namespace. Use this
    for **modules** — never pickle modules through `seed_locals`: pickling them
    stores by reference and re-imports in the child with fragile semantics for
    extension modules (numpy/pandas/matplotlib), which on Windows can either
    silently drop the binding (NameError) or crash the child mid-import
    (0xFFFFFFFF / ACCESS_VIOLATION). Only **data values** belong in
    `seed_locals`, where pickle is the correct transport.

    The parent process is NEVER patched. Everything that happens between the
    child's first byte and last byte lives in that child's address space and
    disappears on process exit — the strongest correctness guarantee available
    short of a container.

    Returns a dictionary with keys:
      - success (bool): True iff user code ran to completion without exception.
      - stdout (str)
      - stderr (str)
      - traceback (str): empty on success.
      - error_type (str)
      - sandbox_violation (bool): True iff a `SandboxPermissionError` was raised.
      - figures (list[bytes]): captured matplotlib PNGs.
      - df_pickle (bytes|None)
      - scalars (dict[str, JSON-safe])

    LONG-RUNNING CONTROL (`hard_timeout` = None → UNBOUNDED):
        `hard_timeout=None` (or any non-positive value) DISABLES the timeout
        entirely: the child is waited on with a plain unbounded `proc.wait()`
        and is never killed. This is the mode used by training/long jobs (and
        always under `full_access`). An optional `progress_cb(elapsed)` is
        then invoked every `heartbeat_seconds` so the host can keep the UI
        alive without ever terminating the process.

        When `hard_timeout` is a positive number, `timeout_decision_cb(elapsed)`
        is invoked with the elapsed seconds. Its return value decides:
          - "continue" (or any truthy "wait"/"allow"/"always"): keep waiting.
            The wait window extends by another `hard_timeout` slice, and the
            callback is invoked again if that slice also elapses.
          - "stop" / "kill" / "reject" / anything else: terminate the child
            immediately and return a TimeoutError envelope.
        When `timeout_decision_cb` is None (default), the child is terminated
        on the first timeout — identical to the previous behavior.

        The child's stdout/stderr are redirected to temp FILES (not pipes) so
        the retried `wait()` loop cannot deadlock on a full OS pipe buffer.
        This is what makes "keep waiting" correct on every platform: a repeat
        `wait()` is well-defined on a live process, whereas re-calling a
        `communicate()` after a `TimeoutExpired` is not.
    """
    import json as _json
    import base64 as _b64
    import subprocess as _sp
    import tempfile as _tf

    # SELF-HEAL module-level TRUE_* from the sys-cache (defensive symmetry with
    # the child's fresh import — kept for other code paths that read them).
    global TRUE_COMPILE, TRUE_EXEC, TRUE_EVAL
    cached_tc, cached_te, cached_tv = _load_true_builtins_from_sys()
    if cached_tc is not None and cached_te is not None and cached_tv is not None:
        TRUE_COMPILE, TRUE_EXEC, TRUE_EVAL = cached_tc, cached_te, cached_tv

    # ── Payload serialisation (JSON + base64 for bytes fields) ─────────────
    # The transport is JSON over stdin/stdout, so every seed value must survive
    # a JSON round-trip. Three encoding strategies:
    #
    #   1. JSON-native values (int/float/str/bool/None/list/dict of those):
    #      pass through unchanged.
    #   2. `bytes`/`bytearray`: wrapped as `{"__b64__": "..."}`.
    #   3. Anything else (classes like `Path`, modules like `pd`/`np`/`plt`,
    #      DataFrames, arbitrary instances): pickled then base64-wrapped as
    #      `{"__pickle__": "..."}` — the child unpacks the original object
    #      via `pickle.loads`. This preserves the exact object contract
    #      (module refs by reference via pickle's import machinery, classes
    #      by qualified name, instances by state).
    #
    # `pickle.dumps` failure is impossible for values that would have crossed
    # a `multiprocessing.Pipe` in the previous implementation — the only values
    # it can't serialize are ones that were already unusable across a spawn
    # boundary (local closures, open sockets, thread locks). We skip those with
    # a warning rather than aborting the whole tool call.
    import pickle as _pickle_for_payload

    def _encode_seed_value(_v: Any) -> Any:
        if isinstance(_v, (bytes, bytearray)):
            return {"__b64__": _b64.b64encode(bytes(_v)).decode("ascii")}
        if _v is None or isinstance(_v, (bool, int, float, str)):
            return _v
        # Small containers of primitives can also pass through for efficiency.
        if isinstance(_v, (list, tuple)):
            try:
                return _json.loads(_json.dumps(list(_v)))
            except (TypeError, ValueError):
                pass
        if isinstance(_v, dict):
            try:
                return _json.loads(_json.dumps(dict(_v)))
            except (TypeError, ValueError):
                pass
        # Fallback: pickle + base64 for everything else (classes, modules,
        # DataFrames, instances).
        try:
            blob = _pickle_for_payload.dumps(_v)
            return {"__pickle__": _b64.b64encode(blob).decode("ascii")}
        except Exception:
            return None  # value skipped — surrogate sentinel; child treats as absent

    seed_locals_safe: Dict[str, Any] = {}
    for _k, _v in (seed_locals or {}).items():
        _enc = _encode_seed_value(_v)
        if _enc is not None or _v is None:
            seed_locals_safe[_k] = _enc

    # `seed_imports` is passed verbatim — it contains only str→str pairs and
    # travels through JSON trivially. The child resolves each one with its own
    # `__import__` before entering `SandboxContext`, avoiding the fragile
    # pickle-by-reference round-trip that extension modules cannot survive.
    payload = {
        "source": source,
        "workspace_root": str(workspace_root),
        "profile": profile,
        "script_label": script_label,
        "argv": list(argv or [script_label]),
        "seed_locals": seed_locals_safe,
        "seed_imports": dict(seed_imports or {}),
        "persist_df_name": persist_df_name,
    }
    # Operator-consent state → child. Transported via the spawn config so
    # the *fresh* child process can reproduce the parent's decision (see
    # `_CHILD_BOOTSTRAP_SOURCE`). The extra roots are read from the sys
    # mirror that `set_extra_read_roots` / `set_extra_write_roots` maintain.
    _sandbox_state_config = {
        "approved_categories": sorted(set(approved_categories or ())),
        "extra_read_roots": sorted(
            getattr(sys, "__lollms_sandbox_extra_read_roots__", ()) or ()
        ),
        "extra_write_roots": sorted(
            getattr(sys, "__lollms_sandbox_extra_write_roots__", ()) or ()
        ),
    }
    config_blob = _json.dumps({
        "sys_path": list(sys.path),
        "payload": payload,
        "sandbox_state": _sandbox_state_config,
    }).encode("utf-8")

    # ── Launch the child as an isolated subprocess ─────────────────────────
    # Using `subprocess.Popen` instead of `multiprocessing.Process` eliminates
    # the entire `pickle.save_global` failure class: no module-identity check,
    # no `sys.modules[__name__]` dependence, no reload sensitivity. The child
    # imports `sandbox_kernel` freshly from disk — immune to any prior
    # in-process module reload.
    _creationflags = 0
    if os.name == "nt":
        # CREATE_NO_WINDOW: never flash a console window on Windows.
        _creationflags = getattr(_sp, "CREATE_NO_WINDOW", 0)

    # ── Pipe-to-FILE redirection ───────────────────────────────────────────
    # The child is launched with stdout/stderr redirected to temp FILES, not
    # pipes. This is the ONLY design that supports a correct "keep waiting?"
    # retry loop: `proc.wait()` is repeatable on a live process (both POSIX
    # and Windows), whereas re-calling `communicate()` after a
    # `TimeoutExpired` is not — it would try to close stdin a second time and
    # leave the read side consumed. Files also eliminate the OS pipe-buffer
    # deadlock: a child that writes >64 KiB to a pipe the parent is not
    # draining blocks forever; a child that writes to a file never blocks.
    stdout_fh = None
    stderr_fh = None
    proc = None
    try:
        # NOTE: `TemporaryFile()` has NO `delete` kwarg (that belongs to
        # `NamedTemporaryFile`). A plain anonymous `TemporaryFile` is already
        # unlinked on close (POSIX) or process exit (Windows), which is
        # exactly the lifetime we need here: the file exists only while we
        # drain the child's output and is discarded immediately after.
        stdout_fh = _tf.TemporaryFile(mode="w+b")
        stderr_fh = _tf.TemporaryFile(mode="w+b")
        stdout_path = stdout_fh.name
        stderr_path = stderr_fh.name
        # CRITICAL: the child MUST be spawned with `cwd = workspace_root`,
        # not the parent process's CWD. The sandbox's path guard resolves
        # every RELATIVE path against `Path.cwd()` in its slow branch, and
        # user code frequently builds absolute paths from `Path.cwd()` /
        # `os.getcwd()` / `Path("x").resolve()`. When the discussion uses a
        # CUSTOM workspace (workspace_data_path != process CWD — the common
        # case for lollms_code sessions and per-discussion workspaces), a
        # child spawned in the parent's CWD produces paths under the parent
        # tree that are NOT under `workspace_root`, so `_resolve_within`
        # blocks otherwise-legitimate writes ("some files get blocked").
        # Pinning the child's working directory to the workspace makes
        # `Path.cwd()`, `os.getcwd()`, `Path("x").resolve()`, bare relative
        # `open("x")`, and the guard's slow branch all agree on ONE root.
        try:
            _child_cwd = str(Path(workspace_root).resolve())
            if not Path(_child_cwd).is_dir():
                _child_cwd = os.getcwd()
        except Exception:
            _child_cwd = os.getcwd()
        proc = _sp.Popen(
            [sys.executable, "-c", _CHILD_BOOTSTRAP_SOURCE],
            stdin=_sp.PIPE,
            stdout=stdout_fh,
            stderr=stderr_fh,
            cwd=_child_cwd,
            creationflags=_creationflags,
        )
    except Exception as exc:
        for _fh in (stdout_fh, stderr_fh):
            if _fh is not None:
                try:
                    _fh.close()
                except Exception:
                    pass
        for _p in (locals().get("stdout_path"), locals().get("stderr_path")):
            if _p:
                try:
                    os.unlink(_p)
                except Exception:
                    pass
        return {
            "success": False, "stdout": "", "stderr": "",
            "traceback": f"Failed to spawn sandboxed child: {exc}",
            "error_type": type(exc).__name__,
            "sandbox_violation": False,
            "figures": [], "df_pickle": None, "scalars": {},
        }

    # ── Write the config to stdin, then close it ───────────────────────────
    # `communicate()` was doing this implicitly; doing it manually lets us
    # detach stdin from the wait loop and rely on `proc.wait()` — the only
    # primitive safe to call repeatedly. A `BrokenPipeError` means the child
    # died mid-config-read; that surfaces via the wait loop below exactly as
    # communicate() would have surfaced it.
    try:
        if proc.stdin is not None:
            proc.stdin.write(config_blob)
            proc.stdin.close()
    except BrokenPipeError:
        pass
    except Exception as exc:
        try:
            proc.kill()
            proc.wait(timeout=2.0)
        except Exception:
            pass
        for _fh in (stdout_fh, stderr_fh):
            try:
                _fh.close()
            except Exception:
                pass
        for _p in (stdout_path, stderr_path):
            try:
                os.unlink(_p)
            except Exception:
                pass
        return {
            "success": False, "stdout": "", "stderr": "",
            "traceback": f"Failed to send config to sandboxed child: {exc}",
            "error_type": type(exc).__name__,
            "sandbox_violation": False,
            "figures": [], "df_pickle": None, "scalars": {},
        }

    # ── Wait loop with operator-controlled retries ─────────────────────────
    # `elapsed_seconds` accumulates only the time we actually spent waiting,
    # so a hung prompt does not artificially enlarge the reported elapsed time.
    import time as _time
    wall_clock_start = _time.monotonic()
    timed_out = False
    # Unbounded mode: None / 0 / negative disables the timeout altogether
    # (long-running workloads such as model training, and ALWAYS full_access).
    _timeout_disabled = hard_timeout is None or not isinstance(hard_timeout, (int, float)) or hard_timeout <= 0
    try:
        while True:
            if _timeout_disabled:
                # Unbounded wait. `proc.wait()` with no timeout blocks until the
                # child exits; the optional heartbeat keeps the host informed
                # without ever killing the process.
                if progress_cb is not None:
                    # Poll in slices so a heartbeat can be emitted; a poll that
                    # returns None means the child is still alive.
                    while True:
                        try:
                            if proc.poll() is not None:
                                break
                        except Exception:
                            break
                        try:
                            progress_cb(_time.monotonic() - wall_clock_start)
                        except Exception:
                            pass
                        try:
                            proc.wait(timeout=max(1.0, float(heartbeat_seconds)))
                            break
                        except _sp.TimeoutExpired:
                            continue
                else:
                    proc.wait()
                break
            try:
                proc.wait(timeout=hard_timeout)
                break  # child exited cleanly (whatever its exit code)
            except _sp.TimeoutExpired:
                elapsed = _time.monotonic() - wall_clock_start
                decision = "stop"
                if timeout_decision_cb is not None:
                    try:
                        decision = str(timeout_decision_cb(elapsed)).strip().lower()
                    except Exception:
                        # A broken callback must never extend a hang: default
                        # to stop. The failure is not swallowed — it is
                        # reported in the timeout envelope by the caller.
                        decision = "stop"
                if decision in ("continue", "wait", "allow", "always", "keep_waiting", "keep waiting"):
                    # Extend by the same slice and re-wait. Loop indefinitely
                    # if the operator keeps saying continue — the caller owns
                    # ultimate termination via the operator channel.
                    continue
                timed_out = True
                break
    except Exception as exc:
        try:
            proc.kill()
        except Exception:
            pass
        for _fh in (stdout_fh, stderr_fh):
            try:
                _fh.close()
            except Exception:
                pass
        for _p in (stdout_path, stderr_path):
            try:
                os.unlink(_p)
            except Exception:
                pass
        return {
            "success": False, "stdout": "", "stderr": "",
            "traceback": f"Failed to communicate with sandboxed child: {exc}",
            "error_type": type(exc).__name__,
            "sandbox_violation": False,
            "figures": [], "df_pickle": None, "scalars": {},
        }

    if timed_out:
        try:
            proc.kill()
            proc.wait(timeout=2.0)
        except Exception:
            pass

    # ── Drain output files and clean up ────────────────────────────────────
    stdout_data = b""
    stderr_data = b""
    try:
        stdout_fh.flush()
        stdout_fh.seek(0)
        stdout_data = stdout_fh.read()
    except Exception:
        pass
    try:
        stderr_fh.flush()
        stderr_fh.seek(0)
        stderr_data = stderr_fh.read()
    except Exception:
        pass
    for _fh in (stdout_fh, stderr_fh):
        try:
            _fh.close()
        except Exception:
            pass
    # `TemporaryFile` is auto-unlinked on close, but these may point at a real
    # path on some platforms (e.g. Windows anonymous files use a real temp
    # name under the hood). Best-effort cleanup is harmless when the path is
    # already gone.
    for _p in (stdout_path, stderr_path):
        try:
            os.unlink(_p)
        except Exception:
            pass

    if timed_out:
        total_elapsed = _time.monotonic() - wall_clock_start
        return {
            "success": False, "stdout": "", "stderr": "",
            "traceback": (
                f"Sandboxed child exceeded the {hard_timeout:.0f}s hard timeout "
                f"(total {total_elapsed:.0f}s) and was terminated. "
                "Long-running workloads (e.g. training) should disable the "
                "timeout: set execution_timeout_seconds=0 or use full_access."
            ),
            "error_type": "TimeoutError",
            "sandbox_violation": False,
            "figures": [], "df_pickle": None, "scalars": {},
        }

    # ── Decode the envelope ────────────────────────────────────────────────
    raw_env = (stdout_data or b"").decode("utf-8", errors="replace").strip()
    if not raw_env:
        child_stderr = (stderr_data or b"").decode("utf-8", errors="replace")
        return {
            "success": False, "stdout": "", "stderr": child_stderr,
            "traceback": (
                "Sandboxed child process exited without returning a payload. "
                f"Exit code: {proc.returncode}.\n"
                + (f"Child stderr:\n{child_stderr}" if child_stderr else "")
            ),
            "error_type": "ChildCrash",
            "sandbox_violation": False,
            "figures": [], "df_pickle": None, "scalars": {},
        }

    try:
        envelope: Dict[str, Any] = _json.loads(raw_env)
    except Exception as exc:
        child_stderr = (stderr_data or b"").decode("utf-8", errors="replace")
        return {
            "success": False, "stdout": "", "stderr": child_stderr,
            "traceback": f"Sandboxed child returned malformed envelope: {exc}",
            "error_type": "ProtocolError",
            "sandbox_violation": False,
            "figures": [], "df_pickle": None, "scalars": {},
        }

    # Decode byte fields shipped as base64 strings.
    if envelope.get("df_pickle") and isinstance(envelope["df_pickle"], str):
        try:
            envelope["df_pickle"] = _b64.b64decode(envelope["df_pickle"])
        except Exception:
            envelope["df_pickle"] = None
    figures_in = envelope.get("figures") or []
    decoded_figures: List[bytes] = []
    for f in figures_in:
        if isinstance(f, str):
            try:
                decoded_figures.append(_b64.b64decode(f))
            except Exception:
                continue
        elif isinstance(f, (bytes, bytearray)):
            decoded_figures.append(bytes(f))
    envelope["figures"] = decoded_figures

    return envelope


# ──────────────────────────────────────────────────────────────────────────────
# Layer B — Runtime interception
# ──────────────────────────────────────────────────────────────────────────────

# Set of user-exec frame filenames that constitute "sandboxed user code".
# Path guards consult the live frame stack and only ENFORCE when the immediate
# caller is one of these pseudo-filenames. This is what makes the sandbox
# "sandbox the tool execution" instead of "sandbox the whole process": host
# code (test fixtures, pandas/matplotlib caches, pipmaster, our own post-exec
# cleanup) is NOT user code — its paths are trusted and pass through untouched.
_USER_FRAME_FILENAMES: frozenset[str] = frozenset({
    "<execute_python_data_query>",
    "<execute_python>",
    "<execute_python_file>",
})


def _caller_is_user_code(extra_label: Optional[str] = None) -> bool:
    """True if the *immediate* Python caller is inside a sandboxed exec frame.

    Recognises two sources of "user frame":
      1. The legacy pseudo-names in `_USER_FRAME_FILENAMES` (tools that
         `exec(code, ..., "<execute_python>")` directly).
      2. `extra_label` — the *actual* `co_filename` the active sandbox
         compiled its user code under. This is the authoritative signal for
         `run_in_sandboxed_child`, which compiles with whatever
         `script_label` the caller passed (e.g. a workspace file name or a
         test label). Without it, the guards would silently pass through and
         the sandbox would not sandbox at all.

    Libraries called FROM user code (pandas.read_csv, matplotlib.savefig)
    eventually reach Python-level path ops through their own frames — those
    frames are library frames, not user frames, so this correctly returns False
    and lets the library finish its legitimate work (e.g. writing to
    ~/.cache/matplotlib). Direct user-code operations (open(), Path.mkdir(),
    os.remove()) hit this guard with a user frame on top and return True.
    """
    frame = sys._getframe(1)
    # Step outward up to 3 frames: the guard's caller may be a thin shim
    # (e.g. functools.wraps, argparse internals), but a library deep in its own
    # call tree is >3 frames away from user code and correctly deescalates to
    # "trusted" — library fs writes must succeed.
    for _ in range(3):
        if frame is None:
            return False
        co_name = frame.f_code.co_filename
        if co_name in _USER_FRAME_FILENAMES:
            return True
        if extra_label is not None and co_name == extra_label:
            return True
        frame = frame.f_back
    return False


def _active_user_frame_label() -> Optional[str]:
    """Returns the `co_filename` of the innermost active SandboxContext, if any.

    SandboxContext pushes itself onto a module-level stack on `__enter__` and
    pops on `__exit__`. The innermost (top of stack) label is the authoritative
    one for the CURRENT execution: nested sandboxes are rare, and the top of
    the stack is the one that compiled the code being run right now.
    """
    return _ACTIVE_SANDBOX_LABELS[-1] if _ACTIVE_SANDBOX_LABELS else None


# Stack of active user-frame labels (one entry per live SandboxContext).
_ACTIVE_SANDBOX_LABELS: List[str] = []


def _is_within_root(child: Path, root: Path) -> bool:
    """True iff `child` is `root` or a descendant of `root`.

    Robust against the Windows case-insensitivity / normalization mismatch
    that made `Path.relative_to` spuriously reject legitimate in-workspace
    paths. `Path.relative_to` compares path COMPONENTS as exact strings, so on
    Windows an absolute path the user/LLM built with different casing
    (``C:\\Users\\SA226037`` vs ``c:\\Users\\sa226037``), a trailing separator,
    or a forward-slash vs backslash form raised ``ValueError`` even though the
    path lives inside the workspace — surfacing as the "some files get blocked
    even in full-access mode" bug.

    On Windows we normalize BOTH paths with ``os.path.normcase`` (lower-cases
    and converts to backslashes) and use ``os.path.commonpath`` for a
    boundary-correct containment test — ``commonpath`` is string-length aware,
    so ``C:\\ws2`` is NOT considered inside ``C:\\ws`` (unlike a naive
    ``startswith``). On POSIX the behaviour is identical to ``relative_to``.
    """
    try:
        child_s = os.path.normcase(os.path.abspath(str(child)))
        root_s = os.path.normcase(os.path.abspath(str(root)))
        if child_s == root_s:
            return True
        # commonpath raises ValueError on different drives / mixed absolute
        # vs relative — treated as "not within".
        return os.path.commonpath([child_s, root_s]) == root_s
    except (ValueError, OSError, TypeError):
        return False


def _resolve_within(root: Path, target: Any, allow_trusted_read: bool = False) -> Path:
    """Fast path-guard: returns the resolved target, raises if outside `root`.

    `allow_trusted_read=True` extends the accepted roots to `_TRUSTED_READ_ROOTS`
    (the interpreter's own installation tree). It is set ONLY for read-only
    file opens — writes into system directories remain forbidden. This is what
    lets `import matplotlib.pyplot` read its `matplotlibrc` and load its own
    fonts inside the sandbox, without opening any hole for user-supplied
    paths (`~/secret.csv`, `/etc/passwd`, `%TEMP%/victim.csv`) — those live
    outside both `root` and the trusted roots and stay blocked.

    PERFORMANCE: We avoid the expensive `Path.resolve()` on every call.
    Relative paths without `..` are guaranteed under the CWD (== root).
    """
    try:
        if isinstance(target, int):
            # Already an open file descriptor — no path to check, pass through.
            return Path(root)
        if isinstance(target, str):
            target_str = target
        else:
            target_str = os.fspath(target)
            if not isinstance(target_str, str):
                target_str = str(target_str)
        if (
            target_str
            and not os.path.isabs(target_str)
            and ".." not in target_str.replace("\\", "/").split("/")
        ):
            return Path(root) / target_str
        p = Path(target_str)
        if not p.is_absolute():
            # Resolve RELATIVE paths against `root` (the workspace), NOT
            # `Path.cwd()`. The sandbox contract is "relative == under the
            # workspace"; relying on the child's CWD here was the source of
            # the "custom workspace files get blocked" bug whenever the
            # spawned child's CWD diverged from `workspace_root` (e.g. a
            # relative path containing `..`, or `Path("a/b").resolve()` run
            # in a child not chdir'd into the workspace). Anchoring to
            # `root` makes the guard independent of the process CWD.
            p = Path(root) / p
        resolved = p.resolve(strict=False)
        if _is_within_root(resolved, root):
            return resolved
        else:
            # Writes/reads into the sandbox's own cache root (system temp) are
            # legitimate: matplotlib fontlist, pip wheel cache, tempfile mkstemp
            # all land there. The cache lives OUTSIDE the workspace on purpose
            # so the user's project tree stays pristine.
            for cache_root_str in _SANDBOX_WRITE_ROOTS:
                if _is_within_root(resolved, Path(cache_root_str)):
                    return resolved
            # Operator-consented EXTRA roots (published via
            # `set_extra_read_roots` / `set_extra_write_roots` when the
            # operator pressed "always" on the `filesystem` risk category).
            #
            # This is the critical fix for "I said always but it still blocks":
            # the category approval in `execute_python` widens the runtime path
            # boundary here, so a subsequent probe of site-packages / venv
            # succeeds instead of raising an unannounced SandboxPermissionError.
            #
            # SECURITY: the set is bounded to what the operator consented to
            # via the prompt — the interpreter install prefix, its site-packages/
            # stdlib roots, the tool's own package, and the workspace. It is
            # NOT the whole filesystem: `C:\\Users\\/`, `/etc/`, `/` remain
            # blocked unless a future operator-authored policy explicitly adds
            # them. Reads use the read set; writes use the write set.
            for consent_root_str in _SANDBOX_EXTRA_READ_ROOTS:
                if _is_within_root(resolved, Path(consent_root_str)):
                    # Reads (including directory enumeration) honour the read
                    # consent unconditionally. Writes additionally require
                    # membership in _SANDBOX_EXTRA_WRITE_ROOTS — enforced below
                    # by the caller (the write path is only reached via
                    # functions that pass allow_trusted_read=False).
                    return resolved
            if allow_trusted_read:
                for trusted_root in _TRUSTED_READ_ROOTS:
                    if _is_within_root(resolved, trusted_root):
                        return resolved
            for consent_write_root_str in _SANDBOX_EXTRA_WRITE_ROOTS:
                if _is_within_root(resolved, Path(consent_write_root_str)):
                    return resolved
            # Every accepted root has been checked and NOTHING matched — this
            # path is a sandbox escape attempt. Raise the canonical error
            # DIRECTLY. The earlier `raise` here was bare, meaning it tried to
            # re-raise an exception that did not exist (the try-block above did
            # not fail; the code merely reached its end-of-block), which Python
            # reports as `RuntimeError: No active exception to reraise`. That
            # swallowed the diagnostic entirely and produced a garbage error
            # for every legitimate sandbox rejection.
            raise SandboxPermissionError(
                f"🛑 BLOCKED BY SANDBOX: path '{target}' resolves outside the "
                f"workspace and every trusted/consented root was checked."
            )
    except SandboxPermissionError:
        # Our own canonical sandbox error is re-raised unchanged. Without this
        # branch the `except (ValueError, OSError)` below would catch it (since
        # SandboxPermissionError subclasses PermissionError -> OSError) and
        # re-wrap it, chaining a meaningless "from exc" and losing the precise
        # diagnostic we just raised.
        raise
    except (ValueError, OSError) as exc:
        raise SandboxPermissionError(
            f"🛑 BLOCKED BY SANDBOX: path '{target}' is forbidden in the sandbox."
        ) from exc


@dataclass
class SandboxContext:
    """Scoped runtime patcher. Use as a context manager.

    `workspace_root` establishes the path boundary. `profile` selects how strict
    the rules are:
      - "data_query": os.* surface locked down to read-only helpers, no network,
                      no process, no file mutation outside root, no eval/exec.
      - "standard":   process/socket/ctypes blocked, path ops bounded to root,
                      dangerous os.* blocks, eval/exec disabled.
    """
    workspace_root: Path
    profile: str = "standard"
    # The `co_filename` under which the sandboxed user code is compiled/exec'd.
    # `_caller_is_user_code()` uses this to recognise user frames, so the gate
    # works for ANY script label — not just the three hardcoded pseudo-names in
    # `_USER_FRAME_FILENAMES`. Without this, a caller of `run_in_sandboxed_child`
    # that passes e.g. `script_label="<env_test>"` compiles user code under that
    # name and the guards never see a "user frame" → the sandbox silently
    # permits everything (the exact defect these tests caught).
    user_frame_label: Optional[str] = None
    _originals: Dict[str, Any] = field(default_factory=dict, init=False, repr=False)
    # Exposed after `__enter__` so callers (the data-query tool) can obtain the
    # filtered `__import__` without re-entering the sandbox via `import builtins`.
    filtered_import: Optional[Callable[..., Any]] = field(default=None, init=False, repr=False)
    # Cache-env redirection backups (populated in `_redirect_cache_env()`, cleared
    # in `_restore_cache_env()`).
    _cache_env_backup: Dict[str, Optional[str]] = field(default_factory=dict, init=False, repr=False)
    _tempfile_backup: Any = field(default=None, init=False, repr=False)
    _tempfile_was_set: bool = field(default=False, init=False, repr=False)

    # ---------- snapshot / restore ----------
    def _snapshot(self) -> None:
        # The four "true builtin" markers come from frozen sentinels whenever
        # available — this makes `_snapshot()` self-healing after any prior
        # leak of a blocking stub. Other attrs are safe to snapshot directly.
        # `__import__` must NEVER be frozen as a gated sandbox stub. Recover a
        # genuine importer if the current value is our own stub; otherwise the
        # restore path could re-install the gate on the host process after exit
        # (leak cause for `PicklingError: import of module ... failed`).
        _snapshot_importer = builtins.__import__
        if _is_block_stub(_snapshot_importer):
            _recovered = _recover_import_builtin()
            if _recovered is not None:
                _snapshot_importer = _recovered

        def _genuine(sentinel_attr: str, live_attr: str) -> Any:
            """Resolve a genuine builtin for snapshotting.

            CRITICAL: `getattr(builtins, sentinel_attr, live)` returns a *present*
            sentinel even when its VALUE is None (getattr only uses the default
            when the attribute is absent). A None sentinel would be patched into
            `builtins.exec`/`compile`/`eval` by `_install()` and then blow up as
            `'NoneType' object is not callable` the moment user code runs. So we
            explicitly reject None *and* block stubs, falling back to the live
            (still-genuine pre-install) attribute, then to full recovery.
            """
            sentinel = getattr(builtins, sentinel_attr, None)
            if sentinel is not None and not _is_block_stub(sentinel):
                return sentinel
            live = getattr(builtins, live_attr, None)
            if live is not None and not _is_block_stub(live):
                return live
            return _recover_true_builtin(live_attr)

        self._originals = {
            "builtins.__import__": _snapshot_importer,
            "builtins.eval": _genuine("__lollms_true_eval__", "eval"),
            "builtins.exec": _genuine("__lollms_true_exec__", "exec"),
            "builtins.compile": _genuine("__lollms_true_compile__", "compile"),
            "builtins.open": builtins.open,
            "io.open": io.open,
            "os.system": getattr(os, "system", None),
            "os.popen": getattr(os, "popen", None),
            "os.remove": getattr(os, "remove", None),
            "os.unlink": getattr(os, "unlink", None),
            "os.rmdir": getattr(os, "rmdir", None),
            "os.removedirs": getattr(os, "removedirs", None),
            "os.rename": getattr(os, "rename", None),
            "os.renames": getattr(os, "renames", None),
            "os.replace": getattr(os, "replace", None),
            "os.chmod": getattr(os, "chmod", None),
            "os.mkdir": getattr(os, "mkdir", None),
            "os.makedirs": getattr(os, "makedirs", None),
            "os.open": getattr(os, "open", None),
            "os.kill": getattr(os, "kill", None),
            "os.killpg": getattr(os, "killpg", None),
            "os.putenv": getattr(os, "putenv", None),
            "os.unsetenv": getattr(os, "unsetenv", None),
            "os.environ.__setitem__": getattr(type(os.environ), "__setitem__", None),
            "os.environ.__delitem__": getattr(type(os.environ), "__delitem__", None),
            "os.symlink": getattr(os, "symlink", None),
            "os.link": getattr(os, "link", None),
            "os.chdir": getattr(os, "chdir", None),
            "os.fchdir": getattr(os, "fchdir", None),
            # Directory-enumeration primitives: read-only, but they leak the
            # host filesystem layout (filenames, sizes, mtimes) when their
            # argument resolves outside the workspace. Guarded below so a
            # sandboxed scan cannot enumerate `~/.ssh`, `C:\\Users\\...`,
            # `/etc`, etc.
            #
            # `glob.glob` / `glob.iglob` are snapshotted separately because
            # CPython <= 3.10 binds `scandir` BY VALUE inside the `glob`
            # module at import time (`from os import scandir`). Patching
            # `os.scandir` later does NOT rebind `glob.scandir`, so a bare
            # scandir guard does not intercept `glob.glob`. The glob entry
            # points must be guarded explicitly; the scandir/listdir guards
            # remain as defense-in-depth for direct callers.
            "os.listdir": getattr(os, "listdir", None),
            "os.scandir": getattr(os, "scandir", None),
            "os.walk": getattr(os, "walk", None),
            "glob.glob": getattr(glob, "glob", None),
            "glob.iglob": getattr(glob, "iglob", None),
            "shutil.rmtree": getattr(shutil, "rmtree", None),
            "shutil.move": getattr(shutil, "move", None),
            "shutil.copy": getattr(shutil, "copy", None),
            "shutil.copy2": getattr(shutil, "copy2", None),
            "shutil.copytree": getattr(shutil, "copytree", None),
            "subprocess.run": getattr(subprocess, "run", None),
            "subprocess.Popen": getattr(subprocess, "Popen", None),
            "subprocess.call": getattr(subprocess, "call", None),
            "subprocess.check_output": getattr(subprocess, "check_output", None),
            "socket.socket.connect": socket.socket.connect,
            "socket.socket.connect_ex": getattr(socket.socket, "connect_ex", None),
            "socket.create_connection": getattr(socket, "create_connection", None),
            "socket.getaddrinfo": getattr(socket, "getaddrinfo", None),
            "importlib.import_module": importlib.import_module,
            "importlib.reload": importlib.reload,
        }
        # Pre-populate the pathlib snapshot so `_restore()` is symmetric even if
        # `_install()` raises partway through. Without this, any exception mid-
        # install leaves `Path.mkdir/write_text/...` permanently patched — the
        # 190-test cascade seen in CI.
        pathlib_snapshot: Dict[str, Any] = {}
        for method_name in MUTATING_PATH_METHODS:
            orig_m = getattr(Path, method_name, None)
            if orig_m is not None:
                pathlib_snapshot[method_name] = orig_m
        self._originals["__pathlib__"] = pathlib_snapshot

    def _restore(self) -> None:
        # Restore pathlib Path methods FIRST — these are the most likely to
        # corrupt the host if left patched and affect every later test/module.
        pathlib_snapshot = self._originals.pop("__pathlib__", None) or {}
        for method_name, orig_method in pathlib_snapshot.items():
            try:
                setattr(Path, method_name, orig_method)
            except Exception:
                pass

        # `os.environ.__setitem__` / `__delitem__` are DUNDER METHODS ON THE
        # `_Environ` CLASS, not attributes of the `os` module — the generic
        # `setattr(os, attr, orig)` path below cannot restore them (the attr
        # name `environ.__setitem__` has no such slot). Handle them explicitly
        # first so the host's `_Environ` class is never left patched.
        for _env_key, _env_method in (
            ("os.environ.__setitem__", "__setitem__"),
            ("os.environ.__delitem__", "__delitem__"),
        ):
            _env_orig = self._originals.pop(_env_key, None)
            if _env_orig is not None:
                try:
                    setattr(type(os.environ), _env_method, _env_orig)
                except Exception:
                    pass

        for key, orig in self._originals.items():
            if orig is None:
                continue
            try:
                owner, _, attr = key.partition(".")
                if owner == "builtins":
                    # For the four "true builtin" markers we ALWAYS restore
                    # from the frozen `__lollms_true_*__` sentinels, not from
                    # whatever `self._originals` happened to capture at
                    # `_snapshot()` time. This guarantees a nested context or a
                    # context installed over a leaked prior context can never
                    # leave a blocking stub wired in after exit.
                    #
                    # VALIDATION: if the sentinel is itself corrupted (module
                    # imported for the first time inside a live sandbox), we
                    # fall back to `orig` — which _snapshot() captured BEFORE
                    # this context installed its stubs, and therefore is the
                    # real builtin — rather than re-installing a block stub.
                    if attr == "compile":
                        sentinel = getattr(builtins, "__lollms_true_compile__", None)
                        setattr(builtins, "compile", orig if _is_block_stub(sentinel) or sentinel is None else sentinel)
                    elif attr == "exec":
                        sentinel = getattr(builtins, "__lollms_true_exec__", None)
                        setattr(builtins, "exec", orig if _is_block_stub(sentinel) or sentinel is None else sentinel)
                    elif attr == "eval":
                        sentinel = getattr(builtins, "__lollms_true_eval__", None)
                        setattr(builtins, "eval", orig if _is_block_stub(sentinel) or sentinel is None else sentinel)
                    else:
                        setattr(builtins, attr, orig)
                elif owner == "io":
                    io.open = orig
                elif owner == "os":
                    setattr(os, attr, orig)
                elif owner == "shutil":
                    setattr(shutil, attr, orig)
                elif owner == "subprocess":
                    setattr(subprocess, attr, orig)
                elif owner == "socket":
                    if attr.startswith("socket."):
                        _, _, sock_attr = attr.partition(".")
                        setattr(socket.socket, sock_attr, orig)
                    else:
                        setattr(socket, attr, orig)
                elif owner == "importlib":
                    setattr(importlib, attr, orig)
                elif owner == "glob":
                    setattr(glob, attr, orig)
            except Exception:
                pass
        self._originals = {}
        self.filtered_import = None
        self._restore_cache_env()

    # ---------- cache-env redirection ----------
    def _redirect_cache_env(self) -> None:
        """Point cache/temp-dir env vars at a system-temp sandbox cache.

        The cache root lives OUTSIDE the user's workspace (under the OS temp
        directory, keyed by a hash of the workspace path). This keeps library
        cache writes functional (matplotlib fontlist, pip wheel cache, tempfile
        mkstemp) while leaving the user's project tree pristine. The path guard
        is extended via `_SANDBOX_WRITE_ROOTS` so writes into this directory
        succeed even though it is outside `workspace_root`.

        PERF: uses raw `os.makedirs` (bypassing the patched `Path.mkdir`) and
        memoizes the directory set in `_SANDBOX_CACHE_READY` so the 13 mkdirs
        run at most once per (process, workspace). Previously every tool call
        paid for 13 mkdir syscalls + 13 guard resolves — the source of the
        600s regression.
        """
        import tempfile as _tf
        workspace_root = self.workspace_root.resolve()
        sandbox_cache = _compute_sandbox_cache_root(workspace_root)

        if str(sandbox_cache) not in _SANDBOX_CACHE_READY:
            # Use raw os.makedirs to avoid re-entering our own Path.mkdir guard.
            _raw_makedirs = self._originals.get("os.makedirs") or os.makedirs
            try:
                _raw_makedirs(str(sandbox_cache), exist_ok=True)
            except Exception:
                pass
            for subdir in set(_SANDBOX_CACHE_ENV_MAP.values()):
                try:
                    _raw_makedirs(str(sandbox_cache / subdir), exist_ok=True)
                except Exception:
                    pass
            _SANDBOX_CACHE_READY.add(str(sandbox_cache))

        # Register the cache root as a permitted WRITE root for the duration of
        # this sandbox. `_resolve_within` consults `_SANDBOX_WRITE_ROOTS` in
        # addition to `workspace_root` when writes land in the cache.
        try:
            _SANDBOX_WRITE_ROOTS.add(str(sandbox_cache.resolve()))
        except Exception:
            pass

        for env_key, subdir in _SANDBOX_CACHE_ENV_MAP.items():
            self._cache_env_backup[env_key] = os.environ.get(env_key)
            try:
                os.environ[env_key] = str(sandbox_cache / subdir)
            except Exception:
                pass
        self._tempfile_backup = _tf.tempdir
        self._tempfile_was_set = True
        try:
            _tf.tempdir = str(sandbox_cache / "tmp")
        except Exception:
            pass

        # Hard-deny subprocess pyc cache redirection: even if any leftover
        # env var in the parent points PYTHONPYCACHEPREFIX at the sandbox
        # cache (e.g. inherited from a nested tool call), strip it so a
        # user-spawned subprocess cannot be forced into cold-recompiling
        # torch / pandas / numpy through the sandbox path.
        os.environ.pop("PYTHONPYCACHEPREFIX", None)

    def _restore_cache_env(self) -> None:
        """Reverse `_redirect_cache_env()` — must be idempotent and safe."""
        import tempfile as _tf
        for env_key, old_val in self._cache_env_backup.items():
            try:
                if old_val is None:
                    os.environ.pop(env_key, None)
                else:
                    os.environ[env_key] = old_val
            except Exception:
                pass
        self._cache_env_backup = {}
        if self._tempfile_was_set:
            try:
                _tf.tempdir = self._tempfile_backup
            except Exception:
                pass
            self._tempfile_was_set = False
            self._tempfile_backup = None
        # Drop this workspace's cache root from the permitted-write set. The
        # set is process-wide, so we only remove OUR entry — other concurrent
        # sandbox contexts (nested/threaded) keep theirs.
        try:
            _SANDBOX_WRITE_ROOTS.discard(
                str(_compute_sandbox_cache_root(self.workspace_root.resolve()).resolve())
            )
        except Exception:
            pass

    # ---------- install ----------
    def __enter__(self) -> "SandboxContext":
        self._snapshot()
        # Redirect caches/temp BEFORE installing the guards: user code needs
        # matplotlib/pandas/pip cache writes to land inside the workspace, so
        # the (frame-free) guards see them as legitimate paths.
        self._redirect_cache_env()
        # Register this context's user-frame label so the guards can recognise
        # user code compiled under ANY script name (not just the legacy set).
        if self.user_frame_label:
            _ACTIVE_SANDBOX_LABELS.append(self.user_frame_label)
        try:
            self._install()
        except BaseException:
            # A partially-installed sandbox is worse than no sandbox: restore
            # everything snapshot before re-raising so we never corrupt host
            # state if `_install()` fails half-way (e.g. exotic platform
            # without `os.fork`).
            if self.user_frame_label and _ACTIVE_SANDBOX_LABELS:
                _ACTIVE_SANDBOX_LABELS.pop()
            self._restore()
            raise
        return self

    def __exit__(self, exc_type, exc, tb) -> None:
        self._restore()
        if self.user_frame_label and _ACTIVE_SANDBOX_LABELS:
            try:
                _ACTIVE_SANDBOX_LABELS.pop()
            except IndexError:
                pass

    def _user_code(self) -> bool:
        """Frame check bound to THIS context's user-frame label.

        Resolves the label from the context's own field, falling back to the
        active-stack top so guards installed by an outer context still see a
        nested inner execution correctly.
        """
        return _caller_is_user_code(self.user_frame_label)

    def _install(self) -> None:
        # ── FULL_ACCESS: sandbox fully deactivated ──
        # When the operator selects autonomy_level='full_access', the toolset
        # passes profile='full_access' expecting UNRESTRICTED execution. Without
        # this short-circuit the profile would fall through to the "standard"
        # denylist behaviour (is_authorized/is_strict both False) and still
        # block imports, subprocess, sockets, path escapes and eval — defeating
        # the operator's explicit choice. Returning before any patch installs
        # NOTHING: user code runs with genuine builtins, real os/shutil/open,
        # unrestricted filesystem/network/process access. `_snapshot`/`_restore`
        # remain harmless (there are no patches to restore).
        if self.profile == "full_access":
            # `filtered_import` is assigned to `__builtins__["__import__"]` by
            # the child worker for EVERY profile. In full_access there is no
            # patch to install, so it would stay `None` (from __init__) and every
            # `import` in user code would crash with "'NoneType' object is not
            # callable". Bind it to the genuine, unrestricted importer instead.
            self.filtered_import = self._originals.get("builtins.__import__")
            return
        root = self.workspace_root.resolve()
        is_strict = (self.profile == "data_query")
        # "authorized" = user explicitly consented to risky operations
        # (network / subprocess). The runtime layer must NOT re-block what the
        # AST layer permitted, otherwise the user's consent is silently
        # overridden at exec time (the bug: "I clicked yes but it still says
        # BLOCKED BY SANDBOX"). The truly-unsafe primitives (ctypes, winreg,
        # os.system/exec*) remain blocked at the AST layer, which is where
        # they belong — the runtime layer never patched ctypes/winreg anyway.
        is_authorized = (self.profile == "authorized")
        orig_import = self._originals["builtins.__import__"]
        orig_open = self._originals["builtins.open"]
        orig_io_open = self._originals["io.open"]
        orig_import_module = self._originals["importlib.import_module"]
        orig_reload = self._originals["importlib.reload"]

        # -------- import filtering --------
        # FRAME-GATED: the FORBIDDEN_MODULES denylist and the strict data-query
        # allowlist are enforced only for imports whose immediate Python caller
        # is user code. This is essential for correctness: pandas, matplotlib,
        # sklearn, and every other analysis library legitimately imports stdlib
        # modules (importlib, tempfile, copy, pickle) that MUST stay forbidden
        # for user code but are perfectly safe for a vetted library's own load.
        # If we blocked them globally, `import pandas` would fail with a bogus
        # "importing 'importlib' is forbidden" error and safe data analysis
        # would be impossible.
        def _filtered_import(name, globals=None, locals=None, fromlist=(), level=0):
            if self._user_code():
                root_mod = name.split(".")[0].lower()
                # "authorized" profile: permit AUTHORIZED_MODULES (user consented
                # to network / subprocess) but STILL block the truly-unsafe set.
                if is_authorized:
                    if root_mod in AUTHORIZED_STILL_FORBIDDEN_MODULES:
                        raise SandboxPermissionError(
                            f"🛑 BLOCKED BY SANDBOX: importing '{name}' is forbidden "
                            "even under user authorization — this primitive can "
                            "escape the sandbox at the native level."
                        )
                else:
                    if root_mod in FORBIDDEN_MODULES:
                        raise SandboxPermissionError(
                            f"🛑 BLOCKED BY SANDBOX: importing '{name}' is forbidden."
                        )
                if is_strict and not _module_allowed_in_data_query(name):
                    raise SandboxPermissionError(
                        f"🛑 BLOCKED BY DATA-QUERY SANDBOX: importing '{name}' is "
                        "outside the approved data-analysis surface."
                    )
            return orig_import(name, globals, locals, fromlist, level)

        def _filtered_import_module(name, package=None):
            if self._user_code():
                root_mod = name.split(".")[0].lower()
                if is_authorized:
                    if root_mod in AUTHORIZED_STILL_FORBIDDEN_MODULES:
                        raise SandboxPermissionError(
                            f"🛑 BLOCKED BY SANDBOX: importing '{name}' is forbidden "
                            "even under user authorization."
                        )
                else:
                    if root_mod in FORBIDDEN_MODULES:
                        raise SandboxPermissionError(
                            f"🛑 BLOCKED BY SANDBOX: importing '{name}' is forbidden."
                        )
                if is_strict and not _module_allowed_in_data_query(name):
                    raise SandboxPermissionError(
                        f"🛑 BLOCKED BY DATA-QUERY SANDBOX: importing '{name}' is "
                        "outside the approved data-analysis surface."
                    )
            return orig_import_module(name, package)

        def _filtered_reload(module):
            if self._user_code():
                mod_name = getattr(module, "__name__", "")
                root_mod = mod_name.split(".")[0].lower()
                if root_mod in FORBIDDEN_MODULES:
                    raise SandboxPermissionError(
                        f"🛑 BLOCKED BY SANDBOX: reloading '{mod_name}' is forbidden."
                    )
                if is_strict and not _module_allowed_in_data_query(mod_name):
                    raise SandboxPermissionError(
                        f"🛑 BLOCKED BY DATA-QUERY SANDBOX: reloading '{mod_name}' is "
                        "outside the approved data-analysis surface."
                    )
            return orig_reload(module)

        # Expose the filtered importer so callers can bind it into a reduced
        # builtins dict without re-entering the sandbox via `import builtins`.
        # Mark it as a block stub so `_recover_import_builtin()` and
        # `_snapshot()` can recognize a leaked one and restore the genuine
        # importer — pickle's `save_global` uses `__import__` internally.
        setattr(_filtered_import, _BLOCKED_STUB_MARKER, True)
        setattr(_filtered_import_module, _BLOCKED_STUB_MARKER, True)
        setattr(_filtered_reload, _BLOCKED_STUB_MARKER, True)
        self.filtered_import = _filtered_import
        builtins.__import__ = _filtered_import
        importlib.import_module = _filtered_import_module
        importlib.reload = _filtered_reload

        # -------- dangerous builtins (frame-gated) --------
        # eval/exec/compile must be blocked for USER-CODE frames but must NOT
        # be blocked for the import machinery's own exec/compile calls. The
        # import system relies on `builtins.exec` to execute module bytecode
        # via `_call_with_frames_removed`; if we blunt-block it, re-importing
        # ANY module (including `sandbox_kernel` itself during a live sandbox)
        # explodes with a SandboxPermissionError — the exact module-load-order
        # regression this class is designed to survive.
        #
        # The stubs delegate to the TRUE builtins whenever the immediate Python
        # frame is NOT a `<execute_python*>` user frame. This mirrors the
        # frame-gating philosophy already used by the path guards: sandbox the
        # TOOL EXECUTION, not the whole process.
        true_compile_orig = self._originals["builtins.compile"]
        true_exec_orig = self._originals["builtins.exec"]
        true_eval_orig = self._originals["builtins.eval"]

        def _gated_compile(source, filename, mode, *a, **kw):
            if self._user_code():
                raise SandboxPermissionError(
                    "🛑 BLOCKED BY SANDBOX: 'compile' is forbidden in user code."
                )
            return true_compile_orig(source, filename, mode, *a, **kw)

        def _gated_exec(codestr, *a, **kw):
            if self._user_code():
                raise SandboxPermissionError(
                    "🛑 BLOCKED BY SANDBOX: 'exec' is forbidden in user code."
                )
            return true_exec_orig(codestr, *a, **kw)

        # `eval` MUST stay frame-gated, exactly like `exec`/`compile`. The
        # CPython stdlib calls `eval` during normal module imports — most
        # prominently `collections.namedtuple()`, which uses
        # `eval(code, namespace)` to synthesize the tuple class. That path
        # runs whenever pandas.util.version, enum, typing features, or any
        # library using namedtuple is imported. Blocking eval unconditionally
        # therefore breaks every `import pandas` in the sandbox — the exact
        # regression that broke
        # `test_allows_pandas_query_with_handler` and
        # `test_headless_runs_without_operator_handler`.
        #
        # The frame gate keeps the security property that matters: user-code
        # frames (filename in `_USER_FRAME_FILENAMES`) are always refused,
        # while library-internal callers proceed. Attacker code that reaches
        # `eval` through a user frame is blocked; stdlib internals that reach
        # it during import are not — the same policy enforced for `exec` and
        # `compile`.
        def _gated_eval(expr, *a, **kw):
            if self._user_code():
                raise SandboxPermissionError(
                    "🛑 BLOCKED BY SANDBOX: 'eval' is forbidden in user code."
                )
            return true_eval_orig(expr, *a, **kw)

        # Mark them as block stubs so `_capture_true_builtins()` /
        # `_recover_true_builtin()` NEVER cache them as "true".
        for _fn in (_gated_compile, _gated_exec, _gated_eval):
            setattr(_fn, _BLOCKED_STUB_MARKER, True)
        builtins.compile = _gated_compile
        builtins.exec = _gated_exec
        builtins.eval = _gated_eval

        # -------- path-guarded open() --------
        # IMPORTANT: guard fires ONLY when the immediate Python caller is the
        # sandboxed user exec frame. Host/library code passes through, so
        # pandas/matplotlib cache writes, pipmaster installs, and our own
        # post-exec cleanup (log persistence, artefact sync, matplotlib figure
        # save) all work unchanged.
        # PATH-ARGUMENT-AUTHORITATIVE: the guard fires on every open() during
        # the sandbox scope — the path argument alone determines allow/deny.
        # The cache-env redirection above moved every legitimate library cache
        # (matplotlib/pip/tempfile/etc.) inside the workspace, so any path
        # outside `root` during the scope is by definition an escape attempt
        # (user-written or library-mediated) and MUST be blocked. The old
        # `_caller_is_user_code()` frame-window heuristic was both unsafe (a
        # 5-frame pandas call to open() slipped through) and unstable (it
        # flipped allow/deny based on library call-stack depth).
        def _guarded_open(file, mode="r", *args, **kwargs):
            _resolve_within(root, file, allow_trusted_read=_is_read_only_open_mode(mode))
            return orig_open(file, mode, *args, **kwargs)

        def _guarded_io_open(file, mode="r", *args, **kwargs):
            _resolve_within(root, file, allow_trusted_read=_is_read_only_open_mode(mode))
            return orig_io_open(file, mode, *args, **kwargs)

        builtins.open = _guarded_open
        io.open = _guarded_io_open

        # -------- os.* lockdown --------
        def _make_op_blocked(op_label: str, category: str):
            """Builds a block stub that NAMES the operation and its risk class.

            The old generic message ("this OS operation is not permitted") gave
            the operator no way to know WHAT was blocked or WHICH consent to
            grant — a PySpice run that shells out to `ngspice` via `os.popen`
            and `os.system` died on exactly that anonymous error. Naming the
            operation + category makes the required consent actionable.
            """
            def _named_blocked(*_a, **_kw):
                raise SandboxPermissionError(
                    f"🛑 BLOCKED BY SANDBOX: operation '{op_label}' is not "
                    f"permitted in this profile. Category: '{category}'. "
                    "To run this, the operator must approve the corresponding "
                    "risk category at the tool's confirmation prompt (answer "
                    "'always' to persist the consent)."
                )
            return _named_blocked

        # TRUE process-escape columns: manipulate the CURRENT process/signals.
        # Blocked in EVERY profile (authorization cannot make them safe).
        for attr in ("kill", "killpg", "chroot", "setuid", "setgid",
                     "fork", "forkpty", "fchdir"):
            if hasattr(os, attr):
                setattr(os, attr, _make_op_blocked(f"os.{attr}", "process-escape"))

        # Process-SPAWN columns (system/popen): same class as `subprocess`,
        # which `authorized` already permits. Under `authorized` (operator
        # approved `process_execution`) they MUST stay callable — that is what
        # lets PySpice launch `ngspice`. Only non-authorized profiles block
        # them, and when they do, the error now names the operation.
        if not is_authorized:
            for attr in ("system", "popen"):
                if hasattr(os, attr):
                    setattr(os, attr, _make_op_blocked(f"os.{attr}", "process-execution"))

        # ── FRAME-GATED os.putenv / os.unsetenv ──
        # Blocking these bluntly (the previous behavior) breaks every library
        # that touches `os.environ[...] = ...` during import: `os.environ`
        # assignment routes through `os.putenv` from inside the frozen `os`
        # module frame — NOT from a user frame. The most aggressive offender is
        # torch: importing `torch.optim` imports `torch._dynamo`, which imports
        # `torch._inductor.runtime.cache_dir_utils`, which does
        # `os.environ["TORCHINDUCTOR_CACHE_DIR"] = cache_dir` at MODULE IMPORT
        # TIME. That single dict write was killing every PPO / training /
        # inference run before the user's own code had done anything wrong.
        # Same failure class for transformers, huggingface_hub, jax, numba,
        # wandb, matplotlib (font cache), pytorch_lightning, xgboost, etc.
        #
        # The policy is identical to that already used for eval/exec/compile:
        # user-code frames must be refused (that's the security surface —
        # letting user code poison the parent process env leaks into sibling
        # tool calls). Library frames proceed unimpeded (they own their env
        # vars; that's just ordinary library behavior).
        #
        # `os.environ.__setitem__` on CPython calls `os.putenv` via
        # `posix.putenv` / `nt.putenv` — the immediate caller of the patch is
        # `os.environ.__setitem__`'s C-level shim, whose Python-visible caller
        # is the *real* user frame (library or user). `_caller_is_user_code()`
        # walks ≤3 frames, which is enough to see a user frame when user code
        # does `os.environ[x] = y`, and returns False when torch's own
        # import-time module frame is on the stack.
        _orig_putenv = self._originals.get("os.putenv")
        _orig_unsetenv = self._originals.get("os.unsetenv")
        if _orig_putenv is not None:
            def _gated_putenv(name, value, *a, **kw):
                if self._user_code():
                    if "env" not in _get_approved_categories_from_sys():
                        raise SandboxPermissionError(
                            "🛑 BLOCKED BY SANDBOX: setting environment "
                            "variables requires operator authorization. The "
                            "operator must approve the 'env' risk category at "
                            "the execute_python prompt (choose 'yes' for this "
                            "execution or 'always' to persist the consent)."
                        )
                return _orig_putenv(name, value, *a, **kw)
            os.putenv = _gated_putenv
        if _orig_unsetenv is not None:
            def _gated_unsetenv(name, *a, **kw):
                if self._user_code():
                    if "env" not in _get_approved_categories_from_sys():
                        raise SandboxPermissionError(
                            "🛑 BLOCKED BY SANDBOX: unsetting environment "
                            "variables requires operator authorization. The "
                            "operator must approve the 'env' risk category at "
                            "the execute_python prompt."
                        )
                return _orig_unsetenv(name, *a, **kw)
            os.unsetenv = _gated_unsetenv

        # ── Also gate `os.environ.__setitem__` / `__delitem__` directly ──
        # `os.environ["X"] = "Y"` on CPython routes through
        # `os._Environ.__setitem__`, which may reach the *original* `putenv`
        # (captured at class-definition time) rather than the module attribute
        # we just patched — depending on Python version. Patching the dunder
        # methods on the `_Environ` class closes that gap: an approved `env`
        # mutation is honoured, an unapproved one is blocked, regardless of how
        # `_Environ` binds `putenv` internally.
        _env_cls = type(os.environ)
        _orig_env_setitem = self._originals.get("os.environ.__setitem__")
        _orig_env_delitem = self._originals.get("os.environ.__delitem__")
        if _orig_env_setitem is not None:
            def _gated_env_setitem(env_self, key, value):
                if self._user_code() and "env" not in _get_approved_categories_from_sys():
                    raise SandboxPermissionError(
                        "🛑 BLOCKED BY SANDBOX: setting environment variables "
                        "requires operator authorization (approve the 'env' risk "
                        "category at the execute_python prompt)."
                    )
                return _orig_env_setitem(env_self, key, value)
            setattr(_env_cls, "__setitem__", _gated_env_setitem)
        if _orig_env_delitem is not None:
            def _gated_env_delitem(env_self, key):
                if self._user_code() and "env" not in _get_approved_categories_from_sys():
                    raise SandboxPermissionError(
                        "🛑 BLOCKED BY SANDBOX: unsetting environment variables "
                        "requires operator authorization (approve the 'env' risk "
                        "category at the execute_python prompt)."
                    )
                return _orig_env_delitem(env_self, key)
            setattr(_env_cls, "__delitem__", _gated_env_delitem)

        # NOTE: `os.symlink` / `os.link` remain hard-blocked. Those are genuine
        # filesystem mutations that could escape the workspace path guard
        # (their target resolution differs from the entry path), and no
        # mainstream library creates symlinks during ordinary import —
        # the values-inspected torch/pandas/matplotlib/hf stack does not
        # touch them. We keep them blunt-blocked; if a library later
        # demonstrates the same false-positive, apply the same frame gate.

        # -------- cwd boundary (chdir to a subdir is allowed, escape is not) --------
        _orig_chdir = self._originals.get("os.chdir")
        if _orig_chdir is not None:
            def _bounded_chdir(path, *a, **kw):
                _resolve_within(root, path)
                return _orig_chdir(path, *a, **kw)
            os.chdir = _bounded_chdir

        # IMPORTANT: like open(), the os.* fs ops only enforce when the
        # immediate caller is user code. Library and host frames pass through.
        # Same policy as open(): path argument alone decides allow/deny.
        def _bounded_remove(path, *a, **kw):
            _resolve_within(root, path)
            return self._originals["os.remove"](path, *a, **kw)
        def _bounded_unlink(path, *a, **kw):
            _resolve_within(root, path)
            return self._originals["os.unlink"](path, *a, **kw)
        def _bounded_rmdir(path, *a, **kw):
            _resolve_within(root, path)
            return self._originals["os.rmdir"](path, *a, **kw)
        def _bounded_removedirs(path, *a, **kw):
            _resolve_within(root, path)
            return self._originals["os.removedirs"](path, *a, **kw)
        def _bounded_rename(src, dst, *a, **kw):
            _resolve_within(root, src)
            _resolve_within(root, dst)
            return self._originals["os.rename"](src, dst, *a, **kw)
        def _bounded_renames(src, dst, *a, **kw):
            _resolve_within(root, src)
            _resolve_within(root, dst)
            return self._originals["os.renames"](src, dst, *a, **kw)
        def _bounded_replace(src, dst, *a, **kw):
            _resolve_within(root, src)
            _resolve_within(root, dst)
            return self._originals["os.replace"](src, dst, *a, **kw)
        def _bounded_chmod(path, *a, **kw):
            _resolve_within(root, path)
            return self._originals["os.chmod"](path, *a, **kw)
        def _bounded_mkdir(path, *a, **kw):
            _resolve_within(root, path)
            return self._originals["os.mkdir"](path, *a, **kw)
        def _bounded_makedirs(path, *a, **kw):
            _resolve_within(root, path)
            return self._originals["os.makedirs"](path, *a, **kw)
        def _bounded_os_open(path, *a, **kw):
            _resolve_within(root, path)
            return self._originals["os.open"](path, *a, **kw)

        # -------- directory-enumeration guards (read-only, path-bounded) --------
        # `os.listdir` / `os.scandir` / `os.walk` are pure reads — they cannot
        # modify the host — but they expose the filesystem layout. Guarding
        # them closes the reconnaissance gap the transcript surfaced: the LLM
        # could previously `os.listdir('/')` or `glob.glob('~/**')` inside the
        # sandbox and learn host paths, while `open('/...')` of the same path
        # was correctly blocked. The guard is PATH-ARGUMENT-AUTHORITATIVE
        # (mirrors `_guarded_open`): any enumeration whose argument resolves
        # outside `workspace_root` — but inside a trusted interpreter root —
        # raises `SandboxPermissionError`. `allow_trusted_read=True` is set
        # because every op in this set is read-only by definition.
        #
        # `glob.glob` is NOT patched directly: CPython's `glob._iglob` routes
        # through `os.scandir(dirname)`, so guarding `os.scandir` transitively
        # guards `glob.glob`, `glob.iglob`, and `Path.glob` for free.
        def _bounded_listdir(path=".", *a, **kw):
            _resolve_within(root, path, allow_trusted_read=True)
            return self._originals["os.listdir"](path, *a, **kw)
        def _bounded_scandir(path=".", *a, **kw):
            _resolve_within(root, path, allow_trusted_read=True)
            return self._originals["os.scandir"](path, *a, **kw)
        def _bounded_walk(top, *a, **kw):
            # `os.walk` recurses: guard the seed path here, and rely on the
            # patched `scandir`/`listdir` (which `walk` internally calls) to
            # guard every level it descends into. This two-layer guard is
            # belt-and-suspenders: even if a future walk implementation
            # bypasses scandir, the entry point is still bounded.
            _resolve_within(root, top, allow_trusted_read=True)
            return self._originals["os.walk"](top, *a, **kw)

        # CPython <= 3.10's `glob` module binds `scandir` BY VALUE at its own
        # import time (`from os import scandir`). Patching `os.scandir` later
        # does NOT rebind `glob.scandir`, so a bare scandir guard does not
        # intercept `glob.glob` — a fact this suite proved by failing before
        # the explicit guard below was added. The glob entry points are thus
        # guarded on the STATIC leading directory of the pattern (the longest
        # magic-free path prefix), which is exactly the directory `glob` scans.
        def _bounded_glob(pattern, *a, **kw):
            _resolve_within(root, _glob_static_root(pattern), allow_trusted_read=True)
            return self._originals["glob.glob"](pattern, *a, **kw)
        def _bounded_iglob(pattern, *a, **kw):
            _resolve_within(root, _glob_static_root(pattern), allow_trusted_read=True)
            return self._originals["glob.iglob"](pattern, *a, **kw)

        for name, fn in (
            ("remove", _bounded_remove),
            ("unlink", _bounded_unlink),
            ("rmdir", _bounded_rmdir),
            ("removedirs", _bounded_removedirs),
            ("rename", _bounded_rename),
            ("renames", _bounded_renames),
            ("replace", _bounded_replace),
            ("chmod", _bounded_chmod),
            ("mkdir", _bounded_mkdir),
            ("makedirs", _bounded_makedirs),
            ("open", _bounded_os_open),
            ("listdir", _bounded_listdir),
            ("scandir", _bounded_scandir),
            ("walk", _bounded_walk),
        ):
            if self._originals.get(f"os.{name}") is not None:
                setattr(os, name, fn)

        if self._originals.get("glob.glob") is not None:
            glob.glob = _bounded_glob
        if self._originals.get("glob.iglob") is not None:
            glob.iglob = _bounded_iglob

        # -------- shutil.* lockdown (same frame-gated policy) --------
        # Same policy: path argument alone decides.
        def _bounded_shutil_remove(path, *a, **kw):
            _resolve_within(root, path)
            return self._originals["shutil.rmtree"](path, *a, **kw)
        def _bounded_shutil_move(src, dst, *a, **kw):
            _resolve_within(root, src)
            _resolve_within(root, dst)
            return self._originals["shutil.move"](src, dst, *a, **kw)
        def _bounded_shutil_copy(src, dst, *a, **kw):
            _resolve_within(root, src)
            _resolve_within(root, dst)
            orig = self._originals.get("shutil.copy2") or self._originals.get("shutil.copy")
            return orig(src, dst, *a, **kw)
        def _bounded_shutil_copy2(src, dst, *a, **kw):
            _resolve_within(root, src)
            _resolve_within(root, dst)
            return self._originals["shutil.copy2"](src, dst, *a, **kw)
        def _bounded_shutil_copytree(src, dst, *a, **kw):
            _resolve_within(root, src)
            _resolve_within(root, dst)
            return self._originals["shutil.copytree"](src, dst, *a, **kw)

        if self._originals.get("shutil.rmtree"): shutil.rmtree = _bounded_shutil_remove
        if self._originals.get("shutil.move"): shutil.move = _bounded_shutil_move
        if self._originals.get("shutil.copy"): shutil.copy = _bounded_shutil_copy
        if self._originals.get("shutil.copy2"): shutil.copy2 = _bounded_shutil_copy2
        if self._originals.get("shutil.copytree"): shutil.copytree = _bounded_shutil_copytree

        # -------- subprocess hard block (SKIPPED under "authorized") --------
        # Under "authorized", the user explicitly consented to process spawning
        # (e.g. "run ping", "call curl"). Blocking subprocess here would
        # silently override that consent at exec time — the exact bug where
        # the user clicks "yes" and still sees "BLOCKED BY SANDBOX".
        #
        # Note: `os.system` / `os.popen` / `os.exec*` / `os.spawn*` remain
        # blocked above (they are the process-ESCAPE surface, not the
        # process-SPAWN surface). `subprocess` internally reaches os.exec*
        # through its own non-user frames, which `_caller_is_user_code()`
        # correctly exempts — so subprocess works end-to-end while direct
        # user-code `os.exec*` calls stay blocked.
        if not is_authorized:
            for name in ("run", "Popen", "call", "check_output"):
                if self._originals.get(f"subprocess.{name}") is not None:
                    setattr(
                        subprocess, name,
                        _make_op_blocked(f"subprocess.{name}", "process-execution"),
                    )
            # Also block `subprocess.Popen` alias used internally by other entries.
            try:
                subprocess.check_call = _make_op_blocked(
                    "subprocess.check_call", "process-execution"
                )
                subprocess.check_output = _make_op_blocked(
                    "subprocess.check_output", "process-execution"
                )
            except Exception:
                pass

        # -------- network hard block (SKIPPED under "authorized") --------
        # Same rationale: the user authorized network access. Blocking socket
        # here would defeat the authorization — the user's "yes, ping google"
        # would still produce "BLOCKED BY SANDBOX: outbound network access".
        if not is_authorized:
            def _blocked_net(*_a, **_kw):
                raise SandboxPermissionError(
                    "🛑 BLOCKED BY SANDBOX: outbound network access is forbidden."
                )
            socket.socket.connect = _blocked_net
            if self._originals.get("socket.socket.connect_ex") is not None:
                socket.socket.connect_ex = _blocked_net
            if self._originals.get("socket.create_connection") is not None:
                socket.create_connection = _blocked_net
            if self._originals.get("socket.getaddrinfo") is not None:
                socket.getaddrinfo = _blocked_net

        # -------- pathlib guarded methods --------
        # Patch the concrete Path class attributes so `.write_text()` etc. are
        # path-checked. Originals were already captured in `_snapshot()` under
        # the "__pathlib__" key — we only install the guards here.
        pathlib_originals = self._originals.get("__pathlib__", {})
        for method_name, orig_m in pathlib_originals.items():
            setattr(Path, method_name, self._make_path_guard(method_name, orig_m, root))


    @staticmethod
    def _make_path_guard(method_name: str, orig_method: Callable, root: Path) -> Callable:
        """Wraps a Path method so its target is always checked against `root`.

        Path-argument authoritative: the guard fires on every call during the
        sandbox scope. Cache-env redirection (matplotlib/pip/tempfile) makes
        every legitimate library cache land inside `workspace_root`, so a path
        outside `root` is by definition an escape and MUST be blocked. This
        closes the pandas-mediated traversal hole (a 5-frame call stack from
        `pd.read_csv('../etc/passwd')` to `open()` slipped through the old
        frame-window heuristic) while still allowing every library cache write
        to succeed inside `.sandbox_cache/`.
        """
        def guard(this, *args, **kwargs):
            # `Path.open(mode)` is the one mutating-method surface that can be
            # a pure read — allow it to consult trusted read roots, exactly
            # like `_guarded_open`. Every other method in the set is a write
            # and keeps the strict workspace boundary.
            allow_read = (
                method_name == "open"
                and bool(args)
                and _is_read_only_open_mode(args[0])
            )
            ts = str(this)
            if not (ts and not os.path.isabs(ts) and ".." not in ts.replace("\\", "/").split("/")):
                _resolve_within(root, this, allow_trusted_read=allow_read)
            if method_name in ("rename", "replace", "symlink_to", "hardlink_to", "link_to") and args:
                ds = str(args[0])
                if not (ds and not os.path.isabs(ds) and ".." not in ds.replace("\\", "/").split("/")):
                    _resolve_within(root, args[0])
            return orig_method(this, *args, **kwargs)
        return guard