
"""
shell_session — LCP tool that talks to the persistent shell worker.
====================================================================

Why a dedicated tool?
---------------------
The stock ``system_shell`` toolset spawns a fresh subprocess per call. That is
fine for one-shot read-only commands but fatal for a shell companion: ``cd``,
``export FOO=bar``, ``set VAR=val``, and ``source venv/bin/activate`` all die
the moment the child exits.

``lollms_shell`` therefore ships its OWN tool that operates on a single
long-lived shell worker (see ``persistent_shell.py``). ``cli.py`` unmounts
``system_shell`` for this app, so the LLM has exactly one path to run
commands: the stateful one.

Module identity
---------------
The LCP loader and the handbag loader may both ``import`` this file, under
different generated module names. To avoid "two copies, one wired" bugs, this
module defers its session resolution to the **canonical** copy
(``lollms_client.apps.lollms_shell.tools.shell_session``) whenever it detects
that it is a duplicate import. The canonical copy owns ``_SESSION`` and the
process-global registry in ``persistent_shell``.

Tool surface
------------
  * ``tool_shell_session_execute`` — run a command in the persistent shell.
  * ``tool_shell_safety_check``    — classify risk WITHOUT running anything.
  * ``tool_shell_which``           — does the binary exist on the shell's PATH?
  * ``tool_shell_common_tasks``    — native recipes for common jobs.

Destructive-command safety net
------------------------------
Per the lollms_shell doctrine, destructive commands MUST be confirmed even in
``full_access`` autonomy. This tool enforces that guarantee itself (via the
injected ``confirm_handler``) instead of relying on the caller — so a custom
handbag or a future autonomy-level refactor can never bypass it.
"""
from __future__ import annotations

import logging
import os
import sys
import time
from typing import Any, Callable, Optional, Tuple

_log = logging.getLogger(__name__)

# Privilege elevation is delegated to the dedicated, credential-isolating module.
# Imported lazily inside the elevation tools so a broken/missing module degrades
# to a clear "elevation unavailable" answer instead of breaking the whole tool.
_PRIVILEGE_SYS_ATTR = "_lollms_shell_privilege_vault"

# ── CONSTANTS ──────────────────────────────────────────────────────────────

_CANONICAL_MODULE = "lollms_client.apps.lollms_shell.tools.shell_session"

# Hard cap on a single command's wall-clock time. The persistent worker's
# `run()` blocks on `readline` and has no built-in deadline — a hung command
# (e.g. a `pause`, a server that never returns) would freeze the REPL forever
# without this guard.
_MAX_COMMAND_TIMEOUT_SECONDS = 600.0
_DEFAULT_COMMAND_TIMEOUT_SECONDS = 120.0

# Substrings that mark a command as destructive. Kept in sync with the
# doctrine-level regex in `cli._DESTRUCTIVE_CMD_PATTERNS`. This belt-and-
# suspenders layer is INTENTIONALLY redundant with the CLI's regex: if the
# CLI regex is ever edited in a way that opens a hole, this layer still gates.
# Using substrings (not a full regex) keeps the check fast and false-positive
# tolerant — we would rather over-prompt than miss a `rm -rf`.
_DESTRUCTIVE_MARKERS: Tuple[str, ...] = (
    "rm ", "rm\t", "rmdir", "del ", "del\t", "erase ",
    "remove-item", "ri ",
    "mv ", "mv\t", "move ", "move-item", "rename ", "ren ",
    "mkfs", "format ", "diskpart", "fdisk", "parted", "dd ",
    "shutdown", "reboot", "halt", "restart-computer", "stop-computer",
    "reg add", "reg delete", "reg import", "reg load", "setx ",
    "sc create", "sc delete", "sc config", "sc stop",
    "net user", "net localgroup",
    "takeown", "icacls", "chmod ", "chown ",
    "pip uninstall", "pipx uninstall",
    "npm uninstall", "apt remove", "apt purge",
    "choco uninstall", "winget uninstall", "scoop uninstall",
)

# ── WIRING STATE ───────────────────────────────────────────────────────────
#
# `_SESSION` is the local fast-path cache. The canonical source of truth is
# `persistent_shell._ACTIVE_SESSION`, which every copy of this module can read.
# `_CONFIRM_HANDLER` invokes the CLI's doctrinal gate for destructive commands.

_SESSION: Any = None  # PersistentShellSession | None
_CONFIRM_HANDLER: Optional[Callable[[dict], Tuple[str, str]]] = None
_WIRED_AT: Optional[float] = None


# ── SESSION RESOLUTION ─────────────────────────────────────────────────────

def _is_canonical() -> bool:
    """True when this module IS the canonical package copy (not a shim)."""
    return __name__ == _CANONICAL_MODULE


def _canonical_module() -> Optional[Any]:
    """Returns the canonical package module, importing it if necessary."""
    try:
        import importlib
        return importlib.import_module(_CANONICAL_MODULE)
    except ImportError:
        return None


def _resolve_session() -> Any:
    """Returns the wired session.

    Resolution order (each step is cheap; first hit wins):
      1. Local `_SESSION` cache — populated by `attach_session()`.
      2. `sys._lollms_shell_active_session` — published by `main()` and
         `persistent_shell.set_active_session()`. This is the ONLY reliable
         cross-module-identity source: `sys` is a singleton, so even if this
         module was imported under a different name than the canonical copy
         (handbag loader, LCP loader, src-vs-installed), this attribute is
         identical everywhere. It is checked BEFORE the canonical-defer
         because a broken import of the canonical copy is exactly the
         failure mode we are defending against.
      3. Canonical module's own `_resolve_session()` (recursion-safe — we
         skip it when our `__name__` IS the canonical).
      4. `persistent_shell.get_active_session()` via a direct import — the
         legacy fallback, retained in case `sys` attribute publishing was
         somehow bypassed.
    """
    # 1. Local fast path.
    if _SESSION is not None:
        return _SESSION

    # 2. sys-module singleton — works across ANY module identity.
    try:
        import sys as _sys
        global_val = getattr(_sys, "_lollms_shell_active_session", None)
        if global_val is not None:
            return global_val
    except Exception:  # pragma: no cover — sys import never fails in practice
        pass

    # 3. Defer to the canonical copy (skip recursion when we ARE canonical).
    if not _is_canonical():
        canonical = _canonical_module()
        if canonical is not None:
            resolver = getattr(canonical, "_resolve_session", None)
            if callable(resolver) and resolver is not _resolve_session:
                try:
                    val = resolver()
                    if val is not None:
                        return val
                except Exception:
                    pass

    # 4. Direct persistent_shell lookup (legacy fallback).
    try:
        from lollms_client.apps.lollms_shell import persistent_shell
        return persistent_shell.get_active_session()
    except Exception:  # pragma: no cover — defensive only
        return None


def _resolve_confirm_handler() -> Optional[Callable[[dict], Tuple[str, str]]]:
    """Returns the injected confirm handler (shim-aware)."""
    if not _is_canonical():
        canonical = _canonical_module()
        if canonical is not None:
            getter = getattr(canonical, "_resolve_confirm_handler", None)
            if callable(getter) and getter is not _resolve_confirm_handler:
                return getter()
    return _CONFIRM_HANDLER


# ── PUBLIC WIRING API ──────────────────────────────────────────────────────

def attach_session(session: Any, confirm_handler: Optional[Callable] = None) -> None:
    """Wire the persistent session and confirmation callback into this tool.

    Idempotent and safe to call from multiple module copies:

      * The session is also published to the process-global registry so every
        OTHER copy (the LCP-loader copy, the handbag-loader copy, the shim,
        the canonical) resolves the SAME instance.
      * The confirm handler is stored locally; shims read it via
        `_resolve_confirm_handler()` which defers to the canonical module.
    """
    global _SESSION, _CONFIRM_HANDLER, _WIRED_AT
    _SESSION = session
    _CONFIRM_HANDLER = confirm_handler
    _WIRED_AT = time.time()

    try:
        from lollms_client.apps.lollms_shell import persistent_shell
        persistent_shell.set_active_session(session)
    except Exception:  # pragma: no cover — registry publish is best-effort
        pass

    if not _is_canonical():
        canonical = _canonical_module()
        if canonical is not None:
            attach = getattr(canonical, "attach_session", None)
            if callable(attach) and attach is not attach_session:
                try:
                    attach(session, confirm_handler)
                except Exception:
                    pass


# ── GUARD (risk classification / probing / diagnosis) ──────────────────────
#
# `shell_guard` is stdlib-only and importable from any loader context. It is
# loaded lazily and defensively: if it is somehow missing (broken install), the
# tool still runs with the legacy substring safety net instead of crashing.

_guard: Any = None
_guard_loaded = False


def _load_guard() -> Any:
    """Import `shell_guard` once, tolerating every loader module identity.

    Returns the module, or None when unavailable (tool degrades gracefully to
    the substring safety net).
    """
    global _guard, _guard_loaded
    if _guard_loaded:
        return _guard
    _guard_loaded = True
    try:
        from lollms_client.apps.lollms_shell.tools import shell_guard as _g
        _guard = _g
        return _g
    except ImportError:
        pass
    # Loader-aliased contexts (handbag copy imported by path) may not have the
    # package importable — load the sibling file directly from disk.
    try:
        import importlib.util
        sibling = os.path.join(os.path.dirname(os.path.abspath(__file__)), "shell_guard.py")
        if os.path.isfile(sibling):
            spec = importlib.util.spec_from_file_location("_lollms_shell_guard", sibling)
            if spec and spec.loader:
                mod = importlib.util.module_from_spec(spec)
                sys.modules["_lollms_shell_guard"] = mod
                spec.loader.exec_module(mod)
                _guard = mod
    except Exception:  # pragma: no cover — defensive only
        _guard = None
    return _guard


def _active_shell_kind() -> str:
    """Best-effort shell name for guard decisions (never raises)."""
    try:
        from lollms_client.apps.lollms_shell.cli import _active_shell
        return _active_shell()
    except Exception:
        return "cmd" if os.name == "nt" else "sh"


def _worker_path(session: Any) -> str:
    """Reads PATH from the worker shell so probes match what the agent will run."""
    try:
        snap = session.snapshot_env(("PATH",))
        return snap.get("PATH", "") or ""
    except Exception:
        return ""


def _risk(command: str) -> Any:
    """Classifies `command`, falling back to a None-shaped result when unavailable."""
    g = _load_guard()
    if g is None:
        return None
    try:
        return g.classify_command(command, _active_shell_kind())
    except Exception:  # pragma: no cover — the classifier never raises
        return None


# ── SAFETY NET ─────────────────────────────────────────────────────────────

def _looks_destructive(command: str) -> bool:
    """Fast substring check — paired with the authoritative regex in `cli.py`.

    When `shell_guard` is available its tiered classifier is authoritative
    (it catches compound-command hides and catastrophic patterns); the
    substring list remains as a fail-safe so the gate can never silently
    disappear on a degraded install.
    """
    if not command:
        return False
    risk = _risk(command)
    if risk is not None:
        return bool(risk.is_destructive)
    normalized = f" {command.lower()} "
    return any(marker in normalized for marker in _DESTRUCTIVE_MARKERS)


def _request_user_confirmation(command: str) -> Tuple[bool, str]:
    """Ask the CLI confirm handler. Returns (approved, feedback)."""
    handler = _resolve_confirm_handler()
    if handler is None:
        # No handler wired — refuse rather than assume. This can only happen
        # in unit tests that bypass `cli.main()`; the CLI always wires one.
        return False, (
            "No confirmation handler wired. Refusing destructive command as a "
            "safety precaution. To run it, use the interactive REPL (which "
            "wires the handler) or modify the command to be non-destructive."
        )
    try:
        decision, feedback = handler({"command": command})
    except Exception as exc:  # pragma: no cover — defensive only
        _log.warning("[shell_session] confirm handler raised: %s", exc)
        return False, f"Confirmation handler failed: {exc}"
    approved = str(decision).lower() in ("allow", "always")
    return approved, str(feedback or "")


# ── TOOL IMPLEMENTATION ────────────────────────────────────────────────────

def tool_shell_session_execute(
    command: str,
    explanation: Optional[str] = None,
    timeout_seconds: int = _DEFAULT_COMMAND_TIMEOUT_SECONDS,
) -> dict:
    """Execute a shell command in the SAME persistent shell session.

    State is preserved across calls: ``cd``, ``set VAR=val`` /
    ``$env:VAR='val'`` / ``export VAR=val``, activated virtual environments,
    and shell variables all survive to the next invocation — exactly like the
    user's own terminal.

    Because state persists, prefer incremental commands (``cd ..`` then
    ``pwd``) over chained one-liners (``cd .. && cd``) — each call is cheap.

    Args:
        command: The exact shell command to run. Must be valid syntax for the
            shell named in the ENVIRONMENT CONTEXT block (cmd / powershell /
            bash / zsh / fish / wsl).
        explanation: One-line description of what the command does and why.
            Logged for traceability; not sent to the shell.
        timeout_seconds: Safety timeout; defaults to 120, hard-capped at 600.

    Returns:
        dict with keys:
          * ``success`` (bool)
          * ``output`` (str) — stdout+stderr, sentinel/echo scrubbed
          * ``exit_code`` (int)
          * ``cwd`` (str) — the shell's working directory AFTER the command
          * on failure: ``diagnosis``, ``next_steps``, ``diagnosed``, ``hint``
    """
    if not command or not str(command).strip():
        return {
            "success": False,
            "output": "Empty command — nothing to execute.",
            "exit_code": 1,
            "cwd": "?",
        }

    session = _resolve_session()
    if session is None:
        return {
            "success": False,
            "output": (
                "No persistent shell session is attached. This is a wiring "
                "bug in lollms_shell — the agent cannot execute commands. "
                "Restart lollms-shell; if it persists, run `/reset` first."
            ),
            "exit_code": 1,
            "cwd": "?",
        }

    if explanation:
        _log.debug("[shell_session] %s  →  %s", explanation.strip(), command.strip())

    # Doctrinal safety net — destructive commands require explicit confirmation
    # even when the CLI autonomy is `full_access`. See module docstring.
    if _looks_destructive(command):
        approved, feedback = _request_user_confirmation(command)
        if not approved:
            return {
                "success": False,
                "output": (
                    "Command blocked (destructive and not confirmed).\n"
                    f"Feedback: {feedback or 'User declined.'}\n"
                    f"Command: {command}"
                ),
                "exit_code": 1,
                "cwd": _current_cwd(session),
            }

    # Enforce a hard timeout on top of whatever the session supports.
    try:
        bounded_timeout = max(1.0, min(float(timeout_seconds), _MAX_COMMAND_TIMEOUT_SECONDS))
    except (TypeError, ValueError):
        bounded_timeout = _DEFAULT_COMMAND_TIMEOUT_SECONDS

    try:
        output, code = session.run(command, timeout=bounded_timeout)
    except Exception as exc:  # pragma: no cover — session.run should not raise
        return {
            "success": False,
            "output": f"Shell session raised: {exc}",
            "exit_code": 1,
            "cwd": _current_cwd(session),
            "diagnosis": "The shell worker itself failed — not a problem with your command.",
            "next_steps": "Run `/reset` in the shell to start a fresh worker, then retry.",
        }

    code_int = int(code)
    payload: dict = {
        "success": code_int == 0,
        "output": output,
        "exit_code": code_int,
        "cwd": _current_cwd(session),
    }

    # Novice-friendly recovery: on failure, attach a plain-language cause and a
    # concrete next step so the agent can explain + recover instead of dumping
    # raw stderr at the user.
    if code_int != 0:
        guard = _load_guard()
        diag: Optional[dict] = None
        if guard is not None:
            try:
                diag = guard.diagnose_failure(
                    command, output, code_int, _active_shell_kind()
                )
            except Exception:  # pragma: no cover — never raises
                diag = None
        if diag:
            payload["diagnosis"] = diag.get("cause", "")
            payload["next_steps"] = diag.get("next_step", "")
            payload["diagnosed"] = bool(diag.get("diagnosed"))
        else:
            payload["diagnosis"] = "The command exited non-zero (no recognised error signature)."
            payload["next_steps"] = (
                "Re-run with a verbose/debug flag and read the FIRST error line."
            )
            payload["diagnosed"] = False
        payload["hint"] = (
            "Report this failure to the user in plain language and state the "
            "next step you intend to take — do not silently retry a destructive "
            "command."
        )

    return payload


def tool_shell_safety_check(command: str) -> dict:
    """Classifies a command's risk BEFORE running it — the agent's seatbelt.

    Use this whenever you are about to run something whose effect is not
    obviously read-only. It answers three questions in plain language:
      * What tier is it? (read / write / destructive / catastrophic)
      * Which part of the command makes it risky?
      * Must the user be asked first?

    This tool NEVER executes anything — it is safe to call freely.

    Args:
        command: The exact command you intend to run.

    Returns:
        dict with `tier`, `is_destructive`, `is_catastrophic`, `reasons`
        (plain-language list), `segments` (the classified pieces), and
        `verdict` — a one-line instruction telling you what to do next.
    """
    if not command or not str(command).strip():
        return {
            "tier": "read",
            "is_destructive": False,
            "is_catastrophic": False,
            "reasons": ["empty command — nothing to run"],
            "segments": [],
            "verdict": "Provide a command to check.",
        }

    risk = _risk(command)
    if risk is None:
        # Degraded mode: fall back to the substring net so the agent still gets
        # an answer rather than an error.
        destructive = _looks_destructive(command)
        return {
            "tier": "destructive" if destructive else "write",
            "is_destructive": destructive,
            "is_catastrophic": False,
            "reasons": [
                "risk classifier unavailable; judged by the legacy destructive "
                "marker list"
            ],
            "segments": [command.strip()],
            "verdict": (
                "Ask the user before running this." if destructive
                else "Proceed, but state what it will do in one line."
            ),
        }

    payload = risk.to_dict()
    if risk.is_catastrophic:
        payload["verdict"] = (
            "STOP. This can destroy the OS, a disk, or the machine and may be "
            "unrecoverable. Explain the risk to the user and get explicit "
            "confirmation before running it — prefer a safer alternative."
        )
    elif risk.is_destructive:
        payload["verdict"] = (
            "Ask the user in ONE line before running (what will be deleted or "
            "changed). The tool gate will also prompt."
        )
    elif risk.tier == "write":
        payload["verdict"] = (
            "Safe to run, but say in one line what it will create or change."
        )
    else:
        payload["verdict"] = "Read-only — run it freely, no confirmation needed."
    return payload


def tool_shell_which(name: str) -> dict:
    """Checks whether a command/binary actually exists in the live shell.

    Call this BEFORE using a tool the user may not have installed (ffmpeg, rg,
    jq, docker, …). It resolves the binary against the persistent shell's own
    PATH — the exact environment the command will run in — so you never send a
    novice into a raw "command not found".

    Args:
        name: The binary/command name to look up (e.g. "ffmpeg", "python").

    Returns:
        dict with `found` (bool), `path` (resolved path or ""), `shell`, and a
        plain-language `advice` string.
    """
    if not name or not str(name).strip():
        return {
            "found": False,
            "path": "",
            "shell": _active_shell_kind(),
            "advice": "Provide a command name to look up.",
        }

    guard = _load_guard()
    session = _resolve_session()
    worker_path = _worker_path(session) if session is not None else ""
    shell_kind = _active_shell_kind()

    resolved: Optional[str] = None
    if guard is not None:
        try:
            resolved = guard.probe_binary(name, worker_path, shell_kind)
        except Exception:  # pragma: no cover — probe never raises
            resolved = None
    if resolved is None:
        import shutil as _shutil
        resolved = _shutil.which(str(name).strip())

    if resolved:
        advice = f"`{name}` is available at `{resolved}` — use it as normal."
    else:
        native_hint = (
            "Get-Command" if shell_kind == "powershell"
            else "where" if shell_kind == "cmd"
            else "command -v"
        )
        advice = (
            f"`{name}` was NOT found on the shell's PATH and is probably not "
            f"installed. Do not run it blindly. Tell the user it is missing, "
            f"offer to install it, or use a native alternative. Double-check "
            f"with `{native_hint} {name}` if unsure."
        )

    return {
        "found": bool(resolved),
        "path": resolved or "",
        "shell": shell_kind,
        "advice": advice,
    }


# Curated natural-language → command recipes, keyed by intent. Each entry is
# (intent_key, description, shell_family, command_template). The agent uses
# these as a starting point so novice phrasing maps to correct, native syntax.
_COMMON_TASKS: tuple[tuple[str, str, str, str], ...] = (
    ("list_files", "list files in the current folder",
     "any", "dir" if os.name == "nt" else "ls -la"),
    ("where_am_i", "show the current directory", "any",
     "echo %CD%" if os.name == "nt" else "pwd"),
    ("disk_usage", "see how full each drive is", "windows", "Get-PSDrive -PSProvider FileSystem"),
    ("disk_usage", "see how full each drive is", "posix", "df -h"),
    ("biggest_folders", "find what is eating disk space", "posix", "du -sh * | sort -h"),
    ("biggest_folders", "find what is eating disk space", "windows",
     "Get-ChildItem | ForEach-Object { [PSCustomObject]@{Name=$_.Name; MB=[math]::Round((Get-ChildItem $_.FullName -Recurse -File -EA SilentlyContinue | Measure-Object Length -Sum).Sum/1MB,1)} } | Sort-Object MB -Descending"),
    ("find_file", "find a file anywhere under the current folder", "posix", "find . -name \"*.txt\""),
    ("find_file", "find a file anywhere under the current folder", "windows", "Get-ChildItem -Recurse -Filter *.txt"),
    ("search_text", "search inside files for a word", "posix", "grep -rn \"word\" ."),
    ("search_text", "search inside files for a word", "windows", "findstr /s /i /n \"word\" *.*"),
    ("running_processes", "see what programs are running", "posix", "ps aux"),
    ("running_processes", "see what programs are running", "windows", "Get-Process | Sort-Object CPU -Descending | Select-Object -First 15"),
    ("kill_process", "stop a running program by PID", "posix", "kill <pid>"),
    ("kill_process", "stop a running program by PID", "windows", "Stop-Process -Id <pid>"),
    ("free_memory", "check available RAM", "posix", "free -h"),
    ("free_memory", "check available RAM", "windows",
     "Get-CimInstance Win32_OperatingSystem | Select-Object @{n='FreeGB';e={[math]::Round($_.FreePhysicalMemory/1MB,2)}},@{n='TotalGB';e={[math]::Round($_.TotalVisibleMemorySize/1MB,2)}}"),
    ("create_folder", "make a new folder", "any", "mkdir <name>"),
    ("copy_file", "copy a file", "posix", "cp <src> <dst>"),
    ("copy_file", "copy a file", "windows", "Copy-Item <src> <dst>"),
    ("move_file", "move or rename a file", "posix", "mv <src> <dst>"),
    ("move_file", "move or rename a file", "windows", "Move-Item <src> <dst>"),
    ("delete_file", "delete a file (ask first)", "posix", "rm <file>"),
    ("delete_file", "delete a file (ask first)", "windows", "Remove-Item <file>"),
    ("archive", "zip a folder", "posix", "tar -czf out.tar.gz <folder>"),
    ("archive", "zip a folder", "windows", "Compress-Archive -Path <folder> -DestinationPath out.zip"),
    ("git_status", "see pending changes in a repo", "any", "git status"),
    ("python_version", "check which Python is active", "any",
     "python -c \"import sys;print(sys.executable);print(sys.version)\""),
    ("venv_activate", "activate a virtual environment", "posix", "source <venv>/bin/activate"),
    ("venv_activate", "activate a virtual environment", "windows", "<venv>\\Scripts\\Activate.ps1"),
    ("network_test", "check whether a host is reachable", "posix", "ping -c 4 <host>"),
    ("network_test", "check whether a host is reachable", "windows", "Test-NetConnection <host>"),
)

_FAMILY_ALIASES = {
    "cmd": "windows", "powershell": "windows", "pwsh": "windows",
    "bash": "posix", "zsh": "posix", "sh": "posix", "fish": "posix",
    "wsl": "posix", "dash": "posix",
}


def tool_shell_common_tasks(intent: Optional[str] = None) -> dict:
    """Returns ready-made, shell-native command recipes for common jobs.

    Use this when the user describes a goal in plain words ("clean up my disk",
    "find a big file", "why is it slow?") and you want the correct commands for
    the shell they are actually in — instead of guessing flags that may not
    exist. The recipes are starting points: adapt paths and names, and check
    risky ones with `tool_shell_safety_check` first.

    Args:
        intent: Optional filter keyword (e.g. "disk", "find", "process").
            Omit to list every recipe available for the current shell.

    Returns:
        dict with `shell`, `recipes` (list of {intent, description, command}),
        and `note`.
    """
    shell_kind = _active_shell_kind()
    family = _FAMILY_ALIASES.get(shell_kind, "posix")
    wanted = (intent or "").strip().lower()

    recipes = []
    for key, description, task_family, command in _COMMON_TASKS:
        if task_family not in ("any", family):
            continue
        if wanted and wanted not in key and wanted not in description.lower():
            continue
        recipes.append({
            "intent": key,
            "description": description,
            "command": command,
        })

    note = (
        f"Recipes are native to `{shell_kind}`. Replace <placeholders>. "
        "Check anything that writes or deletes with `tool_shell_safety_check` "
        "before running it."
    )
    if not recipes:
        note = (
            f"No recipe matched '{intent}' for shell `{shell_kind}`. Call "
            "`tool_shell_common_tasks()` with no argument to list them all."
        )

    return {"shell": shell_kind, "recipes": recipes, "note": note}


def _current_cwd(session: Any) -> str:
    """Safe `session.cwd()` — never raises into the tool return value."""
    try:
        return str(session.cwd())
    except Exception:
        return "?"


# ── PRIVILEGE ELEVATION ────────────────────────────────────────────────────
#
# The agent can ask for an elevated command. It NEVER receives, holds, or sees a
# password: the CLI prompts the human directly (hidden input / secure desktop),
# stores the unlocked channel in a process-global vault, and this tool just
# asks the vault to run. Every result is run through `redact_secrets` before it
# is returned, and the elevation request itself is ALWAYS surfaced to the user.

def _privilege_vault() -> Any:
    """Returns the process-global privilege vault, or None when unavailable."""
    try:
        import importlib
        mod = importlib.import_module(
            "lollms_client.apps.lollms_shell.privileged"
        )
        vault = getattr(sys, _PRIVILEGE_SYS_ATTR, None)
        if vault is not None:
            return vault
        getter = getattr(mod, "get_vault", None)
        return getter() if callable(getter) else None
    except Exception:
        return None


def _redact(text: str) -> str:
    """Scrubs credential-shaped content without importing the vault eagerly."""
    try:
        import importlib
        mod = importlib.import_module(
            "lollms_client.apps.lollms_shell.privileged"
        )
        return mod.redact_secrets(text)
    except Exception:
        return text


def tool_shell_privileged_status() -> dict:
    """Reports whether elevated execution is available / currently unlocked.

    Call this BEFORE asking for an elevated run so you know whether the user
    will be prompted for a password (or an OS admin consent dialog) and whether
    an earlier unlock is still valid. This tool never prompts and never runs a
    command.
    """
    vault = _privilege_vault()
    if vault is None:
        return {
            "available": False,
            "unlocked": False,
            "seconds_remaining": 0,
            "advice": (
                "Privilege elevation is not wired in this session. Tell the "
                "user to restart lollms-shell; do not claim you can elevate."
            ),
        }
    try:
        available = bool(vault.is_available())
        unlocked = bool(vault.is_unlocked())
        remaining = float(vault.seconds_remaining())
    except Exception as exc:  # pragma: no cover — vault is defensive
        return {
            "available": False,
            "unlocked": False,
            "seconds_remaining": 0,
            "advice": f"Elevation status check failed: {exc}",
        }

    if not available:
        advice = (
            "Elevation is impossible on this system (no sudo/UAC). Run "
            "lollms-shell from an administrator/root terminal instead."
        )
    elif unlocked:
        advice = (
            f"Elevation is UNLOCKED for ~{int(remaining)}s. Call "
            "`tool_shell_privileged_execute` directly — no new prompt."
        )
    else:
        advice = (
            "Elevation is available but LOCKED. Calling "
            "`tool_shell_privileged_execute` will prompt the USER to authorize "
            "(hidden password / OS consent dialog). You will never see the "
            "password."
        )
    return {
        "available": available,
        "unlocked": unlocked,
        "seconds_remaining": int(remaining),
        "advice": advice,
    }


def tool_shell_privileged_execute(
    command: str,
    explanation: Optional[str] = None,
    timeout_seconds: int = _DEFAULT_COMMAND_TIMEOUT_SECONDS,
) -> dict:
    """Runs ONE command with administrator/root rights, without seeing secrets.

    Use this ONLY when a normal `tool_shell_session_execute` failed because the
    operation needs elevation (the failure carried a `diagnosis` mentioning
    "needs higher privileges" / "permission denied" / "access is denied"),
    or when the task is inherently administrative (install a service, edit a
    protected file, write outside the user's home, manage drivers).

    The human is ALWAYS asked to authorize: the permission prompt/OS dialog is
    shown to the USER, never to you. The password (if any) is typed by the USER
    into a hidden prompt and is never placed in your context, a log, or the
    result. The elevated channel stays unlocked for a short window so a
    multi-step admin task does not prompt on every call.

    Args:
        command: The exact command to run elevated. Same shell conventions as
            `tool_shell_session_execute`.
        explanation: One-line, human-readable reason for the elevated run.
            Shown to the user in the authorization prompt.
        timeout_seconds: Safety timeout; default 120, hard-capped at 600.

    Returns:
        dict with `success`, `output`, `exit_code`, `cwd`, and `elevated`
        (bool). On refusal/timeout it returns a model-safe explanation.
    """
    if not command or not str(command).strip():
        return {
            "success": False,
            "elevated": False,
            "output": "Empty command — nothing to execute.",
            "exit_code": 1,
            "cwd": "?",
        }

    vault = _privilege_vault()
    if vault is None:
        return {
            "success": False,
            "elevated": False,
            "output": (
                "Privilege elevation is not available in this session. Do not "
                "retry; tell the user to restart lollms-shell, or run the "
                "command from an administrator/root terminal themselves."
            ),
            "exit_code": 1,
            "cwd": _current_cwd(_resolve_session()),
        }

    # Doctrinal gate: elevated commands ALWAYS require explicit human approval,
    # even when the channel is unlocked and even in `full_access`. The handler
    # is what actually obtains the password / triggers the OS consent dialog.
    handler = _resolve_confirm_handler()
    if handler is None:
        return {
            "success": False,
            "elevated": False,
            "output": (
                "No authorization handler is wired, so an elevated command "
                "cannot be safely approved. Refusing. Restart lollms-shell "
                "(the interactive REPL wires the handler)."
            ),
            "exit_code": 1,
            "cwd": _current_cwd(_resolve_session()),
        }
    request = {
        "elevated": True,
        "command": command,
        "explanation": (explanation or "").strip(),
        "unlocked": bool(vault.is_unlocked()),
    }
    try:
        decision, feedback = handler(request)
    except Exception as exc:  # pragma: no cover — defensive only
        _log.warning("[shell_session] elevation handler raised: %s", exc)
        return {
            "success": False,
            "elevated": False,
            "output": f"Authorization handler failed: {exc}",
            "exit_code": 1,
            "cwd": _current_cwd(_resolve_session()),
        }
    if str(decision).lower() not in ("allow", "always"):
        return {
            "success": False,
            "elevated": False,
            "output": (
                "Elevated command NOT run — the user declined or elevation "
                "could not be unlocked.\n"
                f"Detail: {_redact(str(feedback or 'Declined by user.'))}\n"
                "Do not retry the same command; ask the user how they want to "
                "proceed."
            ),
            "exit_code": 1,
            "cwd": _current_cwd(_resolve_session()),
        }

    try:
        bounded_timeout = max(1.0, min(float(timeout_seconds), _MAX_COMMAND_TIMEOUT_SECONDS))
    except (TypeError, ValueError):
        bounded_timeout = _DEFAULT_COMMAND_TIMEOUT_SECONDS

    result = vault.run(command, timeout=bounded_timeout)
    if result is None:
        return {
            "success": False,
            "elevated": False,
            "output": (
                "The elevated channel was locked or expired before the command "
                "ran. Call `tool_shell_privileged_execute` again to re-authorize."
            ),
            "exit_code": 1,
            "cwd": _current_cwd(_resolve_session()),
        }

    output, code = result
    code_int = int(code)
    session = vault.get_session()
    elevated_cwd = "?"
    if session is not None:
        try:
            elevated_cwd = str(session.cwd())
        except Exception:
            elevated_cwd = "?"

    payload: dict = {
        "success": code_int == 0,
        "elevated": True,
        "output": _redact(output),
        "exit_code": code_int,
        "cwd": elevated_cwd,
        "seconds_remaining": int(vault.seconds_remaining()),
    }
    if code_int != 0:
        payload["hint"] = (
            "The elevated command failed even with admin/root rights. Read the "
            "FIRST error line and explain it to the user in plain language; do "
            "not blindly retry."
        )
    return payload


# ── LCP LOADER ENTRY POINT ─────────────────────────────────────────────────

def init_tools_library(config: Optional[dict] = None) -> dict:
    """LCP loader entry point — returns the tool registry for this library.

    Schema shape mirrors the sibling toolsets under
    ``tools_bindings/lcp/default_tools/*`` so the LCP loader and the LLM
    binding both consume it without shims.
    """
    tools: dict = _build_core_tools()
    tools.update(_build_privilege_tools())
    return tools


def _build_privilege_tools() -> dict:
    """Elevated-execution tool surface (kept separate for readability)."""
    return {
        "tool_shell_privileged_status": {
            "description": (
                "Reports whether administrator/root execution is available and "
                "whether an earlier unlock is still active. Call this before "
                "asking for an elevated run. Never prompts and never executes."
            ),
            "function": tool_shell_privileged_status,
            "parameters_schema": {
                "type": "object",
                "properties": {},
                "required": [],
            },
        },
        "tool_shell_privileged_execute": {
            "description": (
                "Runs ONE command with administrator/root rights when a normal "
                "command failed due to insufficient privileges. The USER is "
                "always prompted to authorize (hidden password prompt or OS "
                "admin consent dialog) — you never see or handle the password. "
                "Use `tool_shell_privileged_status` first to check availability."
            ),
            "function": tool_shell_privileged_execute,
            "parameters_schema": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": (
                            "The exact command to run elevated; same shell "
                            "conventions as tool_shell_session_execute."
                        ),
                    },
                    "explanation": {
                        "type": "string",
                        "description": (
                            "One-line, human-readable reason for the elevated "
                            "run. Shown to the user in the authorization prompt."
                        ),
                    },
                    "timeout_seconds": {
                        "type": "integer",
                        "description": (
                            "Safety timeout in seconds. Default 120, hard-capped "
                            "at 600."
                        ),
                    },
                },
                "required": ["command"],
            },
        },
    }


def _build_core_tools() -> dict:
    """The four always-on persistent-shell tools."""
    return {
        "tool_shell_session_execute": {
            "description": (
                "Execute a shell command in the SAME persistent shell session. "
                "State (cwd, env vars, shell variables, activated venvs) is "
                "preserved across calls — like a real terminal. Use this for "
                "every shell command; prefer incremental commands over "
                "`A && B` chaining because each call keeps its state. "
                "Destructive commands (delete, format, shutdown, "
                "uninstall, etc.) are blocked until the user confirms. On "
                "failure the result includes `diagnosis` and `next_steps`."
            ),
            "function": tool_shell_session_execute,
            "parameters_schema": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": (
                            "The exact shell command to execute. Must be valid "
                            "syntax for the shell named in the ENVIRONMENT "
                            "CONTEXT block."
                        ),
                    },
                    "explanation": {
                        "type": "string",
                        "description": (
                            "One-line description of what the command does and "
                            "why. Optional; improves audit trails."
                        ),
                    },
                    "timeout_seconds": {
                        "type": "integer",
                        "description": (
                            "Safety timeout in seconds. Default 120, hard-capped "
                            "at 600. Raise only for known long-running operations."
                        ),
                    },
                },
                "required": ["command"],
            },
        },
        "tool_shell_safety_check": {
            "description": (
                "Classifies a shell command's risk WITHOUT running it: returns "
                "tier (read/write/destructive/catastrophic), the plain-language "
                "reasons, and whether the user must be asked first. Call this "
                "before any command whose effect is not obviously read-only."
            ),
            "function": tool_shell_safety_check,
            "parameters_schema": {
                "type": "object",
                "properties": {
                    "command": {
                        "type": "string",
                        "description": "The exact command you intend to run.",
                    },
                },
                "required": ["command"],
            },
        },
        "tool_shell_which": {
            "description": (
                "Checks whether a command/binary exists in the live shell's PATH "
                "before you use it, returning its resolved path or install "
                "guidance. Use before calling tools the user may not have "
                "(ffmpeg, rg, jq, docker, ...)."
            ),
            "function": tool_shell_which,
            "parameters_schema": {
                "type": "object",
                "properties": {
                    "name": {
                        "type": "string",
                        "description": "The binary/command name to look up.",
                    },
                },
                "required": ["name"],
            },
        },
        "tool_shell_common_tasks": {
            "description": (
                "Returns ready-made, shell-native command recipes for common "
                "jobs (list files, disk usage, find a file, running processes, "
                "copy/delete/zip, git status, venv activation, network test). "
                "Use when the user states a goal in plain words and you want "
                "correct syntax for THEIR shell instead of guessing flags."
            ),
            "function": tool_shell_common_tasks,
            "parameters_schema": {
                "type": "object",
                "properties": {
                    "intent": {
                        "type": "string",
                        "description": (
                            "Optional keyword filter (e.g. 'disk', 'find', "
                            "'process'). Omit to list every recipe."
                        ),
                    },
                },
                "required": [],
            },
        },
    }


__all__ = [
    "attach_session",
    "init_tools_library",
    "tool_shell_common_tasks",
    "tool_shell_privileged_execute",
    "tool_shell_privileged_status",
    "tool_shell_safety_check",
    "tool_shell_session_execute",
    "tool_shell_which",
]
