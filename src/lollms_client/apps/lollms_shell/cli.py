#!/usr/bin/env python3
"""
lollms_shell — Autonomous Shell Companion
=========================================

A companionable CLI copilot that turns natural-language instructions into
audited shell commands. Designed to sit beside the user in their terminal and
behave like a knowledgeable friend who knows how their machine is set up:

  * "list the files here"                     → ls -la
  * "copy report.pdf to ~/Documents"          → cp report.pdf ~/Documents/
  * "why is my disk full?"                    → df -h + du analysis + diagnosis
  * "activate the project venv and run tests" → activate + pytest

It is built on the same LollmsPersonality + Handbag architecture as
lollms_code, reusing the LCP `system_shell` tool set for execution. Unlike
lollms_code, it is NOT a file-editing agent: its domain is the shell itself.

Key behaviours:
  * The prompt header shows the LIVE current working directory each turn, plus
    the active Python virtual environment if one is loaded.
  * Project-local cognitive memory (per working directory) remembers durable
    shell facts across sessions (paths, aliases, past diagnoses).
  * Destructive commands are refused unless the user explicitly approves them
    in prose — even in full_access autonomy.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Any, Optional

from ascii_colors import ASCIIColors, trace_exception

from lollms_client import LollmsClient
from lollms_client.lollms_personality import LollmsPersonality
from lollms_client.lollms_personality.lollms_personality import CapabilityFlags
from lollms_client.lollms_types import EventMode, MSG_TYPE

# Persistent shell worker — makes `cd`, `set VAR`, `activate` etc. survive
# across tool calls. Imported lazily-safe (module has no side effects at
# import time besides stdlib imports).
from lollms_client.apps.lollms_shell.persistent_shell import (
    PersistentShellSession,
)

APP_NAME = "lollms_shell"
APP_VERSION = "1.0.0"
APP_CONFIG_DIR = Path.home() / ".lollms" / "lollms_shell"
APP_CONFIG_FILE = APP_CONFIG_DIR / "config.json"
APP_DEFAULT_HANDBAG_DIR = APP_CONFIG_DIR / "handbags"

# lollms_shell is *designed* to ship without a RAG database. The generic
# LollmsPersonality diagnostic ("RAG catalog is EMPTY — the agent WILL report
# 'no RAG database'") is meant to catch handbag misconfigurations — for this
# app there is nothing to configure. We install a narrow filter that drops ONLY
# that exact message (and its continuation line) so genuine warnings from
# [Handbag-SCAN], tool failures, config errors, etc. remain visible.
_RAG_EMPTY_WARNING_PREFIX = f"[{APP_NAME}] RAG catalog is EMPTY"
# Additional shapes of the same "no RAG" notice across the personality/handbag
# stack. lollms_shell intentionally has NO RAG — these are all noise to us.
_RAG_EMPTY_WARNING_FRAGMENTS = (
    _RAG_EMPTY_WARNING_PREFIX,
    # Handbag-SCAN: "⚠️ No 'rag/' directory under ..." (emoji may vary in
    # rendering — match the stable text after the emoji so we don't depend on
    # exact emoji byte sequences across terminals).
    "No 'rag/' directory under",
    "[Handbag] No 'rag/' folder",
    "is a RAG-free agent",
    # The LCP loader cannot see the handbag's tools/ folder (it is not in the
    # LCP search paths); the handbag loader mounts the tool instead. The mount
    # warning is noise for this app *because the tool IS loaded*, just via the
    # handbag path.
    "[LCP Mount] Library 'shell_session' not found",
)


class _DropShellRagEmptyWarning(logging.Filter):
    """Logging filter: drops lollms_shell's deliberately-empty-RAG notices only.

    Matches the family of "no RAG database" messages emitted by the personality
    and handbag loaders. lollms_shell ships without a `rag/` folder ON PURPOSE;
    the warning is intended for agents that lose their datastore, not for agents
    that never had one. All other diagnostics (tool errors, config failures,
    real tracebacks) pass through untouched.
    """

    def filter(self, record: logging.LogRecord) -> bool:
        try:
            msg = record.getMessage()
        except Exception:
            return True
        if not msg:
            return True
        return not any(frag in msg for frag in _RAG_EMPTY_WARNING_FRAGMENTS)


# -- STARTUP NOISE SUPPRESSION (console-level) -------------------------------
#
# [Handbag] / [LCP Mount] / [Personality-DBG] / config-resolver lines are
# emitted through ASCIIColors (direct console writes), NOT the logging module,
# so a logging.Filter cannot suppress them. We temporarily wrap stdout/stderr
# while the client and personality are constructed, dropping ONLY these known
# prefixes. Everything else passes through untouched.

_NOISE_LINE_PREFIXES = (
    "[Handbag]",
    "[Handbag-SCAN]",
    "[Personality-DBG]",
    "[LCP Mount]",
    "[LCP-Tools]",
    "[Config]",
    "[ConfigResolver]",
    "[config-resolver]",
    "[RAG]",
    "[rag]",
)


class _NoiseSuppressingStream:
    """Drops lines starting with a known-noise prefix; forwards everything else."""

    def __init__(self, wrapped):
        self._wrapped = wrapped
        self._buffer = ""

    def write(self, text):
        if not isinstance(text, str):
            return self._wrapped.write(text)
        self._buffer += text
        emitted = []
        while "\n" in self._buffer:
            line, self._buffer = self._buffer.split("\n", 1)
            if any(line.lstrip().startswith(p) for p in _NOISE_LINE_PREFIXES):
                continue
            emitted.append(line)
        if emitted:
            self._wrapped.write("\n".join(emitted) + "\n")
        return len(text)

    def flush(self):
        if self._buffer:
            if not any(self._buffer.lstrip().startswith(p) for p in _NOISE_LINE_PREFIXES):
                self._wrapped.write(self._buffer)
            self._buffer = ""
        try:
            self._wrapped.flush()
        except Exception:
            pass

    def __getattr__(self, name):
        return getattr(self._wrapped, name)


class _quiet_startup:
    """Context manager that silences known startup noise on stdout/stderr."""

    def __enter__(self):
        self._orig_out = sys.stdout
        self._orig_err = sys.stderr
        try:
            sys.stdout = _NoiseSuppressingStream(self._orig_out)
            sys.stderr = _NoiseSuppressingStream(self._orig_err)
        except Exception:
            pass
        return self

    def __exit__(self, *exc_info):
        for stream in (sys.stdout, sys.stderr):
            try:
                stream.flush()
            except Exception:
                pass
        sys.stdout = self._orig_out
        sys.stderr = self._orig_err
        return False


def _install_quiet_log_handler() -> None:
    """Route library logs through a filter that drops internal chatter.

    The LCP dispatcher's per-call warnings and the personality banners would
    otherwise leak into the shell output. `LOLLMS_VERBOSE=1` restores them.
    """
    if os.environ.get("LOLLMS_VERBOSE", "").strip().lower() in {"1", "true", "yes", "on"}:
        return
    try:
        from ascii_colors import ASCIIColors
    except Exception:
        return

    noisy = (
        "[LCP", "[App Builder]", "[Personality", "[AgentStreamState]",
        "[Handbag", "[SkillsManager",
    )

    class _QuietHandler:
        def handle(self, level, message, timestamp, exc_info=None, logger_name="root", **kwargs):
            text = str(message or "")
            if text.startswith(noisy):
                return
            try:
                print(text)
            except Exception:
                pass

        def close(self):
            return None

    try:
        ASCIIColors.clear_handlers()
        ASCIIColors.add_handler(_QuietHandler())
    except Exception:
        pass


def _silence_empty_rag_warning() -> None:
    """Installs the narrow RAG-empty-warning filter on ASCIIColors' logger (idempotent)."""
    try:
        logger = logging.getLogger("ASCIIColors")
    except Exception:
        return
    for existing in logger.filters:
        if isinstance(existing, _DropShellRagEmptyWarning):
            return
    logger.addFilter(_DropShellRagEmptyWarning())


def _find_project_root() -> Path:
    p = Path(__file__).resolve().parent
    for parent in [p] + list(p.parents):
        if (parent / "pyproject.toml").exists():
            return parent
    return Path.cwd().resolve()


PROJECT_ROOT = _find_project_root()
SRC_DIR = PROJECT_ROOT / "src"
if SRC_DIR.exists() and str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


# ── SOUL.md — SINGLE SOURCE OF TRUTH ───────────────────────────────────────
#
# Historically this module held an inline `SHELL_SYSTEM_PROMPT` constant that
# `ensure_handbag_structure()` wrote to the user's handbag SOUL.md on every
# launch, OVERWRITING any edit to the packaged file. That caused the actual
# doctrine the LLM sees to diverge from the packaged
# `default_handbag/SOUL.md` — e.g. an old doctrine that still told the model
# to call the stateless `tool_execute_shell_command`.
#
# Now the packaged `default_handbag/SOUL.md` is THE source of truth. The
# function below reads it from disk (in the installed package) so handbag
# refreshes always install the doctrine this release ships.
_SOUL_METADATA_HEADER = (
    "---\n"
    "name: lollms_shell\n"
    "author: ParisNeo\n"
    "category: system_administration\n"
    "description: A terse shell companion that runs native commands for the "
    "user's terminal, in one persistent shell session.\n"
    "---\n\n"
)


def _load_packaged_soul_body() -> str:
    """Reads the packaged SOUL.md body (without YAML front matter).

    Returns the doctrine text that must be installed into the handbag on
    every launch, or a minimal fallback if the file cannot be read.
    """
    soul_file = Path(__file__).resolve().parent / "default_handbag" / "SOUL.md"
    try:
        raw = soul_file.read_text(encoding="utf-8")
    except OSError as exc:
        ASCIIColors.warning(
            f"[CLI] Packaged SOUL.md not found at {soul_file}: {exc}. "
            f"Using a minimal fallback doctrine — the agent may be impaired."
        )
        return (
            "You are lollms_shell. Run every command via the tool "
            "`tool_shell_session_execute` in the SAME persistent shell session "
            "(state survives across calls). Conclude every reply with `<done/>`.\n"
        )

    # Strip leading YAML front matter (---\n...\n---\n) if present, keeping
    # only the doctinal body. The header we prepend is authoritative.
    if raw.lstrip().startswith("---"):
        lines = raw.splitlines(keepends=True)
        end_idx = None
        # Skip the opening '---' then scan for the closing '---'
        opening = None
        for i, line in enumerate(lines):
            if line.strip() == "---":
                if opening is None:
                    opening = i
                else:
                    end_idx = i
                    break
        if opening is not None and end_idx is not None:
            raw = "".join(lines[end_idx + 1:]).lstrip("\n")
    return raw


# ── SHELL / ENVIRONMENT DISCOVERY ──────────────────────────────────────────
#
# The parent-shell identification is AUTHORITATIVE via the process tree — env
# vars like PSModulePath are inherited and unreliable (a cmd.exe launched from
# a PowerShell session still carries PSModulePath, and so does a Python process
# started from cmd.exe if PowerShell was ever installed).

_SHELL_CACHE: dict[str, str] = {"shell": ""}

# Canonical internal shell identifiers used everywhere in this module.
#   "cmd"        → Windows cmd.exe
#   "powershell" → Windows PowerShell 5.x OR PowerShell 7+ (pwsh.exe)
#   "bash"       → GNU bash / git-bash / MSYS bash
#   "zsh"        → zsh
#   "fish"       → fish
#   "wsl"        → Windows Subsystem for Linux sh/bash launcher
#   "sh"         → bare POSIX sh (fallback)
_SHELL_PROCESS_NAMES = {
    "cmd.exe": "cmd",
    "powershell.exe": "powershell",
    "pwsh.exe": "powershell",
    "bash.exe": "bash",
    "zsh.exe": "zsh",
    "fish.exe": "fish",
    "wsl.exe": "wsl",
    "bash": "bash",
    "zsh": "zsh",
    "fish": "fish",
    "sh": "sh",
    "dash": "sh",
}


def _proc_name_from_pid_windows(pid: int) -> Optional[str]:
    """Returns the executable name (lowercase) for a Windows PID, or None."""
    try:
        # Get-CimInstance is fast, present on Win10+ (which the project supports).
        out = subprocess.run(
            [
                "powershell", "-NoProfile", "-NonInteractive",
                "-Command",
                f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').Name",
            ],
            capture_output=True, text=True, timeout=3, check=False,
        )
        name = (out.stdout or "").strip()
        return name.lower() if name else None
    except (OSError, subprocess.SubprocessError):
        return None


def _parent_pid_windows(pid: int) -> Optional[int]:
    """Returns the parent PID for a Windows PID, or None."""
    try:
        out = subprocess.run(
            [
                "powershell", "-NoProfile", "-NonInteractive",
                "-Command",
                f"(Get-CimInstance Win32_Process -Filter 'ProcessId={pid}').ParentProcessId",
            ],
            capture_output=True, text=True, timeout=3, check=False,
        )
        raw = (out.stdout or "").strip()
        return int(raw) if raw.isdigit() else None
    except (OSError, subprocess.SubprocessError, ValueError):
        return None


def _detect_shell_windows() -> str:
    """Walks up the parent-process chain until a known shell is found."""
    pid = os.getpid()
    for _ in range(8):  # bounded walk — never spin indefinitely
        parent = _parent_pid_windows(pid)
        if not parent or parent <= 0:
            break
        name = _proc_name_from_pid_windows(parent)
        if name and name in _SHELL_PROCESS_NAMES:
            detected = _SHELL_PROCESS_NAMES[name]
            # Distinguish WSL bash from native bash when possible.
            if detected == "bash" and name == "bash.exe":
                return "bash"
            return detected
        pid = parent
    # Fallback heuristics (best effort; the process-tree walk usually wins).
    if os.environ.get("WT_SESSION") and os.environ.get("PSModulePath"):
        return "powershell"
    if os.environ.get("PSModulePath"):
        return "powershell"
    return "cmd"


def _detect_shell_posix() -> str:
    """POSIX: SHELL env var is authoritative for interactive sessions."""
    shell_path = os.environ.get("SHELL", "")
    name = shell_path.rsplit("/", 1)[-1].lower() if shell_path else ""
    return _SHELL_PROCESS_NAMES.get(name, "sh")


def _active_shell() -> str:
    """Returns the canonical shell identifier (cached after first probe)."""
    if _SHELL_CACHE["shell"]:
        return _SHELL_CACHE["shell"]

    if platform.system() == "Windows":
        detected = _detect_shell_windows()
    else:
        detected = _detect_shell_posix()

    _SHELL_CACHE["shell"] = detected
    return detected


def _active_venv(session: Optional["PersistentShellSession"] = None) -> Optional[str]:
    """Returns the active Python virtual environment path, or None.

    Authoritative source is the WORKER shell's `VIRTUAL_ENV`/`CONDA_PREFIX`
    when a session is provided — `activate` / `deactivate` run *inside* the
    worker and never touch the Python REPL's `os.environ`. Reading
    `os.environ` directly would show a stale value and make the `(venv)`
    prompt prefix disagree with the actual shell state.

    Falls back to `os.environ` only when no session is available (very first
    banner render, or a broken session).
    """
    if session is not None:
        try:
            snap = session.snapshot_env(
                ("VIRTUAL_ENV", "CONDA_PREFIX", "VIRTUAL_ENV_PROMPT")
            )
        except Exception:
            snap = {}
        v = snap.get("VIRTUAL_ENV") or snap.get("CONDA_PREFIX")
        if v:
            return v
        # If the worker definitively has NO venv, do NOT fall back to
        # `os.environ`: the user may have DEACTIVATED a venv that Python
        # still remembers inheriting from its parent process. Announcing
        # `(venv)` there would be a lie.
        if snap or session is not None:
            # A successful snapshot (even empty) is authoritative.
            # On failure (`snap == {}`), we still prefer a clean "no venv".
            return None
    venv = os.environ.get("VIRTUAL_ENV") or os.environ.get("CONDA_PREFIX")
    if venv:
        return venv
    return None


def _disk_free_for(path: Path) -> tuple[Optional[int], Optional[int]]:
    """Returns (free_bytes, total_bytes) for the filesystem containing `path`.

    On Windows, `shutil.disk_usage` may raise for network shares or exotic
    mount points; we swallow that and return (None, None).
    """
    try:
        usage = shutil.disk_usage(str(path))
        return usage.free, usage.total
    except OSError:
        return None, None


def _human_bytes(n: Optional[int]) -> str:
    if n is None:
        return "?"
    for unit in ("B", "KB", "MB", "GB", "TB"):
        if n < 1024:
            return f"{n:.1f} {unit}"
        n /= 1024
    return f"{n:.1f} PB"


def _probe_tool(name: str) -> Optional[str]:
    """Returns the resolved path for `name` if it exists on PATH, else None."""
    try:
        return shutil.which(name)
    except (OSError, ValueError):
        return None


def _shell_syntax_guide(shell: str) -> str:
    """Per-shell cheat sheet for the LLM's system prompt.

    The goal is not to teach a seasoned developer — it is to prevent the LLM
    from emitting commands that are syntactically invalid in the shell it is
    actually inside. Windows shells are especially divergent.
    """
    if shell == "powershell":
        return (
            "**PowerShell (native).** Cmdlets use Verb-Noun and PascalCase. "
            "List: `Get-ChildItem` (alias `ls`, `dir`, `gci`). Read: `Get-Content` (alias `cat`, `type`). "
            "Sizes: `Get-ChildItem -Recurse | Measure-Object -Property Length -Sum`. "
            "Disk: `Get-PSDrive -PSProvider FileSystem` or `Get-Volume`. "
            "Processes: `Get-Process`. Kill: `Stop-Process -Id <pid>`. "
            "Env: `$env:NAME`. Path join: `Join-Path`. "
            "Pipes: real object pipelines — use `Where-Object`, `Select-Object`, `ForEach-Object`. "
            "NEVER use `dir /b`, `where /r`, `findstr` unless explicitly requested. "
            "Chain with `;` (sequential) or `&&` (if-success, PS7+ only; use `if ($?) { ... }` on PS5). "
            "Quote paths with `\"...\"`; escape with backtick `` ` ``."
        )
    if shell == "cmd":
        return (
            "**cmd.exe (native).** List: `dir` (use `dir /b` for bare names, `dir /s` recursive). "
            "Read: `type`. Find in files: `findstr`. Find files: `where /r <path> <pattern>`. "
            "Disk: `wmic logicaldisk get size,freespace,caption` (or `fsutil volume diskfree C:`). "
            "Processes: `tasklist`. Kill: `taskkill /PID <pid> /F`. "
            "Env: `%NAME%`. Path join: `%~dp0` for script dir, plain `\\` otherwise. "
            "Chain with `&&` (if-success) or `&` (always). NOT `;` (cmd treats `;` as a token separator, NOT a command separator). "
            "NEVER emit PowerShell cmdlets or bash flags — they will error out. "
            "Quote paths with `\"...\"`. Escape `%` as `%%` inside scripts, `^` for literal `& | < > ^`."
        )
    if shell in ("bash", "zsh", "sh", "wsl"):
        return (
            f"**{'Bash/Zsh' if shell in ('bash', 'zsh') else shell} (native POSIX).** "
            "List: `ls -la`. Read: `cat`. Find files in tree: `find . -name '*.py'`. "
            "Find text: `grep -r`. Disk: `df -h` (mount points) and `du -sh * | sort -h` (sizes). "
            "Processes: `ps aux` or `ps -ef`. Kill: `kill <pid>` / `kill -9 <pid>`. "
            "Env: `$NAME`. Path join: `/`. "
            "Chain with `&&` (if-success), `;` (always), `||` (if-fail). "
            "Quote with `'...'` for literal, `\"...\"` for expansion. "
            "If this is WSL, remember Windows drives are under `/mnt/c/…`."
        )
    if shell == "fish":
        return (
            "**fish shell (native).** Similar to bash but: `set -x VAR value` instead of `export`, "
            "no `$(...)` (use `(cmd)`), `set PATH $PATH /dir` for PATH. "
            "List/read/disk/ps commands are the same as bash. Chain with `;` or `and`/`or`."
        )
    return f"**{shell} (POSIX-like).** Prefer portable POSIX commands; verify flags if unsure."


def build_environment_context(
    cwd: Path,
    session: Optional["PersistentShellSession"] = None,
) -> str:
    """Builds the per-turn environment context block.

    This block is INJECTED INTO THE LLM'S SYSTEM PROMPT at every turn. It is
    designed to make the agent useful out of the box: it tells the model which
    shell it is in (and how that shell differs), what machine it is on, what
    dev tools are available, and how much disk / RAM is left right now.

    When `session` is provided, `VIRTUAL_ENV`, `CONDA_PREFIX`, and `PATH` are
    read from the **worker shell** — so `activate`, `deactivate`, `set VAR`,
    `export VAR` all show up on the very next turn (Python's `os.environ` is
    unaffected by those worker-side changes and would be stale).
    """
    is_windows = platform.system() == "Windows"
    shell = _active_shell()
    path_sep = "\\" if is_windows else "/"
    venv = _active_venv(session)
    session_env: dict[str, str] = {}
    if session is not None:
        try:
            session_env = session.snapshot_env()
        except Exception:
            session_env = {}

    # Disk facts for the CURRENT working directory drive — typically the one
    # the user cares about when asking "why is my disk full?".
    free_bytes, total_bytes = _disk_free_for(cwd)
    used_bytes = None
    if free_bytes is not None and total_bytes is not None and total_bytes > 0:
        used_bytes = total_bytes - free_bytes
        used_pct = (used_bytes / total_bytes) * 100.0
        disk_line = (
            f"- Disk (drive holding CWD): {_human_bytes(used_bytes)} used of "
            f"{_human_bytes(total_bytes)} ({used_pct:.0f}%), {_human_bytes(free_bytes)} free"
        )
    else:
        disk_line = "- Disk (drive holding CWD): (unavailable)"

    # Machine facts.
    try:
        cpu_count = os.cpu_count() or 0
    except Exception:
        cpu_count = 0
    arch = platform.machine() or "?"
    try:
        sys_ver = platform.version() or "?"
    except Exception:
        sys_ver = "?"

    # Detect a handful of dev tools. Probe using the WORKER's PATH when
    # available — otherwise `activate`'s PATH mutation wouldn't be reflected
    # (e.g. a venv-local `python` would still resolve to the global one).
    tool_probes = ["git", "python", "pip", "node", "gcc", "make", "rg", "curl", "jq"]
    worker_path = session_env.get("PATH") or ""
    if worker_path:
        # Split on the platform-appropriate separator and probe each entry.
        sep = ";" if is_windows else ":"
        pathexts = (
            session_env.get("PATHEXT", "").split(";")
            if is_windows else [""]
        )
        exts = [e.lower() for e in pathexts] or [""]
        found_tools: list[str] = []
        for tool in tool_probes:
            hit = None
            for entry in worker_path.split(sep):
                entry = entry.strip()
                if not entry:
                    continue
                for ext in exts:
                    cand = Path(entry) / (tool + ext)
                    try:
                        if cand.is_file():
                            hit = str(cand)
                            break
                    except OSError:
                        continue
                if hit:
                    break
            if hit:
                found_tools.append(tool)
        missing_tools = [t for t in tool_probes if t not in found_tools]
    else:
        found_tools = [t for t in tool_probes if _probe_tool(t)]
        missing_tools = [t for t in tool_probes if t not in found_tools]

    lines = [
        "=== ENVIRONMENT CONTEXT ===",
        f"- OS: {platform.system()} {platform.release()} (build {sys_ver}) | Arch: {arch} | CPUs: {cpu_count}",
        f"- Shell: `{shell}` | Path separator: `{path_sep}`",
        _shell_syntax_guide(shell),
        f"- Python: {platform.python_version()} | Executable: `{sys.executable}`",
        f"- CWD (resolve ALL relative paths against this): `{cwd}`",
    ]
    if venv:
        venv_prompt = session_env.get("VIRTUAL_ENV_PROMPT") or ""
        lines.append(
            f"- Active virtual env (IN THE SHELL, from the worker process): `{venv}`"
            + (f" | prompt: `{venv_prompt}`" if venv_prompt else "")
            + " — `python`, `pip`, `pytest` resolve here. "
            "Bypass with the absolute interpreter path above if needed."
        )
    else:
        lines.append(
            "- Active virtual env: (none in the shell worker) — "
            "the global Python is used. `activate`/`deactivate` performed in the "
            "shell update this on the NEXT turn."
        )
    try:
        user = os.getenv("USERNAME") or os.getenv("USER") or "user"
        lines.append(f"- User: `{user}`")
    except Exception:
        pass
    lines.append(disk_line)
    if found_tools:
        lines.append(f"- Dev tools available on PATH: {', '.join(found_tools)}")
    if missing_tools:
        lines.append(
            f"- Dev tools NOT found on PATH: {', '.join(missing_tools)} "
            f"(do NOT assume they exist; probe with `{'where' if shell == 'cmd' else 'Get-Command' if shell == 'powershell' else 'command -v'}` before use)"
        )

    lines.append(
        "=== HOW TO USE THIS BLOCK ===\n"
        "  · Emit ONLY commands that are syntactically valid in the shell named above.\n"
        "  · Read-only commands (list / read / disk / processes / find) — run freely.\n"
        "  · Destructive commands (delete, overwrite, move-onto-existing, format, diskpart,\n"
        "    shutdown, reg add, setx, package install) — ask the user in prose first.\n"
        "  · When diagnosing, run concrete diagnostic commands and interpret the numbers."
    )
    lines.append(
        "=== SHELL TOOLS (this exact set) ===\n"
        "  · tool_shell_session_execute(command, explanation?, timeout_seconds?)\n"
        "      Runs a command in the persistent shell. The normal execution tool.\n"
        "  · tool_shell_safety_check(command)\n"
        "      Classifies risk WITHOUT running: read / write / destructive /\n"
        "      catastrophic + plain-language reasons. Use before non-trivial commands.\n"
        "  · tool_shell_which(name)\n"
        "      Is the binary installed? Resolves it on THIS shell's PATH. Use before\n"
        "      any tool the user may not have (ffmpeg, rg, jq, docker, node, ...).\n"
        "  · tool_shell_common_tasks(intent?)\n"
        "      Correct native command for a common job (disk, find, processes, copy,\n"
        "      zip, git, venv, network). Use instead of guessing flags.\n"
        "  · tool_shell_privileged_status()\n"
        "      Is admin/root execution available, and is it already unlocked?\n"
        "  · tool_shell_privileged_execute(command, explanation?, timeout_seconds?)\n"
        "      Run ONE command with administrator/root rights. Use ONLY when a normal\n"
        "      command failed for lack of privileges (permission denied / access\n"
        "      denied) or the task is inherently administrative. The USER always\n"
        "      authorizes it and types the password themselves — you NEVER see,\n"
        "      request, or handle the password. Never ask the user for their password.\n"
        "  · Safe loop: safety_check -> which -> execute -> read `diagnosis` on failure\n"
        "    -> if it needs privileges, explain and use privileged_execute -> verify\n"
        "    the outcome. Failures return `diagnosis` + `next_steps`; use them to\n"
        "    explain the problem to a NON-PROFESSIONAL user in plain words.\n"
        "  · ANTI-HALLUCINATION (privileges):\n"
        "      - Never ask the user for a password, and never invent one.\n"
        "      - Never claim you are elevated unless privileged_status said\n"
        "        `unlocked: true` or privileged_execute returned `elevated: true`.\n"
        "      - Never claim a command succeeded without a result showing\n"
        "        `success: true`. No proof, no claim.\n"
        "      - If elevation is unavailable or declined, say so and stop — do not\n"
        "        pretend you worked around it."
    )
    lines.append("=== END ENVIRONMENT CONTEXT ===")
    return "\n".join(lines)


def _session_cwd(session: Optional["PersistentShellSession"]) -> Path:
    """Returns the WORKER shell's live cwd, or the REPL process cwd as fallback.

    The worker is the source of truth: a `cd ..` the agent runs via a tool
    changes the worker's cwd, and the REPL prompt must reflect that — otherwise
    the user sees the wrong directory and the agent sees a stale one.
    """
    if session is None:
        return Path.cwd()
    try:
        worker_cwd = session.cwd()
    except Exception:
        return Path.cwd()
    # Hardening: never let a stale `_last_cwd` / probe result leave us returning
    # a directory that no longer exists (e.g. after the shell deleted it).
    try:
        if not worker_cwd.is_dir():
            return Path.cwd()
    except OSError:
        return Path.cwd()
    return worker_cwd


_SESSION_ATTACHED = {"done": False}


def _wire_persistent_session_tool(
    session: "PersistentShellSession", config: "ShellAgentConfig"
) -> None:
    """Injects the session + confirm handler into every live shell_session module copy.

    The tool can be loaded by TWO loaders with different import mechanics:
      * the **LCP tools loader** — imports `<handbag>/tools/shell_session.py`
        as a standalone module (module name varies).
      * the **handbag loader** — imports the same file, usually as
        `lollms_shell_session_tool` or similar.
    Plus the **canonical** copy shipped with the package
    (`lollms_client.apps.lollms_shell.tools.shell_session`), which is the module
    that the handbag copy re-exports from when present.

    We attach to *all* of them so nothing depends on loader ordering. `attach_session`
    is idempotent: it just reassigns the module-level `_SESSION`/`_CONFIRM_HANDLER`
    globals, so calling it more than once is safe.
    """
    import importlib

    confirmed_handler = _make_confirm_handler(config)
    attached_any = False

    # 1. Canonical package module.
    try:
        from lollms_client.apps.lollms_shell.tools import shell_session as _canonical_mod
        attach = getattr(_canonical_mod, "attach_session", None)
        if callable(attach):
            attach(session, confirmed_handler)
            attached_any = True
    except ImportError:
        pass

    # 2. Every module in sys.modules that exposes BOTH `attach_session` AND
    #    `tool_shell_session_execute` — regardless of module name. The handbag
    #    loader imports `default_handbag/tools/shell_session.py` under a
    #    generated module name (e.g. `tool_shell_session_execute` or
    #    `lollms_shell_session_tool_<hash>`), so name-based matching alone
    #    misses the copy that the LLM actually dispatches to. Shape-based
    #    matching catches every copy.
    for mod_name, mod in list(sys.modules.items()):
        attach = getattr(mod, "attach_session", None)
        executor = getattr(mod, "tool_shell_session_execute", None)
        if not (callable(attach) and callable(executor)):
            continue
        try:
            attach(session, confirmed_handler)
            attached_any = True
        except Exception:
            pass

    # 3. If nothing was attached, try to import the handbag's copy directly.
    if not attached_any:
        try:
            tools_dir = Path(config.handbag_path).resolve() / "tools"
            shim = tools_dir / "shell_session.py"
            if shim.exists():
                spec = importlib.util.spec_from_file_location(
                    "lollms_shell_session_tool_hb", shim
                )
                if spec and spec.loader:
                    _mod = importlib.util.module_from_spec(spec)
                    spec.loader.exec_module(_mod)
                    sys.modules["lollms_shell_session_tool_hb"] = _mod
                    attach = getattr(_mod, "attach_session", None)
                    if callable(attach):
                        attach(session, confirmed_handler)
                        attached_any = True
        except (OSError, ImportError, AttributeError):
            pass

    if not attached_any:
        # Not fatal: `persistent_shell.get_active_session()` is the fallback
        # path used by every tool copy's `_resolve_session()`. Warn only when
        # debug, and never abort startup.
        if config.debug:
            ASCIIColors.warning(
                "[CLI] No shell_session module explicitly attached — relying on "
                "the process-global session registry instead. This is safe."
            )
        return

    _SESSION_ATTACHED["done"] = True


def _venv_name_for_prompt(session: Optional["PersistentShellSession"] = None) -> str:
    """Returns the active venv/conda env *label* (no parentheses), or ''.

    When a session is provided, the worker's env is authoritative — so
    `activate` / `deactivate` performed inside the persistent shell are
    reflected on the very next prompt render.

    Label resolution order (matches what real shells show):
      1. ``VIRTUAL_ENV_PROMPT`` — the shell's own chosen label, e.g. ``(myproj)``
         or ``(.venv)``. Honouring it keeps the prompt identical to the user's
         real terminal. Surrounding parentheses are stripped because the caller
         re-adds them.
      2. The venv directory name (``C:\\proj\\.venv`` -> ``.venv``).
    """
    venv = _active_venv(session)
    if not venv:
        return ""

    label = ""
    if session is not None:
        try:
            snap = session.snapshot_env(("VIRTUAL_ENV_PROMPT",))
            label = (snap.get("VIRTUAL_ENV_PROMPT") or "").strip()
        except Exception:
            label = ""
    if not label:
        label = (os.getenv("VIRTUAL_ENV_PROMPT") or "").strip()

    # `VIRTUAL_ENV_PROMPT` usually arrives already wrapped, e.g. `(myproj)`.
    label = label.strip().strip("()").strip()
    return label or Path(venv).name or ""


def _cwd_for_prompt(cwd: Optional[Path] = None) -> str:
    """CWD display used inside the shell prompt (real-shell style).

    Matches what the user's OWN terminal would show:
      * Windows cmd / PowerShell: the literal path ``C:\\Users\\…\\ai``.
        Windows shells NEVER collapse HOME to ``~`` — showing ``~`` there
        looks foreign and put users off in testing.
      * POSIX shells (bash/zsh/fish/sh/wsl): collapse ``$HOME`` to ``~``,
        matching what those prompts normally display.

    When `cwd` is provided (the worker's live cwd), it is used directly — this
    is how a `cd` performed by the agent surfaces in the prompt. When omitted,
    the REPL process's cwd is used (startup / fallbacks only).
    """
    cwd = cwd if cwd is not None else Path.cwd()
    shell = _active_shell()

    # Windows shells (cmd / powershell / native bash-in-windows without WSL):
    # show the real Windows path — no `~` collapsing.
    if platform.system() == "Windows" and shell in ("cmd", "powershell"):
        return str(cwd)

    try:
        rel = cwd.relative_to(Path.home())
        rel_str = str(rel).replace("\\", "/")
        return "~" if rel_str in ("", ".") else f"~/{rel_str}"
    except ValueError:
        return str(cwd)


def _build_shell_prompt(session: Optional["PersistentShellSession"] = None) -> str:
    """Builds a prompt string that MATCHES the detected shell.

    `session` is the persistent shell worker — its `cwd()` is authoritative,
    so a `cd` performed by the agent through the worker tool is reflected in
    the user's next prompt. When session is None we fall back to `Path.cwd()`
    (startup rendering).

    The `(venv)` prefix is ALSO resolved from the worker: `activate` /
    `deactivate` run inside the persistent session and MUST show up here on
    the next turn.
    """
    shell = _active_shell()
    venv_name = _venv_name_for_prompt(session)
    prefix = f"({venv_name}) " if venv_name else ""
    cwd_display = _cwd_for_prompt(_session_cwd(session))
    user = os.getenv("USER") or os.getenv("USERNAME") or "user"
    hostname_env = os.getenv("HOSTNAME") or platform.node().split(".")[0] or "host"

    # The robot marks this prompt as lollms-shell, NOT the user's real terminal.
    # It is placed FIRST so it survives long paths / narrow windows.
    if shell == "powershell":
        body = f"PS {cwd_display}> "
    elif shell == "cmd":
        body = f"{cwd_display}> "
    elif shell == "fish":
        body = f"{user}@{hostname_env} {cwd_display}> "
    else:  # bash / zsh / sh / wsl
        suffix = "# " if user == "root" else "$ "
        body = f"{user}@{hostname_env}:{cwd_display}{suffix}"

    return f"🤖 {prefix}{body}"

def _ansi_enabled() -> bool:
    """True when the terminal can render ANSI colour (VT-guarded on Windows).

    On a legacy Windows console that cannot process VT sequences, emitting SGR
    codes makes the console REPAINT lines (visible as duplicated output). When
    the guard says no, the shell prints plain text instead.
    """
    import os as _os
    import sys as _sys
    if _os.environ.get("NO_COLOR"):
        return False
    if _os.environ.get("FORCE_COLOR"):
        return True
    if not (_sys.stdout and getattr(_sys.stdout, "isatty", lambda: False)()):
        return False
    if _sys.platform.startswith("win"):
        try:
            import ctypes
            k32 = ctypes.windll.kernel32
            h = k32.GetStdHandle(-11)  # STD_OUTPUT_HANDLE
            mode = ctypes.c_uint32()
            if not k32.GetConsoleMode(ctypes.c_void_p(h), ctypes.byref(mode)):
                return False
            ENABLE_VIRTUAL_TERMINAL_PROCESSING = 0x0004
            if mode.value & ENABLE_VIRTUAL_TERMINAL_PROCESSING:
                return True
            return bool(k32.SetConsoleMode(
                ctypes.c_void_p(h),
                mode.value | ENABLE_VIRTUAL_TERMINAL_PROCESSING,
            ))
        except Exception:
            return False
    return True


def _paint(text: str, *styles: str) -> str:
    """Wrap ``text`` in ANSI SGR codes for the given simple style names."""
    if not _ansi_enabled():
        return text
    codes = {
        "bold": "1", "dim": "2", "italic": "3", "underline": "4",
        "red": "31", "green": "32", "yellow": "33", "blue": "34",
        "magenta": "35", "cyan": "36", "white": "37",
        "bright_red": "91", "bright_green": "92", "bright_yellow": "93",
        "bright_blue": "94", "bright_magenta": "95", "bright_cyan": "96",
        "bright_white": "97",
    }
    seq = ";".join(c for c in (codes.get(s.strip().lower()) for s in styles) if c)
    if not seq:
        return text
    return f"\x1b[{seq}m{text}\x1b[0m"


#: Partial XML tool-call fragments that must never reach the terminal — they
#: arrive mid-stream, so a "line starts with <" test is not enough.
_SHELL_MARKUP_FRAGMENT_RE = re.compile(
    r"</?[A-Za-z_][A-Za-z0-9_.-]*\s*>?"          # <tag>, </tag, <tag attr>,
    r"|</?[A-Za-z_][A-Za-z0-9_.-]*\s*=\s*\"?"     # <tag attr=
    r"|_[A-Za-z][A-Za-z0-9_.-]*>"                 # mangled `_name>` fragment
    r"|^>\s*\S+.*>$"                              # `>cargo build …>`
    r"|^</?\s*$"                                  # bare `<`, `</`
    r"|<round|<processing|</processing|</artifact|<artifact",
    re.IGNORECASE,
)


def _looks_like_markup_fragment(text: str) -> bool:
    """True when `text` is (part of) an XML tool-call / markup tag."""
    if not text:
        return True
    if text.startswith("```"):
        return True
    return bool(_SHELL_MARKUP_FRAGMENT_RE.search(text))


#: State for the daemon stdin reader that lets the user steer a running turn.
_midturn_stop: Optional[threading.Event] = None
_midturn_thread: Optional[threading.Thread] = None


def _start_midturn_reader(personality: LollmsPersonality) -> None:
    """Read stdin on a background thread while the agent works.

    Typed lines are queued via ``personality.inject_user_message(...)`` and
    delivered to the model on the next round of the current turn. Mirrors the
    app-builder's mid-turn steering.
    """
    global _midturn_stop, _midturn_thread
    stop = threading.Event()
    _midturn_stop = stop

    def _reader() -> None:
        while not stop.is_set():
            try:
                line = input()
            except (EOFError, KeyboardInterrupt):
                return
            except Exception:
                return
            text = str(line).strip()
            if not text:
                continue
            try:
                personality.inject_user_message(text)
            except Exception:
                pass
            try:
                ASCIIColors.magenta(f"  ↳ queued for next round: {text}")
            except Exception:
                pass

    thread = threading.Thread(target=_reader, name="lollms-shell-stdin", daemon=True)
    _midturn_thread = thread
    thread.start()


def _stop_midturn_reader() -> None:
    global _midturn_stop, _midturn_thread
    stop, _midturn_stop = _midturn_stop, None
    if stop is not None:
        stop.set()
    _midturn_thread = None


def _render_turn_diagnostics(result: dict, started_at: float) -> None:
    """Print the compact end-of-turn summary (same voice as app-builder)."""
    rounds = int(result.get("rounds", 0) or 0)
    tool_calls = result.get("tool_calls") or []
    elapsed = max(0.0, time.monotonic() - started_at)
    parts = [f"{rounds} round(s)", f"{len(tool_calls)} tool call(s)", f"{elapsed:.1f}s"]

    health = result.get("context_health")
    if isinstance(health, dict) and health.get("max_tokens"):
        used = health.get("used_tokens", 0)
        max_tokens = health.get("max_tokens", 0)
        pct = health.get("fill_percentage")
        if pct is None and max_tokens:
            pct = round(used / max_tokens * 100, 1)
        parts.append(f"context {used:,}/{max_tokens:,} ({pct}%)")

    summary = "  ·  ".join(parts)
    try:
        ASCIIColors.rich_print(f"[dim]  ⏱  {summary}[/dim]")
    except Exception:
        try:
            _write_stdout(f"  ⏱  {summary}\n")
        except Exception:
            pass


def _print_panel(
    content: str,
    title: Optional[str] = None,
    border_style: str = "",
) -> None:
    """Prints a framed block, degrading to plain text instead of staying silent.

    ``ASCIIColors.panel()`` RETURNS the framed block as a string -- it does not
    print it. Calling it without printing the result silently swallowed the
    startup banner, the destructive-command authorization prompt, and the
    doctor/memory reports. This helper is the single emit point so an upstream
    API change can only degrade to plain text, never to silence.
    """
    rendered = ""
    try:
        rendered = ASCIIColors.panel(
            content, title=title, border_style=border_style
        ) or ""
    except Exception:
        rendered = ""
    try:
        if rendered:
            sys.stdout.write(rendered + "\n")
        else:
            if title:
                sys.stdout.write(title + "\n")
            sys.stdout.write(content + "\n")
        sys.stdout.flush()
    except Exception:
        pass


def _render_startup_banner(
    config: "ShellAgentConfig",
    personality: LollmsPersonality,
    session: Optional["PersistentShellSession"] = None,
):
    """One-shot startup block: sober key/value list (same voice as app-builder)."""
    venv = _active_venv(session)
    shell = _active_shell()

    rows: list[tuple[str, str]] = []
    rows.append(("Shell", shell))
    if venv:
        try:
            venv_display = f"~{os.sep}{Path(venv).relative_to(Path.home())}"
        except ValueError:
            venv_display = venv
        rows.append(("Env", venv_display))
    else:rows.append(("Env", "(no virtualenv active)"))
    rows.append(("Model", f"{config.active_model_name} ({config.active_binding_name})"))
    persona_name = getattr(personality, "name", None) or "Shell Agent"

    rows.append(
        (
            "Agent",
            f"{persona_name} (personality bound to {config.active_model_name})",
        )
    )


    free_b, total_b = _disk_free_for(Path.cwd())
    if free_b is not None and total_b:
        used = total_b - free_b
        pct = (used / total_b) * 100.0
        rows.append(
            ("Disk", f"{_human_bytes(used)} used / {_human_bytes(total_b)} ({pct:.0f}%)")
        )
    rows.append(("CWD", _cwd_for_prompt()))
    rows.append(
        ("Mode", f"shell={config.shell_autonomy_level.upper()} (destructive commands need approval)")
    )

    width = max((len(k) for k, _ in rows), default=8)
    body = [f"  {k.ljust(width)} : {v}" for k, v in rows]

    if _ansi_enabled():
        try:
            rule = _paint("=" * 64, "cyan")
            title = _paint("  lollms_shell - interactive session", "bold", "cyan")
            body = [
                f"  {_paint(k.ljust(width), 'cyan')} : {v}" for k, v in rows
            ]
            hint = f"  Type {_paint('/help', 'yellow')} for commands, {_paint('/exit', 'yellow')} to leave."
            _write_stdout("\n".join([rule, title, rule, *body, rule, hint, rule]) + "\n")
            return
        except Exception:
            pass

    rule = "=" * 64
    _write_stdout(
        "\n".join(
            [rule, "  lollms_shell - interactive session", rule, *body, rule,
             "  Type /help for commands, /exit to leave.", rule]
        )
        + "\n"
    )


# ── CONFIG ─────────────────────────────────────────────────────────────────

class ShellAgentConfig:
    """Configuration for lollms_shell, reusing the Universal Two-Tier Profile system."""

    def __init__(self):
        self.llm_binding_profiles: dict[str, dict[str, Any]] = {}
        self.llm_model_profiles: dict[str, dict[str, Any]] = {}

        # Voice modalities (used by --audio). Loaded the same way as the LLM
        # profiles: from the canonical env/config sources, never from our JSON.
        self.tts_binding_profiles: dict[str, dict[str, Any]] = {}
        self.tts_model_profiles: dict[str, dict[str, Any]] = {}
        self.stt_binding_profiles: dict[str, dict[str, Any]] = {}
        self.stt_model_profiles: dict[str, dict[str, Any]] = {}

        # Spoken wake/summon word for 'hold' ↔ 'resume' in voice mode.
        self.voice_wake_word: str | None = None

        self.active_profile: str | None = None
        self.max_reasoning_steps: int = 20
        self.temperature: float = 0.2
        self.max_tokens_per_turn: int = 4096
        self.context_compaction_threshold: float = 0.85

        self.reasoning_effort: Optional[str] = None
        self.dynamic_effort: bool = False

        self.enable_shell_execution: bool = True
        # Dedicated shell companion: run read-only commands freely. The
        # DESTRUCTIVE-COMMAND doctrine (SOUL.md) is enforced *in addition*
        # to the tool gate — see `_make_confirm_handler`.
        self.shell_autonomy_level: str = "full_access"
        # Privilege elevation. When enabled, the agent may ask to run a command
        # with admin/root rights; the USER always authorizes and authenticates,
        # and the password never reaches the model (see `privileged.py`).
        self.enable_privileged_execution: bool = True
        # How long an unlocked elevation channel stays valid. Short enough that
        # an abandoned terminal does not remain root-capable.
        self.privilege_session_ttl_seconds: int = 900
        self.enable_memory: bool = True
        self.handbag_path: str = str(APP_DEFAULT_HANDBAG_DIR / "default_shell")

        self.show_tool_calls: bool = True
        self.debug: bool = False

        # How many lines of a tool's output the console shows before collapsing
        # to head+tail. Listings (`dir`, `ls`, `git log`) are the answer the
        # user asked for, so the default is generous; set it higher (or to 0
        # for "never truncate") in the config JSON if you want more.
        self.max_output_lines: int = 200

    @property
    def active_profile_alias(self) -> str:
        if self.active_profile and self.active_profile in self.llm_model_profiles:
            return self.active_profile
        for alias, prof in self.llm_model_profiles.items():
            if prof.get("is_default"):
                return alias
        if self.llm_model_profiles:
            return next(iter(self.llm_model_profiles))
        return "default"

    @property
    def active_model_name(self) -> str:
        alias = self.active_profile_alias
        prof = self.llm_model_profiles.get(alias, {})
        return prof.get("model_name") or "default"

    @property
    def active_binding_name(self) -> str:
        alias = self.active_profile_alias
        prof = self.llm_model_profiles.get(alias, {})
        b_alias = prof.get("binding_profile_name") or prof.get("binding_alias")
        b_data = self.llm_binding_profiles.get(b_alias, {}) if b_alias else {}
        return b_data.get("binding_name") or prof.get("binding_name") or "ollama"

    @classmethod
    def load(cls, cli_args: argparse.Namespace) -> "ShellAgentConfig":
        config = cls()
        APP_CONFIG_DIR.mkdir(parents=True, exist_ok=True)

        PROFILE_DATA_KEYS = (
            "llm_binding_profiles", "llm_model_profiles",
            "tts_binding_profiles", "tts_model_profiles",
            "stt_binding_profiles", "stt_model_profiles",
        )

        # 1. Preferences from JSON (never profile data)
        if APP_CONFIG_FILE.exists():
            try:
                file_config = json.loads(APP_CONFIG_FILE.read_text(encoding="utf-8"))
                for key, val in file_config.items():
                    if key in PROFILE_DATA_KEYS:
                        continue
                    if hasattr(config, key):
                        setattr(config, key, val)
            except (OSError, json.JSONDecodeError) as e:
                if config.debug:
                    ASCIIColors.warning(f"Failed to read config file: {e}")

        # 2. Resolve profiles from canonical config sources
        from lollms_client.lollms_config_cli_env import (
            load_env_file,
            load_yaml_file,
            load_json_file,
            _descend_into_entry,
            _flatten_dict_to_env,
            _extract_bindings_from_env,
            _extract_profiles_from_env,
            _load_existing_env_to_map,
        )

        resolved_env = dict(os.environ)
        explicit_config = getattr(cli_args, "config_path", None)

        if explicit_config:
            p = Path(explicit_config).expanduser()
            if not p.exists():
                raise FileNotFoundError(f"Configuration file not found: {p}")
            try:
                if p.suffix == ".env":
                    resolved_env.update(load_env_file(p))
                elif p.suffix == ".json":
                    data = _descend_into_entry(load_json_file(p), None)
                    resolved_env.update(_flatten_dict_to_env(data))
                elif p.suffix in (".yaml", ".yml"):
                    resolved_env.update(_flatten_dict_to_env(load_yaml_file(p)))
            except (OSError, ValueError) as e:
                if config.debug:
                    ASCIIColors.warning(f"Failed to parse {p}: {e}")
        else:
            resolved_env.update(_load_existing_env_to_map())

        for modality in ("llm", "tts", "stt"):
            prefix = modality.upper()
            bindings = _extract_bindings_from_env(prefix, resolved_env)
            profiles = _extract_profiles_from_env(prefix, bindings, resolved_env)
            setattr(config, f"{modality}_binding_profiles", bindings)
            setattr(config, f"{modality}_model_profiles", profiles)

        # 3. CLI profile override
        explicit_profile = (
            getattr(cli_args, "llm_profile", None)
            or getattr(cli_args, "profile", None)
        )
        if explicit_profile:
            selected_alias = str(explicit_profile).strip()
            if selected_alias and selected_alias not in config.llm_model_profiles:
                lowered = selected_alias.lower()
                for known in config.llm_model_profiles:
                    if known.lower() == lowered:
                        selected_alias = known
                        break
            if selected_alias in config.llm_model_profiles:
                config.active_profile = selected_alias
            else:
                ASCIIColors.warning(
                    f"[CLI] --llm-profile '{explicit_profile}' unknown. "
                    f"Available: {list(config.llm_model_profiles.keys())}"
                )

        # Fallback scaffolding if config is empty
        if not config.llm_binding_profiles:
            config.llm_binding_profiles["default"] = {
                "binding_name": "ollama",
                "binding_config": {"host_address": "http://localhost:11434"},
                "is_default": True,
            }
        if not config.llm_model_profiles:
            fallback_binding_alias = next(iter(config.llm_binding_profiles))
            config.llm_model_profiles["default"] = {
                "binding_profile_name": fallback_binding_alias,
                "binding_alias": fallback_binding_alias,
                "is_default": True,
                "forced_context_size": 8192,
            }

        if cli_args.max_steps:
            config.max_reasoning_steps = cli_args.max_steps
        if cli_args.temperature is not None:
            config.temperature = cli_args.temperature
        if cli_args.max_tokens:
            config.max_tokens_per_turn = cli_args.max_tokens
        if getattr(cli_args, "reasoning_effort", None):
            config.reasoning_effort = cli_args.reasoning_effort
        if getattr(cli_args, "dynamic_effort", False):
            config.dynamic_effort = True
        if cli_args.debug is not None:
            config.debug = cli_args.debug
        if cli_args.no_shell_execution:
            config.enable_shell_execution = False
        if getattr(cli_args, "no_elevation", False):
            config.enable_privileged_execution = False
        if getattr(cli_args, "elevation_ttl", None):
            config.privilege_session_ttl_seconds = max(60, int(cli_args.elevation_ttl))
        if cli_args.shell_autonomy:
            config.shell_autonomy_level = cli_args.shell_autonomy
        if cli_args.no_memory:
            config.enable_memory = False
        if cli_args.handbag_path:
            config.handbag_path = str(Path(cli_args.handbag_path).resolve())
        return config

    def _resolve_modality(self, modality: str) -> dict[str, Any] | None:
        """Resolves one voice modality (tts/stt) from the loaded profiles.

        Returns {binding_name, host_address, model_name, verify_ssl, api_key,
        voice_id} or None when the modality is not configured.
        """
        bindings = getattr(self, f"{modality}_binding_profiles", None) or {}
        profiles = getattr(self, f"{modality}_model_profiles", None) or {}
        if not bindings or not profiles:
            return None
        chosen_alias = None
        for alias, prof in profiles.items():
            if prof.get("is_default"):
                chosen_alias = alias
                break
        if chosen_alias is None:
            chosen_alias = next(iter(profiles))
        profile = profiles.get(chosen_alias, {})
        b_alias = (
            profile.get("binding_profile_name")
            or profile.get("binding_alias")
        )
        if not b_alias or b_alias not in bindings:
            b_alias = next(iter(bindings))
        b_profile = bindings.get(b_alias, {})
        b_config = b_profile.get("binding_config", {}) or {}
        return {
            "binding_name": b_profile.get("binding_name") or "",
            "host_address": b_config.get("host_address", ""),
            "model_name": profile.get("model_name") or b_config.get("model_name", ""),
            "verify_ssl": b_config.get("verify_ssl_certificate", False),
            "api_key": b_config.get("service_key") or b_config.get("api_key") or "",
            "voice_id": b_config.get("voice_id") or profile.get("voice_id") or "",
        }

    def has_audio(self) -> bool:
        """True when BOTH a TTS and an STT modality are configured."""
        return bool(self._resolve_modality("tts") and self._resolve_modality("stt"))

    def save(self):
        APP_CONFIG_DIR.mkdir(parents=True, exist_ok=True)
        PROFILE_KEYS = (
            "llm_binding_profiles", "llm_model_profiles",
            "tts_binding_profiles", "tts_model_profiles",
            "stt_binding_profiles", "stt_model_profiles",
        )
        data = {
            k: v for k, v in self.__dict__.items()
            if not k.startswith("_") and k not in PROFILE_KEYS
        }
        try:
            APP_CONFIG_FILE.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
        except OSError as e:
            ASCIIColors.warning(f"Failed to save config: {e}")


# ── CLIENT + PERSONALITY SETUP ─────────────────────────────────────────────

# Destructive-command patterns. The SOUL.md doctrine tells the LLM to ask the
# user in prose before running one of these, but belt-and-suspenders: the
# confirm handler ALSO intercepts them and forces a prompt even when the
# autonomy level is `full_access`. This protects against LLM drift and against
# an over-eager ShoULD-not line in a custom handbag.
_DESTRUCTIVE_CMD_PATTERNS = re.compile(
    r"(^|[;&|`\n])\s*("
    r"rm|rmdir|del|erase|remove-item|rm\b|"       # file/dir deletion
    r"mv|move|rename|ren|move-item|"              # moving onto existing paths
    r"mkfs|format|diskpart|fdisk|parted|dd|"      # disk operations
    r"shutdown|reboot|halt|restart-computer|stop-computer|"
    r"reg\s+(add|delete|import|load)|setx|"        # registry / env changes
    r"sc\s+(create|delete|config|stop)|net\s+(user|localgroup)|"
    r"takeown|icacls|chmod|chown|"                # permissions
    r"pip\s+uninstall|npm\s+uninstall|apt\s+(remove|purge)|choco\s+uninstall|"
    r"winget\s+uninstall|scoop\s+uninstall"        # package removal
    r")\b",
    re.IGNORECASE,
)


def _looks_destructive(command: str) -> bool:
    """True if the command matches a destructive pattern (see pattern list)."""
    if not command:
        return False
    return bool(_DESTRUCTIVE_CMD_PATTERNS.search(command))


def _elevation_vault(config: ShellAgentConfig):
    """Returns (lazily created) the process-global privilege vault, or None.

    The vault is created ONCE and published on `sys` so every tool module copy
    resolves the SAME unlocked channel. When privilege execution is disabled in
    config, we return None and elevation is reported as unavailable.
    """
    if not getattr(config, "enable_privileged_execution", True):
        return None
    try:
        from lollms_client.apps.lollms_shell import privileged as _priv
    except ImportError:
        return None
    vault = _priv.get_vault()
    if vault is None:
        vault = _priv.PrivilegeVault(
            ttl_seconds=getattr(config, "privilege_session_ttl_seconds", 900)
        )
        _priv.set_vault(vault)
    return vault


def _authorize_elevated(request: dict, config: ShellAgentConfig) -> tuple[str, str]:
    """Human authorization + vault unlock for ONE elevated request.

    Security invariants enforced here (and only here):
      * The password is never stored in this module, never logged, never
        returned, never placed in the model's context.
      * A non-interactive session can never silently elevate.
      * If the channel is already unlocked we skip the password but STILL ask
        the human to authorize this specific command.
    """
    command = str(request.get("command", ""))
    explanation = str(request.get("explanation", "") or "").strip()

    vault = _elevation_vault(config)
    if vault is None:
        return "reject", (
            "Privileged execution is disabled in this configuration, so no "
            "elevated command can run. Tell the user they can enable it with "
            "`enable_privileged_execution: true` in the lollms-shell config."
        )

    interactive = bool(
        sys.stdin and hasattr(sys.stdin, "isatty") and sys.stdin.isatty()
    )
    if not interactive:
        return "reject", (
            "Non-interactive session: an elevated command cannot be authorized, "
            "so it is refused. Run lollms-shell interactively to elevate."
        )

    already_unlocked = False
    try:
        already_unlocked = bool(vault.is_unlocked())
    except Exception:
        already_unlocked = False

    _print_panel(
        f"[bold cyan]Elevated command:[/bold cyan] [yellow]{command or '(see request)'}[/yellow]\n"
        + (f"[dim]Reason:[/dim] {explanation}\n" if explanation else "")
        + (
            "[dim]An ADMINISTRATOR/ROOT channel is already unlocked this session.[/dim]"
            if already_unlocked
            else "[dim]This requires administrator/root rights. You will be asked "
                 "to authenticate.\nYour password is never shown to the assistant.[/dim]"
        ),
        title="[bold magenta]🔐 PRIVILEGE ELEVATION — authorize[/bold magenta]",
        border_style="magenta",
    )
    try:
        choice = input("  Authorize elevated execution? [y]es / [n]o (default n): ").strip().lower()
    except (EOFError, KeyboardInterrupt):
        print()
        return "reject", "Elevation cancelled by user."
    if choice not in ("y", "yes"):
        return "reject", "User declined elevated execution."

    if already_unlocked:
        return "allow", ""

    try:
        ok, message = vault.unlock(shell_kind=_active_shell())
    except (EOFError, KeyboardInterrupt):
        print()
        return "reject", "Elevation cancelled by user."
    except Exception as exc:  # pragma: no cover — unlock is defensive
        return "reject", f"Elevation failed: {exc}"
    if not ok:
        return "reject", message
    remaining = 0
    try:
        remaining = int(vault.seconds_remaining())
    except Exception:
        remaining = 0
    ASCIIColors.green(
        f"  ✓ Elevation unlocked for ~{remaining}s. The password was consumed "
        f"and is not stored anywhere in the assistant context."
    )
    return "allow", ""


def _make_confirm_handler(config: ShellAgentConfig):
    """Confirmation callback for LCP tool execution.

    Three responsibilities:
      1. **Doctrinal safety net** — destructive commands ALWAYS prompt, even
         in `full_access` mode. This is the belt to SOUL.md's suspenders.
      2. **Autonomy bridge** — in `full_access`, non-destructive commands are
         auto-approved without prompting. In `safe`/`strict`, the tool itself
         gates them and calls us.
      3. **Privilege elevation** — an elevated request ALWAYS prompts and is
         the ONLY place a password is ever read. It is read with hidden input
         (or delegated to the OS secure desktop on Windows) inside
         `privileged.PrivilegeVault.unlock`, stored only in the vault, and
         never returned, logged, or placed in the model's context.
    """
    #: The gate can fire twice for the same call; never print the running line
    #: twice in a row for the same command.
    _last_approved: list[str] = [""]

    def _announce_running(subject: str) -> None:
        if not subject or subject == _last_approved[0]:
            return
        _last_approved[0] = subject
        ASCIIColors.rich_print(
            f"  [bright_black]·[/bright_black] [cyan]running[/cyan] [bold]{subject}[/bold]"
        )

    def _handler(*args, **kwargs) -> tuple[str, str]:
        request: dict = {}
        if len(args) >= 1 and isinstance(args[0], dict):
            request = args[0]
        elif kwargs:
            request = kwargs
        command = request.get("command", "") or request.get("code", "")
        if not command and len(args) >= 1 and not isinstance(args[0], dict):
            command = str(args[0])

        # ── Elevated path: ALWAYS authorize, then unlock the vault ──
        if request.get("elevated"):
            return _authorize_elevated(request, config)

        # In full_access, non-destructive commands flow through silently —
        # but print one compact "running <cmd>" line so a long build is
        # visibly running instead of silence.
        if config.shell_autonomy_level == "full_access" and not _looks_destructive(command):
            _announce_running(" ".join(str(command).split())[:120])
            return "allow", ""

        # Non-interactive: refuse anything that would have prompted.
        if not sys.stdin or not hasattr(sys.stdin, "isatty") or not sys.stdin.isatty():
            return "reject", "Non-interactive environment: cannot prompt; refusing."

        title = (
            "[bold red]⚠️ DESTRUCTIVE COMMAND — confirm[/bold red]"
            if _looks_destructive(command)
            else "[bold yellow]🛡️ Execution Authorization[/bold yellow]"
        )
        _print_panel(
            f"[bold cyan]Command:[/bold cyan] [yellow]{command or '(see request)'}[/yellow]\n"
            f"[dim]The agent wants to run this in your shell.[/dim]",
            title=title,
            border_style="red" if _looks_destructive(command) else "yellow",
        )
        while True:
            try:
                choice = input("  Authorize? [y]es / [n]o (default n): ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                print()
                return "reject", "Execution cancelled by user."
            if choice in ("y", "yes"):
                _announce_running(" ".join(str(command).split())[:120])
                return "allow", ""
            if choice in ("", "n", "no"):
                return "reject", "User declined execution."
            ASCIIColors.yellow("  Invalid choice. Enter y or n.")

    return _handler


_FORBIDDEN_SHELL_TOOL_NAMES = (
    "tool_execute_shell_command",
    "tool_execute_shell_command_prompt",
)


def _prune_personality_tools(personality: LollmsPersonality, config: "ShellAgentConfig") -> None:
    """Removes stateless shell tools from the personality's LLM-facing registries.

    The personality constructor (`LollmsPersonality.from_handbag`) re-discovers
    tools via its own scan, so pruning only `client.tools.*` at `create_client()`
    time is insufficient — the personality may re-register stateless shell tools.
    This runs AFTER construction and scrubs every plausible attribute:

      * ``_discovered_tools`` dict
      * ``_available_tools`` dict
      * ``_tool_registry`` dict
      * the per-call discovery result (via ``personality._discover_tools(None, [])``)
      * any other dict-valued attribute whose keys match forbidden names

    Idempotent, defensive.
    """
    pruned: list[str] = []

    def _scrub(mapping: Any, label: str) -> None:
        if not isinstance(mapping, dict):
            return
        for name in list(mapping.keys()):
            if name in _FORBIDDEN_SHELL_TOOL_NAMES:
                try:
                    del mapping[name]
                    pruned.append(f"{label}:{name}")
                except Exception:
                    pass

    # Direct attribute sweep (the concrete attribute names the personality
    # uses in this codebase, plus a broad sweep of dict-valued attributes for
    # future-proofing).
    for attr in list(vars(personality).keys()):
        val = getattr(personality, attr, None)
        if isinstance(val, dict):
            _scrub(val, attr)

    # `_discover_tools` returns the CURRENT map the chat loop will use — after
    # our direct attribute sweep it may still contain the forbidden names
    # because it caches internally; scrub the result once more.
    try:
        discovered = personality._discover_tools(None, [])  # type: ignore[attr-defined]
        _scrub(discovered, "_discover_tools")
    except (AttributeError, TypeError, RuntimeError):
        pass

    if pruned and config.debug:
        ASCIIColors.warning(
            f"[CLI] Pruned stateless shell tool(s) from personality registries: "
            f"{', '.join(pruned)}"
        )


def _verify_tool_wiring(expected_session: "PersistentShellSession") -> None:
    """Sanity-check that `tool_shell_session_execute` resolves the real session.

    Runs a no-op invocation of the tool as the LLM would call it, and asserts
    that:
      * the tool sees a session at all (not the "no session attached" error),
      * the tool returned cwd equal to the live worker cwd.

    Failure is LOUD and NON-debug-gated — a silent wiring failure leaves the
    user facing "no persistent shell session is attached" on every command.
    Every resolution path (`sys` attribute, persistent_shell registry,
    module-local `_SESSION`, per-copy attachments) is independently checked
    so the diagnostic pinpoints WHICH link broke.
    """
    # Gather a fingerprint of every resolution source we depend on.
    import sys as _sys

    sys_attr_present = hasattr(_sys, "_lollms_shell_active_session")
    try:
        from lollms_client.apps.lollms_shell import persistent_shell as _ps
        registry_present = _ps.get_active_session() is expected_session
    except Exception:
        registry_present = False

    # Attempt the same call the LLM will make.
    tool_result = None
    tool_error: Optional[str] = None
    try:
        from lollms_client.apps.lollms_shell.tools import shell_session as _canon
        tool_result = _canon.tool_shell_session_execute("", explanation="startup-wiring-check")
    except Exception as e:
        tool_error = str(e)

    # Success criteria: the tool must NOT return our wiring-bug marker.
    wiring_failed = (
        tool_result is None
        or not isinstance(tool_result, dict)
        or "No persistent shell session is attached" in str(tool_result.get("output", ""))
    )

    if not wiring_failed:
        if sys_attr_present and registry_present:
            return  # All good — silent success, no noise on the happy path.
        # Tool works but one registry source is missing — non-fatal but worth a
        # short note so future divergence is caught early.
        ASCIIColors.info(
            "[CLI] ℹ️  Persistent shell tool operational"
            + ("" if sys_attr_present else " (sys attribute missing — atypical)")
            + ("" if registry_present else " (persistent_shell registry mismatch)")
        )
        return

    # ── LOUD FAILURE ──
    _print_panel(
        "[bold red]The persistent shell tool cannot see the session.[/bold red]\n\n"
        f"sys._lollms_shell_active_session present : {sys_attr_present}\n"
        f"persistent_shell.get_active_session() ok : {registry_present}\n"
        f"tool call raised                         : {tool_error or '(no)'}\n"
        f"tool returned                            : {tool_result}\n\n"
        "Shell commands will fail with 'No persistent shell session attached'\n"
        "until this is fixed. Likely causes:\n"
        "  · the installed handbag's tools/shell_session.py is a stale copy\n"
        "    from a previous release (delete it — it will be re-seeded);\n"
        "  · a loader imported shell_session under an unexpected module name\n"
        "    that bypassed attach_session; restart lollms-shell to retry.",
        title="[bold red]⚠️  SHELL TOOL WIRING FAILED[/bold red]",
        border_style="red",
    )


def _rewrite_forbidden_tool_references(text: str) -> str:
    """Rewrites any mention of the stateless tool name in text to our tool name.

    Two things happen inside a running agent that references the wrong tool:
      (a) The doctrine itself was written using the old name — rewriting the
          prompt makes the doctrine consistent with the mounted tool.
      (b) Any leftover context (pinned lessons, memory, previous-turn history
          continued across the session) may name the old tool. Rewriting the
          system prompt prevents it from resurfacing to the LLM.

    Args:
        text: the system prompt (or any string) to rewrite.

    Returns:
        the text with `tool_execute_shell_command` replaced by
        `tool_shell_session_execute`, and `tool_execute_shell_command_prompt`
        similarly rewritten. The longer name is rewritten first to avoid
        partial-match corruption.
    """
    if not text:
        return text or ""
    # Longer name FIRST — otherwise `tool_execute_shell_command_prompt`
    # becomes `tool_shell_session_execute_prompt` (a nonexistent tool).
    text = text.replace(
        "tool_execute_shell_command_prompt", "tool_shell_session_execute"
    )
    text = text.replace("tool_execute_shell_command", "tool_shell_session_execute")
    return text


def _prune_foreign_shell_tools(client: LollmsClient, config: "ShellAgentConfig") -> None:
    """Removes any *statically spawned* shell tool from the client's registry.

    The LCP binding's default-toolset scan can pre-register `system_shell`
    before our `mount_tool_library_if_absent("shell_session")` runs, and in
    some client paths the mount happens on the library object AFTER the
    LLM-facing tool list was already captured. This function prunes every
    plausible registry (`client.tools.available_tools`, `.tools`,
    `.mounted_libraries[...]`, tool-name mappings) so the LLM only ever sees
    `tool_shell_session_execute`.

    Idempotent and defensive — any missing/renamed attribute is skipped.
    """
    forbidden = {
        "tool_execute_shell_command",
        "tool_execute_shell_command_prompt",
    }
    pruned: list[str] = []

    def _scrub(mapping: Any, label: str) -> None:
        if not isinstance(mapping, dict):
            return
        for name in list(mapping.keys()):
            if name in forbidden:
                try:
                    del mapping[name]
                    pruned.append(f"{label}:{name}")
                except Exception:
                    pass

    tools_binding = getattr(client, "tools", None)
    if tools_binding is None:
        return

    for attr in (
        "available_tools",
        "tools",
        "tool_registry",
        "_tools",
        "_available_tools",
        "_tool_registry",
        "tools_dict",
    ):
        _scrub(getattr(tools_binding, attr, None), attr)

    # Each mounted library also has its own tool surface — scrub those too.
    libs = getattr(tools_binding, "mounted_libraries", None) or {}
    if isinstance(libs, dict):
        for lib_name, lib in list(libs.items()):
            for attr in ("tools", "available_tools", "_tools", "TOOLS"):
                _scrub(getattr(lib, attr, None), f"{lib_name}.{attr}")

    if pruned:
        msg = ", ".join(pruned)
        if config.debug:
            ASCIIColors.warning(
                f"[CLI] Removed static shell tool(s) from the LLM registry: {msg} "
                f"(persistent session tool is authoritative)."
            )
        else:
            ASCIIColors.info(
                f"[CLI] ⛔ Stripped stateless shell tool(s) ({msg}) — "
                f"only tool_shell_session_execute remains."
            )


def _handbag_tools_dir(config: "ShellAgentConfig") -> Optional[Path]:
    """Returns the handbag's `tools/` directory if it exists, else None.

    The handbag-resident `tools/shell_session.py` exposes the persistent
    shell tool. It must be added to the LCP `tools_folders` BEFORE the client
    is constructed so the loader discovers it.
    """
    try:
        tools_dir = Path(config.handbag_path).resolve() / "tools"
    except (OSError, ValueError):
        return None
    if tools_dir.is_dir() and any(tools_dir.glob("*.py")):
        return tools_dir
    return None



def _registered_shell_tools(client) -> set:
    """Returns the names of our 4 shell tools already registered on the client."""
    wanted = {
        "tool_shell_session_execute",
        "tool_shell_safety_check",
        "tool_shell_which",
        "tool_shell_common_tasks",
        "tool_shell_privileged_status",
        "tool_shell_privileged_execute",
    }
    found = set()
    binding = getattr(client, "tools", None)
    if binding is None:
        return found
    for attr in ("discovered_tools", "available_tools", "tools", "_tools", "_available_tools"):
        mapping = getattr(binding, attr, None)
        if isinstance(mapping, dict):
            found.update(name for name in mapping if name in wanted)
        elif isinstance(mapping, (list, tuple)):
            for item in mapping:
                name = item.get("name") if isinstance(item, dict) else None
                if name in wanted:
                    found.add(name)
    return found


def _ensure_shell_session_library(client, config) -> None:
    """Makes the persistent-shell tools available without spurious warnings.

    ``shell_session`` ships as a FLAT FILE (``<handbag>/tools/shell_session.py``),
    which the name-based ``mount_tool_library`` API cannot resolve (it looks for
    a ``shell_session/`` DIRECTORY). The handbag loader already registers all
    four tools, so we only act when something is genuinely missing — never
    emitting the misleading "[LCP Mount] not found" warning.
    """
    already = _registered_shell_tools(client)
    if len(already) >= 6:
        if config.debug:
            ASCIIColors.success(
                "[CLI] shell_session tools already registered by the handbag loader."
            )
        return

    binding = getattr(client, "tools", None)
    if binding is None:
        return

    resolves_as_dir = False
    try:
        finder = getattr(binding, "_find_library_dir", None)
        if callable(finder):
            candidate = finder("shell_session")
            resolves_as_dir = bool(candidate) and candidate.is_dir()
    except Exception:
        resolves_as_dir = False

    if resolves_as_dir:
        try:
            if hasattr(binding, "mount_tool_library_if_absent"):
                binding.mount_tool_library_if_absent("shell_session")
            else:
                binding.mount_tool_library("shell_session")
            if config.debug:
                ASCIIColors.success("[CLI] shell_session library mounted (directory layout).")
        except (AttributeError, OSError, RuntimeError) as exc:
            ASCIIColors.warning(f"[CLI] Could not mount shell_session: {exc}")
        return

    if config.debug:
        missing = {
            "tool_shell_session_execute",
            "tool_shell_safety_check",
            "tool_shell_which",
            "tool_shell_common_tasks",
        } - already
        ASCIIColors.warning(
            f"[CLI] Shell tools not registered ({', '.join(sorted(missing))}). "
            f"Ensure the handbag tools folder is in the LCP tools_folders."
        )


def create_client(config: ShellAgentConfig) -> LollmsClient:
    active_model_alias = config.active_profile_alias
    active_model_profile = config.llm_model_profiles.get(active_model_alias, {})
    binding_alias = (
        active_model_profile.get("binding_profile_name")
        or active_model_profile.get("binding_alias")
    )
    if not binding_alias or binding_alias not in config.llm_binding_profiles:
        for prof in config.llm_model_profiles.values():
            if prof.get("is_default"):
                binding_alias = prof.get("binding_profile_name") or prof.get("binding_alias")
                break
    if not binding_alias or binding_alias not in config.llm_binding_profiles:
        if config.llm_binding_profiles:
            binding_alias = next(iter(config.llm_binding_profiles))

    binding_profile = config.llm_binding_profiles.get(binding_alias, {}) if binding_alias else {}
    binding_config = binding_profile.get("binding_config", {}).copy()

    active_model_name = active_model_profile.get("model_name") or config.active_model_name
    active_binding_name = binding_profile.get("binding_name") or config.active_binding_name

    llm_config: dict[str, Any] = {
        "model_name": active_model_name,
        "host_address": binding_config.get("host_address", "http://localhost:11434"),
        "verify_ssl_certificate": binding_config.get("verify_ssl_certificate", False),
    }
    if binding_config.get("service_key"):
        llm_config["service_key"] = binding_config["service_key"]

    import lollms_client as _lc_pkg
    package_root = Path(_lc_pkg.__file__).resolve().parent
    default_tools_path = package_root / "tools_bindings" / "lcp" / "default_tools"
    tools_folders: list[str] = [str(default_tools_path)] if default_tools_path.exists() else []

    # Register the handbag's `tools/` folder — this is where our persistent
    # `shell_session.py` lives. Without this line, the LCP loader never sees
    # our stateful tool and the agent keeps using the stateless `system_shell`
    # one (which spawns a throwaway subprocess per call and cannot `cd`).
    handbag_tools = _handbag_tools_dir(config)
    if handbag_tools is not None:
        tools_folders.append(str(handbag_tools))

    lollms_system_dir = (Path.home() / ".lollms_client").resolve()
    lollms_system_dir.mkdir(parents=True, exist_ok=True)

    confirm_handler = _make_confirm_handler(config)
    # `system_shell` is DELIBERATELY DISABLED. lollms_shell ships its own
    # stateful `shell_session` tool; the stateless `system_shell` toolset
    # spawns a fresh subprocess per call, so `cd` / `set VAR` / `activate`
    # would not survive between calls — exactly the bug we removed.
    # `disabled: True` is the LCP tools binding's documented opt-out signal;
    # additionally `_prune_foreign_shell_tools` scrubs any residue that
    # slips into the LLM-facing registry after personality construction.
    host_tool_configs: dict[str, dict[str, Any]] = {
        "system_shell": {
            "disabled": True,
            "autonomy_level": config.shell_autonomy_level,
            "confirm_handler": confirm_handler,
        },
    }

    client_kwargs: dict[str, Any] = {
        "tools_binding_name": "lcp",
        "tools_binding_config": {
            "tools_folders": tools_folders,
            "host_tool_configs": host_tool_configs,
            "confirm_handler": confirm_handler,
            "system_dir": str(lollms_system_dir),
            "cwd": str(lollms_system_dir),
        },
        "system_dir": str(lollms_system_dir),
        "debug": config.debug,
    }

    if config.llm_binding_profiles and config.llm_model_profiles:
        client_kwargs["llm_binding_profiles"] = config.llm_binding_profiles
        client_kwargs["llm_model_profiles"] = config.llm_model_profiles
    else:
        client_kwargs["llm_binding_name"] = active_binding_name
        client_kwargs["llm_binding_config"] = llm_config

    # Voice modalities (--audio): mount TTS and STT bindings when configured.
    for modality in ("tts", "stt"):
        try:
            resolved = config._resolve_modality(modality)
            if not resolved:
                continue
            modality_config: dict[str, Any] = {
                "host_address": resolved["host_address"],
                "model_name": resolved["model_name"],
                "verify_ssl_certificate": resolved["verify_ssl"],
                "system_dir": str(lollms_system_dir),
                "cwd": str(lollms_system_dir),
            }
            if resolved["api_key"]:
                modality_config["service_key"] = resolved["api_key"]
            if resolved.get("voice_id"):
                modality_config["voice_id"] = resolved["voice_id"]
            client_kwargs[f"{modality}_binding_name"] = resolved["binding_name"]
            client_kwargs[f"{modality}_binding_config"] = modality_config
            if config.debug:
                ASCIIColors.info(
                    f"[CLI] ✅ {modality.upper()} binding '{resolved['binding_name']}' mounted."
                )
        except (KeyError, ValueError, OSError) as e:
            ASCIIColors.warning(f"[CLI] Failed to configure {modality.upper()} binding: {e}")

    client = LollmsClient(**client_kwargs)
    try:
        client.enable_fast_token_estimate()
    except Exception:
        pass

    if client.tools:
        # Resolve the persistent-shell library WITHOUT the noisy
        # name-based mount (which cannot find a flat-file library and
        # prints a misleading '[LCP Mount] not found' warning).
        _ensure_shell_session_library(client, config)
        # Remove any stateless shell tool that slipped into the registry
        # during client construction.
        _prune_foreign_shell_tools(client, config)

    return client


def ensure_handbag_structure(config: ShellAgentConfig):
    handbag_path = Path(config.handbag_path).resolve()
    default_handbag_path = (APP_DEFAULT_HANDBAG_DIR / "default_shell").resolve()
    is_default = handbag_path == default_handbag_path
    handbag_path.mkdir(parents=True, exist_ok=True)
    soul_path = handbag_path / "SOUL.md"

    if is_default:
        # The packaged `default_handbag/SOUL.md` is the SINGLE SOURCE OF TRUTH.
        # We do NOT keep an inline copy here anymore: an inline constant silently
        # shadowed every fix to the packaged file and shipped an outdated
        # doctrine (e.g. telling the LLM to use the stateless
        # `tool_execute_shell_command` instead of the persistent
        # `tool_shell_session_execute`).
        soul_content = _SOUL_METADATA_HEADER + _load_packaged_soul_body()
        try:
            installed_bytes = soul_path.read_bytes() if soul_path.exists() else b""
        except OSError:
            installed_bytes = b""
        if installed_bytes != soul_content.encode("utf-8"):
            backup = soul_path.with_suffix(".md.bak")
            try:
                if soul_path.exists():
                    shutil.copy2(soul_path, backup)
            except OSError:
                backup = None
            soul_path.write_text(soul_content, encoding="utf-8")
            ASCIIColors.info(
                "[CLI] Refreshed handbag SOUL.md doctrine"
                + (f" (previous copy backed up to {backup.name})" if backup else "")
                + "."
            )
    else:
        if not soul_path.exists():
            ASCIIColors.warning(f"[CLI] Custom handbag at {handbag_path} has no SOUL.md. Creating baseline.")
            name = handbag_path.name.replace("_", " ").title()
            soul_path.write_text(
                f'---\nname: "{name}"\nauthor: "User"\ncategory: "custom"\n'
                f'description: "Custom shell personality for {name}."\n---\n\n'
                f"You are {name}, a specialized shell copilot.\n",
                encoding="utf-8",
            )

    (handbag_path / "tools").mkdir(exist_ok=True)
    (handbag_path / "skills").mkdir(exist_ok=True)
    (handbag_path / "memory").mkdir(exist_ok=True)

    # Copy the packaged `tools/shell_session.py` into the handbag. This is the
    # persistent-session shell tool. We FORCE-OVERWRITE it whenever the
    # installed copy differs from the packaged one — otherwise a stale copy
    # from an earlier install would silently shadow every fix to the tool
    # (module-level `_SESSION` shipped BEFORE the process-global registry
    # fallback was added would keep claiming "no session attached" even
    # though `main()` publishes one). Only for the *default* handbag; a
    # custom handbag keeps whatever session tool the user installed.
    try:
        dest_tools = handbag_path / "tools"
        dest_tools.mkdir(exist_ok=True)
        packaged_tools = Path(__file__).resolve().parent / "default_handbag" / "tools"
        if packaged_tools.is_dir():
            for src_file in packaged_tools.glob("*.py"):
                dst_file = dest_tools / src_file.name
                try:
                    if not dst_file.exists():
                        shutil.copy2(src_file, dst_file)
                    elif is_default:
                        # Content-hash compare; overwrite when the installed
                        # shim is stale (a prior release of the tool).
                        src_bytes = src_file.read_bytes()
                        try:
                            dst_bytes = dst_file.read_bytes()
                        except OSError:
                            dst_bytes = b""
                        if src_bytes != dst_bytes:
                            backup = dst_file.with_suffix(dst_file.suffix + ".bak")
                            try:
                                shutil.copy2(dst_file, backup)
                            except OSError:
                                backup = None
                            shutil.copy2(src_file, dst_file)
                            ASCIIColors.info(
                                f"[CLI] Refreshed handbag tool '{dst_file.name}'"
                                + (f" (previous copy backed up to {backup.name})" if backup else "")
                                + "."
                            )
                except OSError as inner:
                    if config.debug:
                        ASCIIColors.warning(f"[CLI] Could not seed {dst_file.name}: {inner}")
    except OSError as e:
        ASCIIColors.warning(f"[CLI] Could not seed handbag tools: {e}")


def create_shell_personality(
    config: ShellAgentConfig,
    client: LollmsClient,
    session: Optional["PersistentShellSession"] = None,
) -> LollmsPersonality:
    ASCIIColors.rich_print("\n[bold cyan]🔧 Initializing shell companion...[/bold cyan]")

    ASCIIColors.rich_print("  [dim]📂 Ensuring handbag structure...[/dim]", end="")
    ensure_handbag_structure(config)
    ASCIIColors.rich_print(" [green]✓[/green]")

    # Wire the persistent shell session into the handbag-provided tool. This
    # is what makes `cd`, `set VAR`, `activate` etc. survive between calls.
    if session is not None:
        _wire_persistent_session_tool(session, config)

    caps = CapabilityFlags(
        enable_sub_agents=False,
        enable_model_switching=False,
        enable_skill_creation=False,
        enable_skill_loading=False,
        # Workspace tools (tool_write_file / read_file / list_files / find_files
        # / grep_*) are ENABLED. Without them the shell agent had no way to write
        # a file except `python -c "open(...).write(...)"` inside a cmd string,
        # where quoting mangles the payload and a failed append is silent — so
        # it re-read the file, saw an unchanged line count, and retried the same
        # command 8+ times. `personality.workspace_path` is seeded just below, so
        # the `_resolved_workspace` precondition for these tools is satisfied.
        enable_workspace_tools=True,
        allow_computer_use=False,
        skills_mode="off",
        enable_image_generation=False,
        enable_image_editing=False,
        enable_tts=False,
        enable_stt=False,
    )

    ASCIIColors.rich_print("  [dim]🧠 Loading handbag & building personality...[/dim]", end="")
    personality = LollmsPersonality.from_handbag(config.handbag_path, lollms_client=client)
    personality.drone_name = "lollms_shell"
    personality.lollms_client = client
    personality.capabilities = caps
    personality.max_tokens_per_turn = config.max_tokens_per_turn
    personality.debug_mode = config.debug

    # Inject per-turn environment block (CWD + shell + venv). Refreshed each turn
    # by run_interactive() so a `cd` performed by the agent (via the persistent
    # shell worker) is reflected in the next prompt AND in the agent's view.
    # We seed with the WORKER's cwd when a session is wired, falling back to
    # the REPL process cwd only if no session exists.
    seed_cwd = _session_cwd(session) if session is not None else Path.cwd()
    # Sanity: `_session_cwd` may return a mangled path if the shell misbehaved.
    # Require absolute + existing dir; otherwise default to the REPL's cwd.
    try:
        if not seed_cwd.is_absolute() or not seed_cwd.exists() or not seed_cwd.is_dir():
            seed_cwd = Path.cwd()
    except OSError:
        seed_cwd = Path.cwd()

    # HARD PRUNE: any stateless shell tool that survived the earlier registry
    # cleanup (the personality constructor re-discovers tools AFTER
    # `create_client()` prunes) MUST NOT reach the LLM. Otherwise the model
    # will use `tool_execute_shell_command` (fresh subprocess, `cd` lost) and
    # conclude — correctly! — that state does not persist, contradicting the
    # doctrine. We scrub every registry the personality exposes AND any
    # prompt fragment that still references the forbidden tool name.
    _prune_personality_tools(personality, config)

    env_context = build_environment_context(seed_cwd, session=session)
    if "=== ENVIRONMENT CONTEXT ===" not in personality.system_prompt:
        personality.system_prompt += "\n\n" + env_context

    # Also scrub the injected doctrine itself: if the system prompt currently
    # references the forbidden tool (e.g. leftover context from a previous
    # launch that used an old SOUL.md), rewrite it in place so the model has
    # no reason to choose the wrong tool.
    personality.system_prompt = _rewrite_forbidden_tool_references(
        personality.system_prompt or ""
    )

    # The workspace_path property calls .mkdir() with parents=True on whatever
    # we pass — a garbage seed (echo-polluted path) would raise WinError 123
    # and abort startup. lollms_shell does not need a real workspace tree, so
    # falling back to the REPL's cwd is always acceptable.
    try:
        personality.workspace_path = seed_cwd
    except (OSError, ValueError) as e:
        if config.debug:
            ASCIIColors.warning(f"[CLI] workspace_path seed rejected ({e}); using REPL cwd.")
        try:
            personality.workspace_path = Path.cwd()
        except (OSError, ValueError):
            pass
    ASCIIColors.rich_print(f" [green]✓[/green] [dim]({personality.name})[/dim]")

    # ── Project-local memory (per working directory) ──
    if config.enable_memory:
        ASCIIColors.rich_print("  [dim]💾 Initializing shell memory...[/dim]", end="")
        try:
            from lollms_client.lollms_memory import LollmsMemoryManager, MemoryConfig

            proj_tag = Path.cwd().name or "shell"
            memory_db = Path.home() / ".lollms" / "lollms_shell" / "memory" / f"{proj_tag}.db"
            memory_db.parent.mkdir(parents=True, exist_ok=True)

            personality.memory_manager = LollmsMemoryManager(
                db_path=f"sqlite:///{memory_db}",
                owner_id=f"shell_{proj_tag}",
                config=MemoryConfig(working_token_budget=1500),
            )
            try:
                personality.memory_manager.deduplicate_all()
            except Exception:
                pass
            ASCIIColors.rich_print(f" [green]✓[/green] [dim]({memory_db.name})[/dim]")
        except (ImportError, OSError, RuntimeError, ValueError) as e:
            ASCIIColors.rich_print(" [red]✗[/red]")
            ASCIIColors.warning(f"[CLI] Memory init failed: {e}. Continuing without memory.")

    ASCIIColors.rich_print("[bold green]  ✅ Shell companion ready.[/bold green]\n")
    return personality


# ── RENDERING ──────────────────────────────────────────────────────────────
#
# The console renderer is deliberately MINIMAL and PLAIN-TEXT.
#
# History: this module used `ASCIIColors.panel()` / `.rule()` / `.rich_print()`
# for every tool event. In the installed `ascii_colors` release those helpers
# wrap a *vendored* mini-Rich whose panel captures its output into a STRING
# (never printed — so panels silently vanished) while `rule()` printed directly
# through a second Console. Two independent writers plus a spinner writing raw
# `\r` to `sys.stdout` produced exactly the reported symptoms: CSS-ish style
# fragments leaking into the terminal, a bloated wall of boxes, and a
# "working…" status line that could never erase itself and stuck forever.
#
# The renderer below owns exactly ONE output channel (`sys.stdout`) and prints
# one compact line per event, so nothing can interleave, leak, or stick.

#: ASCII fallbacks for the glyphs this module prints. A Windows console running
#: a legacy code page (cp1252) raises UnicodeEncodeError on `→`/`✔`/`⠋`; the
#: renderer must degrade to plain ASCII instead of crashing mid-conversation.
_ASCII_FALLBACKS = {
    "⠋": "|", "⠙": "/", "⠹": "-", "⠸": "\\", "⠼": "|", "⠴": "/",
    "⠦": "-", "⠧": "\\", "⠇": "|", "⠏": "/",
    "→": ">", "✔": "OK", "✘": "X", "✅": "*", "🛠️": "",
    "⏱️": "", "🤖": "", "🐚": "", "🧠": "", "│": "|", "…": "...",
}


def _write_stdout(text: str) -> bool:
    """Writes `text` to stdout, falling back to ASCII when the codec refuses.

    Returns True when something was written. Never raises: the renderer is a
    best-effort UI layer and must not be able to abort a conversation.
    """
    try:
        sys.stdout.write(text)
        sys.stdout.flush()
        return True
    except UnicodeEncodeError:
        pass
    except Exception:
        return False
    try:
        sys.stdout.write(text.encode("ascii", "replace").decode("ascii"))
        sys.stdout.flush()
        return True
    except Exception:
        return False


#: XML envelopes the model emits around tool calls. Everything inside them is
#: machine syntax (tool name, `<command>`, `<explanation>`, JSON parameters) and
#: must never reach the user's screen. The upstream chat loop scrubs these, but
#: only when a whole block arrives inside one buffer — a streamed call splits
#: across dozens of chunks and leaks its body. The renderer therefore keeps its
#: own latch: it opens on any of these prefixes and closes on the matching end.
_TOOL_ENVELOPE_OPEN = re.compile(
    r"<\s*(tool_[a-z0-9_]+|tool|tool_result|processing|command|explanation"
    r"|artefact|artifact)\b[^>]*>",
    re.IGNORECASE,
)
_TOOL_ENVELOPE_CLOSE = re.compile(
    r"</\s*(tool_[a-z0-9_]+|tool|tool_result|processing|command|explanation"
    r"|artefact|artifact)\s*>",
    re.IGNORECASE,
)
_TOOL_ENVELOPE_SELF_CLOSING = re.compile(
    r"<\s*(?:done|tool_[a-z0-9_]+)\b[^>]*/\s*>",
    re.IGNORECASE,
)


class _ToolCallScrubber:
    """Removes streamed tool-call XML from the user-visible chunk stream.

    Works incrementally and statelessly-per-chunk: it holds a latch while inside
    an envelope, so a call split across many chunks is still swallowed whole.
    A trailing partial tag (`...<comm`) is buffered until the next chunk can
    complete it, so no fragment is ever displayed.
    """

    #: A chunk ending in a tag fragment is held until the next chunk completes it.
    #: The cap must exceed the longest realistic envelope opener — `<processing
    #: type="artefact" title="..." language="" operation="...">` is 83 chars — or
    #: a streamed opener split across chunks leaks as visible text before `>`.
    _PARTIAL_TAIL = re.compile(r"<[^<>]{0,256}$")

    def __init__(self) -> None:
        self._depth = 0
        self._held = ""
        self._held_in_envelope = False

    def feed(self, chunk: str) -> str:
        """Returns the displayable remainder of `chunk` (possibly empty)."""
        if not chunk:
            return ""

        text = self._held + chunk
        self._held = ""

        # Hold back a dangling partial tag so it can be matched next round. A
        # fragment captured while inside an envelope (e.g. a malformed
        # `</artifact` written instead of the envelope's real close) must be
        # tracked as such: `flush()` drops it rather than leaking machine syntax.
        tail = ""
        partial = self._PARTIAL_TAIL.search(text)
        if partial and ">" not in partial.group(0):
            tail = partial.group(0)
            text = text[: partial.start()]
            in_envelope_at_tail = self._depth > 0
        else:
            in_envelope_at_tail = False


        out: list[str] = []
        cursor = 0
        while cursor < len(text):
            if self._depth > 0:
                close = _TOOL_ENVELOPE_CLOSE.search(text, cursor)
                if close is None:
                    # Still inside the envelope: swallow the rest.
                    cursor = len(text)
                    break
                self._depth = max(0, self._depth - 1)
                cursor = close.end()
                continue

            opener = _TOOL_ENVELOPE_OPEN.search(text, cursor)
            closer = _TOOL_ENVELOPE_CLOSE.search(text, cursor)
            self_closing = _TOOL_ENVELOPE_SELF_CLOSING.search(text, cursor)

            # Whichever comes first wins. A self-closing tag never opens a
            # latch, and a stray closing tag (no matching opener) is dropped:
            # emitting it would leak machine syntax whenever the caller's
            # chunk boundaries split the opening tag away from its body.
            candidates = [m for m in (opener, closer, self_closing) if m is not None]
            if not candidates:
                out.append(text[cursor:])
                cursor = len(text)
                break
            nxt = min(candidates, key=lambda m: m.start())
            out.append(text[cursor : nxt.start()])
            if nxt is opener:
                self._depth += 1
            cursor = nxt.end()

        self._held = tail
        self._held_in_envelope = in_envelope_at_tail
        return "".join(out)

    def flush(self) -> str:
        """Releases any held partial fragment (end of a response).

        A fragment captured *inside* an envelope is machine syntax (a broken
        close tag left dangling by the model) and is discarded, never shown;
        only a genuine visible fragment (e.g. a lone `<`) is released.
        """
        held, self._held = self._held, ""
        self._depth = 0
        if self._held_in_envelope:
            self._held_in_envelope = False
            return ""
        return held


class _StatusLine:
    """A single-line, self-erasing status indicator (thread-safe, tty-only).

    All writes go through `_write_stdout` (ASCII-safe) prefixed with `\\r` and
    padded to a tracked width, so a shorter frame can never leave residue and
    the line is fully erased on `stop()`. When stdout is not a terminal nothing
    is drawn at all — no control characters ever reach pipes or log files.
    """

    _FRAMES = ("⠋", "⠙", "⠹", "⠸", "⠼", "⠴", "⠦", "⠧", "⠇", "⠏")
    _INTERVAL = 0.1

    def __init__(self, label: str):
        self._label = label
        self._stop = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._active = False
        self._width = 0
        self._drawn = False
        self._lock = threading.Lock()

    @staticmethod
    def _ascii_safe(text: str) -> str:
        """Degrades spinner glyphs for code pages that cannot encode them."""
        if text.isascii():
            return text
        return "".join(_ASCII_FALLBACKS.get(ch, "?") for ch in text)

    def start(self) -> None:
        if self._active:
            return
        try:
            if not sys.stdout.isatty():
                return
        except Exception:
            return
        self._active = True
        self._drawn = False
        try:
            self._thread = threading.Thread(
                target=self._spin, name="lollms-status-line", daemon=True
            )
            self._thread.start()
        except Exception:
            self._active = False

    def _spin(self) -> None:
        i = 0
        try:
            while not self._stop.is_set():
                frame = self._FRAMES[i % len(self._FRAMES)]
                line = f"  {frame} {self._label}"
                pad = " " * max(0, self._width - len(line))
                if not _write_stdout("\r" + self._ascii_safe(line) + pad):
                    break
                self._width = len(line)
                self._drawn = True
                i += 1
                self._stop.wait(self._INTERVAL)
        except Exception:
            pass
        finally:
            self._active = False

    def stop(self) -> None:
        """Stops the animation and erases its line. Idempotent & thread-safe."""
        with self._lock:
            was_active, self._active = self._active, False
        self._stop.set()
        thread = self._thread
        if thread is not None and thread is not threading.current_thread():
            try:
                thread.join(timeout=0.5)
            except Exception:
                pass
        self._thread = None
        if not self._drawn and not was_active:
            return
        if self._drawn:
            _write_stdout("\r" + " " * max(self._width, 1) + "\r")
        self._drawn = False
        self._width = 0


class ShellStreamRenderer:
    """Streaming renderer for the shell agent: prose only, compact status.

    Contract:
      * **Prose is rendered; machine syntax is not.** Model text reaches the
        screen verbatim, minus tool-call XML (swallowed by `_ToolCallScrubber`).
      * **A tool call is one line.** Start prints `→ verb <hint>`, the result
        prints `✔ <first line> (+N lines)`; the full output stays with the
        agent, never on screen. Previous versions printed every output line with
        a `✔` prefix, which buried the answer in noise.
      * **The status line always dies.** `__call__` stops it for every event and
        `run_interactive` stops it in a `finally`.
    """

    #: Verb chosen for each known tool intent; unknown intents fall back to a
    #: neutral verb so internal placeholders ("pending") never leak.
    _TOOL_VERBS = {
        "write_file": "writing",
        "create_file": "creating",
        "edit_file": "editing",
        "patch_file": "patching",
        "read_file": "reading",
        "list_files": "listing files in",
        "shell_session_execute": "running",
        "execute_shell_command": "running",
        "shell_which": "locating",
        "which": "locating",
        "shell_safety_check": "checking",
        "safety_check": "checking",
        "shell_common_tasks": "looking up",
        "common_tasks": "looking up",
    }

    def __init__(self, config: ShellAgentConfig):
        self.config = config
        self._status: Optional[_StatusLine] = None
        self._scrubber = _ToolCallScrubber()
        # `<finding>` memory tags stream inside the prose — render them as
        # panels instead of leaking raw XML (shared filter module).
        from lollms_client.apps.finding_panel import FindingStreamFilter

        self._finding_filter = FindingStreamFilter()
        # `<finding>` memory tags stream inside the prose — render them as
        # panels instead of leaking raw XML (shared filter module).
        from lollms_client.apps.finding_panel import FindingStreamFilter

        self._finding_filter = FindingStreamFilter()
        # The label of the tool call currently in flight, held back so a second
        # TOOL_START for the SAME call (the upstream emits a bare one, then a
        # richer one carrying the command) replaces it instead of stacking a
        # phantom "→ working" line above the real one.
        self._pending_start = ""
        # Heartbeat probes counted since the last real output. Drawn as one
        # dim line instead of one `→ running …` line per probe.
        self._noop_pending = 0
        # True while the call in flight is such a probe, so its TOOL_END is
        # silent (TOOL_END carries no `parameters`, so it cannot re-check).
        self._in_noop_call = False

    # ── output primitives ────────────────────────────────────────────────

    def _max_output_lines(self) -> int:
        """Resolves the display cap, tolerating old configs/bad values."""
        raw = getattr(self.config, "max_output_lines", 200)
        try:
            return int(raw)
        except (TypeError, ValueError):
            return 200

    def _stop_status(self) -> None:
        """Stops any live status line; safe to call repeatedly."""
        status, self._status = self._status, None
        if status is not None:
            try:
                status.stop()
            except Exception:
                pass

    def _write(self, text: str, end: str = "\n") -> None:
        """The single write path: clears the status line, then prints."""
        self._stop_status()
        _write_stdout(text + end)

    # ── `<finding>` memory-tag panels ────────────────────────────────────

    def _emit_with_findings(self, text: str) -> None:
        """Render streamed prose, turning closed `<finding>` tags into panels."""
        from lollms_client.apps.finding_panel import emit_segments

        emit_segments(
            self._finding_filter.feed(text),
            emit_text=_write_stdout,
            emit_finding=self._render_finding,
        )

    def _flush_findings(self) -> None:
        """Release any half-written finding tag as plain text."""
        from lollms_client.apps.finding_panel import emit_segments

        emit_segments(
            self._finding_filter.flush(),
            emit_text=_write_stdout,
            emit_finding=self._render_finding,
        )

    def _render_finding(self, finding) -> None:
        """Print one parsed `<finding>` block as a panel."""
        from lollms_client.apps.finding_panel import render_finding_panel

        self._stop_status()
        _write_stdout("\n")
        render_finding_panel(finding)
        _write_stdout("\n")

    def _flush_start(self, tally_only: bool = False) -> None:
        """Prints the deferred tool-call line, once, then clears it.

        The upstream announces a tool call twice in a row (a bare event, then
        one carrying the real command) with no TOOL_END in between. Holding the
        label back means the richer announcement overwrites the poorer one, so
        exactly one `→ running ...` line is drawn per call instead of a phantom
        `→ working` stacked above the real one.

        `tally_only` reports the accumulated probe count without drawing a
        pending start line (used at end of turn).
        """
        # Real work is starting: report the probes that preceded it as a single
        # tallied line, so the user sees "3 checks" instead of three no-ops.
        if self._noop_pending:
            count, self._noop_pending = self._noop_pending, 0
            noun = "check" if count == 1 else "checks"
            self._write(f"  · {count} liveliness {noun} (no-op)")
        if tally_only:
            return
        label, self._pending_start = self._pending_start, ""
        if not label:
            return
        self._write(f"  → {label}")
        if self.config.show_tool_calls:
            self._status = _StatusLine(label)
            self._status.start()

    # ── labels ──────────────────────────────────────────────────────────

    def _activity_label(self, tool_name: str, params: Any, title: str = "") -> str:
        """Short, plain-language description of the running tool call.

        `title` is a fallback for the upstream `<processing type="tool">`
        event, which reports a human title ("Tool Execution: tool_x") but no
        `tool_name`. Without this fallback that event renders as a bare
        "working" line immediately before the real, named one — a phantom
        duplicate for every single tool call.
        """
        raw = (tool_name or "").strip()
        if not raw and title:
            raw = re.sub(r"^tool execution:\s*", "", title.strip(), flags=re.IGNORECASE)
        if raw.startswith("tool_"):
            raw = raw[5:]
        key = raw.lower().replace(" ", "_")

        path = None
        if isinstance(params, dict):
            path = (
                params.get("path")
                or params.get("file_path")
                or params.get("filename")
                or params.get("file_name")
                or params.get("target_file")
            )
            if not path:
                command = params.get("command")
                if isinstance(command, str) and command.strip():
                    snippet = " ".join(command.split())
                    return f"running {snippet[:56]}"

        verb = self._TOOL_VERBS.get(key)
        if verb and path:
            return f"{verb} {path}"
        if verb:
            return verb
        if path:
            return f"working on {path}"
        return "working"

    #: Commands that do nothing but prove the shell is alive. The model emits
    #: these as heartbeats between real steps (`print('ready')`, `echo ok`), and
    #: drawing each one as a full `→ running …` line made a 4-step task look
    #: like a dozen commands. They are collapsed into a single dim tally.
    _NOOP_PATTERNS = (
        re.compile(r"""^python(?:3)?\s+-c\s+["']\s*print\s*\(\s*["'](?:ready|ok|noop|done|hi|hello|test|yes|okay)["']\s*\)\s*["']\s*$""", re.I),
        re.compile(r"""^python(?:3)?\s+-c\s+["']\s*pass\s*["']\s*$""", re.I),
        re.compile(r"^echo(\s+(ok|ready|done|noop|hi|hello|test|yes))?\s*$", re.I),
        re.compile(r"^(true|:)\s*$", re.I),
        re.compile(r"^rem(\s.*)?$", re.I),
    )

    @classmethod
    def _is_noop_command(cls, params: Any) -> bool:
        """True for heartbeat commands that carry no real work."""
        if not isinstance(params, dict):
            return False
        command = params.get("command")
        if not isinstance(command, str):
            return False
        squeezed = " ".join(command.split())
        return any(p.match(squeezed) for p in cls._NOOP_PATTERNS)

    def _result_summary(self, success: bool, output: str, error: str) -> str:
        """One-line digest of a tool result; the body stays with the agent.

        Line count is reported so the user knows how much was produced without
        the terminal being flooded with it.
        """
        raw = output if success else (error or output or "(no output)")
        lines = [ln.strip() for ln in str(raw).splitlines() if ln.strip()]
        total = len(lines)
        if total == 0:
            return "✔ done" if success else "✘ failed (no detail)"

        first = " ".join(lines[0].split())
        if len(first) > 76:
            first = first[:73] + "..."

        if not success:
            return f"✘ {first}"
        cap = self._max_output_lines()
        if cap > 0 and total > cap:
            return f"✔ {first}  (+{total} lines, output clipped)"
        if total == 1:
            return f"✔ {first}"
        return f"✔ {first}  (+{total - 1} more line{'s' if total > 2 else ''})"

    # ── events ──────────────────────────────────────────────────────────

    @staticmethod
    def _is(msg_type: Any, event: Any) -> bool:
        if msg_type == event:
            return True
        if hasattr(msg_type, "value") and hasattr(event, "value"):
            return msg_type.value == event.value
        return False

    def _render_event(self, msg_type: Any, meta: dict | None) -> None:
        if not meta:
            return

        if self._is(msg_type, MSG_TYPE.MSG_TYPE_TOOL_START):
            params = meta.get("parameters", {}) or {}
            # Heartbeat probes (`print('ready')`, `echo ok`) are not work; they
            # are the model proving the shell is alive between real steps. They
            # are tallied and drawn once, instead of one `→ running …` line each.
            # The flag is remembered so the matching TOOL_END stays silent too —
            # TOOL_END carries no `parameters`, so its command cannot be
            # re-inspected; only state can tell a probe's result from a real one.
            if self._is_noop_command(params):
                self._noop_pending += 1
                self._in_noop_call = True
                return
            self._in_noop_call = False
            label = self._activity_label(
                meta.get("tool_name") or "",
                params,
                title=meta.get("title") or "",
            )
            # Deferred: hold the label instead of printing it. The upstream
            # announces a call twice (a bare event, then one carrying the real
            # command) with no TOOL_END between them; printing eagerly stacked
            # a phantom "→ working" line above every real "→ running ...".
            # Only the richest announcement survives — see `_flush_start`.
            if label != "working" or not self._pending_start:
                self._pending_start = label
            return

        if self._is(msg_type, MSG_TYPE.MSG_TYPE_TOOL_END):
            if self._in_noop_call:
                # The probe's own result is silent; it is already tallied.
                self._in_noop_call = False
                return
            self._flush_start()
            self._write(
                "  "
                + self._result_summary(
                    bool(meta.get("success", False)),
                    meta.get("output", "") or "",
                    meta.get("error") or "",
                )
            )
            return

        if self._is(msg_type, MSG_TYPE.MSG_TYPE_INFO):
            if meta.get("done_intercepted"):
                # Report probes still pending at turn end, then close.
                self._flush_start(tally_only=True)
                self._write("  ✅ Done")

    def __call__(self, chunk: str, msg_type: Any = None, meta: dict | None = None) -> bool:
        if msg_type is None:
            msg_type = MSG_TYPE.MSG_TYPE_CHUNK

        try:
            if msg_type != MSG_TYPE.MSG_TYPE_CHUNK:
                # Any non-chunk event hands the terminal back: the status line
                # must be gone before the event's own output is printed.
                if self._is(msg_type, MSG_TYPE.MSG_TYPE_ROUND_END):
                    self._flush_findings()
                self._stop_status()
                self._render_event(msg_type, meta)
                return True

            self._stop_status()
            if meta and (meta.get("was_processed") or meta.get("live_tool_chunk")):
                return True
            if not chunk:
                return True

            visible = self._scrubber.feed(chunk)
            if visible:
                # `<finding>` memory tags are handled by the finding filter
                # (they render as panels) — feed them through BEFORE the markup
                # guard, which would otherwise swallow the tag as machine XML.
                _low = visible.lower()
                _may_be_finding = (
                    self._finding_filter.has_pending
                    or "<find" in _low
                    or "</find" in _low
                )
                if _may_be_finding:
                    self._emit_with_findings(visible)
                    return True
                # Belt-and-braces: the scrubber does not catch every partial
                # XML fragment (a mangled `_name>` or a `>cmd>` split across
                # chunk boundaries slips through). Drop such lines entirely
                # so machine syntax never reaches the terminal.
                kept = [
                    part for part in visible.splitlines(keepends=True)
                    if not _looks_like_markup_fragment(part.strip())
                ]
                visible = "".join(kept)
                if visible:
                    self._emit_with_findings(visible)
        except Exception as exc:
            self._stop_status()
            if self.config.debug:
                ASCIIColors.warning(f"[Renderer] {exc}")
        return True


# ── MAIN LOOP ──────────────────────────────────────────────────────────────

# ── ATTACHED IMAGES (clipboard / file) ─────────────────────────────────────

# Image staging is shared with every other CLI drone — see
# `lollms_client.apps.drone_images` (single source of truth for `/paste`).
from lollms_client.apps.drone_images import (  # noqa: E402  (late, next to use)
    AttachedImages as _AttachedImages,
    model_supports_vision as _model_supports_vision,
    try_handle_paste,
)


def run_interactive(
    personality: LollmsPersonality,
    client: LollmsClient,
    config: ShellAgentConfig,
    session: "PersistentShellSession",
) -> int:
    _install_quiet_log_handler()
    _render_startup_banner(config, personality, session=session)
    ASCIIColors.rich_print(
        "[dim]Ask me to do something in your shell (e.g. 'list the files here', "
        "'why is my disk full?', 'copy report.pdf to ~/Documents'). "
        "Type 'exit' to quit. State (cwd, env vars, venv) persists across turns "
        "as in a real terminal.[/dim]\n"
    )

    renderer = ShellStreamRenderer(config)
    confirm_handler = _make_confirm_handler(config)
    attached = _AttachedImages()

    while True:
        # Refresh CWD / env awareness before each user turn so a `cd` the agent
        # performed via the persistent worker is reflected in the agent's
        # prompt-block AND in the user's typed prompt.
        _refresh_environment_block(personality, session)

        # Live shell-style prompt: reflects the WORKER's current directory
        # (and active venv) on every turn, just like the user's own terminal.
        try:
            user_input = input(
                "\n" + attached.describe() + _build_shell_prompt(session)
            ).strip()
        except (EOFError, KeyboardInterrupt):
            ASCIIColors.cyan("\n👋 Goodbye!")
            return 0

        if not user_input:
            continue
        if user_input.lower() in ("exit", "quit", "/exit", "/quit"):
            ASCIIColors.cyan("👋 Goodbye!")
            return 0
        if user_input.lower() in ("/cwd", "pwd"):
            live_cwd = _session_cwd(session)
            ASCIIColors.info(f"  CWD (worker): {live_cwd}")
            ASCIIColors.info(f"  CWD (REPL):   {Path.cwd()}")
            venv = _active_venv()
            if venv:
                ASCIIColors.info(f"  Venv: {venv}")
            continue
        if user_input.lower() == "/memory":
            _show_memory(personality)
            continue
        if user_input.lower() in ("/doctor", "/diagnose"):
            _show_doctor(personality, session)
            continue
        if user_input.lower() == "/reset":
            try:
                session.reset(Path.cwd())
                _refresh_environment_block(personality, session)
                ASCIIColors.green("  ✓ Shell session reset (cwd, env vars, venv).")
            except Exception as e:
                ASCIIColors.red(f"  ✗ Reset failed: {e}")
            continue
        if try_handle_paste(user_input, attached):
            continue
        if user_input.lower() in ("/sudo", "/elevate"):
            _handle_sudo_command(config)
            continue
        if user_input.lower() in ("/sudo-lock", "/elevate-lock"):
            _handle_sudo_lock(config)
            continue
        if user_input.lower() in ("/help", "help", "?"):
            _show_help()
            continue

        sys.stdout.write("\n👨‍💻 Shell Agent\n")
        started_at = time.monotonic()
        _start_midturn_reader(personality)

        try:
            result = personality.chat(
                prompt=user_input,
                lollms_client=client,
                streaming_callback=renderer,
                images=attached.paths() or None,
                max_reasoning_steps=config.max_reasoning_steps,
                temperature=config.temperature,
                n_predict=config.max_tokens_per_turn,
                enable_artefacts=False,
                use_internal_history=True,
                enable_shell=config.enable_shell_execution,
                enable_python_exec=False,
                enable_workspace_tools=False,
                allow_computer_use=False,
                event_mode=EventMode.FULL_CALLBACK_MODE,
                enforce_end_tag=True,
                shell_autonomy_level=config.shell_autonomy_level,
                confirm_handler=confirm_handler,
                debug=config.debug,
                debug_export=False,
                reasoning_effort=config.reasoning_effort,
                dynamic_effort=config.dynamic_effort,
            )
        except KeyboardInterrupt:
            if hasattr(client, "cancel"):
                client.cancel()
            renderer._stop_status()
            ASCIIColors.yellow("\n\n⏹  Cancelled.")
            continue
        except (RuntimeError, ValueError, OSError, ConnectionError) as e:
            renderer._stop_status()
            if config.debug:
                trace_exception(e)
            ASCIIColors.red(f"\n✗ Error: {e}")
            continue
        finally:
            _stop_midturn_reader()
            # A tool that crashed without emitting TOOL_END must never leave the
            # status line spinning forever — this is the hard guarantee.
            renderer._stop_status()
            # Images are single-shot: they were attached to THIS turn's prompt
            # and must not silently ride along on every later one.
            had_images = bool(attached)
            attached.clear()

        if had_images and result.get("images_dropped"):
            ASCIIColors.yellow(
                "  ⚠️  Your image was NOT sent: the active model reports no vision "
                "capability.\n"
                "     Switch to a vision model (llava, qwen-vl, gpt-4o, …) to use "
                "screenshots."
            )

        _render_turn_diagnostics(result, started_at)


def _handle_sudo_command(config: ShellAgentConfig) -> None:
    """User-initiated `/sudo` — unlock the elevation channel up front.

    Unlocking ahead of time means the agent can run a multi-step admin task
    without the user authenticating on every call. The password is still typed
    by the USER at a hidden prompt and lives ONLY in the vault.
    """
    vault = _elevation_vault(config)
    if vault is None:
        ASCIIColors.yellow(
            "  ⚠️  Privileged execution is disabled in this configuration.\n"
            "     Start lollms-shell without `--no-elevation` to enable it."
        )
        return
    if not vault.is_available():
        ASCIIColors.yellow(
            "  ⚠️  Elevation is not available on this system "
            "(no sudo / no UAC). Run lollms-shell as administrator instead."
        )
        return
    if vault.is_unlocked():
        ASCIIColors.info(
            f"  ✓ Elevation already unlocked (~{int(vault.seconds_remaining())}s remaining)."
        )
        return

    _print_panel(
        "[dim]An elevated (administrator/root) shell will be unlocked so the\n"
        "assistant can run admin tasks. Your password is typed here, never\n"
        "shown to the assistant, and never stored in the conversation.[/dim]",
        title="[bold magenta]🔐 Unlock elevation[/bold magenta]",
        border_style="magenta",
    )
    try:
        ok, message = vault.unlock(shell_kind=_active_shell())
    except (EOFError, KeyboardInterrupt):
        print()
        ASCIIColors.yellow("  Elevation cancelled.")
        return
    if not ok:
        ASCIIColors.red(f"  ✗ {message}")
        return
    ASCIIColors.green(
        f"  ✓ Elevation unlocked for ~{int(vault.seconds_remaining())}s. "
        f"Use /sudo-lock to revoke it immediately."
    )


def _handle_sudo_lock(config: ShellAgentConfig) -> None:
    """User-initiated `/sudo-lock` — revoke the elevated channel now."""
    vault = _elevation_vault(config)
    if vault is None or not vault.is_unlocked():
        ASCIIColors.info("  • Elevation is not currently unlocked.")
        return
    vault.lock()
    ASCIIColors.green("  ✓ Elevation revoked. Elevated shell closed.")


def _refresh_environment_block(
    personality: LollmsPersonality,
    session: Optional["PersistentShellSession"] = None,
) -> None:
    """Replaces the ENVIRONMENT CONTEXT block with a fresh one.

    Reads **the worker shell's** cwd *and* its env (VIRTUAL_ENV, CONDA_PREFIX,
    PATH, …) on every call. That is what makes `activate` / `deactivate` /
    `set VAR=val` / `export VAR` performed by the agent show up in the live
    system prompt on the very next turn.

    Uses a CALLABLE replacement because ``re.sub`` parses backslash escapes in
    string replacements — Windows paths like ``C:\\Users`` contain ``\\U``,
    which raises ``re.error: bad escape \\U``. A callable is not escape-parsed.

    The CWD comes from the session (persistent worker) when available; a `cd`
    the agent performed via the worker tool therefore propagates into the
    agent's own view on the next turn, staying consistent with the prompt.
    """
    new_block = build_environment_context(_session_cwd(session), session=session)
    prompt = personality.system_prompt or ""
    pattern = re.compile(
        r"=== ENVIRONMENT CONTEXT ===.*?=== END ENVIRONMENT CONTEXT ===",
        re.DOTALL,
    )
    if pattern.search(prompt):
        personality.system_prompt = pattern.sub(lambda _m: new_block, prompt)
    else:
        personality.system_prompt = prompt.rstrip() + "\n\n" + new_block


def _show_doctor(
    personality: LollmsPersonality,
    session: Optional["PersistentShellSession"] = None,
) -> None:
    """Self-diagnostic panel — verifies every link the agent depends on."""
    checks: list[str] = []

    def _ok(label: str, detail: str = "") -> None:
        checks.append(f"[green]OK[/green] {label}" + (f" [dim]({detail})[/dim]" if detail else ""))

    def _bad(label: str, detail: str = "") -> None:
        checks.append(f"[red]X[/red] {label}" + (f" [dim]({detail})[/dim]" if detail else ""))

    if session is not None:
        try:
            live_cwd = session.cwd()
            if live_cwd.is_dir():
                _ok("Shell worker alive", f"cwd={live_cwd}")
            else:
                _bad("Shell worker cwd missing", str(live_cwd))
        except Exception as e:
            _bad("Shell worker unreachable", str(e))
    else:
        _bad("No persistent shell session object")

    try:
        from lollms_client.apps.lollms_shell.tools import shell_session as _canon
        probe = _canon.tool_shell_session_execute("", explanation="doctor")
        if isinstance(probe, dict) and "No persistent shell session is attached" in str(probe.get("output", "")):
            _bad("Tool cannot see the session", "run /reset, then restart if it persists")
        else:
            _ok("Persistent tool sees the session")
    except Exception as e:
        _bad("Persistent tool import failed", str(e))

    try:
        from lollms_client.apps.lollms_shell.tools import shell_guard as _g
        risk = _g.classify_command("rm -rf /", _active_shell())
        if risk.is_catastrophic:
            _ok("Risk classifier loaded", f"tier={risk.tier}")
        else:
            _bad("Risk classifier misjudged a known pattern", f"tier={risk.tier}")
    except Exception as e:
        _bad("Risk classifier unavailable", str(e))

    expected = {
        "tool_shell_session_execute",
        "tool_shell_safety_check",
        "tool_shell_which",
        "tool_shell_common_tasks",
    }
    exposed: set[str] = set()
    for attr in ("_discovered_tools", "_available_tools", "_tool_registry"):
        mapping = getattr(personality, attr, None)
        if isinstance(mapping, dict):
            exposed.update(n for n in mapping if n.startswith("tool_shell_"))
    try:
        discovered = personality._discover_tools(None, [])  # type: ignore[attr-defined]
        if isinstance(discovered, dict):
            exposed.update(n for n in discovered if n.startswith("tool_shell_"))
    except (AttributeError, TypeError, RuntimeError):
        pass
    missing = expected - exposed
    if not missing:
        _ok("All 4 shell tools registered")
    elif exposed:
        _bad("Some shell tools missing", ", ".join(sorted(missing)))
    else:
        _bad("No shell tools visible to the LLM", "restart lollms-shell")

    checks.append(
        f"[dim]Shell: {_active_shell()} | Python: {platform.python_version()} | "
        f"Model: {getattr(personality, 'name', '?')}[/dim]"
    )

    _print_panel(
        "\n".join(checks),
        title="[bold cyan]lollms-shell doctor[/bold cyan]",
        border_style="cyan",
    )


def _show_memory(personality: LollmsPersonality) -> None:
    try:
        if not getattr(personality, "memory_manager", None):
            ASCIIColors.yellow("  Memory is disabled or not initialized.")
            return
        zone = personality.memory_manager.build_working_zone() or "(empty)"
        _print_panel(zone, title="[bold cyan]🧠 Shell Memory[/bold cyan]", border_style="cyan")
    except Exception as e:
        ASCIIColors.warning(f"  Could not read memory: {e}")


def _show_help() -> None:
    ASCIIColors.rich_print(
        "[bold]Commands:[/bold]\n"
        "  [cyan]exit[/cyan] / [cyan]quit[/cyan]  — leave lollms_shell\n"
        "  [cyan]/paste[/cyan]            — attach the image currently on the clipboard\n"
        "  [cyan]/paste <path>[/cyan]     — attach an image file\n"
        "  [cyan]/paste-clear[/cyan]      — drop all staged images\n"
        "  [cyan]/cwd[/cyan] / [cyan]pwd[/cyan]  — print current directory (and venv if any)\n"
        "  [cyan]/memory[/cyan]           — show what I remember about this machine\n"
        "  [cyan]/doctor[/cyan]           — run a self-check (is everything wired correctly?)\n"
        "  [cyan]/reset[/cyan]            — start a fresh shell (drops cwd/env/venv state)\n"
        "  [cyan]/sudo[/cyan]             — unlock administrator/root for the agent (you type the password; it is never shown to the model)\n"
        "  [cyan]/sudo-lock[/cyan]        — revoke elevated access immediately\n"
        "  [cyan]/help[/cyan]             — this message\n\n"
        "[bold]Shell-native conveniences:[/bold]\n"
        "  All of the agent's commands run in ONE persistent shell process —\n"
        "  `cd`, `set VAR=`, `activate` all survive between turns, just like\n"
        "  your own terminal. Use [cyan]/reset[/cyan] to discard that state.\n\n"
        "[bold]Examples:[/bold]\n"
        "  · list the files in this directory\n"
        "  · copy report.pdf to ~/Documents\n"
        "  · why is my C: drive full?\n"
        "  · find all .log files older than 7 days\n"
        "  · show my git status in this project\n\n"
        "[bold]Shell awareness:[/bold]\n"
        "  The agent is told which shell you are in (cmd, powershell, bash, zsh,\n"
        "  fish, wsl), so it writes commands that are native to YOUR terminal.\n"
        "  Read-only commands run freely; destructive ones always prompt.\n\n"
        "[bold]Voice mode (hands-free, for blind / low-vision users):[/bold]\n"
        "  Start with [cyan]lollms-shell --audio[/cyan] — requires a TTS and an STT\n"
        "  binding configured via [cyan]lollms-config[/cyan]. Say your request, pause\n"
        "  when done, and I answer out loud while I work. Say [cyan]stop[/cyan] to\n"
        "  quit, [cyan]hold[/cyan] to pause (resume with [cyan]continue[/cyan] or your\n"
        "  wake word), or press [cyan]Enter[/cyan] to interrupt a reply. Permission\n"
        "  prompts (destructive commands) are asked by voice — say yes, no, or always.\n"
        "  Use [cyan]--audio <file.wav>[/cyan] to transcribe one clip instead of the mic,\n"
        "  and [cyan]--no-tts-play[/cyan] to synthesize without playing through speakers."
    )


# ── CLI ────────────────────────────────────────────────────────────────────

def build_arg_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        description=f"lollms_shell v{APP_VERSION} — Autonomous shell companion.",
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""\
Examples:
  lollms-shell
  lollms-shell "why is my disk full?"
  lollms-shell --shell-autonomy safe
""",
    )
    parser.add_argument("prompt", nargs="?", default=None, help="Optional one-shot instruction; leave empty for REPL.")
    parser.add_argument("--model", type=str, default=None, help="Model name to use.")
    parser.add_argument("--llm-binding", type=str, default=None, help="LLM binding name.")
    parser.add_argument("--host", type=str, default=None, help="Host address for remote bindings.")
    parser.add_argument("--api-key", type=str, default=None, help="API key for gated services.")
    parser.add_argument("--context-size", type=int, default=None, help="Context window size.")
    parser.add_argument("--max-steps", type=int, default=None, help="Maximum reasoning steps.")
    parser.add_argument("--temperature", type=float, default=None, help="Sampling temperature.")
    parser.add_argument("--max-tokens", type=int, default=None, help="Max tokens per turn.")
    parser.add_argument("--effort", "--reasoning-effort", dest="reasoning_effort", type=str, default=None,
                        choices=["none", "low", "medium", "high", "max"], help="Reasoning effort level.")
    parser.add_argument("--dynamic-effort", action="store_true", help="Dynamic reasoning effort.")
    parser.add_argument("--shell-autonomy", type=str, default="full_access",
                        choices=["strict", "safe", "full_access"],
                        help=(
                            "Autonomy level for shell execution. Default is "
                            "'full_access' (agent runs read-only commands freely). "
                            "Destructive commands STILL prompt regardless of level."
                        ))
    parser.add_argument("--no-shell-execution", action="store_true", help="Disable shell execution.")
    parser.add_argument("--no-elevation", action="store_true",
                        help=("Disable administrator/root elevation. When left enabled, the agent "
                              "may request an elevated command; YOU always authorize it and the "
                              "password is never shown to the model."))
    parser.add_argument("--elevation-ttl", type=int, default=None, metavar="SECONDS",
                        help="How long an unlocked elevation channel stays valid (default 900).")
    parser.add_argument("--no-memory", action="store_true", help="Disable shell memory.")
    parser.add_argument("--handbag", "--handbag-path", dest="handbag_path", type=str, default=None,
                        help="Path to a custom Handbag folder.")
    parser.add_argument("--llm-profile", type=str, default=None, help="LLM model profile alias to activate.")
    parser.add_argument("--config-path", type=str, default=None, dest="config_path",
                        help="Path to a specific configuration file (.env, .json or .yaml).")
    parser.add_argument("--audio", nargs="?", const="__MIC__", default=None, metavar="FILE",
                        help=(
                            "Voice mode: talk to the shell instead of typing (STT → agent → TTS). "
                            "Requires a TTS and an STT binding configured (lollms-config). "
                            "Optionally pass an audio FILE to transcribe a single clip instead "
                            "of the microphone."
                        ))
    parser.add_argument("--no-tts-play", dest="play", action="store_false", default=True,
                        help="Do NOT play TTS audio in voice mode (still synthesizes + saves WAVs).")
    parser.add_argument("--wake-word", dest="wake_word", type=str, default=None,
                        help="Spoken wake/summon word to resume voice mode from 'hold'.")
    parser.add_argument("--debug", action="store_true", help="Enable debug logging.")
    parser.add_argument(
        "--max-output-lines",
        dest="max_output_lines",
        type=int,
        default=None,
        metavar="N",
        help=(
            "Maximum lines of a tool's output shown before collapsing to "
            "head+tail. Use 0 to never truncate. Default: 200."
        ),
    )
    parser.add_argument("--version", action="version", version=f"lollms_shell v{APP_VERSION}")
    return parser


def _apply_cli_output_cap(config: "ShellAgentConfig", args: argparse.Namespace) -> None:
    """CLI --max-output-lines beats the config file, which beats the default."""
    cap = getattr(args, "max_output_lines", None)
    if cap is not None:
        try:
            config.max_output_lines = int(cap)
        except (TypeError, ValueError):
            pass


def main() -> int:
    if sys.platform == "win32":
        for stream in (sys.stdout, sys.stderr):
            if hasattr(stream, "reconfigure"):
                try:
                    stream.reconfigure(encoding="utf-8", errors="replace")
                except Exception:
                    pass

    parser = build_arg_parser()
    args = parser.parse_args()

    # Install the RAG-empty noise filter IMMEDIATELY. lollms_shell is
    # intentionally RAG-free; everything from `config-resolver`, `[Handbag]`,
    # `[Handbag-SCAN]`, `[Personality-DBG]`, and the redundant LCP mount
    # warning is noise to the shell-companion user. All *other* records pass
    # through (see `_DropShellRagEmptyWarning`). Installing this BEFORE any
    # other code runs is the only way to catch warnings emitted during
    # construction of the client and personality.
    _silence_empty_rag_warning()

    config = ShellAgentConfig.load(args)
    if getattr(args, "wake_word", None):
        config.voice_wake_word = args.wake_word
    _apply_cli_output_cap(config, args)

    # First-time setup gate — reuse the shared simple wizard.
    env_map: dict[str, str] = {}
    try:
        from lollms_client.lollms_config_cli_env import _load_existing_env_to_map
        env_map = _load_existing_env_to_map(args.config_path)
    except Exception:
        pass
    has_llm = any(
        k.upper().startswith("LLM_BINDINGS_") and k.upper().endswith("_BINDING_NAME") and v
        for k, v in env_map.items()
    )
    if not has_llm and not config.llm_model_profiles:
        ASCIIColors.yellow("⚠️ No LLM configured yet. Opening the setup wizard...")
        configured_ok = False
        try:
            from lollms_client.lollms_config_simple import ensure_configured
            configured_ok = bool(ensure_configured())
        except ImportError:
            from lollms_client.lollms_config_cli_env import run_wizard_and_save
            run_wizard_and_save(cli_env_path=args.config_path)
            configured_ok = True
        config = ShellAgentConfig.load(args)
        _apply_cli_output_cap(config, args)
        # Same abort contract as lollms-code: never proceed to create_client()
        # on an unconfigured LLM — the user gets a clear retry instruction
        # instead of a downstream binding error.
        if not configured_ok and not config.llm_model_profiles:
            ASCIIColors.red(
                "\n❌ Setup did not complete — no LLM is configured.\n"
                "   Run `lollms-config` (default: guided simple wizard) or\n"
                "   `lollms-config --expert` to finish configuration, then retry."
            )
            return 1

    # 1. Ensure the handbag directory (and its tools/) exists BEFORE the client
    #    is created — `create_client` registers the handbag tools folder with
    #    the LCP loader, which only works if the folder AND shell_session.py
    #    exist at that moment. On a fresh install this is the FIRST thing we do.
    try:
        ensure_handbag_structure(config)
    except OSError as e:
        ASCIIColors.warning(f"[CLI] Could not ensure handbag structure: {e}")

    # Second pass: run the ensure *again* AFTER the tool folder is populated
    # so the LCP loader (which scans `tools_folders` at construction time) sees
    # `shell_session.py` in the folder. `ensure_handbag_structure` is
    # idempotent and safe to re-run; this guards against ordering regressions
    # on fresh installs where the folder started empty.
    try:
        ensure_handbag_structure(config)
    except OSError as e:
        ASCIIColors.warning(f"[CLI] Could not re-ensure handbag structure: {e}")

    try:
        with _quiet_startup():
            client = create_client(config)
    except (ImportError, RuntimeError, ValueError, OSError, ConnectionError) as e:
        trace_exception(e)
        ASCIIColors.red(f"Failed to create LollmsClient: {e}")
        return 1

    # 2. Start the persistent shell worker BEFORE the personality is created so
    #    the initial ENVIRONMENT CONTEXT reflects the worker's cwd.
    try:
        session = PersistentShellSession()
    except (OSError, RuntimeError) as e:
        trace_exception(e)
        ASCIIColors.red(f"Failed to start persistent shell: {e}")
        return 1

    # Publish the session IMMEDIATELY into the process-global registry. This is
    # the belt to `_wire_persistent_session_tool`'s suspenders: even if a
    # loader imported `shell_session.py` under a module name our scan misses,
    # `tool_shell_session_execute()`'s `_resolve_session()` still finds the
    # session via `persistent_shell.get_active_session()`.
    try:
        from lollms_client.apps.lollms_shell import persistent_shell as _ps
        _ps.set_active_session(session)
    except Exception:
        pass

    # Publish the privilege vault BEFORE any tool can be called. Creating it up
    # front (rather than lazily on first elevated request) guarantees every tool
    # module copy resolves the SAME vault through the `sys` singleton, and lets
    # `/doctor` report its state.
    try:
        _elevation_vault(config)
    except Exception as e:
        if config.debug:
            ASCIIColors.warning(f"[CLI] Could not initialize privilege vault: {e}")

    try:
        with _quiet_startup():
            personality = create_shell_personality(config, client, session=session)
    except (ImportError, RuntimeError, ValueError, OSError) as e:
        session.close()
        trace_exception(e)
        ASCIIColors.red(f"Failed to initialize shell companion: {e}")
        return 1

    # ── POST-SETUP PING: verify the tool actually resolves the session ──
    # A silent wiring failure here means EVERY shell command the agent runs
    # will error with "no persistent shell session is attached". That was a
    # real production bug. We verify with a no-op call to the tool and print
    # a LOUD, non-debug-gated diagnostic if it fails, so the user sees it
    # before typing anything. This test costs ONE cheap round-trip.
    _verify_tool_wiring(session)

    # (Filter already installed at the top of `main()` so startup noise is
    # suppressed too — see `_silence_empty_rag_warning()` call site above.)

    config.save()

    # ── Voice mode (--audio): STT → chat() → TTS, hands-free for blind users.
    if getattr(args, "audio", None) is not None:
        if not config.has_audio():
            ASCIIColors.red(
                "\n❌ --audio (voice mode) needs a TTS binding AND an STT binding.\n"
                "   Run  lollms-config  to add both, then retry with --audio."
            )
            session.close()
            return 1
        from lollms_client.apps.lollms_shell.cli_voice import run_voice_interactive

        audio_file = None if args.audio == "__MIC__" else args.audio
        try:
            return run_voice_interactive(
                personality, client, config, session,
                audio_file=audio_file,
                play=getattr(args, "play", True),
            )
        finally:
            session.close()

    if args.prompt:
        renderer = ShellStreamRenderer(config)
        try:
            result = personality.chat(
                prompt=args.prompt,
                lollms_client=client,
                streaming_callback=renderer,
                max_reasoning_steps=config.max_reasoning_steps,
                temperature=config.temperature,
                n_predict=config.max_tokens_per_turn,
                enable_artefacts=False,
                use_internal_history=False,
                enable_shell=config.enable_shell_execution,
                enable_python_exec=False,
                enable_workspace_tools=False,
                event_mode=EventMode.FULL_CALLBACK_MODE,
                enforce_end_tag=True,
                shell_autonomy_level=config.shell_autonomy_level,
                confirm_handler=_make_confirm_handler(config),
                debug=config.debug,
            )
        except (RuntimeError, ValueError, OSError, ConnectionError) as e:
            trace_exception(e)
            ASCIIColors.red(f"Fatal error: {e}")
            session.close()
            return 1
        print()
        session.close()
        return 0 if not result.get("was_cancelled") else 130

    try:
        return run_interactive(personality, client, config, session)
    finally:
        session.close()


if __name__ == "__main__":
    sys.exit(main())
