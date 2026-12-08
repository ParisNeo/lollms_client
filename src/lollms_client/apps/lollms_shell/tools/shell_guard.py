
"""
shell_guard — dependency-free command risk classifier for lollms_shell.
=======================================================================

Why this module exists
----------------------
A novice user types "clean up my disk" and the LLM picks a command. Today the
only gate between that guess and the user's filesystem is a substring list of
destructive *verbs* (`rm`, `del`, `format`, …). That list answers "does this
look scary?" — it does NOT answer the three questions a novice actually needs
answered before pressing enter:

  1. **What tier is this?** Read-only, writes-something, destructive, or
     catastrophic (unrecoverable)?
  2. **Does the binary even exist here?** A novice should never see a raw
     "command not found" — that is the agent's job to catch and translate.
  3. **Why?** "blocked" with no reason is useless; a one-line reason lets the
     agent explain the risk to a non-professional in plain language.

This module is intentionally dependency-free (stdlib only) so it can be imported
from the tool module in ANY loader context (LCP loader, handbag loader, direct
import) without dragging in rdflib/pandas/etc.

Design
------
* ``classify_command(command, shell) -> CommandRisk`` — pure function, no I/O.
* ``probe_binary(name, shell) -> str | None`` — resolves a binary against the
  worker PATH (passed in as a string) without spawning a subprocess.
* ``diagnose_failure(command, output, exit_code, shell) -> dict`` — maps a
  failed command to a plain-language cause + concrete next step.

The classifier is deliberately *layered*: a fast tier-1 verb check, then tier-2
pattern checks for compound commands (pipes, `&&`, interpreter escapes) so
`echo hi && rm -rf /` cannot hide behind the harmless `echo`.
"""

from __future__ import annotations

import os
import re
import shlex
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional


# ── RISK TIERS ─────────────────────────────────────────────────────────────

TIER_READ = "read"            # no mutation at all (dir, cat, df, ps, git status)
TIER_WRITE = "write"          # creates/modifies inside the CWD (mkdir, cp, git add)
TIER_DESTRUCTIVE = "destructive"   # deletes/overwrites/moves data (rm, del, mv onto existing)
TIER_CATASTROPHIC = "catastrophic" # system-level, often unrecoverable (format, mkfs, diskpart, dd to device)

_TIER_ORDER = {
    TIER_READ: 0,
    TIER_WRITE: 1,
    TIER_DESTRUCTIVE: 2,
    TIER_CATASTROPHIC: 3,
}


@dataclass
class CommandRisk:
    """Result of classifying one shell command."""

    tier: str = TIER_READ
    reasons: list[str] = field(default_factory=list)
    # Segments are the individual `;` / `&&` / `|` pieces that were classified,
    # so the agent can explain "the `rm` part is what makes this dangerous".
    segments: list[str] = field(default_factory=list)

    @property
    def is_destructive(self) -> bool:
        return self.tier in (TIER_DESTRUCTIVE, TIER_CATASTROPHIC)

    @property
    def is_catastrophic(self) -> bool:
        return self.tier == TIER_CATASTROPHIC

    def to_dict(self) -> dict:
        return {
            "tier": self.tier,
            "is_destructive": self.is_destructive,
            "is_catastrophic": self.is_catastrophic,
            "reasons": list(self.reasons),
            "segments": list(self.segments),
        }


# ── TIER-1: BASE COMMAND MAPS ──────────────────────────────────────────────
#
# Keyed by base binary name (no extension, lowercase). Every verb the shell
# tool treats as destructive must appear here so the two layers agree.

_READ_COMMANDS = frozenset({
    # cross-platform / POSIX
    "ls", "pwd", "cat", "head", "tail", "less", "more", "wc", "grep", "egrep",
    "fgrep", "find", "locate", "which", "whereis", "file", "stat", "du", "df",
    "ps", "top", "htop", "free", "uptime", "whoami", "id", "groups", "env",
    "printenv", "uname", "hostname", "date", "cal", "echo", "printf", "tree",
    "diff", "cmp", "md5sum", "sha256sum", "cut", "awk", "sed", "sort", "uniq",
    "tr", "basename", "dirname", "realpath", "readlink", "lsblk", "lscpu",
    "lsusb", "lspci", "ip", "ifconfig", "netstat", "ss", "ping", "traceroute",
    "dig", "nslookup", "nproc", "lsof", "pgrep",
    # windows cmd
    "dir", "type", "where", "findstr", "tasklist", "systeminfo", "ver", "vol",
    "set", "chdir", "cd", "cls", "help", "time", "t", "path",
    # powershell
    "get-childitem", "get-content", "get-location", "get-process", "get-service",
    "get-volume", "get-psdrive", "get-command", "get-help", "get-item",
    "get-itemproperty", "test-path", "resolve-path", "select-object",
    "where-object", "foreach-object", "measure-object", "sort-object",
    "format-table", "out-string", "write-output", "write-host", "measure",
    "get-history", "get-date", "get-host", "get-member", "compare-object",
    "select-string", "convertto-json", "convertfrom-json", "split-path",
    "join-path", "get-filehash", "get-acl",
})

_WRITE_COMMANDS = frozenset({
    "mkdir", "md", "touch", "cp", "copy", "rsync", "tee", "ln",
    "git",  # git is read OR write depending on subcommand — refined below
    "pip", "pip3", "npm", "yarn", "pnpm", "cargo", "go", "dotnet",
    "python", "python3", "py", "node", "deno", "bun",
    "curl", "wget", "invoke-webrequest", "iwr",
    "new-item", "set-content", "add-content", "out-file", "copy-item",
    "new-directory", "expand-archive", "compress-archive",
    "tar", "zip", "unzip", "7z",
})

_DESTRUCTIVE_COMMANDS = frozenset({
    "rm", "rmdir", "rd", "del", "erase", "remove-item", "ri",
    "mv", "move", "move-item", "rename", "ren", "ren-item",
    "truncate", "shred", "srm",
    "chmod", "chown", "chgrp", "takeown", "icacls", "attrib",
    "reg", "setx", "sc", "net",
    "pip uninstall", "pipx uninstall", "npm uninstall", "apt", "apt-get",
    "yum", "dnf", "pacman", "brew", "choco", "winget", "scoop",
    "kill", "killall", "pkill", "taskkill", "stop-process",
    "clear-recyclebin",
})

_CATASTROPHIC_COMMANDS = frozenset({
    "mkfs", "mkfs.ext4", "mkfs.xfs", "mkfs.ntfs", "format", "diskpart",
    "fdisk", "parted", "gdisk", "wipefs", "dd", "shutdown", "reboot",
    "halt", "poweroff", "init", "restart-computer", "stop-computer",
    "bcdedit", "sysprep",
})

# Network-download verbs are "write" because they land bytes on disk, but they
# also reach the network — surfaced as a separate reason string.
_NETWORK_COMMANDS = frozenset({
    "curl", "wget", "invoke-webrequest", "iwr", "ftp", "sftp", "scp",
    "ssh", "telnet", "nc", "ncat", "socat",
})

# Shell interpreters that can hide an arbitrary payload behind a flag.
_INTERPRETERS = {
    "cmd": ("/c", "/k"),
    "powershell": ("-command", "-c", "-encodedcommand", "-enc"),
    "pwsh": ("-command", "-c", "-encodedcommand", "-enc"),
    "bash": ("-c",),
    "sh": ("-c",),
    "zsh": ("-c",),
    "fish": ("-c",),
}

# `git` subcommands that only read.
_GIT_READ_SUBCOMMANDS = frozenset({
    "status", "log", "diff", "show", "branch", "remote", "tag", "blame",
    "describe", "rev-parse", "config", "stash", "ls-files", "ls-tree",
    "shortlog", "reflog", "whatchanged", "grep", "help", "version",
})

# Substring pairs that escalate even a whitelisted verb: `rm -rf /`, `del /f /s`.
_CATASTROPHIC_PATTERNS = (
    re.compile(r"\brm\s+[^|;&]*-[a-z]*[rf][a-z]*\s+/(\s|$)"),
    re.compile(r"\brm\s+[^|;&]*--no-preserve-root"),
    re.compile(r"\bdel\s+/[fsq]\b.*\\\*"),
    re.compile(r"\b(format|diskpart)\s+[a-z]:"),
    re.compile(r"\bdd\s+[^|;&]*of=/dev/(sd|nvme|hd)"),
    re.compile(r":\(\)\s*\{\s*:\|:&\s*\};:"),  # fork bomb
)

# Command separators we split on to classify compound commands.
_SEPARATOR_RE = re.compile(r"&&|\|\||\||;|&(?![>&])|\n")


def _base_name(token: str) -> str:
    """Lowercased binary name without path or .exe suffix."""
    name = os.path.basename(token.replace("/", os.sep).replace("\\", os.sep)).lower()
    if name.endswith(".exe"):
        name = name[:-4]
    return name


def _split_segments(command: str) -> list[str]:
    """Splits a command line on shell operator boundaries, preserving order."""
    return [seg.strip() for seg in _SEPARATOR_RE.split(command) if seg.strip()]


def _tokenize(segment: str) -> list[str]:
    """Best-effort argv split; never raises."""
    try:
        return shlex.split(segment, posix=True)
    except ValueError:
        return segment.split()


def _classify_segment(segment: str, shell: str, risk: CommandRisk) -> None:
    """Classifies ONE segment in place (updates `risk`), recursing into
    interpreter escapes so `bash -c "rm -rf /"` is not treated as `bash`."""
    tokens = _tokenize(segment)
    if not tokens:
        return

    base = _base_name(tokens[0])

    # Interpreter escape: peel `cmd /c …`, `powershell -Command …`, `bash -c …`.
    flags = _INTERPRETERS.get(base)
    if flags:
        lowered = [t.lower() for t in tokens[1:]]
        for idx, tok in enumerate(lowered):
            if tok in flags:
                inner = " ".join(tokens[idx + 2:])
                if inner:
                    risk.reasons.append(
                        f"runs a nested `{base}` payload that must be judged on its own"
                    )
                    # The catastrophic pattern scan runs on the OUTER line first,
                    # so a payload hidden inside an interpreter would never be
                    # checked against it. Re-run the scan on the peeled payload
                    # before recursing — otherwise `bash -c 'rm -rf /'` scores
                    # merely "destructive" while the same command typed directly
                    # scores "catastrophic".
                    for pattern in _CATASTROPHIC_PATTERNS:
                        if pattern.search(inner):
                            risk.tier = TIER_CATASTROPHIC
                            risk.reasons.append(
                                "nested payload matches a known catastrophic "
                                "pattern (unrecoverable data loss)"
                            )
                            break
                    for sub in _split_segments(inner):
                        _classify_segment(sub, shell, risk)
                    return
        risk.reasons.append(
            f"launches an interactive `{base}` interpreter (arbitrary follow-on input)"
        )
        risk.tier = _max_tier(risk.tier, TIER_WRITE)
        return

    # `git` — subcommand decides.
    if base == "git" and len(tokens) > 1:
        sub = tokens[1].lower().lstrip("-")
        if sub in _GIT_READ_SUBCOMMANDS:
            risk.reasons.append(f"`git {sub}` only reads repository state")
            return
        risk.reasons.append(f"`git {sub}` can modify the repository or remotes")
        risk.tier = _max_tier(risk.tier, TIER_WRITE)
        return

    # `find … -delete` / `find … -exec rm` are destructive despite `find` being
    # a read verb.
    if base == "find":
        joined = " ".join(tokens).lower()
        if "-delete" in joined or "-exec" in joined:
            risk.reasons.append("`find` with -delete/-exec removes files it matches")
            risk.tier = _max_tier(risk.tier, TIER_DESTRUCTIVE)
            return
        risk.reasons.append("`find` only searches")
        return

    # `sed -i` edits files in place.
    if base == "sed" and any(t.startswith("-i") or t == "--in-place" for t in tokens[1:]):
        risk.reasons.append("`sed -i` rewrites files in place")
        risk.tier = _max_tier(risk.tier, TIER_WRITE)
        return

    # `xargs rm` / `xargs del` — classify the wrapped verb.
    if base == "xargs" and len(tokens) > 1:
        for sub in _split_segments(" ".join(tokens[1:])):
            _classify_segment(sub, shell, risk)
        return

    if base in _CATASTROPHIC_COMMANDS:
        risk.reasons.append(f"`{base}` can destroy the OS, disks, or the machine")
        risk.tier = _max_tier(risk.tier, TIER_CATASTROPHIC)
    elif base in _DESTRUCTIVE_COMMANDS:
        risk.reasons.append(f"`{base}` deletes, overwrites, moves, or alters data/permissions")
        risk.tier = _max_tier(risk.tier, TIER_DESTRUCTIVE)
    elif base in _NETWORK_COMMANDS:
        risk.reasons.append(f"`{base}` reaches the network (downloads/transfers)")
        risk.tier = _max_tier(risk.tier, TIER_WRITE)
    elif base in _WRITE_COMMANDS:
        risk.reasons.append(f"`{base}` creates or modifies files/packages")
        risk.tier = _max_tier(risk.tier, TIER_WRITE)
    elif base in _READ_COMMANDS:
        risk.reasons.append(f"`{base}` is read-only")
    else:
        # Unknown binary: unknown behavior. Treat as write so the caller asks,
        # but say so plainly instead of pretending to know.
        risk.reasons.append(f"`{base}` is not a recognised command (unknown effect)")
        risk.tier = _max_tier(risk.tier, TIER_WRITE)


def _max_tier(current: str, candidate: str) -> str:
    return candidate if _TIER_ORDER[candidate] > _TIER_ORDER[current] else current


def classify_command(command: str, shell: str = "") -> CommandRisk:
    """Classifies a (possibly compound) shell command into a risk tier.

    Pure, dependency-free, never raises. Compound commands are split on
    `&& | || ; &` and every segment is classified; the overall tier is the
    maximum, and the reasons list cites each contributing segment.
    """
    risk = CommandRisk()
    if not command or not command.strip():
        risk.reasons.append("empty command")
        return risk

    stripped = command.strip()
    risk.segments = _split_segments(stripped)
    if not risk.segments:
        risk.reasons.append("empty command")
        return risk

    # Catastrophic pattern scan runs over the WHOLE line first: `rm -rf /` is
    # caught even if it is buried in a pipeline.
    for pattern in _CATASTROPHIC_PATTERNS:
        if pattern.search(stripped):
            risk.tier = TIER_CATASTROPHIC
            risk.reasons.append(
                "matches a known catastrophic pattern (unrecoverable data loss)"
            )
            break

    for segment in risk.segments:
        _classify_segment(segment, shell, risk)

    if not risk.reasons:
        risk.reasons.append("no risky operations detected")
    return risk


# ── BINARY PROBE (no subprocess) ───────────────────────────────────────────

def probe_binary(name: str, worker_path: str = "", shell: str = "") -> Optional[str]:
    """Resolves `name` against `worker_path` (the persistent shell's PATH).

    Returning the resolved absolute path lets the agent say "I'll use
    C:\\…\\ffmpeg.exe" instead of blindly hoping the binary is installed.
    Falls back to the current process PATH when `worker_path` is empty.
    """
    if not name:
        return None
    clean = name.strip().strip('"').strip("'")
    if not clean:
        return None
    # Bail out fast for shell builtins that never resolve to a file.
    if clean.lower() in ("cd", "set", "export", "alias", "echo", "exit"):
        return f"<{clean.lower()} builtin>"

    raw_path = worker_path or os.environ.get("PATH", "")
    sep = ";" if (os.name == "nt" or "\\" in raw_path) else ":"
    exts = [""]
    if os.name == "nt" or shell in ("cmd", "powershell"):
        pathext = os.environ.get("PATHEXT", ".EXE;.CMD;.BAT;.COM")
        exts = [e.lower() for e in pathext.split(";") if e]
        if not clean.lower().endswith(tuple(exts)):
            exts = [""] + exts

    # A path-y argument resolves directly.
    if os.sep in clean or "/" in clean:
        candidate = Path(clean)
        if candidate.is_file():
            return str(candidate)
        return None

    for entry in raw_path.split(sep):
        entry = entry.strip().strip('"')
        if not entry:
            continue
        for ext in exts:
            candidate = Path(entry) / (clean + ext)
            try:
                if candidate.is_file():
                    return str(candidate)
            except OSError:
                continue
    return None


# ── FAILURE DIAGNOSIS ──────────────────────────────────────────────────────

# Ordered most-specific-first: the first matching rule wins.
_FAILURE_RULES: tuple[tuple[re.Pattern, str, str], ...] = (
    (
        re.compile(r"is not recognized as an internal or external command|"
                   r"command not found|not found|"
                   r"is not recognized as the name of a cmdlet", re.I),
        "The command does not exist on this machine (or is not on the PATH).",
        "Run `tool_shell_which` for it first; if missing, install it or use "
        "the platform-native equivalent, then retry.",
    ),
    (
        re.compile(r"permission denied|access is denied|requires elevation|"
                   r"must be run as administrator|operation not permitted", re.I),
        "The command needs higher privileges or the file is locked.",
        "Do NOT retry blindly. Tell the user it needs an elevated shell / that "
        "the file is read-only or in use, and offer a safe alternative path.",
    ),
    (
        re.compile(r"no such file or directory|cannot find the path|"
                   r"the system cannot find the (file|path)|does not exist", re.I),
        "A path argument points at something that is not there.",
        "List the parent directory (`ls` / `dir`) to see the real names, fix "
        "the path (quote spaces, correct extension), then retry.",
    ),
    (
        re.compile(r"being used by another process|resource busy|device or resource busy", re.I),
        "A file is held open by another process.",
        "Identify the holder (`lsof` / `Get-Process` / `tasklist`) and either "
        "close it or target a copy — never force-delete a live file.",
    ),
    (
        re.compile(r"no space left|insufficient disk|not enough (disk|space)|"
                   r"there is not enough space", re.I),
        "The target drive is full.",
        "Run a size breakdown (`du -sh *` / `Get-ChildItem -Recurse | Measure`), "
        "show the biggest items, and propose what to remove BEFORE removing it.",
    ),
    (
        re.compile(r"unauthorized|401|403|invalid (api )?key|authentication failed", re.I),
        "An authentication/credential step failed.",
        "Ask the user to re-authenticate the relevant tool; do not embed or "
        "echo secrets.",
    ),
    (
        re.compile(r"syntax error|unexpected token|was unexpected at this time|"
                   r"is not a valid statement|ParserError", re.I),
        "The command syntax does not match this shell.",
        "Re-issue the command using the syntax of the shell named in the "
        "ENVIRONMENT CONTEXT block; do not retry the identical string.",
    ),
    (
        re.compile(r"could not resolve|name resolution|temporary failure in name resolution|"
                   r"getaddrinfo|connection (refused|timed out)", re.I),
        "A network/DNS step failed.",
        "Check connectivity (`ping` / `Test-NetConnection`) and report it; do "
        "not loop on retries.",
    ),
    (
        re.compile(r"ModuleNotFoundError|No module named|ImportError", re.I),
        "A Python module is missing from the active interpreter.",
        "Confirm which interpreter is active (`python -c \"import sys;print(sys.executable)\"`), "
        "then install into THAT env (`pip install <pkg>`).",
    ),
)


def diagnose_failure(
    command: str,
    output: str,
    exit_code: int,
    shell: str = "",
) -> dict:
    """Turns a failed command into a plain-language cause + next step.

    Novices get stuck on raw stderr. This maps the common failure signatures to
    a human sentence and ONE concrete next action, so the agent can recover
    instead of dumping an error at the user.
    """
    text = f"{output or ''}"
    for pattern, cause, next_step in _FAILURE_RULES:
        if pattern.search(text):
            return {
                "diagnosed": True,
                "cause": cause,
                "next_step": next_step,
                "exit_code": int(exit_code),
            }

    if int(exit_code) == 0:
        return {"diagnosed": False, "cause": "", "next_step": "", "exit_code": 0}

    # Nothing matched — give a genuinely useful generic path, not a shrug.
    retry_safe = classify_command(command, shell)
    hint = (
        "The command exited non-zero with no recognised error signature. Rerun "
        "it with verbose flags to see the real cause"
    )
    if retry_safe.tier == TIER_READ:
        hint += " (the command is read-only, so re-running it is safe)."
    else:
        hint += (
            " — but it can modify data, so inspect its arguments carefully before "
            "re-running."
        )
    return {
        "diagnosed": False,
        "cause": hint,
        "next_step": "Re-run with a verbose/debug flag and read the first error line.",
        "exit_code": int(exit_code),
    }


__all__ = [
    "CommandRisk",
    "TIER_READ",
    "TIER_WRITE",
    "TIER_DESTRUCTIVE",
    "TIER_CATASTROPHIC",
    "classify_command",
    "diagnose_failure",
    "probe_binary",
]
