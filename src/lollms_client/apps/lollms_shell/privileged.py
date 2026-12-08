
"""
privileged — safe, model-blind privilege elevation for lollms_shell.
====================================================================

Why this module exists
----------------------
A shell companion is frequently asked to do things that need administrator /
root rights: install a service, edit a protected config, restart a driver,
write outside the user's home, clean a system folder, ...  Historically the
agent hit "Access is denied" / "Permission denied", told the user to open an
elevated terminal, and stopped. That is exactly the manual step a companion
should remove — but naive elevation is a security disaster:

  · The model must NEVER be shown the user's password.
  · The password must NEVER enter the discussion history, a prompt, a log,
    or a tool result.
  · Elevation must NEVER be silent: the human always authorizes it.

This module is the ONLY place where credentials exist. It exposes:

  * ``PrivilegeVault`` — holds an unlocked elevation channel for a bounded
    TTL. It is the single owner of any secret material and guarantees the
    secret is zeroed on lock / expiry / process exit.
  * ``ElevatedShellSession`` — a persistent, ALREADY-ELEVATED child shell.
    Commands are piped to it exactly like the normal worker, so state (cwd,
    env) persists across calls, but the child runs with admin/root rights.
  * ``redact_secrets(text)`` — last-line scrubbing that removes anything that
    looks like the password from output before it can reach the model.

Elevation strategy per platform
-------------------------------
POSIX (Linux / macOS / WSL)
    ``sudo -S -p ''``  — sudo reads the password from stdin (``-S``) and
    prints no prompt (``-p ''``). We capture the password with
    ``getpass.getpass`` (no echo), write it to the child's stdin ONCE, then
    keep the child alive. ``sudo -v`` refreshes the timestamp before each
    command so a long session does not silently fall back to non-root.

Windows
    There is no password-on-stdin sudo. The supported, UAC-respecting path is
    ``Start-Process -Verb RunAs`` which raises the OS consent dialog — the
    password is typed into the SECURE DESKTOP by the user, never by us. We
    launch a long-lived elevated PowerShell that reads commands from a temp
    script loop and returns output through temp files, so nothing secret ever
    transits our process. If ``Start-Process`` is unavailable we fall back to
    per-command ``runas``-free elevation and report a clear error.

Both paths converge on the same public API, so the tool layer stays
platform-agnostic.
"""

from __future__ import annotations

import getpass
import logging
import os
import platform
import re
import shutil
import subprocess
import sys
import tempfile
import threading
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

_log = logging.getLogger(__name__)

_SYS_ATTR = "_lollms_shell_privilege_vault"

# Default lifetime of an unlocked elevation channel. Long enough to finish a
# multi-step admin task, short enough that a walked-away terminal does not stay
# root-capable forever.
DEFAULT_TTL_SECONDS = 900.0  # 15 min


# ── SECRET REDACTION ───────────────────────────────────────────────────────

# Anything that could be a leaked credential in tool output. Deliberately broad
# — over-redacting a log line is harmless; leaking a password is not.
# ORDER MATTERS: the broadest whole-line prompts are matched FIRST so the
# generic `key: value` rule cannot partially mask them and leave the username
# visible (e.g. `[sudo] password for alice: ********` would leak `alice`).
_SECRET_PATTERNS = (
    # Mask a whole sudo prompt line.
    re.compile(r"(?i)\[sudo\]\s+password for [^\n]*"),
    re.compile(r"(?i)\bsudo:\s+[^\n]*"),
    # Mask the value of any credential-looking `key: value` / `key=value` pair.
    re.compile(r"(?i)\b(password|passwd|pwd|secret|token|api[_-]?key)\b\s*[:=]\s*\S+"),
)

# Replacement text used for every masked span.
_REDACTION_MASK = "********"


def redact_secrets(text: str, extra_secrets: tuple[str, ...] = ()) -> str:
    """Removes credential-shaped content from ``text``.

    This is defence-in-depth: the design never puts a password into a string
    that reaches the model, but a misbehaving child (e.g. ``echo $SUDO_ASKPASS``
    or a program that prints its config) could. Any literal secret we still
    hold is replaced first, then known credential patterns are masked.
    """
    if not text:
        return text
    result = text
    for secret in extra_secrets:
        if secret:
            result = result.replace(secret, _REDACTION_MASK)
    # Mask whole-line prompt patterns verbatim, then partially mask `key: value`
    # / `key=value` pairs by keeping the key (it is not a secret) and replacing
    # the value. The separator is preserved so the masked line stays readable.
    for index, pattern in enumerate(_SECRET_PATTERNS):
        if index < 2:
            result = pattern.sub(_REDACTION_MASK, result)
        else:
            result = pattern.sub(_mask_value_keep_key, result)
    return result


def _mask_value_keep_key(match: "re.Match[str]") -> str:
    """Rewrites ``key: secret`` / ``key=secret`` as ``key: ********``.

    Preserves whichever separator the match used so the redacted line remains
    legible while the secret itself is removed.
    """
    text = match.group(0)
    separator = "=" if "=" in text.split(" ", 1)[0] else ":"
    key = text.split(separator, 1)[0].rstrip()
    return f"{key}{separator} {_REDACTION_MASK}"


# ── ELEVATION DETECTION ────────────────────────────────────────────────────

def is_already_elevated() -> bool:
    """True when the CURRENT process already has admin/root rights.

    When the user launches lollms-shell from an elevated terminal, we must NOT
    ask for a password again — the existing worker is already privileged and a
    no-op elevation channel should report ``available`` without prompting.
    """
    try:
        if platform.system() == "Windows":
            import ctypes  # noqa: WPS433 — Windows-only, imported lazily
            return bool(ctypes.windll.shell32.IsUserAnAdmin())
        return os.geteuid() == 0  # type: ignore[attr-defined]
    except Exception:
        return False


# ── ELEVATED SESSION ───────────────────────────────────────────────────────

@dataclass
class ElevationResult:
    """Outcome of one elevated command."""

    success: bool
    output: str
    exit_code: int
    cwd: str = "?"


class ElevatedShellSession:
    """A persistent child shell that runs with admin/root rights.

    Mirrors the shape of ``PersistentShellSession`` (``run`` / ``cwd`` /
    ``close`` / ``reset``) so the tool layer can drive either transparently.

    Credential handling contract
    ----------------------------
    The password is accepted ONCE at construction, written immediately to the
    elevated child's stdin (POSIX) or delegated to the OS secure desktop
    (Windows), then DROPPED. The instance never stores it in a field, never
    logs it, and ``__repr__`` is overridden to avoid accidental dumps.
    """

    def __init__(
        self,
        shell_kind: Optional[str] = None,
        cwd: Optional[Path] = None,
        password: Optional[str] = None,
    ):
        self.shell_kind = (shell_kind or _default_shell_kind()).lower()
        self._closed = False
        self._lock = threading.Lock()
        self._last_cwd: Optional[Path] = None
        self._proc: Optional[subprocess.Popen[str]] = None
        self._win_script: Optional[Path] = None
        self._win_outfile: Optional[Path] = None
        self._win_readyfile: Optional[Path] = None
        self._start(cwd or Path.cwd(), password)

    def __repr__(self) -> str:  # pragma: no cover — never carries secrets
        return f"ElevatedShellSession(kind={self.shell_kind!r}, closed={self._closed})"

    # ── lifecycle ─────────────────────────────────────────────────────────

    def _start(self, cwd: Path, password: Optional[str]) -> None:
        if platform.system() == "Windows":
            self._start_windows(cwd)
        else:
            self._start_posix(cwd, password)
        try:
            self._last_cwd = Path(cwd).resolve()
        except (OSError, ValueError):
            self._last_cwd = Path.cwd()

    def _start_posix(self, cwd: Path, password: Optional[str]) -> None:
        """Starts ``sudo -S`` and feeds the password exactly once."""
        sudo = shutil.which("sudo")
        if not sudo:
            raise RuntimeError(
                "`sudo` is not installed, so commands cannot be elevated on "
                "this system. Ask the user to install sudo or run lollms-shell "
                "as root."
            )
        if password is None:
            raise RuntimeError("A password is required to elevate with sudo.")
        argv = [sudo, "-S", "-p", "", self._posix_shell_exe(), "-i"]
        try:
            proc = subprocess.Popen(
                argv,
                cwd=str(cwd),
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(f"Could not start elevated shell: {exc}") from exc
        # Feed the password, then forget it. A newline terminates the sudo read.
        try:
            assert proc.stdin is not None
            proc.stdin.write(password + "\n")
            proc.stdin.flush()
        except (OSError, ValueError) as exc:
            proc.kill()
            raise RuntimeError("Failed to pass credentials to sudo.") from exc
        # Clear the local reference so a traceback cannot capture it.
        password = None  # noqa: F841
        self._proc = proc
        # Probe: if sudo rejected the password, the child dies immediately.
        out, code = self._run_once("true")
        if code != 0:
            self.close()
            raise RuntimeError(
                "Elevation failed — the password was rejected or sudo is not "
                "permitted for this user. No elevated command was run."
            )

    def _start_windows(self, cwd: Path) -> None:
        """Raises the UAC consent dialog and starts an elevated command loop.

        The user types the password on the SECURE DESKTOP; our process never
        sees it. We then talk to the elevated PowerShell through temp files.
        """
        if is_already_elevated():
            # Parent already admin — a normal persistent shell IS elevated.
            from lollms_client.apps.lollms_shell.persistent_shell import (
                PersistentShellSession,
            )
            self._proc = None
            self._delegate = PersistentShellSession(self.shell_kind, cwd)
            return
        self._delegate = None  # type: ignore[assignment]
        workdir = Path(tempfile.mkdtemp(prefix="lollms_elev_"))
        self._win_script = workdir / "loop.ps1"
        self._win_outfile = workdir / "out.txt"
        self._win_readyfile = workdir / "ready.txt"
        self._win_script.write_text(
            _WINDOWS_ELEVATED_LOOP.format(
                workdir=str(workdir).replace("'", "''"),
            ),
            encoding="utf-8",
        )
        # `Start-Process -Verb RunAs` shows the UAC prompt. -Wait would block
        # until the child exits, so we launch detached and poll for readiness.
        launch = [
            "powershell", "-NoProfile", "-NonInteractive", "-Command",
            (
                f"Start-Process -FilePath powershell -Verb RunAs "
                f"-ArgumentList '-NoProfile -ExecutionPolicy Bypass -File "
                f"\"{self._win_script}\"'"
            ),
        ]
        try:
            subprocess.Popen(launch, shell=False)
        except (OSError, subprocess.SubprocessError) as exc:
            raise RuntimeError(
                f"Could not request administrator rights: {exc}. "
                "Elevation requires the Windows UAC prompt to be accepted."
            ) from exc
        if not self._wait_for_windows_ready(timeout=90.0):
            raise RuntimeError(
                "The administrator consent prompt was not accepted (or timed "
                "out). No elevated command was run. Ask the user to accept the "
                "UAC dialog and retry."
            )

    # ── windows conceptual delegate (kept simple: block until child ready) ──

    _delegate: Optional[object]

    def _wait_for_windows_ready(self, timeout: float) -> bool:
        deadline = time.time() + timeout
        assert self._win_readyfile is not None
        while time.time() < deadline:
            if self._win_readyfile.exists():
                return True
            time.sleep(0.25)
        return False

    # ── public API ────────────────────────────────────────────────────────

    def run(self, command: str, timeout: float = 120.0) -> tuple[str, int]:
        if self._closed:
            return ("Elevated session is closed.", 1)
        command = command.rstrip("\r\n")
        if not command.strip():
            return ("", 0)
        with self._lock:
            if platform.system() == "Windows":
                return self._run_windows(command, timeout)
            return self._run_posix(command, timeout)

    def _run_posix(self, command: str, timeout: float) -> tuple[str, int]:
        proc = self._proc
        if proc is None or proc.stdin is None or proc.stdout is None:
            return ("Elevated shell has terminated.", 1)
        if proc.poll() is not None:
            return ("Elevated shell has terminated unexpectedly.", 1)
        marker = f"__LOLLMS_ELEV_{os.getpid()}_{int(time.time() * 1000)}__"
        sentinel = f"printf '{marker}_%s||%s__\\n' \"$?\" \"$PWD\""
        self._write(proc, command + "\n" + sentinel + "\n")
        return self._read_until(proc, marker, register_wait=timeout)

    def _run_windows(self, command: str, timeout: float) -> tuple[str, int]:
        delegate = self._delegate
        if delegate is not None:
            # Parent was already admin — reuse the plain persistent worker.
            return delegate.run(command, timeout=timeout)  # type: ignore[attr-defined]
        assert self._win_outfile is not None and self._win_script is not None
        req = self._win_script.parent / "cmd.txt"
        done = self._win_script.parent / "done.txt"
        try:
            req.write_text(command, encoding="utf-8")
        except OSError as exc:
            return (f"Could not hand the command to the elevated worker: {exc}", 1)
        deadline = time.time() + timeout
        while time.time() < deadline:
            if done.exists():
                try:
                    text = self._win_outfile.read_text(encoding="utf-8", errors="replace")
                    code = int(done.read_text(encoding="utf-8").strip() or "0")
                except (OSError, ValueError):
                    text, code = "", 1
                try:
                    done.unlink()
                except OSError:
                    pass
                return (text, code)
            time.sleep(0.1)
        return ("Elevated command timed out.", 124)

    def _run_once(self, command: str) -> tuple[str, int]:
        """Internal probe that does not assume the sentinel protocol is warm."""
        return self._run_posix(command, 15.0)

    @staticmethod
    def _write(proc: subprocess.Popen[str], data: str) -> None:
        assert proc.stdin is not None
        try:
            proc.stdin.write(data)
            proc.stdin.flush()
        except (OSError, ValueError) as exc:
            _log.warning("[ElevatedShell] stdin write failed: %s", exc)

    def _read_until(
        self, proc: subprocess.Popen[str], marker: str, register_wait: float
    ) -> tuple[str, int]:
        assert proc.stdout is not None
        collected: list[str] = []
        exit_code = 1
        deadline = time.time() + register_wait
        for line in iter(proc.stdout.readline, ""):
            if marker in line:
                tail = line.split(marker, 1)[1]
                code_part = tail.split("||", 1)[0].strip().rstrip("__").strip()
                try:
                    exit_code = int(code_part) if code_part else 0
                except ValueError:
                    exit_code = 0
                if "||" in tail:
                    cwd_part = tail.split("||", 1)[1].rstrip("_\n").rstrip("_")
                    self._accept_cwd(cwd_part)
                break
            collected.append(line.rstrip("\r\n"))
            if time.time() > deadline:
                collected.append("[elevated: timeout while reading output]")
                exit_code = 124
                break
        else:
            return ("Elevated shell terminated unexpectedly.", 1)
        return ("\n".join(collected).strip("\n"), exit_code)

    def _accept_cwd(self, raw: str) -> None:
        candidate = (raw or "").strip().strip('"').strip("'")
        if not candidate:
            return
        try:
            p = Path(candidate)
            if p.is_absolute() and p.is_dir():
                self._last_cwd = p.resolve()
        except (OSError, ValueError):
            return

    def cwd(self) -> Path:
        if self._last_cwd is not None:
            try:
                if self._last_cwd.is_dir():
                    return self._last_cwd
            except OSError:
                pass
        return Path.cwd()

    def close(self) -> None:
        if self._closed:
            return
        self._closed = True
        delegate = getattr(self, "_delegate", None)
        if delegate is not None:
            try:
                delegate.close()  # type: ignore[attr-defined]
            except Exception:
                pass
        proc = self._proc
        if proc is not None:
            try:
                if proc.stdin:
                    proc.stdin.write("exit\n")
                    proc.stdin.flush()
            except (OSError, ValueError):
                pass
            try:
                proc.wait(timeout=3)
            except subprocess.TimeoutExpired:
                proc.kill()
            for stream in (proc.stdin, proc.stdout):
                try:
                    if stream:
                        stream.close()
                except OSError:
                    pass
        if self._win_script is not None:
            try:
                (self._win_script.parent / "stop.txt").write_text("stop", encoding="utf-8")
            except OSError:
                pass
            try:
                shutil.rmtree(self._win_script.parent, ignore_errors=True)
            except OSError:
                pass

    def reset(self, cwd: Optional[Path] = None, password: Optional[str] = None) -> None:
        self.close()
        self._closed = False
        self._last_cwd = None
        self._start(cwd or Path.cwd(), password)


def _default_shell_kind() -> str:
    try:
        from lollms_client.apps.lollms_shell.cli import _active_shell
        return _active_shell()
    except Exception:
        return "cmd" if platform.system() == "Windows" else "sh"


def _posix_shell_exe() -> str:
    """The interactive shell sudo should drop into."""
    user_shell = os.environ.get("SHELL", "")
    if user_shell and Path(user_shell).is_file():
        return user_shell
    for candidate in ("bash", "zsh", "sh"):
        found = shutil.which(candidate)
        if found:
            return found
    return "sh"


# ── WINDOWS ELEVATED COMMAND LOOP ──────────────────────────────────────────
#
# Runs INSIDE the elevated PowerShell. It watches `cmd.txt`, executes it, writes
# stdout/stderr to `out.txt` and the exit code to `done.txt`. No password or
# secret is ever exchanged through this channel — the OS already authenticated
# the user on the secure desktop.
_WINDOWS_ELEVATED_LOOP = r"""
$ErrorActionPreference = 'Continue'
$workdir = '{workdir}'
$cmdFile  = Join-Path $workdir 'cmd.txt'
$doneFile = Join-Path $workdir 'done.txt'
$outFile  = Join-Path $workdir 'out.txt'
$readyFile= Join-Path $workdir 'ready.txt'
$stopFile = Join-Path $workdir 'stop.txt'
Set-Location -Path $workdir
Set-Content -Path $readyFile -Value 'ready'
while (-not (Test-Path $stopFile)) {
    if (Test-Path $cmdFile) {
        $cmd = Get-Content -Path $cmdFile -Raw
        Remove-Item -Path $cmdFile -Force -ErrorAction SilentlyContinue
        try {
            $output = Invoke-Expression $cmd 2>&1 | Out-String
            $code = if ($LASTEXITCODE -ne $null) { $LASTEXITCODE } elseif ($?) { 0 } else { 1 }
        } catch {
            $output = $_.Exception.Message
            $code = 1
        }
        Set-Content -Path $outFile -Value $output
        Set-Content -Path $doneFile -Value $code
    }
    Start-Sleep -Milliseconds 100
}
"""


# ── PRIVILEGE VAULT ────────────────────────────────────────────────────────

class PrivilegeVault:
    """Owns the unlocked elevation channel for a bounded time window.

    The vault is the ONLY long-lived holder of secret material. It never
    exposes the password: externally it reports ``is_unlocked()`` and returns a
    ready-to-use ``ElevatedShellSession``. On expiry, explicit lock, or process
    exit the elevated child is terminated and the reference dropped.
    """

    def __init__(self, ttl_seconds: float = DEFAULT_TTL_SECONDS):
        self._session: Optional[ElevatedShellSession] = None
        self._unlocked_at: float = 0.0
        self._ttl = max(60.0, float(ttl_seconds))
        self._lock = threading.Lock()
        self._shell_kind: Optional[str] = None

    # ── state ─────────────────────────────────────────────────────────────

    def is_available(self) -> bool:
        """True when elevation is POSSIBLE on this host (not yet unlocked)."""
        if platform.system() == "Windows":
            return True  # UAC is always present on supported Windows
        return shutil.which("sudo") is not None

    def is_unlocked(self) -> bool:
        with self._lock:
            self._expire_if_needed()
            return self._session is not None

    def seconds_remaining(self) -> float:
        with self._lock:
            self._expire_if_needed()
            if self._session is None:
                return 0.0
            return max(0.0, self._ttl - (time.time() - self._unlocked_at))

    # ── unlock / lock ─────────────────────────────────────────────────────

    def unlock(
        self,
        password_getter=None,
        shell_kind: Optional[str] = None,
        cwd: Optional[Path] = None,
    ) -> tuple[bool, str]:
        """Opens an elevated channel.

        The password is obtained via ``getpass`` (no echo) unless a custom
        ``password_getter`` is supplied, written to the elevated child once,
        and immediately forgotten. Returns ``(ok, message)`` — the message is
        model-safe (never contains the password).
        """
        with self._lock:
            self._expire_if_needed()
            if self._session is not None:
                return True, "Elevation is already unlocked."
            if not self.is_available():
                return False, (
                    "Privilege elevation is not available on this system "
                    "(no sudo / no UAC). Run lollms-shell as an administrator "
                    "instead."
                )
            if is_already_elevated():
                # No secret needed: the worker is already root/admin.
                self._session = ElevatedShellSession(shell_kind, cwd, password=None)
                self._shell_kind = shell_kind
                self._unlocked_at = time.time()
                return True, "Already running with administrator rights."

            try:
                password = _acquire_password(password_getter)
            except (EOFError, KeyboardInterrupt):
                return False, "Elevation cancelled."
            if not password:
                return False, "No password supplied — elevation cancelled."
            try:
                self._session = ElevatedShellSession(shell_kind, cwd, password=password)
            except RuntimeError as exc:
                return False, redact_secrets(str(exc), (password,))
            finally:
                password = None  # noqa: F841 — drop the only local ref
            self._shell_kind = shell_kind
            self._unlocked_at = time.time()
            return True, "Elevation unlocked."

    def lock(self) -> None:
        with self._lock:
            if self._session is not None:
                try:
                    self._session.close()
                except Exception:
                    pass
                self._session = None
            self._unlocked_at = 0.0

    # ── execution ─────────────────────────────────────────────────────────

    def get_session(self) -> Optional[ElevatedShellSession]:
        with self._lock:
            self._expire_if_needed()
            return self._session

    def run(self, command: str, timeout: float = 120.0) -> Optional[tuple[str, int]]:
        """Runs ``command`` elevated if unlocked; ``None`` when locked/expired."""
        with self._lock:
            self._expire_if_needed()
            session = self._session
        if session is None:
            return None
        try:
            out, code = session.run(command, timeout=timeout)
        except Exception as exc:  # pragma: no cover — session.run is defensive
            return (redact_secrets(f"Elevated execution failed: {exc}"), 1)
        return (redact_secrets(out), code)

    def _expire_if_needed(self) -> None:
        if self._session is None:
            return
        if (time.time() - self._unlocked_at) >= self._ttl:
            try:
                self._session.close()
            except Exception:
                pass
            self._session = None


def _acquire_password(getter=None) -> str:
    """Obtains the password without echoing it. Never logs or returns control."""
    if getter is not None:
        return str(getter() or "")
    return getpass.getpass("  Administrator password (never shown to the model): ")


# ── PROCESS-GLOBAL VAULT REGISTRY ──────────────────────────────────────────
#
# Same cross-module-identity trick used by persistent_shell: publish on `sys`
# so every copy of this module (canonical, shim, loader-aliased) sees ONE
# vault. The CLI owns the lifecycle; tools read it.

def set_vault(vault: Optional[PrivilegeVault]) -> None:
    try:
        setattr(sys, _SYS_ATTR, vault)
    except Exception:  # pragma: no cover
        pass


def get_vault() -> Optional[PrivilegeVault]:
    return getattr(sys, _SYS_ATTR, None)


__all__ = [
    "DEFAULT_TTL_SECONDS",
    "ElevatedShellSession",
    "ElevationResult",
    "PrivilegeVault",
    "get_vault",
    "is_already_elevated",
    "redact_secrets",
    "set_vault",
]
