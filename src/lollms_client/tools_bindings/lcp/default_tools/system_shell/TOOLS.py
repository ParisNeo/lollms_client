import os
import sys
import re
import time
import uuid
import signal
import threading
import subprocess
import platform
import shlex
import locale
from collections import deque
from typing import Any, Dict, List, Optional, Tuple
from pathlib import Path
from ascii_colors import ASCIIColors

TOOL_LIBRARY_NAME = "System Shell"
TOOL_LIBRARY_DESC = (
    "Executes shell commands (bash, cmd, powershell) with adjustable autonomy levels "
    "for environment management and tooling. Supports long-running background jobs with "
    "polling, plus process inspection: list OS processes, check liveness, wait for a "
    "process or job to finish, read its output and kill it."
)
TOOL_LIBRARY_ICON = "⚙️"

AUTONOMY_LEVEL: str = "safe"

#: Which shell interpreter executes commands:
#:   "auto"       — cmd.exe on Windows, /bin/sh elsewhere (the historic default)
#:   "cmd"        — Windows Command Prompt
#:   "powershell" — Windows PowerShell (powershell.exe)
#:   "pwsh"       — PowerShell 7+ (pwsh)
#:   "bash"       | "sh" — POSIX shells
SHELL_KIND: str = "auto"


def _resolve_shell_config(shell: Optional[str]) -> str:
    """Normalizes a configured shell name, falling back to 'auto'."""
    s = str(shell or "auto").strip().lower()
    return s if s in ("auto", "cmd", "powershell", "pwsh", "bash", "sh") else "auto"


def _active_shell_name() -> str:
    """The shell the commands will actually run in (resolved from SHELL_KIND)."""
    kind = _resolve_shell_config(SHELL_KIND)
    if kind != "auto":
        return kind
    return "cmd" if platform.system() == "Windows" else "sh"


def _launch_spec(command: str) -> Tuple[Any, bool]:
    """Builds the Popen command for the active shell.

    Returns ``(argv_or_string, shell_flag)``. ``cmd`` keeps the historic
    ``shell=True`` (COMSPEC) path; PowerShell / bash are invoked explicitly so
    the agent's PowerShell or POSIX syntax is actually executed by that shell.
    """
    kind = _active_shell_name()
    if kind == "cmd":
        return command, True
    if kind == "powershell":
        return ["powershell", "-NoLogo", "-NoProfile", "-Command", command], False
    if kind == "pwsh":
        return ["pwsh", "-NoLogo", "-NoProfile", "-Command", command], False
    if kind in ("bash", "sh"):
        return [kind, "-c", command], False
    return command, True

# Operator-declared AUTHORIZED FOLDERS: absolute, resolved directory paths that
# widen the shell sandbox scope in ``safe`` and ``strict`` autonomy (the gate
# still prompts for genuinely risk-bearing commands; in ``full_access`` the
# gate is bypassed entirely so the list is moot). Declared via
# ``host_tool_configs["system_shell"]["authorized_folders"]``.
_AUTHORIZED_FOLDERS: frozenset = frozenset()
_CONFIRM_HANDLER: Optional[Any] = None

# ──────────────────────────────────────────────────────────────────────────────
# Long-running job support (background execution with polling)
#
# Problem: a shell tool call cannot distinguish a 3-second `dir` from a
# 20-minute compile or a `ffmpeg` encode. A single hard timeout inevitably
# either kills legitimate work or blocks the agent round for too long.
#
# Solution: a bounded background-job manager. The LLM is instructed (in the
# tool description) to:
#   1. Launch the task with `background=true` → receives a `job_id`.
#   2. Call `tool_poll_shell_job(job_id, wait_seconds=N)` → blocks for at
#      most N seconds, returns the current status + output tail.
#   3. Repeat polling until `status == "completed"|"failed"|"killed"`.
#
# Guardrails preserve the DoS protection the hard timeout provided:
#   - `_MAX_BACKGROUND_JOBS` : concurrent job cap.
#   - `_MAX_JOB_IDLE_SECONDS` / `_MAX_JOB_LIFETIME` : auto-kill guard. A job is
#     killed when it has produced NO output for `_MAX_JOB_IDLE_SECONDS` (it
#     looks hung) OR when it reaches the absolute `_MAX_JOB_LIFETIME` cap.
#     Work that keeps producing output (compilers, encoders, trainers) is NOT
#     killed just for being slow — the concurrency cap is the DoS control.
#   - `_MAX_CAPTURE_BYTES`   : bounded per-stream capture (ring-buffer).
#   - `_MAX_POLL_WAIT`       : bounded poll wait so the agent round never hangs.
#   - Process-tree kill on request and on lifetime/idle expiry.
#   - Every launch passes through the SAME autonomy classifier as foreground.
# ──────────────────────────────────────────────────────────────────────────────

def _env_float(name: str, default: float) -> float:
    """Reads a float knob from the environment, falling back to `default`."""
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return float(raw)
    except (TypeError, ValueError):
        return default


_MAX_BACKGROUND_JOBS: int = 8
# Absolute wall-clock cap per job. Overridable with
# `LOLLMS_SHELL_MAX_JOB_LIFETIME` (seconds; <= 0 disables the absolute cap).
# Default: 4 hours — long enough for real builds/encodes/training runs, while
# still bounding a leaked job. The IDLE watchdog below is the primary guard.
_MAX_JOB_LIFETIME: float = _env_float("LOLLMS_SHELL_MAX_JOB_LIFETIME", 4 * 3600.0)
# A job that produces NO output for this long is treated as hung and killed.
# Overridable with `LOLLMS_SHELL_JOB_IDLE_TIMEOUT` (seconds; <= 0 disables).
_MAX_JOB_IDLE_SECONDS: float = _env_float("LOLLMS_SHELL_JOB_IDLE_TIMEOUT", 1800.0)
_MAX_CAPTURE_BYTES: int = 512 * 1024         # 512 KiB per stream
_KEEP_FINISHED_JOBS: int = 32                # retained completed/failed jobs
# Task: a poll that blocks a minute freezes the whole agent turn (and in a
# multi-agent worker it stalls the entire round — the model appears stuck
# between tool calls). Keep the cap low so a poll returns promptly with the
# job's current status; the model can always poll again in the next step.
_MAX_POLL_WAIT: float = 8.0                 # cap on tool_poll_shell_job wait
_FOREGROUND_DEFAULT_TIMEOUT: float = 420.0
_FOREGROUND_MAX_TIMEOUT: float = 600.0       # 10 minutes absolute foreground cap
#: When a foreground wait expires, wait this much longer before handing the
#: job back as a background handle. Most builds finish this soon after the
#: timeout — returning the real output inline beats forcing a poll round (which
#: small models routinely skip, losing the result).
_PROMOTED_GRACE_WAIT: float = 30.0


class _ShellJob:
    """In-memory record for a background shell job with a bounded output ring."""

    __slots__ = (
        "job_id", "command", "proc", "started_at", "finished_at",
        "stdout_buf", "stderr_buf", "stdout_total", "stderr_total",
        "last_activity_at",
        "return_code", "error_msg", "status",
        "_lock", "_done_event", "_stdout_thread", "_stderr_thread",
        "_killed_by", "_killed_at", "progress_cb",
    )

    def __init__(self, job_id: str, command: str, proc: subprocess.Popen):
        self.job_id = job_id
        self.command = command
        self.proc = proc
        self.started_at = time.time()
        self.finished_at: Optional[float] = None
        # Last time the process produced ANY output. The lifespan watchdog
        # kills IDLE jobs (no output for N seconds); a job that keeps writing
        # output is alive and is NOT killed for merely being long-running.
        self.last_activity_at: float = self.started_at
        # Bounded ring buffers: keep the LAST N bytes so the tail is what the
        # LLM needs when it polls (early output of a long task is usually noise,
        # whereas the last lines are what the model has to react to).
        self.stdout_buf: deque = deque(maxlen=_MAX_CAPTURE_BYTES)
        self.stderr_buf: deque = deque(maxlen=_MAX_CAPTURE_BYTES)
        self.stdout_total: int = 0
        self.stderr_total: int = 0
        self.return_code: Optional[int] = None
        self.error_msg: Optional[str] = None
        self.status: str = "running"   # running | completed | failed | killed
        self._lock = threading.Lock()
        self._done_event = threading.Event()
        self._stdout_thread: Optional[threading.Thread] = None
        self._stderr_thread: Optional[threading.Thread] = None
        self._killed_by: Optional[str] = None
        self._killed_at: Optional[float] = None
        # Optional per-line callback (line, metadata) for live host streaming.
        # Foreground calls set it; background calls leave it None.
        self.progress_cb: Optional[Any] = None


_JOBS: Dict[str, _ShellJob] = {}
_JOBS_LOCK = threading.Lock()


def _bounded_append(buf: deque, total_attr_ref: List[int], chunk: str) -> None:
    """Appends `chunk` to a bounded ring buffer, tracking bytes-in for truncation flags."""
    if not chunk:
        return
    total_attr_ref[0] += len(chunk)
    # Split into characters-safe chunks: `deque(maxlen=N)` elements, one per char,
    # would waste memory. Instead, keep short string blocks. When the buffer is
    # near the cap, drop oldest blocks until under the cap.
    buf.append(chunk)
    current = sum(len(b) for b in buf)
    while current > _MAX_CAPTURE_BYTES and len(buf) > 1:
        dropped = buf.popleft()
        current -= len(dropped)


def _join_bounded(buf: deque) -> str:
    return "".join(buf)


def _trim_jobs_locked() -> None:
    """Retains at most `_KEEP_FINISHED_JOBS` finished jobs (oldest first removal)."""
    finished = [
        (jid, job) for jid, job in _JOBS.items()
        if job.status in ("completed", "failed", "killed")
    ]
    if len(finished) <= _KEEP_FINISHED_JOBS:
        return
    finished.sort(key=lambda kv: kv[1].finished_at or kv[1].started_at)
    to_remove = len(finished) - _KEEP_FINISHED_JOBS
    for jid, _job in finished[:to_remove]:
        _JOBS.pop(jid, None)


def _kill_process_tree(proc: subprocess.Popen) -> None:
    """Terminates a process AND its children (cross-platform best-effort)."""
    if proc is None:
        return
    try:
        if proc.poll() is not None:
            return
    except Exception:
        return

    if platform.system() == "Windows":
        # `taskkill /F /T` kills the whole tree rooted at the PID. The command
        # is invoked DIRECTLY (not via shell) so it cannot be intercepted yet
        # again by our own classifier — that would block cleanup.
        try:
            subprocess.run(
                ["taskkill", "/F", "/T", "/PID", str(proc.pid)],
                capture_output=True, check=False, timeout=10,
            )
            return
        except Exception:
            pass

    # POSIX / fallback: try process group, then terminate/kill.
    try:
        os.killpg(os.getpgid(proc.pid), signal.SIGTERM)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass
    try:
        proc.wait(timeout=3)
    except Exception:
        try:
            os.killpg(os.getpgid(proc.pid), signal.SIGKILL)
        except Exception:
            try:
                proc.kill()
            except Exception:
                pass


def _console_encoding() -> str:
    """Best guess for the OS console code page (cp850 on a French Windows…)."""
    if platform.system() == "Windows":
        try:
            import ctypes
            cp = int(ctypes.windll.kernel32.GetOEMCP())
            if cp:
                return f"cp{cp}"
        except Exception:
            pass
    try:
        enc = locale.getpreferredencoding(False)
        if enc:
            return enc
    except Exception:
        pass
    return "cp1252"


_CONSOLE_ENCODING = _console_encoding()


def _decode_console(raw: bytes) -> str:
    """Decode a child-process line so BOTH UTF-8 tools (git/python) and legacy
    console tools (cmd.exe, ``dir``, ``copy`` in the OEM code page) come out
    correct instead of mojibake (``copiï¿½``)."""
    if not raw:
        return ""
    for enc in ("utf-8", _CONSOLE_ENCODING, "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except (UnicodeDecodeError, LookupError):
            continue
    return raw.decode("utf-8", errors="replace")


def _drain_stream(stream, job: _ShellJob, buf: deque, total_ref: List[int], label: str) -> None:
    """Background reader: pumps one stream into the job's bounded buffer."""
    try:
        for raw in iter(stream.readline, b""):
            if not raw:
                break
            raw_line = _decode_console(raw)
            if not raw_line:
                continue
            _bounded_append(buf, total_ref, raw_line)
            # Mirror the live byte total so polling a RUNNING job reports an
            # accurate count instead of zero until finalize. Also stamp the
            # last-activity time: the lifespan watchdog uses it to distinguish
            # a genuinely hung job from a long-but-productive one.
            with job._lock:
                if label == "stdout":
                    job.stdout_total = total_ref[0]
                else:
                    job.stderr_total = total_ref[0]
                job.last_activity_at = time.time()
            cb = job.progress_cb
            if cb is not None:
                try:
                    cb(raw_line, {"stream": label})
                except Exception:
                    pass
    except Exception as exc:
        with job._lock:
            if not job.error_msg:
                job.error_msg = f"{label} read error: {exc}"
    finally:
        try:
            stream.close()
        except Exception:
            pass


def _finalize_job(job: _ShellJob, return_code: Optional[int], killed_by: Optional[str] = None) -> None:
    """Marks a job as finished exactly once and records its return code."""
    with job._lock:
        if job.status != "running":
            return  # already finalized by kill or lifespan thread
        job.finished_at = time.time()
        job.return_code = return_code
        if killed_by:
            job._killed_by = killed_by
            job._killed_at = job.finished_at
            job.status = "killed"
            job.error_msg = job.error_msg or f"Job terminated: {killed_by}"
        elif return_code == 0:
            job.status = "completed"
        else:
            job.status = "failed"
    job._done_event.set()

    # Trim finished-job retention outside the lock (best-effort).
    with _JOBS_LOCK:
        _trim_jobs_locked()


def _lifespan_watchdog(job: _ShellJob) -> None:
    """Auto-kills a running job that is IDLE or exceeds the absolute lifetime cap.

    Two independent guards:
      * IDLE: no output for `_MAX_JOB_IDLE_SECONDS` → the process looks hung.
      * LIFETIME: wall-clock exceeds `_MAX_JOB_LIFETIME` → hard ceiling.

    A job that keeps producing output (compile, encode, train) is never killed
    merely for being slow — the concurrency cap (`_MAX_BACKGROUND_JOBS`) is the
    DoS control. Both knobs can be tuned via `LOLLMS_SHELL_JOB_IDLE_TIMEOUT` /
    `LOLLMS_SHELL_MAX_JOB_LIFETIME` (<= 0 disables that guard).
    """
    try:
        while not job._done_event.wait(timeout=5.0):
            # Belt: if the process exited on its own, finalize it here too.
            # The reaper thread is the primary exit detector, but on Windows a
            # long-lived grandchild (rustc jobserver, cargo plumbing thread) can
            # occasionally leave `proc.wait()` unsignaled even after the direct
            # child is gone. `poll()` is a cheap non-blocking probe, so this
            # guarantees `_done_event` fires within one watchdog tick no matter
            # what happens to the reaper.
            _polled_rc = job.proc.poll()
            if _polled_rc is not None:
                _finalize_job(job, _polled_rc)
                return
            now = time.time()
            idle_for = now - job.last_activity_at
            elapsed = now - job.started_at

            if _MAX_JOB_IDLE_SECONDS > 0 and idle_for >= _MAX_JOB_IDLE_SECONDS:
                ASCIIColors.warning(
                    f"[system_shell] Job {job.job_id} idle for {idle_for:.0f}s "
                    f"(no output in {_MAX_JOB_IDLE_SECONDS:.0f}s) — auto-killing."
                )
                _kill_process_tree(job.proc)
                _finalize_job(
                    job, None,
                    killed_by=f"idle for {idle_for:.0f}s (no output)",
                )
                return

            if _MAX_JOB_LIFETIME > 0 and elapsed >= _MAX_JOB_LIFETIME:
                ASCIIColors.warning(
                    f"[system_shell] Job {job.job_id} exceeded the absolute "
                    f"{_MAX_JOB_LIFETIME:.0f}s lifetime cap — auto-killing."
                )
                _kill_process_tree(job.proc)
                _finalize_job(
                    job, None,
                    killed_by=f"lifetime exceeded ({_MAX_JOB_LIFETIME:.0f}s)",
                )
                return
    except Exception as exc:
        ASCIIColors.warning(f"[system_shell] Lifespan watchdog error for {job.job_id}: {exc}")


def _launch_job(
    command: str,
    env: Dict[str, str],
    progress_cb: Optional[Any] = None,
) -> Tuple[Optional[_ShellJob], Optional[Dict[str, Any]]]:
    """Launches a supervised job. Returns (job, None) or (None, error_dict).

    The single launch path shared by BOTH modes:
      * background mode ("fire and poll"), and
      * foreground mode, which waits on the same job and — on timeout — adopts
        the still-running process instead of killing it (no work is lost).

    A brief 0.5s probe reports immediate crashes synchronously; if the process
    is still alive, the lifespan watchdog is armed and the live job is returned.
    """
    with _JOBS_LOCK:
        running = sum(
            1 for j in _JOBS.values() if j is not None and j.status == "running"
        )
        if running >= _MAX_BACKGROUND_JOBS:
            return None, {
                "success": False,
                "error": (
                    f"Concurrent job limit reached ({running}/{_MAX_BACKGROUND_JOBS}). "
                    f"Poll or kill an existing job before launching another."
                ),
            }
        job_id = f"job_{uuid.uuid4().hex[:10]}"
        # Reserve the slot NOW before releasing the lock so a concurrent
        # launch cannot race past the cap.
        _JOBS[job_id] = None  # type: ignore[assignment]

    try:
        creationflags = 0
        popen_kwargs: Dict[str, Any] = {}
        if platform.system() == "Windows":
            creationflags = getattr(subprocess, "CREATE_NO_WINDOW", 0) | getattr(
                subprocess, "CREATE_NEW_PROCESS_GROUP", 0
            )
        else:
            # New session → own process group → tree-killable via killpg.
            popen_kwargs["start_new_session"] = True

        # Binary pipes + per-line decoding (_decode_console) so Windows console
        # tools (cmd.exe / dir / copy in the OEM code page) and UTF-8 tools both
        # render correctly instead of mojibake such as "copiï¿½(s)".
        # The command is executed by the CONFIGURED shell (see SHELL_KIND).
        launch_target, use_shell = _launch_spec(command)
        proc = subprocess.Popen(
            launch_target,
            shell=use_shell,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            cwd=os.getcwd(),
            env=env,
            bufsize=0,
            creationflags=creationflags,
            **popen_kwargs,
        )
    except Exception as exc:
        with _JOBS_LOCK:
            _JOBS.pop(job_id, None)
        return None, {"success": False, "error": f"Failed to launch command: {exc}"}

    job = _ShellJob(job_id, command, proc)
    job.progress_cb = progress_cb
    with _JOBS_LOCK:
        _JOBS[job_id] = job

    st_ref: List[int] = [0]
    se_ref: List[int] = [0]
    t_out = threading.Thread(
        target=_drain_stream,
        args=(proc.stdout, job, job.stdout_buf, st_ref, "stdout"),
        daemon=True,
        name=f"shelljob-{job_id}-out",
    )
    t_err = threading.Thread(
        target=_drain_stream,
        args=(proc.stderr, job, job.stderr_buf, se_ref, "stderr"),
        daemon=True,
        name=f"shelljob-{job_id}-err",
    )
    job._stdout_thread = t_out
    job._stderr_thread = t_err
    t_out.start()
    t_err.start()

    # Brief probe: report an immediate crash synchronously. If the process is
    # still running after 0.5s we arm the lifespan watchdog and hand the live
    # job back — the caller decides whether to keep waiting or poll.
    try:
        rc = proc.wait(timeout=0.5)
        t_out.join(timeout=2.0)
        t_err.join(timeout=2.0)
        with job._lock:
            job.stdout_total = st_ref[0]
            job.stderr_total = se_ref[0]
        _finalize_job(job, rc)
    except subprocess.TimeoutExpired:
        watchdog = threading.Thread(
            target=_lifespan_watchdog, args=(job,),
            daemon=True, name=f"shelljob-{job_id}-wdt",
        )
        watchdog.start()

        # ── REAPER THREAD (mandatory for liveness) ──────────────
        # The 0.5s probe above only finalizes FAST commands. Anything that
        # runs longer than 0.5s (any real `cargo build`, `npm install`,
        # ...) leaves `job._done_event` UNSET because nothing else calls
        # `_finalize_job` on natural exit — the lifespan watchdog only
        # finalizes on the *kill* path (idle/lifetime). Without this reaper
        # the foreground wait loop heartbeats "... still running (Ns) ..."
        # forever (up to fg_timeout — then promotes to background where
        # polling STILL reports running until the 30-minute idle kill).
        # This thread blocks on `proc.wait()` (immediate wake on exit) and
        # finalizes the job with the real exit code. `_finalize_job` is
        # idempotent (`if job.status != "running": return`), so a concurrent
        # watchdog kill that already finalized is harmless.
        #
        # We use a NON-BLOCKING `proc.poll()` poll loop rather than a bare
        # `proc.wait()`: on Windows, `Popen.wait()` can stay unsignaled when a
        # detached grandchild (rustc jobserver, cargo plumbing thread) holds
        # the process handle open — exactly the shape of a `cargo build`. A
        # 0.2s poll loop cannot deadlock on an unclosed handle, so the job is
        # finalized within ~0.2s of the direct child's exit regardless.
        def _reaper(p: subprocess.Popen = proc, j: _ShellJob = job) -> None:
            try:
                while not j._done_event.is_set():
                    rc = p.poll()
                    if rc is not None:
                        try:
                            _finalize_job(j, rc)
                        except Exception:
                            pass
                        return
                    j._done_event.wait(timeout=0.2)
            except Exception:
                try:
                    _finalize_job(j, None)
                except Exception:
                    pass

        reaper = threading.Thread(
            target=_reaper, daemon=True, name=f"shelljob-{job_id}-reap",
        )
        reaper.start()

    return job, None


def _start_background_job(command: str, env: Dict[str, str]) -> Dict[str, Any]:
    """Launches a command detached and returns the initial job response."""
    job, error = _launch_job(command, env, progress_cb=None)
    if error is not None:
        return error
    if job is None:
        return {"success": False, "error": "Internal error: job launch returned no job."}

    resp = _job_status_payload(job, include_tail=True)
    resp["success"] = True
    resp["output"] = (
        f"✅ Background job launched: {job.job_id}\n"
        f"Command: {command}\n"
        f"Status: {resp['status']}\n\n"
        f"Poll with: `tool_poll_shell_job(job_id=\"{job.job_id}\", wait_seconds=2)`"
    )
    return resp


def _job_status_payload(job: _ShellJob, include_tail: bool = True) -> Dict[str, Any]:
    """Builds a serialisable status snapshot for one job."""
    with job._lock:
        finished = job.status != "running"
        # Completed drain-join (best effort) once the process exits so we
        # capture the very last flushed bytes.
        if finished and job._stdout_thread and job._stdout_thread.is_alive():
            job._stdout_thread.join(timeout=1.0)
        if finished and job._stderr_thread and job._stderr_thread.is_alive():
            job._stderr_thread.join(timeout=1.0)

        stdout_text = _join_bounded(job.stdout_buf)
        stderr_text = _join_bounded(job.stderr_buf)
        stdout_trunc = len(stdout_text) < job.stdout_total
        stderr_trunc = len(stderr_text) < job.stderr_total

        payload: Dict[str, Any] = {
            "job_id": job.job_id,
            "command": job.command,
            "status": job.status,
            "running": not finished,
            "return_code": job.return_code,
            "started_at": job.started_at,
            "finished_at": job.finished_at,
            "elapsed_seconds": round(
                (job.finished_at or time.time()) - job.started_at, 2
            ),
            "stdout_bytes_total": job.stdout_total,
            "stderr_bytes_total": job.stderr_total,
            "stdout_truncated": stdout_trunc,
            "stderr_truncated": stderr_trunc,
            "error": job.error_msg,
        }
        if include_tail:
            # Cap tail per poll so a huge single poll response cannot blow the
            # agent context window.
            tail_cap = 32 * 1024
            if len(stdout_text) > tail_cap:
                stdout_text = stdout_text[-tail_cap:]
                payload["stdout_truncated"] = True
            if len(stderr_text) > tail_cap:
                stderr_text = stderr_text[-tail_cap:]
                payload["stderr_truncated"] = True
            payload["stdout_tail"] = stdout_text
            payload["stderr_tail"] = stderr_text
        return payload


def set_confirm_handler(handler: Optional[Any]) -> None:
    """Sets a custom confirmation handler across all loaded and persistent LCP module instances."""
    global _CONFIRM_HANDLER
    _CONFIRM_HANDLER = handler
    for mod_name, mod in list(sys.modules.items()):
        if "system_shell" in mod_name and mod is not sys.modules.get(__name__):
            try:
                mod._CONFIRM_HANDLER = handler
            except Exception:
                pass


def set_authorized_folders(folders: Optional[Any]) -> frozenset:
    """Registers the operator-declared AUTHORIZED FOLDERS list for the shell.

    Accepts an iterable of path-like strings (or a single string). Invalid
    entries are ignored. Returns the normalized, resolved frozenset.
    """
    global _AUTHORIZED_FOLDERS
    normalized: set = set()
    if folders is None:
        _AUTHORIZED_FOLDERS = frozenset()
        return _AUTHORIZED_FOLDERS
    if isinstance(folders, (str, Path)):
        candidates = [folders]
    elif isinstance(folders, (list, tuple, set, frozenset)):
        candidates = list(folders)
    else:
        ASCIIColors.warning(
            f"[System Shell] Ignoring invalid authorized_folders config "
            f"(expected a list of paths, got {type(folders).__name__})."
        )
        _AUTHORIZED_FOLDERS = frozenset()
        return _AUTHORIZED_FOLDERS
    for entry in candidates:
        if not isinstance(entry, (str, Path)):
            continue
        raw = str(entry).strip()
        if not raw:
            continue
        try:
            normalized.add(str(Path(raw).resolve()))
        except Exception:
            continue
    _AUTHORIZED_FOLDERS = frozenset(normalized)
    return _AUTHORIZED_FOLDERS


def init_tools_library(config: dict|None = None) -> None:
    global AUTONOMY_LEVEL, _CONFIRM_HANDLER, SHELL_KIND
    if config and isinstance(config, dict):
        SHELL_KIND = _resolve_shell_config(config.get("shell") or config.get("shell_kind"))
        ASCIIColors.debug(f"[System Shell] Host configured shell: {SHELL_KIND} (active: {_active_shell_name()})")
        autonomy = config.get("autonomy_level", "safe").lower().strip()
        if autonomy in ("strict", "safe", "full_access"):
            AUTONOMY_LEVEL = autonomy
            ASCIIColors.debug(f"[System Shell] Host configured autonomy level: {AUTONOMY_LEVEL}")
        else:
            ASCIIColors.warning(f"[System Shell] Invalid autonomy level '{autonomy}' received. Defaulting to 'safe'.")
            AUTONOMY_LEVEL = "safe"
        if "authorized_folders" in config:
            set_authorized_folders(config.get("authorized_folders"))
        if "confirm_handler" in config:
            set_confirm_handler(config.get("confirm_handler"))
    else:
        AUTONOMY_LEVEL = "safe"


_NETWORK_DOWNLOAD_COMMANDS = {
    "curl", "wget", "nc", "ncat", "netcat", "ssh", "scp", "sftp", "ftp",
    "telnet", "certutil", "bitsadmin", "nslookup", "ping", "tracert",
    "traceroute", "nmap", "tshark", "tcpdump", "iwr", "irm",
    "invoke-webrequest", "invoke-restmethod", "start-bitstransfer"
}

_SYSTEM_DESTRUCTIVE_COMMANDS = {
    "format", "diskpart", "shutdown", "reboot", "taskkill", "kill", "pkill",
    "reg", "regedit", "net", "netsh", "sc", "chmod", "chown", "useradd",
    "usermod", "iptables", "ufw"
}

def _path_is_authorized(path_like: str) -> bool:
    """True iff ``path_like`` resolves inside an operator-authorized folder."""
    if not _AUTHORIZED_FOLDERS:
        return False
    try:
        resolved = os.path.normcase(os.path.abspath(str(Path(path_like))))
    except (ValueError, OSError, TypeError):
        return False
    for root in _AUTHORIZED_FOLDERS:
        try:
            root_nc = os.path.normcase(os.path.abspath(root))
            if os.path.commonpath([resolved, root_nc]) == root_nc:
                return True
        except (ValueError, OSError):
            continue
    return False


def _command_paths_are_authorized(command: str) -> bool:
    """True iff every absolute path-like token in ``command`` is authorized.

    Conservative: requires at least one absolute path token (a bare relative
    command uses the workspace CWD, which needs no widening) and ALL of them
    to resolve inside an ``authorized_folders`` root. Any unauthorized absolute
    path keeps the command outside the widened scope (so the normal gate runs).
    """
    if not _AUTHORIZED_FOLDERS:
        return False
    try:
        parts = shlex.split(command, posix=(platform.system() != "Windows"))
    except ValueError:
        parts = command.split()
    absolute_paths = []
    for token in parts:
        cleaned = token.strip().strip('"\'')
        if not cleaned or cleaned.startswith("-"):
            continue
        if "://" in cleaned:
            continue
        try:
            p = Path(cleaned)
        except (ValueError, OSError):
            continue
        if p.is_absolute():
            absolute_paths.append(cleaned)
    if not absolute_paths:
        return False
    return all(_path_is_authorized(ap) for ap in absolute_paths)


#: Build / compile / test toolchain binaries. These are routine *coding* actions
#: (compiling, running tests, bundling) that a coding agent must be able to run
#: without confirming each invocation. They are auto-approved ONLY for build-like
#: subcommands: a package-manager verb that fetches or publishes (install/add/
#: publish/login/update/upgrade) is still routed through the gate — see
#: ``_PACKAGE_NETWORK_VERBS`` in :func:`_classify_shell_command`.
_BUILD_COMMANDS = {
    # ── Rust ──
    "cargo", "rustc", "rustup", "rustfmt", "clippy-driver", "rustdoc",
    # ── Node / JS / TS ──
    "npm", "npx", "yarn", "pnpm", "bun", "corepack", "node", "nodejs",
    "deno", "tsc", "ts-node", "esbuild", "webpack", "webpack-cli",
    "vite", "rollup", "parcel", "swc", "babel", "gulp", "grunt",
    "prettier", "eslint", "tslint", "stylelint",
    "jest", "vitest", "mocha", "karma", "ava", "tap", "playwright",
    "cypress", "puppeteer", "sass", "lessc", "postcss", "node-gyp",
    # ── C / C++ / native build systems ──
    "make", "cmake", "ninja", "meson", "autoconf", "automake", "libtool",
    "premake", "premake5", "xmake", "scons", "waf", "b2", "bjam",
    "gcc", "g++", "cc", "c++", "cpp", "clang", "clang++", "clang-cl",
    "gfortran", "ifc", "ifort", "icc", "icpc",
    "ld", "lld", "ld.lld", "ld64", "ar", "ranlib", "nm", "objcopy",
    "objdump", "strip", "strings", "readelf", "size", "addr2line",
    "as", "nasm", "yasm", "llvm-ar", "llvm-nm", "llvm-objdump",
    "clang-format", "clang-tidy", "cppcheck", "include-what-you-use",
    # ── MSVC / Windows toolchain ──
    "msbuild", "cl", "link", "lib", "rc", "midl", "mt", "dumpbin",
    "signtool", "vswhere", "nmake", "devenv", "mt.exe",
    # ── .NET / JVM ──
    "dotnet", "nuget", "mvn", "mvnw", "gradle", "gradlew", "ant", "sbt",
    "javac", "java", "jar", "javadoc", "jshell", "kotlinc", "kotlin",
    "scalac", "scala", "groovyc", "groovy", "clojure", "lein",
    # ── Go / Zig / other compiled languages ──
    "go", "gofmt", "goimports", "golangci-lint", "zig", "swift", "swiftc",
    "xcodebuild", "xcrun", "nim", "nimble", "dmd", "ldc2", "dub",
    "crystal", "ocaml", "ocamlc", "dune", "ghc", "stack", "cabal",
    # ── Python toolchain ──
    "python", "python3", "py", "pyi", "py_compile", "compileall",
    "pydoc", "cython", "cythonize", "pyright", "pylint", "flake8",
    "mypy", "black", "isort", "ruff", "bandit", "coverage", "sphinx-build",
    "pytest", "tox", "nox", "unittest", "poetry", "uv", "pipx",
    "conda", "mamba", "pre-commit", "virtualenv",
    # ── Generic build / task runners ──
    "bazel", "bazelisk", "buck", "buck2", "pants", "just", "task",
    "helm", "kustomize",
}

#: Package-manager subcommands that reach the network or mutate global state.
#: A whitelisted build tool carrying one of these verbs is NOT auto-approved.
_PACKAGE_NETWORK_VERBS = {
    "install", "add", "publish", "login", "logout", "update", "upgrade",
    "uninstall", "remove", "delete", "push", "fetch", "pull", "clone",
    "sync", "download", "search", "audit",
}


def _first_subcommand(args: List[str]) -> Optional[str]:
    """Return the first positional token of ``args`` (skipping flags/versions).

    Used to isolate a package manager's real subcommand: ``npm --silent install``
    yields ``install``, while ``node scripts/pull.js`` yields the script path
    (not the word ``pull``).
    """
    for token in args:
        t = token.strip().strip('"\'')
        if not t or t.startswith("-") or t.startswith("/"):
            continue
        return t
    return None


def _get_safe_commands() -> set:
    is_windows = platform.system() == "Windows"
    cmds = {
        "dir", "echo", "type", "cd", "pip", "python", "py", "git",
        "ls", "pwd", "cat", "head", "tail", "mkdir", "rmdir", "del",
        "where", "which", "set", "env"
    }
    cmds |= _BUILD_COMMANDS
    if is_windows:
        cmds.update({
            "copy", "move", "ren", "rename", "md", "rd", "cls", "erase", "if",
            "chdir", "pushd", "popd", "tree", "find", "findstr",
            "sort", "more", "help", "ver", "vol", "label", "time", "date"
        })
    else:
        cmds.update({"rm", "cp", "mv", "touch", "grep", "clear", "export", "find", "sort"})
    return cmds

# ── POSIX-on-Windows pre-flight guard ──────────────────────────────────────
# Small models routinely emit POSIX utilities (`mv`, `cp`, `cat`, `ls`, …)
# that simply do not exist on the Windows host shell, which then returns an
# opaque "not recognised" error the model flails on.  This map lets us
# REFUSE the command *before* running it, with an explicit, actionable
# replacement so the model can re-emit a valid Windows command immediately.
_POSIX_ON_WINDOWS_MAP: Dict[str, Tuple[str, str]] = {
    # utility: (cmd.exe suggestion, PowerShell suggestion)
    "mv":     ("move <src> <dst>",                  "Move-Item <src> <dst>"),
    "cp":     ("copy <src> <dst>",                  "Copy-Item <src> <dst>"),
    "rm":     ("del <file>  (or: rmdir /s /q <dir>)", "Remove-Item <path>"),
    "cat":    ("type <file>",                        "Get-Content <file>"),
    "ls":     ("dir  (or: dir /b)",                  "Get-ChildItem"),
    "touch":  ("type nul > <file>",                  "New-Item -ItemType File <file>"),
    "grep":   ("findstr <pattern> <file>",           "Select-String <pattern> <file>"),
    "head":   ("more <file>",                        "Get-Content <file> -First <n>"),
    "tail":   ("(no cmd equivalent)",                "Get-Content <file> -Tail <n>"),
    "wc":     ("find /c /v \"\" <file>  (line count)", "Measure-Object -Line"),
    "find":   ("dir /s /b <pattern>",                "Get-ChildItem -Recurse -Filter <pattern>"),
    "which":  ("where <program>",                    "Get-Command <program>"),
    "ps":     ("tasklist",                           "Get-Process"),
    "kill":   ("taskkill /PID <pid> /F",             "Stop-Process -Id <pid> -Force"),
    "chmod":  ("(no direct equivalent)",             "icacls <file> /grant <user>:<perms>"),
    "ln":     ("mklink <link> <target>",             "New-Item -ItemType SymbolicLink -Path <link> -Target <target>"),
    "sed":    ("(no direct equivalent)",             "PowerShell: (Get-Content <file>) -replace '<a>','<b>'"),
    "awk":    ("(no direct equivalent)",             "PowerShell or Python - not available in cmd.exe"),
    "clear":  ("cls",                                "Clear-Host"),
}


#: A pipe into an interactive pager, which waits for a keypress and hangs the
#: shell tool. `2>&1 | more` is the classic offender from models on Windows.
_PAGER_PIPE_RE = re.compile(
    r"\s*\|\s*(?:more|less|most)\b(?:\s|$|\")", re.IGNORECASE
)


def _strip_pager_pipe(command: str) -> tuple[str, bool]:
    """Remove a trailing pipe into a blocking pager (``| more`` / ``| less`` / …).

    Returns ``(clean_command, was_modified)``. A pager would block the shell
    until a keypress — and this tool already captures and bounds the output —
    so stripping it is always safe and turns a wasted round into a real run
    instead of a hard failure the model has to re-issue by hand.
    """
    if not command or not _PAGER_PIPE_RE.search(command):
        return command, False
    # Strip every pager pipe (usually just the trailing one), leaving the rest
    # of the pipeline intact: `cargo build 2>&1 | more` → `cargo build 2>&1`.
    cleaned = _PAGER_PIPE_RE.sub("", command).rstrip()
    # A dangling pipe left behind (e.g. `cmd1 | more | more`) is removed too.
    cleaned = re.sub(r"\s*\|\s*$", "", cleaned).rstrip()
    return cleaned, cleaned != command


def _pager_pipe_hint(command: str) -> Optional[str]:
    """Actionable re-emit hint when ``command`` pipes into a blocking pager."""
    if not command or not _PAGER_PIPE_RE.search(command):
        return None
    return (
        "The command pipes its output into an interactive pager (more / less / most), "
        "which WAITS for a keypress and hangs the shell — nothing is returned. "
        "This tool already captures and bounds the output, so no pager is needed. "
        "Re-issue the command WITHOUT the pager, e.g. `cargo build 2>&1` "
        "instead of `cargo build 2>&1 | more`."
    )


def _windows_posix_command_hint(command: str, is_windows: bool) -> Optional[str]:
    """Returns an actionable re-emit hint when ``command`` is a POSIX utility
    that will NOT work on Windows cmd.exe.  ``None`` when the command is OK
    (or looks Windows-native)."""
    if not is_windows or not isinstance(command, str):
        return None
    stripped = command.strip()
    if not stripped:
        return None
    # Only look at the LEADING token (optionally after a prompt-prefix $ / > etc.)
    head = re.sub(r'^(?:[$>#%]|PS>)\s*', '', stripped)
    head_parts = head.split()
    if not head_parts:
        return None
    base = os.path.basename(head_parts[0]).lower()
    if base.endswith(".exe"):
        base = base[:-4]
    suggestion = _POSIX_ON_WINDOWS_MAP.get(base)
    if not suggestion:
        return None
    cmd_tip, ps_tip = suggestion
    return (
        f"The command '{command}' starts with '{base}', which is a POSIX utility "
        f"and does NOT exist on Windows cmd.exe.\n"
        f"Use instead:\n"
        f"  • cmd.exe:    {cmd_tip}\n"
        f"  • PowerShell: {ps_tip}\n"
        f"Re-emit the corrected command."
    )


def _classify_shell_command(command: str) -> tuple[bool, Optional[str]]:
    """
    Evaluates shell command safety in safe mode.
    Returns (is_safe: bool, risky_reason: Optional[str]).
    """
    is_windows = platform.system() == "Windows"
    safe_commands = _get_safe_commands()
    stripped = command.strip()
    if not stripped:
        return True, None

    try:
        parts = shlex.split(stripped, posix=(not is_windows))
    except ValueError:
        parts = stripped.split()

    if not parts:
        return True, None

    base_cmd = os.path.basename(parts[0]).lower()
    if base_cmd.endswith(".exe"):
        base_cmd = base_cmd[:-4]

    # 1. Direct check for Network / Download utilities
    if base_cmd in _NETWORK_DOWNLOAD_COMMANDS:
        return False, f"Outbound network / download utility '{base_cmd}'"

    # 2. Direct check for System Destructive / Privileged commands
    if base_cmd in _SYSTEM_DESTRUCTIVE_COMMANDS:
        return False, f"Privileged / destructive system command '{base_cmd}'"

    # 3. Peeling shell interpreter escapes (cmd /c, powershell -command, bash -c)
    if base_cmd in ("cmd", "powershell", "pwsh", "bash", "sh", "zsh"):
        sub_cmd_parts = []
        for idx, token in enumerate(parts[1:]):
            if token.lower() in ("/c", "-c", "-command", "-enc", "-encodedcommand"):
                sub_cmd_parts = parts[idx + 2:]
                break
        if sub_cmd_parts:
            inner_sub_cmd = " ".join(sub_cmd_parts)
            return _classify_shell_command(inner_sub_cmd)
        else:
            return False, f"Interactive shell interpreter invocation '{base_cmd}'"

    # 4. Inspect Python invocations
    if base_cmd in ("python", "py", "python3"):
        if "-c" in parts:
            idx = parts.index("-c")
            if idx + 1 < len(parts):
                code_payload = parts[idx + 1].lower()
                forbidden_patterns = [
                    "subprocess", "os.system", "os.popen", "pty", "popen",
                    "spawn", "execv", "execl", "socket", "urllib", "requests", "httpx"
                ]
                for p in forbidden_patterns:
                    if p in code_payload:
                        return False, f"Python one-liner with process or network escape '{p}'"
        return True, None

    # 5. Check if command is in safe commands whitelist
    if base_cmd in safe_commands:
        cmd_lower = stripped.lower()
        for net_tool in _NETWORK_DOWNLOAD_COMMANDS:
            if re.search(r'\b' + re.escape(net_tool) + r'\b', cmd_lower):
                return False, f"Command references network tool '{net_tool}'"
        # Build toolchain binaries (cargo, npm, dotnet, …) are auto-approved for
        # build/test subcommands, but a package-manager verb that fetches from or
        # publishes to a registry still requires authorization. Only the
        # SUBCOMMAND (first non-flag token after the binary) is inspected, so a
        # path or flag that merely contains a verb word (e.g. `node scripts/
        # pull.js`) is not falsely gated.
        if base_cmd in _BUILD_COMMANDS:
            subcommand = _first_subcommand(parts[1:])
            if subcommand and subcommand.lower() in _PACKAGE_NETWORK_VERBS:
                return False, (
                    f"Build tool '{base_cmd}' subcommand '{subcommand}' reaches the "
                    f"network or mutates global state"
                )
        return True, None

    # 6. Authorized-folder scope widening (safe + strict): a command operating
    #    entirely within operator-declared authorized folders is not treated as
    #    an escape. Network/destructive/interpreter escapes were already
    #    rejected above, so only benign commands reach this point.
    if _command_paths_are_authorized(stripped):
        return True, None

    return False, f"Unwhitelisted shell binary '{base_cmd}'"

def _is_safe_command(command: str) -> bool:
    safe, _ = _classify_shell_command(command)
    return safe

def _can_prompt_interactive() -> bool:
    """Checks whether standard input stream is an interactive terminal."""
    if not sys.stdin:
        return False
    try:
        return sys.stdin.isatty()
    except Exception:
        return False

def _prompt_user_validation(command: str, script_label: str) -> Tuple[str, str]:
    """
    Validates command execution using:
      1. Registered host confirm_handler (GUI, async queue, headless API).
      2. Interactive terminal CLI prompt if stdin is a TTY.
      3. Non-interactive fallback: cleanly assumes refusal without blocking.
    """
    global _CONFIRM_HANDLER

    handler = _CONFIRM_HANDLER
    if not handler:
        persistent_name = "lollms_client.tools_bindings.lcp.persistent_system_shell"
        if persistent_name in sys.modules:
            handler = getattr(sys.modules[persistent_name], "_CONFIRM_HANDLER", None)

    # 1. Custom host/GUI confirmation handler
    if handler is not None and callable(handler):
        try:
            try:
                res = handler(command, script_label)
            except TypeError:
                try:
                    res = handler(command, script_label, None)
                except TypeError:
                    try:
                        res = handler({
                            "tool_name": "system_shell",
                            "action_type": "shell_command",
                            "command": command,
                            "source": command,
                            "script_label": script_label,
                            "label": script_label,
                            "content": command,
                            "metadata": {"command": command, "autonomy_level": AUTONOMY_LEVEL}
                        })
                    except TypeError:
                        res = handler(command)

            if isinstance(res, tuple):
                decision = res[0]
                reason = res[1] if len(res) > 1 else ""
            elif isinstance(res, bool):
                decision, reason = ("allow", "") if res else ("reject", "Declined by operator.")
            elif isinstance(res, str):
                decision, reason = res, ""
            else:
                decision, reason = "allow", ""
            return str(decision).lower().strip(), str(reason)
        except Exception as handler_err:
            ASCIIColors.warning(f"[system_shell] Confirm handler failed: {handler_err}")
            return "reject", f"Confirmation handler failed: {handler_err}"

    # 2. Interactive terminal prompt
    if _can_prompt_interactive():
        panel_parts = [
            f"[bold cyan]Command:[/bold cyan] [yellow]$ {command}[/yellow]",
            f"[bold cyan]Autonomy Mode:[/bold cyan] [green]{AUTONOMY_LEVEL.upper()}[/green] (Protected Workspace Sandbox)",
            "\n[bold yellow]⚠️  The LLM agent wants to execute this shell command on your system.[/bold yellow]"
        ]

        ASCIIColors.panel(
            "\n".join(panel_parts),
            title=f"[bold yellow]🛡️ Shell Command Authorization ({AUTONOMY_LEVEL.upper()} Mode)[/bold yellow]",
            border_style="yellow"
        )

        while True:
            try:
                choice = input("  Authorize command? [y]es / [n]o / [a]lways for session: ").strip().lower()
            except (EOFError, KeyboardInterrupt):
                print()
                return "reject", "Execution interrupted by operator (Ctrl+C / EOF)."

            if choice in ("", "y", "yes"):
                return "allow", ""
            elif choice in ("a", "always"):
                return "always", ""
            elif choice in ("n", "no"):
                try:
                    reason = input("  Reason / feedback for the LLM (optional, press Enter to skip): ").strip()
                except (EOFError, KeyboardInterrupt):
                    reason = ""
                return "reject", reason or "Operator declined execution."
            else:
                ASCIIColors.yellow("  Invalid choice. Please enter 'y', 'n', or 'a'.")

    # 3. Non-interactive fallback: assume refusal immediately without blocking
    return "reject", "Non-interactive environment: no user interaction channel available to authorize command execution in safe mode (refusal assumed without blocking)."


def tool_execute_shell_command_prompt() -> str:
    """
    Dynamically generates the detailed environment description for tool_execute_shell_command.
    Informs the LLM of the exact OS, underlying shell, CWD, allowed commands, and syntax rules.
    """
    is_windows = platform.system() == "Windows"
    os_name = platform.system()
    os_release = platform.release()
    os_arch = platform.machine()
    cwd = os.getcwd()
    py_exec = sys.executable

    safe_cmds_str = ", ".join(sorted(_get_safe_commands()))

    active_shell = _active_shell_name()
    if is_windows and active_shell == "cmd":
        shell_info = f"""CURRENT SHELL ENVIRONMENT:
- Operating System: {os_name} {os_release} ({os_arch})
- Underlying Shell: cmd.exe (Windows Command Prompt, invoked via %COMSPEC% with shell=True).
  ⚠️ NOT bash, NOT zsh, NOT PowerShell!
- Working Directory (CWD): {cwd}
- Python Executable: {py_exec} (call as 'python', not 'python3')
- Autonomy Mode: {AUTONOMY_LEVEL.upper()}

MANDATORY WINDOWS CMD.EXE SYNTAX RULES:
1. DELETING FILES: Use `del <filename>` or `erase <filename>` (e.g. `del helloworld.py`).
   NEVER use `rm` or `rm -f` (they DO NOT exist in cmd.exe and are blocked).
2. DELETING FOLDERS: Use `rmdir /s /q <folder>` or `rd /s /q <folder>`. NEVER use `rm -rf`.
3. LISTING FILES: Use `dir` or `dir /b` (bare format). NEVER use `ls`.
4. VIEWING FILE CONTENT: Use `type <filename>` (or prefer <unlock_file>). NEVER use `cat`.
5. COPY / MOVE / RENAME: Use `copy`, `move`, `ren` / `rename`.
6. VERIFYING DELETION OR FILE EXISTENCE:
   - Preferred cmd.exe check: `if exist <filename> (echo EXISTS) else (echo NOT_FOUND)`
   - Or Python check: `python -c "import os; print('DELETED' if not os.path.exists('<filename>') else 'EXISTS')"`
   - ⚠️ DO NOT use `dir <filename>` to check if a file was deleted! In cmd.exe, running `dir` on a non-existent file exits with code 1 ('File Not Found' / 'Fichier introuvable'), which marks the tool execution as FAILED.
7. PATH SEPARATORS: Use backslashes '\\' or forward slashes '/' (backslashes are safest for cmd.exe built-in commands like `del`, `dir`, `type`)."""
    elif active_shell in ("powershell", "pwsh"):
        shell_info = f"""CURRENT SHELL ENVIRONMENT:
- Operating System: {os_name} {os_release} ({os_arch})
- Underlying Shell: {'Windows PowerShell (powershell.exe)' if active_shell == 'powershell' else 'PowerShell 7+ (pwsh)'}.
  ⚠️ NOT cmd.exe, NOT bash! Use PowerShell cmdlets, not cmd built-ins.
- Working Directory (CWD): {cwd}
- Python Executable: {py_exec} (call as 'python')
- Autonomy Mode: {AUTONOMY_LEVEL.upper()}

POWERSHELL SYNTAX RULES:
1. LISTING FILES: `Get-ChildItem` or `ls` (alias).
2. VIEWING CONTENT: `Get-Content <file>` (or `type` alias).
3. DELETING: `Remove-Item <file>`; folders: `Remove-Item -Recurse -Force <dir>`.
4. COPY / MOVE: `Copy-Item`, `Move-Item`.
5. EXISTENCE: `Test-Path <file>`.
6. COMMAND CHAINING: use `;` or `&&` (PowerShell 7+). Prefer `&&` only on pwsh.
7. ENV VARS: `$env:PATH` (not `%PATH%`).
8. PATH SEPARATORS: '\\' or '/' (safe)."""
    else:
        shell_info = f"""CURRENT SHELL ENVIRONMENT:
- Operating System: {os_name} {os_release} ({os_arch})
- Underlying Shell: {active_shell} (POSIX shell invoked via `{active_shell} -c`).
- Working Directory (CWD): {cwd}
- Python Executable: {py_exec} (call as 'python3' or 'python')
- Autonomy Mode: {AUTONOMY_LEVEL.upper()}

POSIX SHELL SYNTAX RULES:
1. DELETING FILES: Use `rm <filename>` or `rm -f <filename>`.
2. DELETING FOLDERS: Use `rm -rf <folder>`.
3. LISTING FILES: Use `ls` or `ls -la`.
4. VIEWING FILE CONTENT: Use `cat <filename>` (or prefer <unlock_file>).
5. VERIFYING EXISTENCE: `test -f <filename> && echo EXISTS || echo NOT_FOUND`.
6. PATH SEPARATORS: Use forward slash '/'."""

    if AUTONOMY_LEVEL == "full_access":
        autonomy_desc = (
            "AUTONOMY: FULL ACCESS mode is active. You can run all shell commands, tests, and environment tools."
        )
    elif AUTONOMY_LEVEL == "strict":
        autonomy_desc = (
            "AUTONOMY: STRICT MODE is active. All shell commands require human operator approval."
        )
    else:
        autonomy_desc = (
            f"AUTONOMY: SAFE MODE is active (Default):\n"
            f"• Auto-approved local commands: {safe_cmds_str}\n"
            f"• Network & diagnostic utilities (ping, curl, wget, ssh, nslookup, etc.) are NOT auto-approved and will prompt the user for authorization before running."
        )

    return f"""Executes a shell command in the current workspace directory.
Use this for environment management (pip install), running tests, or interacting with the OS.

{shell_info}

{autonomy_desc}

LONG-RUNNING TASKS (COMPILATION, ENCODING, DEEP SCANS, VIDEO GENERATION):
- A foreground call blocks the agent round and is capped at a wait window
  (default {_FOREGROUND_DEFAULT_TIMEOUT:.0f}s).
- AUTO-PROMOTION SAFETY NET: if a foreground command exceeds its wait window it
  is NOT killed. The still-running process is promoted to a background job and
  you receive its `job_id` (with `auto_promoted: true`). No work is lost — just
  poll that job_id. You should STILL use background mode up-front for known
  long tasks, to avoid a wasted foreground wait.
- For any task likely to exceed ~{_FOREGROUND_DEFAULT_TIMEOUT/2:.0f}s (compiling, video encoding,
  large scans, downloads, model training, package installs, media renders), use BACKGROUND MODE:
    1. Launch: `tool_execute_shell_command(command="...", background=true)`
       → returns a `job_id` immediately.
    2. Poll periodically: `tool_poll_shell_job(job_id="...", wait_seconds=2)`
       → blocks at most `wait_seconds` (cap {_MAX_POLL_WAIT:.0f}s), returns
       status + output tail. Repeat until status is `completed`/`failed`/`killed`.
    3. Retrieve result: `tool_get_shell_job_result(job_id="...")` (final tail).
    4. Terminate early : `tool_kill_shell_job(job_id="...")`.
    5. Inspect all: `tool_list_shell_jobs()`.
    6. Free memory: `tool_cleanup_shell_jobs()`.
- Background jobs are killed ONLY when they are IDLE (no output for
  {_MAX_JOB_IDLE_SECONDS/60:.0f} min — the process looks hung) or when they hit the
  absolute lifetime cap of {_MAX_JOB_LIFETIME/60:.0f} min. A job that keeps producing output
  (compiler, encoder, trainer) is NOT killed for being slow. At most
  {_MAX_BACKGROUND_JOBS} concurrent jobs run at once. Output is truncated to the last
  {_MAX_CAPTURE_BYTES//1024} KiB per stream; the tail is what you receive."""


def tool_execute_shell_command(
    command: str,
    env: Optional[Any] = None,
    background: bool = False,
    wait_timeout_seconds: Optional[float] = None,
) -> Dict[str, Any]:
    """
    Executes a shell command in the current workspace directory.

    Use this for environment management (e.g., pip install), running tests, or
    interacting with the OS.

    Args:
        command (str): The shell command to execute.
        env: Host-injected unified runtime context; its tool_context (when present)
            streams output lines live to the terminal/UI.
        background (bool): When True, the command is launched detached and a
            `job_id` is returned immediately. Use `tool_poll_shell_job` to
            monitor it. Recommended for compilation, encoding, downloads, and
            any long-running task.
        wait_timeout_seconds (float, optional): In foreground mode, overrides
            the default {_FOREGROUND_DEFAULT_TIMEOUT:.0f}s wait window for this call (capped
            at {_FOREGROUND_MAX_TIMEOUT:.0f}s). If the command exceeds it, the process is
            auto-promoted to a background job (its job_id is returned). Ignored
            when background=True — background mode returns immediately.
    """
    global AUTONOMY_LEVEL
    tool_ctx = getattr(env, "tool_context", None) if env else None
    is_windows = platform.system() == "Windows"
    autonomy_level = AUTONOMY_LEVEL

    # ── Pre-flight POSIX-on-Windows guard ─────────────────────────────
    # Catch a POSIX utility (`mv`, `cp`, `ls`, `cat`, …) BEFORE hitting the
    # gate or the shell: the model gets an explicit, actionable correction
    # instead of an opaque "not recognised" crash-message.
    _posix_hint = _windows_posix_command_hint(command, is_windows)
    if _posix_hint:
        return {
            "success": False,
            "output": _posix_hint,
            "error": _posix_hint,
        }

    # ── Pre-flight interactive-pager SANITIZER ────────────────────────
    # A command piped into `more` / `less` / `most` BLOCKS: the pager waits for
    # a keypress once a screen fills, so the shell tool hangs until timeout and
    # the model (seeing no result) retries the same command in a loop. The tool
    # ALREADY captures and bounds the output — a pager is never needed — so we
    # strip it and RUN the command instead of failing and wasting a round.
    pager_note = ""
    command, _pager_stripped = _strip_pager_pipe(command)
    if _pager_stripped:
        pager_note = (
            "ℹ️ AUTO-ADJUSTED: the command piped into an interactive pager "
            "(more / less / most), which would block the shell forever. The "
            "pager was removed and the command was executed as-is — this tool "
            "already captures and bounds the output.\n"
            f"   Executed: $ {command}\n"
        )

    # ── Foreground timeout resolution (bounded) ──────────────────────────────
    fg_timeout = _FOREGROUND_DEFAULT_TIMEOUT
    if wait_timeout_seconds is not None:
        try:
            fg_timeout = float(wait_timeout_seconds)
        except (TypeError, ValueError):
            fg_timeout = _FOREGROUND_DEFAULT_TIMEOUT
        if fg_timeout <= 0:
            fg_timeout = _FOREGROUND_DEFAULT_TIMEOUT
        if fg_timeout > _FOREGROUND_MAX_TIMEOUT:
            fg_timeout = _FOREGROUND_MAX_TIMEOUT

    base_env = os.environ.copy()
    base_env["PYTHONUTF8"] = "1"
    base_env["PYTHONIOENCODING"] = "utf-8"
    base_env["PYTHONUNBUFFERED"] = "1"

    # ── Autonomy gate (identical for foreground and background) ──────────────
    try:
        gate_command = command
        if is_windows:
            stripped_cmd = command.strip()
            rmdir_match = re.match(r'^(rmdir|rd)\s+(/[sS]\s+/[qQ]|/[qQ]\s+/[sS])\s+(.+)$', stripped_cmd)
            if rmdir_match:
                cmd_name = rmdir_match.group(1)
                cmd_flags = rmdir_match.group(2)
                raw_dirs = rmdir_match.group(3).strip()
                parts = shlex.split(raw_dirs, posix=False)
                if len(parts) > 1:
                    gate_command = " & ".join(f'{cmd_name} {cmd_flags} "{d}"' for d in parts)

        if autonomy_level != "full_access":
            is_safe, risky_reason = _classify_shell_command(gate_command)
            if not is_safe or autonomy_level == "strict":
                prompt_label = f"shell: {command}"
                if autonomy_level == "strict":
                    prompt_label = f"[STRICT] shell: {command}"
                elif risky_reason:
                    prompt_label = f"[RISKY: {risky_reason}] shell: {command}"

                decision, rejection_reason = _prompt_user_validation(command, prompt_label)
                if decision in ("allow", "always"):
                    if decision == "always":
                        AUTONOMY_LEVEL = "full_access"
                        ASCIIColors.success("[system_shell] 🔓 Shell autonomy upgraded to full_access for this session.")
                else:
                    reason_msg = rejection_reason or f"Restricted shell operation ({risky_reason or 'unwhitelisted command'}) denied by operator."
                    allowed_list = ", ".join(sorted(_get_safe_commands()))
                    hint = ""
                    stripped_l = command.strip().lower()
                    if is_windows:
                        if stripped_l.startswith("rm ") or stripped_l == "rm":
                            hint = "\n\n💡 HINT: You are on Windows (cmd.exe). Use 'del <file>' to delete files or 'rmdir /s /q <dir>' to delete directories. 'rm' does not exist."
                        elif stripped_l.startswith("cat ") or stripped_l == "cat":
                            hint = "\n\n💡 HINT: You are on Windows (cmd.exe). Use 'type <file>' to view files. 'cat' does not exist."
                        elif stripped_l.startswith("ls ") or stripped_l == "ls":
                            hint = "\n\n💡 HINT: You are on Windows (cmd.exe). Use 'dir' or 'dir /b' to list files. 'ls' does not exist."
                        elif stripped_l.startswith("touch "):
                            hint = "\n\n💡 HINT: You are on Windows (cmd.exe). Use 'type nul > <file>' or create it using an <artifact> tag. 'touch' does not exist."

                    return {
                        "success": False,
                        "output": (
                            f"🛑 BLOCKED BY SANDBOX: The command '{command}' was not authorized.\n\n"
                            f"Reason: {reason_msg}\n"
                            f"The system shell is currently in '{autonomy_level}' mode on {platform.system()} ({'cmd.exe' if is_windows else 'sh/bash'}).\n"
                            f"Allowed safe commands include: {allowed_list}.{hint}\n\n"
                            f"⚠️ **ACTION REQUIRED FROM THE OPERATOR**: If this task requires elevated privileges, "
                            f"please enable 'full_access' mode by typing `/shell` or configuring the host application."
                        ),
                        "error": f"Blocked by sandbox ({autonomy_level} mode): {reason_msg}{hint}"
                    }
    except Exception as gate_err:
        return {"success": False, "error": f"Autonomy gate error: {gate_err}"}

    # ── Background branch ────────────────────────────────────────────────────
    if background:
        bg_payload = _start_background_job(command, base_env)
        if pager_note and isinstance(bg_payload, dict):
            bg_payload["output"] = pager_note + str(bg_payload.get("output", ""))
        return bg_payload

    # ── Foreground branch — runs as a job, self-promotes on timeout ───────────
    # Foreground execution uses the SAME supervised-job machinery as background
    # mode. This is what lets a timeout "adopt" the still-running process
    # instead of killing it: a legitimate long task (video render, model
    # warm-up, large install) is never destroyed — the caller simply receives a
    # pollable job_id and keeps its work.
    def _emit_progress(line: str, meta: Dict[str, Any]) -> None:
        clean = line.rstrip("\r\n")
        if clean and tool_ctx and hasattr(tool_ctx, "emit_progress"):
            try:
                tool_ctx.emit_progress(clean, meta)
            except Exception:
                pass

    progress_cb = _emit_progress if tool_ctx is not None else None

    job, launch_err = _launch_job(command, base_env, progress_cb=progress_cb)
    if launch_err is not None:
        return launch_err
    if job is None:
        return {"success": False, "error": "Internal error: job launch returned no job."}

    # ── FOREGROUND WAIT WITH HEARTBEAT ───────────────────────────────────────
    # A bare `_done_event.wait(timeout=fg_timeout)` blocks the calling thread
    # for the WHOLE foreground window. If the command stops printing while the
    # build runs on (expensive compile, silent cargo phase, model download…),
    # the caller's terminal shows nothing from the last progress line until the
    # job finishes or fg_timeout elapses — which the user perceives as "the
    # harness froze". Emit a periodic `… still running (Ns) …` heartbeat through
    # the same progress channel so the CLI keeps proving it is alive.
    _wait_started = time.monotonic()
    _wait_deadline = _wait_started + fg_timeout
    _next_heartbeat = _wait_started + 5.0
    finished = False
    while True:
        _remaining = _wait_deadline - time.monotonic()
        if _remaining <= 0:
            finished = job._done_event.is_set()
            break
        # Wait in short slices so the heartbeat can fire — and so a Ctrl+C
        # reaches us promptly instead of waiting for the full fg_timeout.
        if job._done_event.wait(timeout=min(_remaining, 2.0)):
            finished = True
            break
        _now = time.monotonic()
        if _now >= _next_heartbeat:
            _elapsed = int(_now - _wait_started)
            _emit_progress(
                f"… still running ({_elapsed}s) — waiting for command to finish …",
                {"stream": "status"},
            )
            _next_heartbeat = _now + 5.0

    if not finished:
        # Give the job ONE bounded grace window: a build that finishes just
        # after the timeout still returns its real output inline instead of
        # forcing a poll round (which small models routinely skip, losing the
        # result entirely). The grace wait also heartbeats for the same reason.
        _grace_deadline = time.monotonic() + _PROMOTED_GRACE_WAIT
        while True:
            _remaining = _grace_deadline - time.monotonic()
            if _remaining <= 0:
                finished = job._done_event.is_set()
                break
            if job._done_event.wait(timeout=min(_remaining, 2.0)):
                finished = True
                break
            _now = time.monotonic()
            if _now >= _next_heartbeat:
                _elapsed = int(_now - _wait_started)
                _emit_progress(
                    f"… still running ({_elapsed}s) — giving the command a short "
                    f"grace window before promotion …",
                    {"stream": "status"},
                )
                _next_heartbeat = _now + 5.0

    if not finished:
        # Still running → PROMOTE the process to a background job. Do NOT kill
        # it: the caller polls job_id and recovers the result.
        payload = _job_status_payload(job, include_tail=True)
        payload["success"] = True
        payload["mode"] = "background"
        payload["auto_promoted"] = True
        payload["adopted_from"] = "foreground_timeout"
        payload["timeout_seconds"] = fg_timeout
        payload["waiting_for_result"] = True
        payload["output"] = (
            f"⏳ Foreground wait exceeded {fg_timeout:.0f}s — the command is STILL "
            f"running and has been promoted to background job '{job.job_id}'.\n"
            f"Command: {command}\n\n"
            f"❌ RESULT NOT YET AVAILABLE — you have NOT seen this command's "
            f"output. Do NOT report success/failure for it.\n"
            f"➡️ Your NEXT action MUST be:\n"
            f"    tool_poll_shell_job(job_id=\"{job.job_id}\", wait_seconds=2)\n"
            f"Call it repeatedly until the returned status is 'completed' / "
            f"'failed' / 'killed', then read the output with "
            f"tool_get_shell_job_result(job_id=\"{job.job_id}\")."
        )
        return payload

    # Completed within the foreground window — format the classic result shape.
    payload = _job_status_payload(job, include_tail=True)
    retcode = job.return_code if job.return_code is not None else -1
    out_raw = payload.get("stdout_tail", "") or ""
    err_raw = payload.get("stderr_tail", "") or ""

    error_msg = None
    if retcode != 0:
        if err_raw and err_raw.strip():
            error_msg = err_raw
        elif "2>nul" in command or "2>/dev/null" in command:
            error_msg = (
                f"Command failed with exit code {retcode} (stderr was suppressed "
                f"by 2>nul redirection; target path or file likely does not exist)."
            )
        else:
            error_msg = f"Command failed with exit code {retcode}"

    cmd_banner = f"$ {command}\n"
    raw_stdout = out_raw or (
        "(Command executed successfully with no stdout output)" if retcode == 0 else ""
    )
    return {
        "success": retcode == 0,
        "command": command,
        "output": f"{pager_note}{cmd_banner}{raw_stdout}",
        "stderr": err_raw,
        "error": error_msg,
        "return_code": retcode,
        "mode": "foreground",
        "timeout_seconds": fg_timeout,
    }


# ──────────────────────────────────────────────────────────────────────────────
# Background job control tools
# ──────────────────────────────────────────────────────────────────────────────

def tool_poll_shell_job(job_id: str, wait_seconds: float = 2.0) -> Dict[str, Any]:
    """
    Polls a background shell job. Blocks up to `wait_seconds` (capped at
    `_MAX_POLL_WAIT`) waiting for the job to complete, then returns the current
    status with output tail. Call this repeatedly until the status is
    `completed`, `failed`, or `killed`.

    Args:
        job_id (str): The ID returned by `tool_execute_shell_command(background=true)`.
        wait_seconds (float): Maximum blocking seconds for this poll (default 2,
            capped at 8 — the tool call blocks the agent turn while it waits).
            Use 0 for an instant non-blocking status check.
    """
    try:
        wait_s = float(wait_seconds) if wait_seconds is not None else 2.0
    except (TypeError, ValueError):
        wait_s = 2.0
    if wait_s < 0:
        wait_s = 0.0
    if wait_s > _MAX_POLL_WAIT:
        wait_s = _MAX_POLL_WAIT

    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if job is None:
        return {"success": False, "error": f"Unknown job_id '{job_id}'. Use tool_list_shell_jobs() to see active jobs."}

    if wait_s > 0 and job.status == "running":
        job._done_event.wait(timeout=wait_s)

    payload = _job_status_payload(job, include_tail=True)
    payload["success"] = True
    payload["mode"] = "background"
    return payload


def tool_get_shell_job_result(job_id: str) -> Dict[str, Any]:
    """
    Retrieves the final result of a background shell job (or the current
    snapshot when still running). Equivalent to `tool_poll_shell_job` with
    zero wait; handy for a terminal read once the model has already polled
    until completion.

    Args:
        job_id (str): The job ID.
    """
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if job is None:
        return {"success": False, "error": f"Unknown job_id '{job_id}'."}
    payload = _job_status_payload(job, include_tail=True)
    payload["success"] = True
    payload["mode"] = "background"
    return payload


def tool_list_shell_jobs() -> Dict[str, Any]:
    """
    Lists all tracked background shell jobs (running, completed, failed, killed)
    with their status, elapsed time, and exit code. Use this when you need to
    decide which job to poll or kill.
    """
    with _JOBS_LOCK:
        jobs_snapshot = list(_JOBS.values())

    entries: List[Dict[str, Any]] = []
    for job in jobs_snapshot:
        if job is None:
            continue
        with job._lock:
            entries.append({
                "job_id": job.job_id,
                "command": job.command,
                "status": job.status,
                "return_code": job.return_code,
                "started_at": job.started_at,
                "elapsed_seconds": round(
                    (job.finished_at or time.time()) - job.started_at, 2
                ),
                "stdout_bytes_total": job.stdout_total,
                "stderr_bytes_total": job.stderr_total,
            })
    entries.sort(key=lambda e: e["started_at"])
    return {
        "success": True,
        "count": len(entries),
        "running_count": sum(1 for e in entries if e["status"] == "running"),
        "max_concurrent": _MAX_BACKGROUND_JOBS,
        "jobs": entries,
    }


def tool_kill_shell_job(job_id: str) -> Dict[str, Any]:
    """
    Terminates a background shell job AND its process tree. Safe to call on
    an already-finished job (no-op).

    Args:
        job_id (str): The job ID to terminate.
    """
    with _JOBS_LOCK:
        job = _JOBS.get(job_id)
    if job is None:
        return {"success": False, "error": f"Unknown job_id '{job_id}'."}

    if job.status != "running":
        payload = _job_status_payload(job, include_tail=True)
        payload["success"] = True
        payload["output"] = f"Job '{job_id}' is already {job.status}; nothing to kill."
        return payload

    _kill_process_tree(job.proc)
    _finalize_job(job, None, killed_by="operator requested")

    payload = _job_status_payload(job, include_tail=True)
    payload["success"] = True
    payload["output"] = f"🛑 Job '{job_id}' terminated."
    return payload


def _is_pid_alive(pid: int) -> bool:
    """Cross-platform liveness probe for a PID (never raises)."""
    try:
        if platform.system() == "Windows":
            # os.kill(pid, 0) works on Windows too (raises OSError if gone).
            os.kill(pid, 0)
            return True
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True            # exists, just owned by someone else
    except OSError:
        return False


def _list_os_processes(name_filter: Optional[str] = None) -> List[Dict[str, Any]]:
    """Return running OS processes as dicts (pid, name).

    Uses ``psutil`` when available, else falls back to ``tasklist`` (Windows)
    or ``ps`` (POSIX). Never raises — returns an empty list on failure.
    """
    needle = (name_filter or "").strip().lower()
    out: List[Dict[str, Any]] = []

    try:
        import psutil  # type: ignore

        for proc in psutil.process_iter(["pid", "name", "exe"]):
            try:
                info = proc.info
                pname = str(info.get("name") or "")
                if needle and needle not in pname.lower():
                    continue
                out.append({"pid": info.get("pid"), "name": pname})
            except Exception:
                continue
        out.sort(key=lambda p: (str(p.get("name") or "").lower(), p.get("pid") or 0))
        return out
    except Exception:
        pass

    try:
        if platform.system() == "Windows":
            proc = subprocess.run(
                ["tasklist", "/FO", "CSV", "/NH"],
                capture_output=True, text=True, timeout=10,
            )
            for line in (proc.stdout or "").splitlines():
                parts = [p.strip('"') for p in line.split('","')]
                if len(parts) < 2:
                    continue
                pname = parts[0].strip('"')
                pid_raw = parts[1].strip('"').strip()
                if needle and needle not in pname.lower():
                    continue
                try:
                    out.append({"pid": int(pid_raw), "name": pname})
                except ValueError:
                    continue
        else:
            proc = subprocess.run(
                ["ps", "-eo", "pid,comm"],
                capture_output=True, text=True, timeout=10,
            )
            for line in (proc.stdout or "").splitlines()[1:]:
                parts = line.strip().split(None, 1)
                if len(parts) < 2:
                    continue
                try:
                    pid = int(parts[0])
                except ValueError:
                    continue
                pname = parts[1]
                if needle and needle not in pname.lower():
                    continue
                out.append({"pid": pid, "name": pname})
    except Exception:
        return []

    return out


def tool_list_processes(name_filter: str = "", limit: int = 80) -> Dict[str, Any]:
    """
    Lists running OS processes (optionally filtered by a substring of the
    process name), plus the background shell jobs tracked by this toolset.

    Use it to check what is still running — e.g. a compiler, a dev server, a
    test runner — after launching something in the background.

    Args:
        name_filter (str): Optional case-insensitive substring of the process name (e.g. "cargo").
        limit (int): Maximum number of process entries to return (default 80).
    """
    try:
        lim = max(1, int(limit))
    except (TypeError, ValueError):
        lim = 80
    procs = _list_os_processes(name_filter or None)

    with _JOBS_LOCK:
        job_snapshot = list(_JOBS.values())
    jobs = []
    for job in job_snapshot:
        if job is None:
            continue
        with job._lock:
            jobs.append({
                "job_id": job.job_id,
                "command": job.command,
                "status": job.status,
                "return_code": job.return_code,
                "elapsed_seconds": round((job.finished_at or time.time()) - job.started_at, 2),
            })

    return {
        "success": True,
        "process_count": len(procs),
        "processes": procs[:lim],
        "truncated": len(procs) > lim,
        "background_jobs": jobs,
        "output": (
            f"{len(procs)} process(es) matching {name_filter!r}."
            if name_filter else f"{len(procs)} process(es) running."
        ),
    }


def tool_check_process(pid: int = 0, job_id: str = "") -> Dict[str, Any]:
    """
    Reports whether a process is alive — by `pid` or by a background `job_id`.

    Args:
        pid (int): OS process ID to probe (optional if `job_id` is given).
        job_id (str): Background shell job ID to inspect (optional if `pid` is given).
    """
    if job_id:
        with _JOBS_LOCK:
            job = _JOBS.get(job_id)
        if job is None:
            return {"success": False, "error": f"Unknown job_id '{job_id}'."}
        payload = _job_status_payload(job, include_tail=True)
        payload["success"] = True
        return payload

    try:
        pid_int = int(pid)
    except (TypeError, ValueError):
        return {"success": False, "error": "Give a numeric `pid` or a `job_id`."}
    if pid_int <= 0:
        return {"success": False, "error": f"Invalid pid: {pid}"}

    alive = _is_pid_alive(pid_int)
    name = ""
    if alive:
        for proc in _list_os_processes():
            if proc.get("pid") == pid_int:
                name = str(proc.get("name") or "")
                break
    return {
        "success": True,
        "pid": pid_int,
        "alive": alive,
        "name": name,
        "output": f"PID {pid_int} is {'alive' if alive else 'not running'}"
                  + (f" ({name})." if name else "."),
    }


def tool_wait_for_process(
    pid: int = 0,
    job_id: str = "",
    wait_seconds: float = 2.0,
    poll_interval: float = 0.5,
) -> Dict[str, Any]:
    """
    Waits until a process exits (or a background job finishes), or until the
    timeout elapses. Returns whether it finished, its elapsed time, and — for
    a job — the tail of its output.

    Args:
        pid (int): OS process ID to wait for (optional if `job_id` is given).
        job_id (str): Background shell job ID to wait for (optional if `pid` is given).
        wait_seconds (float): Maximum seconds to wait (default 2 — this call
            blocks the agent turn, so keep it short and poll again if needed).
        poll_interval (float): Polling interval in seconds (default 0.5).
    """
    try:
        limit = max(0.0, float(wait_seconds))
    except (TypeError, ValueError):
        limit = 2.0
    try:
        interval = max(0.05, float(poll_interval))
    except (TypeError, ValueError):
        interval = 0.5

    started = time.time()

    if job_id:
        with _JOBS_LOCK:
            job = _JOBS.get(job_id)
        if job is None:
            return {"success": False, "error": f"Unknown job_id '{job_id}'."}
        deadline = started + limit
        while job.status == "running" and time.time() < deadline:
            time.sleep(interval)
        payload = _job_status_payload(job, include_tail=True)
        payload["success"] = True
        payload["waited_seconds"] = round(time.time() - started, 2)
        payload["finished"] = job.status != "running"
        return payload

    try:
        pid_int = int(pid)
    except (TypeError, ValueError):
        return {"success": False, "error": "Give a numeric `pid` or a `job_id`."}
    if pid_int <= 0:
        return {"success": False, "error": f"Invalid pid: {pid}"}

    deadline = started + limit
    while time.time() < deadline:
        if not _is_pid_alive(pid_int):
            return {
                "success": True,
                "pid": pid_int,
                "finished": True,
                "alive": False,
                "waited_seconds": round(time.time() - started, 2),
                "output": f"PID {pid_int} exited after {round(time.time() - started, 2)}s.",
            }
        time.sleep(interval)

    return {
        "success": True,
        "pid": pid_int,
        "finished": False,
        "alive": _is_pid_alive(pid_int),
        "waited_seconds": round(time.time() - started, 2),
        "output": f"PID {pid_int} is still running after {round(time.time() - started, 2)}s.",
    }


def tool_cleanup_shell_jobs(keep_last: int = 8) -> Dict[str, Any]:
    """
    Removes FINISHED background jobs from memory (running jobs are never
    touched). Keeps the most recent `keep_last` finished jobs when they exceed
    the retention cap.

    Args:
        keep_last (int): Number of most recent finished jobs to retain (>=0).
    """
    try:
        keep_last_int = int(keep_last) if keep_last is not None else 8
    except (TypeError, ValueError):
        keep_last_int = 8
    if keep_last_int < 0:
        keep_last_int = 0

    with _JOBS_LOCK:
        finished = [
            (jid, job) for jid, job in _JOBS.items()
            if job is not None and job.status in ("completed", "failed", "killed")
        ]
        finished.sort(key=lambda kv: kv[1].finished_at or kv[1].started_at)
        remove_count = max(0, len(finished) - keep_last_int)
        removed_ids = [jid for jid, _ in finished[:remove_count]]
        for jid in removed_ids:
            _JOBS.pop(jid, None)

    return {
        "success": True,
        "removed_count": len(removed_ids),
        "removed_job_ids": removed_ids,
        "remaining_jobs": len(_JOBS),
    }