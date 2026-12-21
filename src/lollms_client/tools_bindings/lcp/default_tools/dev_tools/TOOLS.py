
"""
dev_tools — LCP toolset for coding/debugging with the user.

Purpose
-------
Give the assistant the *developer-loop* senses it is missing during a coding
session: watch the application console, inspect visual output (screenshots)
and run tests / linters across common languages.

Tools
-----
Console (live process output)
  • tool_dev_console_start   — launch a command and capture stdout+stderr to a log
  • tool_dev_console_read    — read new output since the last read (tail / grep)
  • tool_dev_console_write   — send stdin to the running process
  • tool_dev_console_search  — regex/substring search in the session output
  • tool_dev_console_stop    — terminate the session
  • tool_dev_console_list    — list active/recent sessions

Log files (already-running apps)
  • tool_dev_tail_log        — tail (optionally grep) an existing log file
  • tool_dev_search_log      — search an existing log file

Visual output
  • tool_dev_screenshot      — capture the screen / a window / a region as PNG
                               (attached to the model's visual context)

Testing / linting (multi-language)
  • tool_dev_run_tests       — auto-detect the project and run its test suite
  • tool_dev_lint            — auto-detect and run the linter / type checker

Every tool returns ``{"success": bool, "output": str, "error": str|None, ...}``.
Optional richer keys (``returncode``, ``passed``, ``failed``, ``image_b64``,
``log_file``, ``session_id``) are provided when relevant.

Safety: no network calls, sandboxed to the current workspace when ``env`` is
supplied. Commands are launched with ``shell=True`` exactly like system_shell —
the host approval layer stays in charge of authorisation.
"""

from __future__ import annotations

import base64
import io
import os
import re
import shutil
import subprocess
import threading
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

from ascii_colors import ASCIIColors

TOOL_LIBRARY_NAME = "Dev Tools (coding & debugging)"
TOOL_LIBRARY_DESC = (
    "Developer-loop tools: watch an application console (live process output and "
    "log files), take screenshots to inspect visual output, and run tests / linters "
    "across Python, Node, Go, Rust, .NET, PHP, Ruby, Java and C++ projects."
)
TOOL_LIBRARY_ICON = "🛠️"

# ────────────────────────────────────────────── console sessions
_SESSIONS: Dict[str, Dict[str, Any]] = {}
_SESSIONS_LOCK = threading.Lock()
_LOG_DIR_NAME = ".lollms_dev_logs"
_SHOT_DIR_NAME = ".lollms_code/screenshots"
_DEFAULT_READ_CHARS = 6000
_MAX_SEARCH_HITS = 50

_WIN = os.name == "nt"


def init_tools_library(config: Optional[dict] = None) -> None:
    """No heavy dependencies at import: Pillow/pyautogui are loaded lazily."""
    return None


def _resolve_working_dir(env: Optional[Any]) -> Path:
    """Return the active workspace directory (tool_context.working_dir -> cwd)."""
    try:
        tool_ctx = getattr(env, "tool_context", None) if env is not None else None
        if isinstance(tool_ctx, dict):
            wd = tool_ctx.get("working_dir")
            if wd:
                cand = Path(wd)
                if cand.is_dir():
                    return cand.resolve()
    except Exception:
        pass
    return Path.cwd().resolve()


def _logs_dir(working_dir: Path) -> Path:
    d = working_dir / _LOG_DIR_NAME
    try:
        d.mkdir(parents=True, exist_ok=True)
    except Exception:
        pass
    return d


def _sanitize_session_id(raw: str) -> str:
    s = re.sub(r"[^A-Za-z0-9_.-]+", "_", str(raw or "").strip())
    return s[:64] or f"console_{int(time.time())}"


def _proc_running(proc: Optional[subprocess.Popen]) -> bool:
    return proc is not None and proc.poll() is None


# ────────────────────────────────────────────── console tools
def tool_dev_console_start(
    command: str,
    cwd: str = "",
    session_id: str = "",
    env_vars: str = "",
    env: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Launches a command and captures its console output (stdout + stderr) into a log.

    The process keeps running in the background so you can watch its console over
    time with ``tool_dev_console_read`` (new output only), send input with
    ``tool_dev_console_write`` and stop it with ``tool_dev_console_stop``.

    Args:
        command (str): The command to run (shell syntax allowed).
        cwd (str, optional): Working directory (defaults to the workspace root).
        session_id (str, optional): Custom session id. Auto-generated when empty.
        env_vars (str, optional): Extra environment as 'KEY=VALUE; KEY2=VALUE2'.
    """
    if not command or not str(command).strip():
        return {"success": False, "error": "command is empty."}
    working_dir = _resolve_working_dir(env)
    run_dir = Path(cwd).resolve() if cwd else working_dir
    if not run_dir.is_dir():
        return {"success": False, "error": f"cwd does not exist: {run_dir}"}

    sid = _sanitize_session_id(session_id)
    with _SESSIONS_LOCK:
        if sid in _SESSIONS and _proc_running(_SESSIONS[sid].get("proc")):
            return {"success": False, "error": f"Session '{sid}' is still running. Stop it or pick another id."}

    log_dir = _logs_dir(working_dir)
    log_path = log_dir / f"{sid}.log"
    env_full = os.environ.copy()
    for pair in str(env_vars or "").split(";"):
        if "=" in pair:
            k, v = pair.split("=", 1)
            if k.strip():
                env_full[k.strip()] = v.strip()

    try:
        log_file = open(log_path, "w", encoding="utf-8", errors="replace")
        proc = subprocess.Popen(
            str(command),
            shell=True,
            cwd=str(run_dir),
            stdout=log_file,
            stderr=subprocess.STDOUT,
            stdin=subprocess.PIPE,
            env=env_full,
        )
    except Exception as exc:
        return {"success": False, "error": f"Failed to launch command: {exc}"}

    with _SESSIONS_LOCK:
        _SESSIONS[sid] = {
            "proc": proc,
            "log_file": log_file,
            "log_path": str(log_path),
            "offset": 0,
            "cmd": str(command),
            "cwd": str(run_dir),
            "started": time.time(),
        }
    ASCIIColors.info(f"[dev_tools] Console session '{sid}' started (pid={proc.pid}): {command}")
    return {
        "success": True,
        "session_id": sid,
        "pid": proc.pid,
        "log_file": str(log_path),
        "output": (
            f"Started console session '{sid}' (pid={proc.pid}).\n"
            f"Command: {command}\n"
            f"Log: {log_path}\n"
            f"Use tool_dev_console_read('{sid}') to watch the output."
        ),
    }


def _read_log_from(log_path: Path, offset: int, max_chars: int) -> Tuple[str, int]:
    """Read new text from *log_path* starting at *offset*; returns (text, new_offset)."""
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as fh:
            fh.seek(offset)
            data = fh.read()
    except Exception:
        return "", offset
    new_offset = offset + len(data.encode("utf-8", "replace")) if not _WIN else offset + len(data)
    # python text-mode seek uses character offsets on Windows too when using tell()
    try:
        with open(log_path, "r", encoding="utf-8", errors="replace") as fh:
            fh.seek(offset)
            fh.read(len(data))
            new_offset = fh.tell()
    except Exception:
        pass
    if len(data) > max_chars:
        data = data[-max_chars:]
    return data, new_offset


def tool_dev_console_read(
    session_id: str,
    tail_lines: int = 80,
    grep: str = "",
    max_chars: int = _DEFAULT_READ_CHARS,
    since_start: bool = False,
    env: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Reads NEW console output from a running (or finished) session.

    By default only the output produced since the last read is returned (so you
    can poll while watching). Set ``since_start=True`` to read from the start of
    the log. Apply ``grep`` (substring, case-insensitive) to filter lines.

    Args:
        session_id (str): Session id returned by tool_dev_console_start.
        tail_lines (int, optional): Keep at most this many last lines (default 80).
        grep (str, optional): Only return lines containing this substring.
        max_chars (int, optional): Character budget for the returned text (default 6000).
        since_start (bool, optional): Read the whole log instead of only new output.
    """
    with _SESSIONS_LOCK:
        sess = _SESSIONS.get(session_id)
    if not sess:
        return {"success": False, "error": f"Unknown session '{session_id}'. Use tool_dev_console_list."}
    log_path = Path(sess["log_path"])
    offset = 0 if since_start else int(sess.get("offset", 0))
    data, new_offset = _read_log_from(log_path, offset, max_chars)
    sess["offset"] = new_offset
    running = _proc_running(sess.get("proc"))
    rc = sess["proc"].poll() if sess.get("proc") is not None else None

    lines = data.splitlines()
    if grep:
        needle = grep.lower()
        lines = [ln for ln in lines if needle in ln.lower()]
    if tail_lines and len(lines) > tail_lines:
        lines = lines[-tail_lines:]
    text = "\n".join(lines)
    if len(text) > max_chars:
        text = text[-max_chars:]

    status = "running" if running else f"exited (rc={rc})"
    if not text:
        text = "(no new output)"
    return {
        "success": True,
        "session_id": session_id,
        "running": running,
        "returncode": rc,
        "output": f"[{session_id} — {status}]\n{text}",
    }


def tool_dev_console_write(
    session_id: str,
    text: str,
    newline: bool = True,
    env: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Sends input text to the stdin of a running console session.

    Args:
        session_id (str): Session id.
        text (str): Text to send.
        newline (bool, optional): Append a newline (default True).
    """
    with _SESSIONS_LOCK:
        sess = _SESSIONS.get(session_id)
    if not sess or not _proc_running(sess.get("proc")):
        return {"success": False, "error": f"Session '{session_id}' is not running."}
    try:
        payload = text + ("\n" if newline else "")
        sess["proc"].stdin.write(payload.encode("utf-8"))
        sess["proc"].stdin.flush()
        return {"success": True, "output": f"Sent {len(payload)} byte(s) to '{session_id}'."}
    except Exception as exc:
        return {"success": False, "error": f"stdin write failed: {exc}"}


def tool_dev_console_search(
    session_id: str,
    pattern: str,
    max_hits: int = _MAX_SEARCH_HITS,
    env: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Searches the full log of a console session for a regex or substring.

    Args:
        session_id (str): Session id.
        pattern (str): Substring or regular expression.
        max_hits (int, optional): Max matching lines returned (default 50).
    """
    with _SESSIONS_LOCK:
        sess = _SESSIONS.get(session_id)
    if not sess:
        return {"success": False, "error": f"Unknown session '{session_id}'."}
    try:
        text = Path(sess["log_path"]).read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        return {"success": False, "error": f"Could not read log: {exc}"}
    try:
        rx = re.compile(pattern)
    except Exception:
        rx = re.compile(re.escape(pattern))
    hits = [ln for ln in text.splitlines() if rx.search(ln)]
    hits = hits[:max(max_hits, 1)]
    return {
        "success": True,
        "hits": len(hits),
        "output": "\n".join(hits) if hits else f"(no lines matched '{pattern}')",
    }


def tool_dev_console_stop(session_id: str, force: bool = False, env: Optional[Any] = None) -> Dict[str, Any]:
    """
    Stops a running console session.

    Args:
        session_id (str): Session id.
        force (bool, optional): Kill immediately (default: terminate, then kill).
    """
    with _SESSIONS_LOCK:
        sess = _SESSIONS.get(session_id)
    if not sess:
        return {"success": False, "error": f"Unknown session '{session_id}'."}
    proc: Optional[subprocess.Popen] = sess.get("proc")
    if proc is not None and proc.poll() is None:
        try:
            if force:
                proc.kill()
            else:
                proc.terminate()
                try:
                    proc.wait(timeout=5)
                except Exception:
                    proc.kill()
        except Exception as exc:
            return {"success": False, "error": f"Failed to stop process: {exc}"}
    try:
        if sess.get("log_file"):
            sess["log_file"].close()
    except Exception:
        pass
    rc = proc.poll() if proc is not None else None
    return {"success": True, "session_id": session_id, "returncode": rc, "output": f"Stopped session '{session_id}' (rc={rc})."}


def tool_dev_console_list(env: Optional[Any] = None) -> Dict[str, Any]:
    """Lists console sessions (id, state, return code, command, log file)."""
    with _SESSIONS_LOCK:
        items = list(_SESSIONS.items())
    if not items:
        return {"success": True, "sessions": [], "output": "(no console sessions)"}
    lines = []
    sessions = []
    for sid, s in items:
        running = _proc_running(s.get("proc"))
        rc = s["proc"].poll() if s.get("proc") is not None else None
        sessions.append({"session_id": sid, "running": running, "returncode": rc,
                         "command": s.get("cmd"), "cwd": s.get("cwd"), "log_file": s.get("log_path")})
        lines.append(f"• {sid} — {'running' if running else f'exited rc={rc}'} — {s.get('cmd')}  [{s.get('log_path')}]")
    return {"success": True, "sessions": sessions, "output": "\n".join(lines)}


# ────────────────────────────────────────────── log file tools
def _tail_lines(path: Path, lines: int, max_chars: int = _DEFAULT_READ_CHARS) -> str:
    try:
        with open(path, "r", encoding="utf-8", errors="replace") as fh:
            data = fh.readlines()
    except Exception as exc:
        return f"__ERR__:{exc}"
    tail = data[-max(lines, 1):]
    text = "".join(tail)
    return text[-max_chars:]


def tool_dev_tail_log(
    path: str,
    lines: int = 100,
    grep: str = "",
    max_chars: int = _DEFAULT_READ_CHARS,
    env: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Shows the last N lines of an existing log file (optionally filtered).

    Use this to watch the console/log of an application you did not start with
    tool_dev_console_start (e.g. a dev server started by the user).

    Args:
        path (str): Path of the log file (workspace-relative or absolute).
        lines (int, optional): Number of trailing lines (default 100).
        grep (str, optional): Only return lines containing this substring.
        max_chars (int, optional): Character budget (default 6000).
    """
    working_dir = _resolve_working_dir(env)
    p = Path(path)
    if not p.is_absolute():
        p = working_dir / p
    if not p.is_file():
        return {"success": False, "error": f"Log file not found: {p}"}
    try:
        with open(p, "r", encoding="utf-8", errors="replace") as fh:
            all_lines = fh.read().splitlines()
    except Exception as exc:
        return {"success": False, "error": f"Could not read log: {exc}"}
    if grep:
        needle = grep.lower()
        all_lines = [ln for ln in all_lines if needle in ln.lower()]
    tail = all_lines[-max(lines, 1):]
    text = "\n".join(tail)
    if len(text) > max_chars:
        text = text[-max_chars:]
    return {"success": True, "path": str(p), "lines": len(tail), "output": text or "(empty)"}


def tool_dev_search_log(
    path: str,
    pattern: str,
    max_hits: int = _MAX_SEARCH_HITS,
    env: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Searches an existing log file for a substring or regular expression.

    Args:
        path (str): Path of the log file.
        pattern (str): Substring or regex.
        max_hits (int, optional): Max matching lines (default 50).
    """
    working_dir = _resolve_working_dir(env)
    p = Path(path)
    if not p.is_absolute():
        p = working_dir / p
    if not p.is_file():
        return {"success": False, "error": f"Log file not found: {p}"}
    try:
        text = p.read_text(encoding="utf-8", errors="replace")
    except Exception as exc:
        return {"success": False, "error": str(exc)}
    try:
        rx = re.compile(pattern)
    except Exception:
        rx = re.compile(re.escape(pattern))
    hits = [ln for ln in text.splitlines() if rx.search(ln)][:max(max_hits, 1)]
    return {"success": True, "hits": len(hits), "output": "\n".join(hits) if hits else f"(no lines matched '{pattern}')"}


# ────────────────────────────────────────────── screenshot tool
def _capture_screen_png(region: Optional[Tuple[int, int, int, int]] = None) -> Tuple[bytes, int, int]:
    """Capture the screen (or a region) as PNG bytes. Raises RuntimeError on failure."""
    errors: List[str] = []
    # 1) PIL.ImageGrab (works on Windows/macOS, X11)
    try:
        from PIL import ImageGrab  # type: ignore
        img = ImageGrab.grab(bbox=region) if region else ImageGrab.grab()
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue(), img.size[0], img.size[1]
    except Exception as exc:  # noqa: BLE001
        errors.append(f"ImageGrab: {exc}")
    # 2) pyautogui
    try:
        import pyautogui  # type: ignore
        shot = pyautogui.screenshot(region=region) if region else pyautogui.screenshot()
        buf = io.BytesIO()
        shot.save(buf, format="PNG")
        return buf.getvalue(), shot.size[0], shot.size[1]
    except Exception as exc:  # noqa: BLE001
        errors.append(f"pyautogui: {exc}")
    raise RuntimeError("No screenshot backend available (" + "; ".join(errors) + ").")


def _find_window_rect(title_substring: str) -> Optional[Tuple[int, int, int, int]]:
    """Find a window by title substring and return its (x, y, w, h) or None."""
    sub = str(title_substring or "").strip().lower()
    if not sub:
        return None
    try:
        import pygetwindow as gw  # type: ignore
        for w in gw.getAllWindows():
            if sub in (w.title or "").lower() and w.width > 0 and w.height > 0:
                return int(w.left), int(w.top), int(w.width), int(w.height)
    except Exception:
        pass
    if _WIN:
        try:
            import ctypes
            from ctypes import wintypes

            user32 = ctypes.windll.user32
            res: List[Tuple[int, int, int, int]] = []

            def _enum(hwnd, _):
                if user32.IsWindowVisible(hwnd):
                    n = user32.GetWindowTextLengthW(hwnd)
                    if n:
                        buf = ctypes.create_unicode_buffer(n + 1)
                        user32.GetWindowTextW(hwnd, buf, n + 1)
                        if sub in buf.value.lower():
                            rect = wintypes.RECT()
                            user32.GetWindowRect(hwnd, ctypes.byref(rect))
                            w, h = rect.right - rect.left, rect.bottom - rect.top
                            if w > 0 and h > 0:
                                res.append((rect.left, rect.top, w, h))
                return True

            user32.EnumWindows(ctypes.WINFUNCTYPE(ctypes.c_bool, wintypes.HWND, wintypes.LPARAM)(_enum), 0)
            if res:
                return res[0]
        except Exception:
            pass
    return None


def tool_dev_screenshot(
    output_path: str = "",
    region: str = "",
    window_title: str = "",
    delay: float = 0.0,
    attach: bool = True,
    env: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Captures the screen (or a window / region) as a PNG to inspect visual output.

    The image is saved into the workspace and attached to your visual context so
    you can *see* the rendered UI / web page / terminal output and debug it.

    Args:
        output_path (str, optional): PNG path (workspace-relative or absolute). Auto-named when empty.
        region (str, optional): Capture only a region: 'x,y,width,height'.
        window_title (str, optional): Capture a window whose title contains this text.
        delay (float, optional): Seconds to wait before capturing (default 0).
        attach (bool, optional): Attach the image to the visual context (default True).
    """
    if delay and delay > 0:
        time.sleep(min(float(delay), 10.0))
    rect: Optional[Tuple[int, int, int, int]] = None
    if region:
        try:
            parts = [int(float(x)) for x in str(region).split(",")]
            if len(parts) == 4:
                rect = (parts[0], parts[1], parts[2], parts[3])
        except Exception:
            return {"success": False, "error": "region must be 'x,y,width,height'."}
    elif window_title:
        rect = _find_window_rect(window_title)
        if rect is None:
            return {"success": False, "error": f"No visible window matching '{window_title}'."}

    try:
        png_bytes, width, height = _capture_screen_png(rect)
    except Exception as exc:
        return {"success": False, "error": str(exc)}

    working_dir = _resolve_working_dir(env)
    if output_path:
        target = Path(output_path)
        if not target.is_absolute():
            target = working_dir / target
    else:
        shots = working_dir / _SHOT_DIR_NAME
        shots.mkdir(parents=True, exist_ok=True)
        target = shots / f"screenshot_{int(time.time() * 1000)}.png"
    try:
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(png_bytes)
    except Exception as exc:
        ASCIIColors.warning(f"[dev_tools] Could not save screenshot: {exc}")

    b64 = base64.b64encode(png_bytes).decode("ascii")
    result: Dict[str, Any] = {
        "success": True,
        "output": (
            f"Screenshot captured ({width}x{height}) and saved to '{target}'."
            + (" The image is attached to your visual context." if attach else "")
        ),
        "width": width,
        "height": height,
        "image_filename": str(target),
        "screenshot_file": str(target),
        "context_files": [str(target)],
    }
    if attach:
        result["image_b64"] = b64
        result["screenshot_b64"] = b64
        result["prompt_injection"] = (
            f"\n\n📷 **Screenshot attached** ({target.name}, {width}x{height}). "
            "Inspect the visual output and debug accordingly."
        )
    return result


# ────────────────────────────────────────────── test runner / linter
_TEST_SUMMARY_PATTERNS = [
    re.compile(r"(\d+)\s+passed", re.IGNORECASE),
    re.compile(r"(\d+)\s+failed", re.IGNORECASE),
    re.compile(r"(\d+)\s+errors?", re.IGNORECASE),
    re.compile(r"(\d+)\s+skipped", re.IGNORECASE),
]


def _detect_test_command(project_dir: Path, language: str) -> Tuple[str, str]:
    """Return (resolved_language, command) for the project directory."""
    lang = (language or "auto").strip().lower()
    files = {p.name.lower() for p in project_dir.iterdir()} if project_dir.is_dir() else set()

    def has(name: str) -> bool:
        return name.lower() in files

    if lang in ("auto", "python", "py"):
        if has("pytest.ini") or has("pyproject.toml") or has("setup.cfg") or has("conftest.py") or any(project_dir.glob("test_*.py")) or (project_dir / "tests").is_dir():
            py = shutil.which("python") or shutil.which("python3") or "python"
            return "python", f"{py} -m pytest -q"
        py = shutil.which("python") or shutil.which("python3") or "python"
        return "python", f"{py} -m unittest discover -q"

    if lang in ("node", "nodejs", "javascript", "typescript", "ts", "js"):
        if has("package.json"):
            import json
            try:
                pkg = json.loads((project_dir / "package.json").read_text(encoding="utf-8"))
                scripts = pkg.get("scripts") or {}
                if "test" in scripts:
                    return "node", "npm test --silent"
            except Exception:
                pass
            if has("vitest.config.ts") or has("vitest.config.js"):
                return "node", "npx vitest run"
            if has("jest.config.js") or has("jest.config.ts") or has("jest.config.cjs"):
                return "node", "npx jest"
        return "node", "npx jest"

    if lang in ("go", "golang"):
        return "go", "go test ./..."

    if lang in ("rust", "rs", "cargo"):
        return "rust", "cargo test"

    if lang in ("dotnet", "csharp", "c#", "fsharp"):
        return "dotnet", "dotnet test"

    if lang in ("php",):
        return "php", "vendor/bin/phpunit" if (project_dir / "vendor" / "bin" / "phpunit").exists() else "phpunit"

    if lang in ("ruby", "rb"):
        return "ruby", "bundle exec rspec" if has("gemfile") else "rspec"

    if lang in ("java", "maven", "gradle"):
        if has("pom.xml"):
            return "java", "mvn -q test"
        if has("build.gradle") or has("build.gradle.kts"):
            gradle = "gradlew.bat" if _WIN and has("gradlew.bat") else ("./gradlew" if has("gradlew") else "gradle")
            return "java", f"{gradle} test"

    if lang in ("cpp", "c++", "c", "cmake"):
        return "cpp", "ctest --output-on-failure"

    # auto-detect by files when language was explicit but unknown
    if has("pom.xml"):
        return "java", "mvn -q test"
    if has("cargo.toml"):
        return "rust", "cargo test"
    if has("go.mod"):
        return "go", "go test ./..."
    if has("package.json"):
        return "node", "npm test --silent"
    if has("pytest.ini") or has("pyproject.toml"):
        return "python", f"{shutil.which('python') or 'python'} -m pytest -q"
    raise ValueError(
        f"Could not auto-detect a test framework in {project_dir}. "
        "Pass language=... or command=... explicitly."
    )


def _summarize_test_output(text: str) -> Dict[str, Any]:
    summary: Dict[str, Any] = {}
    for rx in _TEST_SUMMARY_PATTERNS:
        for m in rx.finditer(text):
            key = rx.pattern.split(")")[1].strip("\\s+").lower()
            summary[key] = summary.get(key, 0) + int(m.group(1))
    return summary


def tool_dev_run_tests(
    path: str = ".",
    language: str = "auto",
    command: str = "",
    args: str = "",
    timeout: int = 180,
    filter_expr: str = "",
    env: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Runs the project's test suite across languages (auto-detected or explicit).

    Supported auto-detection: Python (pytest / unittest), Node (npm test / jest /
    vitest), Go, Rust (cargo), .NET, PHP (phpunit), Ruby (rspec), Java (maven /
    gradle) and C++ (ctest). Pass ``command`` to override entirely.

    Args:
        path (str, optional): Project directory (default: workspace root).
        language (str, optional): 'auto' (default), python, node, go, rust, dotnet, php, ruby, java, cpp.
        command (str, optional): Explicit test command to run instead of detection.
        args (str, optional): Extra arguments appended to the detected command.
        timeout (int, optional): Timeout in seconds (default 180).
        filter_expr (str, optional): Only run tests matching this expression (-k / -run / --testNamePattern).
    """
    working_dir = _resolve_working_dir(env)
    project_dir = Path(path)
    if not project_dir.is_absolute():
        project_dir = working_dir / project_dir
    if not project_dir.is_dir():
        return {"success": False, "error": f"Project directory not found: {project_dir}"}

    try:
        if command and str(command).strip():
            resolved_lang = language if language and language != "auto" else "custom"
            cmd = str(command).strip()
        else:
            resolved_lang, cmd = _detect_test_command(project_dir, language)
    except ValueError as exc:
        return {"success": False, "error": str(exc)}
    except Exception as exc:
        return {"success": False, "error": f"Command detection failed: {exc}"}

    if args and str(args).strip():
        cmd = f"{cmd} {args.strip()}"
    if filter_expr and str(filter_expr).strip():
        fe = str(filter_expr).strip()
        if resolved_lang == "python":
            cmd = f"{cmd} -k \"{fe}\""
        elif resolved_lang == "go":
            cmd = f"{cmd} -run \"{fe}\""
        elif resolved_lang == "node":
            cmd = f"{cmd} --testNamePattern \"{fe}\""
        else:
            cmd = f"{cmd} {fe}"

    start = time.time()
    try:
        proc = subprocess.run(
            cmd, shell=True, cwd=str(project_dir), capture_output=True, text=True,
            timeout=max(int(timeout), 5),
        )
        out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        rc = proc.returncode
        timed_out = False
    except subprocess.TimeoutExpired as exc:
        out = ((exc.stdout or "") if isinstance(exc.stdout, str) else "") + \
              ((exc.stderr or "") if isinstance(exc.stderr, str) else "")
        rc = -1
        timed_out = True
    except Exception as exc:
        return {"success": False, "error": f"Could not run tests: {exc}"}

    elapsed = round(time.time() - start, 2)
    summary = _summarize_test_output(out)
    tail = out[-_DEFAULT_READ_CHARS:]
    passed_flag = (rc == 0 and not timed_out)
    header = (
        f"Tests {'TIMED OUT' if timed_out else ('PASSED' if passed_flag else 'FAILED')} "
        f"in {elapsed}s (rc={rc}). Language: {resolved_lang}. Command: {cmd}"
    )
    if summary:
        header += "\nSummary: " + ", ".join(f"{k}={v}" for k, v in summary.items())
    return {
        "success": passed_flag,
        "returncode": rc,
        "timed_out": timed_out,
        "language": resolved_lang,
        "command": cmd,
        "elapsed_s": elapsed,
        "summary": summary,
        "output": header + "\n\n" + tail,
    }


def tool_dev_lint(
    path: str = ".",
    language: str = "auto",
    fix: bool = False,
    timeout: int = 120,
    env: Optional[Any] = None,
) -> Dict[str, Any]:
    """
    Runs the linter / type checker for the project (auto-detected).

    Python → ruff; Node/TS → eslint / tsc; Go → go vet; Rust → cargo clippy.
    Other languages return a helpful hint about the supported linters.

    Args:
        path (str, optional): Project directory (default: workspace root).
        language (str, optional): 'auto' (default), python, node, typescript, go, rust.
        fix (bool, optional): Apply auto-fixes where supported (ruff --fix / eslint --fix).
        timeout (int, optional): Timeout in seconds (default 120).
    """
    working_dir = _resolve_working_dir(env)
    project_dir = Path(path)
    if not project_dir.is_absolute():
        project_dir = working_dir / project_dir
    if not project_dir.is_dir():
        return {"success": False, "error": f"Directory not found: {project_dir}"}
    files = {p.name.lower() for p in project_dir.iterdir()}
    lang = (language or "auto").strip().lower()
    if lang == "auto":
        if "package.json" in files:
            lang = "typescript" if ("tsconfig.json" in files or any(project_dir.glob("*.ts"))) else "node"
        elif "go.mod" in files:
            lang = "go"
        elif "cargo.toml" in files:
            lang = "rust"
        else:
            lang = "python"

    if lang == "python":
        ruff = shutil.which("ruff")
        if not ruff:
            return {"success": False, "error": "ruff is not installed. Install it with: pip install ruff"}
        cmd = f"\"{ruff}\" check ." + (" --fix" if fix else "")
    elif lang in ("node", "javascript", "js", "typescript", "ts"):
        cmds = []
        if shutil.which("npx"):
            if lang in ("typescript", "ts") and "tsconfig.json" in files:
                cmds.append("npx tsc --noEmit")
            cmds.append("npx eslint . --fix" if fix else "npx eslint .")
        if not cmds:
            return {"success": False, "error": "npx/eslint not found. Install Node.js and eslint."}
        cmd = " && ".join(cmds)
    elif lang == "go":
        cmd = "go vet ./..."
    elif lang == "rust":
        cmd = "cargo clippy --all-targets " + ("--fix " if fix else "") + "-- -D warnings"
    else:
        return {"success": False, "error": f"No built-in linter for language '{lang}'. Supported: python, node, typescript, go, rust."}

    try:
        proc = subprocess.run(cmd, shell=True, cwd=str(project_dir), capture_output=True, text=True, timeout=max(int(timeout), 5))
        out = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
        rc = proc.returncode
    except subprocess.TimeoutExpired:
        return {"success": False, "error": f"Linter timed out after {timeout}s.", "command": cmd}
    except Exception as exc:
        return {"success": False, "error": f"Linter failed to run: {exc}"}

    return {
        "success": rc == 0,
        "returncode": rc,
        "language": lang,
        "command": cmd,
        "output": (f"Lint {'clean' if rc == 0 else 'issues found'} (rc={rc}). Command: {cmd}\n\n" + out[-_DEFAULT_READ_CHARS:]),
    }
