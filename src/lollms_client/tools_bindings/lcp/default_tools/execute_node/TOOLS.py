
"""Execute Node.js toolset (LCP).

Runs JavaScript via the Node.js runtime if it is installed. When `node` is not
available the tools fail gracefully with a clear message rather than raising.

Autonomy is configured by the host via ``host_tool_configs["execute_node"]
["autonomy_level"]`` (strict / safe / full_access). This toolset applies a
lightweight heuristic: "strict" refuses anything touching child-process /
network / filesystem mutation; "full_access" runs unrestricted; "safe" (default)
also runs (the OS-level sandbox is not available for node) but reports a notice.
"""
from __future__ import annotations

import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import Any, Dict, List, Optional

from ascii_colors import ASCIIColors

TOOL_LIBRARY_NAME = "Execute Node.js"
TOOL_LIBRARY_DESC = (
    "Executes JavaScript with the Node.js runtime if installed. Runs inline "
    "snippets or writes+runs a workspace .js/.mjs file. Adjustable autonomy level."
)
TOOL_LIBRARY_ICON = "JS"

_VALID_AUTONOMY_LEVELS = ("strict", "safe", "full_access")
AUTONOMY_LEVEL: str = "safe"
# Tri-state per-slice timeout override:
#   None → not configured (env var / 120s default applies)
#   0.0  → EXPLICITLY DISABLED (no timeout at all — long node jobs)
#   >0.0 → the operator's wall-clock slice in seconds
_EXECUTION_TIMEOUT_SECONDS: Optional[float] = None
_DEFAULT_EXECUTION_TIMEOUT_SECONDS: float = 120.0
_MAX_TIMEOUT_SECONDS: float = 7 * 24 * 3600.0  # 7 days


def _parse_timeout_token(raw: Any) -> Optional[float]:
    """Parses a timeout token: None=unset, 0.0=disabled, >0=seconds."""
    if raw is None or isinstance(raw, bool):
        return None
    if isinstance(raw, (int, float)):
        return float(raw)
    text = str(raw).strip().lower()
    if not text:
        return None
    if text in ("none", "off", "unlimited", "no", "disabled", "infinite", "inf"):
        return 0.0
    try:
        return float(text)
    except (TypeError, ValueError):
        return None


def _resolve_node_timeout() -> Optional[float]:
    """Effective node timeout in seconds, or None when DISABLED entirely.

    full_access deactivates the timeout (the operator opted out of the
    sandbox); a configured/env value of 0/"none"/"off" disables it in safe
    mode too. Positive values are floored at 10s and capped at 7 days.
    """
    if AUTONOMY_LEVEL == "full_access":
        return None
    configured = _parse_timeout_token(globals().get("_EXECUTION_TIMEOUT_SECONDS", None))
    if configured is None:
        configured = _parse_timeout_token(os.environ.get("LOLLMS_NODE_TIMEOUT", ""))
    if configured is None:
        configured = _DEFAULT_EXECUTION_TIMEOUT_SECONDS
    if configured <= 0:
        return None
    return max(10.0, min(float(configured), _MAX_TIMEOUT_SECONDS))


def _resolve_initial_autonomy_level() -> str:
    raw = os.environ.get("LOLLMS_NODE_AUTONOMY_LEVEL", "").strip().lower()
    return raw if raw in _VALID_AUTONOMY_LEVELS else "safe"


AUTONOMY_LEVEL = _resolve_initial_autonomy_level()

# Signals that a snippet touches risky operations (used under "strict").
_RISKY_PATTERNS = re.compile(
    r"\b(require\s*\(\s*['\"](?:child_process|net|http|https|fs)['\"]|"
    r"import\s+.*from\s+['\"](?:node:)?(?:child_process|fs|net|http|https)['\"]|"
    r"process\.binding|eval\s*\(|new\s+Function\s*\()"
)


def init_tools_library(config: Optional[dict] = None) -> None:
    """Configure autonomy level (called by the LCP host with host_tool_configs)."""
    global AUTONOMY_LEVEL, _EXECUTION_TIMEOUT_SECONDS
    if isinstance(config, dict):
        autonomy = str(config.get("autonomy_level", AUTONOMY_LEVEL)).lower().strip()
        if autonomy in _VALID_AUTONOMY_LEVELS:
            AUTONOMY_LEVEL = autonomy
        else:
            ASCIIColors.warning(
                f"[execute_node] Invalid autonomy_level {autonomy!r}; keeping {AUTONOMY_LEVEL!r}."
            )
        if "execution_timeout_seconds" in config:
            parsed = _parse_timeout_token(config.get("execution_timeout_seconds"))
            if parsed is None and config.get("execution_timeout_seconds") not in (None, ""):
                ASCIIColors.warning(
                    f"[execute_node] Ignoring invalid execution_timeout_seconds "
                    f"{config.get('execution_timeout_seconds')!r}; using default."
                )
            else:
                _EXECUTION_TIMEOUT_SECONDS = parsed


def _node_executable() -> Optional[str]:
    """Returns the path to the node binary, or None when not installed."""
    return shutil.which("node")


def _normalize_file_name(file_name: str) -> Optional[str]:
    """Returns a safe bare file name ending in .js/.mjs, or None when invalid."""
    name = (file_name or "").strip()
    if not name:
        return None
    # Reject any directory component or traversal.
    if os.path.sep in name or (os.path.altsep and os.path.altsep in name) or ".." in name:
        return None
    if not name.lower().endswith((".js", ".mjs", ".cjs")):
        name += ".mjs"
    return name


def _run_node(script_path: Path, args: Optional[List[str]] = None, *, cwd: Optional[Path] = None) -> Dict[str, Any]:
    node = _node_executable()
    if not node:
        return {
            "success": False,
            "error": "Node.js is not installed (the 'node' executable was not found on PATH).",
            "output": "",
            "stderr": "",
        }
    cmd = [node, str(script_path), *[str(a) for a in (args or [])]]
    effective_timeout = _resolve_node_timeout()
    try:
        proc = subprocess.run(
            cmd,
            cwd=str(cwd) if cwd else str(script_path.parent),
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
            # None → wait forever (long job, or full_access).
            timeout=effective_timeout,
        )
        out = proc.stdout or ""
        err = proc.stderr or ""
        success = proc.returncode == 0
        return {
            "success": success,
            "output": out,
            "stderr": err,
            "error": None if success else f"node exited with code {proc.returncode}",
            "exit_code": proc.returncode,
        }
    except subprocess.TimeoutExpired:
        return {
            "success": False,
            "error": (
                f"Node.js execution timed out after {effective_timeout:.0f}s. "
                "For a long-running job set execution_timeout_seconds=0 "
                "(no timeout) or use full_access autonomy."
            ),
            "output": "",
            "stderr": "",
        }
    except Exception as exc:
        return {
            "success": False,
            "error": f"Failed to run node: {exc}",
            "output": "",
            "stderr": "",
        }


def _check_autonomy(code: str) -> Optional[str]:
    """Returns an error string when the snippet is refused under 'strict', else None."""
    if AUTONOMY_LEVEL == "strict" and _RISKY_PATTERNS.search(code or ""):
        return (
            "Refused under strict autonomy: the snippet touches a risky operation "
            "(child_process/fs/net/eval). Raise the Node autonomy level to 'safe' or "
            "'full_access' to allow it."
        )
    return None


def tool_execute_node_code(code: str = "", env: Optional[Any] = None) -> Dict[str, Any]:
    """Executes a SHORT, PUNCTUAL inline JavaScript snippet with Node.js.

    STRICTLY for brief throwaway snippets. Nothing is saved to disk. Prefer
    'tool_create_and_execute_node_file' for substantial programs.
    """
    if not _node_executable():
        return {
            "success": False,
            "error": "Node.js is not installed (the 'node' executable was not found on PATH).",
            "output": "",
            "stderr": "",
        }
    code_str = code if isinstance(code, str) else ("" if code is None else str(code))
    if not code_str.strip():
        return {"success": False, "error": "No code provided.", "output": "", "stderr": ""}
    refusal = _check_autonomy(code_str)
    if refusal:
        return {"success": False, "error": refusal, "output": "", "stderr": ""}

    import tempfile
    with tempfile.TemporaryDirectory(prefix="lollms_node_") as tmp:
        script = Path(tmp) / "snippet.mjs"
        try:
            script.write_text(code_str, encoding="utf-8")
        except Exception as exc:
            return {"success": False, "error": f"Failed to stage snippet: {exc}", "output": "", "stderr": ""}
        return _run_node(script, cwd=tmp)


def tool_create_and_execute_node_file(
    code: str = "",
    file_name: str = "",
    args: Optional[List[str]] = None,
    env: Optional[Any] = None,
) -> Dict[str, Any]:
    """Writes 'code' to a workspace .js/.mjs file and executes it with Node.js in ONE call.

    PREFERRED for substantial scripts. Overwrites an existing file of the same name.
    """
    if not _node_executable():
        return {
            "success": False,
            "error": "Node.js is not installed (the 'node' executable was not found on PATH).",
            "output": "",
            "stderr": "",
        }
    code_str = code if isinstance(code, str) else ("" if code is None else str(code))
    if not code_str.strip():
        return {"success": False, "error": "No code provided.", "output": "", "stderr": ""}
    refusal = _check_autonomy(code_str)
    if refusal:
        return {"success": False, "error": refusal, "output": "", "stderr": ""}

    safe_name = _normalize_file_name(file_name) or "script.mjs"
    workspace = Path.cwd()
    target = workspace / safe_name
    try:
        target.write_text(code_str, encoding="utf-8")
    except Exception as exc:
        return {"success": False, "error": f"Failed to write '{safe_name}': {exc}", "output": "", "stderr": ""}
    result = _run_node(target, args=args, cwd=workspace)
    result["file"] = str(target)
    return result
