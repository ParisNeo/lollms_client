"""
lollms_chat_core.py
Unified core execution layer for Lollms multi-tier agentic architecture.

Enforces two distinct context paradigms:
1. Disposable Worker Context: Fresh, atomic sandbox containing only the specific task
   and explicitly assigned files. Completely discarded upon report generation.
2. Persistent Orchestrator Context with Two Views:
   - Orchestrator/Model View: Detailed coordination trace (plans, delegations, verification verdicts,
     and plain-data worker reports).
   - User/UI View: Natural conversational prose with structured event telemetry or processing tags.

Factorizes shared logic:
- Structural symbol and metadata detection across all supported languages
- Tool execution in sandboxed CWD with path sanitization and head/tail output windowing
- Resilient JSON repair and parameter normalization for LLM tool invocations
- Context visibility operations (<unlock_file>, <lock_file>, <pin_file>, etc.)
- Workspace snapshotting and change reconciliation
- Error forensic dumping with host path redaction
"""

from __future__ import annotations

import base64
import hashlib
import html
import inspect
import json
import os
import re
import time
import traceback
from pathlib import Path
from typing import Any, Callable, Dict, Iterator, List, Optional, Set, Tuple, Union

from ascii_colors import ASCIIColors, trace_exception


# ── Lazy Type Resolvers (Zero Circular Import Dependency) ─────────────────

try:
    from lollms_client.lollms_types import MSG_TYPE, EventMode
except ImportError:
    class EventMode:
        PROCESSING_TAG_MODE = 0
        FULL_CALLBACK_MODE = 1
        MIXED_MODE = 2
        SILENT_MODE = 3

    class MSG_TYPE:
        MSG_TYPE_CHUNK = 0
        MSG_TYPE_INFO = 8
        MSG_TYPE_TOOL_START = 50
        MSG_TYPE_TOOL_END = 51
        MSG_TYPE_ARTEFACT_BUILD_START = 52
        MSG_TYPE_ARTEFACT_BUILD_END = 53
        MSG_TYPE_CONTEXT_UPDATE = 54
        MSG_TYPE_ARTEFACT_SYMBOL_DETECTED = 55
        MSG_TYPE_SCRATCHPAD_UPDATE = 56
        MSG_TYPE_ROUND_INFO = 61
        MSG_TYPE_WARMUP = 69


def _get_artefact_visibility():
    try:
        from lollms_client.lollms_artefact.lollms_artefact import ArtefactVisibility
        return ArtefactVisibility
    except Exception:
        class _FallbackVisibility:
            HIDDEN = "hidden"
            TREE_LOCKED = "tree_locked"
            TREE_UNLOCKABLE = "tree_unlockable"
            FOLDER_COLLAPSED = "folder_collapsed"
            PINNED = "pinned"
            METADATA = "metadata"
            FULL = "full"
        return _FallbackVisibility


def _is_tool_binding(obj: Any) -> bool:
    """Agnostic check whether an object is a tool binding."""
    return (
        obj is not None
        and not isinstance(obj, (list, str))
        and hasattr(obj, "discover_tools")
        and hasattr(obj, "execute_tool")
        and hasattr(obj, "to_chat_tool_specs")
    )

is_tool_binding = _is_tool_binding


# ── Constants ──────────────────────────────────────────────────────────────

_BASE64_RE = re.compile(r'^[A-Za-z0-9+/=\s]{500,}$')

_BINARY_BLOB_KEYS = {
    "plot_b64", "image_b64", "audio_b64", "video_b64", "file_b64",
    "screenshot_b64", "pdf_b64", "thumbnail_b64", "base64",
    "binary", "raw_image", "image_data", "raw_data",
    "images", "image_media_types",
}

_TOOL_UI_PREVIEW_WINDOW = 6000
_TOOL_UI_PREVIEW_HALF = _TOOL_UI_PREVIEW_WINDOW // 2

_IMAGE_FILE_EXTS = {".png", ".jpg", ".jpeg", ".webp", ".gif", ".bmp", ".tiff", ".tif"}
_MAX_INJECTABLE_IMAGE_BYTES = 6 * 1024 * 1024
_IMAGE_MIME_BY_EXT = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
    ".gif": "image/gif",
    ".bmp": "image/bmp",
    ".tiff": "image/tiff",
    ".tif": "image/tiff",
}

_HOST_ROOT_RE = re.compile(
    r'(?:[A-Za-z]:\\(?:Users|home|Documents|Program Files|Windows)[\\/][^\s"\'<>|]*'
    r'|/(?:home|Users|root|var|opt|usr/local)/[^\s"\'<>|]*'
    r'|(?:[A-Za-z]:)?\.[\\/][^\s"\']*\.versions[\\/][^\s"\'<>|]*)'
)
_USER_PREFIX_RE = re.compile(
    r'(?:[A-Za-z]:\\)?(?:Users|home)[\\/][^\s"\'<>|]*?[\\/]'
)

_IGNORED_WS_DIRS = {
    "__pycache__", ".venv", "venv", ".git", ".idea", ".vscode", "node_modules",
    ".lollms", "build", "dist", ".next", "env", ".env", ".lollms/lollms_code",
    ".lollms_metadata", "egg-info", "dist-info", ".pytest_cache", ".mypy_cache",
    ".ruff_cache", "htmlcov", "site-packages", "artefacts_metadata", "discussions",
    ".versions", "versions"
}
_IGNORED_WS_EXTS = {".pyc", ".pyo", ".pyd", ".so", ".dll", ".dylib"}

_EXPLICIT_BINARY_EXTS = {
    ".db", ".sqlite", ".sqlite3", ".xlsx", ".xls", ".parquet",
    ".docx", ".pptx", ".odt", ".pdf", ".epub",
    ".png", ".jpg", ".jpeg", ".bmp", ".webp", ".gif", ".tiff", ".tif", ".ico",
    ".zip", ".tar", ".gz", ".7z", ".rar", ".xz", ".bz2", ".zst",
    ".pt", ".pth", ".ckpt", ".bin", ".safetensors", ".onnx",
    ".h5", ".hdf5", ".gguf", ".pkl", ".pickle", ".joblib",
    ".npy", ".npz", ".msgpack", ".pb", ".tflite", ".mlmodel",
    ".mp3", ".wav", ".ogg", ".flac", ".m4a", ".wma", ".aac",
    ".mp4", ".avi", ".mov", ".webm", ".mkv",
    ".pyc", ".pyo", ".pyd", ".so", ".dll", ".dylib", ".exe"
}

def is_binary_file(file_path: Union[str, Path]) -> bool:
    """Checks whether a file path points to a non-textual / binary file."""
    if not file_path:
        return False
    p = Path(file_path)
    if not p.exists() or not p.is_file():
        return False
    if p.suffix.lower() in _EXPLICIT_BINARY_EXTS:
        return True
    try:
        with open(p, "rb") as f:
            chunk = f.read(4096)
            return b"\x00" in chunk
    except Exception:
        return True

def is_binary_content(content: str) -> bool:
    """Checks whether a string contains non-textual binary markers or raw base64 blobs."""
    if not isinstance(content, str) or not content:
        return False
    if "\x00" in content:
        return True
    return is_large_base64(content)


def run_fast_context_compaction(
    client: Any,
    task: str,
    loaded_files: List[Dict[str, Any]],
    pinned_files: Set[str],
    history_items: List[Dict[str, str]],
    fill_pct: float,
    threshold_pct: float = 85.0,
) -> Dict[str, Any]:
    """
    Fast, lightweight agent using few-shot guidance to decide which loaded files
    to lock and how to compact conversation history when approaching context capacity.
    """
    files_info = []
    for f in loaded_files:
        title = f.get("title") or f.get("name") or "file"
        tokens = f.get("token_count") or (len(f.get("content", "")) // 4) or 0
        is_pinned = title in pinned_files
        pin_tag = " [📌 PINNED - CANNOT BE LOCKED]" if is_pinned else ""
        files_info.append(f"- {title} (~{tokens:,} tokens){pin_tag}")

    files_text = "\n".join(files_info) if files_info else "(No files currently loaded)"
    pinned_list = sorted(list(pinned_files)) if pinned_files else ["None"]

    history_snippets = []
    for idx, item in enumerate(history_items[-6:], 1):
        role = item.get("role") or item.get("sender_type") or "user"
        content = item.get("content") or ""
        clean_content = sanitize_host_paths(re.sub(r'<[^>]+>', '', str(content)).strip())
        snippet = clean_content[:250] + ("..." if len(clean_content) > 250 else "")
        if snippet:
            history_snippets.append(f"[{role.upper()}]: {snippet}")

    history_text = "\n".join(history_snippets) if history_snippets else "(No prior history)"

    fast_agent_prompt = f"""You are a high-speed Context Optimization Specialist.
The context window is currently at {fill_pct:.1f}% fill (threshold: {threshold_pct:.0f}%).
To prevent backend connection disconnects and context overflow, you must:
1. Select which loaded files are NOT essential for the immediate next step and should be locked.
   RULE: Files marked PINNED must NEVER be locked.
2. Produce a dense, factual 2-3 sentence technical summary of previous progress and next steps.

=== FEW-SHOT EXAMPLES ===
Example 1:
TASK: "Refactor database models in auth.py"
LOADED FILES:
- auth.py (~2,500 tokens) [📌 PINNED - CANNOT BE LOCKED]
- legacy_tests.py (~7,800 tokens)
- user_schema.sql (~1,200 tokens)
DECISION:
```json
{{
  "files_to_lock": ["legacy_tests.py", "user_schema.sql"],
  "history_summary": "Task: Refactor auth.py database models. Inspected legacy tests and user schema. Created async User model in auth.py. Next: write validation functions."
}}
```

Example 2:
TASK: "Write unit tests for math_utils.py and run pytest"
LOADED FILES:
- math_utils.py (~1,800 tokens)
- old_docs.md (~5,200 tokens)
- requirements.txt (~400 tokens)
DECISION:
```json
{{
  "files_to_lock": ["old_docs.md", "requirements.txt"],
  "history_summary": "Task: Unit tests for math_utils.py. Implemented test suite in test_math.py. Ran pytest with 1 failure. Next: fix edge case in division by zero."
}}
```
=== END EXAMPLES ===

CURRENT TASK: "{task[:300]}"
LOADED FILES:
{files_text}
PINNED FILES: {', '.join(pinned_list)}
RECENT HISTORY:
{history_text}

Output ONLY valid JSON matching the format above:"""

    try:
        raw_res = client.generate_text(
            prompt=fast_agent_prompt,
            temperature=0.1,
            n_predict=512,
        )
        json_match = re.search(r'\{.*\}', str(raw_res), re.DOTALL)
        if json_match:
            parsed = json.loads(json_match.group(0))
            raw_to_lock = parsed.get("files_to_lock", [])
            valid_to_lock = [f for f in raw_to_lock if f not in pinned_files and any(f in lf.get("title", "") for lf in loaded_files)]
            summary = parsed.get("history_summary", "").strip()
            if summary:
                return {
                    "files_to_lock": valid_to_lock,
                    "history_summary": summary,
                    "success": True,
                }
    except Exception as e:
        ASCIIColors.warning(f"[ContextGuard] Fast compaction agent failed ({e}). Applying deterministic fallback.")

    # Deterministic fallback if LLM call fails
    fallback_lock = [
        f.get("title") for f in loaded_files
        if f.get("title") and f.get("title") not in pinned_files
    ]
    # Keep the single smallest file as working context, lock the rest
    if len(fallback_lock) > 1:
        fallback_lock = fallback_lock[:-1]

    return {
        "files_to_lock": fallback_lock,
        "history_summary": f"Task: {task[:150]}. Context reached {fill_pct:.1f}%. Prior steps were compacted to preserve context health.",
        "success": False,
    }


def is_connection_or_server_error(err: Any) -> Tuple[bool, str]:
    """
    Detects if an exception, dictionary, or error string represents a backend
    LLM server connection, network unreachable, or service availability failure.
    Returns (is_connection_error: bool, descriptive_reason: str).
    """
    if err is None:
        return False, ""

    msg = ""
    type_name = ""

    if isinstance(err, Exception):
        type_name = type(err).__name__
        msg = str(err)
    elif isinstance(err, dict):
        type_name = str(err.get("status") or err.get("type") or "dict_error")
        msg = str(err.get("message") or err.get("error") or err)
    elif isinstance(err, str):
        msg = err
        type_name = "str_error"
    else:
        msg = str(err)
        type_name = type(err).__name__

    msg_lower = msg.lower()
    type_lower = type_name.lower()

    connection_type_indicators = (
        "connectionerror", "connecterror", "connectionrefused",
        "connecttimeout", "timeouterror", "timeoutexception", "readtimeout",
        "remoteprotocolerror", "apiconnectionerror", "serverdisconnected",
        "badstatusline", "maxretryerror", "clientconnectorerror",
        "brokenpipeerror", "networkerror"
    )

    if any(ind in type_lower for ind in connection_type_indicators):
        clean_msg = sanitize_host_paths(msg.strip()[:300]) or type_name
        return True, f"{type_name}: {clean_msg}"

    connection_message_indicators = (
        "connection refused", "failed to establish a new connection",
        "actively refused", "network is unreachable", "connection reset",
        "remote end closed connection", "connection closed",
        "peer closed connection", "name or service not known",
        "getaddrinfo failed", "could not connect to server",
        "connection error", "connect error", "connection timed out",
        "read timed out", "all connection attempts failed",
        "502 bad gateway", "503 service unavailable", "504 gateway timeout",
        "service unavailable", "bad gateway"
    )

    if any(ind in msg_lower for ind in connection_message_indicators):
        clean_msg = sanitize_host_paths(msg.strip()[:300])
        return True, clean_msg or "Backend server connection error"

    return False, ""


# ── Context Opacity & String Sanitization ───────────────────────────────────

def sanitize_unicode(text: str) -> str:
    """Removes invisible Unicode formatting characters that corrupt functional XML parsing."""
    if not text:
        return text

    invisible_chars = [
        '\u200b', '\u200c', '\u200d', '\ufeff', '\u200e', '\u200f',
        '\u202a', '\u202b', '\u202c', '\u202d', '\u202e', '\u2060',
        '\u2061', '\u2062', '\u2063', '\u2064',
    ]
    for char in invisible_chars:
        text = text.replace(char, '')
    return text

_sanitize_unicode = sanitize_unicode


def sanitize_host_paths(text: str) -> str:
    """Strips absolute host filesystem paths to maintain sandbox opacity."""
    if not text:
        return text
    try:
        # Match quoted Windows / POSIX paths: 'C:\Users\...' or '/home/...'
        pattern_quoted = re.compile(
            r"""['"](?:[a-zA-Z]:[\\/]+|/)(?:Users|home|root|var|opt|app|Documents)[^'"]*['"]""",
            re.IGNORECASE
        )
        cleaned = pattern_quoted.sub("'<host-path>'", text)

        # Match unquoted paths starting with drive or standard root folders
        pattern_unquoted = re.compile(
            r"""(?<!\w)(?:[a-zA-Z]:[\\/]+|/)(?:Users|home|root|var|opt|app|Documents)[^\s"\'<>|]*""",
            re.IGNORECASE
        )
        cleaned = pattern_unquoted.sub("<host-path>", cleaned)

        # Match .versions internal paths
        pattern_versions = re.compile(
            r"""(?<!\w)(?:[a-zA-Z]:[\\/]+|\.[\\/]|/)[^\s"\'<>|]*\.versions[\\/][^\s"\'<>|]*""",
            re.IGNORECASE
        )
        cleaned = pattern_versions.sub("<host-path>", cleaned)

        # Match user prefixes
        pattern_user = re.compile(
            r"""(?:[a-zA-Z]:[\\/]+|/)(?:Users|home)[\\/]+[^\s\\/'"]+""",
            re.IGNORECASE
        )
        cleaned = pattern_user.sub("<host>", cleaned)

        cleaned = cleaned.replace("\\\\?\\", "")
        return cleaned
    except Exception:
        return text

_sanitize_host_paths = sanitize_host_paths


def is_large_base64(v: str) -> bool:
    """Checks whether a string is a large base64 payload."""
    sample = v.replace("\n", "").replace("\r", "").replace(" ", "")
    if len(sample) < 500:
        return False
    return bool(_BASE64_RE.match(sample[:1000]))

_is_large_base64 = is_large_base64


# ── JSON Repair & Tool Result Sanitization ──────────────────────────────────

def repair_llm_json(raw_text: str) -> str:
    """
    Repairs common LLM JSON malformations (unescaped literal control characters,
    multiline strings, and trailing unclosed brackets).
    """
    if not raw_text:
        return raw_text

    for candidate in (raw_text, raw_text.strip().strip("`")):
        try:
            json.loads(candidate)
            return candidate
        except (json.JSONDecodeError, ValueError):
            pass

    repaired_chars: List[str] = []
    in_string = False
    i = 0
    n = len(raw_text)

    while i < n:
        ch = raw_text[i]
        if in_string:
            if ch == "\\":
                repaired_chars.append(ch)
                if i + 1 < n:
                    repaired_chars.append(raw_text[i + 1])
                i += 2
                continue
            if ch == '"':
                j = i + 1
                while j < n and raw_text[j] in " \t\r\n":
                    j += 1
                if j >= n or raw_text[j] in ",}]:":
                    in_string = False
                    repaired_chars.append(ch)
                    i += 1
                    continue
                repaired_chars.append('\\"')
                i += 1
                continue
            if ch == "\n":
                repaired_chars.append("\\n")
                i += 1
                continue
            if ch == "\r":
                repaired_chars.append("\\r")
                i += 1
                continue
            if ch == "\t":
                repaired_chars.append("\\t")
                i += 1
                continue
            if ord(ch) < 0x20:
                i += 1
                continue
            repaired_chars.append(ch)
            i += 1
            continue

        if ch == '"':
            in_string = True
            repaired_chars.append(ch)
            i += 1
            continue

        repaired_chars.append(ch)
        i += 1

    repaired = "".join(repaired_chars)
    try:
        json.loads(repaired)
        return repaired
    except (json.JSONDecodeError, ValueError):
        pass

    balanced = repaired
    balanced += "}" * max(0, balanced.count("{") - balanced.count("}"))
    balanced += "]" * max(0, balanced.count("[") - balanced.count("]"))
    try:
        json.loads(balanced)
        return balanced
    except (json.JSONDecodeError, ValueError):
        pass

    try:
        start = balanced.find("{")
        if start != -1:
            decoder = json.JSONDecoder()
            obj, _ = decoder.raw_decode(balanced[start:])
            return json.dumps(obj, ensure_ascii=False)
    except (json.JSONDecodeError, ValueError):
        pass

    return repaired

_repair_llm_json = repair_llm_json
repair_llm_tool_json = repair_llm_json
_repair_llm_tool_json = repair_llm_json


def calculate_dynamic_tool_char_limit(client: Optional[Any] = None) -> int:
    """Calculates max allowed characters for a tool result (25% of context window, clamped to 16k-90k)."""
    if client and hasattr(client, 'get_ctx_size'):
        try:
            ctx_size = client.get_ctx_size() or 0
            if ctx_size > 0:
                dynamic_limit = int((ctx_size * 0.25) * 4)
                return min(max(dynamic_limit, 16000), 90000)
        except Exception:
            pass
    return 24000

_calculate_dynamic_tool_char_limit = calculate_dynamic_tool_char_limit


def sanitize_tool_result(
    tool_res: Any,
    max_chars: Optional[int] = None,
    client: Optional[Any] = None,
) -> str:
    """Sanitizes tool outputs by unwrapping nested payloads, stripping binary blobs, and formatting failures."""
    if max_chars is None:
        max_chars = calculate_dynamic_tool_char_limit(client)

    def _find_prompt_injection(obj: Any, depth: int = 0) -> Optional[str]:
        if depth > 4:
            return None
        if isinstance(obj, dict):
            pinj = obj.get("prompt_injection")
            if isinstance(pinj, str) and pinj.strip():
                return pinj.strip()
            for v in obj.values():
                hit = _find_prompt_injection(v, depth + 1)
                if hit:
                    return hit
        elif isinstance(obj, list):
            for v in obj:
                hit = _find_prompt_injection(v, depth + 1)
                if hit:
                    return hit
        return None

    def _walk(obj: Any, depth: int = 0) -> Any:
        if depth > 6:
            return "[truncated: depth limit]"
        if obj is None or isinstance(obj, (bool, int, float)):
            return obj
        if isinstance(obj, str):
            if is_large_base64(obj):
                approx_kb = len(obj) * 3 / 4 / 1024
                return f"[base64 blob stripped: {approx_kb:.1f}KB]"
            if len(obj) > max_chars:
                return obj[:max_chars] + f"\n... [truncated, {len(obj) - max_chars} more chars]"
            return obj
        if isinstance(obj, dict):
            cleaned: Dict[str, Any] = {}
            for k, v in obj.items():
                if k in _BINARY_BLOB_KEYS:
                    if isinstance(v, str) and v:
                        approx_kb = len(v) * 3 / 4 / 1024
                        cleaned[k] = f"[base64 blob stripped: {approx_kb:.1f}KB]"
                    elif isinstance(v, (list, tuple)) and v:
                        approx_kb = sum(len(x) for x in v if isinstance(x, str)) * 3 / 4 / 1024
                        cleaned[k] = f"[list of {len(v)} base64 blobs stripped: {approx_kb:.1f}KB]"
                    else:
                        cleaned[k] = None
                else:
                    cleaned[k] = _walk(v, depth + 1)
            return cleaned
        if isinstance(obj, (list, tuple)):
            walked = [_walk(v, depth + 1) for v in obj[:50]]
            if len(obj) > 50:
                walked.append(f"... [truncated, {len(obj) - 50} more items]")
            return walked
        return str(obj)

    if isinstance(tool_res, str):
        if len(tool_res) > max_chars:
            return tool_res[:max_chars] + f"\n... [truncated, {len(tool_res) - max_chars} more chars]"
        return tool_res

    if isinstance(tool_res, dict):
        inner_dict = tool_res.get("output") if isinstance(tool_res.get("output"), dict) else {}
        if not inner_dict and tool_res.get("success") is False:
            inner_dict = tool_res

        is_fail = (
            tool_res.get("success") is False
            or (inner_dict and inner_dict.get("success") is False)
            or tool_res.get("status_code", 200) not in (200, 201)
            or (inner_dict and inner_dict.get("status_code", 200) not in (200, 201))
            or bool(tool_res.get("error"))
            or (inner_dict and bool(inner_dict.get("error")))
            or (tool_res.get("return_code") is not None and tool_res.get("return_code") != 0)
            or (inner_dict and inner_dict.get("return_code") is not None and inner_dict.get("return_code") != 0)
        )

        if is_fail:
            error_parts = ["⚠️ **Tool Execution Failed**"]
            error_msg = tool_res.get("error") or (inner_dict.get("error") if inner_dict else None)
            if not error_msg:
                error_msg = "Tool returned success=False with no error message."
            error_parts.append(f"**Error Details:**\n{error_msg}")

            stderr = tool_res.get("stderr") or (inner_dict.get("stderr") if inner_dict else None)
            if stderr and str(stderr).strip():
                error_parts.append(f"**Standard Error (stderr):**\n```\n{str(stderr).strip()}\n```")

            out_val = tool_res.get("output")
            if isinstance(out_val, str) and out_val.strip() and out_val.strip() != str(error_msg).strip():
                error_parts.append(f"**Output before failure:**\n{out_val.strip()}")

            tb = tool_res.get("traceback") or (inner_dict.get("traceback") if inner_dict else None)
            if tb and str(tb).strip() and str(tb).strip() not in str(error_msg):
                error_parts.append(f"**Stack Trace:**\n```\n{str(tb).strip()}\n```")

            rc = tool_res.get("return_code") if tool_res.get("return_code") is not None else (inner_dict.get("return_code") if inner_dict else None)
            if rc is not None and rc != 0:
                error_parts.append(f"**Exit Code:** {rc}")

            pinj = _find_prompt_injection(tool_res)
            if pinj:
                error_parts.append(f"\n{pinj}")

            error_text = "\n\n".join(error_parts)
            if len(error_text) > max_chars:
                error_text = error_text[:max_chars] + f"\n... [truncated, {len(error_text) - max_chars} more chars]"
            return error_text

    pinj = _find_prompt_injection(tool_res)
    if pinj:
        return f"✓ Success\n{pinj}"

    unwrapped = tool_res
    if isinstance(tool_res, dict):
        if "output" in tool_res:
            unwrapped = tool_res["output"]
            if isinstance(unwrapped, dict):
                for key in ("content", "text", "result", "data", "page_content", "summary"):
                    if key in unwrapped:
                        unwrapped = unwrapped[key]
                        break
        elif "content" in tool_res:
            unwrapped = tool_res["content"]
        elif "result" in tool_res:
            unwrapped = tool_res["result"]
        elif "data" in tool_res:
            unwrapped = tool_res["data"]

    if unwrapped is None:
        return "Tool executed successfully but returned no output content."

    def _replace_none(obj):
        if obj is None:
            return "[No output returned by tool]"
        if isinstance(obj, dict):
            return {k: _replace_none(v) for k, v in obj.items()}
        if isinstance(obj, list):
            return [_replace_none(v) for v in obj]
        return obj

    sanitized = _walk(_replace_none(unwrapped))
    if isinstance(sanitized, str):
        if len(sanitized) > max_chars:
            return sanitized[:max_chars] + f"\n... [truncated, {len(sanitized) - max_chars} more chars]"
        return sanitized

    try:
        text = json.dumps(sanitized, indent=2, default=str, ensure_ascii=False)
    except Exception:
        text = str(sanitized)

    if len(text) > max_chars:
        text = text[:max_chars] + f"\n... [truncated, {len(text) - max_chars} more chars]"
    return text

_sanitize_tool_result = sanitize_tool_result


def _resolve_workspace_data_path_internal(discussion: Any) -> "Path":
    """
    Resolves the discussion's workspace_data directory without importing
    _mixin_chat (avoids circular import). Mirrors _resolve_tool_workspace_root.
    """
    if discussion is not None:
        explicit = getattr(discussion, "workspace_data_path", None)
        if explicit:
            try:
                return Path(explicit).resolve()
            except Exception:
                pass
        base_ws = getattr(discussion, "workspace_path", None) or "./data_workspace"
        disc_id = getattr(discussion, "id", None) or "shared"
        try:
            return (Path(base_ws) / str(disc_id) / "workspace_data").resolve()
        except Exception:
            pass
    return Path("./data_workspace").resolve()


def resolve_tool_spill_dir(discussion: Any) -> "Path":
    """
    Returns the directory where oversized tool outputs are spilled.

    Primary: <workspace_data_path>/_tool_outputs (the SAME directory that
    workspace_tools' read APIs resolve `file_name` against, so the LLM can
    read the spill back with tool_read_lines / tool_read_chars / tool_grep_file).
    Fallback: a temp directory when no discussion is available.
    Never raises.
    """
    try:
        spill_dir = _resolve_workspace_data_path_internal(discussion) / "_tool_outputs"
        spill_dir.mkdir(parents=True, exist_ok=True)
        return spill_dir
    except Exception as ex:
        ASCIIColors.warning(
            f"[ToolSpill] Failed to prepare workspace spill dir ({ex}); "
            f"falling back to temp directory."
        )
        try:
            import tempfile
            fallback = Path(tempfile.gettempdir()) / "lollms_tool_outputs"
            fallback.mkdir(parents=True, exist_ok=True)
            return fallback
        except Exception:
            return Path(".")


def spill_tool_output_to_disk(
    discussion: Any,
    tool_name: str,
    full_text: str,
    hint_chars: int = 0,
) -> Optional[str]:
    """
    Writes the FULL raw tool output to a workspace logfile and returns its
    workspace-relative POSIX path (or None on failure).

    The file lands in <workspace_data_path>/_tool_outputs/ so the LLM can read
    it back with the existing read tools (tool_read_lines, tool_read_chars,
    tool_grep_file, tool_inspect_document). Never raises.
    """
    if not isinstance(full_text, str) or not full_text:
        return None
    try:
        spill_dir = resolve_tool_spill_dir(discussion)
        timestamp = time.strftime("%Y%m%d_%H%M%S")
        safe_tool = re.sub(r'[^A-Za-z0-9_\-]+', '_', (tool_name or "tool")).strip("_") or "tool"
        digest = hashlib.md5(full_text.encode("utf-8", errors="ignore")).hexdigest()[:10]
        filename = f"{timestamp}_{safe_tool}_{digest}.txt"
        file_path = spill_dir / filename

        file_path.write_text(full_text, encoding="utf-8", errors="ignore")

        # Prefer a workspace-relative POSIX path so read tools resolve it directly.
        try:
            ws_root = _resolve_workspace_data_path_internal(discussion)
            rel_path = file_path.resolve().relative_to(ws_root).as_posix()
        except Exception:
            rel_path = file_path.as_posix()

        ASCIIColors.info(
            f"[ToolSpill] wrote {len(full_text)} chars to '{rel_path}' "
            f"(tool='{tool_name}', hint_chars={hint_chars})."
        )
        return rel_path
    except Exception as ex:
        ASCIIColors.warning(
            f"[ToolSpill] Failed to spill tool output for '{tool_name}': {ex}"
        )
        return None


def build_windowed_output_preview(
    text: str,
    tool_name: str = "",
    discussion: Any = None,
    client: Any = None,
) -> str:
    """
    Builds a context-size-dependent head/tail preview of a tool output.

    The threshold is derived from the active model's context window via
    _calculate_dynamic_tool_char_limit(client) (25% of ctx_size × 4 chars,
    clamped [16_000, 90_000], fallback 24_000). Outputs that fit are returned
    unchanged. Oversized outputs are spilled verbatim to a workspace logfile
    and the middle is replaced with a ready-to-run read-tool command so the
    LLM can retrieve the full payload on demand.
    """
    if not isinstance(text, str):
        text = str(text)

    dyn_limit = _calculate_dynamic_tool_char_limit(client)
    if len(text) <= dyn_limit:
        return text

    half = max(1, dyn_limit // 2)
    head = text[:half]
    tail = text[-half:]
    stripped_chars = len(text) - (len(head) + len(tail))

    spill_path = spill_tool_output_to_disk(
        discussion=discussion,
        tool_name=tool_name,
        full_text=text,
        hint_chars=dyn_limit,
    )

    if spill_path:
        marker = (
            f"... [output truncated to fit context — {stripped_chars} chars omitted. "
            f"Full output saved to workspace file '{spill_path}'. "
            f"Read it with tool_read_lines(file_name='{spill_path}', start_line=1, end_line=300) "
            f"or search it with tool_grep_file(file_name='{spill_path}', pattern='<regex>').] ..."
        )
    else:
        marker = (
            f"... [output truncated — {stripped_chars} chars omitted; spill failed. "
            f"Narrow your query or paginate.] ..."
        )

    return f"{head}\n{marker}\n{tail}"

_build_windowed_output_preview = build_windowed_output_preview


def build_progressive_continuation_prompt(stall_count: int, recent_tools: Optional[List[str]] = None) -> str:
    """Standardized progressive prompt when the model stalls without action tags or <done/>."""
    recent_ctx = f" Recent actions executed: {recent_tools}." if recent_tools else ""
    if stall_count <= 1:
        return (
            f"[SYSTEM DIRECTIVE: You wrote conversational text without executing an action tag or emitting `<done/>`.{recent_ctx}\n"
            "Conversational declarations and apologies DO NOT execute tools or create files.\n"
            "MANDATORY: Output the functional XML tag (`<tool>`, `<artifact>`, `<unlock_file>`, `<generate_image>`) as your next step.\n"
            "If your task is completely finished, write your answer and emit `<done/>` on a new line.]"
        )
    elif stall_count == 2:
        return (
            f"[SYSTEM: ACTION REQUIRED — You have produced conversational text without action tags or `<done/>` for 2 consecutive turns.{recent_ctx}\n"
            "You MUST output the functional tag IMMEDIATELY, or output `<done/>` to terminate.\n"
            "Do NOT output conversational apologies or introductory preambles.]"
        )
    else:
        return (
            f"[SYSTEM: CRITICAL — You have stalled {stall_count} times without producing an action tag or `<done/>`.\n"
            "Emit `<done/>` on a new line NOW to terminate the turn.]"
        )

_build_progressive_continuation_prompt = build_progressive_continuation_prompt


_MAX_TOOL_IMAGES_PER_RESULT = 12
_MAX_BASE64_IMAGE_SCAN_CHARS = 64 * 1024 * 1024

_BASE64_MAGIC_MIME: Dict[str, str] = {
    "/9j/": "image/jpeg",
    "iVBORw0KGgo": "image/png",
    "R0lGOD": "image/gif",
    "UklGR": "image/webp",
    "Qk0": "image/bmp",
}


def _sniff_base64_image_mime(b64: str) -> Optional[str]:
    """Returns the MIME type when *b64* decodes to a known image magic header."""
    if not b64 or len(b64) < 16 or len(b64) > _MAX_BASE64_IMAGE_SCAN_CHARS:
        return None
    head = b64.lstrip()[:32]
    for magic, mime in _BASE64_MAGIC_MIME.items():
        if head.startswith(magic):
            return mime
    return None


def _iter_image_payloads(value: Any, depth: int = 0) -> Iterator[Tuple[str, Optional[str]]]:
    """Recursively yields ``(b64_payload, mime_hint)`` for every base64 image in *value*.

    Accepts a data URI (``data:image/...;base64,...``) or a bare base64 blob whose
    decoded bytes carry a known image magic header. Any field name is honoured —
    tools are free to return images under ``image_b64``, ``images``, ``plot``,
    ``frames``, or a deeply nested dict/list. Depth is bounded so a malformed
    result can never loop.
    """
    if depth > 6:
        return
    if isinstance(value, str):
        text = value.strip()
        if not text:
            return
        if text.startswith("data:") and ";base64," in text:
            header, _, payload = text.partition(";base64,")
            mime = header.split(":", 1)[1] or None
            yield payload, mime
            return
        mime = _sniff_base64_image_mime(text)
        if mime:
            yield text, mime
        return
    if isinstance(value, dict):
        for v in value.values():
            yield from _iter_image_payloads(v, depth + 1)
        return
    if isinstance(value, (list, tuple)):
        for item in value:
            yield from _iter_image_payloads(item, depth + 1)


def inject_tool_images_for_vlm(tool_result: Dict[str, Any], client: Optional[Any] = None) -> List[Dict[str, str]]:
    """Extracts base64 images from a tool result and formats them as image_url content blocks.

    Images may be returned by a tool under **any** field: the collector walks the
    whole result dict (nested dicts/lists included) and collects every value that
    is either a ``data:image/...;base64,...`` URI or a bare base64 blob whose
    magic header identifies an image. Explicit ``image_media_types`` entries are
    honoured as MIME hints; workspace image paths in ``image_filename`` /
    ``context_files`` are read from disk as a legacy fallback.
    """
    if not client or not isinstance(tool_result, dict):
        return []

    vision_capable = False
    try:
        # The client accessor is the single source of truth: it honours the
        # active model profile's declared vision flag. Only when it is absent
        # do we fall back to raw attribute probes — and those are OR-ed so a
        # stale ``supports_vision = False`` default can never shadow a
        # profile-declared capability.
        if hasattr(client, 'has_vision_capability'):
            vision_capable = bool(client.has_vision_capability())
        if not vision_capable and hasattr(client, 'llm') and getattr(client.llm, 'supports_vision', False):
            vision_capable = bool(client.llm.supports_vision)
        if not vision_capable and getattr(client, 'supports_vision', False):
            vision_capable = bool(client.supports_vision)
    except Exception:
        pass

    if not vision_capable:
        return []

    # 1. Collect every base64 image anywhere in the result (insertion-ordered).
    collected: List[Tuple[str, Optional[str]]] = []
    seen_payloads: Set[str] = set()
    for payload, mime_hint in _iter_image_payloads(tool_result):
        key = payload
        if key in seen_payloads:
            continue
        seen_payloads.add(key)
        collected.append((payload, mime_hint))
        if len(collected) >= _MAX_TOOL_IMAGES_PER_RESULT:
            break

    # 2. Explicit ``image_media_types`` acts as a MIME hint for images that have
    #    no self-describing header. The list is applied positionally only when
    #    its length matches the number of collected images.
    raw_media = tool_result.get("image_media_types")
    media_types = list(raw_media) if isinstance(raw_media, (list, tuple)) else []

    # 3. Legacy path-based injection (tools that reference workspace image files
    #    instead of carrying the bytes).
    candidate_paths: List[str] = []
    image_filename = tool_result.get("image_filename")
    if isinstance(image_filename, str) and image_filename.strip():
        candidate_paths.append(image_filename.strip())
    context_files = tool_result.get("context_files")
    if isinstance(context_files, str) and context_files.strip():
        candidate_paths.append(context_files.strip())
    elif isinstance(context_files, (list, tuple)):
        candidate_paths.extend(
            str(p).strip() for p in context_files
            if isinstance(p, str) and p.strip()
        )
    for path_str in candidate_paths:
        path = Path(path_str)
        if path.suffix.lower() not in _IMAGE_FILE_EXTS:
            continue
        try:
            if not path.is_file() or path.stat().st_size > _MAX_INJECTABLE_IMAGE_BYTES:
                continue
            file_b64 = base64.b64encode(path.read_bytes()).decode("utf-8")
        except Exception:
            continue
        if file_b64 in seen_payloads:
            continue
        seen_payloads.add(file_b64)
        collected.append((file_b64, _IMAGE_MIME_BY_EXT.get(path.suffix.lower(), "image/png")))
        if len(collected) >= _MAX_TOOL_IMAGES_PER_RESULT:
            break

    if not collected:
        return []

    content_blocks: List[Dict[str, str]] = []
    for idx, (img_b64, mime_hint) in enumerate(collected):
        img_b64 = img_b64.strip()
        if not img_b64:
            continue
        mtype = mime_hint or _sniff_base64_image_mime(img_b64)
        if not mtype and idx < len(media_types) and isinstance(media_types[idx], str):
            mtype = media_types[idx]
        mtype = mtype or "image/png"
        content_blocks.append({
            "type": "image_url",
            "image_url": {"url": f"data:{mtype};base64,{img_b64}"},
        })

    return content_blocks


def dump_error(
    error: Exception,
    context_desc: str,
    round_count: int,
    workspace_dir: Optional[Path] = None,
    extra_data: Optional[Dict[str, Any]] = None,
    debug_mode: bool = False,
) -> None:
    """Unified error forensic dumper writing to _debug_dumps/."""
    if not debug_mode or not workspace_dir:
        return

    try:
        debug_dir = workspace_dir / "_debug_dumps"
        debug_dir.mkdir(parents=True, exist_ok=True)

        safe_context = re.sub(r"[^a-z0-9_]+", "_", context_desc.lower()).strip("_") or "error"
        error_log_path = debug_dir / f"error_round_{round_count}_{safe_context}.log"

        with open(error_log_path, "w", encoding="utf-8") as f:
            f.write("=" * 80 + "\n")
            f.write(f"🐛 [DEBUG] ERROR DUMP - ROUND {round_count}\n")
            f.write(f"Context: {context_desc}\n")
            f.write("=" * 80 + "\n\n")

            f.write("--- EXCEPTION ---\n")
            f.write(f"Type: {type(error).__name__}\n")
            f.write(sanitize_host_paths(str(error)) + "\n\n")

            f.write("--- TRACEBACK ---\n")
            f.write(sanitize_host_paths(traceback.format_exc()))
            f.write("\n\n")

            if extra_data:
                f.write("--- EXTRA DATA ---\n")
                try:
                    f.write(sanitize_host_paths(
                        json.dumps(extra_data, indent=2, default=str, ensure_ascii=False)
                    ))
                except Exception:
                    f.write(sanitize_host_paths(str(extra_data)))
                f.write("\n\n")

        ASCIIColors.error(f"[Lollms] 🐛 Error dumped to: {error_log_path}")
    except Exception as dump_err:
        ASCIIColors.warning(f"[Lollms] Failed to write error dump: {dump_err}")

_dump_error = dump_error


# ── Structural Symbol Detection ────────────────────────────────────────────

def detect_structural_symbols(buffer: str, language: Optional[str] = None, art_type: str = "code") -> List[Dict[str, Any]]:
    """
    Parses a code or text buffer and extracts high-level structural symbols
    across Markdown, Python, JS/TS, Rust, Go, C/C++/Java, HTML, CSS, and SQL.
    """
    if not buffer:
        return []

    lines = buffer.splitlines()
    symbols: List[Dict[str, Any]] = []
    lang = (language or "").lower()
    in_py_class: Optional[str] = None

    for idx, line in enumerate(lines):
        line_str = line.strip()
        if not line_str:
            continue
        line_num = idx + 1

        # 1. Markdown / Headings
        if lang in ("markdown", "md") or art_type in ("document", "note", "skill", "scratchpad", "presentation") or not lang:
            m = re.match(r'^(#{1,6})\s+(.+)$', line_str)
            if m:
                level = len(m.group(1))
                h_type = "heading" if level > 3 else ("major_section" if level == 1 else ("section" if level == 2 else "subsection"))
                name = m.group(2).strip()
                symbols.append({
                    "symbol_type": h_type,
                    "symbol_name": name,
                    "level": level,
                    "line": line_num,
                    "detail": f"{h_type.replace('_', ' ').capitalize()}: {name}",
                    "signature": line_str
                })
                continue

        # 2. Python
        if lang == "python" or art_type in ("code", "tool"):
            m_class = re.match(r'^class\s+([a-zA-Z_][a-zA-Z0-9_]*)(?:\s*\((.*?)\))?\s*:', line_str)
            if m_class:
                c_name = m_class.group(1)
                bases = m_class.group(2) or ""
                in_py_class = c_name
                symbols.append({
                    "symbol_type": "class",
                    "symbol_name": c_name,
                    "line": line_num,
                    "detail": f"Class {c_name}" + (f"({bases})" if bases else ""),
                    "signature": line_str.rstrip(":")
                })
                continue

            m_func = re.match(r'^(?:async\s+)?def\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\((.*?)\)', line_str)
            if m_func:
                f_name = m_func.group(1)
                args = m_func.group(2)
                is_async = line_str.startswith("async ")
                indent = len(line) - len(line.lstrip())
                is_method = bool(indent > 0 and in_py_class) or "self" in args or "cls" in args

                if is_method:
                    sym_type = "async_method" if is_async else "method"
                    parent_ctx = f" in {in_py_class}" if in_py_class else ""
                    detail = f"{'Async Method' if is_async else 'Method'} {f_name}{parent_ctx}"
                else:
                    in_py_class = None
                    sym_type = "async_function" if is_async else "function"
                    detail = f"{'Async Function' if is_async else 'Function'} {f_name}"

                symbols.append({
                    "symbol_type": sym_type,
                    "symbol_name": f_name,
                    "parent_class": in_py_class if is_method else None,
                    "line": line_num,
                    "detail": detail,
                    "signature": f"{'async ' if is_async else ''}def {f_name}({args})"
                })
                continue

        # 3. JavaScript / TypeScript
        if lang in ("javascript", "js", "typescript", "ts", "jsx", "tsx"):
            m_ts = re.match(r'^(?:export\s+)?(interface|type|enum)\s+([a-zA-Z_][a-zA-Z0-9_]*)', line_str)
            if m_ts:
                kind, name = m_ts.group(1), m_ts.group(2)
                symbols.append({
                    "symbol_type": kind,
                    "symbol_name": name,
                    "line": line_num,
                    "detail": f"{kind.capitalize()} {name}",
                    "signature": line_str
                })
                continue

            m_class = re.match(r'^(?:export\s+)?(?:default\s+)?class\s+([a-zA-Z_][a-zA-Z0-9_]*)', line_str)
            if m_class:
                c_name = m_class.group(1)
                symbols.append({
                    "symbol_type": "class",
                    "symbol_name": c_name,
                    "line": line_num,
                    "detail": f"Class {c_name}",
                    "signature": line_str
                })
                continue

            m_func = re.match(r'^(?:export\s+)?(?:default\s+)?(?:async\s+)?function\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*\(', line_str)
            if m_func:
                f_name = m_func.group(1)
                is_async = "async " in line_str
                symbols.append({
                    "symbol_type": "async_function" if is_async else "function",
                    "symbol_name": f_name,
                    "line": line_num,
                    "detail": f"{'Async Function' if is_async else 'Function'} {f_name}",
                    "signature": line_str
                })
                continue

            m_arrow = re.match(r'^(?:export\s+)?(?:const|let|var)\s+([a-zA-Z_][a-zA-Z0-9_]*)\s*=\s*(?:async\s*)?(?:\([^)]*\)|[a-zA-Z_][a-zA-Z0-9_]*)\s*=>', line_str)
            if m_arrow:
                f_name = m_arrow.group(1)
                is_hook = f_name.startswith("use") and len(f_name) > 3 and f_name[3].isupper()
                is_component = f_name[0].isupper()
                sym_type = "react_hook" if is_hook else ("react_component" if is_component else "arrow_function")
                detail = f"Hook {f_name}" if is_hook else (f"Component <{f_name} />" if is_component else f"Function {f_name}")
                symbols.append({
                    "symbol_type": sym_type,
                    "symbol_name": f_name,
                    "line": line_num,
                    "detail": detail,
                    "signature": line_str
                })
                continue

        # 4. Rust
        if lang in ("rust", "rs"):
            m_rust = re.match(r'^(?:pub\s+)?(struct|enum|trait|union|type)\s+([a-zA-Z_][a-zA-Z0-9_]*)', line_str)
            if m_rust:
                kind, name = m_rust.group(1), m_rust.group(2)
                symbols.append({
                    "symbol_type": kind,
                    "symbol_name": name,
                    "line": line_num,
                    "detail": f"Rust {kind.capitalize()} {name}",
                    "signature": line_str
                })
                continue

            m_impl = re.match(r'^impl(?:\s*<[^>]*>)?\s+(?:([a-zA-Z_][a-zA-Z0-9_]*)\s+for\s+)?([a-zA-Z_][a-zA-Z0-9_]*)', line_str)
            if m_impl:
                trait_name, target = m_impl.group(1), m_impl.group(2)
                desc = f"Impl {trait_name} for {target}" if trait_name else f"Impl {target}"
                symbols.append({
                    "symbol_type": "impl",
                    "symbol_name": target,
                    "line": line_num,
                    "detail": desc,
                    "signature": line_str
                })
                continue

            m_fn = re.match(r'^(?:pub(?:\([^)]*\))?\s+)?(?:async\s+)?(?:unsafe\s+)?fn\s+([a-zA-Z_][a-zA-Z0-9_]*)', line_str)
            if m_fn:
                f_name = m_fn.group(1)
                symbols.append({
                    "symbol_type": "function",
                    "symbol_name": f_name,
                    "line": line_num,
                    "detail": f"Function fn {f_name}()",
                    "signature": line_str
                })
                continue

        # 5. Go
        if lang in ("go", "golang"):
            m_go_type = re.match(r'^type\s+([a-zA-Z_][a-zA-Z0-9_]*)\s+(struct|interface)', line_str)
            if m_go_type:
                name, kind = m_go_type.group(1), m_go_type.group(2)
                symbols.append({
                    "symbol_type": kind,
                    "symbol_name": name,
                    "line": line_num,
                    "detail": f"Go {kind.capitalize()} {name}",
                    "signature": line_str
                })
                continue

            m_go_func = re.match(r'^func\s+(?:\((?:[^)]+)\)\s+)?([a-zA-Z_][a-zA-Z0-9_]*)\s*\(', line_str)
            if m_go_func:
                f_name = m_go_func.group(1)
                symbols.append({
                    "symbol_type": "function",
                    "symbol_name": f_name,
                    "line": line_num,
                    "detail": f"Go Func {f_name}()",
                    "signature": line_str
                })
                continue

        # 6. C / C++ / C# / Java
        if lang in ("c", "cpp", "c++", "csharp", "cs", "java"):
            m_oop = re.match(r'^(?:public|private|protected|internal|static|abstract|sealed|final|\s)*\s*(class|struct|interface|enum)\s+([a-zA-Z_][a-zA-Z0-9_]*)', line_str)
            if m_oop:
                kind, name = m_oop.group(1), m_oop.group(2)
                symbols.append({
                    "symbol_type": kind,
                    "symbol_name": name,
                    "line": line_num,
                    "detail": f"{kind.capitalize()} {name}",
                    "signature": line_str
                })
                continue

        # 7. HTML
        if lang == "html":
            m_html = re.match(r'<(\w+)(?:\s+[^>]*)?(?:id|class)=["\']([^"\']*)["\']', line_str, re.IGNORECASE)
            if m_html and m_html.group(1).lower() in ("section", "article", "main", "nav", "header", "footer", "form", "table", "dialog", "aside"):
                tag, id_or_cls = m_html.group(1), m_html.group(2)
                symbols.append({
                    "symbol_type": "html_element",
                    "symbol_name": f"<{tag} {id_or_cls}>",
                    "line": line_num,
                    "detail": f"HTML <{tag}> ({id_or_cls})",
                    "signature": line_str
                })
                continue

        # 8. CSS / SCSS
        if lang in ("css", "scss", "sass", "less"):
            m_css = re.match(r'^([.#@][a-zA-Z0-9_\-:\s,>+~]+)\s*\{', line_str)
            if m_css:
                sel = m_css.group(1).strip()
                symbols.append({
                    "symbol_type": "css_selector",
                    "symbol_name": sel,
                    "line": line_num,
                    "detail": f"CSS {sel}",
                    "signature": line_str
                })
                continue

        # 9. SQL
        if lang == "sql":
            m_sql = re.match(r'^(CREATE\s+(?:OR\s+REPLACE\s+)?(?:TABLE|VIEW|PROCEDURE|FUNCTION|INDEX)|ALTER\s+TABLE)\s+([a-zA-Z0-9_\."`]+)', line_str, re.IGNORECASE)
            if m_sql:
                stmt_type, target = m_sql.group(1).upper(), m_sql.group(2)
                symbols.append({
                    "symbol_type": "sql_statement",
                    "symbol_name": f"{stmt_type} {target}",
                    "line": line_num,
                    "detail": f"SQL {stmt_type} {target}",
                    "signature": line_str
                })
                continue

    return symbols

_detect_structural_symbols = detect_structural_symbols


def extract_artefact_meta(buffer: str, language: Optional[str] = None, art_type: str = "code") -> Dict[str, Any]:
    """Extracts line counts, tokens, patch hunks, sections, and previews from an artifact buffer."""
    if not buffer:
        return {
            "line_count": 0,
            "size_chars": 0,
            "estimated_tokens": 0,
            "is_patch": False,
            "current_section": None,
            "sections": [],
            "sections_count": 0,
            "patch_stats": None,
            "preview": ""
        }

    lines = buffer.splitlines()
    line_count = len(lines)
    size_chars = len(buffer)
    estimated_tokens = size_chars // 4

    is_patch = "<<<<<<< SEARCH" in buffer
    patch_stats = None
    if is_patch:
        search_count = len(re.findall(r'^<{6,8}(?:\s*\w+)?\s*$', buffer, re.MULTILINE))
        replace_count = len(re.findall(r'^={5,}\s*$', buffer, re.MULTILINE))
        has_end_replace = bool(re.search(r'^>{6,8}(?:\s*\w+)?\s*$', buffer, re.MULTILINE))
        patch_stats = {
            "hunks_count": search_count,
            "is_complete_hunk": search_count > 0 and search_count == replace_count and has_end_replace
        }

    detected_symbols = detect_structural_symbols(buffer, language, art_type)
    current_section = detected_symbols[-1]["detail"] if detected_symbols else None

    sections = [
        {"type": s["symbol_type"], "name": s["symbol_name"], "line": s["line"], "detail": s["detail"]}
        for s in detected_symbols
    ]
    capped_sections = sections[-20:] if len(sections) > 20 else sections
    preview = lines[-1].strip()[:120] if lines else ""

    return {
        "line_count": line_count,
        "size_chars": size_chars,
        "estimated_tokens": estimated_tokens,
        "is_patch": is_patch,
        "current_section": current_section,
        "sections": capped_sections,
        "sections_count": len(sections),
        "patch_stats": patch_stats,
        "preview": preview,
    }

_extract_artefact_meta = extract_artefact_meta


# ── Workspace Snapshotting & Diffing ───────────────────────────────────────

def take_workspace_snapshot(workspace_dir: Path) -> Dict[Path, Dict[str, Any]]:
    """Takes a non-recursive/depth-capped snapshot of files and hashes."""
    snapshot: Dict[Path, Dict[str, Any]] = {}
    if not workspace_dir or not workspace_dir.exists():
        return snapshot

    _MAX_SNAPSHOT_FILES = 5000
    _MAX_HASH_SIZE = 512 * 1024
    files_scanned = 0

    try:
        for root, dirs, files in os.walk(workspace_dir):
            dirs[:] = [d for d in dirs if d not in _IGNORED_WS_DIRS and not d.startswith(".")]
            if files_scanned >= _MAX_SNAPSHOT_FILES:
                break
            for fname in files:
                if files_scanned >= _MAX_SNAPSHOT_FILES:
                    break
                if fname.startswith("."):
                    continue
                f = Path(root) / fname
                if f.suffix.lower() in _IGNORED_WS_EXTS:
                    continue

                files_scanned += 1
                rel_path = f.relative_to(workspace_dir)

                try:
                    file_size = f.stat().st_size
                    file_hash = None
                    if file_size < _MAX_HASH_SIZE:
                        content = f.read_text(encoding="utf-8", errors="ignore")
                        file_hash = hashlib.md5(content.encode("utf-8", errors="ignore")).hexdigest()

                    snapshot[rel_path] = {
                        "hash": file_hash,
                        "size": file_size,
                        "mtime": f.stat().st_mtime,
                        "path": f
                    }
                except Exception:
                    try:
                        snapshot[rel_path] = {
                            "hash": None,
                            "size": f.stat().st_size,
                            "mtime": f.stat().st_mtime,
                            "path": f
                        }
                    except Exception:
                        pass
    except Exception as e:
        ASCIIColors.warning(f"[Snapshot] Workspace snapshot warning: {e}")

    return snapshot

_take_workspace_snapshot = take_workspace_snapshot


def sync_workspace_diff(files_before: Dict, files_after: Dict) -> List[Dict[str, Any]]:
    """Calculates created and modified files between two snapshots."""
    changes = []
    new_files = set(files_after.keys()) - set(files_before.keys())
    for rel_path in new_files:
        file_info = files_after[rel_path]
        changes.append({"action": "created", "path": str(rel_path), "size": file_info.get("size", 0)})

    common_files = set(files_after.keys()) & set(files_before.keys())
    for rel_path in common_files:
        before_hash = files_before[rel_path].get("hash")
        after_hash = files_after[rel_path].get("hash")
        before_mtime = files_before[rel_path].get("mtime")
        after_mtime = files_after[rel_path].get("mtime")
        if (before_hash is not None and after_hash is not None and before_hash != after_hash) or (before_mtime != after_mtime):
            changes.append({"action": "modified", "path": str(rel_path), "size": files_after[rel_path].get("size", 0)})

    return changes

_sync_workspace_diff = sync_workspace_diff


# ── Tool Execution Core ────────────────────────────────────────────────────

def execute_tool_call(
    tool_name: str,
    tool_params: Dict[str, Any],
    active_tools: Dict[str, Any],
    workspace_dir: Path,
    lollms_client: Any = None,
    discussion_instance: Any = None,
    tool_context: Any = None
) -> Dict[str, Any]:
    """
    Executes a tool call in a strictly sandboxed CWD, sanitizing path parameters
    and capturing outputs and exceptions cleanly.
    """
    old_cwd = os.getcwd()
    ws_dir = workspace_dir.resolve() if workspace_dir else Path(".").resolve()
    ws_dir.mkdir(parents=True, exist_ok=True)
    ws_dir_str = str(ws_dir)

    try:
        os.chdir(ws_dir_str)

        sanitized_params = {}
        for key, value in tool_params.items():
            if isinstance(value, str):
                sanitized_value = value
                for prefix in ["workspace/", "data_workspace/", "./workspace/", "./data_workspace/"]:
                    if sanitized_value.lower().startswith(prefix):
                        sanitized_value = sanitized_value[len(prefix):]
                        break
                disc_id = getattr(discussion_instance, 'id', None)
                if disc_id and sanitized_value.lower().startswith(disc_id.lower() + "/"):
                    sanitized_value = sanitized_value[len(disc_id) + 1:]
                sanitized_params[key] = sanitized_value
            else:
                sanitized_params[key] = value

        tool_def = active_tools.get(tool_name, {})
        lcp_binding = getattr(lollms_client, 'tools', None)

        if "callable" in tool_def:
            call_kwargs = dict(sanitized_params)
            _sig = inspect.signature(tool_def["callable"]).parameters
            has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in _sig.values())
            if "discussion_instance" in _sig or has_var_kw:
                call_kwargs["discussion_instance"] = discussion_instance
            if "lollms_client_instance" in _sig or has_var_kw:
                call_kwargs["lollms_client_instance"] = lollms_client
            if tool_context is not None and ("tool_context" in _sig or has_var_kw):
                call_kwargs["tool_context"] = tool_context

            try:
                result = tool_def["callable"](**call_kwargs)
                if isinstance(result, dict):
                    return result
                if result is None:
                    return {"success": False, "error": f"Tool '{tool_name}' returned None."}
                return {"success": True, "output": str(result)}
            except Exception as exec_err:
                trace_exception(exec_err)
                return {
                    "success": False,
                    "error": sanitize_host_paths(f"Tool '{tool_name}' crashed: {exec_err}"),
                    "traceback": sanitize_host_paths(traceback.format_exc())
                }

        elif lcp_binding and hasattr(lcp_binding, 'execute_tool'):
            try:
                exec_kwargs = {
                    "discussion_instance": discussion_instance,
                    "lollms_client_instance": lollms_client,
                }
                sig = inspect.signature(lcp_binding.execute_tool)
                has_var_kw = any(p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values())
                if "tool_context" in sig.parameters or has_var_kw:
                    exec_kwargs["tool_context"] = tool_context
                if "discussion_instance" not in sig.parameters and not has_var_kw:
                    exec_kwargs.pop("discussion_instance", None)
                if "lollms_client_instance" not in sig.parameters and not has_var_kw:
                    exec_kwargs.pop("lollms_client_instance", None)

                result = lcp_binding.execute_tool(
                    tool_name,
                    sanitized_params,
                    **exec_kwargs
                )
                if isinstance(result, dict):
                    return result
                if result is None:
                    return {"success": False, "error": f"LCP tool '{tool_name}' returned None."}
                return {"success": True, "output": str(result)}
            except Exception as lcp_err:
                trace_exception(lcp_err)
                return {
                    "success": False,
                    "error": sanitize_host_paths(f"LCP tool '{tool_name}' crashed: {lcp_err}"),
                    "traceback": sanitize_host_paths(traceback.format_exc())
                }

        else:
            return {
                "success": False,
                "error": f"Tool '{tool_name}' has no callable and no LCP binding available.",
                "status_code": 404
            }

    finally:
        os.chdir(old_cwd)

_execute_tool_call = execute_tool_call


# ── Context Visibility Operations ──────────────────────────────────────────

def execute_context_visibility_operation(
    tag_name: str,
    body: str,
    artefact_manager: Any,
    workspace_dir: Optional[Path] = None,
    client: Any = None,
    state_db_path: Optional[Path] = None
) -> Dict[str, Any]:
    """
    Standardized execution of visibility tags: <unlock_file>, <lock_file>, <hide_file>,
    <pin_file>, <unpin_file>, <collapse_folder>, <uncollapse_folder>.
    """
    if not artefact_manager:
        return {"status_str": "[SYSTEM ERROR] Artefact system not initialized.", "processed_files": []}

    ArtefactVisibility = _get_artefact_visibility()

    target_visibility = ArtefactVisibility.FULL
    action_verb = "Unlocking"
    if tag_name == "lock_file":
        target_visibility = ArtefactVisibility.TREE_LOCKED
        action_verb = "Locking"
    elif tag_name == "hide_file":
        target_visibility = ArtefactVisibility.HIDDEN
        action_verb = "Hiding"
    elif tag_name == "collapse_folder":
        target_visibility = ArtefactVisibility.FOLDER_COLLAPSED
        action_verb = "Collapsing"
    elif tag_name == "uncollapse_folder":
        target_visibility = ArtefactVisibility.TREE_UNLOCKABLE
        action_verb = "Uncollapsing"
    elif tag_name == "pin_file":
        target_visibility = ArtefactVisibility.PINNED
        action_verb = "Pinning"
    elif tag_name == "unpin_file":
        target_visibility = ArtefactVisibility.FULL
        action_verb = "Unpinning"

    clean_body = body
    if "<" in body and ">" in body:
        xml_bodies = re.findall(r'<[^>]+>(.*?)</[^>]+>', body, re.DOTALL)
        if xml_bodies:
            clean_body = "\n".join(xml_bodies)

    raw_targets = re.split(r'[\n,;]+', clean_body)
    targets = [t.strip().replace("\\", "/") for t in raw_targets if t.strip()]

    all_arts = artefact_manager._get_all_raw()
    processed_files = []
    already_in_state = []
    not_found = []
    blocked_files = []
    loaded_contents: Dict[str, str] = {}

    max_ctx = 0
    if client and hasattr(client, 'get_ctx_size'):
        try:
            max_ctx = client.get_ctx_size() or 0
        except Exception:
            max_ctx = 0

    _MAX_UNLOCK_TOKENS = int(max_ctx * 0.95) if max_ctx > 0 else 50000

    def _norm_path(p: str) -> str:
        p = p.replace("\\", "/").strip()
        for prefix in ("./", "workspace/", "data_workspace/"):
            if p.startswith(prefix):
                p = p[len(prefix):]
        return p.lower()

    for t_target in targets:
        if tag_name in ("collapse_folder", "uncollapse_folder") and state_db_path:
            import sqlite3
            folder_normalized = t_target.rstrip("/")
            if not folder_normalized:
                continue
            try:
                conn = sqlite3.connect(str(state_db_path))
                cursor = conn.cursor()
                if tag_name == "collapse_folder":
                    cursor.execute("INSERT OR REPLACE INTO collapsed_folders (path) VALUES (?)", (folder_normalized,))
                else:
                    cursor.execute("DELETE FROM collapsed_folders WHERE path = ?", (folder_normalized,))
                conn.commit()
                conn.close()
                processed_files.append(folder_normalized)
                continue
            except Exception as e:
                ASCIIColors.warning(f"[Visibility] Folder DB error: {e}")
                continue

        art = next((a for a in all_arts if _norm_path(a.get("title", "")) == _norm_path(t_target)), None)
        if not art:
            art = next((a for a in all_arts if _norm_path(a.get("physical_path", "")) == _norm_path(t_target)), None)

        if not art and workspace_dir:
            disk_path = workspace_dir / t_target
            if disk_path.is_file():
                try:
                    imported = artefact_manager.import_file(file_path=disk_path, title=t_target, active=False)
                    if imported:
                        all_arts = artefact_manager._get_all_raw()
                        art = next((a for a in all_arts if _norm_path(a.get("title", "")) == _norm_path(t_target)), None)
                except Exception as ex:
                    ASCIIColors.warning(f"[Visibility] On-demand import failed for '{t_target}': {ex}")

        if not art:
            not_found.append(t_target)
            continue

        current_vis = art.get("visibility")
        if current_vis == target_visibility:
            already_in_state.append(art["title"])
            continue

        if target_visibility == ArtefactVisibility.FULL:
            content = ""
            phys_target = art.get("physical_path") or art.get("title", "")
            if workspace_dir:
                file_path = workspace_dir / phys_target
                if file_path.exists():
                    if is_binary_file(file_path):
                        content = getattr(artefact_manager, "_get_lam_content", lambda a: "")(art)
                        if not content:
                            size = file_path.stat().st_size
                            content = f"[Non-textual file: {phys_target} ({size:,} bytes). Raw binary content is withheld to protect the context window. Use appropriate tools to inspect or query this file.]"
                    else:
                        try:
                            content = file_path.read_text(encoding="utf-8", errors="ignore")
                        except Exception:
                            blocked_files.append((art["title"], 0))
                            continue

            if not content:
                content = art.get("content", "")
                if is_binary_content(content):
                    content = getattr(artefact_manager, "_get_lam_content", lambda a: "")(art) or f"[Non-textual file: {phys_target}]"

            token_count = len(content) // 4
            if token_count > _MAX_UNLOCK_TOKENS:
                blocked_files.append((art["title"], token_count))
                continue

            art["content"] = content
            art["token_count"] = token_count
            art["visibility"] = ArtefactVisibility.FULL
            art["active"] = True
            processed_files.append(art["title"])
            if content:
                loaded_contents[art["title"]] = content
        else:
            art["visibility"] = target_visibility
            art["active"] = False
            processed_files.append(art["title"])

    if processed_files or already_in_state:
        artefact_manager._save_all(all_arts)

    status_parts = []
    if processed_files:
        status_parts.append(f"✅ {action_verb}: {', '.join(processed_files)}")
    if already_in_state:
        status_parts.append(f"⚠️ Already in target state: {', '.join(already_in_state)}")
    if not_found:
        status_parts.append(f"❌ Not found: {', '.join(not_found)}")
    if blocked_files:
        blocked_desc = "; ".join(f"{bf} (~{tc:,} tokens)" if tc > 0 else f"{bf} (Read Error)" for bf, tc in blocked_files)
        status_parts.append(f"🛑 BLOCKED: {blocked_desc}. File exceeds context budget.")

    status_meta = "failure" if (not_found or blocked_files) and not processed_files else "success"
    status_str = f"{action_verb} context files...\nContext Update:\n{'; '.join(status_parts)}\n<!-- status:{status_meta} -->"

    return {
        "status_str": status_str,
        "processed_files": processed_files,
        "already_in_state": already_in_state,
        "not_found": not_found,
        "blocked_files": blocked_files,
        "loaded_contents": loaded_contents,
        "success": status_meta == "success"
    }

_execute_context_visibility = execute_context_visibility_operation


# ── Two-View Orchestrator & User Context Formatting ─────────────────────────

def format_orchestrator_history(messages: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """
    Renders the detailed model/orchestrator view.
    Preserves all plan, delegation, and verification facts verbatim so the orchestrator
    maintains complete coordination awareness.
    """
    formatted: List[Dict[str, Any]] = []
    for msg in messages:
        role = msg.get("role", "user")
        content = msg.get("content", "")
        if isinstance(content, str):
            content = sanitize_host_paths(content)
        formatted.append({"role": role, "content": content})
    return formatted


def format_user_view(text: str, event_mode: Any = None) -> str:
    """
    Renders the clean user-facing view from raw model output.
    Strips internal orchestration tags, processing blocks, and thoughts while preserving natural conversational prose.
    """
    if not text:
        return ""
    cleaned = re.sub(r'<think\b[^>]*>.*?(?:</think>|$)', '', text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r'<thought\b[^>]*>.*?(?:</thought>|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r'<(?:plan|delegate|verify)\b[^>]*>.*?</(?:plan|delegate|verify)>', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r'<processing[^>]*>.*?(?:</processing>|$)', '', text, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r'</?processing[^>]*>', '', cleaned, flags=re.IGNORECASE)
    # Warm-up narration tags (pre-first-token) are telemetry, never answer text.
    cleaned = re.sub(r'<warmup\b[^>]*>.*?(?:</warmup>|$)', '', cleaned, flags=re.DOTALL | re.IGNORECASE)
    cleaned = re.sub(r'</?warmup\b[^>]*>', '', cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r'<!--\s*status:[^>]*-->', '', cleaned, flags=re.IGNORECASE)
    cleaned = re.sub(r'</*\s*(?:done|end)\s*/?\s*>', '', cleaned, flags=re.IGNORECASE)
    # Strip any residual artefact wrappers or orphan closing tags that
    # slipped past _apply_artefact_xml (streaming split, malformed tag,
    # or a scratchpad body containing literal `</artefact` text).
    # 1) Complete closers: </artefact...> / </artifact...>
    #    Word boundary after 'fact' protects unrelated tokens like </artefactX>.
    cleaned = re.sub(r'</art[ei]fact\b[^>]*>', '', cleaned, flags=re.IGNORECASE)
    # 2) Truncated closers at end-of-buffer (no closing '>'):
    cleaned = re.sub(r'</art[ei]fact\b[^>]*$', '', cleaned, flags=re.IGNORECASE)
    # 3) Stray openers with no remaining closer in the buffer:
    if not re.search(r'</art[ei]fact\b', cleaned, flags=re.IGNORECASE):
        cleaned = re.sub(r'<art[ei]fact\b[^>]*>', '', cleaned, flags=re.IGNORECASE)
    cleaned = sanitize_host_paths(cleaned).strip()
    return cleaned


__all__ = [
    "calculate_dynamic_tool_char_limit",
    "_calculate_dynamic_tool_char_limit",
    "repair_llm_json",
    "_repair_llm_json",
    "repair_llm_tool_json",
    "_repair_llm_tool_json",
    "is_large_base64",
    "_is_large_base64",
    "sanitize_tool_result",
    "_sanitize_tool_result",
    "detect_structural_symbols",
    "_detect_structural_symbols",
    "extract_artefact_meta",
    "_extract_artefact_meta",
    "build_progressive_continuation_prompt",
    "_build_progressive_continuation_prompt",
    "inject_tool_images_for_vlm",
    "_inject_tool_images_for_vlm",
    "dump_error",
    "_dump_error",
    "take_workspace_snapshot",
    "_take_workspace_snapshot",
    "sync_workspace_diff",
    "_sync_workspace_diff",
    "execute_tool_call",
    "_execute_tool_call",
    "execute_context_visibility_operation",
    "_execute_context_visibility_operation",
    "_execute_context_visibility",
    "build_windowed_output_preview",
    "_build_windowed_output_preview",
    "sanitize_unicode",
    "_sanitize_unicode",
    "sanitize_host_paths",
    "_sanitize_host_paths",
    "_is_tool_binding",
    "is_tool_binding",
    "format_orchestrator_history",
    "format_user_view",
    "is_connection_or_server_error",
    "run_fast_context_compaction",
    "_BASE64_RE",
    "_BINARY_BLOB_KEYS",
]